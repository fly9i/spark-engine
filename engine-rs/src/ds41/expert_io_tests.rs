//! Exercise the real queue and Linux direct I/O. No GPU or model files.
use super::*;
use std::io::Write;
use std::time::Duration;

fn mock_queue() -> IoCoordinator {
    // No workers or kernel requests. Only the ownership transitions are live.
    let mut pool = StagingPool::new(16);
    let pending = pool.pop_free_raw().unwrap().0;
    let done = pool.pop_free_raw().unwrap().0;
    let later = pool.pop_free_raw().unwrap().0;
    IoCoordinator {
        file: Arc::new(File::open("/dev/null").unwrap()),
        stride_bytes: 4096,
        n_pieces: 1,
        uring: Some(UringState {
            ctx: UringCtx(std::ptr::null_mut()),
            in_flight: HashMap::from([(
                7,
                UringReq {
                    buf_id: pending,
                    is_demand: false,
                    abandoned: false,
                },
            )]),
            completed: HashMap::from([(8, done)]),
            buf_key: vec![None; 16],
            canceling: vec![false; 16],
            canceling_count: 0,
        }),
        state: Arc::new((
            Mutex::new(IoState {
                shutdown: false,
                failed: None,
                reqs: HashMap::new(),
                demand_q: VecDeque::new(),
                prefetch_q: VecDeque::new(),
                completed: HashMap::from([(24, later)]),
                freed_abandoned: Vec::new(),
                prefetch_active: 0,
                max_prefetch_active: 1,
                prefetch_full: false,
                n_pieces: 1,
            }),
            Condvar::new(),
            Condvar::new(),
        )),
        workers: Vec::new(),
        pages: None,
        stage_bufs: Vec::new(),
        stage_ptrs: vec![0; 16],
        pool,
    }
}

#[test]
fn refine_respects_both_ring_states_without_io() {
    let mut io = mock_queue();
    assert_eq!(io.refine_prefetch(&[7, 8, 9, 9], 0..16), (1, 0, 0, 0));
    assert_eq!(io.refine_prefetch(&[7, 8, 9], 0..16), (0, 0, 0, 0));
    assert_eq!(io.refine_prefetch(&[], 0..16), (0, 1, 0, 0));
    assert_eq!(io.pool.len(), 13);
    assert!(io.state.0.lock().unwrap().completed.contains_key(&24));
}

#[test]
fn window_quota_counts_only_new_reads() {
    // No IO. Cover pending and completed io_uring, a completed pread,
    // duplicate suggestions, zero budget and the eight-buffer reserve.
    let mut io = mock_queue();
    assert_eq!(io.enqueue_pread(&[1], true, None, 0), (0,0,0,0,0));
    let keys = [7, 8, 24, 9, 9, 10, 11, 12];
    assert_eq!(io.enqueue_pread(&keys, true, None, 2), (2,0,0,0,2));
    assert_eq!(io.enqueue_pread(&keys, true, None, 3), (2,0,0,0,2));
    let q = io.state.0.lock().unwrap();
    assert!(q.prefetch_q.iter().copied().eq(9..=12));
    drop(q);
    assert_eq!(io.pool.len(), 9);
    assert_eq!(io.enqueue_pread(&[13, 14], true, None, 2), (1,0,0,0,0));
    assert_eq!(io.pool.len(), 8);
    assert_eq!(io.enqueue_pread(&[15], true, None, 1), (0,0,0,0,0));
}

#[test]
fn carry_pending_only_and_release_on_other_work() {
    let mut io = mock_queue();
    io.uring = None;
    let base = 20 * 384;
    // Discard the other test's synthetic completions and restore all
    // slots. No worker ever dereferences a synthetic pointer.
    io.state.0.lock().unwrap().completed.clear();
    io.pool = StagingPool::new(16);
    assert_eq!(io.enqueue_prefetch(&[base, base + 1, base + 2, base + 3], true), 4);
    io.pool.handoff = super::super::bridge::Handoff::new(&[base, base + 1, base + 3]);
    {
        let mut g = io.state.0.lock().unwrap();
        g.reqs.get_mut(&(base + 1)).unwrap().in_flight = 1;
        let done = g.reqs.remove(&(base + 3)).unwrap();
        g.completed.insert(base + 3, done.buf_id);
    }
    let (ready, promoted, canceled, abandoned, dropped) =
        io.settle_for_demand(&[], None, Some((0, 6)));
    assert!(ready.is_empty());
    assert_eq!((promoted, canceled, abandoned, dropped), (0, 1, 0, 1));
    assert_eq!(io.pool.len(), 14);
    assert!(io.state.0.lock().unwrap().completed.is_empty());
    assert!(io.state.0.lock().unwrap().reqs.contains_key(&base));
    assert!(!io.state.0.lock().unwrap().reqs[&(base + 1)].abandoned);
    assert!(!io.state.0.lock().unwrap().prefetch_full);
    let (_, promoted, canceled, abandoned, _) =
        io.settle_for_demand(&[base], None, None);
    assert_eq!((promoted, canceled, abandoned), (1, 0, 1));
    assert!(io.pool.handoff.is_none());
    assert!(io.state.0.lock().unwrap().reqs[&base].is_demand);
    assert!(io.state.0.lock().unwrap().reqs[&(base + 1)].abandoned);
}

#[test]
fn tagged_staging_retains_only_future_front() {
    use super::super::bridge::Handoff;
    if !staged_l2_on() { return; }
    const N: usize = 160;
    const BASE: usize = 20 * 384;
    let mut pool = StagingPool::new(N);
    let keys: Vec<usize> = (BASE..BASE + 120).collect();
    let mut max = Duration::ZERO;
    for round in 0..(N * 2 + 500) {
        let t = std::time::Instant::now();
        let mut ids = vec![];
        while let Some((id, _)) = pool.pop_free_raw() { ids.push(id); }
        assert_eq!(ids.len(), N);
        assert!(pool.staged_l2.is_empty());
        let mut h = Handoff::new(&keys).unwrap();
        h.retain = true;
        pool.handoff = Some(h);
        for (j, &id) in ids.iter().enumerate() {
            pool.push_free(id, Some(BASE + j), None);
        }
        assert_eq!(pool.pop_free_raw().unwrap().0, ids[120]);
        let h = pool.handoff.as_ref().unwrap();
        assert_eq!(h.rotated, 120);
        assert_eq!(h.displaced, 0);
        let k = (round * 31) % 120;
        assert_eq!(pool.take_staged_l2(BASE + k), Some(ids[k]));
        pool.push_free(ids[k], None, None);
        pool.push_free(ids[120], None, None);
        for layer in 0..20 { Handoff::enter(&mut pool.handoff, Some((layer, 6))); }
        Handoff::enter(&mut pool.handoff, Some((20, 768)));
        assert!(!pool.handoff.as_ref().unwrap().future(BASE));
        Handoff::enter(&mut pool.handoff, Some((22, 768)));
        assert!(pool.handoff.is_none());
        assert_eq!(pool.len(), N);
        assert_eq!(pool.staged_l2.len(), N - 2);
        max = max.max(t.elapsed());
    }
    assert!(max < Duration::from_millis(100));
    let mut p = StagingPool::new(16);
    let mut h = Handoff::new(&keys).unwrap();
    h.retain = true;
    p.handoff = Some(h);
    for i in 0..16 {
        let id = p.pop_free_raw().unwrap().0;
        p.push_free(id, Some(BASE+i), None);
    }
    assert_eq!(p.pop_free_raw().unwrap().0, 15);
    let h = p.handoff.as_ref().unwrap();
    assert_eq!((h.rotated, h.displaced), (15, 1));
    let mut p = StagingPool::new(16);
    let mut h = Handoff::new(&keys).unwrap();
    h.retain = true;
    p.handoff = Some(h);
    if !crate::rtorch::Cuda::is_available() { return; }
    let mut event = Some(super::super::kern::Event::new());
    event.as_ref().unwrap().record();
    for i in 0..16 {
        let id = p.pop_free_raw().unwrap().0;
        p.push_free(id, Some(BASE+i), event.take());
    }
    let (id, fence) = p.pop_free_raw().unwrap();
    assert_eq!(id, 0);
    fence.unwrap().sync();
    assert_eq!(p.handoff.as_ref().unwrap().rotated, 0);
}

fn open_synthetic() -> IoCoordinator {
    let dir = std::env::var_os("DS41_EXPERT_IO_TEST_DIR")
        .expect("set DS41_EXPERT_IO_TEST_DIR to a scratch directory supporting O_DIRECT");
    let path = std::path::PathBuf::from(dir).join(format!("spark-exio-{}.bin", std::process::id()));
    let mut f = std::fs::File::create_new(&path).unwrap();
    let stride = if std::env::var_os("DS41_EXPERT_IO_MULTIPIECE").is_some() {
        2 * piece_bytes() + 4096
    } else {
        4096
    };
    for k in 0..32u8 {
        f.write_all(&vec![k + 1; stride]).unwrap();
    }
    f.sync_data().unwrap();
    drop(f);
    let io = IoCoordinator::new(&path, stride, 4, None);
    std::fs::remove_file(&path).unwrap();
    assert_eq!(
        io.uring.is_some(),
        io_uring_on(),
        "expected the selected I/O backend"
    );
    io
}
fn wait_pread(io: &IoCoordinator, key: usize) {
    let g = io.state.0.lock().unwrap();
    let (g, _) = io
        .state
        .2
        .wait_timeout_while(g, Duration::from_secs(5), |g| !g.completed.contains_key(&key))
        .unwrap();
    assert!(g.completed.contains_key(&key));
}
fn check(io: &mut IoCoordinator, want: &[usize], keep: bool) {
    let mut ready = io.settle_for_demand(want, keep.then_some((1, 16)), None).0;
    let need: Vec<usize> = want
        .iter()
        .copied()
        .filter(|&k| !ready.iter().any(|&(a, _)| a == k))
        .collect();
    io.fetch_demand_batch(&need, &mut ready);
    let mut got: Vec<_> = ready.iter().map(|&(k, _)| k).collect();
    got.sort_unstable();
    assert_eq!(got, want, "each expert must consume exactly one reservation");
    for (k, id) in ready {
        let ptr = io.stage_ptrs[id] as *const u8;
        // All pieces have completed and this buffer has not been released yet.
        let bytes = unsafe { std::slice::from_raw_parts(ptr, io.stride_bytes) };
        assert!(bytes.iter().all(|&b| b == k as u8 + 1), "stale key {k} in {id}");
        io.pool.push_free(id, Some(k), None);
    }
}
#[test]
#[ignore = "needs O_DIRECT scratch space, run with --test-threads=1 and DS41_EXPERT_IO_TEST_DIR"]
fn hybrid_refinement() {
    let mut io = open_synthetic();
    assert_eq!(io.enqueue_prefetch(&[7], false), 1);
    if io.uring.is_some() {
        while !io.uring.as_ref().unwrap().completed.contains_key(&7) {
            io.poll_uring(1);
        }
    } else {
        wait_pread(&io, 7);
    }
    let extra = io.refine_prefetch(&[7], 0..16).0;
    if extra > 0 {
        wait_pread(&io, 7);
    }
    eprintln!("{} S2 redundant submissions={extra}", io.backend_label());
    check(&mut io, &[7], false);
    assert_eq!(extra, 0);
    assert_eq!(io.enqueue_prefetch(&[8, 8, 8], false), 1);
    assert_eq!(io.refine_prefetch(&[8], 0..16).0, 0);
    check(&mut io, &[8], false);
    assert_eq!(io.enqueue_prefetch(&[27], true), 1);
    wait_pread(&io, 27);
    io.refine_prefetch(&[9], 0..16);
    check(&mut io, &[9], true);
    assert!(
        io.state.0.lock().unwrap().completed.contains_key(&27),
        "refinement discarded a different layer"
    );
    check(&mut io, &[27], false);
    for i in 0..384 {
        let a = (i * 7) % 12;
        let b = (i * 11) % 12 + 16;
        io.enqueue_prefetch(&[a, a + 1, a, a + 2], i % 3 == 1);
        io.enqueue_prefetch(&[b, b + 1, b + 2], i % 2 == 0);
        io.refine_prefetch(&[a, a + 3, a + 3], 0..16);
        check(&mut io, &[a, a + 1, a + 3, a + 4], true);
        check(&mut io, &[b, b + 1, b + 3], false);
    }
    io.settle_for_demand(&[], None, None);
    while io
        .uring
        .as_ref()
        .is_some_and(|u| u.canceling_count != 0 || !u.in_flight.is_empty())
    {
        io.poll_uring(1);
    }
    {
        let g = io.state.0.lock().unwrap();
        let (g, _) = io
            .state
            .2
            .wait_timeout_while(g, Duration::from_secs(5), |g| !g.reqs.is_empty())
            .unwrap();
        assert!(g.reqs.is_empty() && g.completed.is_empty());
    }
    io.reclaim_abandoned();
    let mut ids: Vec<_> = io.pool.free_bufs.iter().map(|&(i, _)| i).collect();
    ids.sort_unstable();
    assert_eq!(ids, (0..stage_slots()).collect::<Vec<_>>());
    eprintln!(
        "384 rounds, {} B records, {} staging slots returned",
        io.stride_bytes,
        ids.len()
    );
}
#[test]
fn a_truncated_piece_wakes_waiters_without_releasing_a_bad_slot() {
    for is_demand in [true, false] {
        let mut page = PageBuf::new(4096);
        page.as_mut().fill(0xa7);
        let request = InFlightReq {
            key: 3,
            buf_id: 0,
            buf_ptr: page.as_mut().as_mut_ptr() as usize,
            is_demand,
            abandoned: false,
            next_piece: 0,
            in_flight: 0,
            completed_pieces: 0,
        };
        let queue = VecDeque::from([3]);
        let state = Arc::new((
            Mutex::new(IoState {
                shutdown: false,
                failed: None,
                reqs: HashMap::from([(3, request)]),
                demand_q: if is_demand { queue.clone() } else { VecDeque::new() },
                prefetch_q: if is_demand { VecDeque::new() } else { queue },
                completed: HashMap::new(),
                freed_abandoned: Vec::new(),
                prefetch_active: 0,
                max_prefetch_active: 1,
                prefetch_full: false,
                n_pieces: 1,
            }),
            Condvar::new(),
            Condvar::new(),
        ));
        let file = Arc::new(File::open("/dev/null").unwrap());
        // Hold the lock until the waiter enters the condvar.
        let g = state.0.lock().unwrap();
        let st = state.clone();
        let h = std::thread::spawn(move || IoCoordinator::worker_loop(st, file, 4096));
        let (g, timeout) = state.2.wait_timeout_while(g, Duration::from_secs(3), |s| s.failed.is_none()).unwrap();
        let ready = !timeout.timed_out() && g.shutdown && g.failed.is_some();
        let failure = g.failed;
        let not_released = g.completed.is_empty() && g.freed_abandoned.is_empty();
        drop(g);
        h.join().unwrap();
        assert!(ready && not_released);
        assert!(matches!(failure, Some((3, 0, code)) if code > 0));
        assert!(page.as_mut().iter().all(|&x| x == 0xa7));
        let result = std::panic::catch_unwind(|| drop(checked_io(state.0.lock().unwrap())));
        assert!(result.is_err());
        assert!(!state.0.is_poisoned());
    }
}

#[test]
fn double_buffer_fits_every_supported_pool() {
    for capacity in 16..=192 {
        let n = warm_batch(capacity);
        assert!(n >= 8 && 2 * n <= capacity);
        if capacity >= 40 { assert_eq!(n, 20); }
    }
}

#[test]
fn poisoned_queue_is_retired_without_reading_it() {
    let io = mock_queue();
    let state = io.state.clone();
    let copy = state.clone();
    let err = std::thread::spawn(move || {
        let _guard = copy.0.lock().unwrap();
        panic!("simulate a failed submission");
    }).join();
    assert!(err.is_err());
    assert!(state.0.is_poisoned());
    // Exercise the shutdown path both with the queue already poisoned
    // and with a worker entering the loop after failure.
    IoCoordinator::worker_loop(state.clone(), io.file.clone(), io.stride_bytes);
    drop(io);
    assert!(state.0.lock().unwrap_or_else(|e| e.into_inner()).shutdown);
}

fn assert_record(io: &IoCoordinator, k: usize, id: usize) {
    let ptr = io.stage_ptrs[id] as *const u8;
    // Every piece has completed and the caller still owns this record.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, io.stride_bytes) };
    assert!(bytes.iter().all(|&b| b == k as u8 + 1), "wrong staging record {k} in {id}");
}

#[test]
#[ignore = "needs O_DIRECT scratch space and DS41_EXPERT_IO_TEST_DIR"]
fn bounded_warm_and_cold_submissions() {
    let mut io = open_synthetic();
    let capacity = io.stage_ptrs.len();
    for len in [0, 1, 7, 8, 9, 15, 16, 17, 19, 20, 21, 31, 32] {
        let keys: Vec<_> = (0..len).collect();
        let mut batches = WarmReads::new(&mut io, &keys);
        let mut returned = vec![];
        while let Some(current) = batches.next(&mut io) {
            assert!(current.len() <= warm_batch(capacity));
            for &(k, id) in current {
                assert_record(&io, k, id);
                returned.push(k);
                io.pool.push_free(id, None, None);
            }
        }
        assert_eq!(returned, keys);
        assert_eq!(io.pool.len(), capacity);
    }

    // A verify with few hot keys can still have more cold misses
    // than the whole staging pool. L+2 already owns eight records.
    let future: Vec<_> = (24..32).collect();
    assert_eq!(io.enqueue_prefetch(&future, true), 8);
    for &k in &future { wait_pread(&io, k); }
    let want: Vec<_> = (0..24).collect();
    let mut ready = io.settle_for_demand(&want, Some((1, 24)), None).0;
    assert!(ready.is_empty());
    assert_eq!(io.initial_room(), capacity - 8);
    let mut got = vec![];
    for chunk in want.chunks(io.initial_room()) {
        io.fetch_demand_batch(chunk, &mut ready);
        for (k, id) in ready.drain(..) {
            assert_record(&io, k, id);
            io.pool.push_free(id, Some(k), None);
            got.push(k);
        }
    }
    got.sort_unstable();
    assert_eq!(got, want);
    check(&mut io, &future, false);
    let mut slots: Vec<_> = io.pool.free_bufs.iter().map(|&(id, _)| id).collect();
    slots.sort_unstable();
    assert_eq!(slots, (0..capacity).collect::<Vec<_>>());
    eprintln!("bounded warm and verify passed with {capacity} slots, {} B records", io.stride_bytes);
}

#[test]
fn stage_keep_prioritizes_unclaimed_bytes_and_degrades_to_fifo() {
    if !staged_l2_on() { return; }
    for n in 16..=192 {
        let mut p = StagingPool::new(n);
        p.skip_limit = n / 2;
        let ids: Vec<_> = (0..n).map(|_| p.pop_free_raw().unwrap().0).collect();
        assert!(p.pop_free_raw().is_none());
        for (i, &id) in ids.iter().enumerate() { p.push_forecast(id, i); }
        // No ordinary victim. Keep enough room for demand and exercise
        // the final singleton, for which a rotation would never progress.
        let first = p.pop_free_raw().unwrap().0;
        assert_eq!((first, p.skipped), (n / 2, (n / 2) as u64));
        assert!(!p.has_l2(first));
        let mut got: Vec<_> = (1..n).map(|_| p.pop_free_raw().unwrap().0).collect();
        got.push(first);
        got.sort_unstable();
        assert_eq!(got, ids);
        assert!(p.staged_l2.is_empty());
        // A later release of the same key invalidates only the older tag.
        p.push_forecast(0, 7);
        p.push_forecast(1, 8);
        p.push_free(2, Some(7), None);
        assert_eq!(p.pop_free_raw().unwrap().0, 0);
        assert_eq!(p.pop_free_raw().unwrap().0, 2);
        assert_eq!(p.take_staged_l2(7), None);
        assert_eq!(p.take_staged_l2(8), Some(1));
        assert_eq!((p.staged_l2_hits, p.forecast_hits), (1, 1));
        assert!(p.is_empty());
        p.skip_limit = 0;
        p.push_forecast(0, 1);
        p.push_free(1, Some(2), None);
        assert_eq!(p.pop_free_raw().unwrap().0, 0);
        assert_eq!(p.take_staged_l2(2), Some(1));
        assert_eq!((p.staged_l2_hits, p.forecast_hits), (2, 1));
    }
}

#[test]
fn stage_keep_stops_at_first_batch_fence() {
    if !staged_l2_on() || !crate::rtorch::Cuda::is_available() { return; }
    let mut p = StagingPool::new(16);
    p.skip_limit = 8;
    for _ in 0..16 { p.pop_free_raw().unwrap(); }
    p.push_forecast(0, 27);
    p.push_forecast(1, 28);
    let ev = super::super::kern::Event::new();
    ev.record();
    p.push_free(2, Some(31), Some(ev));
    p.push_free(3, Some(32), None);
    let (id, fence) = p.pop_free_raw().unwrap();
    assert_eq!((id, p.skipped), (2, 2));
    fence.unwrap().sync();
    assert_eq!(p.pop_free_raw().unwrap().0, 3);
    assert_eq!(p.take_staged_l2(28), Some(1));
    assert_eq!(p.take_staged_l2(27), Some(0));
    assert!(p.is_empty());
}

#[test]
#[ignore = "needs O_DIRECT scratch space and DS41_EXPERT_IO_TEST_DIR"]
fn stage_keep_reuses_landed_predictions() {
    let mut io = open_synthetic();
    assert!(staged_l2_on());
    let capacity = io.stage_ptrs.len();
    let protect = io.pool.skip_limit > 0;
    let predictions = [1, 3, 5, 7];
    assert_eq!(io.enqueue_prefetch(&predictions, true), 4);
    for k in predictions { wait_pread(&io, k); }
    assert!(io.settle_for_demand(&[], None, None).0.is_empty());
    assert_eq!(io.pool.len(), capacity);
    assert!(predictions.iter().all(|&k| io.pool.has_l2(k)));
    // Move the loaded predictions to the eviction front, then read
    // four unrelated records. The control must actually evict them.
    for _ in 4..capacity {
        let (id, fence) = io.pool.pop_free_raw().unwrap();
        assert!(fence.is_none());
        io.pool.push_free(id, None, None);
    }
    check(&mut io, &[10, 12, 14, 16], false);
    assert!(predictions.iter().all(|&k| io.pool.has_l2(k) == protect));
    check(&mut io, &predictions, false);
    assert_eq!(io.pool.forecast_hits, if protect { 4 } else { 0 });
    assert_eq!(io.pool.len(), capacity);
    let mut ids: Vec<_> = io.pool.free_bufs.iter().map(|&(id, _)| id).collect();
    ids.sort_unstable();
    assert_eq!(ids, (0..capacity).collect::<Vec<_>>());
    eprintln!("forecast hits {} of 4 with {capacity} slots", io.pool.forecast_hits);
}
