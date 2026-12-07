//! (QWEN4_PLE_NVME=1): keep Qwen4's 20.48 GB FP8 PLE n-gram table on NVMe instead of GPU/host RAM.
//!
//! - Default I/O mode (`QWEN4_PLE_NVME_IO=direct`): opens the safetensors shard files with `O_DIRECT` so OS page cache
//!   never grows (preserving ~19.1 GiB of MemAvailable permanently, with cold == warm latency).
//!   - Small gathers (decode / verify: runs <= 256) dispatch to a persistent worker pool (default 32 threads, zero
//!     thread-spawn latency, pre-allocated 4 KiB-aligned buffers) so 16-64 random 4 KiB reads complete in ~100-200 us.
//!   - Large gathers (prefill chunks: runs > 256) sort & coalesce items by `(file, page)` into runs up to 128 KiB and
//!     execute with `QWEN4_PLE_NVME_PF_THREADS` (default 128) threads to saturate NVMe random-read queue depth, while
//!     overlapping with GPU execution (Layer 0 for chunk 0; previous macro-chunk for chunks 1..N).
//! - Diagnostic modes (`QWEN4_PLE_NVME_IO=mmap` / `mmap_dontneed`): mmap with MADV_RANDOM + MADV_WILLNEED (and optional
//!   posix_fadvise POSIX_FADV_DONTNEED after each gather) for A/B page-cache growth comparison.

use super::load::NgramShardsFp8;
use memmap2::Mmap;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

const PAGE: usize = 4096;
/// Max contiguous pages coalesced into one pread (32 * 4 KiB = 128 KiB, as ds41/engram.rs).
const RUN: usize = 32;

/// QWEN4_PLE_NVME=1 (default 0 = 20.48 GB GPU-resident table).
pub fn enabled() -> bool { std::env::var("QWEN4_PLE_NVME").as_deref() == Ok("1") }

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum IoMode { Direct, Mmap, MmapDontNeed }

pub fn io_mode() -> IoMode {
    match std::env::var("QWEN4_PLE_NVME_IO").as_deref() {
        Ok("mmap") => IoMode::Mmap,
        Ok("mmap_dontneed") | Ok("dontneed") => IoMode::MmapDontNeed,
        _ => IoMode::Direct,
    }
}

pub fn io_mode_name(m: IoMode) -> &'static str {
    match m { IoMode::Direct => "direct", IoMode::Mmap => "mmap", IoMode::MmapDontNeed => "mmap_dontneed" }
}

fn decode_threads() -> usize {
    std::env::var("QWEN4_PLE_NVME_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(32).clamp(1, 128)
}

fn prefill_threads() -> usize {
    std::env::var("QWEN4_PLE_NVME_PF_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(128).clamp(1, 256)
}

// ---- Reusable host buffer pool for prefill chunks (avoids glibc malloc arena RSS growth) ----
const POOL_MIN: usize = 1 << 20;
const POOL_MAX: usize = 4;
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

pub fn alloc_buf(n: usize) -> Vec<u8> {
    if n < POOL_MIN { return vec![0u8; n]; }
    let mut v = {
        let mut p = POOL.lock().unwrap();
        let i = p.iter().enumerate().filter(|(_, b)| b.capacity() >= n).min_by_key(|(_, b)| b.capacity()).map(|(i, _)| i)
            .or_else(|| p.iter().enumerate().max_by_key(|(_, b)| b.capacity()).map(|(i, _)| i));
        i.map(|k| p.swap_remove(k)).unwrap_or_default()
    };
    if v.len() < n { v.resize(n, 0); } else { v.truncate(n); }
    v
}

pub fn recycle_buf(v: Vec<u8>) {
    if v.capacity() < POOL_MIN { return; }
    let mut p = POOL.lock().unwrap();
    if p.len() < POOL_MAX { p.push(v); }
}

// ---- 4 KiB-aligned scratch buffer for O_DIRECT pread ----
struct AlignedBuf { p: *mut u8, n: usize }
unsafe impl Send for AlignedBuf {}
impl AlignedBuf {
    fn new(n: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(n, PAGE).unwrap();
        let p = unsafe { std::alloc::alloc(layout) };
        assert!(!p.is_null(), "AlignedBuf alloc failed");
        Self { p, n }
    }
    fn slice(&mut self, n: usize) -> &mut [u8] {
        assert!(n <= self.n);
        unsafe { std::slice::from_raw_parts_mut(self.p, n) }
    }
}
impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.p, std::alloc::Layout::from_size_align(self.n, PAGE).unwrap()) };
    }
}

#[derive(Clone, Copy)]
struct Item { file: u16, addr: usize, dst: usize }

#[derive(Clone, Copy)]
struct Run { file: u16, p0: usize, np: usize, lo: usize, hi: usize }

#[derive(Clone, Copy)]
struct OutPtr(*mut u8);
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}
impl OutPtr { #[inline] fn ptr(self) -> *mut u8 { self.0 } }

// ---- Persistent worker pool for low-latency decode/verify O_DIRECT gathers ----
struct Job {
    files: *const Vec<File>,
    items: *const [Item],
    runs: *const [Run],
    row_bytes: usize,
    out: OutPtr,
    next: AtomicUsize,
    remaining: AtomicUsize,
}
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

struct PoolState {
    gen: u64,
    shutdown: bool,
    job: Option<*const Job>,
    active_workers: usize,
}
unsafe impl Send for PoolState {}

struct DecodePool {
    state: Arc<(Mutex<PoolState>, Condvar, Condvar)>,
    n_workers: usize,
    handles: Vec<std::thread::JoinHandle<()>>,
    /// Serialize small decode gathers through the persistent pool.
    dispatch_lock: Mutex<()>,
}

impl DecodePool {
    fn new(n_workers: usize) -> Self {
        let state = Arc::new((Mutex::new(PoolState { gen: 0, shutdown: false, job: None, active_workers: 0 }), Condvar::new(), Condvar::new()));
        let mut handles = Vec::with_capacity(n_workers);
        for wid in 0..n_workers {
            let st = Arc::clone(&state);
            handles.push(std::thread::spawn(move || {
                let mut buf = AlignedBuf::new(RUN * PAGE);
                let mut my_gen = 0u64;
                loop {
                    let job_ptr = {
                        let (lk, cv_work, _) = &*st;
                        let mut g = lk.lock().unwrap();
                        while g.gen == my_gen && !g.shutdown { g = cv_work.wait(g).unwrap(); }
                        if g.shutdown { return; }
                        my_gen = g.gen;
                        if wid >= g.active_workers { continue; }
                        g.job.unwrap()
                    };
                    // SAFETY: `job_ptr` points to a stack `Job` in `run()` that stays alive until `remaining == 0`.
                    let job = unsafe { &*job_ptr };
                    let files = unsafe { &*job.files };
                    let items = unsafe { &*job.items };
                    let runs = unsafe { &*job.runs };
                    loop {
                        let k = job.next.fetch_add(1, Ordering::Relaxed);
                        let Some(&r) = runs.get(k) else { break };
                        exec_run(&files[r.file as usize], r, items, job.row_bytes, job.out, &mut buf);
                    }
                    if job.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                        let (lk, _, cv_done) = &*st;
                        let _g = lk.lock().unwrap();
                        cv_done.notify_one();
                    }
                }
            }));
        }
        Self { state, n_workers, handles, dispatch_lock: Mutex::new(()) }
    }

    fn run(&self, files: &Vec<File>, items: &[Item], runs: &[Run], row_bytes: usize, out: OutPtr) {
        let _dl = self.dispatch_lock.lock().unwrap();
        let nw = self.n_workers.min(runs.len()).max(1);
        let job = Job {
            files: files as *const _,
            items: items as *const _,
            runs: runs as *const _,
            row_bytes,
            out,
            next: AtomicUsize::new(0),
            remaining: AtomicUsize::new(nw),
        };
        let (lk, cv_work, cv_done) = &*self.state;
        {
            let mut g = lk.lock().unwrap();
            g.job = Some(&job as *const _);
            g.active_workers = nw;
            g.gen += 1;
            cv_work.notify_all();
        }
        {
            let mut g = lk.lock().unwrap();
            while job.remaining.load(Ordering::Acquire) != 0 { g = cv_done.wait(g).unwrap(); }
            g.job = None;
        }
    }
}

impl Drop for DecodePool {
    fn drop(&mut self) {
        let (lk, cv_work, _) = &*self.state;
        {
            let mut g = lk.lock().unwrap();
            g.shutdown = true;
            cv_work.notify_all();
        }
        for h in self.handles.drain(..) { let _ = h.join(); }
    }
}

#[inline]
fn exec_run(file: &File, r: Run, items: &[Item], row_bytes: usize, out: OutPtr, buf: &mut AlignedBuf) {
    let b = buf.slice(r.np * PAGE);
    let mut got = 0usize;
    while got < b.len() {
        let m = file.read_at(&mut b[got..], (r.p0 * PAGE + got) as u64).expect("PLE NVMe pread");
        if m == 0 { break; }
        got += m;
    }
    let base_off = r.p0 * PAGE;
    for it in &items[r.lo..r.hi] {
        let a = it.addr - base_off;
        // SAFETY: every item has a disjoint `[it.dst, it.dst + row_bytes)` slice inside `out`.
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr().add(a), out.ptr().add(it.dst), row_bytes) };
    }
}

enum Backend {
    Direct { files: Vec<File>, pool: DecodePool },
    Mmap { files: Vec<File>, maps: Vec<Mmap>, dontneed: bool },
}

pub struct PleNvme {
    shards_file: Vec<u16>,
    shards_off: Vec<usize>,
    shards_start: Vec<i64>,
    shards_end: Vec<i64>,
    uniform_rows: i64,
    pub row_bytes: usize,
    pub mode: IoMode,
    backend: Backend,
    gathers: AtomicU64,
    rows_read: AtomicU64,
    pages_read: AtomicU64,
    io_ns: AtomicU64,
}

unsafe impl Send for PleNvme {}
unsafe impl Sync for PleNvme {}

impl PleNvme {
    pub fn open(meta: NgramShardsFp8) -> Self {
        let mode = io_mode();
        let mut files = Vec::with_capacity(meta.files.len());
        let mut n_direct = 0usize;
        for path in &meta.files {
            if mode == IoMode::Direct {
                match OpenOptions::new().read(true).custom_flags(crate::readahead::O_DIRECT).open(path) {
                    Ok(f) => { files.push(f); n_direct += 1; }
                    Err(_) => { files.push(File::open(path).unwrap_or_else(|e| panic!("PLE NVMe open {}: {e}", path.display()))); }
                }
            } else {
                files.push(File::open(path).unwrap_or_else(|e| panic!("PLE NVMe open {}: {e}", path.display())));
            }
        }
        let backend = match mode {
            IoMode::Direct => {
                let nw = decode_threads();
                eprintln!("[qwen] PLE NVMe: {} rows x {} FP8 ({:.2} GB) on disk, mode=direct (O_DIRECT {}/{} files, decode_threads={}, pf_threads={})",
                          meta.total_rows, meta.width, (meta.total_rows * meta.width) as f64 / 1e9, n_direct, files.len(), nw, prefill_threads());
                Backend::Direct { files, pool: DecodePool::new(nw) }
            }
            IoMode::Mmap | IoMode::MmapDontNeed => {
                extern "C" { fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32; }
                let maps: Vec<Mmap> = files.iter().map(|f| {
                    let m = unsafe { Mmap::map(f).expect("PLE mmap") };
                    unsafe { madvise(m.as_ptr() as *mut _, m.len(), 1 /* MADV_RANDOM */); }
                    m
                }).collect();
                eprintln!("[qwen] PLE NVMe: {} rows x {} FP8 ({:.2} GB) on disk, mode={} ({} files)",
                          meta.total_rows, meta.width, (meta.total_rows * meta.width) as f64 / 1e9, io_mode_name(mode), files.len());
                Backend::Mmap { files, maps, dontneed: mode == IoMode::MmapDontNeed }
            }
        };
        let uniform = meta.shards.iter().take(meta.shards.len().saturating_sub(1)).all(|s| s.rows == meta.uniform_rows);
        Self {
            shards_file: meta.shards.iter().map(|s| s.file as u16).collect(),
            shards_off: meta.shards.iter().map(|s| s.offset).collect(),
            shards_start: meta.shards.iter().map(|s| s.row_start).collect(),
            shards_end: meta.shards.iter().map(|s| s.row_start + s.rows).collect(),
            uniform_rows: if uniform { meta.uniform_rows } else { 0 },
            row_bytes: meta.width as usize,
            mode,
            backend,
            gathers: AtomicU64::new(0),
            rows_read: AtomicU64::new(0),
            pages_read: AtomicU64::new(0),
            io_ns: AtomicU64::new(0),
        }
    }

    #[inline]
    fn locate(&self, row: i64) -> (u16, usize) {
        let s = if self.uniform_rows > 0 {
            ((row / self.uniform_rows) as usize).min(self.shards_file.len() - 1)
        } else {
            self.shards_end.partition_point(|&end| end <= row)
        };
        let local = (row - self.shards_start[s]) as usize;
        (self.shards_file[s], self.shards_off[s] + local * self.row_bytes)
    }

    fn plan(&self, rows: &[i64]) -> (Vec<Item>, Vec<Run>, usize) {
        let rb = self.row_bytes;
        let mut items = Vec::with_capacity(rows.len());
        for (i, &r) in rows.iter().enumerate() {
            let (file, addr) = self.locate(r);
            items.push(Item { file, addr, dst: i * rb });
        }
        items.sort_unstable_by_key(|it| ((it.file as u64) << 48) | (it.addr as u64));
        let mut runs: Vec<Run> = Vec::with_capacity(items.len().min(65536));
        let mut total_pages = 0usize;
        for (k, it) in items.iter().enumerate() {
            let p0 = it.addr / PAGE;
            let p1 = (it.addr + rb - 1) / PAGE + 1;
            if let Some(last) = runs.last_mut() {
                if last.file == it.file {
                    let end = last.p0 + last.np;
                    if p0 <= end && p1.max(end) - last.p0 <= RUN {
                        let new_np = p1.max(end) - last.p0;
                        total_pages += new_np - last.np;
                        last.np = new_np;
                        last.hi = k + 1;
                        continue;
                    }
                }
            }
            let np = p1 - p0;
            total_pages += np;
            runs.push(Run { file: it.file, p0, np, lo: k, hi: k + 1 });
        }
        (items, runs, total_pages)
    }

    /// Gather `rows` (global FP8 row indices) into a flat byte buffer `[rows.len() * row_bytes]`.
    pub fn gather(&self, rows: &[i64]) -> Vec<u8> {
        let t0 = std::time::Instant::now();
        let rb = self.row_bytes;
        let mut out_buf = alloc_buf(rows.len() * rb);
        if rows.is_empty() { return out_buf; }
        let (items, runs, total_pages) = self.plan(rows);
        let out = OutPtr(out_buf.as_mut_ptr());
        match &self.backend {
            Backend::Direct { files, pool } => {
                if runs.len() <= 256 {
                    pool.run(files, &items, &runs, rb, out);
                } else {
                    let nt = prefill_threads().min(runs.len());
                    let next = AtomicUsize::new(0);
                    std::thread::scope(|sc| {
                        for _ in 0..nt {
                            let (files, items, runs, next) = (files, &items, &runs, &next);
                            sc.spawn(move || {
                                let mut buf = AlignedBuf::new(RUN * PAGE);
                                loop {
                                    let k = next.fetch_add(1, Ordering::Relaxed);
                                    let Some(&r) = runs.get(k) else { break };
                                    exec_run(&files[r.file as usize], r, items, rb, out, &mut buf);
                                }
                            });
                        }
                    });
                }
            }
            Backend::Mmap { files, maps, dontneed } => {
                extern "C" {
                    fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
                    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
                }
                for r in &runs {
                    let m = &maps[r.file as usize];
                    let off = r.p0 * PAGE;
                    let len = (r.np * PAGE).min(m.len().saturating_sub(off));
                    if len > 0 { unsafe { madvise(m.as_ptr().add(off) as *mut _, len, 3 /* MADV_WILLNEED */); } }
                }
                let nt = if runs.len() <= 256 { decode_threads() } else { prefill_threads() }.min(runs.len());
                let next = AtomicUsize::new(0);
                std::thread::scope(|sc| {
                    for _ in 0..nt {
                        let (maps, items, runs, next) = (maps, &items, &runs, &next);
                        sc.spawn(move || {
                            loop {
                                let k = next.fetch_add(1, Ordering::Relaxed);
                                let Some(&r) = runs.get(k) else { break };
                                let m = &maps[r.file as usize];
                                for it in &items[r.lo..r.hi] {
                                    unsafe { std::ptr::copy_nonoverlapping(m.as_ptr().add(it.addr), out.ptr().add(it.dst), rb) };
                                }
                            }
                        });
                    }
                });
                if *dontneed {
                    for r in &runs {
                        unsafe { posix_fadvise(files[r.file as usize].as_raw_fd(), (r.p0 * PAGE) as i64, (r.np * PAGE) as i64, 4 /* POSIX_FADV_DONTNEED */); }
                    }
                }
            }
        }
        let dt = t0.elapsed().as_nanos() as u64;
        self.gathers.fetch_add(1, Ordering::Relaxed);
        self.rows_read.fetch_add(rows.len() as u64, Ordering::Relaxed);
        self.pages_read.fetch_add(total_pages as u64, Ordering::Relaxed);
        self.io_ns.fetch_add(dt, Ordering::Relaxed);
        out_buf
    }

    pub fn stats(&self) -> (u64, u64, u64, u64) {
        (self.gathers.load(Ordering::Relaxed), self.rows_read.load(Ordering::Relaxed),
         self.pages_read.load(Ordering::Relaxed), self.io_ns.load(Ordering::Relaxed))
    }
}
