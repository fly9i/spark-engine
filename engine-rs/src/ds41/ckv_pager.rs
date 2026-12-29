// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Lossless NVMe-backed Paged-CKV manager for DeepSeek-V4.1-Flash (`DS41_KV_PAGED=1`).
//!
//! Architecture (0-ULP bit-exact, zero attention kernel changes, zero weight fine-tuning):
//! - `ikv` (200 B/tok) stays 100% resident in VMM `KvPool` so the sparse indexer runs at full GPU speed.
//! - `ckv` (720 B/tok) is paged in fixed 8-row pages (`2,304 B/page`, 1:1 with L20 `candidate_block_size = 8`)
//!   inside a shared GPU LRU cache (`DS41_KV_CACHE_MB`, default `512` MiB), backed by:
//!   1) an auto-sized Striped 200GbE Peer L2 RAM cache (`cache_mb / 2` per rank on `world > 1`),
//!   2) an unlinked per-rank `O_DIRECT` 7-in-4 compact swap file (`7 * 2,304 B` in `16 KiB`, 98.4% density), and
//!   3) mounted read-only `pcache` segment files (`s-<id>.seg`) with async coalesced 128 KiB streaming Warm-In.
//! - Fast path (`evicted_pages == 0`): `ds41_ckv_remap_idx_ex` runs in place asynchronously with ZERO CPU sync.
//! - Miss path (`evicted_pages > 0`): single-sync GPU miss compaction -> overlapped Peer-L2 + `io_uring` batch
//!   read -> async pinned H2D scatter -> zero-sync pass-2 remap.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::CString;
use std::fs::File;
use std::os::unix::io::{AsRawFd, RawFd};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};

use crate::rtorch::{Device, Kind, Tensor};
use super::kern::{self, CKV_PACKED_BYTES, CKV_PAGE_BYTES, CKV_PAGE_ROWS, Event, HostBuf, KvIoReq};

const PAGE_SHIFT: u32 = 3; // 8 rows per page
const MAX_MISS_BATCH: usize = 4096;
const IO_PAGE_BYTES: usize = 4096;
const SWAP_SB_PAGES: usize = 7; // 7 * 2,304 B = 16,128 B packed into 16,384 B (4x 4 KiB)
const SWAP_SB_BYTES: u64 = 16_384;
const WARM_IN_CHUNK: usize = 2048;
const H2D_RING_SLOTS: usize = 8;
const INLINE_MISS_PAGES: usize = 64;
const LRU_SYNC_WINDOW: usize = 4096;

pub fn enabled() -> bool { std::env::var("DS41_KV_PAGED").as_deref() == Ok("1") }

pub fn cache_mb() -> usize {
    std::env::var("DS41_KV_CACHE_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(512).max(16)
}

/// Auto-sized per-rank Striped Peer L2 RAM budget (`cache_mb / 2` on `world > 1`, `0` on `world == 1`).
pub fn peer_l2_bytes(world: usize) -> usize {
    if world <= 1 { 0 } else { (cache_mb() / 2) << 20 }
}

pub fn swap_dir() -> PathBuf {
    std::env::var("DS41_PCACHE_DIR")
        .ok()
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
}

/// Raise Linux soft `RLIMIT_NOFILE` up to `min(rlim_max, 65536)` so lazy `pcache` segment FDs never hit `EMFILE`.
fn raise_nofile_limit() {
    #[cfg(target_os = "linux")]
    {
        #[repr(C)]
        struct Rlimit { rlim_cur: u64, rlim_max: u64 }
        extern "C" {
            fn getrlimit(resource: i32, rlim: *mut Rlimit) -> i32;
            fn setrlimit(resource: i32, rlim: *const Rlimit) -> i32;
        }
        let mut rl = Rlimit { rlim_cur: 0, rlim_max: 0 };
        if unsafe { getrlimit(7, &mut rl) } == 0 {
            let target = rl.rlim_max.min(65536);
            if rl.rlim_cur < target {
                rl.rlim_cur = target;
                let _ = unsafe { setrlimit(7, &rl) };
            }
        }
    }
}

/// Telemetry counters exposed to Prometheus (`spark_ckv_paged_*`).
pub struct PagerStats {
    pub fast_hit_calls: AtomicU64,
    pub miss_calls: AtomicU64,
    pub pages_read: AtomicU64,
    pub pages_written: AtomicU64,
    pub evictions: AtomicU64,
    pub ssd_read_bytes: AtomicU64,
    pub ssd_write_bytes: AtomicU64,
}

static STATS: PagerStats = PagerStats {
    fast_hit_calls: AtomicU64::new(0),
    miss_calls: AtomicU64::new(0),
    pages_read: AtomicU64::new(0),
    pages_written: AtomicU64::new(0),
    evictions: AtomicU64::new(0),
    ssd_read_bytes: AtomicU64::new(0),
    ssd_write_bytes: AtomicU64::new(0),
};

pub fn stats() -> &'static PagerStats { &STATS }

/// Read-only backing descriptor for one restored `pcache` segment (`s-<id>.seg`).
#[derive(Clone)]
pub struct PcacheSegBacking { pub file: Arc<File>, pub ckv_off: u64, pub n_rows: u32 }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PageKey { store: u16, src_idx: u8, page_id: u32 }

#[derive(Clone, Copy, Debug)]
enum PageBack {
    None,
    /// Immutable write-once 16 KiB super-block holding up to 7 packed `2,304 B` pages (`sub in 0..7`).
    Swap { sb: u32, sub: u8 },
    PcacheSeg { seg_idx: u16, rel_row: u16 },
}

#[derive(Clone, Copy, Debug)]
struct SlotMeta { owner: Option<PageKey>, pin: u16, dirty: bool, ref_count: u8 }

const EMPTY_SLOT: SlotMeta = SlotMeta { owner: None, pin: 0, dirty: false, ref_count: 0 };

#[inline]
fn aligned_io_spec(fd: i32, byte_off: u64) -> (i32, u32, u64, u32) {
    let aligned = byte_off & !(IO_PAGE_BYTES as u64 - 1);
    let slice_off = (byte_off - aligned) as u32;
    let io_len = if (slice_off as usize) + CKV_PAGE_BYTES <= IO_PAGE_BYTES { IO_PAGE_BYTES } else { 2 * IO_PAGE_BYTES } as u32;
    (fd, io_len, aligned, slice_off)
}

/// Emit `1..=2` 4K/8K `IORING_OP_WRITE_FIXED` ops packing `count` (`1..=7`) contiguous `2,304 B` pages
/// directly from `buf_ptr` into super-block `sb` (`sb * 16,384`).
#[inline]
fn push_sb_write_reqs(io_reqs: &mut Vec<KvIoReq>, sb: u32, count: usize, buf_ptr: *mut u8) {
    let (total, sb_off) = (count * CKV_PAGE_BYTES, (sb as u64) * SWAP_SB_BYTES);
    let first = total.min(8192);
    io_reqs.push(KvIoReq {
        fd: -1, io_len: if first <= 4096 { 4096 } else { 8192 },
        file_off: sb_off, slice_off: 0, copy_len: first as u32, buf: buf_ptr,
    });
    if total > 8192 {
        let rem = total - 8192;
        io_reqs.push(KvIoReq {
            fd: -1, io_len: if rem <= 4096 { 4096 } else { 8192 },
            file_off: sb_off + 8192, slice_off: 0, copy_len: rem as u32, buf: unsafe { buf_ptr.add(8192) },
        });
    }
}

struct StoreSrcState {
    ratio: i64,
    max_pages: usize,
    pt_host: Vec<i32>,
    pt_dev: Tensor,
    backing: Vec<PageBack>,
    pcache_segs: Vec<PcacheSegBacking>,
    evicted_pages: usize,
    committed_rows: i64,
    written_rows: i64,
    gen: u64,
    l2_populated: bool,
}

impl StoreSrcState {
    fn new(ratio: i64, max_tokens: i64, dev: Device) -> Self {
        let max_rows = ((max_tokens + ratio - 1) / ratio).max(CKV_PAGE_ROWS) as usize;
        let max_pages = max_rows.div_ceil(CKV_PAGE_ROWS as usize) + 16;
        Self {
            ratio, max_pages,
            pt_host: vec![-1i32; max_pages],
            pt_dev: Tensor::full([max_pages as i64], -1i64, (Kind::Int, dev)),
            backing: vec![PageBack::None; max_pages],
            pcache_segs: Vec::new(),
            evicted_pages: 0, committed_rows: 0, written_rows: 0, gen: 0, l2_populated: false,
        }
    }

    #[inline]
    fn can_evict_page(&self, pg: u32) -> bool { ((pg as i64) + 1) * CKV_PAGE_ROWS <= self.committed_rows }

    #[inline]
    fn io_spec(&self, pg: u32) -> Option<(i32, u32, u64, u32)> {
        match self.backing[pg as usize] {
            PageBack::None => None,
            PageBack::Swap { sb, sub } => Some(aligned_io_spec(-1, (sb as u64) * SWAP_SB_BYTES + (sub as u64) * (CKV_PAGE_BYTES as u64))),
            PageBack::PcacheSeg { seg_idx, rel_row } => {
                let seg = &self.pcache_segs[seg_idx as usize];
                Some(aligned_io_spec(seg.file.as_raw_fd(), seg.ckv_off + (rel_row as u64) * (CKV_PACKED_BYTES as u64)))
            }
        }
    }

    #[inline]
    fn nvme_req(&self, pg: u32, buf: *mut u8) -> KvIoReq {
        let (fd, io_len, file_off, slice_off) = self.io_spec(pg).unwrap_or_else(|| {
            panic!("ckv_pager: missing page {pg} has no backing [written={}, comm={}, ev={}, gen={}]",
                self.written_rows, self.committed_rows, self.evicted_pages, self.gen)
        });
        KvIoReq { fd, io_len, file_off, slice_off, copy_len: CKV_PAGE_BYTES as u32, buf }
    }
}

/// Safe wrapper around `Ds41KvUring` (`SINGLE_ISSUER | DEFER_TASKRUN`).
pub struct KvUringHandle(*mut std::ffi::c_void);
unsafe impl Send for KvUringHandle {}

impl KvUringHandle {
    pub fn open(path: &Path, unlink_on_open: bool, qd: i32, slot_bytes: usize) -> Result<Self, String> {
        let cpath = CString::new(path.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
        let p = unsafe { kern::ds41_kv_uring_open(cpath.as_ptr(), i32::from(unlink_on_open), qd, slot_bytes) };
        if p.is_null() { Err(format!("ds41_kv_uring_open({}) failed", path.display())) } else { Ok(Self(p)) }
    }

    pub fn open_dup_fd(fd: RawFd, qd: i32, slot_bytes: usize) -> Result<Self, String> {
        let p = unsafe { kern::ds41_kv_uring_open_fd(fd, qd, slot_bytes) };
        if p.is_null() { Err(format!("ds41_kv_uring_open_fd({fd}) failed")) } else { Ok(Self(p)) }
    }

    pub fn backing_fd(&self) -> RawFd { unsafe { kern::ds41_kv_uring_backing_fd(self.0) } }
    pub fn using_uring(&self) -> bool { unsafe { kern::ds41_kv_uring_using_uring(self.0) != 0 } }

    pub fn read_batch(&self, reqs: &[KvIoReq]) -> Result<(), i32> {
        if reqs.is_empty() { return Ok(()); }
        let rc = unsafe { kern::ds41_kv_uring_read_batch(self.0, reqs.as_ptr(), reqs.len()) };
        if rc == 0 { Ok(()) } else { Err(rc) }
    }

    pub fn write_batch(&self, reqs: &[KvIoReq]) -> Result<(), i32> {
        if reqs.is_empty() { return Ok(()); }
        let rc = unsafe { kern::ds41_kv_uring_write_batch(self.0, reqs.as_ptr(), reqs.len()) };
        if rc == 0 { Ok(()) } else { Err(rc) }
    }
}

impl Drop for KvUringHandle {
    fn drop(&mut self) {
        if !self.0.is_null() { unsafe { kern::ds41_kv_uring_close(self.0); } self.0 = std::ptr::null_mut(); }
    }
}

struct BgWarmReq {
    store: u16,
    src_idx: u8,
    gen: u64,
    pages: Vec<u32>,
    specs: Vec<(i32, u32, u64, u32)>,
    _keep_files: Vec<Arc<File>>,
}

struct BgWarmDone { store: u16, src_idx: u8, gen: u64, orig_pages: usize, pages: Vec<u32>, bytes: Vec<u8> }

/// Pure read-only background `io_uring` Warm-In worker: coalesces contiguous `pcache` `.seg` runs into 128 KiB
/// registered fixed-buffer `READ_FIXED` ops and executes them in a single `read_batch` call.
fn run_warm_worker(dup_fd: RawFd, rx: mpsc::Receiver<BgWarmReq>, tx: mpsc::Sender<BgWarmDone>) {
    const CHUNK: u64 = 128 * 1024;
    let Ok(uring) = KvUringHandle::open_dup_fd(dup_fd, 16, CHUNK as usize) else { return; };
    for req in rx {
        let np = req.pages.len();
        let mut bytes = vec![0u8; np * CKV_PAGE_BYTES];
        let (mut io_reqs, mut i) = (Vec::new(), 0usize);
        while i < np {
            let (fd0, io0, foff0, soff0) = req.specs[i];
            let raw0 = foff0 + soff0 as u64;
            let mut j = i + 1;
            while j < np {
                let (fdj, _, foffj, soffj) = req.specs[j];
                if fdj == fd0 && (foffj + soffj as u64) == raw0 + ((j - i) * CKV_PAGE_BYTES) as u64 { j += 1; } else { break; }
            }
            if j - i >= 2 {
                let req_end = raw0 + ((j - i) * CKV_PAGE_BYTES) as u64;
                let (mut off, end) = (raw0 & !(IO_PAGE_BYTES as u64 - 1), (req_end + IO_PAGE_BYTES as u64 - 1) & !(IO_PAGE_BYTES as u64 - 1));
                while off < end {
                    let io_len = (end - off).min(CHUNK);
                    let (lo, hi) = (off.max(raw0), (off + io_len).min(req_end));
                    io_reqs.push(KvIoReq {
                        fd: fd0, io_len: io_len as u32, file_off: off, slice_off: (lo - off) as u32, copy_len: (hi - lo) as u32,
                        buf: unsafe { bytes.as_mut_ptr().add(i * CKV_PAGE_BYTES + (lo - raw0) as usize) },
                    });
                    off += io_len;
                }
            } else {
                io_reqs.push(KvIoReq {
                    fd: fd0, io_len: io0, file_off: foff0, slice_off: soff0,
                    copy_len: CKV_PAGE_BYTES as u32, buf: unsafe { bytes.as_mut_ptr().add(i * CKV_PAGE_BYTES) },
                });
            }
            i = j;
        }
        let ok = uring.read_batch(&io_reqs).is_ok();
        if ok { STATS.ssd_read_bytes.fetch_add(io_reqs.iter().map(|r| r.io_len as u64).sum(), Ordering::Relaxed); }
        let (pages, bytes) = if ok { (req.pages, bytes) } else { (Vec::new(), Vec::new()) };
        let _ = tx.send(BgWarmDone { store: req.store, src_idx: req.src_idx, gen: req.gen, orig_pages: np, pages, bytes });
    }
}

/// Shared GPU LRU + Striped Peer L2 + NVMe `io_uring` Paged-CKV manager for one rank.
pub struct CkvPager {
    dev: Device,
    kv_srcs: Vec<usize>,
    src_map: HashMap<usize, usize>,
    cand_src_idx: Option<usize>,
    num_slots: usize,
    cache: Tensor,
    lru_touch_dev: Tensor,
    lru_touch_host: Vec<u32>,
    lru_win_host: HostBuf,
    touch_epoch: u32,
    step_start_touch_epoch: u32,
    mark_epoch: u32,
    miss_mark_dev: Tensor,
    miss_buf_dev: Tensor,
    miss_buf_host: HostBuf,
    io_stage_host: HostBuf,
    io_stage_dev: Tensor,
    h2d_ring: Vec<(HostBuf, Event)>,
    h2d_ring_idx: usize,
    sync_ev: Event,
    slots: Vec<SlotMeta>,
    free_slots: Vec<i32>,
    clock_hand: usize,
    step_pins: Vec<i32>,
    stores: Vec<Vec<StoreSrcState>>,
    swap_sb_live: Vec<u8>,
    swap_sb_free: Vec<u32>,
    fg_uring: KvUringHandle,
    warm_tx: Option<mpsc::Sender<BgWarmReq>>,
    warm_rx: Option<mpsc::Receiver<BgWarmDone>>,
    warm_in_flight: usize,
    warm_in_pages: usize,
    warm_queue: VecDeque<BgWarmReq>,
    warm_thread: Option<std::thread::JoinHandle<()>>,
    peer_l2: Option<Arc<super::ckv_peer::CkvPeerL2>>,
}

impl CkvPager {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dev: Device, rank: usize, n_stores: usize, kv_srcs: &[usize], compress: &[i64],
        cand_source: i64, max_tokens: i64, cache_bytes: usize, swap_dir: &Path,
    ) -> Result<Self, String> {
        raise_nofile_limit();
        let num_slots = cache_bytes.max(4096 * CKV_PAGE_BYTES) / CKV_PAGE_BYTES;
        let cache = Tensor::zeros([(num_slots as i64) * CKV_PAGE_ROWS, CKV_PACKED_BYTES], (Kind::Uint8, dev));
        let lru_touch_dev = Tensor::zeros([num_slots as i64], (Kind::Int, dev));
        let src_map: HashMap<usize, usize> = kv_srcs.iter().enumerate().map(|(i, &s)| (s, i)).collect();
        let cand_src_idx = (cand_source >= 0).then(|| src_map.get(&(cand_source as usize)).copied()).flatten();

        let mut max_pages_any = 1usize;
        let stores: Vec<Vec<StoreSrcState>> = (0..n_stores).map(|_| {
            kv_srcs.iter().map(|&s| {
                let st = StoreSrcState::new(compress[s].max(1), max_tokens, dev);
                max_pages_any = max_pages_any.max(st.max_pages);
                st
            }).collect()
        }).collect();

        let stage_bytes = 512 * CKV_PAGE_BYTES;
        let _ = std::fs::create_dir_all(swap_dir);
        let swap_path = swap_dir.join(format!(".spark-ckv-swap-r{rank}-{}.bin", std::process::id()));
        let fg_uring = KvUringHandle::open(&swap_path, true, 256, 8192)?;
        let dup_fd = fg_uring.backing_fd();
        let (tx_cmd, rx_cmd) = mpsc::channel();
        let (tx_done, rx_done) = mpsc::channel();
        let warm_thread = std::thread::Builder::new()
            .name(format!("ckv-warm-r{rank}"))
            .spawn(move || run_warm_worker(dup_fd, rx_cmd, tx_done))
            .ok();

        eprintln!(
            "[ds41-ckv-pager] rank{rank} ready: {:.1} MiB shared GPU LRU ({num_slots} slots = {:.2}M hot rows, swap=7-in-4), stores={n_stores}, io_uring={}",
            (num_slots * CKV_PAGE_BYTES) as f64 / (1024.0 * 1024.0),
            (num_slots as f64 * CKV_PAGE_ROWS as f64) / 1e6,
            if fg_uring.using_uring() { "on" } else { "fallback" }
        );

        Ok(Self {
            dev, kv_srcs: kv_srcs.to_vec(), src_map, cand_src_idx, num_slots, cache, lru_touch_dev,
            lru_touch_host: vec![0u32; num_slots], lru_win_host: HostBuf::new(LRU_SYNC_WINDOW * 4),
            touch_epoch: 1, step_start_touch_epoch: 0, mark_epoch: 1,
            miss_mark_dev: Tensor::zeros([max_pages_any as i64], (Kind::Int, dev)),
            miss_buf_dev: Tensor::zeros([(1 + MAX_MISS_BATCH) as i64], (Kind::Int, dev)),
            miss_buf_host: HostBuf::new((1 + MAX_MISS_BATCH) * 4),
            io_stage_host: HostBuf::new(stage_bytes),
            io_stage_dev: Tensor::empty([stage_bytes as i64], (Kind::Uint8, dev)),
            h2d_ring: (0..H2D_RING_SLOTS).map(|_| (HostBuf::new(stage_bytes), Event::new())).collect(),
            h2d_ring_idx: 0, sync_ev: Event::new(),
            slots: vec![EMPTY_SLOT; num_slots], free_slots: (0..num_slots as i32).rev().collect(),
            clock_hand: 0, step_pins: Vec::with_capacity(4096), stores,
            swap_sb_live: Vec::new(), swap_sb_free: Vec::new(), fg_uring,
            warm_tx: Some(tx_cmd), warm_rx: Some(rx_done), warm_in_flight: 0, warm_in_pages: 0,
            warm_queue: VecDeque::new(), warm_thread, peer_l2: None,
        })
    }

    pub fn attach_peer_l2(&mut self, l2: Arc<super::ckv_peer::CkvPeerL2>) { self.peer_l2 = Some(l2); }
    pub fn cache_bytes(&self) -> usize { self.num_slots * CKV_PAGE_BYTES }
    pub fn using_uring(&self) -> bool { self.fg_uring.using_uring() }

    #[inline]
    fn src_idx(&self, src: usize) -> usize { *self.src_map.get(&src).unwrap_or_else(|| panic!("ckv_pager: unknown KV source {src}")) }
    #[inline]
    fn init_ref(&self, src_i: usize) -> u8 { if self.cand_src_idx == Some(src_i) { 2 } else { 1 } }

    #[inline]
    fn next_mark_epoch(&mut self) -> u32 {
        self.mark_epoch = self.mark_epoch.wrapping_add(1);
        if self.mark_epoch == 0 { let _ = self.miss_mark_dev.zero_(); self.mark_epoch = 1; }
        self.mark_epoch
    }

    #[inline]
    fn next_touch_epoch(&mut self) -> u32 {
        self.touch_epoch = self.touch_epoch.wrapping_add(1);
        if self.touch_epoch == 0 {
            let _ = self.lru_touch_dev.zero_();
            self.lru_touch_host.fill(0);
            self.touch_epoch = 1;
            self.step_start_touch_epoch = 1;
        }
        if self.step_start_touch_epoch == 0 { self.step_start_touch_epoch = self.touch_epoch; }
        self.touch_epoch
    }

    #[inline]
    fn alloc_swap_sb(&mut self, live: u8) -> u32 {
        if let Some(sb) = self.swap_sb_free.pop() { self.swap_sb_live[sb as usize] = live; sb }
        else { let sb = self.swap_sb_live.len() as u32; self.swap_sb_live.push(live); sb }
    }

    #[inline]
    fn release_swap_back(&mut self, back: PageBack) {
        if let PageBack::Swap { sb, .. } = back {
            let live = &mut self.swap_sb_live[sb as usize];
            debug_assert!(*live > 0, "double free of swap super-block {sb}");
            *live -= 1;
            if *live == 0 { self.swap_sb_free.push(sb); }
        }
    }

    #[inline]
    fn next_h2d_slot(&mut self) -> usize {
        let i = self.h2d_ring_idx;
        self.h2d_ring_idx = (i + 1) % self.h2d_ring.len();
        self.h2d_ring[i].1.sync();
        i
    }

    #[inline]
    fn pin_step(&mut self, slot: i32) {
        let s = slot as usize;
        self.slots[s].pin = self.slots[s].pin.saturating_add(1);
        if let Some(key) = self.slots[s].owner {
            self.slots[s].ref_count = self.slots[s].ref_count.max(self.init_ref(key.src_idx as usize));
        }
        self.step_pins.push(slot);
    }

    fn update_pt_dev(&self, store: usize, src_i: usize, pages: &[i32], slots: &[i32]) {
        if pages.is_empty() { return; }
        let (p_dev, s_dev) = (kern::upload_i32_vec(pages, self.dev), kern::upload_i32_vec(slots, self.dev));
        kern::ckv_pt_update(&self.stores[store][src_i].pt_dev, &p_dev, &s_dev, pages.len() as i32);
    }

    /// Gather up to 512 GPU slots into `self.io_stage_host` and sync once.
    fn gather_slots_d2h(&self, slots: &[i32]) -> &[u8] {
        let sl_dev = kern::upload_i32_vec(slots, self.dev);
        kern::ckv_gather_pages(&self.cache, &self.io_stage_dev, &sl_dev, slots.len() as i32);
        let bytes = slots.len() * CKV_PAGE_BYTES;
        kern::d2h(&mut self.io_stage_host.bytes()[..bytes], self.io_stage_dev.data_ptr());
        self.sync_ev.record();
        self.sync_ev.sync();
        &self.io_stage_host.bytes()[..bytes]
    }

    /// Async pinned H2D + GPU scatter of `slots.len()` pages already staged in `h2d_ring[h_slot]`.
    fn upload_h2d_scatter(&mut self, h_slot: usize, slots: &[i32]) {
        kern::h2d(self.io_stage_dev.data_ptr(), &self.h2d_ring[h_slot].0.bytes()[..slots.len() * CKV_PAGE_BYTES]);
        self.h2d_ring[h_slot].1.record();
        let sl_dev = kern::upload_i32_vec(slots, self.dev);
        kern::ckv_scatter_pages(&self.io_stage_dev, &self.cache, &sl_dev, slots.len() as i32);
    }

    #[inline]
    fn evict_slot(&mut self, slot: i32, key: PageKey, mark_l2: bool, clear_by_ss: &mut HashMap<(usize, usize), Vec<i32>>) {
        let (s, si) = (key.store as usize, key.src_idx as usize);
        let st = &mut self.stores[s][si];
        st.pt_host[key.page_id as usize] = -1;
        st.evicted_pages += 1;
        if mark_l2 { st.l2_populated = true; }
        clear_by_ss.entry((s, si)).or_default().push(key.page_id as i32);
        self.slots[slot as usize] = EMPTY_SLOT;
        self.free_slots.push(slot);
        STATS.evictions.fetch_add(1, Ordering::Relaxed);
    }

    /// Scatter `pages` already staged in `h2d_ring[h_slot]` into freshly popped GPU slots and update `pt_dev`.
    fn scatter_install_h2d(&mut self, h_slot: usize, pages: &[(usize, u32)], src_i: usize, pin: bool) {
        let init_r = self.init_ref(src_i);
        let mut all_sls = Vec::with_capacity(pages.len());
        let mut by_store: HashMap<usize, (Vec<i32>, Vec<i32>)> = HashMap::new();
        for &(store, pg) in pages {
            let slot = self.free_slots.pop().expect("free slot");
            let st = &mut self.stores[store][src_i];
            assert_eq!(st.pt_host[pg as usize], -1, "ckv_pager invariant: overwriting live pt_host[{pg}]");
            st.pt_host[pg as usize] = slot;
            st.evicted_pages = st.evicted_pages.saturating_sub(1);
            self.slots[slot as usize] = SlotMeta {
                owner: Some(PageKey { store: store as u16, src_idx: src_i as u8, page_id: pg }),
                pin: 0, dirty: false, ref_count: init_r,
            };
            if pin { self.pin_step(slot); }
            all_sls.push(slot);
            let e = by_store.entry(store).or_default();
            e.0.push(pg as i32); e.1.push(slot);
        }
        self.upload_h2d_scatter(h_slot, &all_sls);
        for (store, (pgs, sls)) in by_store { self.update_pt_dev(store, src_i, &pgs, &sls); }
    }

    pub fn end_step(&mut self) {
        for slot in self.step_pins.drain(..) {
            self.slots[slot as usize].pin = self.slots[slot as usize].pin.saturating_sub(1);
        }
        self.step_start_touch_epoch = 0;
        if self.warm_in_flight > 0 || !self.warm_queue.is_empty() { self.poll_warm_done(); }
    }

    /// Monotonically advance committed token position without truncating ahead-written encoder pages (`prefill_ced_group`).
    pub fn commit_pos_monotonic(&mut self, store: usize, new_pos: i64) {
        for src_i in 0..self.kv_srcs.len() {
            let st = &mut self.stores[store][src_i];
            st.committed_rows = st.committed_rows.max((new_pos / st.ratio).max(0).min(st.written_rows));
        }
        if !self.warm_queue.is_empty() { self.pump_warm_queue(); }
    }

    fn reclaim_pages(&mut self, store: usize, src_i: usize, from_pg: usize, to_pg: usize) {
        let lim = to_pg.min(self.stores[store][src_i].max_pages);
        let mut clear_pgs = Vec::new();
        for pg in from_pg..lim {
            let (slot, back) = (self.stores[store][src_i].pt_host[pg], self.stores[store][src_i].backing[pg]);
            if slot < 0 && matches!(back, PageBack::None) { continue; }
            if slot >= 0 {
                self.slots[slot as usize] = EMPTY_SLOT;
                self.free_slots.push(slot);
                self.stores[store][src_i].pt_host[pg] = -1;
                clear_pgs.push(pg as i32);
            } else {
                self.stores[store][src_i].evicted_pages = self.stores[store][src_i].evicted_pages.saturating_sub(1);
            }
            self.stores[store][src_i].backing[pg] = PageBack::None;
            self.release_swap_back(back);
        }
        if !clear_pgs.is_empty() {
            let neg = vec![-1i32; clear_pgs.len()];
            self.update_pt_dev(store, src_i, &clear_pgs, &neg);
        }
    }

    /// Commit `new_pos` and reclaim any speculative tail pages strictly beyond `new_pos`.
    pub fn commit_and_truncate(&mut self, store: usize, new_pos: i64) {
        for src_i in 0..self.kv_srcs.len() {
            let valid_rows = (new_pos / self.stores[store][src_i].ratio).max(0);
            let keep_pages = ((valid_rows + CKV_PAGE_ROWS - 1) / CKV_PAGE_ROWS) as usize;
            let old_pages = ((self.stores[store][src_i].written_rows + CKV_PAGE_ROWS - 1) / CKV_PAGE_ROWS).max(0) as usize;
            self.stores[store][src_i].committed_rows = valid_rows;
            if old_pages > keep_pages {
                self.warm_queue.retain(|r| r.store as usize != store);
                self.reclaim_pages(store, src_i, keep_pages, old_pages);
                let st = &mut self.stores[store][src_i];
                st.gen = st.gen.wrapping_add(1);
                st.l2_populated = false;
            }
            self.stores[store][src_i].written_rows = valid_rows;
        }
        if !self.warm_queue.is_empty() { self.pump_warm_queue(); }
    }

    /// Reset `store` while keeping committed prefix pages `< keep_tokens`.
    pub fn reset_store_keeping_prefix(&mut self, store: usize, keep_tokens: i64) {
        self.warm_queue.retain(|r| r.store as usize != store);
        let kt = keep_tokens.max(0);
        for src_i in 0..self.kv_srcs.len() {
            let keep_rows = kt / self.stores[store][src_i].ratio;
            let keep_pages = (keep_rows / CKV_PAGE_ROWS) as usize;
            let kept_rows = (keep_pages as i64) * CKV_PAGE_ROWS;
            let lim = self.stores[store][src_i].max_pages;
            self.reclaim_pages(store, src_i, keep_pages, lim);
            let st = &mut self.stores[store][src_i];
            let max_seg = (0..keep_pages.min(lim))
                .filter_map(|pg| match st.backing[pg] { PageBack::PcacheSeg { seg_idx, .. } => Some(seg_idx as usize + 1), _ => None })
                .max().unwrap_or(0);
            st.pcache_segs.truncate(max_seg);
            let old_written_pgs = (st.written_rows / CKV_PAGE_ROWS).max(0) as usize;
            let mut ev = 0usize;
            for pg in 0..keep_pages.min(lim) {
                let (sl, bk) = (st.pt_host[pg], st.backing[pg]);
                if pg < old_written_pgs {
                    assert!(sl >= 0 || !matches!(bk, PageBack::None), "ckv_pager invariant: hole at pg={pg} after reset");
                }
                if sl < 0 && !matches!(bk, PageBack::None) { ev += 1; }
            }
            st.evicted_pages = ev;
            st.committed_rows = kept_rows;
            st.written_rows = kept_rows;
            st.gen = st.gen.wrapping_add(1);
            st.l2_populated = false;
            if keep_pages > 0 && ev > 0 { self.enqueue_warm_in(store, src_i, keep_pages); }
        }
    }

    fn enqueue_warm_in(&mut self, store: usize, src_i: usize, end_pg: usize) {
        if self.warm_tx.is_none() || end_pg == 0 { return; }
        let st = &self.stores[store][src_i];
        let cold_pgs: Vec<u32> = (0..end_pg.min(st.max_pages))
            .filter(|&pg| st.pt_host[pg] < 0 && matches!(st.backing[pg], PageBack::PcacheSeg { .. }))
            .map(|pg| pg as u32)
            .collect();
        let queued: usize = self.warm_queue.iter().map(|r| r.pages.len()).sum();
        if cold_pgs.is_empty() || self.free_slots.len() < cold_pgs.len() + queued + self.warm_in_pages + self.num_slots / 6 {
            return;
        }
        let (gen, prioritize) = (st.gen, self.cand_src_idx == Some(src_i));
        let mut chunks = Vec::with_capacity(cold_pgs.len().div_ceil(WARM_IN_CHUNK));
        for ch in cold_pgs.chunks(WARM_IN_CHUNK) {
            let (mut pages, mut specs, mut keep_files, mut last_seg) = (Vec::with_capacity(ch.len()), Vec::with_capacity(ch.len()), Vec::new(), None);
            for &pg in ch {
                if let Some(spec) = st.io_spec(pg) {
                    if let PageBack::PcacheSeg { seg_idx, .. } = st.backing[pg as usize] {
                        if last_seg != Some(seg_idx) { keep_files.push(st.pcache_segs[seg_idx as usize].file.clone()); last_seg = Some(seg_idx); }
                    }
                    pages.push(pg); specs.push(spec);
                }
            }
            if !pages.is_empty() {
                chunks.push(BgWarmReq { store: store as u16, src_idx: src_i as u8, gen, pages, specs, _keep_files: keep_files });
            }
        }
        if prioritize { for req in chunks.into_iter().rev() { self.warm_queue.push_front(req); } }
        else { self.warm_queue.extend(chunks); }
        self.pump_warm_queue();
    }

    /// Mount read-only `pcache` segment files (`s-<id>.seg`) as cold NVMe backing starting at `start_row`.
    pub fn mount_pcache_segments(&mut self, store: usize, src: usize, start_row: usize, new_segs: Vec<PcacheSegBacking>) {
        let src_i = self.src_idx(src);
        assert!(start_row % CKV_PAGE_ROWS as usize == 0, "pcache start_row {start_row} unaligned");
        self.warm_queue.retain(|r| !(r.store as usize == store && r.src_idx as usize == src_i));
        if self.warm_in_flight > 0 { self.poll_warm_done(); }

        let total_new_rows: usize = new_segs.iter().map(|s| s.n_rows as usize).sum();
        let end_pg = (start_row + total_new_rows) / CKV_PAGE_ROWS as usize;
        let (mut row_cursor, mut clear_pgs, mut old_swaps) = (start_row, Vec::new(), Vec::new());
        {
            let st = &mut self.stores[store][src_i];
            for seg in new_segs {
                let (seg_idx, n_rows) = (st.pcache_segs.len() as u16, seg.n_rows as usize);
                assert!(n_rows % CKV_PAGE_ROWS as usize == 0, "pcache seg rows {n_rows} unaligned");
                st.pcache_segs.push(seg);
                for rel in (0..n_rows).step_by(CKV_PAGE_ROWS as usize) {
                    let pg = (row_cursor + rel) / CKV_PAGE_ROWS as usize;
                    assert!(pg < st.max_pages, "pcache segment exceeds pager max_pages");
                    let (old_slot, old_back) = (st.pt_host[pg], st.backing[pg]);
                    let was_ev = old_slot < 0 && !matches!(old_back, PageBack::None);
                    if old_slot >= 0 {
                        self.slots[old_slot as usize] = EMPTY_SLOT;
                        self.free_slots.push(old_slot);
                        st.pt_host[pg] = -1;
                        clear_pgs.push(pg as i32);
                    }
                    if matches!(old_back, PageBack::Swap { .. }) { old_swaps.push(old_back); }
                    st.backing[pg] = PageBack::PcacheSeg { seg_idx, rel_row: rel as u16 };
                    if !was_ev { st.evicted_pages += 1; }
                }
                row_cursor += n_rows;
            }
            st.committed_rows = st.committed_rows.max(row_cursor as i64);
            st.written_rows = st.written_rows.max(row_cursor as i64);
            st.gen = st.gen.wrapping_add(1);
            st.l2_populated = false;
        }
        for b in old_swaps { self.release_swap_back(b); }
        if !clear_pgs.is_empty() {
            let neg = vec![-1i32; clear_pgs.len()];
            self.update_pt_dev(store, src_i, &clear_pgs, &neg);
        }
        self.enqueue_warm_in(store, src_i, end_pg);
    }

    fn pump_warm_queue(&mut self) {
        let Some(tx) = self.warm_tx.as_ref() else { self.warm_queue.clear(); return; };
        let min_free = self.num_slots / 8;
        while self.warm_in_flight < 4 {
            if self.free_slots.len() < min_free + self.warm_in_pages { self.warm_queue.clear(); break; }
            let Some(mut req) = self.warm_queue.pop_front() else { break; };
            let st = &self.stores[req.store as usize][req.src_idx as usize];
            if req.gen != st.gen { continue; }
            let (mut keep_p, mut keep_s) = (Vec::with_capacity(req.pages.len()), Vec::with_capacity(req.specs.len()));
            for (pg, sp) in req.pages.into_iter().zip(req.specs.into_iter()) {
                let pgu = pg as usize;
                if pgu < st.max_pages && st.pt_host[pgu] < 0 && matches!(st.backing[pgu], PageBack::PcacheSeg { .. }) {
                    keep_p.push(pg); keep_s.push(sp);
                }
            }
            if keep_p.is_empty() { continue; }
            let np = keep_p.len();
            req.pages = keep_p; req.specs = keep_s;
            if tx.send(req).is_ok() { self.warm_in_flight += 1; self.warm_in_pages += np; }
            else { self.warm_queue.clear(); break; }
        }
    }

    fn poll_warm_done(&mut self) {
        let mut ready = Vec::new();
        if let Some(rx) = self.warm_rx.as_ref() {
            while let Ok(done) = rx.try_recv() {
                self.warm_in_flight = self.warm_in_flight.saturating_sub(1);
                self.warm_in_pages = self.warm_in_pages.saturating_sub(done.orig_pages);
                ready.push(done);
            }
        }
        let min_free = self.num_slots / 8;
        for done in ready {
            let (store, src_i) = (done.store as usize, done.src_idx as usize);
            if done.pages.is_empty() || done.gen != self.stores[store][src_i].gen { continue; }
            let keep: Vec<(usize, u32)> = done.pages.iter().enumerate()
                .filter(|&(_, &pg)| {
                    let st = &self.stores[store][src_i];
                    (pg as usize) < st.max_pages && st.pt_host[pg as usize] < 0 && !matches!(st.backing[pg as usize], PageBack::None)
                })
                .map(|(i, &pg)| (i, pg))
                .collect();
            for ch in keep.chunks(512) {
                if self.free_slots.len() < ch.len() + min_free { self.warm_queue.clear(); break; }
                let h_slot = self.next_h2d_slot();
                let mut pages = Vec::with_capacity(ch.len());
                for (k, &(src_k, pg)) in ch.iter().enumerate() {
                    self.h2d_ring[h_slot].0.as_mut()[k * CKV_PAGE_BYTES..(k + 1) * CKV_PAGE_BYTES]
                        .copy_from_slice(&done.bytes[src_k * CKV_PAGE_BYTES..(src_k + 1) * CKV_PAGE_BYTES]);
                    pages.push((store, pg));
                }
                self.scatter_install_h2d(h_slot, &pages, src_i, false);
            }
        }
        if !self.warm_queue.is_empty() { self.pump_warm_queue(); }
    }

    /// Promote a committed `pcache` segment as clean read-only backing without evicting resident GPU pages.
    pub fn promote_pcache_segment(&mut self, store: usize, src: usize, start_row: usize, seg: PcacheSegBacking) {
        let n_rows = seg.n_rows as usize;
        if start_row % CKV_PAGE_ROWS as usize != 0 || n_rows % CKV_PAGE_ROWS as usize != 0 { return; }
        let src_i = self.src_idx(src);
        if (start_row + n_rows) as i64 > self.stores[store][src_i].committed_rows { return; }
        let mut old_swaps = Vec::new();
        {
            let st = &mut self.stores[store][src_i];
            let seg_idx = st.pcache_segs.len() as u16;
            st.pcache_segs.push(seg);
            for rel in (0..n_rows).step_by(CKV_PAGE_ROWS as usize) {
                let pg = (start_row + rel) / CKV_PAGE_ROWS as usize;
                if pg >= st.max_pages { break; }
                let old_back = st.backing[pg];
                if matches!(old_back, PageBack::Swap { .. }) { old_swaps.push(old_back); }
                st.backing[pg] = PageBack::PcacheSeg { seg_idx, rel_row: rel as u16 };
                let sl = st.pt_host[pg];
                if sl >= 0 { self.slots[sl as usize].dirty = false; }
            }
        }
        for b in old_swaps { self.release_swap_back(b); }
    }

    /// Materialize logical rows `[row0 .. row0 + n_rows)` into a contiguous `[n_rows, 288]` GPU tensor.
    pub fn read_logical_range(&mut self, store: usize, src: usize, row0: i64, n_rows: i64) -> Tensor {
        if n_rows <= 0 { return Tensor::empty([0, CKV_PACKED_BYTES], (Kind::Uint8, self.dev)); }
        let src_i = self.src_idx(src);
        let (p0, p1) = ((row0 >> PAGE_SHIFT) as usize, ((row0 + n_rows - 1) >> PAGE_SHIFT) as usize);
        let n_pgs = p1 - p0 + 1;

        // GPU-DIRECT FAST PATH: all pages resident -> single async CUDA kernel, zero D2H/H2D/sync.
        let mut direct_slots = Vec::with_capacity(n_pgs);
        if (0..n_pgs).all(|i| { let sl = self.stores[store][src_i].pt_host[p0 + i]; if sl >= 0 { direct_slots.push(sl); true } else { false } }) {
            let out = Tensor::empty([n_rows, CKV_PACKED_BYTES], (Kind::Uint8, self.dev));
            let sl_dev = kern::upload_i32_vec(&direct_slots, self.dev);
            kern::ckv_read_rows(&self.cache, &out, &sl_dev, row0, n_rows as i32);
            return out;
        }

        let mut out_host = vec![0u8; n_pgs * CKV_PAGE_BYTES];
        let (mut gpu_slots, mut gpu_di, mut any_cold) = (Vec::new(), Vec::new(), false);
        for i in 0..n_pgs {
            let sl = self.stores[store][src_i].pt_host[p0 + i];
            if sl >= 0 { gpu_slots.push(sl); gpu_di.push(i); } else { any_cold = true; }
        }
        if any_cold {
            let st = &self.stores[store][src_i];
            let mut resolved = vec![false; n_pgs];
            if st.l2_populated {
                if let Some(l2) = &self.peer_l2 {
                    let l2_items: Vec<_> = (0..n_pgs).map(|i| (st.pt_host[p0 + i] < 0).then_some((store, src_i, (p0 + i) as u32, st.gen))).collect();
                    let fg = &self.fg_uring;
                    let mut loc_read = Vec::new();
                    let hits = l2.fetch_overlapped(&l2_items, &mut out_host, |miss_ks, dst_ptr| {
                        let reqs: Vec<KvIoReq> = miss_ks.iter().copied()
                            .filter(|&k| st.pt_host[p0 + k] < 0 && st.io_spec((p0 + k) as u32).is_some())
                            .map(|k| { loc_read.push(k); st.nvme_req((p0 + k) as u32, unsafe { dst_ptr.add(k * CKV_PAGE_BYTES) }) })
                            .collect();
                        if !reqs.is_empty() { fg.read_batch(&reqs).expect("ckv_pager: read_logical_range"); }
                    });
                    for k in 0..n_pgs { if hits[k] { resolved[k] = true; } }
                    for k in loc_read { resolved[k] = true; }
                }
            }
            let rem_reqs: Vec<KvIoReq> = (0..n_pgs)
                .filter(|&k| !resolved[k] && st.pt_host[p0 + k] < 0 && st.io_spec((p0 + k) as u32).is_some())
                .map(|k| st.nvme_req((p0 + k) as u32, unsafe { out_host.as_mut_ptr().add(k * CKV_PAGE_BYTES) }))
                .collect();
            if !rem_reqs.is_empty() { self.fg_uring.read_batch(&rem_reqs).expect("ckv_pager: read_logical_range"); }
        }
        for (sl, di) in gpu_slots.chunks(512).zip(gpu_di.chunks(512)) {
            let src_b = self.gather_slots_d2h(sl);
            for (j, &dst_i) in di.iter().enumerate() {
                out_host[dst_i * CKV_PAGE_BYTES..(dst_i + 1) * CKV_PAGE_BYTES]
                    .copy_from_slice(&src_b[j * CKV_PAGE_BYTES..(j + 1) * CKV_PAGE_BYTES]);
            }
        }
        let off = ((row0 & (CKV_PAGE_ROWS - 1)) as usize) * (CKV_PACKED_BYTES as usize);
        let len = (n_rows as usize) * (CKV_PACKED_BYTES as usize);
        Tensor::from_slice(&out_host[off..off + len]).to_device(self.dev).view([n_rows, CKV_PACKED_BYTES])
    }

    /// Refresh a bounded 4096-slot (16 KiB) slice of GPU-written `lru_touch_dev`.
    fn sync_lru_window(&mut self, start: usize) -> usize {
        let s = start % self.num_slots;
        let n = LRU_SYNC_WINDOW.min(self.num_slots - s);
        let dev_ptr = unsafe { (self.lru_touch_dev.data_ptr() as *const u8).add(s * 4) as *mut std::ffi::c_void };
        kern::d2h(&mut self.lru_win_host.as_mut()[..n * 4], dev_ptr);
        self.sync_ev.record();
        self.sync_ev.sync();
        for (k, b) in self.lru_win_host.bytes()[..n * 4].chunks_exact(4).enumerate() {
            let (idx, ep) = (s + k, u32::from_le_bytes(b.try_into().unwrap()));
            if ep != self.lru_touch_host[idx] {
                self.lru_touch_host[idx] = ep;
                if let Some(key) = self.slots[idx].owner {
                    self.slots[idx].ref_count = self.slots[idx].ref_count.max(self.init_ref(key.src_idx as usize));
                }
            }
        }
        n
    }

    fn ensure_free_slots(&mut self, need: usize) {
        if self.free_slots.len() >= need { return; }
        let mut clear_by_ss: HashMap<(usize, usize), Vec<i32>> = HashMap::new();
        let target = need.max(64).min(self.num_slots);
        let (mut dirty_batch, mut clean_l2_batch) = (Vec::new(), Vec::new());
        let (mut scanned, max_scan, mut win_rem) = (0usize, self.num_slots * 4, 0usize);
        while self.free_slots.len() < need && scanned < max_scan {
            if scanned > 0 && scanned % self.num_slots == 0 {
                self.evict_clean_into_l2(&mut clean_l2_batch, &mut clear_by_ss);
                self.flush_and_evict_dirty(&mut dirty_batch, &mut clear_by_ss);
                if self.free_slots.len() >= need { break; }
            }
            if win_rem == 0 { win_rem = self.sync_lru_window(self.clock_hand); }
            let idx = self.clock_hand;
            self.clock_hand = (self.clock_hand + 1) % self.num_slots;
            win_rem = win_rem.saturating_sub(1);
            scanned += 1;

            let meta = self.slots[idx];
            let Some(key) = meta.owner else { continue; };
            debug_assert_eq!(self.stores[key.store as usize][key.src_idx as usize].pt_host[key.page_id as usize], idx as i32);
            if meta.pin > 0 { continue; }
            if self.step_start_touch_epoch != 0 && self.lru_touch_host[idx] >= self.step_start_touch_epoch {
                self.slots[idx].ref_count = self.slots[idx].ref_count.max(self.init_ref(key.src_idx as usize));
                continue;
            }
            if !self.stores[key.store as usize][key.src_idx as usize].can_evict_page(key.page_id) { continue; }
            if meta.ref_count > 0 { self.slots[idx].ref_count -= 1; continue; }

            if !meta.dirty {
                let st = &self.stores[key.store as usize][key.src_idx as usize];
                assert!(!matches!(st.backing[key.page_id as usize], PageBack::None), "evicting clean slot without backing");
                if self.peer_l2.as_ref().is_some_and(|l2| l2.is_owner(key.store as usize, key.src_idx as usize, key.page_id)) {
                    clean_l2_batch.push((idx as i32, key, st.gen));
                    if clean_l2_batch.len() >= 256 || clean_l2_batch.len() + self.free_slots.len() >= target {
                        self.evict_clean_into_l2(&mut clean_l2_batch, &mut clear_by_ss);
                    }
                } else {
                    self.evict_slot(idx as i32, key, self.peer_l2.is_some(), &mut clear_by_ss);
                }
            } else {
                dirty_batch.push(idx as i32);
                if dirty_batch.len() >= 256 || (dirty_batch.len() + self.free_slots.len() >= target && scanned >= self.num_slots / 2) {
                    self.flush_and_evict_dirty(&mut dirty_batch, &mut clear_by_ss);
                }
            }
        }
        self.evict_clean_into_l2(&mut clean_l2_batch, &mut clear_by_ss);
        if self.free_slots.len() < need { self.flush_and_evict_dirty(&mut dirty_batch, &mut clear_by_ss); }
        for ((store, src_i), pgs) in clear_by_ss {
            let neg = vec![-1i32; pgs.len()];
            self.update_pt_dev(store, src_i, &pgs, &neg);
        }
        assert!(
            self.free_slots.len() >= need,
            "ckv_pager: exhausted GPU LRU cache (need {need}, free {}, total {}; increase DS41_KV_CACHE_MB)",
            self.free_slots.len(), self.num_slots
        );
    }

    fn evict_clean_into_l2(&mut self, batch: &mut Vec<(i32, PageKey, u64)>, clear_by_ss: &mut HashMap<(usize, usize), Vec<i32>>) {
        if batch.is_empty() { return; }
        for ch in batch.chunks(512) {
            let slots: Vec<i32> = ch.iter().map(|x| x.0).collect();
            let host_ptr = self.gather_slots_d2h(&slots).as_ptr();
            for (i, &(slot, key, gen)) in ch.iter().enumerate() {
                if let Some(l2) = &self.peer_l2 {
                    let sl = unsafe { std::slice::from_raw_parts(host_ptr.add(i * CKV_PAGE_BYTES), CKV_PAGE_BYTES) };
                    l2.put_if_owner(key.store as usize, key.src_idx as usize, key.page_id, gen, sl);
                }
                self.evict_slot(slot, key, true, clear_by_ss);
            }
        }
        batch.clear();
    }

    fn flush_and_evict_dirty(&mut self, dirty_slots: &mut Vec<i32>, clear_by_ss: &mut HashMap<(usize, usize), Vec<i32>>) {
        if dirty_slots.is_empty() { return; }
        for ch in dirty_slots.chunks(512) {
            let base_ptr = self.gather_slots_d2h(ch).as_ptr() as *mut u8;
            let mut io_reqs = Vec::with_capacity(ch.len().div_ceil(SWAP_SB_PAGES) * 2);
            for (sb_i, sb_slots) in ch.chunks(SWAP_SB_PAGES).enumerate() {
                let (sb, sb_base) = (self.alloc_swap_sb(sb_slots.len() as u8), sb_i * SWAP_SB_PAGES);
                for (sub, &slot) in sb_slots.iter().enumerate() {
                    let key = self.slots[slot as usize].owner.expect("dirty owner");
                    let st = &mut self.stores[key.store as usize][key.src_idx as usize];
                    if let Some(l2) = &self.peer_l2 {
                        let sl = unsafe { std::slice::from_raw_parts(base_ptr.add((sb_base + sub) * CKV_PAGE_BYTES), CKV_PAGE_BYTES) };
                        l2.put_if_owner(key.store as usize, key.src_idx as usize, key.page_id, st.gen, sl);
                        st.l2_populated = true;
                    }
                    let old_back = std::mem::replace(&mut st.backing[key.page_id as usize], PageBack::Swap { sb, sub: sub as u8 });
                    self.release_swap_back(old_back);
                }
                push_sb_write_reqs(&mut io_reqs, sb, sb_slots.len(), unsafe { base_ptr.add(sb_base * CKV_PAGE_BYTES) });
            }
            self.fg_uring.write_batch(&io_reqs).expect("ckv_pager: io_uring write_batch");
            STATS.pages_written.fetch_add(ch.len() as u64, Ordering::Relaxed);
            STATS.ssd_write_bytes.fetch_add(io_reqs.iter().map(|r| r.io_len as u64).sum(), Ordering::Relaxed);
            for &slot in ch {
                let key = self.slots[slot as usize].owner.expect("dirty owner");
                self.evict_slot(slot, key, false, clear_by_ss);
            }
        }
        dirty_slots.clear();
    }

    /// Write `lat` (`[ng, 288]` Uint8) into logical rows `[g0 .. g0 + ng)` of `(store, src)`.
    pub fn write_rows(&mut self, store: usize, src: usize, g0: i64, lat: &Tensor) {
        let ng = lat.size()[0];
        if ng <= 0 { return; }
        let src_i = self.src_idx(src);
        let (p0, p1) = ((g0 >> PAGE_SHIFT) as usize, ((g0 + ng - 1) >> PAGE_SHIFT) as usize);
        let n_pgs = p1 - p0 + 1;

        let (mut need_alloc, mut partial_cold) = (0usize, Vec::new());
        for i in 0..n_pgs {
            let pg = p0 + i;
            let sl = self.stores[store][src_i].pt_host[pg];
            if sl >= 0 {
                self.pin_step(sl);
            } else {
                need_alloc += 1;
                let pg_start = (pg as i64) * CKV_PAGE_ROWS;
                if !(g0 <= pg_start && g0 + ng >= pg_start + CKV_PAGE_ROWS)
                    && !matches!(self.stores[store][src_i].backing[pg], PageBack::None)
                {
                    partial_cold.push((i, pg as u32));
                }
            }
        }
        let overwriting = g0 < self.stores[store][src_i].written_rows;
        if need_alloc > 0 { self.ensure_free_slots(need_alloc); }

        let (mut dst_slots, mut new_pgs, mut new_sls, init_r) = (Vec::with_capacity(n_pgs), Vec::new(), Vec::new(), self.init_ref(src_i));
        for i in 0..n_pgs {
            let pg = p0 + i;
            let cur = self.stores[store][src_i].pt_host[pg];
            let slot = if cur >= 0 { cur } else {
                let s = self.free_slots.pop().expect("free slot");
                let st = &mut self.stores[store][src_i];
                if !matches!(st.backing[pg], PageBack::None) { st.evicted_pages = st.evicted_pages.saturating_sub(1); }
                st.pt_host[pg] = s;
                self.slots[s as usize] = SlotMeta {
                    owner: Some(PageKey { store: store as u16, src_idx: src_i as u8, page_id: pg as u32 }),
                    pin: 0, dirty: true, ref_count: init_r,
                };
                self.pin_step(s);
                new_pgs.push(pg as i32); new_sls.push(s);
                s
            };
            self.slots[slot as usize].dirty = true;
            dst_slots.push(slot);
        }
        if overwriting {
            let st = &mut self.stores[store][src_i];
            st.gen = st.gen.wrapping_add(1);
            st.l2_populated = false;
        }
        for pc in partial_cold.chunks(512) {
            let h_slot = self.next_h2d_slot();
            let base_ptr = self.h2d_ring[h_slot].0.bytes().as_mut_ptr();
            let (mut io_reqs, mut load_slots) = (Vec::with_capacity(pc.len()), Vec::with_capacity(pc.len()));
            for (k, &(rel_i, pg)) in pc.iter().enumerate() {
                io_reqs.push(self.stores[store][src_i].nvme_req(pg, unsafe { base_ptr.add(k * CKV_PAGE_BYTES) }));
                load_slots.push(dst_slots[rel_i]);
            }
            self.fg_uring.read_batch(&io_reqs).expect("ckv_pager: partial overwrite reload");
            self.upload_h2d_scatter(h_slot, &load_slots);
        }
        if !new_pgs.is_empty() { self.update_pt_dev(store, src_i, &new_pgs, &new_sls); }
        let dst_slots_dev = kern::upload_i32_vec(&dst_slots, self.dev);
        kern::ckv_write_rows(&lat.contiguous(), &self.cache, &dst_slots_dev, g0, ng as i32);
        self.stores[store][src_i].written_rows = self.stores[store][src_i].written_rows.max(g0 + ng);
    }

    fn read_miss_buf(&mut self, cap: usize) -> (usize, Vec<u32>) {
        let inline_n = cap.min(INLINE_MISS_PAGES);
        kern::d2h(&mut self.miss_buf_host.as_mut()[..(1 + inline_n) * 4], self.miss_buf_dev.data_ptr());
        self.sync_ev.record();
        self.sync_ev.sync();
        let raw_cnt = i32::from_le_bytes(self.miss_buf_host.bytes()[..4].try_into().unwrap()) as usize;
        let n = raw_cnt.min(cap);
        if n == 0 { return (0, Vec::new()); }
        if n > inline_n {
            let dst_off = (1 + inline_n) * 4;
            let src_ptr = unsafe { (self.miss_buf_dev.data_ptr() as *const u8).add(dst_off) as *mut std::ffi::c_void };
            kern::d2h(&mut self.miss_buf_host.as_mut()[dst_off..dst_off + (n - inline_n) * 4], src_ptr);
            self.sync_ev.record();
            self.sync_ev.sync();
        }
        let pgs = self.miss_buf_host.bytes()[4..(1 + n) * 4]
            .chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as u32).collect();
        (raw_cnt, pgs)
    }

    /// Zero-allocation in-place fast path for a single sequence (`Model::ckv_resolve`).
    pub fn resolve_and_remap_owned(&mut self, store: usize, src: usize, ci: Tensor, offset: i64) -> (Tensor, Tensor) {
        let (cache, mut outs) = self.resolve_batch_owned(src, vec![(store, ci, offset)]);
        (cache, outs.pop().unwrap())
    }

    /// Unified single- and multi-sequence resolve (`B >= 1`):
    /// - Fast path (`evicted_pages == 0`): zero host sync, in-place remap, skips `lru_touch` when `free > 25%`.
    /// - Cold path (`evicted_pages > 0`): coalesces all cold sequences into 1 GPU sync, 1 Peer-L2 + NVMe
    ///   overlapped wave, 1 H2D scatter, and zero pass-2 sync when `raw_miss <= MAX_MISS_BATCH`.
    pub fn resolve_batch_owned(&mut self, src: usize, items: Vec<(usize, Tensor, i64)>) -> (Tensor, Vec<Tensor>) {
        let b_cnt = items.len();
        if b_cnt == 0 { return (self.cache.shallow_clone(), Vec::new()); }
        let src_i = self.src_idx(src);
        let multi_pack = b_cnt > 1;
        if multi_pack && (b_cnt >= 1024 || self.stores.iter().any(|s| s[src_i].max_pages >= (1 << 20))) {
            let outs = items.into_iter().map(|(st, ci, off)| self.resolve_and_remap_owned(st, src, ci, off).1).collect();
            return (self.cache.shallow_clone(), outs);
        }
        if self.warm_in_flight > 0 || !self.warm_queue.is_empty() { self.poll_warm_done(); }

        let (mut stores_v, mut ci_in_v, mut offsets_v) = (Vec::with_capacity(b_cnt), Vec::with_capacity(b_cnt), Vec::with_capacity(b_cnt));
        let mut ci_out_v: Vec<Option<Tensor>> = vec![None; b_cnt];
        let mut cold_idxs = Vec::new();
        let track_lru_fast = self.free_slots.len() <= self.num_slots / 4;

        for (bi, (store, ci, offset)) in items.into_iter().enumerate() {
            let ci_c = ci.contiguous();
            stores_v.push(store); offsets_v.push(offset);
            if ci_c.numel() == 0 {
                ci_out_v[bi] = Some(ci_c.shallow_clone());
            } else if self.stores[store][src_i].evicted_pages == 0 {
                STATS.fast_hit_calls.fetch_add(1, Ordering::Relaxed);
                let touch_ep = if track_lru_fast { self.next_touch_epoch() } else { 0 };
                let ci_out = ci_c.shallow_clone();
                kern::ckv_remap_idx(&ci_c, &ci_out, &self.stores[store][src_i].pt_dev,
                    track_lru_fast.then_some(&self.lru_touch_dev), None, None, None, offset, touch_ep, 0);
                ci_out_v[bi] = Some(ci_out);
            } else {
                ci_out_v[bi] = Some(Tensor::empty_like(&ci_c));
                cold_idxs.push(bi);
            }
            ci_in_v.push(ci_c);
        }

        if !cold_idxs.is_empty() {
            let touch_ep = self.next_touch_epoch();
            let (miss_cnt_v, miss_pgs_v) = (self.miss_buf_dev.narrow(0, 0, 1), self.miss_buf_dev.narrow(0, 1, MAX_MISS_BATCH as i64));
            let (mut active_cold, mut first_pass) = (cold_idxs.clone(), true);
            loop {
                for (pos_i, &bi) in active_cold.iter().enumerate() {
                    let mark_ep = self.next_mark_epoch();
                    let prefix = if multi_pack { (bi as i32) << 20 } else { 0 };
                    kern::ckv_remap_idx_ex(
                        &ci_in_v[bi], ci_out_v[bi].as_ref().unwrap(), &self.stores[stores_v[bi]][src_i].pt_dev,
                        Some(&self.lru_touch_dev), Some(&self.miss_mark_dev), Some(&miss_pgs_v), Some(&miss_cnt_v),
                        offsets_v[bi], touch_ep, mark_ep, prefix, pos_i == 0,
                    );
                }
                let (raw_miss, tagged_pgs) = self.read_miss_buf(MAX_MISS_BATCH);
                if raw_miss == 0 {
                    if first_pass { STATS.fast_hit_calls.fetch_add(active_cold.len() as u64, Ordering::Relaxed); }
                    break;
                }
                let (mut miss_items, mut had_miss) = (Vec::with_capacity(tagged_pgs.len()), vec![false; b_cnt]);
                for tag in tagged_pgs {
                    let (bi, pg) = if multi_pack { (((tag >> 20) & 0x3FF) as usize, tag & 0xF_FFFF) } else { (active_cold[0], tag) };
                    if bi < b_cnt { had_miss[bi] = true; miss_items.push((stores_v[bi], pg)); }
                }
                if first_pass {
                    let n_miss = active_cold.iter().filter(|&&bi| had_miss[bi]).count() as u64;
                    let n_hit = active_cold.len() as u64 - n_miss;
                    if n_hit > 0 { STATS.fast_hit_calls.fetch_add(n_hit, Ordering::Relaxed); }
                    if n_miss > 0 { STATS.miss_calls.fetch_add(n_miss, Ordering::Relaxed); }
                    first_pass = false;
                }
                self.load_missing(src_i, &miss_items);
                if raw_miss <= MAX_MISS_BATCH {
                    for &bi in &active_cold {
                        if had_miss[bi] {
                            kern::ckv_remap_idx(&ci_in_v[bi], ci_out_v[bi].as_ref().unwrap(),
                                &self.stores[stores_v[bi]][src_i].pt_dev, Some(&self.lru_touch_dev),
                                None, None, None, offsets_v[bi], touch_ep, 0);
                        }
                    }
                    break;
                }
                active_cold.retain(|&bi| had_miss[bi]);
                if active_cold.is_empty() { active_cold = cold_idxs.clone(); }
            }
        }
        (self.cache.shallow_clone(), ci_out_v.into_iter().map(Option::unwrap).collect())
    }

    /// Unified single- and multi-store miss loader: zero-copy Peer-L2 overlapped with `fg_uring` read batch + H2D scatter.
    fn load_missing(&mut self, src_i: usize, miss_items: &[(usize, u32)]) {
        let (mut uniq, mut seen) = (Vec::with_capacity(miss_items.len()), HashSet::with_capacity(miss_items.len()));
        for &(store, pg) in miss_items {
            let st = &self.stores[store][src_i];
            if (pg as usize) < st.max_pages && st.pt_host[pg as usize] < 0 && seen.insert((store, pg)) {
                uniq.push((store, pg));
            }
        }
        for chunk in uniq.chunks(512) {
            let to_load: Vec<(usize, u32)> = chunk.iter().copied()
                .filter(|&(st, pg)| self.stores[st][src_i].pt_host[pg as usize] < 0)
                .collect();
            if to_load.is_empty() { continue; }
            self.ensure_free_slots(to_load.len());

            let h_slot = self.next_h2d_slot();
            let bytes = to_load.len() * CKV_PAGE_BYTES;
            let mut resolved = vec![false; to_load.len()];
            let any_l2 = self.peer_l2.is_some() && to_load.iter().any(|&(st, _)| self.stores[st][src_i].l2_populated);

            if any_l2 {
                let l2 = self.peer_l2.clone().unwrap();
                let l2_items: Vec<_> = to_load.iter().map(|&(st, pg)| {
                    self.stores[st][src_i].l2_populated.then_some((st, src_i, pg, self.stores[st][src_i].gen))
                }).collect();
                let (mut loc_loaded, fg, stores_ref) = (Vec::new(), &self.fg_uring, &self.stores);
                let l2_hits = l2.fetch_overlapped(&l2_items, &mut self.h2d_ring[h_slot].0.as_mut()[..bytes], |miss_ks, dst_ptr| {
                    if miss_ks.is_empty() { return; }
                    let reqs: Vec<KvIoReq> = miss_ks.iter().map(|&k| {
                        let (st, pg) = to_load[k];
                        stores_ref[st][src_i].nvme_req(pg, unsafe { dst_ptr.add(k * CKV_PAGE_BYTES) })
                    }).collect();
                    fg.read_batch(&reqs).expect("ckv_pager: overlapped read_batch");
                    STATS.pages_read.fetch_add(reqs.len() as u64, Ordering::Relaxed);
                    STATS.ssd_read_bytes.fetch_add(reqs.iter().map(|r| r.io_len as u64).sum(), Ordering::Relaxed);
                    loc_loaded.extend_from_slice(miss_ks);
                });
                for (k, &h) in l2_hits.iter().enumerate() { if h { resolved[k] = true; } }
                let host_b = self.h2d_ring[h_slot].0.bytes();
                for k in loc_loaded {
                    resolved[k] = true;
                    let (st, pg) = to_load[k];
                    l2.put_if_owner(st, src_i, pg, self.stores[st][src_i].gen, &host_b[k * CKV_PAGE_BYTES..(k + 1) * CKV_PAGE_BYTES]);
                }
            }
            let base_ptr = self.h2d_ring[h_slot].0.bytes().as_mut_ptr();
            let rem_reqs: Vec<KvIoReq> = to_load.iter().enumerate()
                .filter(|(k, _)| !resolved[*k])
                .map(|(k, &(st, pg))| self.stores[st][src_i].nvme_req(pg, unsafe { base_ptr.add(k * CKV_PAGE_BYTES) }))
                .collect();
            if !rem_reqs.is_empty() {
                self.fg_uring.read_batch(&rem_reqs).expect("ckv_pager: fg read_batch");
                STATS.pages_read.fetch_add(rem_reqs.len() as u64, Ordering::Relaxed);
                STATS.ssd_read_bytes.fetch_add(rem_reqs.iter().map(|r| r.io_len as u64).sum(), Ordering::Relaxed);
                if !any_l2 {
                    if let Some(l2) = &self.peer_l2 {
                        let host_b = self.h2d_ring[h_slot].0.bytes();
                        for (k, &(st, pg)) in to_load.iter().enumerate() {
                            l2.put_if_owner(st, src_i, pg, self.stores[st][src_i].gen, &host_b[k * CKV_PAGE_BYTES..(k + 1) * CKV_PAGE_BYTES]);
                        }
                    }
                }
            }
            self.scatter_install_h2d(h_slot, &to_load, src_i, true);
        }
    }
}

impl Drop for CkvPager {
    fn drop(&mut self) {
        drop(self.warm_tx.take());
        if let Some(h) = self.warm_thread.take() { let _ = h.join(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn make_pattern(rows: usize, salt: usize) -> Vec<u8> {
        let mut out = vec![0u8; rows * CKV_PACKED_BYTES as usize];
        for r in 0..rows {
            let base = r * CKV_PACKED_BYTES as usize;
            for b in 0..CKV_PACKED_BYTES as usize { out[base + b] = (((r * 193) ^ (b * 29) ^ salt) & 0xFF) as u8; }
        }
        out
    }

    fn write_seg_file(path: &Path, hdr_pad: usize, payload: &[u8]) -> Arc<File> {
        let mut buf = vec![0xEEu8; hdr_pad + payload.len() + 4096];
        buf[hdr_pad..hdr_pad + payload.len()].copy_from_slice(payload);
        std::fs::write(path, &buf).unwrap();
        Arc::new(File::open(path).unwrap())
    }

    fn check_remapped(cache: &Tensor, ci_orig: &[i64], ci_phys: &Tensor, offset: i64, expected: &[u8]) {
        let pv = Vec::<i64>::try_from(ci_phys.to_device(Device::Cpu).view([-1])).unwrap();
        let ch = Vec::<u8>::try_from(cache.to_device(Device::Cpu).view([-1])).unwrap();
        for (k, &orig) in ci_orig.iter().enumerate() {
            if orig < offset { assert_eq!(pv[k], orig); } else {
                let (lr, pr) = ((orig - offset) as usize, (pv[k] - offset) as usize);
                assert_eq!(&ch[pr * 288..(pr + 1) * 288], &expected[lr * 288..(lr + 1) * 288], "0-ULP mismatch k={k}");
            }
        }
    }

    #[test]
    fn kv_uring_4k_8k_and_contig_roundtrip() {
        let dir = std::env::temp_dir().join(format!("spark-kv-uring-slim-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let swap = dir.join("swap.bin");
        let h = KvUringHandle::open(&swap, true, 64, 8192).expect("open kv uring");
        assert!(!swap.exists(), "unlink_on_open must unlink immediately");

        let n = 64usize;
        let wdata = make_pattern(n * 8, 0x17);
        let wreqs: Vec<KvIoReq> = (0..n).map(|i| KvIoReq {
            fd: -1, io_len: 4096, file_off: i as u64 * 4096, slice_off: 0,
            copy_len: CKV_PAGE_BYTES as u32, buf: unsafe { wdata.as_ptr().add(i * CKV_PAGE_BYTES) as *mut u8 },
        }).collect();
        h.write_batch(&wreqs).unwrap();

        let mut rdata = vec![0u8; wdata.len()];
        let rreqs: Vec<KvIoReq> = (0..n).map(|i| {
            let pg = n - 1 - i;
            KvIoReq { fd: -1, io_len: 4096, file_off: pg as u64 * 4096, slice_off: 0,
                      copy_len: CKV_PAGE_BYTES as u32, buf: unsafe { rdata.as_mut_ptr().add(pg * CKV_PAGE_BYTES) } }
        }).collect();
        h.read_batch(&rreqs).unwrap();
        assert_eq!(wdata, rdata);

        let seg_f = write_seg_file(&dir.join("seg.bin"), 777, &wdata);
        let mut seg_out = vec![0u8; 16 * CKV_PAGE_BYTES];
        let sreqs: Vec<KvIoReq> = (0..16).map(|p| {
            let (fd, io_len, file_off, slice_off) = aligned_io_spec(seg_f.as_raw_fd(), 777 + p as u64 * CKV_PAGE_BYTES as u64);
            KvIoReq { fd, io_len, file_off, slice_off, copy_len: CKV_PAGE_BYTES as u32, buf: unsafe { seg_out.as_mut_ptr().add(p * CKV_PAGE_BYTES) } }
        }).collect();
        h.read_batch(&sreqs).unwrap();
        assert_eq!(&seg_out[..], &wdata[..16 * CKV_PAGE_BYTES]);

        let h128 = KvUringHandle::open_dup_fd(h.backing_fd(), 16, 128 * 1024).expect("open 128k uring");
        let mut contig_out = vec![0u8; wdata.len()];
        let (raw0, req_end) = (777u64, 777u64 + wdata.len() as u64);
        let (mut off, end, mut creqs) = (0u64, (req_end + 4095) & !4095, Vec::new());
        while off < end {
            let io_len = (end - off).min(128 * 1024);
            let (lo, hi) = (off.max(raw0), (off + io_len).min(req_end));
            creqs.push(KvIoReq {
                fd: seg_f.as_raw_fd(), io_len: io_len as u32, file_off: off, slice_off: (lo - off) as u32,
                copy_len: (hi - lo) as u32, buf: unsafe { contig_out.as_mut_ptr().add((lo - raw0) as usize) },
            });
            off += io_len;
        }
        h128.read_batch(&creqs).unwrap();
        assert_eq!(contig_out, wdata);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ckv_pager_eviction_sparse_attn_0ulp_and_pcache() {
        if !crate::rtorch::Cuda::is_available() { return; }
        let dev = Device::Cuda(0);
        let dir = std::env::temp_dir().join(format!("spark-ckv-attn-slim-{}", std::process::id()));
        let mut compress = vec![0i64; 21];
        compress[2] = 2; compress[20] = 1;
        let mut pager = CkvPager::new(dev, 0, 2, &[2, 20], &compress, 20, 65536, 4096 * CKV_PAGE_BYTES, &dir).unwrap();

        let (total_rows, d, t, h, w) = (40_000i64, 512i64, 4i64, 16i64, 128i64);
        let (offset, scale) = (w + t, (d as f64).powf(-0.5));
        let mk_bf16 = |rows: i64, cols: i64, seed: usize| -> Tensor {
            let v: Vec<f32> = (0..(rows * cols) as usize)
                .map(|i| (((i / cols as usize).wrapping_mul(31) ^ (i % cols as usize).wrapping_mul(17) ^ seed) % 251) as f32 * 0.008 - 1.0)
                .collect();
            Tensor::from_slice(&v).to_device(dev).view([rows, cols]).to_kind(Kind::BFloat16)
        };
        let (q, ring, kv) = (mk_bf16(t * h, d, 11).view([t, h, d]), mk_bf16(w, d, 23), mk_bf16(t, d, 37));
        let sink = Tensor::from_slice(&vec![-2.5f32; h as usize]).to_device(dev);
        let pos = Tensor::from_slice(&[total_rows, total_rows + 1, total_rows + 2, total_rows + 3]).to_device(dev);
        let ckv_full = kern::fp4_pack(&mk_bf16(total_rows, d, 53), 16, true, CKV_PACKED_BYTES);

        for g0 in (0..total_rows - 8).step_by(4096) {
            let ng = 4096i64.min((total_rows - 8) - g0);
            pager.write_rows(0, 20, g0, &ckv_full.narrow(0, g0, ng));
            pager.end_step();
            pager.commit_and_truncate(0, g0 + ng);
        }
        assert!(pager.stores[0][1].evicted_pages > 500);
        let bogus = Tensor::full([16, CKV_PACKED_BYTES], 0xAAi64, (Kind::Uint8, dev));
        pager.write_rows(0, 20, total_rows - 8, &bogus);
        pager.end_step();
        pager.commit_and_truncate(0, total_rows - 8);
        assert_eq!(pager.stores[0][1].written_rows, total_rows - 8);
        pager.write_rows(0, 20, total_rows - 8, &ckv_full.narrow(0, total_rows - 8, 8));
        pager.end_step();
        pager.commit_and_truncate(0, total_rows);

        let k_idx = 512i64;
        let ci_vec: Vec<i64> = (0..t).flat_map(|qi| (0..k_idx).map(move |j| {
            if j >= k_idx - 4 { -1 } else if j < 8 { offset + total_rows - 8 + j } else { offset + (qi * 997 + j * 73) % total_rows }
        })).collect();
        let ci_dev = Tensor::from_slice(&ci_vec).to_device(dev).view([t, k_idx]);
        let out_ref = kern::sparse_attn_into_raq(&q, [Some(&ring), Some(&kv), Some(&ckv_full)], Some((w, total_rows, &pos)), 0, &ci_dev, &sink, scale, None, None).unwrap();
        let (cache_t, ci_phys) = pager.resolve_and_remap_owned(0, 20, ci_dev.copy(), offset);
        let out_paged = kern::sparse_attn_into_raq(&q, [Some(&ring), Some(&kv), Some(&cache_t)], Some((w, total_rows, &pos)), 0, &ci_phys, &sink, scale, None, None).unwrap();
        pager.end_step();
        assert!(out_paged.equal(&out_ref), "ds41_sparse_attn paged vs contiguous not 0-ULP");

        let r0 = stats().pages_read.load(Ordering::Relaxed);
        let (_, ci_phys2) = pager.resolve_and_remap_owned(0, 20, ci_dev.copy(), offset);
        assert_eq!(r0, stats().pages_read.load(Ordering::Relaxed));
        assert!(ci_phys.equal(&ci_phys2));
        pager.end_step();
        assert!(pager.read_logical_range(0, 20, 12, 200).equal(&ckv_full.narrow(0, 12, 200)));

        let ckv8k = Vec::<u8>::try_from(ckv_full.narrow(0, 0, 8192).to_device(Device::Cpu).view([-1])).unwrap();
        let seg_b = 4096 * CKV_PACKED_BYTES as usize;
        let f0 = write_seg_file(&dir.join("s0.seg"), 4096, &ckv8k[..seg_b]);
        let f1 = write_seg_file(&dir.join("s1.seg"), 4096, &ckv8k[seg_b..]);
        pager.mount_pcache_segments(1, 20, 0, vec![PcacheSegBacking { file: f0, ckv_off: 4096, n_rows: 4096 }]);
        pager.mount_pcache_segments(1, 20, 4096, vec![PcacheSegBacking { file: f1, ckv_off: 4096, n_rows: 4096 }]);
        let ci_seg: Vec<i64> = (0..t).flat_map(|qi| (0..k_idx).map(move |j| if j >= k_idx - 4 { -1 } else { offset + (qi * 521 + j * 19) % 8192 })).collect();
        let ci_seg_d = Tensor::from_slice(&ci_seg).to_device(dev).view([t, k_idx]);
        let ref_seg = kern::sparse_attn_into_raq(&q, [Some(&ring), Some(&kv), Some(&ckv_full)], Some((w, total_rows, &pos)), 0, &ci_seg_d, &sink, scale, None, None).unwrap();
        let (ct_s, cp_s) = pager.resolve_and_remap_owned(1, 20, ci_seg_d, offset);
        let got_seg = kern::sparse_attn_into_raq(&q, [Some(&ring), Some(&kv), Some(&ct_s)], Some((w, total_rows, &pos)), 0, &cp_s, &sink, scale, None, None).unwrap();
        pager.end_step();
        assert!(got_seg.equal(&ref_seg), "lazy pcache sparse_attn not 0-ULP");
        pager.reset_store_keeping_prefix(1, 4096);
        assert_eq!(pager.stores[1][1].pcache_segs.len(), 1);

        pager.reset_store_keeping_prefix(0, 0);
        pager.write_rows(0, 2, 0, &ckv_full.narrow(0, 0, 8192));
        pager.commit_pos_monotonic(0, 8192);
        assert_eq!((pager.stores[0][0].written_rows, pager.stores[0][0].committed_rows), (8192, 4096));
        pager.commit_pos_monotonic(0, 16384);
        pager.end_step();
        assert!(pager.read_logical_range(0, 2, 4096, 4096).equal(&ckv_full.narrow(0, 4096, 4096)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ckv_pager_peer_l2_promote_and_weighted_clock() {
        if !crate::rtorch::Cuda::is_available() { return; }
        let dev = Device::Cuda(0);
        let dir0 = std::env::temp_dir().join(format!("spark-ckv-l2-r0-{}", std::process::id()));
        let dir1 = std::env::temp_dir().join(format!("spark-ckv-l2-r1-{}", std::process::id()));
        let mut compress = vec![0i64; 21];
        compress[2] = 2; compress[20] = 1;

        let (l0, p0) = super::super::engram_dist::bind_listener().unwrap();
        let (l1, p1) = super::super::engram_dist::bind_listener().unwrap();
        let eps = vec![(p0, vec!["127.0.0.1".into()]), (p1, vec!["127.0.0.1".into()])];
        let eps0 = eps.clone();
        let t0 = std::thread::spawn(move || super::super::ckv_peer::CkvPeerL2::init(0, 2, 16 << 20, Some(l0), &eps0).unwrap());
        let l2_1 = Arc::new(super::super::ckv_peer::CkvPeerL2::init(1, 2, 16 << 20, Some(l1), &eps).unwrap());
        let l2_0 = Arc::new(t0.join().unwrap());

        let mut pager0 = CkvPager::new(dev, 0, 1, &[2, 20], &compress, 20, 65536, 4096 * CKV_PAGE_BYTES, &dir0).unwrap();
        let mut pager1 = CkvPager::new(dev, 1, 1, &[2, 20], &compress, 20, 65536, 4096 * CKV_PAGE_BYTES, &dir1).unwrap();
        pager0.attach_peer_l2(l2_0);
        pager1.attach_peer_l2(l2_1);

        let total_rows = 40_000i64;
        let ref_host = make_pattern(total_rows as usize, 0x3C);
        let ref_gpu = Tensor::from_slice(&ref_host).to_device(dev).view([total_rows, CKV_PACKED_BYTES]);

        // Swap-to-Pcache promotion turns all 512 resident dirty pages clean
        pager0.write_rows(0, 20, 0, &ref_gpu.narrow(0, 0, 4096));
        pager1.write_rows(0, 20, 0, &ref_gpu.narrow(0, 0, 4096));
        pager0.end_step(); pager1.end_step();
        pager0.commit_and_truncate(0, 4096); pager1.commit_and_truncate(0, 4096);
        let seg_f = write_seg_file(&dir0.join("prom.seg"), 4096, &ref_host[..4096 * CKV_PACKED_BYTES as usize]);
        pager0.promote_pcache_segment(0, 20, 0, PcacheSegBacking { file: seg_f, ckv_off: 4096, n_rows: 4096 });
        assert!((0..512).all(|pg| { let sl = pager0.stores[0][1].pt_host[pg]; sl >= 0 && !pager0.slots[sl as usize].dirty }));

        // Heavy eviction + Peer L2 fill + 7-in-4 write reduction
        let (pw0, wb0) = (stats().pages_written.load(Ordering::Relaxed), stats().ssd_write_bytes.load(Ordering::Relaxed));
        for g0 in (4096..total_rows).step_by(4096) {
            let ng = 4096i64.min(total_rows - g0);
            let sl = ref_gpu.narrow(0, g0, ng);
            pager0.write_rows(0, 20, g0, &sl); pager1.write_rows(0, 20, g0, &sl);
            pager0.end_step(); pager1.end_step();
            pager0.commit_and_truncate(0, g0 + ng); pager1.commit_and_truncate(0, g0 + ng);
        }
        let (pw, wb) = (stats().pages_written.load(Ordering::Relaxed) - pw0, stats().ssd_write_bytes.load(Ordering::Relaxed) - wb0);
        assert!(pw >= 1000 && (wb as f64 / pw as f64) < 2500.0, "7-in-4 swap must write <2500 B/page");

        // Evicted pages resolve 100% from local + remote Peer L2 with ZERO NVMe reads
        let (nv0, loc0, peer0) = (
            stats().pages_read.load(Ordering::Relaxed),
            super::super::ckv_peer::l2_stats().local_hits.load(Ordering::Relaxed),
            super::super::ckv_peer::l2_stats().peer_hits.load(Ordering::Relaxed),
        );
        let offset = 132i64;
        let ci_v: Vec<i64> = (0..128i64).map(|k| offset + 4096 + (k * 37) % 6000).collect();
        let (ct, cp) = pager0.resolve_and_remap_owned(0, 20, Tensor::from_slice(&ci_v).to_device(dev).view([1, 128]), offset);
        assert_eq!(stats().pages_read.load(Ordering::Relaxed), nv0, "Peer L2 must serve evicted pages with 0 NVMe reads");
        assert!(super::super::ckv_peer::l2_stats().local_hits.load(Ordering::Relaxed) > loc0);
        assert!(super::super::ckv_peer::l2_stats().peer_hits.load(Ordering::Relaxed) > peer0);
        check_remapped(&ct, &ci_v, &cp, offset, &ref_host);
        pager0.end_step();

        // Weighted CLOCK protects L20 (ref=2) over L2 (ref=1) + swap super-block recycling on reset
        pager0.reset_store_keeping_prefix(0, 0);
        for g0 in (0..16_000i64).step_by(4096) {
            let ng = 4096i64.min(16_000 - g0);
            pager0.write_rows(0, 2, g0, &ref_gpu.narrow(0, g0, ng));
            pager0.write_rows(0, 20, g0, &ref_gpu.narrow(0, g0, ng));
            pager0.end_step();
            pager0.commit_and_truncate(0, (g0 + ng) * 2);
        }
        for g0 in (16_000..28_000i64).step_by(4096) {
            let ng = 4096i64.min(28_000 - g0);
            pager0.write_rows(0, 20, g0, &ref_gpu.narrow(0, g0, ng));
            pager0.end_step();
            pager0.commit_and_truncate(0, (g0 + ng) * 2);
        }
        assert!(pager0.stores[0][0].evicted_pages > pager0.stores[0][1].evicted_pages * 2, "weighted CLOCK must protect L20");
        let n_sbs = pager0.swap_sb_live.len();
        pager0.reset_store_keeping_prefix(0, 0);
        assert_eq!(pager0.swap_sb_free.len(), n_sbs);
        let _ = std::fs::remove_dir_all(&dir0);
        let _ = std::fs::remove_dir_all(&dir1);
    }

    #[test]
    fn ckv_pager_warm_in_and_batch_resolve_0ulp() {
        if !crate::rtorch::Cuda::is_available() { return; }
        let dev = Device::Cuda(0);
        let dir = std::env::temp_dir().join(format!("spark-ckv-v3-slim-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let mut compress = vec![0i64; 21];
        compress[2] = 2; compress[20] = 1;
        let mut pager = CkvPager::new(dev, 0, 4, &[2, 20], &compress, 20, 65536, 4096 * CKV_PAGE_BYTES, &dir).unwrap();

        // 1. Coalesced 128 KiB Warm-In: 1.00x SSD read bytes & drives evicted_pages -> 0 with 0 miss_calls
        let warm_rows = 8192usize;
        let warm_host = make_pattern(warm_rows, 0xA5);
        let seg_f = write_seg_file(&dir.join("warm.seg"), 777, &warm_host);
        let rd0 = stats().ssd_read_bytes.load(Ordering::Relaxed);
        pager.mount_pcache_segments(0, 20, 0, vec![PcacheSegBacking { file: seg_f, ckv_off: 777, n_rows: warm_rows as u32 }]);
        let t0 = Instant::now();
        while (pager.warm_in_flight > 0 || !pager.warm_queue.is_empty()) && t0.elapsed() < std::time::Duration::from_secs(5) {
            pager.poll_warm_done();
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(pager.stores[0][1].evicted_pages, 0);
        let rd_delta = stats().ssd_read_bytes.load(Ordering::Relaxed) - rd0;
        let log_b = (warm_rows * CKV_PACKED_BYTES as usize) as u64;
        assert!(rd_delta >= log_b && rd_delta <= log_b + 8192, "coalesced Warm-In read {rd_delta} vs {log_b}");
        let m0 = stats().miss_calls.load(Ordering::Relaxed);
        let ci_w: Vec<i64> = (0..128i64).map(|k| 132 + (k * 31) % warm_rows as i64).collect();
        let (ct_w, cp_w) = pager.resolve_and_remap_owned(0, 20, Tensor::from_slice(&ci_w).to_device(dev).view([1, 128]), 132);
        assert_eq!(stats().miss_calls.load(Ordering::Relaxed), m0);
        check_remapped(&ct_w, &ci_w, &cp_w, 132, &warm_host);
        pager.end_step();

        // 2. Multi-seq resolve_batch_owned across 4 stores under heavy eviction + pt_host bijection invariant
        pager.reset_store_keeping_prefix(0, 0);
        let store_rows = 16_000i64;
        let mut refs = Vec::new();
        for s in 0..4usize {
            let buf = make_pattern(store_rows as usize, 0x3D ^ (s * 59));
            let gpu = Tensor::from_slice(&buf).to_device(dev).view([store_rows, CKV_PACKED_BYTES]);
            for g0 in (0..store_rows).step_by(4096) {
                let ng = 4096i64.min(store_rows - g0);
                pager.write_rows(s, 20, g0, &gpu.narrow(0, g0, ng));
                pager.end_step();
                pager.commit_and_truncate(s, g0 + ng);
            }
            refs.push(buf);
        }
        let offset = 132i64;
        let (mut reqs, mut ci_hosts) = (Vec::new(), Vec::new());
        for s in 0..4usize {
            let ci_v: Vec<i64> = (0..64i64).map(|k| offset + (k * 97 + s as i64 * 13) % store_rows).collect();
            let len = ci_v.len() as i64;
            reqs.push((s, Tensor::from_slice(&ci_v).to_device(dev).view([1, len]), offset));
            ci_hosts.push(ci_v);
        }
        let (ct_b, outs) = pager.resolve_batch_owned(20, reqs);
        for s in 0..4usize { check_remapped(&ct_b, &ci_hosts[s], &outs[s], offset, &refs[s]); }
        pager.end_step();

        pager.reset_store_keeping_prefix(0, 0);
        for (idx, meta) in pager.slots.iter().enumerate() {
            if let Some(key) = meta.owner {
                assert_eq!(pager.stores[key.store as usize][key.src_idx as usize].pt_host[key.page_id as usize], idx as i32);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
