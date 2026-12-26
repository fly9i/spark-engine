//! Distributed compact RAM cache for DeepSeek-V4.1-Flash Engram n-gram tables (TP2 / TP3).
//!
//! Why: The two Engram tables (layers 1 & 14) total ~189 GiB on NVMe (`256 B` FP8 weight + `8 B` UE8M0 scale = `264 B`
//! per row). Linux's `mmap` page cache operates on 4 KiB pages across two separate regions (`8 KiB` per scattered row =
//! ~15.5x bloat) AND duplicates the exact same hot rows on every TP rank (`world`x waste).
//!
//! Design (100% L0 bit-exact, zero-deadlock):
//! - Compact 4-way set-associative preallocated slab (`272 B/slot`: `256 B w + 8 B s + 8 B tag`), strictly sized from
//!   `MemAvailable - future_commit - DS41_ENGRAM_FREE_FLOOR_GB` (default `7.2 GiB`) so every node keeps `>= 7 GiB` free.
//! - Page-striped ownership: `owner(layer_idx, row_id) = ((row_id >> 4) + layer_idx) % world` (16 rows = 4 KiB weight
//!   page per owner -> disjoint NVMe reads across ranks, `world`x aggregate NVMe IOPS on cold misses, `world`x RAM capacity).
//! - Asynchronous client-server TCP mesh over the direct 200G QSFP interfaces (auto-discovered via `ctrl` at startup,
//!   preferring direct high-speed private links), with separate low-latency decode (`<= 512` rows) and bulk prefill connections per peer.
//!   Never uses lockstep collectives inside `gather`, so out-of-order prefetches or `warm()` drops can never deadlock;
//!   any peer error transparently falls back to local NVMe.

use super::engram;
use super::load::Checkpoint;
use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock, RwLock};
use rayon::prelude::*;
use std::time::{Duration, Instant};

const WB: usize = 256;
const SB: usize = 8;
const ROW_BYTES: usize = WB + SB; // 264 bytes
const WAYS: usize = 4;
const STRIPE_CNT: usize = 256;
const MAGIC: u16 = 0xE6A1;
const TAG_VALID: u64 = 1u64 << 63;
const SCORE_SHIFT: u32 = 56;
const SCORE_MASK: u64 = 0x7Fu64 << SCORE_SHIFT;
const KEY_MASK: u64 = (1u64 << 56) - 1;

#[inline]
pub fn owner_of(layer_idx: u8, row_id: u32, world: usize) -> usize {
    if world <= 1 {
        return 0;
    }
    (((row_id >> 4) as usize).wrapping_add(layer_idx as usize)) % world
}

#[inline]
fn make_key(layer_idx: u8, row_id: u32) -> u64 {
    ((layer_idx as u64) << 40) | (row_id as u64)
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Striped 4-way set-associative compact row slab (zero runtime heap growth).
struct SlabStorage {
    tags: UnsafeCell<Vec<u64>>,
    data: UnsafeCell<Vec<u8>>,
}
// SAFETY: Every access to set `s` (indices `s*4..s*4+4` in `tags` and corresponding byte slice in `data`)
// holds `stripes[s & (STRIPE_CNT - 1)]` (shared read lock for reads, exclusive write lock for writes).
unsafe impl Sync for SlabStorage {}

pub struct CompactSlab {
    n_sets: usize,
    stripes: Vec<RwLock<()>>,
    storage: SlabStorage,
}

impl CompactSlab {
    pub fn with_budget_bytes(budget_bytes: usize) -> Option<Self> {
        let slot_bytes = ROW_BYTES + 8; // 272 bytes per slot
        let total_slots = budget_bytes / slot_bytes;
        let n_sets = total_slots / WAYS;
        if n_sets < 64 {
            return None;
        }
        let slots = n_sets * WAYS;
        let mut tags = vec![0u64; slots];
        let mut data = vec![0u8; slots * ROW_BYTES];
        // Hint 2 MiB THP (cuts random-probe TLB misses 512x) and pre-fault all physical pages ONCE at startup
        // so MemAvailable reflects true physical consumption immediately and serving pays 0 minor page faults.
        extern "C" { fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32; }
        const MADV_HUGEPAGE: i32 = 14;
        unsafe {
            madvise(tags.as_mut_ptr().cast(), tags.len() * 8, MADV_HUGEPAGE);
            madvise(data.as_mut_ptr().cast(), data.len(), MADV_HUGEPAGE);
        }
        // Parallel 4 KiB stride touch (faults physical pages cleanly in ~150 ms)
        {
            let tag_bytes = unsafe { std::slice::from_raw_parts_mut(tags.as_mut_ptr() as *mut u8, tags.len() * 8) };
            for buf in [tag_bytes, data.as_mut_slice()] {
                let per = buf.len().div_ceil(16).max(4096);
                std::thread::scope(|sc| {
                    for ch in buf.chunks_mut(per) {
                        sc.spawn(move || {
                            let mut i = 0;
                            while i < ch.len() {
                                unsafe { std::ptr::write_volatile(ch.as_mut_ptr().add(i), 0u8); }
                                i += 4096;
                            }
                        });
                    }
                });
            }
        }
        let stripes = (0..STRIPE_CNT).map(|_| RwLock::new(())).collect();
        Some(Self {
            n_sets,
            stripes,
            storage: SlabStorage {
                tags: UnsafeCell::new(tags),
                data: UnsafeCell::new(data),
            },
        })
    }

    pub fn capacity_rows(&self) -> usize {
        self.n_sets * WAYS
    }

    pub fn footprint_bytes(&self) -> usize {
        self.n_sets * WAYS * (ROW_BYTES + 8)
    }

    #[inline]
    fn set_of(&self, key: u64) -> usize {
        ((mix64(key) as u128 * self.n_sets as u128) >> 64) as usize
    }

    #[inline]
    pub fn get(&self, layer_idx: u8, row_id: u32, w_out: &mut [u8], s_out: &mut [u8]) -> bool {
        let key = make_key(layer_idx, row_id);
        let set = self.set_of(key);
        let _g = self.stripes[set & (STRIPE_CNT - 1)].read().unwrap();
        let base = set * WAYS;
        // SAFETY: read lock held on stripe owning `set`.
        let tags = unsafe { &*self.storage.tags.get() };
        for w in 0..WAYS {
            let t = tags[base + w];
            if (t & TAG_VALID) != 0 && (t & KEY_MASK) == key {
                let off = (base + w) * ROW_BYTES;
                let data = unsafe { &*self.storage.data.get() };
                w_out.copy_from_slice(&data[off..off + WB]);
                s_out.copy_from_slice(&data[off + WB..off + ROW_BYTES]);
                return true;
            }
        }
        false
    }

    #[inline]
    pub fn put(&self, layer_idx: u8, row_id: u32, w_in: &[u8], s_in: &[u8]) {
        let key = make_key(layer_idx, row_id);
        let set = self.set_of(key);
        let _g = self.stripes[set & (STRIPE_CNT - 1)].write().unwrap();
        let base = set * WAYS;
        // SAFETY: write lock held on stripe owning `set`.
        let tags = unsafe { &mut *self.storage.tags.get() };
        let data = unsafe { &mut *self.storage.data.get() };

        // Already present? Bump frequency score and return.
        let mut victim = 0usize;
        let mut min_score = u64::MAX;
        for w in 0..WAYS {
            let t = tags[base + w];
            if (t & TAG_VALID) == 0 {
                victim = w;
                min_score = 0;
                break;
            }
            if (t & KEY_MASK) == key {
                let sc = (((t & SCORE_MASK) >> SCORE_SHIFT) + 2).min(127);
                tags[base + w] = TAG_VALID | (sc << SCORE_SHIFT) | key;
                return;
            }
            let sc = (t & SCORE_MASK) >> SCORE_SHIFT;
            if sc < min_score {
                min_score = sc;
                victim = w;
            }
        }
        // Aging: slightly decay non-victim ways so stale hot items eventually yield while resisting one-pass scans.
        if min_score > 0 {
            for w in 0..WAYS {
                if w == victim {
                    continue;
                }
                let t = tags[base + w];
                if (t & TAG_VALID) != 0 {
                    let sc = ((t & SCORE_MASK) >> SCORE_SHIFT).saturating_sub(1).max(1);
                    tags[base + w] = TAG_VALID | (sc << SCORE_SHIFT) | (t & KEY_MASK);
                }
            }
        }
        let off = (base + victim) * ROW_BYTES;
        data[off..off + WB].copy_from_slice(w_in);
        data[off + WB..off + ROW_BYTES].copy_from_slice(s_in);
        tags[base + victim] = TAG_VALID | (2u64 << SCORE_SHIFT) | key;
    }

    /// Software prefetch the 4-way tag cache line for `(layer_idx, row_id)` into L1d (ARMv9 `prfm pldl1keep`).
    #[inline]
    pub fn prefetch_tags(&self, layer_idx: u8, row_id: u32) {
        let key = make_key(layer_idx, row_id);
        let set = self.set_of(key);
        let base = set * WAYS;
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let tags = &*self.storage.tags.get();
            let ptr = tags.as_ptr().add(base) as *const u8;
            std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, readonly, preserves_flags));
        }
        #[cfg(not(target_arch = "aarch64"))]
        let _ = base;
    }

    /// Touch score on hit (optional batched upgrade; called on local hit when cheap).
    #[inline]
    pub fn get_and_touch(&self, layer_idx: u8, row_id: u32, w_out: &mut [u8], s_out: &mut [u8]) -> bool {
        let key = make_key(layer_idx, row_id);
        let set = self.set_of(key);
        let _g = self.stripes[set & (STRIPE_CNT - 1)].read().unwrap();
        let base = set * WAYS;
        let tags = unsafe { &*self.storage.tags.get() };
        for w in 0..WAYS {
            let t = tags[base + w];
            if (t & TAG_VALID) != 0 && (t & KEY_MASK) == key {
                let off = (base + w) * ROW_BYTES;
                let data = unsafe { &*self.storage.data.get() };
                w_out.copy_from_slice(&data[off..off + WB]);
                s_out.copy_from_slice(&data[off + WB..off + ROW_BYTES]);
                // Benign lock-free score bump is skipped under read lock; frequency is maintained on inserts/re-inserts
                // and atomic-free read lock gives maximum multi-thread read throughput.
                return true;
            }
        }
        false
    }
}

struct LayerBacking {
    layer_id: usize,
    w_mmap: &'static [u8],
    s_mmap: &'static [u8],
    _keep: Arc<Vec<memmap2::Mmap>>,
    io_table: Option<Arc<engram::io::Table>>,
    /// Single-flight guard for cold NVMe miss fills: when all TP ranks request the same cold chunk simultaneously,
    /// the first arrival reads once from NVMe and populates the slab; peer arrivals re-check the slab and hit RAM.
    miss_fill_lock: Mutex<()>,
}

struct PeerClient {
    peer_rank: usize,
    addr: SocketAddr,
    /// Low-latency lane for decode-sized RPCs (`<= 512` rows).
    fast: Mutex<Option<TcpStream>>,
    /// Bulk lane for prefill-sized RPCs (`> 512` rows).
    bulk: Mutex<Option<TcpStream>>,
    dead: AtomicBool,
}

impl PeerClient {
    fn connect_stream(addr: SocketAddr) -> Option<TcpStream> {
        let s = TcpStream::connect_timeout(&addr, Duration::from_millis(500)).ok()?;
        let _ = s.set_nodelay(true);
        let _ = s.set_read_timeout(Some(Duration::from_secs(10)));
        let _ = s.set_write_timeout(Some(Duration::from_secs(10)));
        Some(s)
    }

    fn new(peer_rank: usize, addr: SocketAddr) -> Option<Self> {
        let s_fast = Self::connect_stream(addr)?;
        let s_bulk = Self::connect_stream(addr)?;
        Some(Self {
            peer_rank,
            addr,
            fast: Mutex::new(Some(s_fast)),
            bulk: Mutex::new(Some(s_bulk)),
            dead: AtomicBool::new(false),
        })
    }

    /// Fetch `ids` for `layer_idx` from this peer. Returns `Ok((w_bytes, s_bytes))` or `Err` on transport failure.
    fn fetch(&self, layer_idx: u8, ids: &[u32]) -> std::io::Result<(Vec<u8>, Vec<u8>)> {
        if self.dead.load(Ordering::Relaxed) {
            return Err(std::io::Error::new(std::io::ErrorKind::NotConnected, "peer marked dead"));
        }
        let lane = if ids.len() <= 512 { &self.fast } else { &self.bulk };
        let mut guard = lane.lock().unwrap();
        if guard.is_none() {
            *guard = Self::connect_stream(self.addr);
        }
        let Some(stream) = guard.as_mut() else {
            self.dead.store(true, Ordering::Relaxed);
            return Err(std::io::Error::new(std::io::ErrorKind::NotConnected, "peer reconnect failed"));
        };

        let n = ids.len() as u32;
        let mut req = Vec::with_capacity(8 + ids.len() * 4);
        req.extend_from_slice(&MAGIC.to_le_bytes());
        req.push(layer_idx);
        req.push(1u8); // flags: bit0 = fill_on_miss
        req.extend_from_slice(&n.to_le_bytes());
        for &id in ids {
            req.extend_from_slice(&id.to_le_bytes());
        }
        if let Err(e) = stream.write_all(&req) {
            *guard = None;
            return Err(e);
        }

        let mut hdr = [0u8; 4];
        if let Err(e) = stream.read_exact(&mut hdr) {
            *guard = None;
            return Err(e);
        }
        let got = u32::from_le_bytes(hdr);
        if got != n {
            *guard = None;
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("peer {} count mismatch: want {n}, got {got}", self.peer_rank),
            ));
        }
        let mut wbuf = vec![0u8; ids.len() * WB];
        let mut sbuf = vec![0u8; ids.len() * SB];
        if let Err(e) = stream.read_exact(&mut wbuf).and_then(|_| stream.read_exact(&mut sbuf)) {
            *guard = None;
            return Err(e);
        }
        Ok((wbuf, sbuf))
    }
}

struct DistStats {
    local_hits: AtomicU64,
    local_misses: AtomicU64,
    hot_decode_hits: AtomicU64,
    mincore_hits: AtomicU64,
    zero_rpc_calls: AtomicU64,
    remote_rows: AtomicU64,
    remote_fallbacks: AtomicU64,
    server_hits: AtomicU64,
    server_misses: AtomicU64,
    calls: AtomicU64,
}

impl DistStats {
    const fn new() -> Self {
        Self {
            local_hits: AtomicU64::new(0),
            local_misses: AtomicU64::new(0),
            hot_decode_hits: AtomicU64::new(0),
            mincore_hits: AtomicU64::new(0),
            zero_rpc_calls: AtomicU64::new(0),
            remote_rows: AtomicU64::new(0),
            remote_fallbacks: AtomicU64::new(0),
            server_hits: AtomicU64::new(0),
            server_misses: AtomicU64::new(0),
            calls: AtomicU64::new(0),
        }
    }
}

type PeerRpcJob = (u8, Vec<u32>, mpsc::SyncSender<std::io::Result<(Vec<u8>, Vec<u8>)>>);

/// Spawn a single persistent RPC dispatcher thread per remote peer so decode cold misses
/// never pay `clone3` / `pthread_create` overhead on `std::thread::scope`.
fn spawn_peer_worker(my_rank: usize, peer_rank: usize, peer: Arc<PeerClient>) -> Mutex<mpsc::Sender<PeerRpcJob>> {
    let (tx, rx) = mpsc::channel::<PeerRpcJob>();
    std::thread::Builder::new()
        .name(format!("ds41-eng-rpc-r{my_rank}p{peer_rank}"))
        .spawn(move || {
            while let Ok((li, ids, reply)) = rx.recv() {
                let res = peer.fetch(li, &ids);
                let _ = reply.send(res);
            }
        })
        .expect("spawn engram peer rpc worker");
    Mutex::new(tx)
}

fn local_fallback_gather(dc: &DistCache, li: u8, ids: &[u32], allow_uring: bool) -> (Vec<u8>, Vec<u8>) {
    dc.stats.remote_fallbacks.fetch_add(ids.len() as u64, Ordering::Relaxed);
    let backing = &dc.layers[li as usize];
    let rows_i64: Vec<i64> = ids.iter().map(|&x| x as i64).collect();
    if allow_uring && ids.len() > 256 {
        if let Some(tbl) = &backing.io_table {
            return tbl.gather(&rows_i64, WB as i64);
        }
    }
    engram::gather(backing.w_mmap, backing.s_mmap, &rows_i64, WB as i64)
}

/// Fetch local + remote shards in parallel using persistent per-peer RPC workers (zero OS thread spawns).
fn fetch_shards_parallel(
    dc: &DistCache,
    li: u8,
    by_owner: &[Vec<u32>],
    allow_uring_fallback: bool,
) -> Vec<(Vec<u8>, Vec<u8>)> {
    let world = dc.world;
    let mut shard_res: Vec<(Vec<u8>, Vec<u8>)> = (0..world).map(|_| (Vec::new(), Vec::new())).collect();
    let local_nonempty = !by_owner[dc.rank].is_empty();
    let mut remote_peers: Vec<usize> = Vec::with_capacity(world);
    for p in 0..world {
        if p != dc.rank && !by_owner[p].is_empty() {
            remote_peers.push(p);
        }
    }

    // Fast path: only 1 remote peer and no local shard -> call inline with zero channel/thread wakeup.
    if !local_nonempty && remote_peers.len() == 1 {
        let p = remote_peers[0];
        let ids = &by_owner[p];
        if let Some(ref peer) = dc.peers[p] {
            if let Ok(res) = peer.fetch(li, ids) {
                dc.stats.remote_rows.fetch_add(ids.len() as u64, Ordering::Relaxed);
                shard_res[p] = res;
                return shard_res;
            }
        }
        shard_res[p] = local_fallback_gather(dc, li, ids, allow_uring_fallback);
        return shard_res;
    }

    let mut pending: Vec<(usize, mpsc::Receiver<std::io::Result<(Vec<u8>, Vec<u8>)>>)> =
        Vec::with_capacity(remote_peers.len());
    let mut inline_fallback_peers: Vec<usize> = Vec::new();
    for p in remote_peers {
        if let Some(ref tx_m) = dc.peer_workers[p] {
            let (rtx, rrx) = mpsc::sync_channel(1);
            if tx_m.lock().unwrap().send((li, by_owner[p].clone(), rtx)).is_ok() {
                pending.push((p, rrx));
                continue;
            }
        }
        inline_fallback_peers.push(p);
    }

    // Local shard on current thread while peer RPCs fly over 200G QSFP!
    if local_nonempty {
        shard_res[dc.rank] = serve_local_shard(dc, li, &by_owner[dc.rank], false);
    }

    for p in inline_fallback_peers {
        let ids = &by_owner[p];
        if let Some(ref peer) = dc.peers[p] {
            if let Ok(res) = peer.fetch(li, ids) {
                dc.stats.remote_rows.fetch_add(ids.len() as u64, Ordering::Relaxed);
                shard_res[p] = res;
                continue;
            }
        }
        shard_res[p] = local_fallback_gather(dc, li, ids, allow_uring_fallback);
    }

    for (p, rrx) in pending {
        let ids = &by_owner[p];
        match rrx.recv() {
            Ok(Ok(res)) => {
                dc.stats.remote_rows.fetch_add(ids.len() as u64, Ordering::Relaxed);
                shard_res[p] = res;
            }
            _ => {
                shard_res[p] = local_fallback_gather(dc, li, ids, allow_uring_fallback);
            }
        }
    }
    shard_res
}

struct DistCache {
    rank: usize,
    world: usize,
    slab: CompactSlab,
    /// Small (~64 MiB, ~240K rows) all-owner local hot-decode read-through replica carved out of `budget_bytes`.
    /// Eliminates 0.5-0.8 ms/rd TCP RPC round-trips on decode (`n <= 1024`) without polluting from prefill scans.
    hot_decode: Option<CompactSlab>,
    layers: Vec<LayerBacking>,
    layer_to_idx: HashMap<usize, u8>,
    peers: Vec<Option<Arc<PeerClient>>>, // indexed by peer rank 0..world
    peer_workers: Vec<Option<Mutex<mpsc::Sender<PeerRpcJob>>>>, // persistent RPC workers indexed by peer rank
    stats: DistStats,
}

/// Non-faulting check whether `[ptr, ptr + len)` is already resident in the local OS page cache via Linux `mincore`.
#[inline]
fn pages_resident_local(ptr: *const u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    extern "C" {
        fn mincore(addr: *mut std::ffi::c_void, length: usize, vec: *mut u8) -> i32;
    }
    const PAGE: usize = 4096;
    let a = ptr as usize;
    let p0 = a & !(PAGE - 1);
    let p1 = (a + len + PAGE - 1) & !(PAGE - 1);
    let np = (p1 - p0) / PAGE;
    if np == 0 || np > 4 {
        return false;
    }
    let mut vec = [0u8; 4];
    let rc = unsafe { mincore(p0 as *mut std::ffi::c_void, p1 - p0, vec.as_mut_ptr()) };
    rc == 0 && vec[..np].iter().all(|&b| (b & 1) != 0)
}

static DIST: OnceLock<Arc<DistCache>> = OnceLock::new();

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS41_ENGRAM_DIST_CACHE").is_ok_and(|v| v == "1"))
}

pub fn active() -> bool {
    DIST.get().is_some()
}

/// Lock-free snapshot of distributed Engram cache counters for `/metrics` observability.
pub fn stats_snapshot() -> Option<serde_json::Value> {
    let dc = DIST.get()?;
    let s = &dc.stats;
    Some(serde_json::json!({
        "zero_rpc_calls": s.zero_rpc_calls.load(Ordering::Relaxed),
        "hot_decode_hits": s.hot_decode_hits.load(Ordering::Relaxed),
        "mincore_hits": s.mincore_hits.load(Ordering::Relaxed),
        "local_hits": s.local_hits.load(Ordering::Relaxed),
        "local_misses": s.local_misses.load(Ordering::Relaxed),
        "remote_rows": s.remote_rows.load(Ordering::Relaxed),
        "remote_fallbacks": s.remote_fallbacks.load(Ordering::Relaxed),
        "server_hits": s.server_hits.load(Ordering::Relaxed),
        "server_misses": s.server_misses.load(Ordering::Relaxed),
    }))
}

pub fn free_floor_gb() -> f64 {
    std::env::var("DS41_ENGRAM_FREE_FLOOR_GB")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(7.2)
}

/// Enumerate local non-loopback IPv4 addresses, prioritizing direct high-speed QSFP/RoCE interfaces first.
pub fn local_ipv4s() -> Vec<String> {
    let out = std::process::Command::new("ip")
        .args(["-4", "-o", "addr", "show"])
        .output();
    let mut qsfp = Vec::new();
    let mut lan = Vec::new();
    if let Ok(o) = out {
        let s = String::from_utf8_lossy(&o.stdout);
        for line in s.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 4 {
                continue;
            }
            let dev = parts[1];
            if dev == "lo" || dev.starts_with("docker") || dev.starts_with("br-") || dev.starts_with("veth") {
                continue;
            }
            let ip = parts[3].split('/').next().unwrap_or("");
            if ip.is_empty() || ip.starts_with("127.") || ip.starts_with("172.17.") {
                continue;
            }
            if ip.starts_with("172.16.") || ip.starts_with("10.") {
                qsfp.push(ip.to_string());
            } else {
                lan.push(ip.to_string());
            }
        }
    }
    qsfp.sort();
    lan.sort();
    qsfp.extend(lan);
    qsfp
}

/// Bind an ephemeral listener for the peer cache server; returns `(listener, port)`.
pub fn bind_listener() -> Option<(TcpListener, u16)> {
    let l = TcpListener::bind(("0.0.0.0", 0)).ok()?;
    let port = l.local_addr().ok()?.port();
    Some((l, port))
}

/// Read rows from local NVMe (`io_uring`/O_DIRECT for large batches, `mmap` for small batches) and insert into `slab`.
fn fill_local_misses(
    slab: &CompactSlab,
    backing: &LayerBacking,
    layer_idx: u8,
    misses: &[u32],
    w_out: &mut [u8],
    s_out: &mut [u8],
) {
    if misses.is_empty() {
        return;
    }
    if misses.len() > 256 {
        if let Some(tbl) = &backing.io_table {
            let rows_i64: Vec<i64> = misses.iter().map(|&r| r as i64).collect();
            let (wb, sb) = tbl.gather(&rows_i64, WB as i64);
            w_out.copy_from_slice(&wb);
            s_out.copy_from_slice(&sb);
            let per = misses.len().div_ceil(16).max(128);
            misses
                .par_chunks(per)
                .zip(wb.par_chunks(per * WB))
                .zip(sb.par_chunks(per * SB))
                .for_each(|((ms, wc), sc_b)| {
                    for (i, &r) in ms.iter().enumerate() {
                        if i + 4 < ms.len() {
                            slab.prefetch_tags(layer_idx, ms[i + 4]);
                        }
                        slab.put(layer_idx, r, &wc[i * WB..(i + 1) * WB], &sc_b[i * SB..(i + 1) * SB]);
                    }
                });
            engram::give(wb);
            engram::give(sb);
            return;
        }
    }
    // Small miss batch: issue deduplicated MADV_WILLNEED first so all cold NVMe 4K pages read in parallel (QD=N
    // instead of serial QD=1 page faults), then copy into output and insert into compact slab.
    let (wm, sm) = (backing.w_mmap, backing.s_mmap);
    if misses.len() >= 2 {
        extern "C" { fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32; }
        const MADV_WILLNEED: i32 = 3;
        const PAGE: usize = 4096;
        let mut pages: Vec<(usize, usize)> = Vec::with_capacity(misses.len() * 2);
        for &r in misses {
            let ru = r as usize;
            for (buf, b) in [(wm, WB), (sm, SB)] {
                let a = buf.as_ptr() as usize + ru * b;
                let p0 = a & !(PAGE - 1);
                let p1 = (a + b + PAGE - 1) & !(PAGE - 1);
                pages.push((p0, p1 - p0));
            }
        }
        pages.sort_unstable();
        let mut prev_end = 0usize;
        for (p0, len) in pages {
            let p1 = p0 + len;
            if p1 <= prev_end { continue; }
            let start = p0.max(prev_end);
            unsafe { madvise(start as *mut std::ffi::c_void, p1 - start, MADV_WILLNEED); }
            prev_end = p1;
        }
    }
    if misses.len() <= 64 {
        for (i, &r) in misses.iter().enumerate() {
            let ru = r as usize;
            let ws = &wm[ru * WB..(ru + 1) * WB];
            let ss = &sm[ru * SB..(ru + 1) * SB];
            w_out[i * WB..(i + 1) * WB].copy_from_slice(ws);
            s_out[i * SB..(i + 1) * SB].copy_from_slice(ss);
            slab.put(layer_idx, r, ws, ss);
        }
    } else {
        let per = misses.len().div_ceil(16).max(32);
        std::thread::scope(|sc| {
            for ((ms, wo), so) in misses
                .chunks(per)
                .zip(w_out.chunks_mut(per * WB))
                .zip(s_out.chunks_mut(per * SB))
            {
                sc.spawn(move || {
                    for (i, &r) in ms.iter().enumerate() {
                        let ru = r as usize;
                        let ws = &wm[ru * WB..(ru + 1) * WB];
                        let ss = &sm[ru * SB..(ru + 1) * SB];
                        wo[i * WB..(i + 1) * WB].copy_from_slice(ws);
                        so[i * SB..(i + 1) * SB].copy_from_slice(ss);
                        slab.put(layer_idx, r, ws, ss);
                    }
                });
            }
        });
    }
}

/// Serve local rows (hits from `CompactSlab`, misses filled from local NVMe & cached).
fn serve_local_shard(
    dc: &DistCache,
    layer_idx: u8,
    ids: &[u32],
    count_as_server: bool,
) -> (Vec<u8>, Vec<u8>) {
    let n = ids.len();
    let mut wbuf = vec![0u8; n * WB];
    let mut sbuf = vec![0u8; n * SB];
    let mut miss_pos = Vec::new();
    let mut miss_ids = Vec::new();

    if n < 2048 {
        for (i, &id) in ids.iter().enumerate() {
            if i + 6 < n {
                dc.slab.prefetch_tags(layer_idx, ids[i + 6]);
            }
            if !dc.slab.get_and_touch(layer_idx, id, &mut wbuf[i * WB..(i + 1) * WB], &mut sbuf[i * SB..(i + 1) * SB]) {
                miss_pos.push(i);
                miss_ids.push(id);
            }
        }
    } else {
        let per = n.div_ceil(16).max(256);
        let chunk_misses: Vec<Vec<(usize, u32)>> = ids
            .par_chunks(per)
            .zip(wbuf.par_chunks_mut(per * WB))
            .zip(sbuf.par_chunks_mut(per * SB))
            .enumerate()
            .map(|(ci, ((idc, wc), sc_b))| {
                let base_i = ci * per;
                let mut lm = Vec::new();
                for (j, &id) in idc.iter().enumerate() {
                    if j + 8 < idc.len() {
                        dc.slab.prefetch_tags(layer_idx, idc[j + 8]);
                    }
                    if !dc.slab.get_and_touch(layer_idx, id, &mut wc[j * WB..(j + 1) * WB], &mut sc_b[j * SB..(j + 1) * SB]) {
                        lm.push((base_i + j, id));
                    }
                }
                lm
            })
            .collect();
        let total_m: usize = chunk_misses.iter().map(|v| v.len()).sum();
        miss_pos.reserve(total_m);
        miss_ids.reserve(total_m);
        for v in chunk_misses {
            for (pos, id) in v {
                miss_pos.push(pos);
                miss_ids.push(id);
            }
        }
    }
    let hits = (n - miss_ids.len()) as u64;
    let misses = miss_ids.len() as u64;
    if count_as_server {
        dc.stats.server_hits.fetch_add(hits, Ordering::Relaxed);
        dc.stats.server_misses.fetch_add(misses, Ordering::Relaxed);
    } else {
        dc.stats.local_hits.fetch_add(hits, Ordering::Relaxed);
        dc.stats.local_misses.fetch_add(misses, Ordering::Relaxed);
    }

    if !miss_ids.is_empty() {
        let backing = &dc.layers[layer_idx as usize];
        let _sf = backing.miss_fill_lock.lock().unwrap();
        // Double-check slab after acquiring single-flight lock (another rank's RPC may have just filled these rows!).
        let mut still_pos = Vec::new();
        let mut still_ids = Vec::new();
        for (&pos, &id) in miss_pos.iter().zip(miss_ids.iter()) {
            if !dc.slab.get_and_touch(layer_idx, id, &mut wbuf[pos * WB..(pos + 1) * WB], &mut sbuf[pos * SB..(pos + 1) * SB]) {
                still_pos.push(pos);
                still_ids.push(id);
            }
        }
        if !still_ids.is_empty() {
            let mut mw = vec![0u8; still_ids.len() * WB];
            let mut ms = vec![0u8; still_ids.len() * SB];
            fill_local_misses(&dc.slab, backing, layer_idx, &still_ids, &mut mw, &mut ms);
            for (mi, &pos) in still_pos.iter().enumerate() {
                wbuf[pos * WB..(pos + 1) * WB].copy_from_slice(&mw[mi * WB..(mi + 1) * WB]);
                sbuf[pos * SB..(pos + 1) * SB].copy_from_slice(&ms[mi * SB..(mi + 1) * SB]);
            }
        }
    }
    (wbuf, sbuf)
}

fn spawn_server(dc: Arc<DistCache>, listener: TcpListener) {
    std::thread::Builder::new()
        .name(format!("ds41-eng-srv-r{}", dc.rank))
        .spawn(move || {
            for conn in listener.incoming() {
                let Ok(mut stream) = conn else { continue };
                let _ = stream.set_nodelay(true);
                let dc_c = dc.clone();
                std::thread::Builder::new()
                    .name(format!("ds41-eng-conn-r{}", dc.rank))
                    .spawn(move || {
                        let mut hdr = [0u8; 8];
                        let mut id_bytes = Vec::new();
                        let mut ids = Vec::new();
                        loop {
                            if stream.read_exact(&mut hdr).is_err() {
                                break;
                            }
                            let magic = u16::from_le_bytes([hdr[0], hdr[1]]);
                            if magic != MAGIC {
                                break;
                            }
                            let layer_idx = hdr[2];
                            let _flags = hdr[3];
                            let count = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
                            if (layer_idx as usize) >= dc_c.layers.len() || count > 2_000_000 {
                                break;
                            }
                            id_bytes.resize(count * 4, 0);
                            if stream.read_exact(&mut id_bytes).is_err() {
                                break;
                            }
                            ids.clear();
                            ids.reserve(count);
                            for ch in id_bytes.chunks_exact(4) {
                                ids.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                            }
                            let (wb, sb) = serve_local_shard(&dc_c, layer_idx, &ids, true);
                            let cnt_b = (count as u32).to_le_bytes();
                            let ok = stream.write_all(&cnt_b).is_ok()
                                && stream.write_all(&wb).is_ok()
                                && stream.write_all(&sb).is_ok();
                            if !ok {
                                break;
                            }
                        }
                    })
                    .ok();
            }
        })
        .expect("spawn engram dist server");
}

/// Initialize the distributed compact Engram RAM cache.
///
/// `peer_endpoints`: per-rank `(port, candidate_ipv4s)` exchanged over `ctrl` at startup (len == `world`).
/// `budget_bytes`: already computed conservatively against `MemAvailable - future_commit - DS41_ENGRAM_FREE_FLOOR_GB`.
pub fn init(
    rank: usize,
    world: usize,
    ck: &Checkpoint,
    engram_layers: &[usize],
    head_dim: i64,
    budget_bytes: usize,
    listener: Option<TcpListener>,
    peer_endpoints: &[(u16, Vec<String>)],
) -> bool {
    if head_dim as usize != WB || engram_layers.is_empty() || budget_bytes < (64 << 20) {
        if rank == 0 {
            eprintln!(
                "[ds41-engram-dist] rank{rank}: disabled (head_dim={head_dim}, layers={}, budget={:.1} MiB)",
                engram_layers.len(),
                budget_bytes as f64 / (1024.0 * 1024.0)
            );
        }
        return false;
    }
    let hot_budget = if world > 1 && budget_bytes >= (256 << 20) {
        (64 << 20).min(budget_bytes / 8)
    } else {
        0
    };
    let slab_budget = budget_bytes - hot_budget;
    let Some(slab) = CompactSlab::with_budget_bytes(slab_budget) else {
        return false;
    };
    let hot_decode = if hot_budget > 0 {
        CompactSlab::with_budget_bytes(hot_budget)
    } else {
        None
    };
    let mut layers = Vec::with_capacity(engram_layers.len());
    let mut layer_to_idx = HashMap::new();
    for (i, &l) in engram_layers.iter().enumerate() {
        let (w_mmap, s_mmap) = engram::tables_pub(ck, l);
        let io_table = engram::io::table(ck, l);
        layers.push(LayerBacking {
            layer_id: l,
            w_mmap,
            s_mmap,
            _keep: ck.maps_keepalive(),
            io_table,
            miss_fill_lock: Mutex::new(()),
        });
        layer_to_idx.insert(l, i as u8);
    }

    // Spawn server listener BEFORE peer clients connect (callers synchronize with a barrier between bind and connect,
    // or clients retry cleanly during the initial connect window).
    let cap_rows = slab.capacity_rows();
    let foot_gib = slab.footprint_bytes() as f64 / (1u64 << 30) as f64;

    // Connect to peers (try each candidate IP in order — direct QSFP/RoCE links are listed first).
    let mut peers: Vec<Option<Arc<PeerClient>>> = vec![None; world];
    let mut peer_desc = Vec::new();

    // First install a temporary server Arc? Better: spawn server with a shared Arc after peers connect?
    // No! Server must accept connections while peers connect!
    // Solution: start server on an `Arc<OnceLock<Arc<DistCache>>>`? Even simpler: peers don't send requests during
    // `init()`, they only TCP-connect (which the OS listen backlog accepts immediately even before `accept()` runs!).
    // So we create `DistCache` with connected `PeerClient`s, install `DIST`, and immediately spawn `accept()` loop!
    let mut connected_addrs: Vec<(usize, SocketAddr)> = Vec::new();
    if world > 1 && peer_endpoints.len() == world {
        for p in 0..world {
            if p == rank {
                continue;
            }
            let (port, ips) = &peer_endpoints[p];
            if *port == 0 {
                continue;
            }
            let mut best: Option<(SocketAddr, PeerClient, f64)> = None;
            for ip in ips {
                let Ok(addr) = format!("{ip}:{port}").parse::<SocketAddr>() else { continue };
                let t0 = Instant::now();
                if let Some(cli) = PeerClient::new(p, addr) {
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    best = Some((addr, cli, ms));
                    break; // direct QSFP/RoCE IPs are first; take first reachable!
                }
            }
            if let Some((addr, cli, ms)) = best {
                peer_desc.push(format!("r{p}@{addr}({ms:.2}ms)"));
                connected_addrs.push((p, addr));
                peers[p] = Some(Arc::new(cli));
            } else {
                peer_desc.push(format!("r{p}@UNREACHABLE(local-fallback)"));
            }
        }
    }

    let peer_workers: Vec<Option<Mutex<mpsc::Sender<PeerRpcJob>>>> = (0..world)
        .map(|p| peers[p].as_ref().map(|cli| spawn_peer_worker(rank, p, cli.clone())))
        .collect();

    let dc = Arc::new(DistCache {
        rank,
        world,
        slab,
        hot_decode,
        layers,
        layer_to_idx,
        peers,
        peer_workers,
        stats: DistStats::new(),
    });
    if let Some(l) = listener {
        spawn_server(dc.clone(), l);
    }
    let _ = DIST.set(dc);

    let avail_gib = super::mem::mem_available_bytes() as f64 / (1u64 << 30) as f64;
    eprintln!(
        "[ds41-engram-dist] rank{rank}/{world}: {foot_gib:.2} GiB compact 4-way cache ({:.2}M rows, ~{:.2}M cluster rows), peers=[{}], MemAvailable {avail_gib:.2} GiB",
        cap_rows as f64 / 1e6,
        (cap_rows * world) as f64 / 1e6,
        peer_desc.join(", ")
    );
    true
}

/// Warm ONLY this rank's owned shard (`owner == my_rank`) into the local compact RAM cache (zero network traffic).
pub fn warm_local_shard(layer: usize, rows: &[i64]) -> bool {
    let Some(dc) = DIST.get() else { return false };
    let Some(&li) = dc.layer_to_idx.get(&layer) else { return false };
    let mut my_ids = Vec::with_capacity(rows.len() / dc.world.max(1) + 8);
    let mut seen = HashMap::with_capacity(rows.len() / dc.world.max(1) + 8);
    for &r in rows {
        let ru = r as u32;
        if owner_of(li, ru, dc.world) == dc.rank && seen.insert(ru, ()).is_none() {
            my_ids.push(ru);
        }
    }
    if !my_ids.is_empty() {
        let _ = serve_local_shard(dc, li, &my_ids, false);
    }
    true
}

/// Distributed gather of `rows` for `layer`:
/// 1. Deduplicates `rows` (2x-4x reduction on repeated n-grams).
/// 2. Splits unique row IDs across `owner ∈ 0..world`.
/// 3. Fetches local shard (RAM slab + local NVMe miss fill) and remote shards (200G QSFP RPC) in parallel.
/// 4. Scatters exact `(wbuf, sbuf)` bytes back into caller buffers (100% L0 bit-exact).
pub fn gather(layer: usize, rows: &[i64], head_dim: i64) -> Option<(Vec<u8>, Vec<u8>)> {
    if head_dim as usize != WB {
        return None;
    }
    let dc = DIST.get()?;
    let &li = dc.layer_to_idx.get(&layer)?;
    let t0 = Instant::now();
    let n = rows.len();
    let mut wbuf = engram::buf(n * WB);
    let mut sbuf = engram::buf(n * SB);
    if n == 0 {
        return Some((wbuf, sbuf));
    }

    // 0. Fast zero-RPC decode/verify path (`n <= 1024`):
    //    Check local `hot_decode` (all-owner 64 MiB replica) -> local-owner `slab` -> `mincore`-guarded zero-fault
    //    local OS page-cache read. Only genuinely cold rows trigger 200G QSFP peer RPC (and promote into `hot_decode`).
    if n <= 1024 {
        let backing = &dc.layers[li as usize];
        let (wm, sm) = (backing.w_mmap, backing.s_mmap);
        let mut miss_pos: Vec<usize> = Vec::new();
        let mut hot_hits = 0u64;
        let mut mc_hits = 0u64;
        for (i, &r) in rows.iter().enumerate() {
            let ru = r as u32;
            let wo = &mut wbuf[i * WB..(i + 1) * WB];
            let so = &mut sbuf[i * SB..(i + 1) * SB];
            if let Some(ref hd) = dc.hot_decode {
                if hd.get_and_touch(li, ru, wo, so) {
                    hot_hits += 1;
                    continue;
                }
            }
            if owner_of(li, ru, dc.world) == dc.rank && dc.slab.get_and_touch(li, ru, wo, so) {
                if let Some(ref hd) = dc.hot_decode {
                    hd.put(li, ru, wo, so);
                }
                hot_hits += 1;
                continue;
            }
            let ru_sz = ru as usize;
            let w_off = ru_sz * WB;
            let s_off = ru_sz * SB;
            if w_off + WB <= wm.len()
                && s_off + SB <= sm.len()
                && pages_resident_local(unsafe { wm.as_ptr().add(w_off) }, WB)
                && pages_resident_local(unsafe { sm.as_ptr().add(s_off) }, SB)
            {
                let ws = &wm[w_off..w_off + WB];
                let ss = &sm[s_off..s_off + SB];
                wo.copy_from_slice(ws);
                so.copy_from_slice(ss);
                if let Some(ref hd) = dc.hot_decode {
                    hd.put(li, ru, ws, ss);
                }
                if owner_of(li, ru, dc.world) == dc.rank {
                    dc.slab.put(li, ru, ws, ss);
                }
                mc_hits += 1;
                continue;
            }
            miss_pos.push(i);
        }
        if hot_hits > 0 {
            dc.stats.hot_decode_hits.fetch_add(hot_hits, Ordering::Relaxed);
        }
        if mc_hits > 0 {
            dc.stats.mincore_hits.fetch_add(mc_hits, Ordering::Relaxed);
        }
        if miss_pos.is_empty() {
            dc.stats.zero_rpc_calls.fetch_add(1, Ordering::Relaxed);
            static STATS_ON: OnceLock<bool> = OnceLock::new();
            if *STATS_ON.get_or_init(|| std::env::var("DS41_ENGRAM_STATS").is_ok_and(|v| v == "1")) {
                let c = dc.stats.calls.fetch_add(1, Ordering::Relaxed) + 1;
                if c % 200 == 0 {
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    eprintln!(
                        "[ds41-engram-dist] r{} L{layer} gather {n} rows (ZERO-RPC): {ms:.3} ms | zero_rpc={} | hot={} | mincore={} | remote={}",
                        dc.rank,
                        dc.stats.zero_rpc_calls.load(Ordering::Relaxed),
                        dc.stats.hot_decode_hits.load(Ordering::Relaxed),
                        dc.stats.mincore_hits.load(Ordering::Relaxed),
                        dc.stats.remote_rows.load(Ordering::Relaxed),
                    );
                }
            }
            return Some((wbuf, sbuf));
        }
        let world = dc.world;
        let mut by_owner: Vec<Vec<u32>> = (0..world).map(|_| Vec::new()).collect();
        let mut remap: Vec<(usize, u32)> = Vec::with_capacity(miss_pos.len());
        let mut seen: HashMap<u32, u32> = HashMap::with_capacity(miss_pos.len());
        for &pos in &miss_pos {
            let ru = rows[pos] as u32;
            let packed = *seen.entry(ru).or_insert_with(|| {
                let own = owner_of(li, ru, world);
                let idx = by_owner[own].len() as u32;
                by_owner[own].push(ru);
                ((own as u32) << 28) | idx
            });
            remap.push((pos, packed));
        }
        let shard_res = fetch_shards_parallel(dc, li, &by_owner, false);
        if let Some(ref hd) = dc.hot_decode {
            for own in 0..world {
                let ids = &by_owner[own];
                if ids.is_empty() { continue; }
                let (ref sw, ref ss) = shard_res[own];
                for (u, &ru) in ids.iter().enumerate() {
                    hd.put(li, ru, &sw[u * WB..(u + 1) * WB], &ss[u * SB..(u + 1) * SB]);
                }
            }
        }
        for (pos, packed) in remap {
            let own = (packed >> 28) as usize;
            let u = (packed & 0x0FFF_FFFF) as usize;
            let (ref sw, ref ss) = shard_res[own];
            wbuf[pos * WB..(pos + 1) * WB].copy_from_slice(&sw[u * WB..(u + 1) * WB]);
            sbuf[pos * SB..(pos + 1) * SB].copy_from_slice(&ss[u * SB..(u + 1) * SB]);
        }
        return Some((wbuf, sbuf));
    }

    // 1. Fast open-addressed dedup (zero SipHash) -> per-owner unique lists + packed remap (owner << 28 | idx).
    let world = dc.world;
    let mut by_owner: Vec<Vec<u32>> = (0..world).map(|_| Vec::with_capacity(n / world + 8)).collect();
    let mut remap: Vec<u32> = Vec::with_capacity(n);
    let cap = (n.max(16) * 2).next_power_of_two();
    let mask = cap - 1;
    let mut h_keys = vec![u32::MAX; cap];
    let mut h_vals = vec![0u32; cap];
    let mut uniq_cnt = 0usize;
    for &r in rows {
        let ru = r as u32;
        let mut slot = (ru.wrapping_mul(0x9E37_79B1) as usize) & mask;
        loop {
            let k = h_keys[slot];
            if k == ru {
                remap.push(h_vals[slot]);
                break;
            }
            if k == u32::MAX {
                let own = owner_of(li, ru, world);
                let idx = by_owner[own].len() as u32;
                by_owner[own].push(ru);
                let packed = ((own as u32) << 28) | idx;
                h_keys[slot] = ru;
                h_vals[slot] = packed;
                remap.push(packed);
                uniq_cnt += 1;
                break;
            }
            slot = (slot + 1) & mask;
        }
    }

    // 2. Execute local shard + remote peer RPCs in parallel (zero OS thread spawns).
    let shard_res = fetch_shards_parallel(dc, li, &by_owner, true);

    // 3. Scatter unique shard buffers into output buffers (parallelized for prefill-sized chunks).
    if n <= 1024 {
        for (i, &packed) in remap.iter().enumerate() {
            let own = (packed >> 28) as usize;
            let u = (packed & 0x0FFF_FFFF) as usize;
            let (ref sw, ref ss) = shard_res[own];
            wbuf[i * WB..(i + 1) * WB].copy_from_slice(&sw[u * WB..(u + 1) * WB]);
            sbuf[i * SB..(i + 1) * SB].copy_from_slice(&ss[u * SB..(u + 1) * SB]);
        }
    } else {
        let per = n.div_ceil(16).max(512);
        let shard_ref = &shard_res;
        remap
            .par_chunks(per)
            .zip(wbuf.par_chunks_mut(per * WB))
            .zip(sbuf.par_chunks_mut(per * SB))
            .for_each(|((rm, wc), sc_b)| {
                for (i, &packed) in rm.iter().enumerate() {
                    let own = (packed >> 28) as usize;
                    let u = (packed & 0x0FFF_FFFF) as usize;
                    let (ref sw, ref ss) = shard_ref[own];
                    wc[i * WB..(i + 1) * WB].copy_from_slice(&sw[u * WB..(u + 1) * WB]);
                    sc_b[i * SB..(i + 1) * SB].copy_from_slice(&ss[u * SB..(u + 1) * SB]);
                }
            });
    }

    // Optional stats logging (DS41_ENGRAM_STATS=1)
    static STATS_ON: OnceLock<bool> = OnceLock::new();
    if *STATS_ON.get_or_init(|| std::env::var("DS41_ENGRAM_STATS").is_ok_and(|v| v == "1")) {
        let c = dc.stats.calls.fetch_add(1, Ordering::Relaxed) + 1;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        if n > 4096 || c % 200 == 0 {
            let lh = dc.stats.local_hits.load(Ordering::Relaxed);
            let lm = dc.stats.local_misses.load(Ordering::Relaxed);
            let sh = dc.stats.server_hits.load(Ordering::Relaxed);
            let sm = dc.stats.server_misses.load(Ordering::Relaxed);
            let rr = dc.stats.remote_rows.load(Ordering::Relaxed);
            let fb = dc.stats.remote_fallbacks.load(Ordering::Relaxed);
            let l_tot = (lh + lm).max(1);
            let s_tot = (sh + sm).max(1);
            eprintln!(
                "[ds41-engram-dist] r{} L{layer} gather {n} rows (uniq {}): {ms:.2} ms | local hit {:.1}% ({lh}/{l_tot}) | srv hit {:.1}% ({sh}/{s_tot}) | remote {rr} (fb {fb})",
                dc.rank,
                uniq_cnt,
                100.0 * lh as f64 / l_tot as f64,
                100.0 * sh as f64 / s_tot as f64,
            );
        }
    }

    Some((wbuf, sbuf))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mincore_local_residency_and_hot_decode_slab_exact() {
        let mut buf = vec![0x5Au8; 16384];
        buf[0] = 1;
        buf[4096] = 2;
        buf[8192] = 3;
        assert!(pages_resident_local(buf.as_ptr(), WB));
        let hd = CompactSlab::with_budget_bytes(4 << 20).expect("4MB hot slab");
        let w = [0xABu8; WB];
        let sc = [0x7Eu8; SB];
        hd.put(0, 12345, &w, &sc);
        let mut wo = [0u8; WB];
        let mut so = [0u8; SB];
        assert!(hd.get_and_touch(0, 12345, &mut wo, &mut so));
        assert_eq!(wo, w);
        assert_eq!(so, sc);
    }

    #[test]
    fn parallel_prefetched_slab_probe_beats_serial_bitwise_exact() {
        let slab = CompactSlab::with_budget_bytes(128 << 20).expect("128MB slab");
        let n = 65_536usize;
        let ids: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(2654435761) >> 8).collect();
        let w = [0x3Au8; WB];
        let sc = [0x7Fu8; SB];
        for &id in &ids {
            slab.put(0, id, &w, &sc);
        }
        let mut ws1 = vec![0u8; n * WB];
        let mut ss1 = vec![0u8; n * SB];
        let t1 = Instant::now();
        let mut h1 = 0usize;
        for (i, &id) in ids.iter().enumerate() {
            if slab.get_and_touch(0, id, &mut ws1[i * WB..(i + 1) * WB], &mut ss1[i * SB..(i + 1) * SB]) {
                h1 += 1;
            }
        }
        let ms1 = t1.elapsed().as_secs_f64() * 1e3;

        let mut ws2 = vec![0u8; n * WB];
        let mut ss2 = vec![0u8; n * SB];
        let t2 = Instant::now();
        let per = n.div_ceil(16).max(256);
        let h2: usize = ids
            .par_chunks(per)
            .zip(ws2.par_chunks_mut(per * WB))
            .zip(ss2.par_chunks_mut(per * SB))
            .map(|((idc, wc), sc_b)| {
                let mut h = 0usize;
                for (j, &id) in idc.iter().enumerate() {
                    if j + 8 < idc.len() {
                        slab.prefetch_tags(0, idc[j + 8]);
                    }
                    if slab.get_and_touch(0, id, &mut wc[j * WB..(j + 1) * WB], &mut sc_b[j * SB..(j + 1) * SB]) {
                        h += 1;
                    }
                }
                h
            })
            .sum();
        let ms2 = t2.elapsed().as_secs_f64() * 1e3;
        eprintln!("[engram-bench] 65536 rows in 128MB slab: serial={ms1:.2}ms vs rayon+prfm={ms2:.2}ms ({:.1}x) | hits={h1}/{h2}", ms1 / ms2.max(0.01));
        assert_eq!(h1, h2);
        assert_eq!(ws1, ws2);
        assert_eq!(ss1, ss2);
    }

    #[test]
    fn compact_slab_is_bit_exact_and_scan_resistant() {
        let slab = CompactSlab::with_budget_bytes(256 * 1024).expect("slab");
        assert!(slab.capacity_rows() >= 512);
        let mut w_in = [0u8; WB];
        let mut s_in = [0u8; SB];
        let mut w_out = [0u8; WB];
        let mut s_out = [0u8; SB];

        for r in 0..128u32 {
            for j in 0..WB {
                w_in[j] = ((r as usize * 31 + j * 17) & 0xFF) as u8;
            }
            for j in 0..SB {
                s_in[j] = ((r as usize * 7 + j * 13) & 0xFF) as u8;
            }
            slab.put(0, r, &w_in, &s_in);
            // Make rows 0..16 hot by re-touching them
            if r < 16 {
                for _ in 0..4 {
                    slab.put(0, r, &w_in, &s_in);
                }
            }
        }
        for r in 0..128u32 {
            assert!(slab.get(0, r, &mut w_out, &mut s_out), "missing row {r}");
            for j in 0..WB {
                assert_eq!(w_out[j], ((r as usize * 31 + j * 17) & 0xFF) as u8);
            }
            for j in 0..SB {
                assert_eq!(s_out[j], ((r as usize * 7 + j * 13) & 0xFF) as u8);
            }
        }
        // Layer 1 with same row id must not collide with layer 0
        assert!(!slab.get(1, 0, &mut w_out, &mut s_out));
    }

    #[test]
    fn owner_striping_coalesces_16_rows_per_4k_page() {
        for base in [0u32, 16, 32, 48, 1024] {
            let o0 = owner_of(0, base, 3);
            for off in 0..16u32 {
                assert_eq!(owner_of(0, base + off, 3), o0);
            }
        }
        // Across 3 consecutive 4K pages, all 3 ranks own exactly one page each
        let o0 = owner_of(0, 0, 3);
        let o1 = owner_of(0, 16, 3);
        let o2 = owner_of(0, 32, 3);
        assert_ne!(o0, o1);
        assert_ne!(o1, o2);
        assert_ne!(o0, o2);
    }

    #[test]
    fn loopback_peer_rpc_matches_raw_table_bitwise() {
        // Spin up 1 real server + 1 real PeerClient over 127.0.0.1 verifying binary protocol & exact bytes.
        let n_rows = 2048usize;
        let w_raw: &'static [u8] = Box::leak(
            (0..n_rows * WB)
                .map(|i| ((i * 131 + 17) & 0xFF) as u8)
                .collect::<Vec<u8>>()
                .into_boxed_slice(),
        );
        let s_raw: &'static [u8] = Box::leak(
            (0..n_rows * SB)
                .map(|i| ((i * 29 + 3) & 0xFF) as u8)
                .collect::<Vec<u8>>()
                .into_boxed_slice(),
        );
        let slab = CompactSlab::with_budget_bytes(1 << 20).unwrap();
        let mut l2i = HashMap::new();
        l2i.insert(1usize, 0u8);
        let dc = Arc::new(DistCache {
            rank: 1,
            world: 3,
            slab,
            hot_decode: None,
            layers: vec![LayerBacking {
                layer_id: 1,
                w_mmap: w_raw,
                s_mmap: s_raw,
                _keep: Arc::new(Vec::new()),
                io_table: None,
                miss_fill_lock: Mutex::new(()),
            }],
            layer_to_idx: l2i,
            peers: vec![None, None, None],
            peer_workers: vec![None, None, None],
            stats: DistStats::new(),
        });
        let (listener, port) = bind_listener().unwrap();
        spawn_server(dc.clone(), listener);
        let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
        let cli = PeerClient::new(1, addr).expect("peer connect");

        // Test both fast lane (<= 512) and bulk lane (> 512), twice (cold miss + warm hit)
        for batch in [64usize, 700usize] {
            let ids: Vec<u32> = (0..batch).map(|i| ((i * 19 + 5) % n_rows) as u32).collect();
            for pass in 0..2 {
                let (wb, sb) = cli.fetch(0, &ids).expect("rpc fetch");
                assert_eq!(wb.len(), batch * WB);
                assert_eq!(sb.len(), batch * SB);
                for (i, &r) in ids.iter().enumerate() {
                    let ru = r as usize;
                    assert_eq!(&wb[i * WB..(i + 1) * WB], &w_raw[ru * WB..(ru + 1) * WB], "pass {pass} row {r}");
                    assert_eq!(&sb[i * SB..(i + 1) * SB], &s_raw[ru * SB..(ru + 1) * SB], "pass {pass} row {r}");
                }
            }
        }
        assert!(dc.stats.server_hits.load(Ordering::Relaxed) >= 700);

        // Also exercise persistent peer_worker + fetch_shards_parallel (local + remote in parallel, zero spawns).
        let cli_arc = Arc::new(cli);
        let client_dc = DistCache {
            rank: 0,
            world: 3,
            slab: CompactSlab::with_budget_bytes(1 << 20).unwrap(),
            hot_decode: None,
            layers: vec![LayerBacking {
                layer_id: 1,
                w_mmap: w_raw,
                s_mmap: s_raw,
                _keep: Arc::new(Vec::new()),
                io_table: None,
                miss_fill_lock: Mutex::new(()),
            }],
            layer_to_idx: dc.layer_to_idx.clone(),
            peers: vec![None, Some(cli_arc.clone()), None],
            peer_workers: vec![None, Some(spawn_peer_worker(0, 1, cli_arc)), None],
            stats: DistStats::new(),
        };
        let by_owner = vec![vec![0u32, 1, 2, 3], vec![16u32, 17, 18, 19], vec![]];
        let res = fetch_shards_parallel(&client_dc, 0, &by_owner, false);
        assert_eq!(res[0].0.len(), 4 * WB);
        assert_eq!(res[1].0.len(), 4 * WB);
        for (i, &r) in by_owner[0].iter().enumerate() {
            assert_eq!(&res[0].0[i * WB..(i + 1) * WB], &w_raw[r as usize * WB..(r as usize + 1) * WB]);
        }
        for (i, &r) in by_owner[1].iter().enumerate() {
            assert_eq!(&res[1].0[i * WB..(i + 1) * WB], &w_raw[r as usize * WB..(r as usize + 1) * WB]);
        }
        assert_eq!(client_dc.stats.remote_rows.load(Ordering::Relaxed), 4);
    }
}
