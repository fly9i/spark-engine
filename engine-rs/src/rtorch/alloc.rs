// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Pure-Rust CUDA caching allocator with CUDA-Graph private pools, cross-stream event safety,
//! memory fraction cap, and pinned host memory support (replaces libtorch CUDACachingAllocator).

use super::TchError;
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

extern "C" {
    fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> i32;
    fn cudaFree(dev_ptr: *mut c_void) -> i32;
    fn cudaHostAlloc(ptr: *mut *mut c_void, size: usize, flags: u32) -> i32;
    fn cudaFreeHost(ptr: *mut c_void) -> i32;
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    fn cudaEventCreateWithFlags(ev: *mut *mut c_void, flags: u32) -> i32;
    fn cudaEventRecord(ev: *mut c_void, stream: *mut c_void) -> i32;
    fn cudaEventQuery(ev: *mut c_void) -> i32;
    fn cudaEventSynchronize(ev: *mut c_void) -> i32;
    fn cudaEventDestroy(ev: *mut c_void) -> i32;
    fn cudaThreadExchangeStreamCaptureMode(mode: *mut i32) -> i32;
    fn rs_current_stream() -> *mut c_void;
}

const CUDA_EVENT_DISABLE_TIMING: u32 = 2;
const CUDA_CAPTURE_MODE_RELAXED: i32 = 2;
const CUDA_ERROR_NOT_READY: i32 = 600;

thread_local! {
    static ACTIVE_GRAPH_POOL: Cell<i64> = const { Cell::new(0) };
}

fn align_size(bytes: usize) -> usize {
    if bytes == 0 {
        return 512;
    }
    if bytes <= 512 {
        return 512;
    }
    if bytes <= (1 << 20) {
        // Round up to next multiple of 512 B (or 4 KiB above 64 KiB)
        let a = if bytes <= 65536 { 512 } else { 4096 };
        return (bytes + a - 1) & !(a - 1);
    }
    // Above 1 MiB: round up to 1/8th power-of-two step (at least 64 KiB aligned)
    // to keep fragmentation < 12.5% while maximizing block reuse across prefill shapes.
    let a = (bytes / 8).next_power_of_two().clamp(65536, 2 << 20);
    (bytes + a - 1) & !(a - 1)
}

const SMALL_SLAB_CUTOFF: usize = 4 << 20;
const EAGER_SLAB_BYTES: usize = 32 << 20;
const GRAPH_SLAB_BYTES: usize = 8 << 20;
/// O(1) direct-indexed free buckets for small blocks (512 B ..= 64 KiB, 512 B step -> 128 buckets).
const SMALL_BUCKET_MAX: usize = 65536;
const SMALL_BUCKET_STEP: usize = 512;
const SMALL_BUCKET_COUNT: usize = SMALL_BUCKET_MAX / SMALL_BUCKET_STEP;

#[inline]
fn small_bucket_idx(size: usize) -> Option<usize> {
    if size >= SMALL_BUCKET_STEP && size <= SMALL_BUCKET_MAX && (size & (SMALL_BUCKET_STEP - 1)) == 0 {
        Some((size >> 9) - 1)
    } else {
        None
    }
}
/// Sentinel stream key for eager (`pool == 0`) blocks that are known to be idle across ALL streams
/// (brand-new slab remainders from side streams, and cross-stream frees whose CUDA events completed).
const GLOBAL_STREAM: usize = usize::MAX;

struct Slab {
    base: usize,
    total: usize,
    pool: i64,
    live_bytes: usize,
}

struct LiveBlock {
    size: usize,
    pool: i64,
    stream: usize,
    slab_id: usize,
    extra_streams: Vec<usize>,
}

struct PendingFree {
    ptr: usize,
    size: usize,
    pool: i64,
    slab_id: usize,
    events: Vec<*mut c_void>,
}

// Raw CUDA pointers are process-global handles guarded by the Allocator mutex.
unsafe impl Send for PendingFree {}

struct AllocState {
    // Active allocations: ptr -> LiveBlock
    live: HashMap<usize, LiveBlock>,
    // Device slabs returned by cudaMalloc: slab_base -> Slab
    slabs: HashMap<usize, Slab>,
    // Per-(pool, stream) O(1) small-block buckets (<= 64 KiB, 128 fixed slots) + BTreeMap for > 64 KiB.
    // Paired with `free_by_addr` for O(log N) adjacent free-block coalescing within each slab.
    small_buckets: HashMap<(i64, usize), (u128, Vec<Vec<(usize, usize)>>)>,
    free_lists: HashMap<(i64, usize), BTreeMap<usize, Vec<(usize, usize)>>>,
    free_by_addr: HashMap<(i64, usize), BTreeMap<usize, (usize, usize)>>,
    // Blocks freed across streams (or from pool 0) while a CUDA graph capture is active:
    // (pool, stream, size, ptr, slab_id)
    graph_deferred: Vec<(i64, usize, usize, usize, usize)>,
    // Blocks waiting for cross-stream events to complete before reuse
    pending: Vec<PendingFree>,
    // Pools whose owning non-shared graph was destroyed (freeable by empty_cache)
    dead_pools: HashSet<i64>,
    // Event cache to avoid frequent cudaEventCreate/Destroy
    ev_pool: Vec<*mut c_void>,

    allocated: i64,
    peak_allocated: i64,
    reserved: i64,
    peak_reserved: i64,
    cap: i64, // 0 = unlimited
    num_alloc_retries: i64,
    num_device_free: i64,
    num_ooms: i64,
}

unsafe impl Send for AllocState {}

impl AllocState {
    fn new() -> Self {
        Self {
            live: HashMap::with_capacity(4096),
            slabs: HashMap::with_capacity(1024),
            small_buckets: HashMap::new(),
            free_lists: HashMap::new(),
            free_by_addr: HashMap::new(),
            graph_deferred: Vec::new(),
            pending: Vec::new(),
            dead_pools: HashSet::new(),
            ev_pool: Vec::new(),
            allocated: 0,
            peak_allocated: 0,
            reserved: 0,
            peak_reserved: 0,
            cap: 0,
            num_alloc_retries: 0,
            num_device_free: 0,
            num_ooms: 0,
        }
    }

    fn get_event(&mut self) -> *mut c_void {
        if let Some(ev) = self.ev_pool.pop() {
            return ev;
        }
        let mut ev = std::ptr::null_mut();
        let rc = unsafe { cudaEventCreateWithFlags(&mut ev, CUDA_EVENT_DISABLE_TIMING) };
        assert_eq!(rc, 0, "cudaEventCreateWithFlags failed: {rc}");
        ev
    }

    fn put_event(&mut self, ev: *mut c_void) {
        if self.ev_pool.len() < 256 {
            self.ev_pool.push(ev);
        } else {
            unsafe { let _ = cudaEventDestroy(ev); }
        }
    }

    fn remove_from_size_list(&mut self, key: (i64, usize), size: usize, ptr: usize) {
        if let Some(bi) = small_bucket_idx(size) {
            if let Some((mask, buckets)) = self.small_buckets.get_mut(&key) {
                let vec = &mut buckets[bi];
                if let Some(pos) = vec.iter().position(|&(p, _)| p == ptr) {
                    vec.swap_remove(pos);
                }
                if vec.is_empty() {
                    *mask &= !(1u128 << bi);
                }
            }
            return;
        }
        if let Some(map) = self.free_lists.get_mut(&key) {
            if let Some(vec) = map.get_mut(&size) {
                if let Some(pos) = vec.iter().position(|&(p, _)| p == ptr) {
                    vec.swap_remove(pos);
                }
                if vec.is_empty() {
                    map.remove(&size);
                }
            }
        }
    }

    fn push_free(&mut self, pool: i64, stream: usize, mut size: usize, mut ptr: usize, slab_id: usize) {
        let key = (pool, stream);
        // Coalesce with adjacent free predecessor / successor in the same slab & (pool, stream)
        let prev = self
            .free_by_addr
            .get(&key)
            .and_then(|m| m.range(..ptr).next_back().map(|(&p, &(sz, sid))| (p, sz, sid)));
        if let Some((pp, psz, psid)) = prev {
            if psid == slab_id && pp + psz == ptr {
                self.free_by_addr.get_mut(&key).unwrap().remove(&pp);
                self.remove_from_size_list(key, psz, pp);
                ptr = pp;
                size += psz;
            }
        }
        let next = self
            .free_by_addr
            .get(&key)
            .and_then(|m| m.get(&(ptr + size)).copied().map(|(sz, sid)| (ptr + size, sz, sid)));
        if let Some((np, nsz, nsid)) = next {
            if nsid == slab_id {
                self.free_by_addr.get_mut(&key).unwrap().remove(&np);
                self.remove_from_size_list(key, nsz, np);
                size += nsz;
            }
        }
        self.free_by_addr.entry(key).or_default().insert(ptr, (size, slab_id));
        if let Some(bi) = small_bucket_idx(size) {
            let (mask, buckets) = self.small_buckets.entry(key).or_insert_with(|| (0u128, vec![Vec::new(); SMALL_BUCKET_COUNT]));
            buckets[bi].push((ptr, slab_id));
            *mask |= 1u128 << bi;
        } else {
            self.free_lists
                .entry(key)
                .or_default()
                .entry(size)
                .or_default()
                .push((ptr, slab_id));
        }
    }

    fn poll_pending(&mut self, block: bool) {
        if self.pending.is_empty() {
            return;
        }
        let mut i = 0;
        while i < self.pending.len() {
            let done = if block {
                for &ev in &self.pending[i].events {
                    unsafe { let _ = cudaEventSynchronize(ev); }
                }
                true
            } else {
                self.pending[i].events.iter().all(|&ev| {
                    let rc = unsafe { cudaEventQuery(ev) };
                    rc != CUDA_ERROR_NOT_READY
                })
            };
            if done {
                let pf = self.pending.swap_remove(i);
                for ev in pf.events {
                    self.put_event(ev);
                }
                // All recorded streams have completed: return to GLOBAL_STREAM (for pool 0) so ANY stream can reuse it!
                let dst_stream = if pf.pool == 0 { GLOBAL_STREAM } else { 0 };
                self.push_free(pf.pool, dst_stream, pf.size, pf.ptr, pf.slab_id);
            } else {
                i += 1;
            }
        }
    }

    fn pop_from_key(&mut self, key: (i64, usize), need: usize) -> Option<(usize, usize, usize)> {
        // O(1) fast path for small blocks (<= 64 KiB): exact-size bucket first, then nearby small bucket.
        let mut found: Option<(usize, usize, usize)> = None;
        if let Some(bi0) = small_bucket_idx(need) {
            if let Some((mask, buckets)) = self.small_buckets.get_mut(&key) {
                let avail = *mask >> bi0;
                if avail != 0 {
                    let bi = bi0 + avail.trailing_zeros() as usize;
                    if let Some((ptr, slab_id)) = buckets[bi].pop() {
                        if buckets[bi].is_empty() {
                            *mask &= !(1u128 << bi);
                        }
                        found = Some(((bi + 1) * SMALL_BUCKET_STEP, ptr, slab_id));
                    }
                }
            }
        }
        let (found_sz, ptr, slab_id) = if let Some(hit) = found {
            hit
        } else {
            let fsz = {
                let map = self.free_lists.get(&key)?;
                // Best-fit smallest block >= need (splits any oversized block, coalesces back on free!)
                *map.range(need..).next().map(|(sz, _)| sz)?
            };
            let (p, sid) = {
                let map = self.free_lists.get_mut(&key)?;
                let vec = map.get_mut(&fsz)?;
                let item = vec.pop()?;
                if vec.is_empty() {
                    map.remove(&fsz);
                }
                item
            };
            (fsz, p, sid)
        };
        if let Some(addr_map) = self.free_by_addr.get_mut(&key) {
            addr_map.remove(&ptr);
        }
        let rem = found_sz - need;
        // Split if remainder is meaningful (>= 512 B for small/medium, or >= 64 KiB for large)
        let split_min = if need <= SMALL_SLAB_CUTOFF { 512 } else { 65536 };
        if rem >= split_min {
            self.push_free(key.0, key.1, rem, ptr + need, slab_id);
            return Some((ptr, need, slab_id));
        }
        Some((ptr, found_sz, slab_id))
    }

    fn pop_cached(&mut self, pool: i64, stream: usize, need: usize) -> Option<(usize, usize, usize)> {
        if let Some(hit) = self.pop_from_key((pool, stream), need) {
            return Some(hit);
        }
        if pool == 0 && stream != GLOBAL_STREAM {
            return self.pop_from_key((0, GLOBAL_STREAM), need);
        }
        None
    }

    fn release_free_blocks(&mut self, target_bytes: usize, include_default: bool, sync_pending: bool) -> usize {
        self.poll_pending(sync_pending);
        // Collect completely idle slabs (live_bytes == 0) in eligible pools, largest first
        let mut freeable: Vec<(usize, usize)> = self
            .slabs
            .values()
            .filter(|s| s.live_bytes == 0 && ((include_default && s.pool == 0) || self.dead_pools.contains(&s.pool)))
            .map(|s| (s.total, s.base))
            .collect();
        if freeable.is_empty() {
            return 0;
        }
        freeable.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        let mut victims: HashSet<usize> = HashSet::new();
        let mut planned = 0usize;
        for (sz, base) in freeable {
            victims.insert(base);
            planned += sz;
            if target_bytes > 0 && planned >= target_bytes {
                break;
            }
        }

        // Purge all small_buckets, free_lists & free_by_addr entries belonging to victim slabs
        self.small_buckets.retain(|_, (mask, buckets)| {
            let mut m = 0u128;
            for (bi, vec) in buckets.iter_mut().enumerate() {
                vec.retain(|&(_, sid)| !victims.contains(&sid));
                if !vec.is_empty() {
                    m |= 1u128 << bi;
                }
            }
            *mask = m;
            m != 0
        });
        self.free_lists.retain(|_, map| {
            map.retain(|_, vec| {
                vec.retain(|&(_, sid)| !victims.contains(&sid));
                !vec.is_empty()
            });
            !map.is_empty()
        });
        self.free_by_addr.retain(|_, map| {
            map.retain(|_, &mut (_, sid)| !victims.contains(&sid));
            !map.is_empty()
        });

        let mut mode = CUDA_CAPTURE_MODE_RELAXED;
        unsafe { let _ = cudaThreadExchangeStreamCaptureMode(&mut mode); }
        let mut freed = 0usize;
        for base in victims {
            if let Some(slab) = self.slabs.remove(&base) {
                let rc = unsafe { cudaFree(slab.base as *mut c_void) };
                if rc == 0 {
                    self.reserved -= slab.total as i64;
                    self.num_device_free += 1;
                    freed += slab.total;
                }
            }
        }
        let remaining_pools: HashSet<i64> = self.slabs.values().map(|s| s.pool).collect();
        self.dead_pools.retain(|p| remaining_pools.contains(p));
        unsafe { let _ = cudaThreadExchangeStreamCaptureMode(&mut mode); }
        freed
    }

    fn alloc(&mut self, raw_bytes: usize, pool: i64, stream: usize) -> Result<(*mut c_void, usize), TchError> {
        let need = align_size(raw_bytes);
        if pool == 0 {
            self.poll_pending(false);
        }
        if let Some((ptr, sz, slab_id)) = self.pop_cached(pool, stream, need) {
            if let Some(slab) = self.slabs.get_mut(&slab_id) {
                slab.live_bytes += sz;
            }
            self.allocated += sz as i64;
            if self.allocated > self.peak_allocated {
                self.peak_allocated = self.allocated;
            }
            self.live.insert(ptr, LiveBlock { size: sz, pool, stream, slab_id, extra_streams: Vec::new() });
            return Ok((ptr as *mut c_void, sz));
        }

        // Sub-allocate small/medium requests from a 32 MiB (eager) or 8 MiB (graph) slab
        // so loading ~100k weight tensors issues ~500 cudaMallocs instead of ~100,000.
        let mut alloc_sz = if need <= SMALL_SLAB_CUTOFF {
            let target = if pool == 0 { EAGER_SLAB_BYTES } else { GRAPH_SLAB_BYTES };
            if self.cap > 0 {
                let avail = (self.cap - self.reserved).max(0) as usize;
                if avail >= target { target } else if avail >= need { avail & !4095 } else { need }
            } else {
                target
            }
        } else {
            need
        };
        if alloc_sz < need {
            alloc_sz = need;
        }

        // Check memory cap before calling cudaMalloc
        if self.cap > 0 && self.reserved + (alloc_sz as i64) > self.cap {
            let excess = (self.reserved + (alloc_sz as i64) - self.cap) as usize;
            self.num_alloc_retries += 1;
            self.release_free_blocks(excess, true, false);
            if self.cap > 0 && self.reserved + (alloc_sz as i64) > self.cap {
                alloc_sz = need;
                if self.reserved + (alloc_sz as i64) > self.cap {
                    let excess2 = (self.reserved + (alloc_sz as i64) - self.cap) as usize;
                    // Drain any in-flight pending cross-stream frees before giving up
                    self.release_free_blocks(excess2, true, pool == 0);
                }
                if self.reserved + (alloc_sz as i64) > self.cap {
                    self.num_ooms += 1;
                    return Err(TchError(format!(
                        "CUDA OOM: requested {need} B, reserved {} B, cap {} B",
                        self.reserved, self.cap
                    )));
                }
            }
        }

        let mut ptr = std::ptr::null_mut();
        let mut mode = CUDA_CAPTURE_MODE_RELAXED;
        if pool != 0 {
            unsafe { let _ = cudaThreadExchangeStreamCaptureMode(&mut mode); }
        }
        let mut rc = unsafe { cudaMalloc(&mut ptr, alloc_sz) };
        if rc != 0 {
            self.num_alloc_retries += 1;
            self.release_free_blocks(0, true, pool == 0);
            alloc_sz = need;
            rc = unsafe { cudaMalloc(&mut ptr, alloc_sz) };
        }
        if pool != 0 {
            unsafe { let _ = cudaThreadExchangeStreamCaptureMode(&mut mode); }
        }
        if rc != 0 || ptr.is_null() {
            self.num_ooms += 1;
            return Err(TchError(format!("cudaMalloc({alloc_sz} B) failed: rc={rc}")));
        }

        let base = ptr as usize;
        self.reserved += alloc_sz as i64;
        if self.reserved > self.peak_reserved {
            self.peak_reserved = self.reserved;
        }
        self.allocated += need as i64;
        if self.allocated > self.peak_allocated {
            self.peak_allocated = self.allocated;
        }
        self.slabs.insert(base, Slab { base, total: alloc_sz, pool, live_bytes: need });
        let rem = alloc_sz - need;
        if rem >= 512 {
            // Brand-new slab remainder from a side stream is untouched by any stream: publish to GLOBAL_STREAM
            // so main & side streams share it without stranding 32 MiB slabs on auxiliary streams.
            let rem_stream = if pool == 0 && stream != 0 { GLOBAL_STREAM } else { stream };
            self.push_free(pool, rem_stream, rem, base + need, base);
        }
        self.live.insert(
            base,
            LiveBlock { size: need, pool, stream, slab_id: base, extra_streams: Vec::new() },
        );
        Ok((ptr, need))
    }

    fn free(&mut self, ptr: *mut c_void, cur_stream: usize, active_graph_pool: i64) {
        let key = ptr as usize;
        let Some(blk) = self.live.remove(&key) else {
            return;
        };
        self.allocated -= blk.size as i64;
        if let Some(slab) = self.slabs.get_mut(&blk.slab_id) {
            slab.live_bytes = slab.live_bytes.saturating_sub(blk.size);
        }
        if active_graph_pool != 0 {
            if blk.pool == active_graph_pool && blk.stream == cur_stream && blk.extra_streams.is_empty() {
                self.push_free(blk.pool, blk.stream, blk.size, key, blk.slab_id);
            } else {
                self.graph_deferred.push((blk.pool, blk.stream, blk.size, key, blk.slab_id));
            }
            return;
        }
        // Eager mode: if used on any stream other than the stream freeing it, defer reuse behind CUDA events.
        if blk.pool == 0 && (!blk.extra_streams.is_empty() || blk.stream != cur_stream) {
            let mut streams = blk.extra_streams;
            if blk.stream != cur_stream && !streams.contains(&blk.stream) {
                streams.push(blk.stream);
            }
            let mut events = Vec::with_capacity(streams.len());
            for s in streams {
                let ev = self.get_event();
                if unsafe { cudaEventRecord(ev, s as *mut c_void) } == 0 {
                    events.push(ev);
                } else {
                    self.put_event(ev);
                }
            }
            if !events.is_empty() {
                self.pending.push(PendingFree {
                    ptr: key,
                    size: blk.size,
                    pool: blk.pool,
                    slab_id: blk.slab_id,
                    events,
                });
                return;
            }
        }
        self.push_free(blk.pool, blk.stream, blk.size, key, blk.slab_id);
    }

    fn flush_graph_deferred(&mut self) {
        let deferred = std::mem::take(&mut self.graph_deferred);
        for (pool, stream, size, ptr, slab_id) in deferred {
            self.push_free(pool, stream, size, ptr, slab_id);
        }
    }

    fn record_stream(&mut self, ptr: *mut c_void, stream: usize) {
        let key = ptr as usize;
        if let Some(blk) = self.live.get_mut(&key) {
            if blk.stream != stream && !blk.extra_streams.contains(&stream) {
                blk.extra_streams.push(stream);
            }
        }
    }
}

static ALLOC: OnceLock<Mutex<AllocState>> = OnceLock::new();
fn state() -> &'static Mutex<AllocState> {
    ALLOC.get_or_init(|| Mutex::new(AllocState::new()))
}

pub fn cuda_alloc(bytes: usize) -> Result<(*mut c_void, usize), TchError> {
    let pool = ACTIVE_GRAPH_POOL.with(|c| c.get());
    let stream = unsafe { rs_current_stream() } as usize;
    state().lock().unwrap().alloc(bytes, pool, stream)
}

pub fn cuda_free(ptr: *mut c_void) {
    if ptr.is_null() {
        return;
    }
    let active_pool = ACTIVE_GRAPH_POOL.with(|c| c.get());
    let stream = unsafe { rs_current_stream() } as usize;
    state().lock().unwrap().free(ptr, stream, active_pool);
}

pub fn cuda_record_stream(ptr: *mut c_void) {
    if ptr.is_null() {
        return;
    }
    let stream = unsafe { rs_current_stream() } as usize;
    state().lock().unwrap().record_stream(ptr, stream);
}

pub fn pinned_alloc(bytes: usize) -> Result<*mut c_void, TchError> {
    let mut ptr = std::ptr::null_mut();
    let sz = bytes.max(1);
    let rc = unsafe { cudaHostAlloc(&mut ptr, sz, 0) };
    if rc != 0 || ptr.is_null() {
        return Err(TchError(format!("cudaHostAlloc({sz} B) failed: rc={rc}")));
    }
    Ok(ptr)
}

pub fn pinned_free(ptr: *mut c_void) {
    if !ptr.is_null() {
        unsafe { let _ = cudaFreeHost(ptr); }
    }
}

// ---- C FFI hooks called by shim/shim.cpp and src/ds41/mem.rs / src/tp.rs / src/host_memory.rs ----

#[no_mangle]
pub extern "C" fn rtorch_alloc_graph_begin(pool_id: i64) {
    ACTIVE_GRAPH_POOL.with(|c| c.set(pool_id));
}

#[no_mangle]
pub extern "C" fn rtorch_alloc_graph_end(_pool_id: i64) {
    ACTIVE_GRAPH_POOL.with(|c| c.set(0));
    state().lock().unwrap().flush_graph_deferred();
}

#[no_mangle]
pub extern "C" fn rtorch_alloc_graph_release(pool_id: i64) {
    if pool_id == 0 {
        return;
    }
    let mut st = state().lock().unwrap();
    st.dead_pools.insert(pool_id);
}

#[no_mangle]
pub extern "C" fn rtorch_alloc_graph_live_bytes(pool_id: i64) -> i64 {
    let st = state().lock().unwrap();
    st.live.values().filter(|b| b.pool == pool_id).map(|b| b.size as i64).sum()
}

#[no_mangle]
pub extern "C" fn rs_empty_cache() {
    let mut st = state().lock().unwrap();
    st.release_free_blocks(0, true, false);
}

#[no_mangle]
pub extern "C" fn rs_cuda_alloc_stats(retries: *mut i64, frees: *mut i64) -> i32 {
    let st = state().lock().unwrap();
    unsafe {
        if !retries.is_null() { *retries = st.num_alloc_retries; }
        if !frees.is_null() { *frees = st.num_device_free; }
    }
    0
}

#[no_mangle]
pub extern "C" fn rs_cuda_set_memory_fraction(fraction: f64, total: *mut i64) -> i32 {
    let mut free_b: usize = 0;
    let mut tot_b: usize = 0;
    let rc = unsafe { cudaMemGetInfo(&mut free_b, &mut tot_b) };
    if rc != 0 {
        return rc;
    }
    unsafe {
        if !total.is_null() { *total = tot_b as i64; }
    }
    let mut st = state().lock().unwrap();
    st.cap = if fraction >= 1.0 { 0 } else { ((tot_b as f64) * fraction) as i64 };
    0
}

#[no_mangle]
pub extern "C" fn rs_cuda_memory(allocated: *mut i64, reserved: *mut i64) {
    let st = state().lock().unwrap();
    unsafe {
        if !allocated.is_null() { *allocated = st.allocated; }
        if !reserved.is_null() { *reserved = st.reserved; }
    }
}

#[no_mangle]
pub extern "C" fn rs_memory_stats(reset: i32, out: *mut i64) -> i32 {
    let mut free_b: usize = 0;
    let mut tot_b: usize = 0;
    let rc = unsafe { cudaMemGetInfo(&mut free_b, &mut tot_b) };
    if rc != 0 {
        return rc;
    }
    let mut st = state().lock().unwrap();
    if reset != 0 {
        st.peak_allocated = st.allocated;
        st.peak_reserved = st.reserved;
    }
    unsafe {
        *out.add(0) = st.allocated;
        *out.add(1) = st.peak_allocated;
        *out.add(2) = st.reserved;
        *out.add(3) = st.peak_reserved;
        *out.add(4) = st.num_alloc_retries;
        *out.add(5) = st.num_ooms;
        *out.add(6) = free_b as i64;
        *out.add(7) = tot_b as i64;
    }
    0
}

#[no_mangle]
pub extern "C" fn rs_tensor_record_stream(ptr: *const c_void) -> i32 {
    cuda_record_stream(ptr as *mut c_void);
    0
}

#[no_mangle]
pub extern "C" fn spark_tensor_record_current_stream(ptr: *const c_void) {
    cuda_record_stream(ptr as *mut c_void);
}

#[cfg(test)]
mod alloc_bucket_tests {
    use super::*;

    #[test]
    fn small_buckets_o1_reuse_and_coalesce() {
        let mut st = AllocState::new();
        let slab = 0x1000_0000usize;
        // Push two adjacent 4 KiB blocks -> should coalesce into 8 KiB in small_buckets
        st.push_free(0, 0, 4096, slab, slab);
        st.push_free(0, 0, 4096, slab + 4096, slab);
        assert!(st.small_buckets[&(0, 0)].1[small_bucket_idx(4096).unwrap()].is_empty());
        assert_eq!(st.small_buckets[&(0, 0)].1[small_bucket_idx(8192).unwrap()].len(), 1);

        // Pop 4 KiB -> hits nearby 8 KiB small bucket, splits 4 KiB remainder back into small_buckets[4096]
        let (p1, sz1, sid1) = st.pop_cached(0, 0, 4096).expect("small pop 1");
        assert_eq!((p1, sz1, sid1), (slab, 4096, slab));
        assert_eq!(st.small_buckets[&(0, 0)].1[small_bucket_idx(4096).unwrap()].len(), 1);

        // Pop exact 4 KiB -> O(1) exact bucket hit
        let (p2, sz2, sid2) = st.pop_cached(0, 0, 4096).expect("small pop 2");
        assert_eq!((p2, sz2, sid2), (slab + 4096, 4096, slab));
        assert!(st.free_by_addr[&(0, 0)].is_empty());

        // Push 64 KiB + 4 KiB adjacent -> coalesces into 68 KiB in BTreeMap free_lists (> SMALL_BUCKET_MAX)
        st.push_free(0, 0, 65536, slab, slab);
        st.push_free(0, 0, 4096, slab + 65536, slab);
        assert!(st.small_buckets[&(0, 0)].1[small_bucket_idx(65536).unwrap()].is_empty());
        assert!(st.small_buckets[&(0, 0)].1[small_bucket_idx(4096).unwrap()].is_empty());
        assert_eq!(st.free_lists[&(0, 0)][&69632].len(), 1);
    }
}
