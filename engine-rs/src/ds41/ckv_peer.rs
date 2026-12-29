// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Striped 200GbE Peer L2 RAM cache for Paged-CKV (`world > 1`, auto-sized to `DS41_KV_CACHE_MB / 2` per rank).
//!
//! Because `ckv` rows are replicated across TP ranks, owner-striping (`hash % world`) gives `world`x unique
//! host-RAM capacity with zero network traffic on eviction. On L1 miss, local-owned pages resolve in ~0.2 us
//! while remote-owned pages fetch in parallel over dedicated per-peer TCP workers overlapped with local NVMe
//! `io_uring` reads; any miss or peer error transparently falls back to local NVMe.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex, RwLock};
use std::time::Duration;

use super::kern::CKV_PAGE_BYTES;

const WIRE_MAGIC: u32 = 0x434B_5632; // "CKV2"
const NUM_STRIPES: usize = 64;
const WAYS: usize = 4;
const MAX_RPC_BATCH: usize = 1024;

#[inline]
pub fn owner_of(store: usize, src_idx: usize, page_id: u32, world: usize) -> usize {
    if world <= 1 { 0 } else { (store.wrapping_mul(31) ^ src_idx.wrapping_mul(7) ^ (page_id as usize)) % world }
}

/// 16-byte immutable page identity (bit 63 of `tag_hi` is always 1 for valid slots).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct CkvL2Key { pub tag_hi: u64, pub epoch: u64 }

impl CkvL2Key {
    #[inline]
    pub fn new(store: usize, src_idx: usize, page_id: u32, epoch: u64) -> Self {
        let tag_hi = (1u64 << 63) | (((store as u64) & 0x7FFF) << 48) | (((src_idx as u64) & 0xFF) << 40) | (page_id as u64);
        Self { tag_hi, epoch }
    }

    #[inline]
    fn hash(&self) -> u64 {
        let mut x = self.tag_hi ^ self.epoch.rotate_left(17).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }
}

struct L2Slot { key: CkvL2Key, data: [u8; CKV_PAGE_BYTES] }
struct L2Set { slots: [L2Slot; WAYS], rr: u8 }

/// 64-stripe sharded 4-way set-associative host-RAM slab for `2,304 B` CKV pages.
pub struct CkvL2Slab {
    sets_per_stripe: usize,
    stripes: Vec<RwLock<Vec<L2Set>>>,
    capacity_pages: usize,
    footprint_bytes: usize,
}

impl CkvL2Slab {
    pub fn with_budget_bytes(budget_bytes: usize) -> Option<Self> {
        let set_bytes = std::mem::size_of::<L2Set>();
        let sets_per_stripe = (budget_bytes / set_bytes) / NUM_STRIPES;
        if sets_per_stripe == 0 { return None; }
        let mk_set = || L2Set { slots: std::array::from_fn(|_| L2Slot { key: CkvL2Key::default(), data: [0u8; CKV_PAGE_BYTES] }), rr: 0 };
        let stripes = (0..NUM_STRIPES).map(|_| RwLock::new((0..sets_per_stripe).map(|_| mk_set()).collect())).collect();
        Some(Self { sets_per_stripe, stripes, capacity_pages: sets_per_stripe * NUM_STRIPES * WAYS, footprint_bytes: sets_per_stripe * NUM_STRIPES * set_bytes })
    }

    #[inline]
    fn locate(&self, key: CkvL2Key) -> (usize, usize) {
        let h = key.hash() as usize;
        (h & (NUM_STRIPES - 1), (h >> 6) % self.sets_per_stripe)
    }

    #[inline]
    pub fn put(&self, key: CkvL2Key, data: &[u8]) {
        let (st_i, set_i) = self.locate(key);
        let mut guard = self.stripes[st_i].write().unwrap();
        let set = &mut guard[set_i];
        let slot = if let Some(s) = set.slots.iter_mut().find(|s| s.key == key || s.key.tag_hi == 0) {
            s
        } else {
            let w = (set.rr as usize) & (WAYS - 1);
            set.rr = set.rr.wrapping_add(1);
            &mut set.slots[w]
        };
        slot.key = key;
        slot.data.copy_from_slice(data);
    }

    #[inline]
    pub fn get(&self, key: CkvL2Key, dst: &mut [u8]) -> bool {
        let (st_i, set_i) = self.locate(key);
        let guard = self.stripes[st_i].read().unwrap();
        if let Some(s) = guard[set_i].slots.iter().find(|s| s.key == key) { dst.copy_from_slice(&s.data); true } else { false }
    }
}

/// Batched TCP RPC (auto-chunked to `MAX_RPC_BATCH`): returns `(hit_mask_bytes, packed_hit_pages)`.
fn peer_fetch_rpc(stream: &mut TcpStream, keys: &[CkvL2Key]) -> Option<(Vec<u8>, Vec<u8>)> {
    if keys.is_empty() { return None; }
    let (mut all_mask, mut all_payload, mut base_i) = (vec![0u8; keys.len().div_ceil(8)], Vec::new(), 0usize);
    for chunk in keys.chunks(MAX_RPC_BATCH) {
        let n = chunk.len();
        let mut req = Vec::with_capacity(8 + n * 16);
        req.extend_from_slice(&WIRE_MAGIC.to_le_bytes());
        req.extend_from_slice(&(n as u32).to_le_bytes());
        for k in chunk { req.extend_from_slice(&k.tag_hi.to_le_bytes()); req.extend_from_slice(&k.epoch.to_le_bytes()); }
        let (mut hdr, mut mask) = ([0u8; 8], vec![0u8; n.div_ceil(8)]);
        stream.write_all(&req).ok()?;
        stream.read_exact(&mut hdr).ok()?;
        if u32::from_le_bytes(hdr[0..4].try_into().unwrap()) != WIRE_MAGIC
            || u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize != n
        {
            return None;
        }
        stream.read_exact(&mut mask).ok()?;
        let hits: usize = mask.iter().map(|b| b.count_ones() as usize).sum();
        let old_len = all_payload.len();
        if hits > 0 {
            all_payload.resize(old_len + hits * CKV_PAGE_BYTES, 0);
            stream.read_exact(&mut all_payload[old_len..]).ok()?;
        }
        for k in 0..n {
            if (mask[k >> 3] & (1u8 << (k & 7))) != 0 { all_mask[(base_i + k) >> 3] |= 1u8 << ((base_i + k) & 7); }
        }
        base_i += n;
    }
    Some((all_mask, all_payload))
}

fn spawn_l2_server(slab: Arc<CkvL2Slab>, listener: TcpListener, shutdown: Arc<AtomicBool>) {
    let _ = listener.set_nonblocking(false);
    let _ = std::thread::Builder::new().name("ckv-l2-accept".into()).spawn(move || {
        for conn in listener.incoming() {
            if shutdown.load(Ordering::Relaxed) { break; }
            let Ok(mut stream) = conn else { continue };
            let _ = stream.set_nodelay(true);
            let (sl, sd) = (slab.clone(), shutdown.clone());
            let _ = std::thread::Builder::new().name("ckv-l2-srv".into()).spawn(move || {
                let (mut req_buf, mut resp_buf, mut page_tmp, mut hdr) = (Vec::new(), Vec::new(), [0u8; CKV_PAGE_BYTES], [0u8; 8]);
                while !sd.load(Ordering::Relaxed) && stream.read_exact(&mut hdr).is_ok() {
                    let magic = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
                    let n = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
                    if magic != WIRE_MAGIC || n == 0 || n > MAX_RPC_BATCH { break; }
                    req_buf.resize(n * 16, 0);
                    if stream.read_exact(&mut req_buf).is_err() { break; }
                    resp_buf.clear();
                    resp_buf.extend_from_slice(&hdr);
                    let mask_off = resp_buf.len();
                    resp_buf.resize(mask_off + n.div_ceil(8), 0);
                    for i in 0..n {
                        let b = i * 16;
                        let key = CkvL2Key {
                            tag_hi: u64::from_le_bytes(req_buf[b..b + 8].try_into().unwrap()),
                            epoch: u64::from_le_bytes(req_buf[b + 8..b + 16].try_into().unwrap()),
                        };
                        if sl.get(key, &mut page_tmp) {
                            resp_buf[mask_off + (i >> 3)] |= 1u8 << (i & 7);
                            resp_buf.extend_from_slice(&page_tmp);
                        }
                    }
                    if stream.write_all(&resp_buf).is_err() { break; }
                }
            });
        }
    });
}

/// Core counters for Striped Peer L2 CKV cache.
pub struct L2Stats { pub local_hits: AtomicU64, pub peer_hits: AtomicU64, pub mb_per_rank: AtomicU64 }

static L2_STATS: L2Stats = L2Stats { local_hits: AtomicU64::new(0), peer_hits: AtomicU64::new(0), mb_per_rank: AtomicU64::new(0) };
pub fn l2_stats() -> &'static L2Stats { &L2_STATS }

type PeerL2Reply = (Vec<usize>, Option<(Vec<u8>, Vec<u8>)>);
type PeerL2Job = (Vec<usize>, Vec<CkvL2Key>, mpsc::SyncSender<PeerL2Reply>);

fn spawn_l2_peer_worker(rank: usize, peer_rank: usize, stream: TcpStream) -> Mutex<mpsc::Sender<PeerL2Job>> {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(25)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(25)));
    let (tx, rx) = mpsc::channel::<PeerL2Job>();
    let _ = std::thread::Builder::new().name(format!("ckv-l2-cli-r{rank}-p{peer_rank}")).spawn(move || {
        let mut conn = Some(stream);
        while let Ok((idxs, keys, reply)) = rx.recv() {
            let res = conn.as_mut().and_then(|s| peer_fetch_rpc(s, &keys));
            if res.is_none() { conn = None; } // Peer dead/timed out -> permanent fast NVMe fallback
            let _ = reply.send((idxs, res));
        }
    });
    Mutex::new(tx)
}

/// Striped local + 200GbE peer L2 RAM cache attached to `CkvPager`.
pub struct CkvPeerL2 {
    rank: usize,
    world: usize,
    slab: Arc<CkvL2Slab>,
    peer_workers: Vec<Option<Mutex<mpsc::Sender<PeerL2Job>>>>,
    shutdown: Arc<AtomicBool>,
}

impl CkvPeerL2 {
    pub fn init(rank: usize, world: usize, budget_bytes: usize, listener: Option<TcpListener>, peer_endpoints: &[(u16, Vec<String>)]) -> Option<Self> {
        let slab = Arc::new(CkvL2Slab::with_budget_bytes(budget_bytes)?);
        let shutdown = Arc::new(AtomicBool::new(false));
        let mut peer_workers: Vec<Option<Mutex<mpsc::Sender<PeerL2Job>>>> = (0..world.max(1)).map(|_| None).collect();
        let mut peer_desc = Vec::new();
        if world > 1 && peer_endpoints.len() == world {
            for (p, (port, ips)) in peer_endpoints.iter().enumerate() {
                if p == rank || *port == 0 { continue; }
                if let Some((addr, stream, ms)) = super::engram_dist::probe_best_tcp(p, *port, ips) {
                    peer_desc.push(format!("r{p}@{addr}({ms:.2}ms)"));
                    peer_workers[p] = Some(spawn_l2_peer_worker(rank, p, stream));
                } else {
                    peer_desc.push(format!("r{p}@UNREACHABLE(nvme-fallback)"));
                }
            }
        }
        if let Some(l) = listener { spawn_l2_server(slab.clone(), l, shutdown.clone()); }
        let foot_mb = slab.footprint_bytes as f64 / (1024.0 * 1024.0);
        L2_STATS.mb_per_rank.store(foot_mb.round() as u64, Ordering::Relaxed);
        eprintln!(
            "[ds41-ckv-l2] rank{rank}/{world}: {:.1} MiB striped L2 RAM ({} pages, ~{:.2}M cluster rows), peers=[{}]",
            foot_mb, slab.capacity_pages, (slab.capacity_pages * world.max(1) * 8) as f64 / 1e6, peer_desc.join(", ")
        );
        Some(Self { rank, world: world.max(1), slab, peer_workers, shutdown })
    }

    #[inline]
    pub fn is_owner(&self, store: usize, src_idx: usize, page_id: u32) -> bool {
        owner_of(store, src_idx, page_id, self.world) == self.rank
    }

    #[inline]
    pub fn put_if_owner(&self, store: usize, src_idx: usize, page_id: u32, epoch: u64, data: &[u8]) {
        if self.is_owner(store, src_idx, page_id) {
            self.slab.put(CkvL2Key::new(store, src_idx, page_id, epoch), data);
        }
    }

    /// Zero-copy overlapped L2 fetch: resolves local hits into `dst_buf`, dispatches remote peer fetches over
    /// dedicated workers while running `local_io(&local_miss_idxs, dst_ptr)` concurrently, then scatters remote hits.
    pub fn fetch_overlapped<F: FnOnce(&[usize], *mut u8)>(
        &self, items: &[Option<(usize, usize, u32, u64)>], dst_buf: &mut [u8], local_io: F,
    ) -> Vec<bool> {
        let mut hits = vec![false; items.len()];
        let mut peer_buckets: Vec<(usize, Vec<usize>, Vec<CkvL2Key>)> = Vec::new();
        let (mut local_miss_idxs, mut loc_h) = (Vec::new(), 0u64);
        for (i, item) in items.iter().enumerate() {
            let Some(&(store, src_i, pg, epoch)) = item.as_ref() else { local_miss_idxs.push(i); continue; };
            let own = owner_of(store, src_i, pg, self.world);
            let key = CkvL2Key::new(store, src_i, pg, epoch);
            if own == self.rank {
                if self.slab.get(key, &mut dst_buf[i * CKV_PAGE_BYTES..(i + 1) * CKV_PAGE_BYTES]) { hits[i] = true; loc_h += 1; }
                else { local_miss_idxs.push(i); }
            } else if self.peer_workers.get(own).is_some_and(Option::is_some) {
                if let Some(b) = peer_buckets.iter_mut().find(|b| b.0 == own) { b.1.push(i); b.2.push(key); }
                else { peer_buckets.push((own, vec![i], vec![key])); }
            } else {
                local_miss_idxs.push(i);
            }
        }
        if loc_h > 0 { L2_STATS.local_hits.fetch_add(loc_h, Ordering::Relaxed); }

        let mut pending = Vec::with_capacity(peer_buckets.len());
        for (p, idxs, keys) in peer_buckets {
            if let Some(Some(tx_m)) = self.peer_workers.get(p) {
                let (rtx, rrx) = mpsc::sync_channel(1);
                if tx_m.lock().unwrap().send((idxs, keys, rtx)).is_ok() { pending.push(rrx); }
            }
        }
        // Disjoint from peer_buckets: calling thread fills `local_miss_idxs` in `dst_buf` while peer RPCs fly.
        local_io(&local_miss_idxs, dst_buf.as_mut_ptr());

        let mut ph = 0u64;
        for rrx in pending {
            let Ok((idxs, Some((mask, payload)))) = rrx.recv() else { continue };
            let mut pay_pos = 0usize;
            for (k, &orig_i) in idxs.iter().enumerate() {
                if (mask[k >> 3] & (1u8 << (k & 7))) != 0 {
                    dst_buf[orig_i * CKV_PAGE_BYTES..(orig_i + 1) * CKV_PAGE_BYTES]
                        .copy_from_slice(&payload[pay_pos..pay_pos + CKV_PAGE_BYTES]);
                    pay_pos += CKV_PAGE_BYTES;
                    hits[orig_i] = true;
                    ph += 1;
                }
            }
        }
        if ph > 0 { L2_STATS.peer_hits.fetch_add(ph, Ordering::Relaxed); }
        hits
    }
}

impl Drop for CkvPeerL2 {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        self.peer_workers.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ckv_peer_l2_slab_and_overlapped_tcp_roundtrip() {
        let (l0, p0) = super::super::engram_dist::bind_listener().expect("bind l0");
        let (l1, p1) = super::super::engram_dist::bind_listener().expect("bind l1");
        let eps = vec![(p0, vec!["127.0.0.1".into()]), (p1, vec!["127.0.0.1".into()])];
        let eps0 = eps.clone();
        let t0 = std::thread::spawn(move || CkvPeerL2::init(0, 2, 4 << 20, Some(l0), &eps0).unwrap());
        let peer1 = CkvPeerL2::init(1, 2, 4 << 20, Some(l1), &eps).unwrap();
        let peer0 = t0.join().unwrap();

        let expected: Vec<u8> = (0..64 * CKV_PAGE_BYTES)
            .map(|i| (((i / CKV_PAGE_BYTES) * 197 + (i % CKV_PAGE_BYTES) * 11 + 3) & 0xFF) as u8)
            .collect();
        for pg in 0..64u32 {
            let sl = &expected[pg as usize * CKV_PAGE_BYTES..(pg as usize + 1) * CKV_PAGE_BYTES];
            peer0.put_if_owner(0, 1, pg, 7, sl);
            peer1.put_if_owner(0, 1, pg, 7, sl);
        }
        let mut reqs: Vec<_> = (0..64u32).map(|pg| Some((0usize, 1usize, pg, 7u64))).collect();
        reqs.extend([Some((0, 1, 999, 7)), Some((0, 1, 5, 6))]); // missing + stale epoch

        let mut out = vec![0u8; reqs.len() * CKV_PAGE_BYTES];
        let mut ran_local = false;
        let hits = peer0.fetch_overlapped(&reqs, &mut out, |_, _| ran_local = true);
        assert!(ran_local && hits[..64].iter().all(|&h| h) && !hits[64] && !hits[65]);
        assert_eq!(&out[..64 * CKV_PAGE_BYTES], &expected[..]);
    }
}
