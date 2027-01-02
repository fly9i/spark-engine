//! `ds41-serve <ckpt> <socket> <engram_hash.json>`: DeepSeek-V4.1-Flash serving loop, TP over the ranks of
//! SPARK_TP_WORLD. The Rust ds41-http front end uses newline-delimited JSON:
//!   request  {"id","prompt_ids","max_new","stop_token_ids","temperature","seed"[,"mm"]} | {"cancel":id} | {"id","stats":true}
//!            ("mm": image canvases and the salted placeholder runs they fill, crate::mm_canvas; DS41_VISION=1, super::vision)
//!   replies  {"id","queued":true} | {"id","delta":[ids][,"prefix_hit_tokens"]} | {"id","done":true,"token_ids",...timings}
//! Rank 0 owns the socket and the schedule; every step it sends the same command to the other ranks over a TCP control
//! channel (SPARK_MASTER_ADDR, port SPARK_MASTER_PORT + 31), and all ranks run the same forward (the collectives line
//! up); the logits are identical on every rank after the vocabulary sum, rank 0 samples.
//! Admission, chunked prefill and speculative decoding share the same loop.
//! KV pool (crate::kv_pool, VMM): the context-proportional state of every store (compressed KV and index keys) lives in
//! one budget sized after the warm-up from the memory the allocator does not need (the smallest over the ranks); the
//! allocator's cap is lowered by it, so the engine's footprint stays fixed. A store's lease grows at admission to the
//! request's prompt + max_new (DS41_KV_GRANULE tokens granules); idle stores give theirs back (LRU, their prefixes stay
//! on the NVMe prefix cache) when it runs short, else the request waits. A request may use up to the whole budget
//! (DS41_SERVE_CAP: an optional lower per-request limit; the model's 1M positions at most).
mod prefill_share;
mod handoff;
mod prompt_snapshot;
mod prompt_image;
mod restore_fork;
mod active_prefix;
mod vision_reuse;
mod control_ids;
use super::model::{Model, Seq};
use super::pcache;
use crate::pcache_core::{self, Snapshot};

use serde_json::{json, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::net::UnixListener;
use std::path::Path;
use std::sync::mpsc;
use std::time::Instant;
use crate::rtorch::{Device, Kind, Tensor};

fn env_i64(k: &str, d: i64) -> i64 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

/// `segs`: the prefix cache segments holding exactly this store's rows (its lineage, crate::pcache_core).
struct Store {
    seq: Seq,
    lease: Option<crate::kv_pool::Lease>,
    history: Vec<i64>,
    lookup_idx: super::lookup::HistoryIndex,
    busy: bool,
    used: u64,
    segs: Vec<u64>,
    sealed: bool,
    relay: Vec<handoff::Relay>,
    // Only the leader binds an image. Its lifetime is the same as
    // the seal, even when the frame has not been reassigned yet.
    sealed_picture: Option<prompt_image::Picture>,
    // One interior encoder state per single-image frame, never persisted.
    picture_cut: Option<std::rc::Rc<handoff::Relay>>,
}

impl Store {
    fn unseal(&mut self) {
        self.sealed = false;
        self.sealed_picture = None;
        self.picture_cut = None;
    }
}

/// Before a store's rows are reset, overwritten or unmapped: no background prefix cache write may still read them.
fn pc_fence(pc: &mut Option<pcache_core::Cache>, stores: &mut [Store], s: usize) {
    if let Some(p) = pc.as_mut() { p.fence(s as u64); }
    stores[s].segs.clear();
    stores[s].relay.clear();
    stores[s].unseal();
}

/// Sets store `s`'s lease to `cap` tokens (grow: new rows zeroed; shrink: only after a reset) and re-attaches its views;
/// every rank applies the same calls in the same order. false: not enough free chunks (nothing changed).
fn kv_set(m: &Model, stores: &mut [Store], s: usize, cap: i64) -> bool {
    let pool = crate::kv_pool::installed().expect("KV pool");
    let st = &mut stores[s];
    let lease = st.lease.as_mut().expect("store without a lease");
    if cap > lease.len { if !pool.grow(lease, cap) { return false; } }
    else if cap < lease.len { pool.shrink(lease, cap); }
    let views = pool.arr_views(lease);
    m.attach_kv(&mut st.seq, &views, lease.len);
    true
}
/// Evicts idle store `s`: its state is reset and its lease shrinks to one granule (its prefix stays on the NVMe cache).
fn kv_evict(m: &Model, pc: &mut Option<pcache_core::Cache>, stores: &mut [Store], s: usize) {
    pc_fence(pc, stores, s);
    m.reset_seq(&mut stores[s].seq);
    stores[s].history.clear();
    stores[s].lookup_idx.clear();
    let g = crate::kv_pool::installed().expect("KV pool").granule;
    let _ = kv_set(m, stores, s, g);
}

/// One queued request's admission plan: which store it gets, its (granule-aligned) lease need, and the idle stores
/// evicted (LRU first) to make room. Pure selection (`pick_admission`) is unit-tested without the engine.
#[derive(Debug, PartialEq)]
struct AdmissionPlan { queue_idx: usize, store: usize, need: i64, evictions: Vec<usize> }

/// First-FIFO (unless the head has aged past `aging_ms`) request and its preferred free store that can be admitted.
/// `order(qi)` returns the free stores in preference order for queued request `qi`; `fit(store, need)` returns the idle
/// stores to evict (in LRU order) when `store` can be grown to `need` (empty when it already fits), or None.
/// DS41_ADMIT_AFFINITY (L2, default on; 0 off): when multiple requests are queued and the queue head has not aged
/// past `DS41_ADMIT_AGING_MS`, prefer admitting the queued request whose 256-bit recent-token fingerprint overlaps
/// most with currently active sequences (shrinking MoE unique-expert union across concurrent streams; 100% L0 bit-exact).
fn admit_affinity_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_ADMIT_AFFINITY").map_or(true, |v| v != "0"))
}

/// Fast 256-bit token-set fingerprint over the trailing <= 256 tokens (pure CPU, deterministic, zero alloc).
fn token_fingerprint(toks: &[i64]) -> [u64; 4] {
    let mut bits = [0u64; 4];
    let start = toks.len().saturating_sub(256);
    for &t in &toks[start..] {
        let mut x = (t as u64).wrapping_mul(0x9e3779b97f4a7c15);
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58476d1ce4e5b9);
        x ^= x >> 27;
        let idx = (x & 255) as usize;
        bits[idx >> 6] |= 1u64 << (idx & 63);
    }
    bits
}

fn fp_jaccard_milli(a: &[u64; 4], b: &[u64; 4]) -> u32 {
    let mut inter = 0u32;
    let mut uni = 0u32;
    for i in 0..4 {
        inter += (a[i] & b[i]).count_ones();
        uni += (a[i] | b[i]).count_ones();
    }
    if uni == 0 { 0 } else { inter * 1000 / uni }
}

fn pick_admission(
    waits_ms: &[f64], needs: &[i64], aging_ms: f64,
    mut order: impl FnMut(usize) -> Vec<usize>,
    mut fit: impl FnMut(usize, i64) -> Option<Vec<usize>>,
) -> Option<AdmissionPlan> {
    pick_admission_ranked(waits_ms, needs, aging_ms, None, |_| false, &mut order, &mut fit)
}

fn pick_admission_ranked(
    waits_ms: &[f64], needs: &[i64], aging_ms: f64,
    scores: Option<&[u32]>, // affinity_milli
    mut hit: impl FnMut(usize) -> bool,
    mut order: impl FnMut(usize) -> Vec<usize>,
    mut fit: impl FnMut(usize, i64) -> Option<Vec<usize>>,
) -> Option<AdmissionPlan> {
    if waits_ms.is_empty() || waits_ms.len() != needs.len() { return None; }
    let allow_skip = waits_ms[0] < aging_ms;
    let mut plan = |qi: usize| {
        let need = needs[qi];
        order(qi).into_iter().find_map(|store| {
            let evictions = fit(store, need)?;
            Some(AdmissionPlan { queue_idx: qi, store, need, evictions })
        })
    };
    if let Some(sc) = scores.filter(|v| allow_skip && waits_ms.len() >= 2 && v.len() == waits_ms.len()) {
        // Equivalent to sorting on (hit, affinity, FIFO). Resolve the
        // expensive part lazily: once a feasible hit wins, no remaining
        // candidate can beat it. Only the first feasible miss can win.
        let mut idxs: Vec<usize> = (0..waits_ms.len()).collect();
        idxs.sort_unstable_by_key(|&i| (std::cmp::Reverse(sc[i]), i));
        let mut fallback = None;
        for qi in idxs {
            if hit(qi) {
                if let Some(p) = plan(qi) { return Some(p); }
            } else if fallback.is_none() {
                fallback = plan(qi);
            }
        }
        return fallback;
    }
    (0..if allow_skip { waits_ms.len() } else { 1 }).find_map(plan)
}

#[cfg(test)]
fn kv_need(prompt_len: usize, max_new: usize, granule: i64) -> i64 {
    ((prompt_len + max_new) as i64 + granule - 1) / granule * granule
}

/// Initial lease at admission: prompt + the next `admit_extra` output tokens (capped by max_new), rounded to granules;
/// the rest of `max_new` grows the lease on demand as the sequence runs (DS41_KV_ADMIT_EXTRA, default 2048).
fn kv_initial_need(prompt_len: usize, max_new: usize, admit_extra: i64, granule: i64) -> i64 {
    let extra = admit_extra.max(0) as usize;
    let want = prompt_len as i64 + max_new.min(extra) as i64;
    ((want + granule - 1) / granule * granule).max(granule)
}

/// Lease target to stay `ahead` tokens in front of `pos`, never past the rounded prompt + max_new limit.
fn kv_grow_need(pos: i64, prompt_len: usize, max_new: usize, ahead: i64, granule: i64) -> i64 {
    let limit = (prompt_len + max_new) as i64;
    let want = (pos + ahead.max(1)).min(limit);
    let rounded = (want + granule - 1) / granule * granule;
    let cap = (limit + granule - 1) / granule * granule;
    rounded.min(cap).max(granule)
}

/// (hard_need, soft_need) for a running sequence's next step:
/// - Prefill: admission already reserved at least `ceil(prompt_len, granule)`, so never over-request `chunk_idle` past
///   the prompt (which would immediately block newly admitted short prompts under KV pressure).
/// - Decode: `soft_need` prefetches `grow_tokens` ahead to amortize VMM resizes, while `hard_need` only requires room
///   for the immediate next token (`pos + 1`, granule-aligned), so a sequence with remaining lease room keeps decoding
///   even when the pool cannot grant a full 8K lookahead.
///   Invariant: speculative verify relies on `rooms = (seq.cap - seq.pos - 1).max(0)` so a step never writes past
///   `lease.len` when the lease did not grow to `soft_need`; any future draft/verify refactor must preserve that bound.
fn kv_step_needs(pos: i64, done_prompt: usize, prompt_len: usize, max_new: usize, grow_tokens: i64, granule: i64) -> (i64, i64) {
    if done_prompt < prompt_len {
        let prompt_cap = ((prompt_len as i64 + granule - 1) / granule * granule).max(granule);
        return (prompt_cap, prompt_cap);
    }
    let hard = kv_grow_need(pos, prompt_len, max_new, 1, granule);
    let soft = kv_grow_need(pos, prompt_len, max_new, grow_tokens, granule);
    (hard, soft.max(hard))
}

/// Idle stores (not `exclude`, not busy) with a lease larger than one granule, LRU first: (store, old lease length).
fn reclaim_candidates(stores: &[Store], exclude: usize, granule: i64) -> Vec<(usize, i64)> {
    let mut v: Vec<(u64, usize, i64)> = (0..stores.len())
        .filter(|&i| i != exclude && !stores[i].busy)
        .filter_map(|i| stores[i].lease.as_ref().map(|l| (stores[i].used, i, l.len)))
        .filter(|&(_, _, len)| len > granule)
        .collect();
    v.sort_unstable_by_key(|&(used, i, _)| (used, i));
    v.into_iter().map(|(_, i, len)| (i, len)).collect()
}

/// The idle stores `store` must evict before its lease can grow to `need`, or None if it cannot fit.
fn plan_lease_fit(stores: &[Store], store: usize, need: i64, granule: i64) -> Option<Vec<usize>> {
    let lease = stores[store].lease.as_ref().expect("store without a lease");
    if lease.len >= need { return Some(Vec::new()); }
    let pool = crate::kv_pool::installed().expect("KV pool");
    if pool.can_grow(lease, need) { return Some(Vec::new()); }
    let mut victims = Vec::new();
    let mut old_lens = Vec::new();
    for (v, len) in reclaim_candidates(stores, store, granule) {
        victims.push(v);
        old_lens.push(len);
        if pool.can_grow_reclaim(lease, need, &old_lens, granule) { return Some(victims); }
    }
    None
}

/// Apply a plan from [`plan_lease_fit`] on every rank (followers apply the same `evict`/`kv` control lines).
fn execute_lease_plan(m: &Model, pc: &mut Option<pcache_core::Cache>, stores: &mut [Store], ctrl: &mut Ctrl, store: usize, need: i64, evictions: &[usize]) {
    for &v in evictions {
        ctrl.send(&json!({"op": "evict", "store": v}));
        kv_evict(m, pc, stores, v);
    }
    if stores[store].lease.as_ref().expect("store without a lease").len < need {
        ctrl.send(&json!({"op": "kv", "store": store, "cap": need}));
        let ok = kv_set(m, stores, store, need);
        assert!(ok, "KV pool: grow failed after fit check");
    }
}

/// Grow store `s`'s lease to `need` on every rank, evicting idle stores when needed; false when it cannot fit yet.
fn ensure_kv_lease(m: &Model, pc: &mut Option<pcache_core::Cache>, stores: &mut [Store], ctrl: &mut Ctrl, s: usize, need: i64, granule: i64) -> bool {
    if stores[s].lease.as_ref().expect("store without a lease").len >= need { return true; }
    let Some(evictions) = plan_lease_fit(stores, s, need, granule) else { return false; };
    execute_lease_plan(m, pc, stores, ctrl, s, need, &evictions);
    true
}

/// Decode share of wall time while a prompt prefills and `n_dec` sequences decode (see the serve loop comment).
fn mix_share_for(fixed: Option<f64>, adapt: bool, n_dec: usize) -> f64 {
    if let Some(v) = fixed { return v.clamp(0.0, 0.9); }
    if !adapt || n_dec == 0 { return 0.0; }
    (0.12 * n_dec as f64).clamp(0.0, 0.5)
}

/// Whether the next prefill chunk may run now given the decode share f and the time spent in each since the last chunk.
fn pf_turn_allowed(share: f64, decoding: bool, dec_since_pf_ms: f64, last_pf_ms: f64) -> bool {
    share <= 0.0 || !decoding || dec_since_pf_ms >= share / (1.0 - share) * last_pf_ms
}

extern "C" {
    fn spark_side_stream_enter() -> *mut std::ffi::c_void;
    fn spark_side_stream_leave();
    fn spark_tensor_record_current_stream(t: *const std::ffi::c_void);
    fn cudaEventCreateWithFlags(ev: *mut *mut std::ffi::c_void, flags: u32) -> i32;
    fn cudaEventRecord(ev: *mut std::ffi::c_void, stream: *mut std::ffi::c_void) -> i32;
    fn cudaEventQuery(ev: *mut std::ffi::c_void) -> i32;
    fn cudaEventSynchronize(ev: *mut std::ffi::c_void) -> i32;
    fn cudaEventDestroy(ev: *mut std::ffi::c_void) -> i32;
    fn cudaStreamWaitEvent(stream: *mut std::ffi::c_void, ev: *mut std::ffi::c_void, flags: u32) -> i32;
    fn rs_current_stream() -> *mut std::ffi::c_void;
}

/// Completion gate for one request's asynchronous vision encoding (launched on a side CUDA stream at admission).
struct VisGate { ev: *mut std::ffi::c_void }
impl VisGate {
    fn new() -> Self {
        let mut ev = std::ptr::null_mut();
        assert_eq!(unsafe { cudaEventCreateWithFlags(&mut ev, 2) }, 0, "vision event create");
        Self { ev }
    }
    fn ready(&self) -> bool { unsafe { cudaEventQuery(self.ev) == 0 } }
    /// Order the main stream after the side stream (non-blocking; the event is complete when this is used in practice).
    fn wait_main(&self) { assert_eq!(unsafe { cudaStreamWaitEvent(rs_current_stream(), self.ev, 0) }, 0, "vision stream wait"); }
    fn sync(&self) { assert_eq!(unsafe { cudaEventSynchronize(self.ev) }, 0, "vision event sync"); }
}
impl Drop for VisGate { fn drop(&mut self) { unsafe { cudaEventDestroy(self.ev); } } }

/// Record every pre-encoded side-stream vision tensor on the main CUDA stream before it is consumed/released.
fn vis_record_main_stream(mm: &Option<crate::mm_canvas::MmState>) {
    if let Some(st) = mm.as_ref() {
        st.for_each_done(|t| unsafe { spark_tensor_record_current_stream(t.as_ptr() as *const std::ffi::c_void) });
    }
}

/// Only the first chunk needs to carry a hit. Text stops may close the
/// HTTP response before the terminal message, even on a complete cache hit.
fn reply_delta(id: &Value, out: &[i64], sent: usize, hit: usize) -> Value {
    let mut msg = json!({"id": id, "delta": &out[sent..]});
    if sent == 0 && hit != 0 {
        msg["prefix_hit_tokens"] = json!(hit);
    }
    msg
}

struct Active {
    stop_text: Option<Box<super::http::stop_hint::Cursor>>,
    id: Value, store: usize, prompt: Vec<i64>, done_prompt: usize, max_new: usize, stop_ids: Vec<i64>, temp: f32, seed: u64,
    out: Vec<i64>, sent: usize, hit: usize, t_queue: Instant, queue_ms: f64, prefill_ms: f64, t_first: Option<Instant>, cancelled: bool,
    rounds: usize, drafted: usize, accepted: usize, pf_started: bool,
    /// prefix cache: a checkpoint is saved after this many prompt tokens (where the prompt diverges from a cached or held
    /// prompt: e.g. an agent's shared system prompt and tools before each new conversation's first message)
    fork_at: usize,
    encoder: bool,
    shared: prefill_share::Stamp,
    /// where the prefix came from (log)
    src: &'static str,
    /// image input (rank 0): canvases and their encoded spans waiting for the chunks that consume them
    mm: Option<crate::mm_canvas::MmState>,
    picture: Option<prompt_image::Picture>,
    /// remote vision offload (when DS41_VISION_RANK != 0): unique request tag + segments already shipped to vis_rank
    mm_uid: u64,
    mm_sent: HashSet<(usize, usize)>,
    /// the client connection the request came from (replies go there)
    conn: u64,
    /// async NVMe prefix-cache restore in flight (rank 0): entry id, loading, restored prefix length, start time
    restore: Option<(u64, pcache_core::Loading, usize, Instant)>,
    /// async local-vision encoding (vis_rank == 0): completion gate; the sequence is not prefilled until it is ready
    vis_gate: Option<VisGate>,
}

/// A speculative verify in flight on this rank (between the `sverify` and `scommit` steps).
struct SpecPending {
    sidx: Vec<usize>,
    rbs: Vec<super::spec::Rollback>,
    hid: Tensor,
    offs: Vec<i64>,
    p0: Vec<i64>,
    hlen: Vec<usize>,
    trees: Vec<super::tree::VerifyTree>,
    tstates: Vec<Option<super::model::TreeState>>,
}

/// The stores' sequences in ascending store order (the listed ones).
fn seqs_of<'a>(stores: &'a mut [Store], sidx: &[usize]) -> Vec<&'a mut Seq> {
    let mut v = Vec::new();
    for (i, st) in stores.iter_mut().enumerate() { if sidx.contains(&i) { v.push(&mut st.seq); } }
    v
}
fn spec_draft(m: &Model, stores: &mut [Store], sidx: &[usize], toks: &[i64], temps: &[f32], seeds: &[u64]) -> (Vec<Vec<i64>>, Vec<Vec<f32>>) {
    let seqs = seqs_of(stores, sidx);
    m.prefetch_layer0_early(toks);
    m.engram_early(&seqs, toks);
    m.mtp_draft(&seqs, toks, temps, seeds)
}
/// DS41_DSPARK_CHAIN2 (L2, default on; 0 off): run a 2nd DSpark draft block (d6..d8) whenever Block 1's
/// calibrated survival probability >= DS41_CHAIN2_MIN_P (0.88), extending drafts up to DS41_CHAIN2_MAX_D (8).
fn dspark_chain2_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_DSPARK_CHAIN2").map_or(true, |v| v != "0"))
}
fn chain2_min_p() -> f64 {
    static P: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("DS41_CHAIN2_MIN_P").ok().and_then(|v| v.parse().ok()).unwrap_or(0.88))
}
fn chain2_max_d() -> usize {
    static D: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var("DS41_CHAIN2_MAX_D").ok().and_then(|v| v.parse().ok()).unwrap_or(8).clamp(6, 10))
}
fn chain2_max_batch() -> usize {
    static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *B.get_or_init(|| std::env::var("DS41_CHAIN2_MAX_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(1).clamp(1, 4))
}
fn chain2_conf_bias() -> &'static [f32] {
    static B: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    B.get_or_init(|| {
        if let Ok(v) = std::env::var("DS41_CHAIN2_CONF_BIAS") {
            let parsed: Vec<f32> = v.split(',').filter_map(|t| t.trim().parse::<f32>().ok()).collect();
            if !parsed.is_empty() { return parsed; }
        }
        vec![1.0, 1.0, 0.0]
    })
}
    /// L2 fast-path decision (computed once on rank 0 and carried in `sdraft` so all TP ranks stay 100% lockstep).
    /// Rejects continuations containing out-of-vocab multimodal image placeholder IDs so follower ranks never fail validation.
    /// On solo greedy streams (`B == 1`, `temp <= 0`, no expert cache, not `DS41_BATCH_INVARIANT`), allows
    /// `HistoryIndex::wide_cap` to ramp `31 -> 63 -> 127 -> 255 -> 511` (`<= min(DS41_LOOKUP_FAST_MAX, window - 1)`).
    #[allow(clippy::too_many_arguments)]
    fn try_lookup_fastpath(
        stores: &mut [Store], sidx: &[usize], toks: &[i64], rooms: &[usize], temps: &[f32], vocab: i64, window: usize, has_expert_cache: bool,
    ) -> Option<(Vec<Vec<i64>>, Vec<Vec<f32>>)> {
        let diag = super::spec::rs_on() || super::spec::stats_on() || super::spec::ranks_on();
        if diag || sidx.len() > 2 || !super::lookup::fastpath_on() {
            return None;
        }
        let max_single = if has_expert_cache { 23 } else { 31 };
        let fast_cap = if sidx.len() == 1 {
            let cfg_cap = super::lookup::lookup_fast_max();
            if !has_expert_cache && !super::kern::batch_inv_on() && temps[0] <= 0.0 && cfg_cap > 31 && spec_max_rows() >= 32 {
                let wide_lim = cfg_cap.min(window.saturating_sub(1)).min(511);
                (stores[sidx[0]].lookup_idx.wide_cap as usize).max(31).min(wide_lim)
            } else {
                cfg_cap.min(spec_max_rows().saturating_sub(1)).min(max_single)
            }
        } else {
            8
        };
        let mut fast_d: Vec<Vec<i64>> = Vec::with_capacity(sidx.len());
        let mut fast_c: Vec<Vec<f32>> = Vec::with_capacity(sidx.len());
        for b in 0..sidx.len() {
            let st = &mut stores[sidx[b]];
            let (d, c) = super::lookup::fastpath_draft_indexed(&mut st.lookup_idx, &st.history, toks[b], fast_cap.min(rooms[b]), temps[b])?;
            if d.is_empty() || d.iter().any(|&tok| tok < 0 || tok >= vocab) || c.iter().any(|cf| !cf.is_finite()) {
                return None;
            }
            fast_d.push(d);
            fast_c.push(c);
        }
        Some((fast_d, fast_c))
    }
// Stable-path candidates can come from different sources in the same
// batch. Keep the all-or-nothing MTP decision and the original tree,
// verification, and commit logic on every rank.
#[allow(clippy::too_many_arguments)]
fn stable_drafts(
    stores: &mut [Store], active: &[Active], dec: &[(usize, usize)], rooms: &[usize],
    vocab: i64, cap: usize, table: Option<&super::http::stop_hint::Table>,
    patterns: Option<&super::pattern::Patterns>, origins: &mut [&'static str; super::repeat::pack::STREAMS],
    horizon: &mut Option<usize>, partial: &mut Option<(Vec<Vec<i64>>, Vec<Vec<f32>>)>,
) -> Option<(Vec<Vec<i64>>, Vec<Vec<f32>>)> {
    static ALIGN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let edit = *ALIGN.get_or_init(|| std::env::var("DS41_LOOKUP_ALIGN").as_deref() == Ok("1"));
    static MIX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let mix = (2..=4).contains(&dec.len()) && *MIX.get_or_init(||
        std::env::var("DS41_LOOKUP_MIX").as_deref() == Ok("1"));
    let align = edit && (dec.len() == 1 || super::lookup::group::edits(
        dec.len(), super::lookup::group::mode(), super::repeat::batch_on()));
    let mut ds = Vec::with_capacity(dec.len());
    let mut cs = Vec::with_capacity(dec.len());
    let mut missed = false;
    for (b, &(st, i)) in dec.iter().enumerate() {
        let st = &mut stores[st];
        let a = &active[i];
        let mut offer = || {
            if st.lookup_idx.fp_cooldown != 0 || a.mm.is_some() { return None; }
            let k = cap.min(rooms[b]);
            let (source, (mut d, mut c)) = if let Some(pair) = super::repeat::draft(&a.out, k, super::lookup::lookup_window()) {
                ("cycle", pair)
            } else if let Some((d, c, edited)) = super::lookup::copy_plan(
                &mut st.lookup_idx, &st.history, *a.out.last()?, k, 0., true,
                align.then_some(a.out.as_slice()),
            ) {
                (if edited { "edit" } else { "copy" }, (d, c))
            } else {
                let p = patterns.filter(|p| dec.len() <= p.batch)?;
                ("series", p.draft(&a.out, k)?)
            };
            if d.is_empty() || d.len() > k || d.len() != c.len()
                || d.iter().any(|&t| t < 0 || t >= vocab) || c.iter().any(|x| !x.is_finite()) {
                return None;
            }
            if let (Some(table), Some(cursor)) = (table, &a.stop_text) {
                let bound = cursor.bound(table, &mut d, &mut c);
                if dec.len() == 1 { *horizon = bound; }
            }
            Some((source, d, c))
        };
        let Some((source, d, c)) = offer() else {
            if !mix { return None; }
            missed = true;
            ds.push(Vec::new());
            cs.push(Vec::new());
            continue;
        };
        origins[b] = source;
        ds.push(d);
        cs.push(c);
    }
    if missed {
        // Very short, ambiguous matches stay with the normal draft.
        for (d, c) in ds.iter_mut().zip(cs.iter_mut()) {
            if d.len() < 5 || c[0] < 2.4 { d.clear(); c.clear(); }
        }
        if ds.iter().any(|p| !p.is_empty()) { *partial = Some((ds, cs)); }
        None
    } else {
        Some((ds, cs))
    }
}
// Gumbel keys are a function of each request's seed and target position.
// Only the proposal and the chosen widths are sent to the other ranks.
// Use the same gate on both sides before entering the sized verifier.
fn keyed_shape(temps: &[f32]) -> bool {
    use super::lookup::{group, keyed};
    verify_split_on() && group::sampled(temps, group::mode(), keyed::mode(), super::repeat::batch_on())
}

#[allow(clippy::too_many_arguments)]
fn keyed_proposal(
    stores: &mut [Store], active: &[Active], dec: &[(usize, usize)], temps: &[f32],
    rooms: &[usize], vocab: i64, window: usize, world: usize, warm: bool,
    table: Option<&super::http::stop_hint::Table>, patterns: Option<&super::pattern::Patterns>,
    origins: &mut [&'static str; super::repeat::pack::STREAMS],
) -> Option<(Vec<Vec<i64>>, Vec<Vec<f32>>)> {
    use super::lookup::{group, keyed};
    if !keyed_shape(temps) { return None; }
    let b = dec.len();
    let max = super::lookup::lookup_fast_max();
    let limit = inv_rows().min(spec_max_rows());
    let cap = if b == 1 {
        limit.min(window).min(if warm { 64 } else { 32 }).saturating_sub(1).min(max)
    } else {
        super::repeat::pack::cap(world, b, limit, window, max, warm)?
    };
    let mode = keyed::mode();
    let series = patterns.filter(|p| group::mode() == 2 && mode == 2 && b <= p.batch);
    let mut ds = Vec::with_capacity(b);
    let mut cs = Vec::with_capacity(b);
    for (j, &(slot, i)) in dec.iter().enumerate() {
        let st = &mut stores[slot];
        let a = &active[i];
        let k = cap.min(rooms[j]);
        if a.mm.is_some() || st.lookup_idx.fp_cooldown != 0 || k < 5 { return None; }
        let primary = keyed::propose(&mut st.lookup_idx, &st.history,
            &a.out, k, super::lookup::lookup_window(), mode);
        let (mut d, mut c, source) = group::offer(primary, || series?.draft(&a.out, k), k, vocab)?;
        if let (Some(table), Some(cursor)) = (table, &a.stop_text) {
            let _ = cursor.bound(table, &mut d, &mut c);
        }
        origins[j] = source;
        ds.push(d);
        cs.push(c);
    }
    if b == 1 {
        let take = super::repeat::width_to(world, &cs[0], rooms[0], spec_calib(temps[0]), 3, false)?;
        ds[0].truncate(take);
        cs[0].truncate(take);
    } else {
        // A weak or short proposal (including an early stop) returns the
        // whole pack to MTP. Never splice just one lane into sampled MTP.
        let widths = super::repeat::pack::choose(world, &cs, rooms, limit, spec_calib(1.), warm)?;
        super::repeat::pack::trim(&mut ds, &mut cs, &widths);
    }
    Some((ds, cs))
}
fn can_trim_terminal(trees: &[super::tree::VerifyTree]) -> bool {
    if !super::spec_tail::enabled() { return false; }
    let rows = if super::kern::inv_attn_split_on() { inv_rows() } else { 16 };
    super::spec_tail::eligible(trees, rows)
}

    fn spec_draft_branches(
        m: &Model, stores: &mut [Store], sidx: &[usize], toks: &[i64], temps: &[f32], seeds: &[u64],
        fastpath: Option<(Vec<Vec<i64>>, Vec<Vec<f32>>)>,
        limit: Option<usize>, mut timing: Option<&mut SpecDraftTiming>,
    ) -> (Vec<Vec<i64>>, Vec<Vec<f32>>, Vec<Option<super::tree::DraftBranch>>) {
        let diag = super::spec::rs_on() || super::spec::stats_on() || super::spec::ranks_on();
        // L2 fast-path: rank 0 decided and broadcast the exact fast-path drafts in `sdraft`, so every rank skips
        // the 3-layer MTP draft step in lockstep (~5-8 ms saved/round, 100% bit-exact, zero collective divergence).
        if let Some((fast_d, fast_c)) = fastpath {
            if let Some(timing) = timing { timing.lookup_fastpath = true; }
            let seqs = seqs_of(stores, sidx);
            m.engram_early(&seqs, toks);
            if m.expert_cache.is_some() {
                let mut early: Vec<i64> = Vec::with_capacity(toks.len() * 4);
                for (b, &tk) in toks.iter().enumerate() {
                    early.push(tk);
                    early.extend_from_slice(&fast_d[b][..fast_d[b].len().min(3)]);
                }
                m.prefetch_layer0_early(&early);
            }
            return (fast_d, fast_c, vec![None; sidx.len()]);
        }
    // No proposal can fit. Use the normal target forward, sampling and
    // commit below. The controller supplies one common limit to every rank.
    if limit == Some(0) && !diag {
        let seqs = seqs_of(stores, sidx);
        m.prefetch_layer0_early(toks);
        m.engram_early(&seqs, toks);
        return (vec![Vec::new(); sidx.len()], vec![Vec::new(); sidx.len()], vec![None; sidx.len()]);
    }
    let t_draft1 = timing.is_some().then(Instant::now);
    let (mut drafts, mut confs, branches) = {
        let seqs = seqs_of(stores, sidx);
        m.prefetch_layer0_early(toks);
        m.engram_early(&seqs, toks);
        m.mtp_draft_branches(&seqs, toks, temps, seeds)
    };
    if let (Some(timing), Some(t)) = (timing.as_deref_mut(), t_draft1) {
        timing.draft1_host_ms = Some(t.elapsed().as_secs_f64() * 1e3);
    }
    if m.expert_cache.is_some() {
        let mut early: Vec<i64> = Vec::with_capacity(toks.len() * 4);
        for (b, &tk) in toks.iter().enumerate() {
            early.push(tk);
            if let Some(d) = drafts.get(b) {
                early.extend_from_slice(&d[..d.len().min(3)]);
            }
        }
        m.prefetch_layer0_early(&early);
    }
    let blk = m.c.dspark_block as usize;
    if dspark_chain2_on() && !diag && limit.is_none() && sidx.len() <= chain2_max_batch() && blk > 0 {
        let min_p = chain2_min_p();
        let max_extra = chain2_max_d().saturating_sub(blk);
        let bias = chain2_conf_bias();
        let mut qidx = Vec::new();
        for b in 0..sidx.len() {
            if drafts[b].len() != blk || confs[b].len() != blk { continue; }
            let st = &stores[sidx[b]].seq;
            if st.pos + (2 * blk + 1) as i64 > st.cap { continue; }
            let (a, bb) = spec_calib(temps[b]);
            let mut p_surv = 1.0f64;
            for &cf in &confs[b] {
                p_surv *= 1.0 / (1.0 + (-(a * cf as f64 + bb)).exp());
            }
            if p_surv >= min_p { qidx.push(b); }
        }
        for chunk in qidx.chunks(4) {
            let sub_sidx: Vec<usize> = chunk.iter().map(|&b| sidx[b]).collect();
            let sub_toks: Vec<i64> = chunk.iter().map(|&b| toks[b]).collect();
            let sub_d1: Vec<Vec<i64>> = chunk.iter().map(|&b| drafts[b].clone()).collect();
            let sub_temps: Vec<f32> = chunk.iter().map(|&b| temps[b]).collect();
            let sub_seeds: Vec<u64> = chunk.iter().map(|&b| seeds[b]).collect();
            let sub_seqs = seqs_of(stores, &sub_sidx);
            let t_chain2 = timing.is_some().then(Instant::now);
            let (d2, c2) = m.mtp_draft_chain2(&sub_seqs, &sub_toks, &sub_d1, &sub_temps, &sub_seeds, max_extra);
            if let (Some(timing), Some(t)) = (timing.as_deref_mut(), t_chain2) {
                timing.chain2_host_ms += t.elapsed().as_secs_f64() * 1e3;
                timing.chain2_batch += chunk.len();
            }
            for (ci, &b) in chunk.iter().enumerate() {
                let take = max_extra.min(d2[ci].len()).min(c2[ci].len());
                drafts[b].extend_from_slice(&d2[ci][..take]);
                confs[b].extend(c2[ci][..take].iter().enumerate().map(|(j, &x)| x + bias[j.min(bias.len() - 1)]));
            }
        }
    }
    (drafts, confs, branches)
}
// Diagnostic only. For a verified three-row greedy chain, replacing
// the second draft with a sibling can gain one root match or lose the
// second accepted draft. Never read the rejected parent's continuation.
// A stop at the root does not consume a draft. No token IDs are logged.
fn root_sibling_delta(
    tree: &super::tree::VerifyTree, alt: i64, vocab: i64, accepted: i64,
    last: Option<i64>, eos: &[i64], stops: &[i64],
) -> Option<i8> {
    if tree.len() != 3 || !tree.is_chain() || !(0..vocab).contains(&alt)
        || alt == tree.ids[1] { return None; }
    match accepted {
        0 => Some(i8::from(last? == alt && !eos.contains(&alt) && !stops.contains(&alt))),
        1 => Some(0),
        2 => Some(-1),
        _ => None,
    }
}

/// Apply deterministic Prompt Lookup extension/override (identical on every rank) and build verification trees.
/// For solo wide verbatim fastpaths (`> 31` drafts, `<= window - 1`, not `DS41_BATCH_INVARIANT`), returns the full
/// chain directly for eager prefill-backed verification (`Model::forward`).
#[allow(clippy::too_many_arguments)]
fn plan_verify_trees(
    stores: &mut [Store], sidx: &[usize], toks: &[i64],
    drafts: &mut [Vec<i64>], confs: &mut [Vec<f32>], branches: &mut [Option<super::tree::DraftBranch>],
    rooms: &[usize], temps: &[f32], vocab: i64, window: usize,
    is_fastpath: bool, cost_override: Option<(f64, f64, f64)>, sized_copy: bool,
) -> Vec<super::tree::VerifyTree> {
    let diag = super::spec::rs_on() || super::spec::stats_on() || super::spec::ranks_on();
    static FIXED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let fixed = *FIXED.get_or_init(|| std::env::var("DS41_SPEC_MIN_P").is_ok());
    if sized_copy {
        // The leader has already sized this chain. Validate the
        // advertised shape independently before touching any KV.
        let b = sidx.len();
        let bound = inv_rows().min(spec_max_rows());
        assert!(is_fastpath && !diag && !fixed && super::kern::inv_attn_split_on()
            && (b == 1 || ((2..=4).contains(&b) && super::repeat::batch_on()))
            && [drafts.len(), temps.len(), toks.len(), rooms.len()].iter().all(|&n| n == b));
        let mut total = 0;
        let keyed = keyed_shape(temps);
        for i in 0..b {
            let n = drafts[i].len();
            assert!((temps[i] == 0. || keyed) && n > 0 && n <= rooms[i] && n < window && n < bound
                && (!keyed || n < 64)
                && (b == 1 || n < 32));
            total += n + 1;
        }
        assert!(total <= bound && (b == 1 || total <= 32 || matches!(total, 48 | 64)));
        return drafts.iter().zip(toks).map(|(d, &root)| {
            let mut ids = Vec::with_capacity(d.len() + 1);
            ids.push(root);
            ids.extend_from_slice(d);
            super::tree::VerifyTree::chain(ids)
        }).collect();
    }
    if is_fastpath && !diag && !fixed && !super::kern::batch_inv_on() && sidx.len() == 1 && drafts[0].len() > 31 {
        let take = drafts[0].len().min(rooms[0]).min(window.saturating_sub(1));
        if take > 31 {
            let mut ids = Vec::with_capacity(take + 1);
            ids.push(toks[0]);
            ids.extend_from_slice(&drafts[0][..take]);
            return vec![super::tree::VerifyTree::chain(ids)];
        }
    }
    if !diag && !is_fastpath {
        // Keep total rows within pre-warmed row graphs to avoid mid-request CUDA graph capture stalls at c4.
        let lcap = match sidx.len() {
            1 => super::lookup::lookup_max().min(spec_max_rows().saturating_sub(1)),
            2 => 10,
            3 => if spec_max_rows() >= 32 { 9 } else { 7 },
            4 => if spec_max_rows() >= 32 { 7 } else { 5 },
            _ => 5,
        };
        for b in 0..sidx.len() {
            use super::lookup::LookupEdit;
            let st = &mut stores[sidx[b]];
            let edit = super::lookup::edit_lookup(&mut st.lookup_idx, &st.history, toks[b],
                &mut drafts[b], &mut confs[b], rooms[b], lcap, temps[b], Some(vocab));
            if edit == LookupEdit::Replace || st.seq.pos + 32 > st.seq.cap {
                // The original alternatives assumed the original prefix.
                branches[b] = None;
            } else if let Some(br) = branches[b].as_mut() {
                // Preserve the original Vec<f32> equality semantics for NaNs.
                br.raw_margin &= edit == LookupEdit::Keep && !confs[b].iter().any(|x| x.is_nan());
                if sidx.len() <= super::tree::tree_max_batch() {
                    if let Some(lb) = super::lookup::find_lookup_branch_indexed(
                        &mut st.lookup_idx, &st.history, toks[b], &drafts[b], &confs[b], rooms[b], temps[b],
                    ) {
                        if lb.1.iter().all(|&tok| tok >= 0 && tok < vocab) {
                            br.lookup_branch = Some(lb);
                        }
                    }
                }
            }
        }
    } else {
        for br in branches.iter_mut() { *br = None; }
    }
    if fixed || diag {
        let maxd: Vec<usize> = (0..sidx.len()).map(|b| drafts[b].len().min(rooms[b])).collect();
        let rows = verify_rows(toks, drafts, &choose_drafts(confs, &maxd, temps));
        return rows.into_iter().map(super::tree::VerifyTree::chain).collect();
    }
    let step_at = if super::kern::inv_rows() > 32 { 32 } else { usize::MAX };
    let mut cost_use = cost_override.unwrap_or_else(|| if sidx.len() == 1 { spec_cost_b1().unwrap_or_else(spec_cost) } else { spec_cost() });
    // Fast-path skips the 3-layer MTP draft step (~5 ms), lowering the fixed per-round cost.
    if is_fastpath {
        cost_use.0 = (cost_use.0 - 5.0).max(12.0);
    }
    let phys_cfg = super::tree::spec_phys().map(|phys| {
        // Lockstep-identical across all TP ranks: every rank tracks identical `stores[st].seq.pos`.
        let max_ctx = sidx.iter().map(|&st| stores[st].seq.pos).max().unwrap_or(0);
        (phys, max_ctx, is_fastpath)
    });
    // A margin packet contains a runner-up without requesting a second
    // Markov continuation. The full verifier still owns every commit.
    if super::tree::leaf_requested() && sidx.len() == 1 && temps[0] == 0.0 && !is_fastpath
        && super::tree::value_mode() == 2 && super::tree::margin::mode() > 0
        && super::kern::batch_inv_on() && crate::tp::world().world == 3
        && matches!(phys_cfg, Some((super::tree::PhysCost::Depth { .. }, _, false)))
    {
        if let Some(br) = &branches[0] {
            let cap = spec_max_rows().min(rooms[0].saturating_add(1));
            if let Some(t) = super::tree::try_leaf(toks[0], &drafts[0], &confs[0], br, vocab, cap,
                                                   super::tree::tree_max_nodes(), spec_cost_steps()) {
                static NOTE: std::sync::Once = std::sync::Once::new();
                NOTE.call_once(|| eprintln!("[ds41-leaf] verifying one extra margin candidate"));
                return vec![t];
            }
        }
    }
    super::tree::build_trees_ex(toks, drafts, confs, branches, rooms, temps, spec_max_rows(), cost_use, phys_cfg, (step_at, spec_row_step_ms()), spec_cost_steps(), spec_calib)
}
fn spec_verify(m: &Model, stores: &mut [Store], sidx: &[usize], rows: &[Vec<i64>]) -> (Tensor, SpecPending) {
    let trees: Vec<super::tree::VerifyTree> = rows.iter().cloned().map(super::tree::VerifyTree::chain).collect();
    spec_verify_trees(m, stores, sidx, &trees)
}
fn use_coarse_verify(m: &Model) -> bool { !verify_need_full() && m.head_c6_ready() }
// A configured long lookup can also produce a chain in the 33..64
// invariant range. Keep it inside WideScope with the same arithmetic
// as a short chain. The legacy non-invariant wide copy remains eager.
fn eager_chain(rows: usize, window: i64, stable_limit: usize) -> bool {
    rows > 32.max(stable_limit) && rows as i64 <= window
}
fn spec_verify_trees(m: &Model, stores: &mut [Store], sidx: &[usize], trees: &[super::tree::VerifyTree]) -> (Tensor, SpecPending) {
    let epoch = if sidx.len() == 1 && trees[0].is_chain() {
        m.deferred_epoch(&stores[sidx[0]].seq, trees[0].len())
    } else { None };
    let rbs: Vec<_> = sidx.iter().zip(trees).map(|(&i, t)| {
        let n = if t.is_chain() { t.len() as i64 } else { (t.max_depth() + 1) as i64 };
        match epoch {
            Some(e) => m.pending_window(&stores[i].seq, n, e),
            None => m.spec_checkpoint(&stores[i].seq, n),
        }
    }).collect();
    let p0: Vec<i64> = sidx.iter().map(|&i| stores[i].seq.pos).collect();
    let hlen: Vec<usize> = sidx.iter().map(|&i| stores[i].history.len()).collect();
    let wide_prefill = sidx.len() == 1
        && trees[0].is_chain()
        && eager_chain(trees[0].len(), m.c.window,
                       if super::kern::inv_attn_split_on() { inv_rows() } else { 0 });
    let (lg, hid, tstates) = if wide_prefill {
        // Wide prefill-backed copy verification (33..=512 rows <= c.window): runs eager prefill GEMM/MoE
        // (`Model::forward`) with zero extra CUDA graph capture and exact coarse-to-fine head verification.
        let x = m.forward(&mut stores[sidx[0]].seq, &trees[0].ids, None);
        let lg = if use_coarse_verify(m) { x } else { m.logits_local(&x) };
        let hid = m.last_hidden.borrow_mut().take();
        (lg, hid, vec![None])
    } else {
        let mut seqs = seqs_of(stores, sidx);
        let mut forward = || if epoch.is_some() {
            m.deferred_forward(&mut seqs, &trees[0].ids)
        } else {
            m.forward_trees_local(&mut seqs, trees)
        };
        if use_coarse_verify(m) { m.with_skip_head(forward) } else { forward() }
    };
    for (&i, t) in sidx.iter().zip(trees) {
        if t.is_chain() { stores[i].history.extend_from_slice(&t.ids); }
    }
    let offs: Vec<i64> = trees.iter().scan(0i64, |a, t| { let o = *a; *a += t.len() as i64; Some(o) }).collect();
    (lg, SpecPending { sidx: sidx.to_vec(), rbs, hid: hid.expect("no target hidden"), offs, p0, hlen, trees: trees.to_vec(), tstates })
}
/// DS41_VERIFY_SPLIT (default on; 0: rank 0 samples each row from the full logits): every verified row's token from
/// the vocabulary slices (Model::sample_rows: packets, one host copy; every rank calls it). The full logits are
/// assembled only for rejection sampling / acceptance statistics (DS41_SPEC_RS / DS41_RS_STATS, same on every rank).
fn verify_split_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_VERIFY_SPLIT").map_or(true, |v| v != "0")) }
fn verify_need_full() -> bool { !verify_split_on() || super::spec::rs_on() || super::spec::stats_on() || super::spec::ranks_on() }
/// The tokens of every verified node (node u of sequence b: temperature temps[b], key of position p0[b] + depth[u] + 1).
fn verify_tokens(m: &Model, local: &Tensor, sp: &SpecPending, _nrows: &[usize], temps: &[f32], seeds: &[u64]) -> Vec<i64> {
    let (mut t, mut k) = (Vec::new(), Vec::new());
    for b in 0..sp.trees.len() {
        for &d in &sp.trees[b].depths {
            t.push(temps[b]);
            k.push(crate::sampling::key(seeds[b], (sp.p0[b] + d as i64 + 1) as u64));
        }
    }
    if use_coarse_verify(m) {
        m.sample_rows_from_x(local, &t, &k)
    } else {
        m.sample_rows(local, &t, &k)
    }
}
/// DS41_CTRL_LOCAL (default on; 0: rank 0 sends each round's rows and accepted counts): every rank makes a speculative
/// round's decisions itself from bitwise-identical inputs (drafts, confidences and sampled rows are the same on every
/// rank: the all-reduces sum in rank order), so after the round's sdraft (which carries each sequence's draft budget and
/// stop ids) no rank waits for another message. Needs DS41_VERIFY_SPLIT; not with DS41_SPEC_RS (rank 0's verdicts).
/// DS41_CTRL_CHECK=1: rank 0 still sends rows and counts, the other ranks assert they made the same decisions.
fn ctrl_local_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_CTRL_LOCAL").map_or(true, |v| v != "0") && verify_split_on() && !super::spec::rs_on())
}
fn ctrl_check_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_CTRL_CHECK").is_ok_and(|v| v == "1")) }
/// A verify's rows: each sequence's last token, then its first chosen[b] drafts.
fn verify_rows(toks: &[i64], drafts: &[Vec<i64>], chosen: &[usize]) -> Vec<Vec<i64>> {
    (0..toks.len()).map(|b| { let mut r = vec![toks[b]]; r.extend(&drafts[b][..chosen[b].min(drafts[b].len())]); r }).collect()
}
/// Accepted drafts of one sequence: row tokens ys (ys[k] follows row k) agree with the drafts row[1..] while not a stop.
#[allow(dead_code)]
fn accept_len(row: &[i64], ys: &[i64], stops: &[i64]) -> usize {
    let d = row.len() - 1;
    let mut k = 0;
    while k < d && row[k + 1] == ys[k] && !stops.contains(&ys[k]) { k += 1; }
    k
}
fn spec_commit(m: &Model, stores: &mut [Store], sp: SpecPending, keep: &[i64]) {
    let paths: Vec<Vec<usize>> = keep.iter().map(|&k| (0..k as usize).collect()).collect();
    spec_commit_paths(m, stores, sp, &paths);
}
fn spec_commit_paths(m: &Model, stores: &mut [Store], sp: SpecPending, paths: &[Vec<usize>]) {
    let mut seed_hids: Vec<Tensor> = Vec::with_capacity(sp.sidx.len());
    for ((((b, &i), rb), ts), path) in sp.sidx.iter().enumerate().zip(sp.rbs).zip(sp.tstates).zip(paths) {
        if let Some(ts) = ts {
            let acc_ids: Vec<i64> = path.iter().map(|&u| ts.tree.ids[u]).collect();
            m.commit_tree(&mut stores[i].seq, rb, ts, path);
            stores[i].history.truncate(sp.hlen[b]);
            stores[i].history.extend_from_slice(&acc_ids);
            super::lookup::record_global_tokens(&acc_ids);
            let is_contig = path.is_empty() || path.windows(2).all(|w| w[1] == w[0] + 1);
            if is_contig {
                let off0 = path.first().copied().unwrap_or(0) as i64;
                seed_hids.push(sp.hid.narrow(0, sp.offs[b] + off0, path.len() as i64));
            } else {
                let g_rows: Vec<i64> = path.iter().map(|&u| sp.offs[b] + u as i64).collect();
                seed_hids.push(sp.hid.index_select(0, &super::kern::upload_i64(&g_rows, m.dev)));
            }
        } else {
            let k = path.len() as i64;
            m.spec_rollback(&mut stores[i].seq, rb, k);
            stores[i].history.truncate(sp.hlen[b] + k as usize);
            let hlen = stores[i].history.len();
            if hlen >= sp.hlen[b] {
                super::lookup::record_global_tokens(&stores[i].history[sp.hlen[b]..hlen]);
            }
            seed_hids.push(sp.hid.narrow(0, sp.offs[b], k));
        }
    }
    let mut seqs = seqs_of(stores, &sp.sidx);
    m.mtp_seed_batch(&mut seqs, &seed_hids, &sp.p0);
}
/// DS41_STEP_STATS=1: every 100 decode steps, the mean time of a scheduler iteration before the decode step
/// (requests, prefill chunks), of the decode step (synchronized) and the whole period between steps, and the batch.
fn step_stats(t_loop: Instant, t_dec: Instant, b: usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("DS41_STEP_STATS").is_ok_and(|v| v == "1")) { return; }
    crate::rtorch::Cuda::synchronize(0);
    thread_local! { static ACC: std::cell::RefCell<(usize, f64, f64, f64, usize, Option<Instant>)> = const { std::cell::RefCell::new((0, 0.0, 0.0, 0.0, 0, None)) }; }
    ACC.with(|a| {
        let mut a = a.borrow_mut();
        let now = Instant::now();
        a.0 += 1;
        a.1 += (t_dec - t_loop).as_secs_f64() * 1e3;
        a.2 += (now - t_dec).as_secs_f64() * 1e3;
        if let Some(p) = a.5 { a.3 += (now - p).as_secs_f64() * 1e3; }
        a.4 += b;
        a.5 = Some(now);
        if a.0 == 100 {
            eprintln!("[ds41-step] 100 steps: batch {:.1}, before {:.2} ms, decode {:.2} ms, period {:.2} ms", a.4 as f64 / 100.0, a.1 / 100.0, a.2 / 100.0, a.3 / 99.0);
            *a = (0, 0.0, 0.0, 0.0, 0, Some(now));
        }
    });
}
/// Speculative decoding only while at most DS41_SPEC_MAX_BATCH (4) sequences decode together: every verified row reads
/// its own experts (~6 ms), so with several sequences plain batched steps give more tokens per second; the plain step
/// keeps the DSpark windows seeded, so the batch can switch either way.
fn spec_max_batch() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS41_SPEC_MAX_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(4))
}
/// Verify cost model of a speculative round (DS41_SPEC_COST="base,seq,row" ms, default 22,0.5,2.5: a verify of R rows of B
/// sequences costs about base + seq B + row R; every row reads its own routed experts, every sequence runs its own
/// attention middle): the draft counts that maximize expected tokens per millisecond, with sigmoid(confidence) of a
/// draft as its chance of acceptance given its predecessors; each sequence gets its own count. Only the number of
/// verified drafts changes, never the output. The old 24,0.6,5 was fitted to plain steps of 1, 2, 4 and 8 sequences
/// (29.5 / 35.7 / 46.7 / 64.6 ms); after the decode work of 2026-10-27 (26.3 / 33.5 / 43.7 / 57.0 ms) the extra rows
/// are relatively cheaper, and the row cost was set by service decode_bench (median of 2, prose / structured / code
/// tok/s): c1 59.7 / 113.3 / 100.3 -> 62.1 / 113.5 / 101.6, c2 82.8 / 156.0 / 125.0 -> 86.2 / 157.2 / 132.5,
/// c4 103.8 / 196.5 / 146.3 -> 110.0 / 197.6 / 154.1 (row 3.0: prose c1 63.4 but c2 / code no better; 2.0: prose c1 62.6).
fn spec_cost() -> (f64, f64, f64) {
    static C: std::sync::OnceLock<(f64, f64, f64)> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        let v: Vec<f64> = std::env::var("DS41_SPEC_COST").ok().map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
        if v.len() == 3 { (v[0], v[1], v[2]) } else { (25.0, 0.5, 3.5) }
    })
}
/// Optional B=1 verify cost override (`DS41_SPEC_COST_B1="base,seq,row"`, default unset = reuse `DS41_SPEC_COST`).
fn spec_cost_b1() -> Option<(f64, f64, f64)> {
    static C: std::sync::OnceLock<Option<(f64, f64, f64)>> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        let v: Vec<f64> = std::env::var("DS41_SPEC_COST_B1")
            .ok()?
            .split(',')
            .filter_map(|x| x.trim().parse().ok())
            .collect();
        (v.len() == 3).then(|| (v[0], v[1], v[2]))
    })
}
/// Optional piecewise step penalties (`DS41_SPEC_COST_STEPS="th:extra_ms,..."`, e.g. `"5:1.5,16:4.0,21:2.0"`).
fn spec_cost_steps() -> &'static [(usize, f64)] {
    static S: std::sync::OnceLock<Vec<(usize, f64)>> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let mut out: Vec<(usize, f64)> = std::env::var("DS41_SPEC_COST_STEPS")
            .ok()
            .map(|s| {
                s.split(',')
                    .filter_map(|part| {
                        let (a, b) = part.trim().split_once(':')?;
                        let th = a.trim().parse::<usize>().ok()?;
                        let ms = b.trim().parse::<f64>().ok()?;
                        (ms.is_finite() && ms >= 0.0).then_some((th, ms))
                    })
                    .collect()
            })
            .unwrap_or_default();
        out.sort_by_key(|&(th, _)| th);
        out
    })
}
/// The acceptance model of choose_drafts: P(draft accepted | its predecessors accepted) = sigmoid(a conf + b), (a, b)
/// per temperature class (greedy, sampled), DS41_SPEC_CALIB="a0,b0;a1,b1" (default 1.165,0.085;1,0: greedy fitted
/// with bench/ds41/spec_calib.py on DS41_SPEC_LOG rounds under DS41_DRAFT_HEAD_FP4=1). Only the number of verified drafts changes.
fn spec_calib(temp: f32) -> (f64, f64) {
    static C: std::sync::OnceLock<[(f64, f64); 2]> = std::sync::OnceLock::new();
    let c = C.get_or_init(|| {
        let mut c = [(1.165, 0.085), (0.90, 0.05)];
        if let Ok(v) = std::env::var("DS41_SPEC_CALIB") {
            for (i, part) in v.split(';').take(2).enumerate() {
                let x: Vec<f64> = part.split(',').filter_map(|t| t.trim().parse().ok()).collect();
                if x.len() == 2 { c[i] = (x[0], x[1]); }
            }
        }
        c
    });
    c[(temp > 0.0) as usize]
}
/// Rows of one decode / verify call the DS41_BATCH_INVARIANT paths cover: kern::inv_rows() (DS41_INV_ROWS, 32 or 64;
/// the one limit of the scoped kernel paths, kern::WideScope / wide_rows); a larger call silently takes the
/// row-count-dependent paths.
fn inv_rows() -> usize { super::kern::inv_rows() as usize }
/// The cap on a speculative round's verify rows in all (choose_drafts; the warm-up's row graphs): DS41_SPEC_MAX_ROWS
/// (default: none), with DS41_BATCH_INVARIANT=1 default inv_rows() and an explicit value above it clamped to it. Rank 0's
/// value, set once at startup on every rank (spec_rows_agree), so the ranks' local draft choices cannot differ.
static SPEC_ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
fn spec_max_rows() -> usize { *SPEC_ROWS.get().expect("spec_rows_agree not run") }
/// Every rank at startup (one small allreduce): this rank's cap from its environment, then rank 0's adopted. The
/// kernel limit inv_rows() must be the same on every rank (else the ranks' shards of a call take different paths):
/// a rank whose DS41_INV_ROWS differs from rank 0's stops here.
/// Returns (cap, the explicit DS41_SPEC_MAX_ROWS when it was clamped).
fn spec_rows_agree(rank: usize, dev: Device) -> (usize, Option<usize>) {
    let req: Option<usize> = std::env::var("DS41_SPEC_MAX_ROWS").ok().and_then(|v| v.parse().ok());
    let lim = inv_rows();
    let (own, clamped) = match (super::kern::batch_inv_on(), req) {
        (false, r) => (r.unwrap_or(usize::MAX), None),
        (true, None) => (lim, None),
        (true, Some(r)) => (r.min(lim), (r > lim).then_some(r)),
    };
    const NONE: usize = 1 << 20;   // "no cap" on the wire (f32-exact)
    let t = Tensor::from_slice(&(if rank == 0 { [own.min(NONE) as f32, lim as f32] } else { [0.0, 0.0] })).to_device(dev);
    crate::tp::allreduce(&t);
    let r0 = t.double_value(&[0]) as usize;
    let lim0 = t.double_value(&[1]) as usize;
    assert_eq!(lim, lim0, "rank{rank}: batch-invariant row limit {lim} (DS41_INV_ROWS) differs from rank 0's {lim0}");
    let cap = if r0 >= NONE { usize::MAX } else { r0 };
    if cap != own { eprintln!("[ds41-serve] rank{rank}: verify row cap {own} from this rank's environment differs from rank 0's; rank 0's used"); }
    SPEC_ROWS.set(cap).expect("spec_rows_agree twice");
    (cap, clamped)
}
/// Decode / verify calls of more than inv_rows() rows with DS41_BATCH_INVARIANT=1 (rank 0; `stats` inv_over_calls, with
/// the limit as inv_rows).
static INV_OVER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn inv_rows_check(rows: usize) {
    if rows > inv_rows() && super::kern::batch_inv_on() && INV_OVER.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
        eprintln!("[ds41-serve] batch invariance: a decode call of {rows} rows exceeds {}, row-count-dependent paths used", inv_rows());
    }
}
/// One-off cost (ms) of crossing from <= 32 to > 32 verify rows when DS41_INV_ROWS=64 (0 = linear model).
/// DS41_SPEC_COST_ONLINE (default on; 0 off): rank-0 sliding ridge-regularized fit of `ms(B, R) = base + seq*B + row*R`
/// around the topology default, broadcast inside `sdraft` so all TP ranks stay 100% lockstep while adapting smoothly
/// between short prompts (~40 ms/rd) and 100K–200K contexts (~52–58 ms/rd).
fn spec_cost_online_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_SPEC_COST_ONLINE").map_or(true, |v| v != "0"))
}

struct OnlineCostModel {
    prior: (f64, f64, f64),
    cur: (f64, f64, f64),
    win: VecDeque<(f64, f64, f64)>,
}

impl OnlineCostModel {
    fn new(prior: (f64, f64, f64)) -> Self {
        Self { prior, cur: prior, win: VecDeque::with_capacity(64) }
    }
    fn current(&self) -> (f64, f64, f64) {
        let r2 = |x: f64| (x * 100.0).round() / 100.0;
        (r2(self.cur.0), r2(self.cur.1), r2(self.cur.2))
    }
    fn observe(&mut self, b: usize, rows: usize, round_ms: f64) {
        if !round_ms.is_finite() || round_ms < 10.0 || round_ms > 250.0 || b == 0 || rows == 0 || rows > 32 {
            return;
        }
        if self.win.len() >= 64 { self.win.pop_front(); }
        self.win.push_back((b as f64, rows as f64, round_ms));
        if self.win.len() < 12 { return; }
        let (base0, seq0, row0) = self.prior;
        let n = self.win.len() as f64;
        let (mut r_sum, mut dy_sum) = (0.0, 0.0);
        for &(bi, ri, msi) in &self.win {
            r_sum += ri;
            dy_sum += (msi - seq0 * bi) - (base0 + row0 * ri);
        }
        let (r_mean, dy_mean) = (r_sum / n, dy_sum / n);
        let (mut s_rr, mut s_ry) = (0.0, 0.0);
        for &(bi, ri, msi) in &self.win {
            let dy = (msi - seq0 * bi) - (base0 + row0 * ri);
            let dr = ri - r_mean;
            s_rr += dr * dr;
            s_ry += dr * (dy - dy_mean);
        }
        // Centered ridge regression: zero cross-leakage between base shift and row slope,
        // and gracefully assigns pure intercept shift to base when row variance is low.
        let (lambda_b, lambda_r) = (6.0f64, 120.0f64);
        let d_row = s_ry / (s_rr + lambda_r);
        let d_base = (n / (n + lambda_b)) * (dy_mean - d_row * r_mean);
        let target_base = (base0 + d_base).clamp(base0 * 0.70, base0 * 1.85);
        let target_row = (row0 + d_row).clamp(row0 * 0.65, row0 * 1.60);
        let alpha = 0.25;
        self.cur.0 = self.cur.0 * (1.0 - alpha) + target_base * alpha;
        self.cur.2 = self.cur.2 * (1.0 - alpha) + target_row * alpha;
    }
}

fn spec_row_step_ms() -> f64 {
    static S: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("DS41_SPEC_ROW_STEP_MS").ok().and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(0.0))
}

fn choose_drafts(confs: &[Vec<f32>], maxd: &[usize], temps: &[f32]) -> Vec<usize> {
    let b = confs.len();
    let max_rows = spec_max_rows();
    static FIXED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *FIXED.get_or_init(|| std::env::var("DS41_SPEC_MIN_P").is_ok()) {   // the fixed-threshold rule (comparison)
        let mut d: Vec<usize> = confs.iter().zip(maxd).map(|(c, &m)| super::spec::spec_len(c, m)).collect();
        // within the row cap: drafts off the sequence with the most (the first of equals)
        while b + d.iter().sum::<usize>() > max_rows {
            let s = (0..b).rev().max_by_key(|&s| d[s]).unwrap();
            if d[s] == 0 { break; }
            d[s] -= 1;
        }
        return d;
    }
    let (base, seq, row) = spec_cost();
    let step_ms = spec_row_step_ms();
    // P[s][i]: probability that the first i + 1 drafts of sequence s are all accepted
    let p: Vec<Vec<f64>> = confs.iter().zip(maxd).zip(temps).map(|((c, &m), &t)| {
        let (a, bb) = spec_calib(t);
        let mut acc = 1.0;
        c.iter().take(m).map(|&x| { acc *= 1.0 / (1.0 + (-(a * x as f64 + bb)).exp()); acc }).collect()
    }).collect();
    // every sequence its own count: rows are added (the most likely next draft first) while a row's expected gain beats
    // the round's current rate (the verify graphs depend on the total row count only)
    // max_rows (spec_max_rows: DS41_SPEC_MAX_ROWS, default none; 32 with DS41_BATCH_INVARIANT=1): at most this many
    // rows in all (b alone when b >= max_rows). Without the switch it stays off: a cap of 16 measured worse (10-28, c4
    // structured 202 -> 181 tok/s: the dropped drafts were worth more than the time).
    let step_at = if super::kern::inv_rows() > 32 { 32 } else { usize::MAX };
    choose_drafts_with(&p, base, seq, row, max_rows, step_at, step_ms)
}

/// Core greedy draft selector: picks drafts in descending acceptance order while marginal rate beats current rate.
/// When `step_ms > 0` and `step_at < max_rows` (DS41_INV_ROWS=64 crossing 32 verify rows), compares the best
/// `<= step_at` plan against paying the one-off `step_ms` cost once and letting subsequent high-confidence drafts
/// amortize it, returning whichever achieves higher overall throughput `gain / cost`.
fn choose_drafts_with(p: &[Vec<f64>], base: f64, seq: f64, row: f64, max_rows: usize, step_at: usize, step_ms: f64) -> Vec<usize> {
    let b = p.len();
    let mut d = vec![0usize; b];
    let mut rows = b;
    let (mut gain, mut cost) = (b as f64, base + (seq + row) * b as f64);
    let step_enabled = step_ms > 0.0 && step_at < max_rows;
    let mut best_lo: Option<(Vec<usize>, f64)> = None;
    loop {
        if rows >= max_rows { break; }
        let best = (0..b).filter(|&s| d[s] < p[s].len()).max_by(|&x, &y| p[x][d[x]].total_cmp(&p[y][d[y]]));   // (total_cmp: a NaN confidence must not panic every rank)
        let Some(s) = best else { break };
        let g = p[s][d[s]];
        if step_enabled && rows == step_at && best_lo.is_none() {
            best_lo = Some((d.clone(), gain / cost));
            cost += step_ms;
            gain += g;
            cost += row;
            d[s] += 1;
            rows += 1;
            continue;
        }
        if (gain + g) / (cost + row) <= gain / cost { break; }
        gain += g; cost += row; d[s] += 1; rows += 1;
    }
    if let Some((d_lo, rate_lo)) = best_lo {
        if gain / cost <= rate_lo { return d_lo; }
    }
    d
}

/// Host time in the first draft block (including early prefetch) and the dispatched chain2 calls.
/// A lookup fast-path round skips both blocks, leaving `draft1_host_ms` unset and `chain2_batch` zero.
#[derive(Default)]
struct SpecDraftTiming {
    draft1_host_ms: Option<f64>,
    chain2_host_ms: f64,
    chain2_batch: usize,
    lookup_fastpath: bool,
}
fn spec_on() -> bool { static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *E.get_or_init(|| std::env::var("DS41_SPEC").map_or(true, |v| v != "0")) }


pub(super) fn sample(lg: &Tensor, temp: f32, seed: u64, pos: i64) -> i64 {
    if temp <= 0.0 { return lg.argmax(-1, false).int64_value(&[0]); }
    extern "C" { fn rs_gumbel_noise(out: *mut f32, stride: i64, rows: i32, cols: i32, col_offset: i64, temps: *const f32, keys: *const u64) -> i32; }
    let l = lg.to_kind(Kind::Float).contiguous();
    let noise = Tensor::empty_like(&l);
    let temps = [temp];
    let keys = [crate::sampling::key(seed, pos as u64)];
    assert_eq!(unsafe { rs_gumbel_noise(noise.data_ptr().cast(), noise.stride()[0], 1, l.size()[1] as i32, 0, temps.as_ptr(), keys.as_ptr()) }, 0);
    (l + noise).argmax(-1, false).int64_value(&[0])
}

// Scope the proxy sleep hint to the serving thread's blocking receive.
// Clear it before executing any command, including on EOF or unwind.
fn wait_for_input<T>(receive: impl FnOnce() -> T) -> T {
    extern "C" { fn ds41_arn_input_wait(waiting: i32); }
    struct Wake;
    impl Drop for Wake {
        fn drop(&mut self) { unsafe { ds41_arn_input_wait(0) }; }
    }
    unsafe { ds41_arn_input_wait(1) };
    let _wake = Wake;
    receive()
}

/// Control channel: rank 0 -> every other rank, one JSON line per step.
enum Ctrl { Lead(Vec<TcpStream>), Follow(BufReader<TcpStream>), Solo }
impl Ctrl {
    fn open(rank: usize, world: usize) -> Ctrl {
        if world == 1 { return Ctrl::Solo; }
        let port = crate::tp::spark_env("MASTER_PORT").and_then(|v| v.parse::<i64>().ok()).unwrap_or(29961) + 31;
        if rank == 0 {
            let l = TcpListener::bind(("0.0.0.0", port as u16)).expect("ctrl bind");
            let mut peers: Vec<(usize, TcpStream)> = (1..world).map(|_| {
                let (mut s, _) = l.accept().expect("ctrl accept");
                let mut b = [0u8; 1];
                std::io::Read::read_exact(&mut s, &mut b).unwrap();
                s.set_nodelay(true).unwrap();
                (b[0] as usize, s)
            }).collect();
            peers.sort_by_key(|p| p.0);
            Ctrl::Lead(peers.into_iter().map(|p| p.1).collect())
        } else {
            let addr = crate::tp::spark_env("MASTER_ADDR").expect("SPARK_MASTER_ADDR / GLM53_MASTER_ADDR");
            let mut s = (0..600).find_map(|_| TcpStream::connect((addr.as_str(), port as u16)).ok().or_else(|| { std::thread::sleep(std::time::Duration::from_millis(200)); None }))
                .expect("ctrl connect");
            s.set_nodelay(true).unwrap();
            s.write_all(&[rank as u8]).unwrap();
            Ctrl::Follow(BufReader::new(s))
        }
    }
    fn send(&mut self, v: &Value) {
        if let Ctrl::Lead(ps) = self { let line = format!("{v}\n"); for p in ps.iter_mut() { p.write_all(line.as_bytes()).expect("ctrl send"); } }
    }
    fn send_frame(&mut self, frame: &[u8]) {
        if let Ctrl::Lead(ps) = self {
            for p in ps { p.write_all(frame).expect("ctrl frame"); }
        }
    }
    fn send_to(&mut self, rank: usize, v: &Value, raw: &[u8]) {
        if let Ctrl::Lead(ps) = self {
            let line = format!("{v}\n");
            let p = &mut ps[rank - 1];
            p.write_all(line.as_bytes()).expect("ctrl send_to hdr");
            if !raw.is_empty() { p.write_all(raw).expect("ctrl send_to raw"); }
        }
    }
    fn recv(&mut self) -> Value {
        match self { Ctrl::Follow(r) => { let mut s = String::new(); r.read_line(&mut s).expect("ctrl recv"); serde_json::from_str(&s).expect("ctrl json") } _ => unreachable!() }
    }
    fn recv_raw(&mut self, n: usize) -> Vec<u8> {
        match self { Ctrl::Follow(r) => { let mut b = vec![0u8; n]; r.read_exact(&mut b).expect("ctrl recv_raw"); b } _ => unreachable!() }
    }
    /// Host-side 1-byte lockstep readiness gather to rank 0 over the existing TCP_NODELAY control channel
    /// (replaces GPU allreduce + host stream sync on `restore_tick` so active decode streams never stall).
    /// Safe only for leader-decided half-duplex votes where followers do not branch on the global consensus.
    fn agree_lead(&mut self, local_ready: bool) -> bool {
        match self {
            Ctrl::Solo => local_ready,
            Ctrl::Lead(ps) => {
                let mut ok = local_ready;
                for p in ps.iter_mut() {
                    let mut b = [0u8; 1];
                    p.read_exact(&mut b).expect("ctrl agree read");
                    ok &= b[0] != 0;
                }
                ok
            }
            Ctrl::Follow(r) => {
                r.get_mut().write_all(&[local_ready as u8]).expect("ctrl agree write");
                local_ready
            }
        }
    }
    /// Every peer sees the same complete list before any rank can reject
    /// the configuration. A follower-only panic before a GPU ACK leaves
    /// the remaining ranks waiting for a participant that already exited.
    fn check_config(&mut self, cfg: &Value, world: usize) {
        if world <= 1 { return; }
        let configs = self.gather_broadcast(cfg);
        assert_eq!(configs.len(), world, "DS41 incomplete startup config exchange");
        for (rank, other) in configs.iter().enumerate().skip(1) {
            if *other == configs[0] { continue; }
            let base = configs[0].as_object().expect("rank 0 configuration");
            let peer = other.as_object().expect("peer configuration");
            let mut fields = base.keys().chain(peer.keys())
                .filter(|k| base.get(*k) != peer.get(*k)).collect::<Vec<_>>();
            fields.sort_unstable();
            fields.dedup();
            panic!("DS41 startup config mismatch between rank 0 and rank {rank}: {fields:?}");
        }
    }
    // Advice is used only for IO. Agree before graphs capture any table
    // pointer. Core model and collective configuration must still match.
    fn agree_advice(&mut self, digest: Option<&str>, world: usize) -> bool {
        let peers = self.gather_broadcast(&json!(digest));
        assert_eq!(peers.len(), world, "DS41 incomplete advisory exchange");
        peers.windows(2).all(|v| v[0] == v[1])
    }

    /// Startup all-to-all JSON gather-broadcast across ranks (used for peer mesh endpoint discovery).
    fn gather_broadcast(&mut self, my_val: &Value) -> Vec<Value> {
        match self {
            Ctrl::Solo => vec![my_val.clone()],
            Ctrl::Lead(ps) => {
                let mut all = Vec::with_capacity(ps.len() + 1);
                all.push(my_val.clone());
                for p in ps.iter_mut() {
                    let mut line = String::new();
                    let mut br = BufReader::new(&mut *p);
                    br.read_line(&mut line).expect("ctrl gather read");
                    all.push(serde_json::from_str(&line).expect("ctrl gather json"));
                }
                let out = format!("{}\n", json!(all));
                for p in ps.iter_mut() {
                    p.write_all(out.as_bytes()).expect("ctrl gather bcast");
                }
                all
            }
            Ctrl::Follow(r) => {
                let line = format!("{my_val}\n");
                r.get_mut().write_all(line.as_bytes()).expect("ctrl gather send");
                let mut resp = String::new();
                r.read_line(&mut resp).expect("ctrl gather recv");
                serde_json::from_str(&resp).expect("ctrl gather resp json")
            }
        }
    }
}

/// One row-graph / draft-graph warm-up item (DS41_WARM_DEFER: the batched shapes captured after the engine is ready).
#[derive(Clone)]
enum Warm { Draft(usize), Chain2(usize), Rows(Vec<usize>) }
// Warm and budget the same two Markov variants. A draft item already
// covers the body and its ordinary head. Charge one additional unit
// when warm-up requests both heads (including conservative fallbacks).
fn other_draft_temp(b: usize) -> Option<f32> {
    let greedy = (b == 1 && super::tree::margin::mode() != 0)
        || ((2..=4).contains(&b) && super::tree::batch_value::mode() != 0);
    let sample = (b == 1 && super::tree::sample::mode() != 0)
        || ((2..=4).contains(&b) && super::tree::batch_value::sample_mode() != 0);
    ((greedy || sample) && !super::tree::spec_tree_on())
        .then_some(if greedy && sample { 1.5 } else { 1.0 })
}

fn warm_reserve(
    plan: &[Warm],
    mut ordinary: HashSet<usize>,
    extra: impl Fn(usize) -> bool,
) -> usize {
    plan.iter().map(|w| match w {
        Warm::Rows(lens) => usize::from(ordinary.insert(lens.iter().sum())),
        Warm::Draft(b) => 1 + usize::from(extra(*b)),
        Warm::Chain2(_) => 1,
    }).sum()
}

// A batch can outgrow the prewarmed graph grid even if every sequence
// fits (a 16/16/16/6 copy, or a 7-way 39-row MTP step). Limit only the
// draft tail of those chains. The plan is rank-independent even during
// deferred warm-up. Checking the local LRU here could split the ranks.
#[derive(Clone, Copy)]
struct WarmWidths(u64);
impl WarmWidths {
    fn new(planned: &HashSet<usize>, enabled: bool) -> Self {
        if !enabled || !planned.contains(&32) { return Self(0); }
        let mut mask = 0;
        for &rows in planned {
            if (32..=64).contains(&rows) { mask |= 1u64 << (rows - 1); }
        }
        Self(mask)
    }

    fn fit(self, trees: &mut [super::tree::VerifyTree], cursor: usize) -> usize {
        if self.0 == 0 { return 0; }
        let total: usize = trees.iter().map(|t| t.len()).sum();
        if !(33..=64).contains(&total) || trees.len() > 32 { return 0; }
        let allowed = self.0 & (u64::MAX >> (64 - total));
        let target = 64 - allowed.leading_zeros() as usize;
        if target == total || !trees.iter().all(|t| t.is_chain()) { return 0; }
        // Shorten the longest chain first. Rotate equal lengths by a
        // committed position shared by the scheduler and all followers.
        let batch = trees.len();
        let start = cursor % batch;
        for _ in target..total {
            let index = (start..start + batch).map(|i| i % batch)
                .max_by_key(|&i| trees[i].len()).unwrap();
            let t = &mut trees[index];
            debug_assert!(t.len() > 1);
            t.ids.pop();
            t.parents.pop();
            t.depths.pop();
        }
        total - target
    }
}

// Build the same ordered list on every rank from the agreed plan,
// never from a local graph cache. Keys > 8 always use the ordinary graph.
fn missing_copy_totals(planned: &HashSet<usize>, limit: usize, wide: bool) -> Vec<usize> {
    (9..=limit.min(32))
        .chain([48, 64].into_iter().filter(|_| wide))
        .filter(|n| !planned.contains(n))
        .collect()
}

/// The tokens the warm-up feeds store i.
fn warm_toks(n: usize) -> Vec<i64> { (0..n as i64).map(|i| 1234 + i).collect() }
/// Runs `w` on `stores` (the warm-up's stores, or the small private ones of the deferred items): the draft of B stores,
/// or a verify (plain forward without speculation) of `lens` rows per store, committing one row each.
fn warm_run(m: &Model, stores: &mut [Store], w: &Warm, spec: bool) -> usize {
    let _priming = super::expert_cache::priming();
    let toks = warm_toks(stores.len());
    match w {
        Warm::Draft(b) => {
            let sidx: Vec<usize> = (0..*b).collect();
            if let Some(temp) = other_draft_temp(*b) {
                let _ = spec_draft(m, stores, &sidx, &toks[..*b], &vec![temp; *b], &vec![0; *b]);
            }
            spec_draft(m, stores, &sidx, &toks[..*b], &vec![0.0; *b], &vec![0; *b]).0[0].len()
        }
        Warm::Chain2(b) => {
            let sidx: Vec<usize> = (0..*b).collect();
            let blk = m.c.dspark_block as usize;
            let d1: Vec<Vec<i64>> = (0..*b).map(|i| (0..blk as i64).map(|j| toks[i] + j + 1).collect()).collect();
            let seqs = seqs_of(stores, &sidx);
            let max_extra = chain2_max_d().saturating_sub(blk).clamp(1, blk);
            let _ = m.mtp_draft_chain2(&seqs, &toks[..*b], &d1, &vec![0.0; *b], &vec![0; *b], max_extra);
            0
        }
        Warm::Rows(lens) => {
            let b = lens.len();
            let sidx: Vec<usize> = (0..b).collect();
            let rows: Vec<Vec<i64>> = lens.iter().enumerate().map(|(i, &k)| (0..k as i64).map(|j| toks[i] + j).collect()).collect();
            if spec {
                let (_, sp) = spec_verify(m, stores, &sidx, &rows);
                spec_commit(m, stores, sp, &vec![1; b]);
            } else {
                let mut seqs = seqs_of(stores, &sidx);
                let _ = m.forward_rows(&mut seqs, &rows);
            }
            0
        }
    }
}
/// The private stores of the deferred warm-up items (small KV of their own, outside the pool), primed with 64 tokens
/// like the warm-up's.
fn warm_stores(m: &Model, n: usize) -> Vec<Store> {
    let _priming = super::expert_cache::priming();
    let mut st: Vec<Store> = (0..n).map(|_| Store { seq: m.new_seq(1024), lease: None, history: vec![], lookup_idx: super::lookup::HistoryIndex::default(), busy: false, used: 0, segs: vec![], sealed: false, sealed_picture: None, picture_cut: None, relay: Vec::new() }).collect();
    let ids: Vec<i64> = (0..64).map(|i| 1000 + (i * 7919) % 100000).collect();
    for s in 0..n { let _ = step(m, &mut st, s, &ids, true, true, &[], None, false); }
    st
}
/// Reserve per new graph unit outside the KV pool.
fn warm_graph_bytes() -> i64 {
    std::env::var("DS41_WARM_GRAPH_MB").ok().and_then(|v| v.parse::<i64>().ok()).unwrap_or(56) << 20
}

/// One forward step every rank runs: `ids` appended to store `s` (reset first when asked); returns the logits of the
/// last row.
/// `last`: the prompt's last chunk (logits wanted). With CED (default) prompt chunks run the encoder only and the last
/// one closes with the decoder replay (Model::prefill_ced); the logits of other chunks are not computed.
/// `vis`: the image rows of this chunk (rank 0; crate::mm_canvas::MmState::chunk_rows).
#[allow(clippy::too_many_arguments)]
fn step(m: &Model, stores: &mut [Store], s: usize, ids: &[i64], reset: bool, last: bool, ck: &[i64], vis: Option<(Vec<i64>, Tensor)>, resume: bool) -> Tensor {
    if reset { m.reset_seq(&mut stores[s].seq); stores[s].history.clear(); stores[s].lookup_idx.clear(); }
    stores[s].seq.ck_req = ck.to_vec();
    stores[s].seq.vis = vis;
    // short pieces through the row graphs (decoder state complete), prefill chunks eagerly (last row's logits only);
    // the DSpark stages' window is seeded from the target hidden states either way. Pieces with image positions always
    // eagerly (the row graphs embed vocabulary ids only); decided from the ids, the same on every rank.
    let img = ids.iter().any(|&t| crate::mm_canvas::is_salted(t));
    let seq = &stores[s].seq;
    let ced = super::model::ced_on() && (seq.dec_pos != seq.pos || ids.len() > 8 || img);
    let Store { seq, lookup_idx, history, .. } = &mut stores[s];
    // Appending prompt rows is unconditional on success. Keep the
    // buffer immutable until the target forward and scoped read finish.
    history.extend_from_slice(ids);
    let mut forward = || {
        let (lg, hid) = if ced {
            match m.prefill_ced_step(seq, ids, last, resume) {
                Some(x) => (m.logits(&x), m.last_hidden.borrow_mut().take()),
                None => (Tensor::zeros([1, 1], (crate::rtorch::Kind::Float, m.dev)), None),
            }
        } else if ids.len() <= 8 && !img {
            let (lg, hid) = m.forward_rows(&mut [&mut *seq], &[ids.to_vec()]);
            (lg.narrow(0, lg.size()[0] - 1, 1), hid)
        } else {
            let x = m.forward(seq, ids, Some(&[ids.len() as i64 - 1]));
            (m.logits(&x), m.last_hidden.borrow_mut().take())
        };
        if let Some(h) = hid { let p0 = seq.pos - h.size()[0]; m.mtp_seed(seq, &h, p0); }
        lg
    };
    static INDEX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let overlap = *INDEX.get_or_init(|| std::env::var("DS41_LOOKUP_OVERLAP").as_deref() == Ok("1")
        && spec_on() && super::lookup::prompt_lookup_on());
    let lg = if overlap && !super::mem::is_warming() && m.mtp.is_some() && (m.sp.rank == 0 || ctrl_local_on()) {
        lookup_idx.during_prompt(history, last, ids.len(), forward)
    } else { forward() };
    seq.ck_req.clear();
    lg
}
/// Every rank, after a prefill chunk: save the checkpoints captured inside it (ascending), as chunk-end saves would.
fn pc_save_caps(rules: super::stable_prefill::Rules, image_end: Option<i64>, m: &Model, pc: &mut Option<pcache_core::Cache>, stores: &mut [Store], s: usize) {
    let mut caps = std::mem::take(&mut stores[s].seq.ck_cap);
    if let Some(p) = image_end {
        // Remove the memory-only capture before the disk writer sees it.
        let st = &mut stores[s];
        st.picture_cut = caps.remove(&p).and_then(|cap| {
            let (fixed, meta) = m.pcache_fixed_at(&st.seq, p, &cap, true)?;
            Some(std::rc::Rc::new(handoff::Relay::retain(p as usize,
                super::stable_prefill::ENCODER, &fixed, &meta)))
        });
    }
    let Some(p) = pc.as_mut() else { return };
    for (pos, cap) in caps {
        let Store { seq, history, segs, .. } = &mut stores[s];
        let Some((fixed, meta)) = m.pcache_fixed_at(seq, pos, &cap, rules.encoder) else { continue };
        let which = rules.kind(pos as usize);
        let relay = rules.encoder
            .then(|| handoff::Relay::retain(pos as usize, which, &fixed, &meta));
        let id = p.save(Snapshot { ids: &history[..pos as usize], which, rows: m.pcache_rows(seq), fixed, meta }, s as u64, segs);
        if let Some(r) = relay { r.publish(id, p, stores, s); }
    }
}

/// One decode token for each listed store (ascending store index) in one batch; logits [B, vocab] in that order.
fn step_batch(m: &Model, stores: &mut [Store], sidx: &[usize], ids: &[i64]) -> Tensor {
    let mut seqs: Vec<&mut Seq> = Vec::new();
    for (i, st) in stores.iter_mut().enumerate() {
        if sidx.contains(&i) { seqs.push(&mut st.seq); }
    }
    let per: Vec<Vec<i64>> = ids.iter().map(|&t| vec![t]).collect();
    let (lg, hid) = m.forward_rows(&mut seqs, &per);
    for (k, &i) in sidx.iter().enumerate() {
        stores[i].history.push(ids[k]);
        if let Some(h) = &hid { let p0 = stores[i].seq.pos - 1; m.mtp_seed(&mut stores[i].seq, &h.narrow(0, k as i64, 1), p0); }
    }
    lg
}

/// Prefix cache restore of entry `id` (holding exactly `ids`) into store `s`, on every rank (its lease already holds
/// them); the ranks agree (allreduce) and on any failure all reset the store and drop the entry.
/// Begin an asynchronous disk restore into store `s` (readers stage chunks in the background; the serve loop polls
/// [`pcache_core::Cache::poll`] and finishes with [`pc_restore_finish`] once all ranks' loads are ready).
fn shared_seg_prefix(a: &[u64], b: &[u64]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn pc_restore_begin(m: &Model, pc: &mut Option<pcache_core::Cache>, stores: &mut [Store], s: usize, id: u64) -> pcache_core::Loading {
    let (keep_segs, keep_tokens) = match pc.as_ref() {
        Some(p) => {
            let seg = p.seg_tokens().max(1);
            let entry_segs = p.entry_segs(id).unwrap_or(&[]);
            let valid_toks = stores[s].seq.pos.min(stores[s].history.len() as i64);
            let cap_segs = (valid_toks / seg).max(0) as usize;
            let lease_segs = stores[s].lease.as_ref().map_or(0, |l| (l.len / seg).max(0) as usize);
            let k = shared_seg_prefix(&stores[s].segs, entry_segs).min(cap_segs).min(lease_segs);
            (k, k as i64 * seg)
        }
        None => (0, 0),
    };
    pc_fence(pc, stores, s);
    m.reset_seq_keeping_prefix(&mut stores[s].seq, keep_tokens);
    // The old history is still available to pop just the forked tail.
    // Finish re-checks the actual number of skipped tokens on success.
    let st = &mut stores[s];
    st.lookup_idx.before_restore(&st.history, keep_tokens as usize);
    st.history.clear();
    st.segs.clear();
    let Some(p) = pc.as_mut() else { return pcache_core::Loading::failed("prefix cache off"); };
    let rows = m.pcache_rows(&stores[s].seq);
    p.start_skip(id, keep_segs, &rows, &std::collections::HashMap::new(), &pcache::HOST, m.dev, true)
}

/// Finish an async restore on this rank (all ranks call it at the same point): drain the remaining staged chunks,
/// install the state, agree across ranks and keep/drop the store state. Returns true when every rank restored.
fn pc_restore_finish(m: &Model, pc: &mut Option<pcache_core::Cache>, stores: &mut [Store], s: usize, ld: pcache_core::Loading, id: u64, ids: &[i64], t0: Instant) -> bool {
    let skipped = ld.skipped_segs;
    let keep_tokens = pc.as_ref().map_or(0usize, |p| skipped.saturating_mul(p.seg_tokens().max(0) as usize));
    let read_mib = ld.read_bytes() as f64 / (1024.0 * 1024.0);
    let segs = if let Some(p) = pc.as_mut() {
        let seq = &mut stores[s].seq;
        ld.finish(ids, p, |l| { let segs = l.segs.clone(); m.pcache_install(seq, l).map(|_| segs) })
    } else {
        ld.abandon();
        None
    };
    let all = pcache_core::agree(segs.is_some(), m.dev);
    if all {
        let segs_v = segs.unwrap();
        let total_segs = segs_v.len();
        // pc_restore_begin emptied this buffer, preserving its allocation.
        stores[s].history.clear();
        stores[s].history.extend_from_slice(ids);
        stores[s].lookup_idx.retain_prefix(&stores[s].history, keep_tokens);
        stores[s].segs = segs_v;
        eprintln!("[ds41-serve] pcache restore of {} tokens into store {s} in {:.0} ms (reused {skipped}/{total_segs} segs, {read_mib:.1} MiB read)", ids.len(), t0.elapsed().as_secs_f64() * 1e3);
    } else {
        // (a rank whose restore succeeded resets too: the store must be the same everywhere)
        m.reset_seq(&mut stores[s].seq);
        stores[s].history.clear();
        stores[s].lookup_idx.clear();
        stores[s].segs.clear();
        if let Some(p) = pc.as_mut() { p.drop_entry(id); }
    }
    all
}

// A one- or two-token fork step still needs older committed context
// when preparing the *next* n-gram. Use the same slice on all ranks.
fn engram_left(prompt: &[i64], start: usize) -> &[i64] {
    &prompt[start.saturating_sub(3)..start]
}

#[test]
fn short_fork_lookahead_keeps_its_left_context() {
    let prompt = [7, 8, 9, -1, 4, 5, 6, 7];
    for prefix in 0..=prompt.len() {
        for width in 0..=prompt.len() - prefix {
            let end = prefix + width;
            let mut t = engram_left(&prompt, prefix).to_vec();
            t.extend_from_slice(&prompt[prefix..end]);
            assert_eq!(engram_left(&prompt, end), &t[t.len().saturating_sub(3)..]);
        }
    }
}

/// Fork checkpoint position for `prompt`: the longest prefix shared with a cached prompt or a store's history that the
/// prompt then leaves (the prefill saves a checkpoint there, GLM's fork checkpoint).
fn fork_point_at(pc: &Option<pcache_core::Cache>, stores: &[Store], prompt: &[i64], hit: usize, pc_min: usize) -> usize {
    let fork = pc.as_ref().map_or(0, |p| p.fork_point(prompt)).max(stores.iter().map(|st| {
        let (l, whole) = crate::pcache_core::common_prefix(prompt, &st.history);
        if whole { 0 } else { l }
    }).max().unwrap_or(0));
    if pc.is_some() && fork >= pc_min && fork > hit && fork + 1 < prompt.len() { fork } else { usize::MAX }
}

#[derive(Debug, PartialEq)]
struct RestoreOutcome { done_prompt: usize, hit: usize, src: &'static str }
fn restore_outcome(ok: bool, len: usize) -> RestoreOutcome {
    if ok { RestoreOutcome { done_prompt: len, hit: len, src: "disk" } } else { RestoreOutcome { done_prompt: 0, hit: 0, src: "cold" } }
}
fn pc_save(m: &Model, pc: &mut Option<pcache_core::Cache>, stores: &mut [Store], s: usize, which: usize) {
    if let Some(p) = pc.as_mut() {
        let Store { seq, history, segs, .. } = &mut stores[s];
        let encoder = which != 0;
        let (fixed, meta) = m.pcache_fixed(seq, encoder);
        let relay = encoder.then(|| handoff::Relay::retain(history.len(), which, &fixed, &meta));
        let id = p.save(Snapshot { ids: history, which, rows: m.pcache_rows(seq), fixed, meta }, s as u64, segs);
        if let Some(r) = relay { r.publish(id, p, stores, s); }
    }
}
/// The prefix cache's startup agreement over the control connections.
fn pc_open(rank: usize, world: usize, ctrl: &mut Ctrl, ckpt: &Path, hash: &Path, generation: &str) -> Option<pcache_core::Cache> {
    /// A follower's control connection as a byte stream: reads through its line reader (nothing buffered is lost)
    struct Buffered<'a>(&'a mut BufReader<TcpStream>);
    impl std::io::Read for Buffered<'_> { fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> { self.0.read(b) } }
    impl std::io::Write for Buffered<'_> {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> { self.0.get_mut().write(b) }
        fn flush(&mut self) -> std::io::Result<()> { self.0.get_mut().flush() }
    }
    match ctrl {
        Ctrl::Solo => pcache::open(rank, world, ckpt, hash, generation, pcache_core::Link::Solo),
        Ctrl::Lead(ps) => pcache::open(rank, world, ckpt, hash, generation, pcache_core::Link::Lead(ps.iter_mut().map(|p| p as &mut dyn pcache_core::Duplex).collect())),
        Ctrl::Follow(r) => { let mut b = Buffered(r); pcache::open(rank, world, ckpt, hash, generation, pcache_core::Link::Follow(&mut b)) }
    }
}

/// Raise Linux soft `RLIMIT_NOFILE` up to `min(rlim_max, 65536)` so concurrent long-context serving
/// with NVMe prefix-cache segment restores (which open one O_DIRECT fd per 4K segment) never hits
/// Docker's default 1024-FD soft limit (`EMFILE`). No-op if already >= 65536 or on non-Linux hosts.
fn raise_nofile_limit() {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        #[repr(C)]
        struct Rlimit { rlim_cur: u64, rlim_max: u64 }
        extern "C" {
            fn getrlimit(resource: i32, rlim: *mut Rlimit) -> i32;
            fn setrlimit(resource: i32, rlim: *const Rlimit) -> i32;
        }
        const RLIMIT_NOFILE: i32 = 7;
        let mut rl = Rlimit { rlim_cur: 0, rlim_max: 0 };
        if unsafe { getrlimit(RLIMIT_NOFILE, &mut rl) } == 0 {
            let target = rl.rlim_max.min(65536);
            if rl.rlim_cur < target {
                rl.rlim_cur = target;
                let _ = unsafe { setrlimit(RLIMIT_NOFILE, &rl) };
            }
        }
    }
}

pub fn serve(ckpt: &Path, socket: &Path, hash: &Path) {
    raise_nofile_limit();
    super::profile::apply_serve_defaults();
    let _g = crate::rtorch::no_grad_guard();
    let tp = crate::tp::init_from_env();
    crate::tp::set_tf32(false);
    if tp.world == 3 { super::kern::init_readback(); }
    let dev = Device::Cuda(0);
    let t0 = Instant::now();
    // image input: DeepSeek-ViT (~1.2 GiB + warm-up working set). Hosted on `vis_rank` (rank 1 by default in TP2
    // expert-cache mode to balance memory with rank 0 and unlock +150-200 hot expert slots; rank 0 otherwise).
    let vis_on = super::vision::enabled();
    let reuse = vision_reuse::mode();
    let vis_rank = super::vision::target_rank(tp.world, super::expert_cache::enabled());
    let n_stores = env_i64("DS41_SERVE_STORES", 4) as usize;
    let granule = env_i64("DS41_KV_GRANULE", 256);
    let (chunk, chunk_idle) = pcache::prefill_widths();
    let share = prefill_share::mode();
    let active_request = active_prefix::requested();
    let stable = std::env::var("DS41_STABLE_PREFILL").as_deref() == Ok("1");
    let share_active = active_request && share != 0 && stable && super::kern::inv_cnt_on();
    let restore_mode = restore_fork::mode(stable, super::kern::inv_attn_split_on());
    let snapshots = prompt_snapshot::mode(stable);
    let picture_request = prompt_image::requested();
    let id_mode = control_ids::mode();
    let mut control_ids = control_ids::Pipe::new(id_mode);
    if id_mode != 0 { eprintln!("[ds41-control-ids] rank{} mode={id_mode}", tp.rank); }
    let fixed_cut = pcache::fixed_cut();
    let strict = match std::env::var("DS41_STRICT_PREFIX").as_deref() {
        Ok("1") => true,
        Ok("0") | Err(std::env::VarError::NotPresent) => false,
        _ => panic!("DS41_STRICT_PREFIX must be 0 or 1"),
    };
    let rules = super::stable_prefill::Rules::new(stable, chunk_idle, pcache::min_tokens(), pcache::requested())
        .fixed_cut(fixed_cut);
    if stable {
        eprintln!("[ds41-stable-prefill] rank{} width={chunk_idle}", tp.rank);
        if fixed_cut {
            eprintln!("[ds41-fixed-cut] rank{} schedule_min={} storage={} disk_min={}", tp.rank,
                super::stable_prefill::DEFAULT_MIN, pcache::requested(), pcache::min_tokens());
        }
    }
    if super::ahead::price_enabled() {
        eprintln!("[ds41-excache] rank{} price speculative reads by layer window", tp.rank);
    }
    let mut ctrl = Ctrl::open(tp.rank, tp.world);
    // Cache initialization and prefix-cache discovery already use blocking
    // exchanges. Reject incompatible control flow before either side starts
    // loading weights. Rank-specific locations, slot budgets, and the
    // leader's requested speculative row cap may legitimately differ.
    if tp.world > 1 {
        let load_cfg = json!({
            "pcache": [pcache::requested(), stable, pcache::min_tokens(), share, snapshots],
            "control_ids": id_mode,
            "expert_prewarm": std::env::var("DS41_EXPERT_PREWARM").map_or(true,|v|v!="0"),
            "expert_ordered": std::env::var("DS41_EXPERT_ORDERED").map_or(true,|v|v!="0"),
            "expert_heat": std::env::var("DS41_EXPERT_HEAT").ok(),
            "expert_slack": std::env::var("DS41_EXPERT_SLACK").ok(),
            "expert_verify_prefix": std::env::var("DS41_EXPERT_VERIFY_PREFIX").ok(),
            "expert_verify_fill": std::env::var("DS41_EXPERT_VERIFY_FILL").ok(),
            "expert_verify_waves": std::env::var("DS41_EXPERT_VERIFY_WAVES").ok(),
            "expert_warm_keep": std::env::var("DS41_EXPERT_WARM_KEEP").as_deref() == Ok("1"),
            "expert_episodes": std::env::var("DS41_EXPERT_EPISODES").ok(),
            "expert_scan_history": std::env::var("DS41_EXPERT_SCAN_HISTORY").ok(),
            "moe_pack12": std::env::var("DS41_MOE_PACK12").ok(),
            "mx_panels": std::env::var("DS41_MX_PANELS").ok(),
            "route_prefill": std::env::var("DS41_ROUTE_PREFILL").ok(),
            "route_block": std::env::var("DS41_ROUTE_BLOCK").ok(),
            "route_redux": std::env::var("DS41_ROUTE_REDUX").ok(),
            "gap": super::ahead::gap(),
            "gap_price": super::ahead::price_enabled(),
            "window_scan": super::window_scan::config(),
            "feedback": super::ahead::feedback(),
            "expert_cache": super::expert_cache::enabled(),
            "vision": vis_on,
            "vision_rank": vis_rank,
            "mtp": std::env::var("DS41_MTP").as_deref() == Ok("1"),
            "kv_packed": super::model::kv_packed_env(),
            "batch_invariant": super::kern::batch_inv_on(),
            "inv_rows": inv_rows(),
            "stores": n_stores,
            "granule": granule,
            "chunk": chunk,
            "chunk_idle": chunk_idle,
            "verify_coarse": super::kern::verify_head_coarse_on(),
            "draft_value": super::tree::value_mode(),
            "draft_leaf": super::tree::leaf_requested(),
            "spec_tail": super::spec_tail::enabled(),
            "window_late": std::env::var("DS41_WINDOW_LATE").as_deref() == Ok("1"),
            "ced_last": std::env::var("DS41_CED_LAST").ok(),
        });
        let mut load_cfg = load_cfg;
        load_cfg["fixed_plans"] = json!(pcache::fixed_plans());
        load_cfg["stable_cut"] = json!(fixed_cut);
        load_cfg["strict_prefix"] = json!(strict);
        load_cfg["vision_reuse"] = json!(reuse);
        load_cfg["image_snapshot"] = json!(picture_request);
        load_cfg["restore_fork"] = json!(restore_mode);
        load_cfg["share_active"] = json!(share_active);
        // Rank-local selection and planning must agree before any rank
        // can skip the draft or choose a different verification shape.
        load_cfg["lookup_stable"] = json!(super::repeat::enabled());
        load_cfg["spec_phys_bits"] = json!(super::tree::spec_phys().map(|v| v.config_bits()));
        load_cfg["inv_cnt"] = json!(super::kern::inv_cnt_on());
        ctrl.check_config(&load_cfg, tp.world);
    }
    use super::binding::Binding;
    let binding = Binding::preflight(ckpt, hash, tp.rank, tp.world, super::expert_cache::enabled(),
                                super::expert_cache::cache_s2_on());
    let members = ctrl.gather_broadcast(&Binding::message(&binding, tp.rank, false));
    let generation = Binding::agree(&members, tp.world).expect("DS41 checkpoint preflight");
    let want_vision = vis_on && tp.rank == vis_rank;
    let vis_meta = (vis_on && tp.rank == 0).then(|| super::vision::VisionMeta::load(&ckpt));
    if vis_on && tp.rank == 0 && vis_rank != 0 {
        eprintln!("[ds41-vision] offloading vision encoder to rank{vis_rank} (TP{} memory balance; override with DS41_VISION_RANK=0)", tp.world);
    }
    let cfg_dir = ckpt.to_path_buf();
    let (mut m, vision) = Model::load_then(ckpt, tp.rank, tp.world, usize::MAX, Some(hash), dev,
                                       move |t| want_vision.then(|| super::vision::Vision::load(t, &cfg_dir)));
    let tail_stride = if fixed_cut { m.tail_stride(chunk_idle) } else { None };
    let half = tail_stride.is_some() && stable;
    assert!(!strict || half, "DS41_STRICT_PREFIX requires stable native text prefill");
    let rules = rules.with_tail(tail_stride).with_half(half).with_strict(strict);
    eprintln!("[ds41-prefix] rank{} strict={strict}", tp.rank);
    if let Some(sub) = tail_stride {
        eprintln!("[ds41-stable-prefill] rank{} text tail stride={sub}", tp.rank);
    }
    if tp.world > 1 && super::ahead::gap().is_some() {
        if !ctrl.agree_advice(m.ahead.as_ref().map(|g| g.signature()), tp.world) {
            eprintln!("[ds41-ahead] ranks disagree on optional table, using native projection on all ranks");
            m.ahead = None;
        }
    }
    let kv_admit_extra = env_i64("DS41_KV_ADMIT_EXTRA", 2048).max(0);
    let kv_grow_tokens = env_i64("DS41_KV_GROW_TOKENS", 8192).max(granule);
    let admit_aging_ms = env_i64("DS41_ADMIT_AGING_MS", 2000).max(0) as f64;
    let restore_tick_ms = env_i64("DS41_RESTORE_TICK_MS", 5).max(1) as u64;
    let eos: Vec<i64> = std::env::var("DS41_EOS").unwrap_or_else(|_| "1".into()).split(',').map(|v| v.parse().unwrap()).collect();
    let mut bank = prompt_snapshot::Bank::new(&m, snapshots, n_stores);
    // Images need a complete, byte-checked canvas. Never bind a disk
    // restoration or a partially encoded canvas to a fresh image seal.
    let pictures = picture_request && snapshots != 0 && vis_on
        && pcache::min_tokens() >= 1024 && m.c.dim == 5120 && chunk_idle >= 1024;
    // warm-up stores: their own small KV (the pool is sized after the warm-up)
    let warm_cap = (chunk_idle as i64 + 1024 + granule - 1) / granule * granule;
    let mut stores: Vec<Store> = (0..n_stores).map(|_| Store { seq: m.new_seq(warm_cap), lease: None, history: vec![], lookup_idx: super::lookup::HistoryIndex::default(), busy: false, used: 0, segs: vec![], sealed: false, sealed_picture: None, picture_cut: None, relay: Vec::new() }).collect();
    // Pattern drafting is leader-only. Followers get the exact proposal
    // through the normal sdraft payload, including any confidence values.
    let stop_dec = if tp.rank == 0 { super::http::stop_hint::Table::open() } else { None };
    let patterns = if tp.rank == 0 && super::kern::batch_inv_on() {
        super::pattern::Patterns::open(ckpt, m.c.vocab)
    } else { None };
    let members = ctrl.gather_broadcast(&Binding::message(&binding, tp.rank, true));
    assert_eq!(Binding::agree(&members, tp.world).expect("DS41 checkpoint recheck"), generation);
    drop(binding);
    eprintln!("[ds41-input] rank{} generation={generation}", tp.rank);
    let mut pc = if pcache::requested() {
        let inputs = pcache::input_key(&generation, m.ahead.as_ref().map(|a| a.signature()),
            m.expert_cache.as_ref().and_then(|c| c.retention_digest));
        pc_open(tp.rank, tp.world, &mut ctrl, ckpt, hash, &inputs)
    } else { None };
    if tp.rank == 0 && pcache::requested() && pc.is_none() {
        eprintln!("[ds41-pcache] storage unavailable, keeping final-token prefill split");
    }
    let pc_min = pcache::min_tokens();
    let (al, rs) = crate::tp::graph::memory();
    eprintln!("[ds41-serve] rank{} loaded in {:.0}s; {n_stores} stores; prefill chunk {chunk}/{chunk_idle}; CUDA allocated {:.1} GiB, reserved {:.1} GiB",
              tp.rank, t0.elapsed().as_secs_f64(), al as f64 / (1u64 << 30) as f64, rs as f64 / (1u64 << 30) as f64);
    if tp.rank == 0 && m.expert_cache.is_some() && chunk_idle < 16384 {
        eprintln!("[ds41-serve] warning: TP2 expert cache active with prefill chunk_idle={chunk_idle} < 16384 (multiplies NVMe cold-expert reads; set DS41_PREFILL_CHUNK_IDLE=16384 for full prefill throughput)");
    }
    let spec = spec_on() && m.mtp.is_some();
    super::spec::agree_flags(tp.rank, dev);
    let (max_rows, clamped) = spec_rows_agree(tp.rank, dev);
    let copy_grid = spec && super::repeat::enabled() && super::repeat::rate_mode() == 3;
    let copy_limit = if copy_grid {
        let streams = if super::repeat::batch_on() {
            n_stores.min(spec_max_batch()).min(super::repeat::pack::STREAMS)
        } else { 1 };
        let each = super::lookup::lookup_fast_max().saturating_add(1).min(m.c.window as usize);
        max_rows.min(inv_rows()).min(each.saturating_mul(streams)).min(32)
    } else { 0 };
    let warm_copy = copy_grid && inv_rows() >= 64 && max_rows >= 64
        && std::env::var("DS41_LOOKUP_WARM").as_deref() == Ok("1");
    if tp.rank == 0 && super::kern::batch_inv_on() {
        if let Some(r) = clamped { eprintln!("[ds41-serve] warning: DS41_SPEC_MAX_ROWS={r} clamped to {} (DS41_BATCH_INVARIANT=1 covers calls of up to {} rows)", inv_rows(), inv_rows()); }
        eprintln!("[ds41-serve] batch invariance on: row limit {}, wide split attention {}, draft rows capped at {max_rows} per call",
                  inv_rows(), super::kern::inv_attn_split_on());
    }
    // Compare the effective post-load configuration on all ranks: fail fast before warm-up/ready if any TP rank disagrees
    // on control, speculative planning, or lookup knobs.
    if tp.world > 1 {
        let (sc_b, sc_s, sc_r) = spec_cost();
        let (c0, c1) = (spec_calib(0.0), spec_calib(1.0));
        let bias_bits: Vec<u32> = chain2_conf_bias().iter().map(|v| v.to_bits()).collect();
        let my_cfg = json!({
            "ctrl_local": ctrl_local_on(),
            "ctrl_check": ctrl_check_on(),
            "spec": spec,
            "spec_tree": super::tree::spec_tree_on(),
            "tree_joint": super::tree::joint::enabled(),
            "margin": super::tree::margin::mode(),
            "sample_margin": super::tree::sample::mode(),
            "draft_scale_bits": super::spec::draft_tscale().to_bits(),
            "batch_value": [super::tree::batch_value::mode(), super::tree::batch_value::sample_mode()],
            "tree_max_p1": super::tree::tree_max_p1().to_bits(),
            "markov_fin": std::env::var("DS41_MARKOV_FIN").ok(),
            "tree_max_batch": super::tree::tree_max_batch(),
            "tree_scale_bits": super::tree::tree_scale().to_bits(),
            "tree_max_nodes": super::tree::tree_max_nodes(),
            "alt1_chain": super::tree::alt1_chain_on(),
            "markov_fused": super::kern::markov_fused_on(),
            "warm_graphs_env": std::env::var("DS41_WARM_GRAPHS").ok(),
            "warm_defer_env": std::env::var("DS41_WARM_DEFER").ok(),
            "dspark_chain2": dspark_chain2_on(),
            "chain2_min_p_bits": chain2_min_p().to_bits(),
            "chain2_max_d": chain2_max_d(),
            "chain2_max_batch": chain2_max_batch(),
            "chain2_conf_bias_bits": bias_bits,
            "spec_max_batch": spec_max_batch(),
            "spec_max_rows": max_rows,
            "inv_rows": inv_rows(),
            "spec_cost_bits": [sc_b.to_bits(), sc_s.to_bits(), sc_r.to_bits()],
            "spec_calib_bits": [[c0.0.to_bits(), c0.1.to_bits()], [c1.0.to_bits(), c1.1.to_bits()]],
            "spec_row_step_ms_bits": spec_row_step_ms().to_bits(),
            "spec_min_p_env": std::env::var("DS41_SPEC_MIN_P").ok(),
            "spec_d_env": std::env::var("DS41_SPEC_D").ok(),
            "prompt_lookup": super::lookup::prompt_lookup_on(),
            "global_lookup": super::lookup::global_lookup_on(),
            "lookup_fastpath": super::lookup::fastpath_on(),
            "lookup_window": super::lookup::lookup_window(),
            "lookup_max": super::lookup::lookup_max(),
            "lookup_override_p_bits": super::lookup::override_p().to_bits(),
            "spec_rs": super::spec::rs_on(),
            "spec_stats": super::spec::stats_on(),
            "spec_ranks": super::spec::ranks_on(),
            "verify_split": verify_split_on(),
        });
        let mut my_cfg = my_cfg;
        my_cfg["text_tail_stride"] = json!(tail_stride);
        my_cfg["text_tail_half"] = json!(half);
        my_cfg["text_encoder_checkpoint"] = json!(rules.for_request(true).endpoint());
        let coarse = use_coarse_verify(&m);
        if let Some(m) = my_cfg.as_object_mut() {
            // These options affect tree shapes, commit protocol or the
            // number of collectives. Fail before any rank enters warmup.
            m.insert("warm_copy".into(), json!(warm_copy));
            m.insert("copy_limit".into(), json!(copy_limit));
            m.insert("batch_copy".into(), json!(super::repeat::batch_on()));
            m.insert("keyed_copy".into(), json!(super::lookup::keyed::mode()));
            m.insert("lookup_group".into(), json!(super::lookup::group::mode()));
            m.insert("lookup_fast_max".into(), json!(super::lookup::lookup_fast_max()));
            m.insert("verify_head".into(), json!(coarse));
            m.insert("verify_head_check".into(), json!(coarse && super::kern::verify_head_check()));
            m.insert("verify_head_local".into(), json!(coarse && super::kern::verify_head_local()));
            m.insert("pf_slice".into(), json!(super::model::pf_slice()));
            m.insert("pf_pipe_opt".into(), json!(super::model::pf_pipe_opt()));
            m.insert("pf_idx_async".into(), json!(super::model::pf_idx_async_on()));
            m.insert("pf_woa_mx".into(), json!(super::model::pf_woa_mx()));
            m.insert("pf_hc_s8".into(), json!(super::model::pf_hc_s8()));
            m.insert("pf_hc_fuse".into(), json!(super::model::pf_hc_fuse()));
            m.insert("inv_attn_split".into(), json!(super::kern::inv_attn_split_on()));
            m.insert("pf_attn_stg".into(), json!(super::kern::pf_attn_stg_enabled()));
            m.insert("pf_attn_hwdq".into(), json!(super::kern::pf_attn_hwdq_enabled()));
            m.insert("pf_sh_q8".into(), json!(super::model::pf_sh_q8()));
            m.insert("spec_cost_b1_bits".into(), json!(spec_cost_b1().map(|(a, b, c)| [a.to_bits(), b.to_bits(), c.to_bits()])));
            m.insert("spec_cost_steps_bits".into(), json!(spec_cost_steps().iter().map(|&(th, ms)| (th, ms.to_bits())).collect::<Vec<_>>()));
            m.insert("spec_alpha_bits".into(), json!(super::tree::spec_alpha().to_bits()));
        }
        ctrl.check_config(&my_cfg, tp.world);
    }
    if spec { super::lookup::prepare_global(); }
    // memory budget (ds41/mem.rs): cap, warm up within it, then occupy the rest of the budget; every rank runs the
    // same steps. First the row graphs serving uses (DS41_WARM_GRAPHS, default on; captured now instead of in the first
    // requests): one store with 1..8 rows (prompt tails, verify), B stores with the same 1..drafts+1 rows each (batched
    // decode, uniform verify), and the draft graph of every batch size. Captures empty the allocator's cache, so the
    // largest eager piece, a full prefill chunk, runs last: its peak stays cached as the eager working set.
    super::mem::set_cap(tp.rank);
    let mut deferred: Vec<Warm> = Vec::new();
    let deferred_graphs: usize;
    let warm_widths: WarmWidths;
    {
        let tw = Instant::now();
        let priming = super::expert_cache::priming();
        super::mem::warming(true);
        let ids: Vec<i64> = (0..chunk_idle as i64).map(|i| 1000 + (i * 7919) % 100000).collect();
        for s in 0..n_stores { let _ = step(&m, &mut stores, s, &ids[..64.min(ids.len())], true, true, &[], None, false); }
        // the vision encoder at its largest image (rank 0; no collectives): kernels chosen, its working set cached
        if let Some(v) = &vision { let _ = v.span(&Tensor::zeros([1, 1302, 1302, 3], (Kind::Uint8, dev))); }
        let warm_graphs = std::env::var("DS41_WARM_GRAPHS").map_or(true, |v| v != "0");
        // DS41_WARM_DEFER (default on; 0: all now): only the single-store shapes now, the batched ones (B >= 2) when the
        // engine is first idle after it is ready (their graph memory is set aside when the KV pool is sized below)
        let defer = warm_graphs && std::env::var("DS41_WARM_DEFER").map_or(true, |v| v != "0");
        let mut nd = 0;
        // row graphs by total rows: 1..8 (one store: prompt tails, verify) and with speculation up to (drafts + 1) per
        // store for every batch size; the draft graph of every batch size
        let plan_b = |b: usize, nd: usize| -> Vec<Warm> {
            let spec_b = spec && b <= spec_max_batch();
            let mut v = Vec::new();
            if spec_b { v.push(Warm::Draft(b)); }
            v.push(Warm::Rows(vec![1; b]));
            if !warm_graphs { return v; }
            if b == 1 {
                let top = if spec_b && dspark_chain2_on() { (chain2_max_d() + 1).max(8) } else { 8 };
                if spec_b && dspark_chain2_on() { v.push(Warm::Chain2(1)); }
                for k in 2..=top { v.push(Warm::Rows(vec![k])); }
            } else if spec_b {
                if dspark_chain2_on() && b >= 2 && b <= chain2_max_batch() { v.push(Warm::Chain2(b)); }
                // totals b + 1 ..= b (nd + 1), at most max_rows: spread extra rows over the stores.
                // Above 32 rows (DS41_INV_ROWS=64), pre-warm only the widest batch (b >= 8, even totals like 34..48)
                // to save ~2 GiB of graph memory while keeping c8's hot 33..48-row paths pre-captured.
                let hi = (b * nd).min(max_rows.saturating_sub(b));
                for extra in 1..=hi {
                    let tot = b + extra;
                    if tot > 32 && (b < 8 || (tot & 1) == 1) { continue; }
                    v.push(Warm::Rows((0..b).map(|i| 1 + extra / b + usize::from(i < extra % b)).collect()));
                }
            }
            v
        };
        let mut planned = HashSet::new();
        for b in (1..=n_stores).rev() {
            if !warm_graphs && b < n_stores { break; }
            if defer && b > 1 { continue; }
            let spec_b = spec && b <= spec_max_batch();
            if spec_b { nd = nd.max(warm_run(&m, &mut stores, &Warm::Draft(b), spec)); }
            for w in plan_b(b, nd) {
                match &w {
                    Warm::Draft(_) => continue,
                    Warm::Rows(l) => { planned.insert(l.iter().sum::<usize>()); }
                    Warm::Chain2(_) => (),
                }
                warm_run(&m, &mut stores, &w, spec);
            }
        }
        if defer {
            deferred = (2..=n_stores).rev().flat_map(|b| plan_b(b, nd)).collect();
            for w in &deferred {
                if let Warm::Rows(l) = w { planned.insert(l.iter().sum::<usize>()); }
            }
        }
        // Ordinary MTP tops out at 24 rows on a four-store TP2. Copy
        // planning can also return any total from 25 through 32.
        if warm_graphs {
            for n in missing_copy_totals(&planned, copy_limit, warm_copy) {
                planned.insert(n);
                let w = Warm::Rows(vec![n]);
                if defer { deferred.push(w); } else { warm_run(&m, &mut stores, &w, spec); }
            }
        }
        warm_widths = WarmWidths::new(&planned, spec && warm_graphs && super::model::graph_on()
            && super::spec_tail::enabled() && super::kern::inv_attn_split_on() && inv_rows() >= 64);
        ctrl.check_config(&json!({"verify_warm_widths": warm_widths.0}), tp.world);
        // Initial one-store graphs can be deferred chains, which do not
        // cover an ordinary batch with the same total. Local cache state
        // affects this rank's reservation only, never the warm-up calls.
        deferred_graphs = warm_reserve(&deferred, m.warm_row_totals(), |b| other_draft_temp(b).is_some());
        // Use the same explicit IO path as requests on every rank. This
        // avoids faulting random warm-up rows into both checkpoint maps.
        if ids.len() >= 256 && std::env::var("DS41_WARM_DIRECT").as_deref() == Ok("1") && super::engram::io::explicit() {
            m.engram_prefetch(&[], &ids);
        }
        let _ = step(&m, &mut stores, 0, &ids, true, true, &[], None, false);
        for st in stores.iter_mut() { st.seq = m.new_seq_fixed(); st.history.clear(); }
        crate::rtorch::Cuda::synchronize(0);
        super::mem::warming(false);
        drop(priming);
        eprintln!("[ds41-serve] rank{} warm-up in {:.1}s", tp.rank, tw.elapsed().as_secs_f64());
    }
    // loading and the warm-up are done: drop the file pages of the original checkpoint (m.tables maps all its files; rank 0
    // read the vision encoder from them) except the engram tables, which decode reads through the mapping, and return
    // glibc's free pages (GLM53_RELEASE_FILE_CACHE / GLM53_HOST_TRIM, start-ds41.sh turns both on; a later read faults the
    // pages back). The shard directory `ckpt` went to the GPU with O_DIRECT reads and is not mapped.
    let engram: Vec<String> = m.c.engram_layers.iter().flat_map(|l| ["weight", "scale"].map(|x| format!("layers.{l}.engram.embed.{x}"))).collect();
    crate::host_memory::release_files(&m.tables.files_without(&engram));
    crate::host_memory::finish_loading("ds41-warm-up");
    // KV pool: the memory the allocator does not need after the warm-up (the smallest over the ranks, so every rank
    // carves the same leases), less the VMM chunk rounding of every store's arrays; the allocator's cap drops by it
    let arrs = m.kv_arrays();
    let per = crate::kv_pool::KvPool::arr_bytes_per_granule(&arrs, granule);
    let chunk_min: u64 = 2 << 20;
    let slack = (arrs.len() * n_stores) as i64 * chunk_min as i64 * 2;
    // (the deferred warm-up's graphs: their memory stays under the cap, outside the pool)
    let wgb = warm_graph_bytes();
    let spare = (super::mem::spare() - deferred_graphs as i64 * wgb).max(0);
    if !deferred.is_empty() {
        eprintln!("[ds41-serve] rank{} deferred warm-up: {} items, {deferred_graphs} graphs, {:.2} GiB set aside", tp.rank, deferred.len(),
                  (deferred_graphs as i64 * wgb) as f64 / (1u64 << 30) as f64);
    }
    let mine = ((spare - slack).max(0) / per) as f32;
    let units = {
        let t = Tensor::zeros([tp.world as i64], (Kind::Float, dev));
        let _ = t.get(tp.rank as i64).fill_(mine as f64);
        crate::tp::allreduce(&t);
        Vec::<f32>::try_from(t.to_device(Device::Cpu)).unwrap()
    };
    // DS41_KV_TOKENS (1.1M): the pool's size; the rest of the spare memory stays free for the OS and the host side
    // (the allocator's working set grows into its headroom during long prefills)
    let want = (env_i64("DS41_KV_TOKENS", 1_100_000) + granule - 1) / granule;
    let rows = units.iter().fold(f32::MAX, |a, &b| a.min(b)).min(want as f32) as i64 * granule;
    assert!(rows >= granule * n_stores as i64, "KV pool: {rows} tokens on the smallest rank ({units:?} granules of {granule}), below one granule per store");
    let pool = crate::kv_pool::KvPool::with_arrays(dev, &arrs, rows, granule, n_stores, true, chunk_min);
    // the allocator keeps what it needs (in use + the warm-up's eager working set + headroom); the pool takes its share
    // of the spare memory and the rest stays free for the OS
    super::mem::lower_cap(tp.rank, spare.max(pool.vmm_bytes()));
    crate::kv_pool::KvPool::install(pool.clone());
    for s in 0..n_stores {
        stores[s].lease = Some(pool.alloc(granule).expect("KV pool: a granule per store"));
        assert!(kv_set(&m, &mut stores, s, granule));
    }
    let max_pos = 1i64 << 20;
    let cap = env_i64("DS41_SERVE_CAP", i64::MAX).min(rows).min(max_pos);
    eprintln!("[ds41-serve] rank{} KV pool {rows} tokens ({:.2} GiB, {} B per {granule} tokens; ranks {units:?} granules), max context {cap}",
              tp.rank, pool.vmm_bytes() as f64 / (1u64 << 30) as f64, per);
    super::mem::no_ballast();
    super::mem::report(tp.rank);
    // Validate and fault in the optional read-only exponent index at
    // startup. It is shared with the explicit IO and distributed paths.
    if std::env::var_os("DS41_ENGRAM_SCALES").is_some_and(|v| !v.is_empty()) && m.hash.is_some() {
        for &l in &m.c.engram_layers { let _ = super::engram::io::table(&m.tables, l); }
    }
    if super::engram_dist::enabled() {
        if let Some(hs) = &m.hash {
            // Guarantee >= DS41_ENGRAM_FREE_FLOOR_GB (default 7.2 GiB) free RAM per node even after deferred CUDA
            // graph captures, 128K prefill peak (~3.7 GiB transient scratch + host anon), and OS page cache settle.
            // Note: `pool.vmm_bytes()` is ALREADY eagerly created & pinned via `cuMemCreate(PINNED)` before
            // `avail_now` is sampled, so do NOT subtract it twice.
            let avail_now = super::mem::mem_available_bytes();
            let future_commit = 3800i64 << 20;
            let floor_bytes = (super::engram_dist::free_floor_gb() * (1u64 << 30) as f64) as i64;
            let safe_budget = (avail_now - future_commit - floor_bytes).max(0) as usize;
            let req_mb = env_i64("DS41_ENGRAM_CACHE_MB", 0);
            let budget_bytes = if req_mb > 0 {
                let req = (req_mb as usize) << 20;
                if std::env::var("DS41_ENGRAM_CACHE_FORCE").is_ok_and(|v| v == "1") { req } else { req.min(safe_budget) }
            } else {
                safe_budget
            };
            // Even a rank without cache budget must join the endpoint
            // exchange. Never publish a listener it cannot serve.
            let host = super::engram_dist::can_host(hs.head_dim, &m.c.engram_layers, budget_bytes);
            let (listener, port) = if host && tp.world > 1 {
                super::engram_dist::bind_listener().map(|(l, p)| (Some(l), p)).unwrap_or((None, 0))
            } else {
                (None, 0)
            };
            let my_ep = json!({ "port": port, "ips": super::engram_dist::local_ipv4s() });
            let all_ep = ctrl.gather_broadcast(&my_ep);
            let peer_endpoints: Vec<(u16, Vec<String>)> = all_ep.iter().map(|v| {
                let pt = v["port"].as_u64().unwrap_or(0) as u16;
                let ips = v["ips"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
                (pt, ips)
            }).collect();
            let _ = super::engram_dist::init(
                tp.rank,
                tp.world,
                &m.tables,
                &m.c.engram_layers,
                hs.head_dim,
                budget_bytes,
                listener,
                &peer_endpoints,
            );
            if tp.world > 1 {
                let sync = Tensor::ones([1], (Kind::Float, dev));
                crate::tp::allreduce(&sync);
            }
        }
    }
    super::mem::watch(tp.rank);
    if tp.rank != 0 {
        let mut pending: Option<SpecPending> = None;
        let mut round_ts: (Vec<f32>, Vec<u64>) = (Vec::new(), Vec::new());   // this round's temperatures / seeds (sdraft)
        let mut wstores: Vec<Store> = Vec::new();
        let mut remote_vis: HashMap<(u64, usize, usize), vision_reuse::Pending> = HashMap::new();
        let mut vis_rx = vision_reuse::Receiver::default();
        let mut f_restore: Option<(usize, u64, pcache_core::Loading, Vec<i64>, Instant)> = None;
        // DS41_CTRL_STATS=1: per op, host time blocked in ctrl.recv and spent handling it; printed every 300 speculative
        // rounds (only waits right after an sdraft/sverify/scommit count, i.e. inside a decode loop)
        let cstats = std::env::var("DS41_CTRL_STATS").is_ok_and(|v| v == "1");
        let mut cs: std::collections::BTreeMap<String, (usize, f64, f64)> = Default::default();
        let mut prev_op = String::new();
        loop {
            let t_wait = Instant::now();
            let v = wait_for_input(|| ctrl.recv());
            let (waited, t_op) = (t_wait.elapsed().as_secs_f64() * 1e3, Instant::now());
            let op = v["op"].as_str().unwrap_or("").to_string();
            match v["op"].as_str() {
                Some("warm") => {
                    let k = v["k"].as_u64().unwrap() as usize;
                    if wstores.is_empty() { wstores = warm_stores(&m, n_stores); }
                    super::mem::deferred_capture(tp.world, || { warm_run(&m, &mut wstores, &deferred[k], spec); });
                    if k + 1 == deferred.len() { wstores.clear(); }
                }
                Some("vis_seg") => {
                    let uid = v["req"].as_u64().unwrap();
                    let ii = v["ii"].as_u64().unwrap() as usize;
                    let si = v["si"].as_u64().unwrap() as usize;
                    let nbytes = v["bytes"].as_u64().unwrap() as usize;
                    let buf = ctrl.recv_raw(nbytes);
                    let enc = vision.as_ref().expect("remote vision encoder missing");
                    let pending = vis_rx.receive(reuse, enc, &v, &buf);
                    assert!(remote_vis.insert((uid, ii, si), pending).is_none());
                }
                Some("vis_clear") => {
                    let uid = v["req"].as_u64().unwrap();
                    for (&(u, _, _), (_, gate)) in remote_vis.iter_mut() {
                        if u == uid {
                            if let Some(g) = gate.take() { g.sync(); }
                        }
                    }
                    remote_vis.retain(|&(u, _, _), _| u != uid);
                }
                Some("fwd") => {
                    let ids = control_ids.recv(&mut ctrl, &v);
                    let (st, reset) = (v["store"].as_u64().unwrap() as usize, v["reset"].as_bool().unwrap_or(false));
                    if reset { pc_fence(&mut pc, &mut stores, st); }
                    let ck: Vec<i64> = v["ck"].as_array().map(|a| a.iter().filter_map(|x| x.as_i64()).collect()).unwrap_or_default();
                    let vis = if tp.rank == vis_rank && vis_rank != 0 {
                        if let (Some(uid), Some(slices)) = (v["vis_req"].as_u64(), v["vis_slices"].as_array()) {
                            let mut pieces: Vec<(usize, Tensor)> = Vec::with_capacity(slices.len());
                            for sl in slices {
                                let a = sl.as_array().unwrap();
                                let (ii, si, slo, slen, off) = (a[0].as_u64().unwrap() as usize, a[1].as_u64().unwrap() as usize,
                                    a[2].as_i64().unwrap(), a[3].as_i64().unwrap(), a[4].as_u64().unwrap() as usize);
                                let (span, gate) = remote_vis.get_mut(&(uid, ii, si)).expect("remote_vis segment missing");
                                if let Some(g) = gate.take() {
                                    g.wait_main();
                                    unsafe { spark_tensor_record_current_stream(span.as_ptr() as *const std::ffi::c_void); }
                                }
                                pieces.push((off, span.narrow(0, slo, slen)));
                            }
                            if let Some(drops) = v["vis_drop"].as_array() {
                                for dr in drops {
                                    let a = dr.as_array().unwrap();
                                    if let Some((_, Some(g))) = remote_vis.remove(&(uid, a[0].as_u64().unwrap() as usize, a[1].as_u64().unwrap() as usize)) {
                                        g.sync();
                                    }
                                }
                            }
                            if pieces.is_empty() {
                                None
                            } else {
                                pieces.sort_by_key(|p| p.0);
                                let mut offs = Vec::new();
                                let mut rows = Vec::new();
                                for (off, r) in pieces {
                                    let k = r.size()[0] as usize;
                                    offs.extend((0..k).map(|j| (off + j) as i64));
                                    rows.push(r);
                                }
                                Some((offs, Tensor::cat(&rows, 0).to_kind(Kind::Float)))
                            }
                        } else { None }
                    } else { None };
                    if let Some(b) = &m.bridge { b.arm(if v["bridge"].as_bool().unwrap_or(false) { ids.len() } else { 0 }); }
                    let _ = step(&m, &mut stores, st, &ids, reset, v["last"].as_bool().unwrap_or(true), &ck, vis, v["resume"].as_bool().unwrap_or(false));
                    if let Some(b) = &m.bridge { b.arm(0); }
                    let request = rules.for_request(v["encoder"].as_bool().unwrap_or(false));
                    pc_save_caps(request, v["image_end"].as_i64(), &m, &mut pc, &mut stores, st);
                }
                Some("dec") => {
                    let sidx: Vec<usize> = v["stores"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
                    let ids: Vec<i64> = v["ids"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
                    let _ = step_batch(&m, &mut stores, &sidx, &ids);
                }
                Some("pf") => {
                    let ids = |k: &str| -> Vec<i64> { v[k].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect() };
                    let next = control_ids.recv(&mut ctrl, &v);
                    m.engram_prefetch_step(&ids("prev"), &next, v["resume"].as_bool().unwrap_or(false));
                }
                Some("sdraft") => {
                    let sidx: Vec<usize> = v["stores"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
                    let toks: Vec<i64> = v["toks"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
                    let temps: Vec<f32> = v["temps"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
                    let seeds: Vec<u64> = v["seeds"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
                    assert!(!sidx.is_empty(), "sdraft empty batch");
                    assert_eq!(toks.len(), sidx.len(), "sdraft toks batch mismatch");
                    assert_eq!(temps.len(), sidx.len(), "sdraft temps batch mismatch");
                    assert_eq!(seeds.len(), sidx.len(), "sdraft seeds batch mismatch");
                    for &tok in &toks {
                        assert!(tok >= 0 && tok < m.c.vocab, "sdraft tok out of range: {tok}");
                    }
                    for &tp_v in &temps {
                        assert!(tp_v.is_finite() && tp_v >= 0.0, "sdraft invalid temp: {tp_v}");
                    }
                    let fastpath: Option<(Vec<Vec<i64>>, Vec<Vec<f32>>)> = match v.get("fastpath") {
                        None | Some(Value::Null) => None,
                        Some(fp) => {
                            let d_arr = fp.get("d").and_then(|x| x.as_array()).expect("sdraft fastpath.d array");
                            let c_arr = fp.get("c").and_then(|x| x.as_array()).expect("sdraft fastpath.c array");
                            assert_eq!(d_arr.len(), sidx.len(), "sdraft fastpath.d batch mismatch");
                            assert_eq!(c_arr.len(), sidx.len(), "sdraft fastpath.c batch mismatch");
                            let d: Vec<Vec<i64>> = d_arr.iter().map(|a| {
                                a.as_array().expect("sdraft fastpath.d row").iter().map(|x| {
                                    let tok = x.as_i64().expect("sdraft fastpath.d tok");
                                    assert!(tok >= 0 && tok < m.c.vocab, "sdraft fastpath tok out of range: {tok}");
                                    tok
                                }).collect()
                            }).collect();
                            let c: Vec<Vec<f32>> = c_arr.iter().map(|a| {
                                a.as_array().expect("sdraft fastpath.c row").iter().map(|x| {
                                    let cf = x.as_f64().expect("sdraft fastpath.c conf") as f32;
                                    assert!(cf.is_finite(), "sdraft fastpath non-finite conf");
                                    cf
                                }).collect()
                            }).collect();
                            for b in 0..sidx.len() {
                                assert!(!d[b].is_empty() && d[b].len() == c[b].len(), "sdraft fastpath row {b} invalid len");
                            }
                            Some((d, c))
                        }
                    };
                    let is_fastpath = fastpath.is_some();
                    let cost_override: Option<(f64, f64, f64)> = v.get("cost").and_then(|c| c.as_array()).and_then(|a| {
                        (a.len() == 3).then(|| Some((a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?))).flatten()
                    });
                    let limit = v.get("draft_limit").map(|x| x.as_u64().expect("draft_limit") as usize);
                    let (mut drafts, mut confs, mut branches) = spec_draft_branches(&m, &mut stores, &sidx, &toks, &temps, &seeds, fastpath, limit, None);
                    if let Some(rooms) = v["rooms"].as_array() {
                        // DS41_CTRL_LOCAL: the rest of the round here, as rank 0 does it
                        let rooms: Vec<usize> = rooms.iter().map(|x| x.as_u64().unwrap() as usize).collect();
                        let stops: Vec<Vec<i64>> = v["stops"].as_array().unwrap().iter().map(|r| r.as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect()).collect();
                        assert_eq!(rooms.len(), sidx.len(), "sdraft rooms batch mismatch");
                        assert_eq!(stops.len(), sidx.len(), "sdraft stops batch mismatch");
                        let mut trees = plan_verify_trees(&mut stores, &sidx, &toks, &mut drafts, &mut confs, &mut branches, &rooms, &temps, m.c.vocab, m.c.window as usize, is_fastpath, cost_override, v["sized_copy"].as_bool().unwrap_or(false));
                        if let Some(offers) = v.get("offers") {
                            let ids: Vec<Vec<i64>> = serde_json::from_value(offers.clone()).expect("sdraft offers");
                            super::repeat::blend(&mut trees, &ids, &rooms, &temps, m.c.vocab,
                                                 inv_rows().min(spec_max_rows()), m.c.window as usize);
                        }
                        if can_trim_terminal(&trees) {
                            for (t, s) in trees.iter_mut().zip(&stops) {
                                super::spec_tail::trim(t, s, &[]);
                            }
                        }
                        warm_widths.fit(&mut trees, stores[sidx[0]].seq.pos as usize);
                        if ctrl_check_on() {
                            let w = ctrl.recv();
                            let theirs: Vec<Vec<i64>> = w["rows"].as_array().unwrap().iter().map(|r| r.as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect()).collect();
                            let mine: Vec<Vec<i64>> = trees.iter().map(|t| t.ids.clone()).collect();
                            assert_eq!(mine, theirs, "DS41_CTRL_CHECK: rank {} chose other verify rows", tp.rank);
                        }
                        let (lg, sp) = spec_verify_trees(&m, &mut stores, &sidx, &trees);
                        if verify_need_full() { let _ = m.logits_full(&lg); }
                        let nr: Vec<usize> = trees.iter().map(|t| t.len()).collect();
                        let ys = verify_tokens(&m, &lg, &sp, &nr, &temps, &seeds);
                        let paths: Vec<Vec<usize>> = (0..sidx.len()).map(|b| {
                            super::tree::accept_tree_path(&trees[b], &ys[sp.offs[b] as usize..], &stops[b]).0
                        }).collect();
                        if ctrl_check_on() {
                            let w = ctrl.recv();
                            let theirs: Vec<i64> = w["keep"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
                            let mine: Vec<i64> = paths.iter().map(|p| p.len() as i64).collect();
                            assert_eq!(mine, theirs, "DS41_CTRL_CHECK: rank {} accepted other counts", tp.rank);
                        }
                        spec_commit_paths(&m, &mut stores, sp, &paths);
                    }
                    round_ts = (temps, seeds);
                }
                Some("sverify") => {
                    let sidx: Vec<usize> = v["stores"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
                    let rows: Vec<Vec<i64>> = v["rows"].as_array().unwrap().iter().map(|r| r.as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect()).collect();
                    let trees: Vec<super::tree::VerifyTree> = if let (Some(ps), Some(ds)) = (v["parents"].as_array(), v["depths"].as_array()) {
                        rows.into_iter().zip(ps).zip(ds).map(|((ids, p), d)| super::tree::VerifyTree {
                            ids,
                            parents: p.as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect(),
                            depths: d.as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect(),
                        }).collect()
                    } else {
                        rows.into_iter().map(super::tree::VerifyTree::chain).collect()
                    };
                    let (lg, sp) = spec_verify_trees(&m, &mut stores, &sidx, &trees);
                    // the same collectives as rank 0 after its verify
                    if verify_need_full() { let _ = m.logits_full(&lg); }
                    if verify_split_on() { let _ = verify_tokens(&m, &lg, &sp, &trees.iter().map(|t| t.len()).collect::<Vec<_>>(), &round_ts.0, &round_ts.1); }
                    pending = Some(sp);
                }
                Some("scommit") => {
                    if let Some(ps) = v["paths"].as_array() {
                        let paths: Vec<Vec<usize>> = ps.iter().map(|p| p.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()).collect();
                        spec_commit_paths(&m, &mut stores, pending.take().expect("scommit without sverify"), &paths);
                    } else {
                        let keep: Vec<i64> = v["keep"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
                        spec_commit(&m, &mut stores, pending.take().expect("scommit without sverify"), &keep);
                    }
                }
                Some("restore_begin") => {
                    let sidx = v["store"].as_u64().unwrap() as usize;
                    let id = v["id"].as_u64().unwrap();
                    let ids = control_ids.recv(&mut ctrl, &v).into_owned();
                    let t0 = Instant::now();
                    let ld = pc_restore_begin(&m, &mut pc, &mut stores, sidx, id);
                    f_restore = Some((sidx, id, ld, ids, t0));
                }
                Some("restore_tick") => {
                    if let Some(p) = pc.as_mut() { p.poll(); }
                    let local_ready = f_restore.as_ref().map_or(true, |r| r.2.ready());
                    let _ = ctrl.agree_lead(local_ready);
                }
                Some("restore_finish") => {
                    let sidx = v["store"].as_u64().unwrap() as usize;
                    let Some((st, id, ld, ids, t0)) = f_restore.take() else { panic!("restore_finish without begin") };
                    assert_eq!(st, sidx, "restore_finish store");
                    let _ = pc_restore_finish(&m, &mut pc, &mut stores, st, ld, id, &ids, t0);
                }
                Some("prefix_writable") => {
                    let to = v["store"].as_u64().unwrap();
                    let evict = v["evict"].as_array().unwrap();
                    let ok = pc.as_ref().is_none_or(|p| !p.writing(to)
                        && evict.iter().all(|i| !p.writing(i.as_u64().unwrap())));
                    let _ = pcache_core::agree(ok, m.dev);
                }
                Some("handoff") => {
                    let ids = control_ids.recv(&mut ctrl, &v);
                    let field = |k: &str| v[k].as_u64().unwrap() as usize;
                    let id = if v["image"].as_bool() == Some(true) { None } else { Some(v["id"].as_u64().unwrap()) };
                    let _ = handoff::install(&m, &mut pc, &mut stores, field("from"), field("store"), id, &ids);
                }
                Some("resume_prompt") => {
                    let ids = control_ids.recv(&mut ctrl, &v);
                    let st = v["store"].as_u64().unwrap() as usize;
                    let from = v["from"].as_u64().expect("prompt source") as usize;
                    let _ = bank.resume(&m, &mut pc, &mut stores, from, st, &ids, v["image"].as_bool() == Some(true));
                }
                Some("fork_prompt") => {
                    let field = |k: &str| v[k].as_u64().unwrap() as usize;
                    bank.fork(&m, &mut pc, &mut stores, field("from"), field("store"), field("n"));
                }
                Some("snapshot") | Some("rewind") => {
                    let st = v["store"].as_u64().unwrap() as usize;
                    let n = v["n"].as_u64().unwrap() as usize;
                    if v["op"] == "snapshot" {
                        let slot = v["slot"].as_u64().expect("snapshot slot") as usize;
                        bank.save(&m, &mut stores, st, n, slot, None, v["encoder"].as_bool().unwrap_or(false));
                    } else { bank.rewind(&m, &mut pc, &mut stores, st, n); }
                }
                Some("prefill_copy") => prefill_share::apply(&m, &mut pc, &mut stores, &v, share),
                Some("restore_copy") => prefill_share::apply(&m, &mut pc, &mut stores, &v, restore_mode),
                Some("save") => pc_save(&m, &mut pc, &mut stores, v["store"].as_u64().unwrap() as usize,
                    rules.for_request(v["encoder"].as_bool().unwrap_or(false)).endpoint()),
                Some("kv") => assert!(kv_set(&m, &mut stores, v["store"].as_u64().unwrap() as usize, v["cap"].as_i64().unwrap()), "KV pool: follower grow failed"),
                Some("evict") => kv_evict(&m, &mut pc, &mut stores, v["store"].as_u64().unwrap() as usize),
                Some("quit") => { if let Some(p) = pc.as_mut() { p.shutdown(10); } return }
                _ => panic!("ctrl: {v}"),
            }
            if cstats && matches!(prev_op.as_str(), "sdraft" | "sverify" | "scommit") {
                let e = cs.entry(op.clone()).or_default();
                e.0 += 1; e.1 += waited; e.2 += t_op.elapsed().as_secs_f64() * 1e3;
                let rounds = e.0;
                if op == "sdraft" && rounds % 300 == 0 {
                    let n = rounds as f64;
                    eprintln!("[ds41-ctrl] rank {} per round over {} rounds (ms, blocked in recv / handling): {}", tp.rank, rounds,
                        cs.iter().map(|(k, x)| format!("{k} {:.3}/{:.3} (x{:.2})", x.1 / n, x.2 / n, x.0 as f64 / n)).collect::<Vec<_>>().join(", "));
                    cs.clear();
                }
            }
            prev_op = op;
            if let Some(p) = pc.as_mut() { p.poll(); }
        }
    }
    let _ = std::fs::remove_file(socket);
    let listener = UnixListener::bind(socket).expect("bind socket");
    eprintln!("[ds41-serve] ready on {} (max context {cap})", socket.display());
    // clients: replies go back to the connection each request came from (crate::serve_conns, M10)
    let (conns, rx) = crate::serve_conns::listen(listener);
    let mut queue: VecDeque<(Value, Vec<i64>, usize, Vec<i64>, f32, u64, Instant, Option<crate::mm_canvas::MmState>, u64, Option<Box<super::http::stop_hint::Cursor>>)> = VecDeque::new();
    let mut active: Vec<Active> = Vec::new();
    let mut tick = 0u64;
    let mut vis_uid = 0u64;
    let mut vis_tx = vision_reuse::Sender::new(if m.c.dim <= 5120 { reuse } else { 0 });
    let mut turn = 0usize;
    #[allow(clippy::too_many_arguments)]
    let run = |ctrl: &mut Ctrl, pipe: &mut control_ids::Pipe, serial: u64, at: usize, pc: &mut Option<pcache_core::Cache>, stores: &mut Vec<Store>, s: usize, ids: &[i64], reset: bool, last: bool, ck: &[i64],
               vis: Option<(Vec<i64>, Tensor)>, remote_vis_meta: Option<(u64, Vec<[u64; 5]>, Vec<[u64; 2]>)>, bridge: bool, resume: bool, request: super::stable_prefill::Rules, image_end: Option<i64>| -> Tensor {
        let mut msg = json!({"op": "fwd", "store": s, "reset": reset, "last": last, "ck": ck});
        if let Some((uid, slices, drops)) = remote_vis_meta {
            msg["vis_req"] = json!(uid);
            msg["vis_slices"] = json!(slices);
            msg["vis_drop"] = json!(drops);
        }
        if let Some(end) = image_end { msg["image_end"] = json!(end); }
        if request.encoder { msg["encoder"] = json!(true); }
        if resume { msg["resume"] = json!(true); }
        if bridge { msg["bridge"] = json!(true); }
        pipe.send(ctrl, msg, ids, serial, at);
        if reset { pc_fence(pc, stores, s); }
        if let Some(b) = &m.bridge { b.arm(if bridge { ids.len() } else { 0 }); }
        let lg = step(&m, stores, s, ids, reset, last, ck, vis, resume);
        if let Some(b) = &m.bridge { b.arm(0); }
        pc_save_caps(request, image_end, &m, pc, stores, s);
        lg
    };
    // Prefill/decode time sharing while both exist (one 8K chunk runs ~1.5 s and blocks decoders):
    // - DS41_MIX_DECODE_SHARE=f explicitly sets a fixed decode share of wall time (0 disables; old behavior: one decode
    //   step after every chunk);
    // - otherwise (unset) adaptive mode (DS41_MIX_DECODE_ADAPT=1 default) gives each decoding sequence a 12% share
    //   (capped at 50%: 1 -> 12%, 2 -> 24%, 3 -> 36%, 4+ -> 50%), so decoders keep moving during a long prompt prefill
    //   while a prompt prefilling alone (no decoders) runs at full speed.
    // With a share f the next chunk waits until the decode steps since the last chunk took f / (1 - f) of its time.
    // Only the timing changes (the chunks and every computation are the same).
    let mix_fixed: Option<f64> = std::env::var("DS41_MIX_DECODE_SHARE").ok().and_then(|v| v.parse::<f64>().ok()).map(|v| v.clamp(0.0, 0.9));
    let mix_adapt = std::env::var("DS41_MIX_DECODE_ADAPT").map_or(true, |v| v != "0");
    let (mut last_pf_ms, mut dec_since_pf_ms) = (0.0f64, 0.0f64);
    let (mut wk, mut wt, mut wstores) = (0usize, None::<Instant>, Vec::<Store>::new());
    let mut last_restore_tick: Option<Instant> = None;
    let mut kv_pressure = false;
    let (mut kv_pressure_events, mut kv_preemptions, mut kv_aborts) = (0u64, 0u64, 0u64);
    // Always-on lightweight decode hot-path observability (zero-syscall Instant::now on aarch64):
    // exposes per-round wall latency and pure-CPU `plan_verify_trees` latency via `stats` -> `/metrics`
    // so stateful/aging CPU regressions are caught immediately by Prometheus/alerts instead of manually.
    let mut decode_rounds_total = 0u64;
    let (mut decode_round_secs_total, mut decode_plan_host_secs_total) = (0.0f64, 0.0f64);
    let (mut decode_plan_host_max_ms, mut decode_plan_host_ewma_ms, mut decode_round_ewma_ms) = (0.0f64, 0.0f64, 0.0f64);
    // One JSON line per sequence per round for bench/ds41/spec_calib.py and bench/ds41/spec_rounds.py.
    let spec_log_path = std::env::var("DS41_SPEC_LOG").ok();
    let mut spec_log_file = None;
    let mut online_cost = OnlineCostModel::new(spec_cost());
    let mut fresh_restore: Option<restore_fork::Ready> = None;
    loop {
        let t_loop = Instant::now();
        if let Some(p) = pc.as_mut() { p.poll(); }
        // ---- requests
        loop {
            let (cid, line) = if active.is_empty() && queue.is_empty() && wk < deferred.len() {
                // idle: the next deferred warm-up item (every rank runs it), unless a request is waiting
                match rx.try_recv() {
                    Ok(l) => l,
                    Err(mpsc::TryRecvError::Empty) => {
                        // (sent first: the followers run the same collectives)
                        ctrl.send(&json!({"op": "warm", "k": wk}));
                        if wk == 0 { wt = Some(Instant::now()); wstores = warm_stores(&m, n_stores); }
                        super::mem::deferred_capture(tp.world, || { warm_run(&m, &mut wstores, &deferred[wk], spec); });
                        wk += 1;
                        if wk == deferred.len() {
                            wstores.clear();
                            eprintln!("[ds41-serve] deferred warm-up: {} items in {:.1}s", deferred.len(), wt.map_or(0.0, |t| t.elapsed().as_secs_f64()));
                            super::mem::report(tp.rank);
                        }
                        continue;
                    }
                    Err(_) => { ctrl.send(&json!({"op": "quit"})); return }
                }
            } else if active.is_empty() && queue.is_empty() {
                match wait_for_input(|| rx.recv()) { Ok(l) => l, Err(_) => { ctrl.send(&json!({"op": "quit"})); return } }
            } else { match rx.try_recv() { Ok(l) => l, Err(mpsc::TryRecvError::Empty) => break, Err(_) => { ctrl.send(&json!({"op": "quit"})); return } } };
            let Some(line) = line else {
                // a client closed: its queued requests go, its running ones are cancelled (stores released at retirement)
                let n_act = active.iter_mut().filter(|a| a.conn == cid && !a.cancelled).map(|a| a.cancelled = true).count();
                let n_q = queue.len();
                queue.retain(|q| q.8 != cid);
                conns.remove(cid);
                if n_act + n_q - queue.len() > 0 { eprintln!("[ds41-serve] client {cid} closed: cancelled {n_act} active, {} queued", n_q - queue.len()); }
                continue;
            };
            let v: Value = match serde_json::from_str(line.trim()) { Ok(v) => v, Err(e) => { conns.send(cid, &json!({"done": true, "error": format!("bad json: {e}")})); continue; } };
            if v.get("shutdown").is_some() { ctrl.send(&json!({"op": "quit"})); if let Some(p) = pc.as_mut() { p.shutdown(10); } return; }
            if let Some(c) = v.get("cancel") {
                let cancel = crate::serve_conns::cancellation(cid, c);
                for a in active.iter_mut() {
                    if cancel(a.conn, &a.id) { a.cancelled = true; }
                }
                queue.retain(|q| {
                    if !cancel(q.8, &q.0) { return true; }
                    conns.send(q.8, &json!({"id": c, "done": true, "cancelled": true, "token_ids": []}));
                    false
                });
                continue;
            }
            if v.get("stats").is_some() {
                let decoding = active.iter().filter(|a| a.done_prompt >= a.prompt.len()).count();
                let held: i64 = stores.iter().filter(|s| s.busy).map(|s| s.seq.pos).sum();
                let alloc: i64 = stores.iter().map(|s| s.lease.as_ref().map_or(0, |l| l.len)).sum();
                conns.send(cid, &json!({"id": v["id"], "stats": {"running": active.len(), "waiting": queue.len(), "decoding": decoding,
                    "max_seqs": n_stores, "stores": n_stores, "max_stores": n_stores, "kv_allocated_tokens": alloc,
                    "kv_active_tokens": held, "kv_budget_tokens": rows, "kv_pressure": kv_pressure,
                    "kv_pressure_events": kv_pressure_events, "kv_preemptions": kv_preemptions, "kv_aborts": kv_aborts,
                    "batch": false, "pcache": pc.as_ref().map_or(Value::Null, |p| p.stats()),
                    "decode_rounds": decode_rounds_total,
                    "decode_round_seconds_total": decode_round_secs_total,
                    "decode_round_ewma_ms": decode_round_ewma_ms,
                    "decode_plan_host_seconds_total": decode_plan_host_secs_total,
                    "decode_plan_host_ewma_ms": decode_plan_host_ewma_ms,
                    "decode_plan_host_max_ms": decode_plan_host_max_ms,
                    "engram_dist": super::engram_dist::stats_snapshot().unwrap_or(Value::Null),
                    "inv_over_calls": INV_OVER.load(std::sync::atomic::Ordering::Relaxed), "inv_rows": inv_rows(), "clients": conns.count(), "max_context": cap}}));
                continue;
            }
            let ids: Vec<i64> = v["prompt_ids"].as_array().map(|a| a.iter().filter_map(|x| x.as_i64()).collect()).unwrap_or_default();
            let max_new = v["max_new"].as_u64().unwrap_or(256) as usize;
            if ids.is_empty() || ids.len().saturating_add(max_new) > cap as usize {   // (saturating: a huge max_new must not wrap past the check)
                conns.send(cid, &json!({"id": v["id"], "done": true, "error": format!("invalid request: {} prompt tokens + {} new must fit {} tokens", ids.len(), max_new, cap)}));
                continue;
            }
            // image input: the canvases and their placeholder runs; every id a vocabulary id or one of those placeholders
            let mm = match (v.get("mm").filter(|x| x.as_array().is_some_and(|a| !a.is_empty())), &vis_meta) {
                (None, _) => Ok(None),
                (Some(_), None) => Err("image input is off on this engine (DS41_VISION=1)".to_string()),
                (Some(x), Some(vm)) => crate::mm_canvas::parse_items(x, |it| vm.seg_len(it)).map(Some),
            };
            let mm = mm.and_then(|items| crate::mm_canvas::validate(&ids, m.c.vocab, items.as_deref().unwrap_or(&[])).map(|_| items));
            let mm = match mm {
                Ok(items) => items.map(crate::mm_canvas::MmState::new),
                Err(e) => { conns.send(cid, &json!({"id": v["id"], "done": true, "error": format!("invalid request: {e}")})); continue; }
            };
            let stop: Vec<i64> = v["stop_token_ids"].as_array().map(|a| a.iter().filter_map(|x| x.as_i64()).collect()).unwrap_or_default();
            let temp = v["temperature"].as_f64().unwrap_or(0.0) as f32;
            if !temp.is_finite() || temp < 0.0 {
                conns.send(cid, &json!({"id": v["id"], "done": true, "error": format!("invalid request: temperature must be finite and >= 0 (got {temp})")}));
                continue;
            }
            let seed = v["seed"].as_u64().unwrap_or(0);
            conns.send(cid, &json!({"id": v["id"], "queued": true}));
            let stop_text = stop_dec.as_ref().and_then(|t| t.cursor(&v));
            queue.push_back((v["id"].clone(), ids, max_new, stop, temp, seed, Instant::now(), mm, cid, stop_text));
        }
        // ---- admit: scan the queue FIFO (aging bounds skipping): a request that fits a free store is admitted even when
        // an earlier request is waiting for KV; each request prefers the idle store sharing the longest committed prefix,
        // else the least recently used idle store
        if active.is_empty() { kv_pressure = false; }
        // One pass only, before any subsequent prefill or decode. A new
        // cancel/disconnect received above invalidates the offer.
        let recent = fresh_restore.take().and_then(|ready| {
            active.iter().position(|a| ready.owner(a.store, a.mm_uid, a.done_prompt,
                !a.cancelled && a.mm.is_none() && a.out.is_empty() && a.src == "disk"))
                .map(|idx| (idx, ready))
        });
        loop {
            if kv_pressure { break; }
            let free: Vec<usize> = (0..stores.len()).filter(|&i| !stores[i].busy).collect();
            if free.is_empty() || queue.is_empty() { break; }
            let scan = rules.scan(queue.len());
            let request: Vec<_> = queue.iter().map(|q| rules.for_request(
                half && q.7.is_none() && super::stable_prefill::plain(&q.1))).collect();
            let any_restoring = active.iter().any(|a| a.restore.is_some());
            let waits: Vec<f64> = queue.iter().map(|q| q.6.elapsed().as_secs_f64() * 1e3).collect();
            let needs: Vec<i64> = queue.iter().map(|q| kv_initial_need(q.1.len(), q.2, kv_admit_extra, granule)).collect();
            // At most one missed image survives this admission scan.
            // Nothing is kept for blocked or cancelled requests between rounds.
            let missed = std::cell::OnceCell::new();
            let exact = |qi: usize| {
                let media = queue[qi].7.as_ref();
                if snapshots == 0 || (media.is_some() && !pictures) { return None; }
                scan.snapshot(qi, || {
                    let ids = &queue[qi].1;
                    let (owner, pic) = bank.find(&stores, ids, media.is_some(), || {
                        let mm = media?;
                        if !free.iter().any(|&s| plan_lease_fit(&stores, s, needs[qi], granule).is_some()) {
                            return None;
                        }
                        prompt_image::Picture::load(mm, ids.len())
                    });
                    if let Some(pic) = pic { let _ = missed.set((qi, pic)); }
                    owner
                })
            };
            // Resolve a handoff once per queue item, before admission can
            // reclaim the donor. No disk reader is needed for this match.
            let ram = |qi: usize, i: usize| bank.prefix(&stores[i], i, &queue[qi].1, request[qi]);
            let memo: Vec<_> = (0..queue.len()).map(|_| std::cell::OnceCell::new()).collect();
            let relay = |qi: usize| {
                *memo[qi].get_or_init(|| {
                    if !request[qi].encoder || exact(qi).is_some() { return None; }
                    let p = pc.as_ref()?;
                    let prompt = &queue[qi].1;
                    let sealed = free.iter().map(|&i| ram(qi, i)).max().unwrap_or(0);
                    let disk = scan.lookup_for(qi, prompt, sealed, request[qi],
                        |x, l, m, ok| p.lookup_where(x, l, m, ok));
                    handoff::select(&stores, p, request[qi], prompt, sealed, disk)
                })
            };
            let plan = {
                let order = |qi: usize| -> Vec<usize> {
                    let prompt = &queue[qi].1;
                    let mut fs = free.clone();
                    // An exact prompt can keep its own lease even while another
                    // store is waiting for a disk restore. Try normal order
                    // after it if pressure prevents retaining this lease.
                    if let Some(st) = exact(qi) {
                        if stores[st].busy {
                            // Read the immutable prompt from a live owner into
                            // an idle lease. No disk-reader reservation.
                            fs.sort_by_key(|&i| (stores[i].sealed, stores[i].used, i));
                            return fs;
                        }
                        if any_restoring { return vec![st]; }
                        fs.sort_by_key(|&i| (i != st, stores[i].used, i));
                        return fs;
                    }
                    // Planning against the donor excludes it from the victim
                    // list. A private target, if available, is picked below.
                    if let Some((from, _, _)) = relay(qi) { return vec![from]; }
                    let best_ram_hit = fs.iter().map(|&i| ram(qi, i)).max().unwrap_or(0);
                    let disk_segs: &[u64] = pc.as_ref()
                        .and_then(|p| scan.lookup_for(qi, prompt, best_ram_hit, request[qi], |x, l, m, ok| p.lookup_where(x, l, m, ok)))
                        .and_then(|(pid, _)| pc.as_ref().and_then(|p| p.entry_segs(pid)))
                        .unwrap_or(&[]);
                    if !disk_segs.is_empty() {
                        // A longer disk checkpoint will be restored: prefer the idle store already holding
                        // the longest matching prefix of that checkpoint's KV segments (zero-read reuse).
                        fs.sort_by_key(|&i| (std::cmp::Reverse(shared_seg_prefix(&stores[i].segs, disk_segs)),
                            stores[i].sealed, stores[i].used, i));
                    } else {
                        fs.sort_by_key(|&i| {
                            (std::cmp::Reverse(ram(qi, i)), stores[i].sealed, stores[i].used, i)
                        });
                    }
                    // While an NVMe restore is already in flight, hold back another queued request that also has a
                    // longer NVMe prefix hit rather than silently degrading it to a cold prefill; non-hitting requests
                    // in the queue can still be admitted immediately.
                    if any_restoring && pc.is_some() {
                        let best_hit = fs.first().map_or(0, |&i| ram(qi, i));
                        if pc.as_ref().and_then(|p| scan.lookup_for(qi, prompt, best_hit, request[qi], |x, l, m, ok| p.lookup_where(x, l, m, ok))).is_some() {
                            return Vec::new();
                        }
                    }
                    fs
                };
                let fit = |s: usize, need: i64| -> Option<Vec<usize>> { plan_lease_fit(&stores, s, need, granule) };
                let aff_scores: Option<Vec<u32>> = if admit_affinity_on() && queue.len() >= 2 && waits[0] < admit_aging_ms && !active.is_empty() {
                    let act_fps: Vec<[u64; 4]> = active.iter().filter(|a| !a.cancelled).map(|a| {
                        let tail = if a.out.len() >= 16 { &a.out[..] } else { &a.prompt[..] };
                        token_fingerprint(tail)
                    }).collect();
                    if act_fps.is_empty() {
                        None
                    } else {
                        Some(queue.iter().map(|q| {
                            let qfp = token_fingerprint(&q.1);
                            act_fps.iter().map(|afp| fp_jaccard_milli(&qfp, afp)).sum()
                        }).collect())
                    }
                } else {
                    None
                };
                let has_prefix = |qi: usize| {
                    let p = &queue[qi].1;
                    exact(qi).is_some() || free.iter().any(|&i| ram(qi, i) != 0) || relay(qi).is_some()
                        || pc.as_ref().and_then(|pc| scan.lookup_for(qi, p, 0, request[qi], |x, l, m, ok| pc.lookup_where(x, l, m, ok))).is_some()
                };
                pick_admission_ranked(&waits, &needs, admit_aging_ms, aff_scores.as_deref(), has_prefix, order, fit)
            };
            let Some(plan) = plan else { break; };
            let best = plan.store;
            // The lease plan never evicts its own target. A grow keeps its rows.
            let source = exact(plan.queue_idx).filter(|&i| i == best || stores[i].busy);
            if let Some(i) = source {
                assert!(!stores[best].busy && !plan.evictions.contains(&i));
            }
            let prompt = &queue[plan.queue_idx].1;
            let policy = request[plan.queue_idx];
            let owner = best;
            // A private destination must fit without eviction. When it grows,
            // conservatively reserve another granule per active stream.
            let spare = |sealed: bool| {
                free.iter().copied().filter(|&i| {
                    if i == owner || (sealed && !bank.spare(&stores, i))
                        || pc.as_ref().is_some_and(|p| p.writing(i as u64)) { return false; }
                    let reserve = if stores[i].seq.cap < plan.need { granule * active.len() as i64 } else { 0 };
                    plan_lease_fit(&stores, i, plan.need + reserve, granule).is_some_and(|v| v.is_empty())
                }).min_by_key(|&i| (stores[i].sealed, stores[i].seq.cap < plan.need, stores[i].used, i))
            };
            let mut best = owner;
            let mut parent_hit = 0;
            let mut transfer = None;
            let mut resume = false;
            if source.is_none() && policy.encoder {
                if let Some((from, n, id)) = relay(plan.queue_idx) {
                    debug_assert_eq!(owner, from);
                    best = spare(false).unwrap_or(owner);
                    transfer = Some((from, best, n, id));
                } else {
                    let prefix = ram(plan.queue_idx, owner);
                    if prefix > 0 && pc.as_ref().and_then(|p| scan.lookup_for(plan.queue_idx, prompt, prefix, policy,
                        |x, l, m, ok| p.lookup_where(x, l, m, ok))).is_none() {
                        resume = true;
                        if prompt.len() <= chunk_idle {
                            if let Some(dst) = spare(true) {
                                best = dst;
                                parent_hit = prefix;
                            }
                        }
                    }
                }
            }
            // Resolve pixels only for the admitted request. Keep the very
            // same bytes through the lease change and the encoder fallback.
            let mut picture = missed.into_inner().filter(|(qi, _)| *qi == plan.queue_idx).map(|(_, p)| p);
            let visual = if pictures && half && !strict && source.is_none() {
                queue[plan.queue_idx].7.as_ref().and_then(|mm| {
                    if picture.is_none() { picture = prompt_image::Picture::load(mm, prompt.len()); }
                    bank.visual_parent(&stores, prompt, picture.as_ref()?)
                })
            } else { None };
            // Private targets have their own zero-eviction fit. If the
            // selected plan would evict the donor, grow the donor in place
            // with its own victims. Never apply another slot's growth plan.
            let mut evictions = if best == owner { plan.evictions } else { Vec::new() };
            let visual = visual.filter(|&(_, _, from)| {
                if best == from {
                    if let Some(dst) = spare(true) { best = dst; evictions.clear(); }
                }
                prompt_image::protect(from, &mut best, &mut evictions,
                    |s| plan_lease_fit(&stores, s, plan.need, granule))
            });
            let evictions = evictions.as_slice();
            if !active.is_empty() && (transfer.is_some() || resume || visual.is_some()) && pc.is_some() {
                let cache = pc.as_ref().unwrap();
                if cache.writing(best as u64) || evictions.iter().any(|&i| cache.writing(i as u64)) { break; }
                // A slower follower can still be writing this destination.
                // Defer admission, not the decode step. No new writes can
                // be queued between this vote and the lease change.
                ctrl.send(&json!({"op":"prefix_writable","store":best,"evict":evictions}));
                if !pcache_core::agree(true, m.dev) { break; }
            }
            // KV: the store's lease grows to prompt + max_new; idle stores (LRU) give theirs back until it fits, else
            // the request waits for a running one to finish
            execute_lease_plan(&m, &mut pc, &mut stores, &mut ctrl, best, plan.need, evictions);
            let mut hit = if source.is_some() { prompt.len() } else if parent_hit != 0 { parent_hit } else { bank.prefix(&stores[best], best, prompt, policy) };
            let mut src = if hit > 0 { "store" } else { "cold" };
            // a longer prefix on the NVMe prefix cache: begin an asynchronous restore into the store (all ranks; readers
            // stage chunks in the background while the serve loop keeps decoding other streams; one restore at a time)
            let mut restore: Option<(u64, pcache_core::Loading, usize, Instant)> = None;
            let mut shared = None;
            if let Some((from, to, n, id)) = transfer {
                control_ids.send(&mut ctrl, json!({"op": "handoff", "from": from, "store": to, "id": id}), &prompt[..n], 0, 0);
                if handoff::install(&m, &mut pc, &mut stores, from, to, Some(id), &prompt[..n]) {
                    hit = n;
                    src = "encoder_handoff";
                } else {
                    hit = 0;
                    src = "cold";
                }
            } else if source.is_none() && visual.is_none() && !active.iter().any(|a| a.restore.is_some()) {
                let disk = pc.as_ref().and_then(|p| scan.lookup_for(plan.queue_idx, prompt, hit, policy, |x, l, m, ok| p.lookup_where(x, l, m, ok)));
                let live = if share_active && pc.is_some() && queue[plan.queue_idx].7.is_none() {
                    active_prefix::select(&active, &stores, policy, prompt, disk.map_or(hit.saturating_add(1), |(_, n)| n))
                } else { None };
                if let Some((idx, mark)) = live {
                    let from = active[idx].store;
                    let len = mark.1;
                    assert!(stores[from].busy && from != best && !evictions.contains(&from));
                    let cmd = json!({"op":"prefill_copy","from":from,"keep":0,"end":len,"to":[best]});
                    ctrl.send(&cmd);
                    prefill_share::apply(&m, &mut pc, &mut stores, &cmd, share);
                    shared = Some(mark);
                    active[idx].shared = shared;
                    hit = len;
                    src = "shared";
                    eprintln!("[ds41-share-active] from={from} to={best} hit={len} disk={}", disk.map_or(0, |(_, p)| p));
                } else if let Some((pid, len)) = disk {
                    if let Some((idx, ready)) = recent.filter(|(_, r)| {
                        restore_fork::eligible(tp.world, len, prompt.len())
                            && r.matches((pid, len), &stores[r.store].history, prompt, queue[plan.queue_idx].7.is_some())
                    }) {
                        let from = ready.store;
                        assert!(stores[from].busy && from != best && !evictions.contains(&from));
                        let cmd = json!({"op":"restore_copy","from":from,"keep":0,"end":len,"to":[best]});
                        ctrl.send(&cmd);
                        prefill_share::apply(&m, &mut pc, &mut stores, &cmd, restore_mode);
                        eprintln!("[ds41-restore-fork] from={from} to={best} hit={len} mode={restore_mode}");
                        hit = len;
                        src = "disk_fork";
                        // Also track the producer for first-token ordering when
                        // no extra prefill sharing was requested.
                        shared = Some((ready.uid, len));
                        active[idx].shared = shared;
                    } else {
                        control_ids.send(&mut ctrl, json!({"op": "restore_begin", "store": best, "id": pid}), &prompt[..len], 0, 0);
                        let t_r = Instant::now();
                        let ld = pc_restore_begin(&m, &mut pc, &mut stores, best, pid);
                        hit = 0;
                        src = "restoring";
                        restore = Some((pid, ld, len, t_r));
                    }
                }
            }
            if policy.encoder && source.is_none() && hit > 0 && src == "store" {
                control_ids.send(&mut ctrl, json!({"op": "resume_prompt", "from": owner, "store": best}), &prompt[..hit], 0, 0);
                if bank.resume(&m, &mut pc, &mut stores, owner, best, &prompt[..hit], false) {
                    src = "encoder_ram";
                } else {
                    hit = 0;
                    src = "cold";
                }
            }
            // fork point: the longest prefix this prompt shares with a cached prompt or a store's history and then leaves;
            // the prefill saves a checkpoint there, so the next prompt with that prefix restores it (GLM's fork checkpoint)
            let fork_at = if (stable && (strict || !policy.encoder)) || restore.is_some() { usize::MAX } else { fork_point_at(&pc, &stores, prompt, hit, pc_min) };
            let (id, prompt, max_new, stop_ids, temp, seed, tq, mm, conn, stop_text) = queue.remove(plan.queue_idx).unwrap();
            tick += 1;
            vis_uid = vis_uid.checked_add(1).expect("admission id exhausted");
            let mm_uid = vis_uid;
            let queue_ms = tq.elapsed().as_secs_f64() * 1e3;
            let mut out = Vec::new();
            let mut prefill_ms = 0.0;
            let mut t_first = None;
            if let Some(from) = source {
                let t = Instant::now();
                if from == best {
                    ctrl.send(&json!({"op": "rewind", "store": best, "n": hit}));
                    bank.rewind(&m, &mut pc, &mut stores, best, hit);
                    src = "snapshot";
                } else {
                    ctrl.send(&json!({"op": "fork_prompt", "from": from, "store": best, "n": hit}));
                    bank.fork(&m, &mut pc, &mut stores, from, best, hit);
                    src = "fork";
                }
                out.push(sample(bank.logits(from), temp, seed, hit as i64));
                t_first = Some(Instant::now());
                prefill_ms = t.elapsed().as_secs_f64() * 1e3;
            }
            let picture = if pictures && hit == 0 && restore.is_none() {
                if half && !strict { picture } else {
                    picture.or_else(|| mm.as_ref().and_then(|st| prompt_image::Picture::load(st, prompt.len())))
                }
            } else { None };
            if picture.is_some() {
                if let Some((n, full, from)) = visual {
                    let op = if full { "resume_prompt" } else { "handoff" };
                    control_ids.send(&mut ctrl, json!({"op":op, "store":best, "from":from, "image":true}), &prompt[..n], 0, 0);
                    let ok = if full {
                        bank.resume(&m, &mut pc, &mut stores, from, best, &prompt[..n], true)
                    } else {
                        handoff::install(&m, &mut pc, &mut stores, from, best, None, &prompt[..n])
                    };
                    if ok { src = "image_ram"; hit = n; }
                }
            }
            stores[best].busy = true;
            stores[best].used = tick;
            if hit == 0 && restore.is_none() { stores[best].history.clear(); }
            active.push(Active { id, stop_text, store: best, done_prompt: hit, prompt, max_new, stop_ids, temp, seed, out, sent: 0, hit,
                                 queue_ms, t_queue: tq, prefill_ms, t_first, cancelled: false,
                                 rounds: 0, drafted: 0, accepted: 0, pf_started: false, fork_at, encoder: policy.encoder, shared, src, mm, picture, mm_uid, mm_sent: HashSet::new(), conn, restore, vis_gate: None });
            // local Vision (TP3 / DS41_VISION_RANK=0): launch the ViT for every image segment still past the reused
            // prefix now on a non-default CUDA stream; the prefill chunk that consumes the rows waits until the gate is
            // ready (decoding keeps running). A pending disk restore launches it after the restore completes (with the
            // restored prefix length), so an image inside the restored prefix is not encoded again.
            if vis_on && vis_rank == 0 && active[active.len() - 1].restore.is_none() {
                let aidx = active.len() - 1;
                let from = active[aidx].hit;
                let a = &mut active[aidx];
                if let (Some(v), Some(st)) = (&vision, a.mm.as_mut()) {
                    let stream = unsafe { spark_side_stream_enter() };
                    let ran = st.encode_from(from, |it, segs| {
                        if let Some(pic) = &a.picture {
                            assert_eq!(segs, &[0]);
                            vec![v.span_from_bytes(it.height, it.width, pic.bytes())]
                        } else {
                            v.encode_segments(it, segs)
                        }
                    });
                    if !ran && a.src != "image_ram" { a.picture = None; }
                    let gate = if ran {
                        let g = VisGate::new();
                        let rc = unsafe { cudaEventRecord(g.ev, stream) };
                        assert_eq!(rc, 0, "vision event record");
                        Some(g)
                    } else { None };
                    unsafe { spark_side_stream_leave() };
                    active[aidx].vis_gate = gate;
                }
            } else if vis_on && vis_rank != 0 && active[active.len() - 1].restore.is_none() {
                // Remote Vision (TP3 vision_rank=2 / TP2 vision_rank=1): ship all post-prefix image canvases
                // immediately at admission so vis_rank encodes them asynchronously on its side stream.
                let aidx = active.len() - 1;
                let from = active[aidx].hit;
                let uid = active[aidx].mm_uid;
                let a = &mut active[aidx];
                if let Some(st) = a.mm.as_mut() {
                    let t_vis = Instant::now();
                    let mut shipped = false;
                    for (ii, it) in st.items.iter().enumerate() {
                        for (si, &(p, l, _)) in it.segments.iter().enumerate() {
                            if p + l <= from { continue; }
                            if a.mm_sent.insert((ii, si)) {
                                st.encoded_tokens += vis_tx.send_input(&mut ctrl, vis_rank, uid, it, ii, si, a.picture.as_ref());
                                shipped = true;
                            }
                        }
                    }
                    if shipped { st.encode_ms += t_vis.elapsed().as_secs_f64() * 1e3; }
                }
            }
        }
        if active.is_empty() { continue; }
        // ---- asynchronous NVMe prefix-cache restores: tick every rank (poll staged chunks + 1-byte TCP readiness
        // gather) at most every 2 ms and finish on all ranks once every loading rank's readers are done. A restoring
        // sequence is never scheduled for prefill/decode, so decoding streams keep running while the restore reads.
        if active.iter().any(|a| a.restore.is_some()) {
            let only_restoring = active.iter().all(|a| a.restore.is_some() || a.cancelled);
            let tick_iv = std::time::Duration::from_millis(if only_restoring { 2 } else { restore_tick_ms });
            let tick_due = last_restore_tick.map_or(true, |t| t.elapsed() >= tick_iv);
            if tick_due {
                last_restore_tick = Some(Instant::now());
                ctrl.send(&json!({"op": "restore_tick"}));
                if let Some(p) = pc.as_mut() { p.poll(); }
                let local_ready = active.iter().filter_map(|a| a.restore.as_ref()).all(|(_, ld, _, _)| ld.ready());
                let all_ready = ctrl.agree_lead(local_ready);
                if all_ready {
                    let idx = active.iter().position(|a| a.restore.is_some()).unwrap();
                    let store = active[idx].store;
                    let (pid, ld, len, t_r) = active[idx].restore.take().unwrap();
                    let ids = active[idx].prompt[..len].to_vec();
                    ctrl.send(&json!({"op": "restore_finish", "store": store}));
                    let ok = pc_restore_finish(&m, &mut pc, &mut stores, store, ld, pid, &ids, t_r);
                    let o = restore_outcome(ok, len);
                    let fork_at = if stable && (strict || !active[idx].encoder) { usize::MAX } else { fork_point_at(&pc, &stores, &active[idx].prompt, o.hit, pc_min) };
                    active[idx].done_prompt = o.done_prompt;
                    active[idx].hit = o.hit;
                    active[idx].src = o.src;
                    active[idx].fork_at = fork_at;
                    // A warm burst would otherwise queue one NVMe restore
                    // per request. Give ordinary admission one chance to
                    // copy this exact, agreed prefix into distinct leases.
                    // Bound retries even if unrelated restores also finish.
                    if restore_mode != 0 && ok && recent.is_none() && !kv_pressure
                        && restore_fork::eligible(tp.world, len, active[idx].prompt.len())
                        && !active[idx].cancelled && active[idx].mm.is_none()
                        && !queue.is_empty() && stores.iter().any(|s| !s.busy)
                    {
                        let ready = restore_fork::Ready::new(active[idx].mm_uid, store, pid, len);
                        if queue.iter().take(n_stores).any(|q| {
                            restore_fork::eligible(tp.world, len, q.1.len()) && ready.may_match(&ids, &q.1, q.7.is_some())
                        }) {
                            fresh_restore = Some(ready);
                            continue;
                        }
                    }
                    // a restored image prefix is not encoded again: launch only the segments past the restored prefix
                    if vis_on && vis_rank == 0 && !active[idx].cancelled && active[idx].mm.is_some() && active[idx].vis_gate.is_none() {
                        let from = active[idx].hit;
                        if let (Some(v), Some(st)) = (&vision, active[idx].mm.as_mut()) {
                            let stream = unsafe { spark_side_stream_enter() };
                            let ran = st.encode_from(from, |it, segs| v.encode_segments(it, segs));
                            let gate = if ran {
                                let g = VisGate::new();
                                let rc = unsafe { cudaEventRecord(g.ev, stream) };
                                assert_eq!(rc, 0, "vision event record");
                                Some(g)
                            } else { None };
                            unsafe { spark_side_stream_leave() };
                            active[idx].vis_gate = gate;
                        }
                    } else if vis_on && vis_rank != 0 && !active[idx].cancelled && active[idx].mm.is_some() {
                        let from = active[idx].hit;
                        let uid = active[idx].mm_uid;
                        let a = &mut active[idx];
                        if let Some(st) = a.mm.as_mut() {
                            let t_vis = Instant::now();
                            let mut shipped = false;
                            for (ii, it) in st.items.iter().enumerate() {
                                for (si, &(p, l, _)) in it.segments.iter().enumerate() {
                                    if p + l <= from { continue; }
                                    if a.mm_sent.insert((ii, si)) {
                                        st.encoded_tokens += vis_tx.send(&mut ctrl, vis_rank, uid, it, ii, si);
                                        shipped = true;
                                    }
                                }
                            }
                            if shipped { st.encode_ms += t_vis.elapsed().as_secs_f64() * 1e3; }
                        }
                    }
                }
            } else if active.iter().all(|a| a.restore.is_some() || a.cancelled) {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        // ---- async local vision: consume completed side-stream gates (main stream waits on the event, no host stall)
        for a in active.iter_mut() {
            if a.vis_gate.as_ref().is_some_and(|g| g.ready()) {
                if let Some(g) = a.vis_gate.take() { g.wait_main(); vis_record_main_stream(&a.mm); }
            }
        }
        // ---- on-demand KV leases: distinguish soft lookahead (kv_grow_tokens) from hard next-step requirement so a
        // sequence with remaining lease room keeps progressing even under KV pressure; resolve true all-blocked deadlock.
        let mut kv_blocked = vec![false; active.len()];
        let mut iter_kv_pressure = false;
        for i in 0..active.len() {
            let a = &active[i];
            if a.cancelled || a.restore.is_some() { continue; }
            if a.done_prompt >= a.prompt.len() && (a.out.len() >= a.max_new
                || a.out.last().is_some_and(|t| eos.contains(t) || a.stop_ids.contains(t))) { continue; }
            let st = a.store;
            let pos = stores[st].seq.pos;
            let (hard_need, soft_need) = kv_step_needs(pos, a.done_prompt, a.prompt.len(), a.max_new, kv_grow_tokens, granule);
            let cur_len = stores[st].lease.as_ref().expect("store without a lease").len;
            if cur_len < soft_need {
                if !ensure_kv_lease(&m, &mut pc, &mut stores, &mut ctrl, st, soft_need, granule) {
                    iter_kv_pressure = true;
                    if cur_len < hard_need && !ensure_kv_lease(&m, &mut pc, &mut stores, &mut ctrl, st, hard_need, granule) {
                        kv_blocked[i] = true;
                    }
                }
            }
        }
        if iter_kv_pressure && !kv_pressure { kv_pressure_events += 1; }
        kv_pressure = iter_kv_pressure;
        // ---- one prefill chunk (prefilling sequences in turn)
        let pre: Vec<usize> = (0..active.len()).filter(|&i| active[i].done_prompt < active[i].prompt.len() && !active[i].cancelled && !kv_blocked[i] && active[i].restore.is_none() && active[i].vis_gate.is_none()).collect();
        let n_dec = active.iter().enumerate().filter(|(i, a)| !kv_blocked[*i] && !a.cancelled && a.done_prompt >= a.prompt.len() && !a.out.is_empty() && a.out.len() < a.max_new
            && !eos.contains(a.out.last().unwrap()) && !a.stop_ids.contains(a.out.last().unwrap())).count();
        let decoding = n_dec > 0;
        let mix_share = mix_share_for(mix_fixed, mix_adapt, n_dec);
        let pf_turn = pf_turn_allowed(mix_share, decoding, dec_since_pf_ms, last_pf_ms);
        // nothing else runnable while an image encode is still in flight: wait for the side stream (single-request case)
        if pre.is_empty() && n_dec == 0 && active.iter().any(|a| a.vis_gate.is_some()) {
            for a in active.iter_mut() {
                if let Some(g) = a.vis_gate.take() { g.sync(); g.wait_main(); vis_record_main_stream(&a.mm); }
            }
            continue;
        }
        // True KV deadlock: nothing runnable, no async restore/vision in flight, no sequence ready to retire, yet at
        // least one sequence cannot grow to its hard_need. Preempt a prefilling request (no emitted tokens) back to the
        // queue, or abort the newest active sequence as a last resort so the remaining sequences finish without hanging.
        let any_retiring = active.iter().any(|a| a.cancelled || a.out.len() >= a.max_new
            || a.out.last().is_some_and(|t| eos.contains(t) || a.stop_ids.contains(t)));
        if pre.is_empty() && n_dec == 0 && !any_retiring && !active.iter().any(|a| a.restore.is_some() || a.vis_gate.is_some()) && kv_blocked.iter().any(|&b| b) {
            if let Some(victim) = (0..active.len()).rev().find(|&i| active[i].sent == 0 && active[i].out.is_empty()) {
                let a = active.remove(victim);
                if vis_rank != 0 && !a.mm_sent.is_empty() {
                    ctrl.send_to(vis_rank, &json!({"op": "vis_clear", "req": a.mm_uid}), &[]);
                }
                ctrl.send(&json!({"op": "evict", "store": a.store}));
                kv_evict(&m, &mut pc, &mut stores, a.store);
                stores[a.store].busy = false;
                kv_preemptions += 1;
                eprintln!("[ds41-serve] KV pool full: preempted prefilling request {} (store {}) back to queue (preemptions={kv_preemptions})", a.id, a.store);
                queue.push_front((a.id, a.prompt, a.max_new, a.stop_ids, a.temp, a.seed, a.t_queue, a.mm, a.conn, a.stop_text));
                if !kv_pressure { kv_pressure_events += 1; }
                kv_pressure = true;
                continue;
            }
            if let Some(victim) = (0..active.len()).rev().find(|&i| kv_blocked[i]) {
                let a = active.remove(victim);
                if vis_rank != 0 && !a.mm_sent.is_empty() {
                    ctrl.send_to(vis_rank, &json!({"op": "vis_clear", "req": a.mm_uid}), &[]);
                }
                let freed = stores[a.store].lease.as_ref().map_or(0, |l| l.len);
                ctrl.send(&json!({"op": "evict", "store": a.store}));
                kv_evict(&m, &mut pc, &mut stores, a.store);
                stores[a.store].busy = false;
                kv_aborts += 1;
                eprintln!("[ds41-serve] KV pool deadlock: aborted newest sequence {} (store {}, freed {} tokens, aborts={kv_aborts}) so remaining {} sequences can finish", a.id, a.store, freed, active.len());
                conns.send(a.conn, &json!({
                    "id": a.id, "done": true, "error": "KV pool exhausted under concurrent load",
                    "error_code": 503, "error_type": "server_overloaded",
                    "token_ids": a.out, "cancelled": false
                }));
                if !kv_pressure { kv_pressure_events += 1; }
                kv_pressure = true;
                continue;
            }
        }
        if !pre.is_empty() && pf_turn {
            turn = (turn + 1) % pre.len();
            let lead = if restore_mode != 0 && pre.len() > 1 {
                restore_fork::first_in_restore(&pre, |i| {
                    let a = &active[i];
                    let stamp = restore_fork::final_stamp(a.src, a.shared, a.done_prompt, a.prompt.len())?;
                    Some((stamp, a.t_queue, a.mm_uid))
                }).unwrap_or(pre[turn])
            } else { pre[turn] };
            let t = Instant::now();
            let cur_chunk = rules.chunk(decoding, chunk);
            let (lead, followers) = if share != 0 && pre.len() > 1 {
                prefill_share::plan(&active, &pre, lead, rules, pc.is_some(), cur_chunk)
            } else { (lead, Vec::new()) };
            let a = &mut active[lead];
            // prefix cache: the snapshot is taken after all but the last prompt token (an identical prompt later still
            // has one token to run for its logits); the chunk is cut there
            let rules = rules.for_request(a.encoder);
            let save_at = rules.save_at(a.prompt.len());
            // the chunk starting at prompt position d (the next one's too: its engram prefetch must ask for exactly its
            // rows, else layer 1 gathers them synchronously, a cold NVMe read for new text, +0.2-0.3 s at 32k)
            let chunk_at = |d| rules.piece(d, a.prompt.len(), cur_chunk, a.fork_at, save_at);
            let n = chunk_at(a.done_prompt);
            // checkpoints every DS41_PCACHE_EVERY (512) prompt tokens, captured inside the chunk (no cut: the chunk keeps its
            // size), so a later prompt sharing a prefix restores the last one on its first repeat (each adds the fixed-size
            // state, ~10 MB; the rows are the shared segments). Encoder-only chunks only (the prompt's last chunk replays the
            // decoder and is saved at its end anyway).
            let every = env_i64("DS41_PCACHE_EVERY", if cur_chunk >= 8192 { 2048 } else { 512 }).max(0) as usize;
            // A continuation from an image encoder tail is RAM-only. Keep
            // the arithmetic cuts but never publish it as a cold disk entry.
            let disk = pc.is_some() && prompt_image::disk_allowed(a.src);
            let mid = if disk && a.done_prompt + n == save_at { rules.midpoint(&a.prompt) } else { None };
            let resume = mid == Some(a.done_prompt);
            // The first query may be followed by another question about the
            // same image. Observe its last row inside the existing CED pass.
            let image_end = a.picture.as_ref().filter(|_| half && !strict && a.done_prompt == 0)
                .and_then(|pic| prompt_image::cut(pic.end(), n, m.c.window));
            let mut ck: Vec<i64> = if stable && disk {
                let end = a.done_prompt + n;
                let mut points: Vec<_> = rules.capture(&a.prompt, a.done_prompt, end).into_iter()
                    .chain(mid.filter(|&p| p > a.done_prompt).map(|p| p as i64))
                    .chain(rules.observed_fork(a.done_prompt, end, a.fork_at)).collect();
                points.sort_unstable();
                points.dedup();
                points
            } else if !stable && disk && every > 0 && a.prompt.len() >= pc_min && a.done_prompt + n < a.prompt.len() {
                ((a.done_prompt / every + 1) * every..a.done_prompt + n).step_by(every).filter(|&p| p >= pc_min).map(|p| p as i64).collect()
            } else { vec![] };
            if let Some(end) = image_end { ck.push(end); ck.sort_unstable(); ck.dedup(); }
            let reset = a.done_prompt == 0;
            let ids = &a.prompt[a.done_prompt..a.done_prompt + n];
            let serial = if a.mm.is_none() { a.mm_uid } else { 0 };
            // the first chunk run for this request: its own engram rows load from NVMe in the background too (the
            // tables mostly miss the page cache; layer 14's rows were a synchronous 0.8 s for 4096 new tokens), so
            // they overlap the layers before; then the next chunk's rows load while this chunk runs (every rank)
            if !a.pf_started && ids.len() as i64 >= super::model::engram_async_min().min(256) {
                a.pf_started = true;
                let prev = engram_left(&a.prompt, a.done_prompt);
                control_ids.send(&mut ctrl, json!({"op": "pf", "prev": prev, "resume": resume}), ids, serial, a.done_prompt);
                m.engram_prefetch_step(prev, ids, resume);
            }
            let d1 = a.done_prompt + n;
            let nxt = &a.prompt[d1..if d1 < a.prompt.len() { d1 + chunk_at(d1) } else { d1 }];
            // A sub-threshold explicit read would produce no ticket on
            // the workers (in particular the single prompt-end token).
            if !nxt.is_empty() && m.hash.as_ref().is_some_and(|h| !super::engram::io::explicit()
                || nxt.len().saturating_mul(h.cols()) >= super::engram::io::min_rows()) {
                let prev = engram_left(&a.prompt, d1);
                control_ids.send(&mut ctrl, json!({"op": "pf", "prev": prev}), nxt, serial, d1);
                m.engram_prefetch(prev, nxt);
                a.pf_started = true;
            }
            let (lo, hi) = (a.done_prompt, a.done_prompt + n);
            let (vis, remote_vis_meta) = if vis_rank == 0 {
                let vis = match (a.mm.as_mut(), &vision) { (Some(st), Some(v)) => st.chunk_rows(lo, hi, |it, segs| v.encode_segments(it, segs)), _ => None };
                (vis, None)
            } else if let Some(st) = a.mm.as_mut() {
                let t_vis = Instant::now();
                let mut slices: Vec<[u64; 5]> = Vec::new();
                let mut drops: Vec<[u64; 2]> = Vec::new();
                for (ii, it) in st.items.iter().enumerate() {
                    for (si, &(p, l, _)) in it.segments.iter().enumerate() {
                        if !(p < hi && p + l > lo) { continue; }
                        if a.mm_sent.insert((ii, si)) {
                            st.encoded_tokens += vis_tx.send(&mut ctrl, vis_rank, a.mm_uid, it, ii, si);
                        }
                        let (slo, shi) = (p.max(lo), (p + l).min(hi));
                        slices.push([ii as u64, si as u64, (slo - p) as u64, (shi - slo) as u64, (slo - lo) as u64]);
                        if p + l <= hi {
                            drops.push([ii as u64, si as u64]);
                        }
                    }
                }
                for &[ii, si] in &drops {
                    a.mm_sent.remove(&(ii as usize, si as usize));
                }
                if !slices.is_empty() {
                    st.encode_ms += t_vis.elapsed().as_secs_f64() * 1e3;
                }
                let meta = if slices.is_empty() && drops.is_empty() { None } else { Some((a.mm_uid, slices, drops)) };
                (None, meta)
            } else {
                (None, None)
            };
            let bridge = m.bridge.is_some() && n >= 4096 && !decoding && pre.len() == 1 && a.mm.is_none()
                && super::model::ced_on() && a.done_prompt + n == save_at;
            let lg = run(&mut ctrl, &mut control_ids, serial, a.done_prompt, &mut pc, &mut stores, a.store, ids, reset, a.done_prompt + n == a.prompt.len(), &ck, vis, remote_vis_meta, bridge, resume, rules, image_end);
            a.done_prompt += n;
            if disk && rules.should_save(a.done_prompt, a.prompt.len(), a.fork_at) {
                ctrl.send(&json!({"op": "save", "store": a.store, "encoder": rules.encoder}));
                pc_save(&m, &mut pc, &mut stores, a.store, rules.endpoint());
            }
            if a.done_prompt == a.prompt.len() {
                if bank.eligible(a.prompt.len(), a.mm.is_some() && a.picture.is_none()) {
                    // Admission ages are leader-local. Send the slot in the
                    // existing message, without another synchronization.
                    let slot = bank.select(&stores, a.store);
                    let keep = rules.encoder || (half && !strict && a.picture.is_some());
                    ctrl.send(&json!({"op": "snapshot", "store": a.store, "n": a.done_prompt, "slot": slot, "encoder": keep}));
                    bank.save(&m, &mut stores, a.store, a.done_prompt, slot, Some(&lg), keep);
                    stores[a.store].sealed_picture = a.picture.take();
                }
                let pos = stores[a.store].seq.pos;
                a.out.push(sample(&lg, a.temp, a.seed, pos));
                a.t_first = Some(Instant::now());
            }
            if share != 0 {
                prefill_share::finish(&m, &mut pc, &mut stores, &mut ctrl, &mut active, lead, &followers, n, &lg, share);
            }
            let a = &mut active[lead];
            crate::rtorch::Cuda::synchronize(0);
            a.prefill_ms += t.elapsed().as_secs_f64() * 1e3;
            (last_pf_ms, dec_since_pf_ms) = (t.elapsed().as_secs_f64() * 1e3, 0.0);
            if std::env::var("DS41_PREFILL_STATS").is_ok_and(|v| v == "1") {
                let (ar, af) = super::mem::alloc_stats();
                eprintln!("[ds41-serve] prefill chunk of {n} rows (last {}): {:.1} ms (allocator retries {ar}, cudaFree {af})", a.done_prompt == a.prompt.len(), t.elapsed().as_secs_f64() * 1e3);
            }
        }
        // ---- one decode step of every decoding sequence, batched (ascending store index on every rank)
        let t_dec = Instant::now();
        let mut dec: Vec<(usize, usize)> = Vec::new();   // (store, active index)
        for (i, a) in active.iter().enumerate() {
            if a.cancelled || kv_blocked[i] || a.done_prompt < a.prompt.len() || a.out.is_empty() || a.out.len() >= a.max_new { continue; }
            let last = *a.out.last().unwrap();
            if eos.contains(&last) || a.stop_ids.contains(&last) { continue; }
            dec.push((a.store, i));
        }
        if !dec.is_empty() && spec && dec.len() <= spec_max_batch() {
            // DSpark: draft for every decoding sequence, verify the confident prefix of each in one batch, commit
            dec.sort();
            let sidx: Vec<usize> = dec.iter().map(|d| d.0).collect();
            let toks: Vec<i64> = dec.iter().map(|d| *active[d.1].out.last().unwrap()).collect();
            let temps: Vec<f32> = dec.iter().map(|d| active[d.1].temp).collect();
            let seeds: Vec<u64> = dec.iter().map(|d| active[d.1].seed).collect();
            // draft budgets: what the request and the sequence's capacity still allow
            let rooms: Vec<usize> = dec.iter().map(|&(st, i)| {
                let a = &active[i];
                (a.max_new - a.out.len()).saturating_sub(1).min((stores[st].seq.cap - stores[st].seq.pos - 1).max(0) as usize)
            }).collect();
            let t_round_wall = Instant::now();
            let t_round = spec_log_path.as_ref().map(|_| t_round_wall);
            let local = ctrl_local_on();
            let mut pattern_draft = false;
            let mut origins = [""; super::repeat::pack::STREAMS];
            let stable = if super::repeat::enabled() {
                super::repeat::budget(&temps, inv_rows().min(spec_max_rows()), m.c.window as usize, super::lookup::lookup_fast_max())
            } else { None };
            let mut horizon = None;
            let mut partial = None;
            let mut sized_copy = false;
            let mut fastpath = if let Some(cap) = stable {
                let limit = inv_rows().min(spec_max_rows());
                let wider = if super::repeat::batch_on() {
                    super::repeat::pack::cap(tp.world, dec.len(), limit, m.c.window as usize,
                        super::lookup::lookup_fast_max(), warm_copy).filter(|&n| n > cap)
                } else { None };
                let mut all = stable_drafts(&mut stores, &active, &dec, &rooms, m.c.vocab,
                    wider.unwrap_or(cap), stop_dec.as_ref(), patterns.as_ref(), &mut origins,
                    &mut horizon, &mut partial);
                if wider.is_some() {
                    if let Some((ds, cs)) = all.as_mut() {
                        let widths = super::repeat::pack::choose(tp.world, cs, &rooms, limit, spec_calib(0.), warm_copy);
                        sized_copy = widths.is_some();
                        super::repeat::pack::trim(ds, cs, &widths.unwrap_or([cap; 4]));
                    } else if let Some((ds, cs)) = partial.as_mut() {
                        super::repeat::pack::trim(ds, cs, &[cap; 4]);
                    }
                }
                all
            } else if let Some(pack) = keyed_proposal(
                &mut stores, &active, &dec, &temps, &rooms, m.c.vocab,
                m.c.window as usize, tp.world, warm_copy, stop_dec.as_ref(), patterns.as_ref(), &mut origins,
            ) {
                sized_copy = true;
                static USED: std::sync::Once = std::sync::Once::new();
                USED.call_once(|| eprintln!("[ds41-keyed] using sampled prompt proposal with target-position keys"));
                Some(pack)
            } else {
                try_lookup_fastpath(&mut stores, &sidx, &toks, &rooms, &temps, m.c.vocab, m.c.window as usize, m.expert_cache.is_some())
                .or_else(|| {
                    let patterns = patterns.as_ref()?;
                    let batch = sidx.len();
                    if batch > patterns.batch || temps.iter().any(|&t| t != 0.0)
                        || sidx.iter().any(|&st| stores[st].lookup_idx.fp_cooldown != 0)
                        || !super::lookup::fastpath_on() || !super::lookup::prompt_lookup_on()
                        || super::spec::rs_on() || super::spec::stats_on() || super::spec::ranks_on()
                        || std::env::var_os("DS41_SPEC_MIN_P").is_some() {
                        return None;
                    }
                    // Stay within the pre-warmed invariant shapes. Multi
                    // attention groups whole sequences, each of at most 16
                    // rows, to retain the short-query reduction for all.
                    let stable = if batch == 1 && super::kern::inv_attn_split_on() { inv_rows() } else { 16 };
                    let share = inv_rows().min(spec_max_rows()) / batch;
                    let limit = stable.min(share).min(m.c.window as usize).saturating_sub(1)
                        .min(super::lookup::lookup_fast_max());
                    let mut ds = Vec::with_capacity(batch);
                    let mut cs = Vec::with_capacity(batch);
                    for (b, &(_, i)) in dec.iter().enumerate() {
                        // All or nothing, including late joiners and small
                        // remaining budgets. No change to MTP's batch shape.
                        let (mut d, mut c) = patterns.draft(&active[i].out, limit.min(rooms[b]))?;
                        if let (Some(table), Some(cursor)) = (&stop_dec, &active[i].stop_text) {
                            let _ = cursor.bound(table, &mut d, &mut c);
                        }
                        ds.push(d);
                        cs.push(c);
                    }
                    pattern_draft = true;
                    Some((ds, cs))
                })
            };
            let is_fastpath = fastpath.is_some();
            if stable.is_some() && sidx.len() == 1 {
                if let Some((ds, cs)) = fastpath.as_mut() {
                    let mode = super::repeat::rate_mode();
                    // A stop recognized inside the unverified text is a
                    // planning hint only. Never reduce the real room or
                    // commit anything until the target accepts it.
                    static HORIZON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let price_stop = mode == 3 && *HORIZON.get_or_init(||
                        std::env::var("DS41_LOOKUP_HORIZON").as_deref() == Ok("1"));
                    let left = if price_stop {
                        horizon.map_or(rooms[0], |n: usize| n.saturating_sub(1).min(rooms[0]))
                    } else { rooms[0] };
                    let terminal = price_stop && horizon == Some(cs[0].len() + 1);
                    if let Some(n) = super::repeat::width_to(tp.world, &cs[0], left, spec_calib(0.), mode, terminal) {
                        ds[0].truncate(n);
                        cs[0].truncate(n);
                        sized_copy = true;
                    }
                }
            }
            let limit = if !is_fastpath && super::spec_tail::enabled() {
                super::spec_tail::short_limit(&rooms, m.c.dspark_block as usize)
            } else { None };
            let lookup_ms = t_round_wall.elapsed().as_secs_f64() * 1e3;
            let lookup_fastpath_host_ms = t_round.map(|_| lookup_ms);
            let cost_override = if super::tree::spec_phys().is_none() && spec_cost_online_on() && !(sidx.len() == 1 && spec_cost_b1().is_some()) {
                Some(online_cost.current())
            } else {
                None
            };
            let mut msg = if local {
                let stops: Vec<Vec<i64>> = dec.iter().map(|&(_, i)| eos.iter().chain(&active[i].stop_ids).copied().collect()).collect();
                json!({"op": "sdraft", "stores": sidx, "toks": toks, "temps": temps, "seeds": seeds, "rooms": rooms, "stops": stops})
            } else {
                json!({"op": "sdraft", "stores": sidx, "toks": toks, "temps": temps, "seeds": seeds})
            };
            if let Some(n) = limit {
                msg["draft_limit"] = json!(n);
            }
            if let Some((ref d, ref c)) = fastpath {
                msg["fastpath"] = json!({"d": d, "c": c});
                if sized_copy { msg["sized_copy"] = json!(true); }
            }
            if local {
                // Non-local control sends complete trees later. Under local
                // control the peers need just the proposed ids, no scores.
                if let Some((offers, _)) = &partial { msg["offers"] = json!(offers); }
            }
            if let Some((cb, cs, cr)) = cost_override {
                msg["cost"] = json!([cb, cs, cr]);
            }
            ctrl.send(&msg);
            let mut draft_timing = t_round.map(|_| SpecDraftTiming::default());
            let (mut drafts, mut confs, mut branches) = spec_draft_branches(&m, &mut stores, &sidx, &toks, &temps, &seeds, fastpath, limit, draft_timing.as_mut());
            let t_plan_wall = Instant::now();
            let mut trees = plan_verify_trees(&mut stores, &sidx, &toks, &mut drafts, &mut confs, &mut branches, &rooms, &temps, m.c.vocab, m.c.window as usize, is_fastpath, cost_override, sized_copy);
            let mixed = if let Some((ids, scores)) = partial {
                let lanes = super::repeat::blend(&mut trees, &ids, &rooms, &temps, m.c.vocab,
                                                  inv_rows().min(spec_max_rows()), m.c.window as usize);
                for (i, mut c) in scores.into_iter().enumerate() {
                    if lanes & (1 << i) != 0 {
                        c.truncate(trees[i].len() - 1);
                        confs[i] = c;
                        branches[i] = None;
                    }
                }
                lanes
            } else { 0 };
            let mut trimmed = 0usize;
            if can_trim_terminal(&trees) {
                for (t, &(_, i)) in trees.iter_mut().zip(&dec) {
                    trimmed += super::spec_tail::trim(t, &eos, &active[i].stop_ids);
                }
            }
            let grid_removed = warm_widths.fit(&mut trees, stores[sidx[0]].seq.pos as usize);
            let tree_ms = t_plan_wall.elapsed().as_secs_f64() * 1e3;
            // Keep separate, non-overlapping spans in the per-round trace.
            // The public planning metric includes host-side proposal work
            // before sdraft, without counting the exchange or GPU draft.
            let plan_host_ms = t_round.map(|_| tree_ms);
            let plan_host_ms_val = lookup_ms + tree_ms;
            if !local || ctrl_check_on() {
                let rows: Vec<&Vec<i64>> = trees.iter().map(|t| &t.ids).collect();
                let parents: Vec<&Vec<i32>> = trees.iter().map(|t| &t.parents).collect();
                let depths: Vec<&Vec<i32>> = trees.iter().map(|t| &t.depths).collect();
                ctrl.send(&json!({"op": "sverify", "stores": sidx, "rows": rows, "parents": parents, "depths": depths}));
            }
            let t_verify = t_round.map(|_| Instant::now());
            let (lg_loc, sp) = spec_verify_trees(&m, &mut stores, &sidx, &trees);
            // (lg: the full logits when needed, else the slice, which only verify_tokens reads)
            let lg = if verify_need_full() { m.logits_full(&lg_loc) } else { lg_loc.shallow_clone() };
            let nr: Vec<usize> = trees.iter().map(|t| t.len()).collect();
            let yv = verify_split_on().then(|| verify_tokens(&m, &lg_loc, &sp, &nr, &temps, &seeds));
            // Preserve the legacy `ms` boundary used by bench/ds41/spec_rounds.py.
            let round_ms_val = t_round_wall.elapsed().as_secs_f64() * 1e3;
            let round_ms = t_round.map(|_| round_ms_val);
            decode_rounds_total += 1;
            decode_round_secs_total += round_ms_val * 1e-3;
            decode_plan_host_secs_total += plan_host_ms_val * 1e-3;
            if plan_host_ms_val > decode_plan_host_max_ms {
                decode_plan_host_max_ms = plan_host_ms_val;
            }
            if decode_rounds_total == 1 {
                decode_round_ewma_ms = round_ms_val;
                decode_plan_host_ewma_ms = plan_host_ms_val;
            } else {
                decode_round_ewma_ms = decode_round_ewma_ms * 0.95 + round_ms_val * 0.05;
                decode_plan_host_ewma_ms = decode_plan_host_ewma_ms * 0.95 + plan_host_ms_val * 0.05;
            }
            let nrows: usize = nr.iter().sum();
            inv_rows_check(nrows);
            let mut keep = Vec::new();
            let mut paths = Vec::new();
            let dq = m.draft_q.borrow_mut().take();
            for (b, &(_, i)) in dec.iter().enumerate() {
                let a = &mut active[i];
                let tree = &trees[b];
                let (off, d) = (sp.offs[b], tree.len() - 1);
                // sampled sequences under DS41_SPEC_RS: the rejection-sampling verdict of every row (spec::rs_tokens)
                let ys = match &dq {
                    Some(q) if a.temp > 0.0 && super::spec::rs_on() => Some(m.rs_tokens(&lg.narrow(0, off, d as i64 + 1), &q.select(1, b as i64), &tree.ids[1..], a.temp, a.seed, sp.p0[b])),
                    _ => None,
                };
                let (path, emit) = if let (None, Some(v)) = (&ys, &yv) {
                    // (the rule the other ranks apply under DS41_CTRL_LOCAL)
                    let stops: Vec<i64> = eos.iter().chain(&a.stop_ids).copied().collect();
                    super::tree::accept_tree_path(tree, &v[off as usize..], &stops)
                } else {
                    let stops: Vec<i64> = eos.iter().chain(&a.stop_ids).copied().collect();
                    let row_ys: Vec<i64> = (0..tree.len()).map(|u| match &ys {
                        Some(v) if u < v.len() => v[u],
                        _ => sample(&lg.narrow(0, off + u as i64, 1), a.temp, a.seed, sp.p0[b] + tree.depths[u] as i64 + 1),
                    }).collect();
                    super::tree::accept_tree_path(tree, &row_ys, &stops)
                };
                let k = path.len() - 1;
                a.rounds += 1;
                a.drafted += d;
                a.accepted += k;
                if let (Some(q), Some(v)) = (&dq, &yv) {
                    if super::spec::ranks_on() {
                        super::spec::spec_ranks(&lg.narrow(0, off, d as i64 + 1), &q.select(1, b as i64), &tree.ids[1..], &v[off as usize..off as usize + d], a.temp,
                                                super::spec::rs_draft_seed(a.seed, a.temp, sp.p0[b]), sp.p0[b], k);
                    }
                }
                if let Some(q) = &dq {
                    super::spec::spec_stats(&lg.narrow(0, off, d as i64 + 1), &q.select(1, b as i64), &tree.ids[1..], a.temp,
                                            super::spec::rs_draft_seed(a.seed, a.temp, sp.p0[b]), sp.p0[b], k);
                }
                a.out.extend(emit);
                keep.push(k as i64 + 1);
                paths.push(path);
            }
            let verify_sample_host_ms = t_verify.map(|t| t.elapsed().as_secs_f64() * 1e3);
            if !local || ctrl_check_on() { ctrl.send(&json!({"op": "scommit", "keep": keep, "paths": paths})); }
            let t_commit = t_round.map(|_| Instant::now());
            spec_commit_paths(&m, &mut stores, sp, &paths);
            let wall_ms = t_round_wall.elapsed().as_secs_f64() * 1e3;
            for b in 0..sidx.len() {
                let st = &mut stores[sidx[b]];
                if is_fastpath || (mixed as usize) & (1usize << b) != 0 {
                    st.lookup_idx.observe_fastpath((keep[b] - 1).max(0) as usize, nr[b].saturating_sub(1), temps[b]);
                } else {
                    st.lookup_idx.tick_non_fastpath();
                }
            }
            if spec_cost_online_on() && !is_fastpath {
                online_cost.observe(dec.len(), nrows, wall_ms);
            }
            if let (Some(path), Some(t), Some(draft)) = (&spec_log_path, t_commit, draft_timing) {
                // Rank 0 host wall times include existing waits. Commit ends when the local call returns.
                // plan_host_ms includes prompt lookup extension/branch planning, and verify_sample_host_ms
                // includes acceptance and any enabled diagnostics. The shared timings repeat for each sequence.
                let commit_host_ms = t.elapsed().as_secs_f64() * 1e3;
                let f = spec_log_file.get_or_insert_with(|| {
                    std::fs::OpenOptions::new().create(true).append(true).open(path).expect("DS41_SPEC_LOG")
                });
                let ts = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |x| x.as_millis() as u64);
                for b in 0..dec.len() {
                    let a = &active[dec[b].1];
                    let delta = branches[b].as_ref()
                        .filter(|br| br.raw_margin && !is_fastpath && a.temp == 0. && dec.len() == 1)
                        .and_then(|br| root_sibling_delta(&trees[b], *br.alt_toks.first()?, m.c.vocab,
                            keep[b] - 1, a.out.last().copied(), &eos, &a.stop_ids));
                    let _ = writeln!(f, "{}", json!({
                        "root_sibling_delta": delta,
                        "t": temps[b], "conf": confs[b], "d": nr[b] - 1, "k": keep[b] - 1,
                        "b": dec.len(), "rows": nrows, "ms": round_ms, "ts": ts,
                        "margin_raw": branches[b].as_ref().is_some_and(|br|br.raw_margin),
                        "fork": !trees[b].is_chain(),
                        "pattern_draft": pattern_draft || (is_fastpath && origins.get(b) == Some(&"series")),
                        "sized_copy": sized_copy,
                        "stable_source": if (is_fastpath && (stable.is_some() || sized_copy)) || (mixed as usize) & (1usize << b) != 0 { Some(origins[b]) } else { None },
                        "partial_copy": (mixed as usize) & (1usize << b) != 0,
                        "draft_limit": limit, "terminal_rows_removed": trimmed, "grid_rows_removed": grid_removed,
                        "store": sidx[b], "round": active[dec[b].1].rounds,
                        "lookup_fastpath": draft.lookup_fastpath, "lookup_fastpath_host_ms": lookup_fastpath_host_ms,
                        "draft1_host_ms": draft.draft1_host_ms, "chain2_host_ms": draft.chain2_host_ms,
                        "chain2_batch": draft.chain2_batch, "plan_host_ms": plan_host_ms,
                        "verify_sample_host_ms": verify_sample_host_ms, "commit_host_ms": commit_host_ms,
                    }));
                }
            }
        } else if !dec.is_empty() {
            dec.sort();
            let sidx: Vec<usize> = dec.iter().map(|d| d.0).collect();
            let ids: Vec<i64> = dec.iter().map(|d| *active[d.1].out.last().unwrap()).collect();
            ctrl.send(&json!({"op": "dec", "stores": sidx, "ids": ids}));
            inv_rows_check(sidx.len());
            let lg = step_batch(&m, &mut stores, &sidx, &ids);
            for (k, &(st, i)) in dec.iter().enumerate() {
                let pos = stores[st].seq.pos;
                let a = &mut active[i];
                a.out.push(sample(&lg.narrow(0, k as i64, 1), a.temp, a.seed, pos));
            }
        }
        if !dec.is_empty() { step_stats(t_loop, t_dec, dec.len()); dec_since_pf_ms += t_dec.elapsed().as_secs_f64() * 1e3; }
        // ---- deltas, stop conditions, retirement
        let mut i = 0;
        while i < active.len() {
            let a = &mut active[i];
            let mut finished = a.cancelled;
            // (only the tokens of this iteration: the ones already sent were checked when they arrived)
            if let Some(e) = a.out[a.sent..].iter().position(|t| eos.contains(t) || a.stop_ids.contains(t)) { a.out.truncate(a.sent + e + 1); finished = true; }
            if a.out.len() >= a.max_new { a.out.truncate(a.max_new); finished = true; }
            if let (Some(table), Some(cursor)) = (&stop_dec, &mut a.stop_text) {
                if let Some(used) = cursor.advance(table, &a.out[a.sent..]) {
                    // Only shorten this reply. Store history must continue to
                    // describe the real verified KV prefix on every rank.
                    a.out.truncate(a.sent + used);
                    finished = true;
                }
            }
            if a.out.len() > a.sent {
                conns.send(a.conn, &reply_delta(&a.id, &a.out, a.sent, a.hit));
                a.sent = a.out.len();
            }
            if !finished { i += 1; continue; }
            if a.restore.is_some() || a.vis_gate.is_some() { i += 1; continue; }   // let an async restore/vision finish first
            let a = active.remove(i);
            if vis_rank != 0 && !a.mm_sent.is_empty() {
                ctrl.send_to(vis_rank, &json!({"op": "vis_clear", "req": a.mm_uid}), &[]);
            }
            if super::model::profiling() {
                let mut p = super::model::take_prof();
                p.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap());
                eprintln!("[ds41-serve] profile (ms): {}", p.iter().map(|(n, ms)| format!("{n} {ms:.1}")).collect::<Vec<_>>().join(", "));
                if let Some(s) = super::kern::take_moe_stats() { eprintln!("[ds41-serve] moe: {s}"); }
            }
            // the store keeps its state: history (every id run through the model) always equals the committed positions,
            // also after a cancel mid-prompt, so a later request extending it continues exactly
            stores[a.store].busy = false;
            let total = a.t_queue.elapsed().as_secs_f64() * 1e3;
            eprintln!("[ds41-serve] request: prompt {} tokens{}, prefix {} from {}{}, prefill {:.0} ms, TTFT {:.0} ms, {} tokens out; {}",
                a.prompt.len(), a.mm.as_ref().map_or(String::new(), |x| format!(" ({} images, {} image tokens encoded in {:.0} ms)", x.items.len(), x.encoded_tokens, x.encode_ms)),
                a.hit, a.src, if a.fork_at != usize::MAX { format!(", fork checkpoint at {}", a.fork_at) } else { String::new() },
                a.prefill_ms, a.t_first.map_or(0.0, |t| (t - a.t_queue).as_secs_f64() * 1e3), a.out.len(), super::mem::brief());
            let decode_ms = a.t_first.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
            conns.send(a.conn, &json!({"id": a.id, "done": true, "token_ids": a.out, "cancelled": a.cancelled,
                "queue_ms": a.queue_ms, "prefill_ms": a.prefill_ms, "decode_ms": decode_ms, "total_ms": total,
                "prefix_hit_tokens": a.hit, "rounds": if a.rounds > 0 { a.rounds } else { a.out.len() }, "accepted_drafts": a.accepted, "drafted_tokens": a.drafted,
                "mm_encode_ms": a.mm.as_ref().map(|x| x.encode_ms), "mm_encoded_tokens": a.mm.as_ref().map(|x| x.encoded_tokens)}));
        }
    }
}

#[cfg(test)]
mod admission_tests {
    use super::*;

    #[test]
    fn sibling_diagnostic_matches_actual_greedy_tree_acceptance() {
        use super::super::tree::{VerifyTree, accept_tree_path};
        let chain = VerifyTree::chain(vec![0, 1, 2]);
        let fork = VerifyTree { ids: vec![0, 1, 3], parents: vec![-1, 0, 0], depths: vec![0, 1, 1] };
        for stops in [vec![], vec![1], vec![2], vec![3]] {
            for root in 0..5 {
                for child in 0..5 {
                    let (a, emit) = accept_tree_path(&chain, &[root, child, 4], &stops);
                    let (b, _) = accept_tree_path(&fork, &[root, child, 0], &stops);
                    for (eos, end) in [(&stops[..], &[][..]), (&[][..], &stops[..])] {
                        assert_eq!(root_sibling_delta(&chain, 3, 5, a.len() as i64 - 1,
                            emit.last().copied(), eos, end), Some(b.len() as i8 - a.len() as i8));
                    }
                }
            }
        }
        for id in [-1, 1, 5] {
            assert_eq!(root_sibling_delta(&chain, id, 5, 0, Some(3), &[], &[]), None);
        }
        assert_eq!(root_sibling_delta(&fork, 3, 5, 0, Some(3), &[], &[]), None);
    }

    #[test]
    fn prefix_hit_only_on_first_nonempty_reply() {
        let id = json!("req");
        let out = [7, 12, 42];
        assert_eq!(reply_delta(&id, &out[..1], 0, 0), json!({"id": "req", "delta": [7]}));
        assert_eq!(reply_delta(&id, &out[..2], 0, 482),
                   json!({"id": "req", "delta": [7, 12], "prefix_hit_tokens": 482}));
        assert_eq!(reply_delta(&id, &out, 2, 482), json!({"id": "req", "delta": [42]}));
    }

    fn fit_probe(sizes: &[usize]) -> Vec<super::super::tree::VerifyTree> {
        sizes.iter().enumerate().map(|(stream, &n)| {
            super::super::tree::VerifyTree::chain((0..n as i64).map(|i| 128 * stream as i64 + i).collect())
        }).collect()
    }

    #[test]
    fn unplanned_copy_and_seven_lane_shapes_keep_all_roots() {
        let plan: HashSet<_> = (1..=32).chain((34..=48).step_by(2)).chain([64]).collect();
        let grid = WarmWidths::new(&plan, true);
        for (before, after) in [
            (vec![16,16,16,6], vec![14,14,14,6]),
            (vec![6,3,6,6,6,6,6], vec![6,3,6,6,6,6,5]),
        ] {
            let mut t = fit_probe(&before);
            let orig = t.clone();
            assert_eq!(grid.fit(&mut t, 0), before.iter().sum::<usize>() - after.iter().sum::<usize>());
            assert_eq!(t, fit_probe(&after));
            assert_eq!(grid.fit(&mut t, 1), 0);
            for disabled in [WarmWidths::new(&plan, false),WarmWidths::new(&HashSet::new(), true)] {
                let mut copy = orig.clone();
                assert_eq!(disabled.fit(&mut copy, 0), 0);
                assert_eq!(copy, orig);
            }
        }
    }

    #[test]
    fn wide_chain_grid_retains_only_valid_prefixes() {
        for wide in [false,true] {
            let mut plan: HashSet<_> = (1..=32).collect();
            if wide {
                plan.extend((34..=48).step_by(2));
                plan.insert(64);
            }
            let grid = WarmWidths::new(&plan, true);
            for n in 1usize..=65 {
                let want = if n>64 { n } else { (1..=n).rfind(|v| plan.contains(v)).unwrap() };
                for b in 1..=n.min(8) {
                    let sizes: Vec<_> = (0..b).map(|i| n / b + usize::from(i < n % b)).collect();
                    let old = fit_probe(&sizes);
                    for seed in [0,9,usize::MAX] {
                        let mut now = old.clone();
                        assert_eq!(grid.fit(&mut now, seed), n - want);
                        assert_eq!(now.iter().map(|t| t.len()).sum::<usize>(),want);
                        for (a,c) in old.iter().zip(&now) {
                            assert!(c.len() >= 1 && a.ids.starts_with(&c.ids));
                            assert!(a.parents.starts_with(&c.parents) && a.depths.starts_with(&c.depths));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn branch_skipped_and_stop_never_restored() {
        let plan: HashSet<_> = (1..=32).chain([48,64]).collect();
        let grid = WarmWidths::new(&plan, true);
        let mut t = fit_probe(&[16,16,16,16]);
        assert_eq!(super::super::spec_tail::trim(&mut t[3],&[],&[128*3+6]),10);
        assert_eq!(grid.fit(&mut t,3),6);
        assert_eq!(t,fit_probe(&[14,14,14,6]));
        let mut branch = fit_probe(&[21,14]);
        branch[0].parents[20]=14;
        branch[0].depths[20]=15;
        let saved = branch.clone();
        assert_eq!(grid.fit(&mut branch,7),0);
        assert_eq!(branch,saved);
        let mut last = fit_probe(&[1,15,17]);
        assert_eq!(grid.fit(&mut last,2),1);
        assert_eq!(last,fit_probe(&[1,15,16]));
    }

    #[test]
    fn warm_copy_fills_only_missing_totals() {
        let ready: HashSet<usize> = (1..=24).collect();
        for limit in [0, 8, 9, 23, 24] {
            assert!(missing_copy_totals(&ready, limit, false).is_empty());
        }
        assert_eq!(missing_copy_totals(&ready, 25, false), [25]);
        assert_eq!(missing_copy_totals(&ready, 33, false), (25..=32).collect::<Vec<_>>());
        let tp3 = (1..=32).chain((34..=48).step_by(2)).collect();
        assert_eq!(missing_copy_totals(&tp3, 32, true), [64]);
        assert!(missing_copy_totals(&tp3, 32, false).is_empty());
    }

    #[test]
    fn reserve_ordinary_rows_separately_from_deferred_chains() {
        // The startup graph for [1, 0]..[8, 0] belongs to deferred
        // chains. Only the ordinary 9-row key can be reused by a batch.
        let mut items: Vec<_> = (2..=32).map(|n| Warm::Rows(vec![n - 1, 1])).collect();
        items.extend((2..=4).map(Warm::Draft));
        items.push(Warm::Rows(vec![8, 8, 8, 8]));
        assert_eq!(warm_reserve(&items, HashSet::from([9]), |_| true), 36);
        assert_eq!(warm_reserve(&items, (1..=9).collect(), |_| false), 26);
        items.push(Warm::Chain2(2));
        assert_eq!(warm_reserve(&items, HashSet::from([9]), |b| b == 4), 35);
        assert_eq!(warm_reserve(&[], HashSet::new(), |_| true), 0);
    }


    #[test]
    fn wide_lookup_respects_stable_rows_and_window() {
        for n in 1..=129 {
            assert_eq!(eager_chain(n, 128, 0), (33..=128).contains(&n));
            assert_eq!(eager_chain(n, 128, 32), (33..=128).contains(&n));
            assert_eq!(eager_chain(n, 128, 64), (65..=128).contains(&n));
        }
    }

    fn fit_caps(caps: &'static [i64]) -> impl Fn(usize, i64) -> Option<Vec<usize>> {
        move |s, need| (need <= caps[s]).then(Vec::new)
    }

    #[test]
    fn admission_skips_blocked_head_for_a_smaller_request() {
        let waits = [10.0, 20.0, 30.0];
        let needs = [1000, 100, 50];
        let free = [0usize, 1];
        let p = pick_admission(&waits, &needs, 2000.0, |_| free.to_vec(), fit_caps(&[100, 200])).unwrap();
        assert_eq!(p, AdmissionPlan { queue_idx: 1, store: 0, need: 100, evictions: vec![] });
    }

    #[test]
    fn admission_affinity_prefers_matching_domain_respects_prefix_and_aging() {
        let fp_code_a = token_fingerprint(&[101, 102, 103, 104, 105, 106, 107, 108]);
        let fp_code_b = token_fingerprint(&[101, 102, 103, 104, 105, 106, 207, 208]);
        let fp_prose  = token_fingerprint(&[901, 902, 903, 904, 905, 906, 907, 908]);
        let sim_code = fp_jaccard_milli(&fp_code_a, &fp_code_b);
        let sim_prose = fp_jaccard_milli(&fp_code_a, &fp_prose);
        assert!(sim_code > sim_prose * 2, "expected higher code-code similarity: {sim_code} vs {sim_prose}");

        // Head is prose (qi=0, fresh wait=100ms < 2000ms), qi=1 is code (high affinity) -> admits qi=1.
        let p = pick_admission_ranked(
            &[100.0, 50.0], &[10, 10], 2000.0,
            Some(&[sim_prose, sim_code]), |_| false,
            |_| vec![0], |_, _| Some(vec![]),
        ).unwrap();
        assert_eq!(p.queue_idx, 1);

        // Prefix hit (flag=1) always beats pure affinity (flag=0).
        let p_hit = pick_admission_ranked(
            &[100.0, 50.0], &[10, 10], 2000.0,
            Some(&[sim_prose, sim_code]), |i| i == 0,
            |_| vec![0], |_, _| Some(vec![]),
        ).unwrap();
        assert_eq!(p_hit.queue_idx, 0);

        // Once head ages past aging_ms, strict FIFO wins (starvation-free).
        let p_aged = pick_admission_ranked(
            &[2500.0, 50.0], &[10, 10], 2000.0,
            Some(&[sim_prose, sim_code]), |_| false,
            |_| vec![0], |_, _| Some(vec![]),
        ).unwrap();
        assert_eq!(p_aged.queue_idx, 0);
    }

    #[test]
    fn lazy_admission_matches_exhaustive_prefix_priority() {
        // Enumerate every blocked/prefix pattern and multiple affinity ties.
        for mask in 0..4096usize {
            let fit = |i: usize| mask & (1 << i) != 0;
            let hit = |i: usize| mask & (16 << i) != 0;
            let a: [u32; 4] = std::array::from_fn(|i| ((mask >> (8 + i)) & 1) as u32);
            let expected = (0..4).filter(|&i| fit(i))
                .min_by_key(|&i| (!hit(i), std::cmp::Reverse(a[i]), i));
            let got = pick_admission_ranked(
                &[1.; 4], &[1; 4], 2., Some(&a), hit,
                |i| vec![i], |i, _| fit(i).then(Vec::new),
            );
            assert_eq!(got.map(|p| p.queue_idx), expected);
        }
        let p = pick_admission_ranked(
            &[1.; 3], &[1; 3], 2., Some(&[0, 2, 1]),
            |i| { assert_eq!(i, 1); true },
            |_| vec![0], |_, _| Some(vec![]),
        );
        assert_eq!(p.unwrap().queue_idx, 1);
    }

    #[test]
    fn admission_never_skips_an_aged_head() {
        let waits = [2500.0, 20.0];
        let needs = [1000, 50];
        assert!(pick_admission(&waits, &needs, 2000.0, |_| vec![0], fit_caps(&[200])).is_none());
        assert_eq!(pick_admission(&[1999.9, 20.0], &needs, 2000.0, |_| vec![0], fit_caps(&[200])).unwrap().queue_idx, 1);
    }

    #[test]
    fn admission_uses_store_preference_order_and_reports_evictions() {
        let waits = [1.0];
        let needs = [500];
        let order = |_qi: usize| vec![1usize, 0];
        let fit = |s: usize, need: i64| match (s, need) { (1, 500) => Some(vec![0]), (0, 500) => None, _ => None };
        let p = pick_admission(&waits, &needs, 2000.0, order, fit).unwrap();
        assert_eq!(p, AdmissionPlan { queue_idx: 0, store: 1, need: 500, evictions: vec![0] });
        assert!(pick_admission(&[], &[], 2000.0, order, fit).is_none());
        assert!(pick_admission(&[1.0], &[500, 1], 2000.0, order, fit).is_none());
    }

    #[test]
    fn shared_seg_prefix_counts_matching_leading_segments() {
        assert_eq!(shared_seg_prefix(&[10, 20, 30, 40], &[10, 20, 99, 40]), 2);
        assert_eq!(shared_seg_prefix(&[], &[10, 20]), 0);
        assert_eq!(shared_seg_prefix(&[1, 2, 3], &[1, 2, 3]), 3);
    }

    #[test]
    fn online_cost_model_adapts_to_long_context_and_clamps_outliers() {
        let mut m = OnlineCostModel::new((28.0, 1.0, 2.8));
        assert_eq!(m.current(), (28.0, 1.0, 2.8));
        for i in 0..30 {
            let r = 4 + (i % 9);
            let ms = 40.0 + 1.0 + 2.8 * r as f64;
            m.observe(1, r, ms);
        }
        let (b, s, r) = m.current();
        assert!(b > 35.0 && b < 42.0, "base should adapt toward 40.0, got {b}");
        assert_eq!(s, 1.0);
        assert!(r > 2.3 && r < 3.4, "row should remain stable near 2.8, got {r}");
        for _ in 0..20 {
            m.observe(1, 5, 9999.0);
            m.observe(1, 5, 1.0);
        }
        assert!(m.current().0 <= 28.0 * 1.85 + 0.01);
    }

    #[test]
    fn spec_row_step_amortizes_across_wide_high_confidence_drafts() {
        // 8 sequences, each with 6 drafts: 32 rows uses 24 drafts (3 per seq); remaining 24 drafts decide crossing.
        // High-confidence tail (0.98) can amortize a 20 ms step cost and beat the 32-row rate.
        let p_hi: Vec<Vec<f64>> = (0..8).map(|_| vec![0.99, 0.99, 0.99, 0.98, 0.98, 0.98]).collect();
        let d_hi = choose_drafts_with(&p_hi, 28.0, 1.0, 2.8, 64, 32, 20.0);
        assert!(8 + d_hi.iter().sum::<usize>() > 32, "high-confidence batch should cross 32 rows, got {d_hi:?}");

        // Mid-confidence tail after 32 rows (0.80: beats linear row rate 0.253, but cannot amortize a 30 ms step).
        let p_lo: Vec<Vec<f64>> = (0..8).map(|_| vec![0.99, 0.99, 0.99, 0.80, 0.78, 0.76]).collect();
        let d_lo = choose_drafts_with(&p_lo, 28.0, 1.0, 2.8, 64, 32, 30.0);
        assert_eq!(8 + d_lo.iter().sum::<usize>(), 32, "low-confidence tail must stay at 32 rows, got {d_lo:?}");

        // When step is disabled (INV_ROWS=32 -> step_at=usize::MAX or step_ms=0), linear model applies.
        let d_lin = choose_drafts_with(&p_lo, 28.0, 1.0, 2.8, 64, usize::MAX, 30.0);
        assert!(8 + d_lin.iter().sum::<usize>() > 32, "linear model without step should take >32 rows");
    }

    #[test]
    fn kv_step_needs_separates_prefill_and_decode_hard_soft() {
        // Prefill: never over-request chunk_idle (16384) past the prompt's granule-rounded size.
        assert_eq!(kv_step_needs(0, 0, 8000, 32768, 8192, 256), (8192, 8192));
        assert_eq!(kv_step_needs(4096, 4096, 10000, 32768, 8192, 256), (10240, 10240));
        // Decode with remaining lease room: hard_need is <= current lease while soft_need asks for +8K.
        let (hard, soft) = kv_step_needs(8100, 8000, 8000, 32768, 8192, 256);
        assert_eq!(hard, 8192);
        assert_eq!(soft, 16384);
        // Decode right at granule boundary: hard_need grows by just 1 granule (256), not 8192.
        let (hard2, soft2) = kv_step_needs(8192, 8000, 8000, 32768, 8192, 256);
        assert_eq!(hard2, 8448);
        assert_eq!(soft2, 16384);
    }

    #[test]
    fn adaptive_mix_gives_decoders_a_bounded_share() {
        assert_eq!(mix_share_for(None, true, 0), 0.0);
        assert!((mix_share_for(None, true, 1) - 0.12).abs() < 1e-12);
        assert!((mix_share_for(None, true, 2) - 0.24).abs() < 1e-12);
        assert!((mix_share_for(None, true, 4) - 0.48).abs() < 1e-12);
        assert_eq!(mix_share_for(None, true, 8), 0.5);
        assert_eq!(mix_share_for(Some(0.0), true, 4), 0.0);
        assert_eq!(mix_share_for(Some(0.2), true, 4), 0.2);
        assert_eq!(mix_share_for(None, false, 4), 0.0);
    }

    #[test]
    fn prefill_turn_waits_for_the_decode_share() {
        assert!(pf_turn_allowed(0.0, true, 0.0, 1000.0));
        assert!(pf_turn_allowed(0.2, false, 0.0, 1000.0));
        assert!(!pf_turn_allowed(0.2, true, 249.0, 1000.0));
        assert!(pf_turn_allowed(0.2, true, 250.0, 1000.0));
        assert!(!pf_turn_allowed(0.5, true, 1499.0, 1500.0));
        assert!(pf_turn_allowed(0.5, true, 1500.0, 1500.0));
    }

    #[test]
    fn restore_outcome_keeps_or_resets_the_prefix() {
        assert_eq!(restore_outcome(true, 1024), RestoreOutcome { done_prompt: 1024, hit: 1024, src: "disk" });
        assert_eq!(restore_outcome(false, 1024), RestoreOutcome { done_prompt: 0, hit: 0, src: "cold" });
    }

    #[test]
    fn kv_lease_is_reserved_incrementally() {
        assert_eq!(kv_initial_need(1000, 262144, 2048, 256), 3072);
        assert_eq!(kv_initial_need(1000, 100, 2048, 256), 1280);
        assert_eq!(kv_grow_need(1000, 1000, 10000, 8192, 256), 9216);
        assert_eq!(kv_grow_need(10900, 1000, 10000, 8192, 256), 11008);
        assert_eq!(kv_grow_need(0, 10, 1, 8192, 256), 256);
        let cap = kv_need(1000, 10000, 256);
        for pos in [0i64, 100, 9192, 10999] {
            let g = kv_grow_need(pos, 1000, 10000, 8192, 256);
            assert!(g % 256 == 0 && g <= cap && g >= pos);
        }
    }

    #[test]
    fn admission_keeps_fifo_when_the_head_fits() {
        let waits = [10.0, 20.0];
        let needs = [50, 100];
        let p = pick_admission(&waits, &needs, 2000.0, |_| vec![0], fit_caps(&[1000])).unwrap();
        assert_eq!(p, AdmissionPlan { queue_idx: 0, store: 0, need: 50, evictions: vec![] });
    }

    #[test]
    fn ctrl_agree_lead_interleaved_with_json_and_nofile() {
        raise_nofile_limit();
        assert!(Ctrl::Solo.agree_lead(true));
        assert!(!Ctrl::Solo.agree_lead(false));

        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
        let addr = listener.local_addr().unwrap();
        let cases = [(true, true, true, true), (true, true, false, false), (true, false, true, false), (false, true, true, false)];
        let f1 = std::thread::spawn(move || {
            let s = TcpStream::connect(addr).unwrap();
            s.set_nodelay(true).unwrap();
            let mut c = Ctrl::Follow(BufReader::new(s));
            for (i, &(_, r1, _, _)) in cases.iter().enumerate() {
                assert_eq!(c.recv(), json!({"op": "restore_tick", "i": i}));
                assert_eq!(c.agree_lead(r1), r1);
                assert_eq!(c.recv(), json!({"op": "after", "i": i}));
            }
        });
        let f2 = std::thread::spawn(move || {
            let s = TcpStream::connect(addr).unwrap();
            s.set_nodelay(true).unwrap();
            let mut c = Ctrl::Follow(BufReader::new(s));
            for (i, &(_, _, r2, _)) in cases.iter().enumerate() {
                assert_eq!(c.recv(), json!({"op": "restore_tick", "i": i}));
                assert_eq!(c.agree_lead(r2), r2);
                assert_eq!(c.recv(), json!({"op": "after", "i": i}));
            }
        });
        let (s1, _) = listener.accept().unwrap();
        let (s2, _) = listener.accept().unwrap();
        s1.set_nodelay(true).unwrap();
        s2.set_nodelay(true).unwrap();
        let mut lead = Ctrl::Lead(vec![s1, s2]);
        for (i, &(r0, _, _, expect)) in cases.iter().enumerate() {
            lead.send(&json!({"op": "restore_tick", "i": i}));
            assert_eq!(lead.agree_lead(r0), expect, "case {i}");
            lead.send(&json!({"op": "after", "i": i}));
        }
        f1.join().unwrap();
        f2.join().unwrap();
    }
}
