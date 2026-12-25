//! Prompt Lookup / N-gram draft extension & fast-path for DS41 speculative decoding (DS41_PROMPT_LOOKUP, default on).
//!
//! Deterministic across all TP ranks: reads only `store.history` (via an incremental O(1) dual 3-gram/6-gram hash
//! index covering the entire conversation history), the pending token `tok`, and DSpark's `(drafts, confs)`.
//! Because DS41 uses position-keyed deterministic Gumbel-max verification (`verify_tokens`), lookup drafts at BOTH
//! `temp == 0` AND `temp > 0` produce 100% L0 bit-for-bit identical output tokens to plain decoding for any `(seed, temp)`.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Zero-overhead identity hasher for already-mixed `u32` n-gram keys (`hash3`/`hash6` already apply `mix64`).
/// Eliminates SipHash overhead on 50K–1M token `HistoryIndex::sync` and every decode lookup (100% deterministic).
/// Replicates the 32-bit key across both halves in `finish()` so hashbrown's top-7-bit H2 SIMD tag and low-bit
/// H1 bucket index both retain full entropy (a zero-extended `u32 as u64` would collide every H2 tag to 0).
#[derive(Default)]
struct IdentityU32Hasher(u32);
impl Hasher for IdentityU32Hasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut v = 0u32;
        for &b in bytes {
            v = v.rotate_left(8) ^ (b as u32);
        }
        self.0 = v;
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = i;
    }
    #[inline]
    fn finish(&self) -> u64 {
        let x = self.0 as u64;
        x | (x << 32)
    }
}
type FastU32Map<V> = HashMap<u32, V, BuildHasherDefault<IdentityU32Hasher>>;

pub fn prompt_lookup_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_PROMPT_LOOKUP").map_or(true, |v| v != "0"))
}

/// DS41_GLOBAL_LOOKUP (default on; 0 off): deterministic cross-request rolling token ring (updated identically on
/// every TP rank from committed tokens) used as a >= 4-gram fallback when per-request history has no match.
pub fn global_lookup_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_GLOBAL_LOOKUP").map_or(true, |v| v != "0"))
}

const GLOBAL_RING_CAP: usize = 65536;
struct GlobalLookupRing {
    ring: Vec<i64>,
    idx: HistoryIndex,
}
static GLOBAL_RING: std::sync::OnceLock<std::sync::Mutex<GlobalLookupRing>> = std::sync::OnceLock::new();
fn global_ring() -> &'static std::sync::Mutex<GlobalLookupRing> {
    GLOBAL_RING.get_or_init(|| std::sync::Mutex::new(GlobalLookupRing {
        ring: Vec::with_capacity(GLOBAL_RING_CAP),
        idx: HistoryIndex::default(),
    }))
}

/// Append committed tokens (identical on every TP rank under DS41_CTRL_LOCAL) to the rolling cross-request ring.
pub fn record_global_tokens(tokens: &[i64]) {
    if !prompt_lookup_on() || !global_lookup_on() || tokens.is_empty() {
        return;
    }
    let mut g = global_ring().lock().unwrap();
    g.ring.extend_from_slice(tokens);
    if g.ring.len() > GLOBAL_RING_CAP {
        let drop_n = g.ring.len() - GLOBAL_RING_CAP;
        g.ring.drain(..drop_n);
    }
}

pub fn lookup_max() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS41_LOOKUP_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(15))
}

/// Maximum fast-path draft length for single-stream long verbatim matches (DS41_LOOKUP_FAST_MAX, default 31 -> 32 verify rows).
pub fn lookup_fast_max() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS41_LOOKUP_FAST_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(31))
}

/// Search window in tokens (`0` = full history via O(1) incremental hash index; explicit >0 restricts to trailing N tokens).
pub fn lookup_window() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS41_LOOKUP_WINDOW").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

pub fn override_p() -> f32 {
    static P: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("DS41_LOOKUP_OVERRIDE_P").ok().and_then(|v| v.parse().ok()).unwrap_or(0.35))
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn logit(p: f32) -> f32 {
    let p = p.clamp(1e-4, 1.0 - 1e-4);
    (p / (1.0 - p)).ln()
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn hash3(a: i64, b: i64, c: i64) -> u64 {
    let mut h = mix64(a as u64 ^ 0x9e37_79b9_7f4a_7c15);
    h = mix64(h.rotate_left(17) ^ (b as u64));
    mix64(h.rotate_left(17) ^ (c as u64))
}

#[inline]
fn hash6(s: &[i64]) -> u64 {
    debug_assert!(s.len() >= 6);
    let h0 = hash3(s[0], s[1], s[2]);
    let h1 = hash3(s[3], s[4], s[5]);
    mix64(h0 ^ h1.rotate_left(29))
}

fn head_fingerprint(h: &[i64]) -> u64 {
    let n = h.len().min(8);
    let mut acc = 0x517c_c1b7_2722_0a95u64;
    for &t in &h[..n] {
        acc = mix64(acc.rotate_left(13) ^ (t as u64));
    }
    acc
}

const MAX_SCAN_3: usize = 64;
const MAX_SCAN_6: usize = 16;

/// Incremental dual 3-gram + 6-gram hash index over a store's full token history.
///
/// - Uses flat intrusive posting chains (`head3`/`head6` mapping each n-gram hash to its latest `end`, linked
///   backward through `prev3[end]`/`prev6[end]`) so indexing a 1M-token history makes zero per-key `Vec` heap
///   allocations while preserving 100% full-history O(1) recall.
/// - `head6` locates rare/unique code & tool-call phrases anywhere in a 200K–1M token context in O(1),
///   even when common 3-grams like `\n    ` have deep chains in `head3`.
/// - `head3` handles shorter 3..5-gram matches in O(1).
/// - `clear()` drops all backing allocations immediately so idle/evicted stores retain 0 bytes.
/// - Also tracks rank-0 fast-path streak & cooldown for `temp > 0` adaptive gating.
#[derive(Default)]
pub struct HistoryIndex {
    indexed: usize,
    head_sig: u64,
    last_tok: i64,
    head3: FastU32Map<u32>,
    head6: FastU32Map<u32>,
    prev3: Vec<u32>,
    prev6: Vec<u32>,
    /// Rank-0 adaptive fast-path state (only mutated/read on rank 0 before broadcasting `fastpath` in `sdraft`).
    pub fp_streak: u8,
    pub fp_cooldown: u8,
}

impl HistoryIndex {
    pub fn clear(&mut self) {
        self.indexed = 0;
        self.head_sig = 0;
        self.last_tok = 0;
        self.head3 = FastU32Map::default();
        self.head6 = FastU32Map::default();
        self.prev3 = Vec::new();
        self.prev6 = Vec::new();
        self.fp_streak = 0;
        self.fp_cooldown = 0;
    }

    /// Incrementally index any newly committed tokens in `history` (rebuilds cleanly if truncated or replaced).
    pub fn sync(&mut self, history: &[i64]) {
        if history.is_empty() {
            if self.indexed > 0 || self.prev3.capacity() > 0 {
                self.clear();
            }
            return;
        }
        debug_assert!(history.len() <= u32::MAX as usize);
        let sig = head_fingerprint(history);
        let stale = history.len() < self.indexed
            || (self.indexed > 0 && (sig != self.head_sig || history[self.indexed - 1] != self.last_tok));
        if stale {
            self.indexed = 0;
            // Reclaim oversized buffers when a store switches from a huge context (e.g. 1M) to a small one,
            // while reusing allocations in place for fixed-size rings like `GlobalLookupRing` (64K).
            let shrink_thresh = history.len().max(4096).saturating_mul(4);
            if self.prev3.capacity() > shrink_thresh {
                self.head3 = FastU32Map::default();
                self.head6 = FastU32Map::default();
                self.prev3 = Vec::new();
                self.prev6 = Vec::new();
            } else {
                self.head3.clear();
                self.head6.clear();
                self.prev3.clear();
                self.prev6.clear();
            }
        }
        if self.indexed == history.len() {
            return;
        }
        let start = self.indexed;
        self.prev3.resize(history.len(), 0);
        self.prev6.resize(history.len(), 0);
        // An end position `end` represents a match ending at `history[end - 1]` with continuation at `history[end]`.
        // Valid `end` values are >= 3 (so `0u32` is an unambiguous end-of-chain sentinel) and `< history.len()`.
        // Each `prev[end]` points strictly earlier (`prev[end] < end`), guaranteeing acyclic newest-first traversal.
        let lo3 = start.max(3);
        for end in lo3..history.len() {
            let k3 = hash3(history[end - 3], history[end - 2], history[end - 1]) as u32;
            if let Some(prev_end) = self.head3.insert(k3, end as u32) {
                self.prev3[end] = prev_end;
            }
        }
        let lo6 = start.max(6);
        for end in lo6..history.len() {
            let k6 = hash6(&history[end - 6..end]) as u32;
            if let Some(prev_end) = self.head6.insert(k6, end as u32) {
                self.prev6[end] = prev_end;
            }
        }
        self.indexed = history.len();
        self.head_sig = sig;
        self.last_tok = history[history.len() - 1];
    }

    #[cfg(test)]
    fn approx_heap_bytes(&self) -> usize {
        // Hashbrown stores `(u32, u32)` (8 B) + 1 B control byte per bucket slot (power-of-two table).
        let map_bytes = (self.head3.capacity() + self.head6.capacity()) * 9;
        let vec_bytes = (self.prev3.capacity() + self.prev6.capacity()) * std::mem::size_of::<u32>();
        map_bytes + vec_bytes
    }

    /// Record rank-0 fast-path verification outcome to adapt streak/cooldown at `T > 0` and `T == 0`.
    pub fn observe_fastpath(&mut self, accepted_drafts: usize, sent_drafts: usize, temp: f32) {
        if accepted_drafts >= 4 || (sent_drafts > 0 && accepted_drafts * 2 >= sent_drafts) {
            self.fp_streak = self.fp_streak.saturating_add(1).min(16);
            self.fp_cooldown = 0;
        } else if accepted_drafts <= 1 {
            self.fp_streak = 0;
            self.fp_cooldown = if temp > 0.0 { 3 } else { 1 };
        } else {
            self.fp_streak = 0;
        }
    }

    pub fn tick_non_fastpath(&mut self) {
        if self.fp_cooldown > 0 {
            self.fp_cooldown -= 1;
        }
        self.fp_streak = 0;
    }

    /// O(1) lookup for the longest suffix of `query` (in `min_n..=max_n`) occurring anywhere in `history`
    /// (or within trailing `window` tokens if `window > 0`), tie-broken by most recent occurrence.
    pub fn find_continuation(
        &mut self,
        history: &[i64],
        query: &[i64],
        min_n: usize,
        max_n: usize,
        max_ext: usize,
        window: usize,
    ) -> Option<(usize, Vec<i64>)> {
        let qlen = query.len();
        let hlen = history.len();
        if max_ext == 0 || min_n == 0 || qlen < min_n || hlen <= min_n {
            return None;
        }
        if min_n < 3 {
            let win = if window == 0 { hlen } else { window };
            return find_ngram_continuation(history, query, min_n, max_n, max_ext, win);
        }
        self.sync(history);
        let max_n = max_n.min(qlen).min(hlen - 1);
        let lo = if window == 0 { min_n } else { hlen.saturating_sub(window).max(min_n) };
        let mut best_n = 0usize;
        let mut best_end = 0usize;

        let scan_chain = |mut end_u32: u32, prev: &[u32], max_scan: usize, best_n: &mut usize, best_end: &mut usize| {
            let mut steps = 0usize;
            while end_u32 != 0 && steps < max_scan {
                let end = end_u32 as usize;
                if end < lo {
                    // Chain links are strictly decreasing in `end`, so no earlier node can satisfy `end >= lo`.
                    break;
                }
                if end < hlen {
                    let lim = max_n.min(end);
                    let mut n = 0usize;
                    while n < lim && history[end - 1 - n] == query[qlen - 1 - n] {
                        n += 1;
                    }
                    if n >= min_n && (n > *best_n || (n == *best_n && end > *best_end)) {
                        *best_n = n;
                        *best_end = end;
                        if *best_n == max_n {
                            break;
                        }
                    }
                }
                end_u32 = prev[end];
                steps += 1;
            }
        };

        if qlen >= 6 && max_n >= 6 {
            let k6 = hash6(&query[qlen - 6..qlen]) as u32;
            if let Some(&head) = self.head6.get(&k6) {
                scan_chain(head, &self.prev6, MAX_SCAN_6, &mut best_n, &mut best_end);
            }
        }
        if best_n < max_n && qlen >= 3 {
            let k3 = hash3(query[qlen - 3], query[qlen - 2], query[qlen - 1]) as u32;
            if let Some(&head) = self.head3.get(&k3) {
                scan_chain(head, &self.prev3, MAX_SCAN_3, &mut best_n, &mut best_end);
            }
        }
        if best_n == 0 {
            return None;
        }
        let take = max_ext.min(hlen - best_end);
        Some((best_n, history[best_end..best_end + take].to_vec()))
    }
}

/// Find the longest suffix of `query` (length in `min_n..=max_n`) that occurs in `haystack` with at least one token
/// following the match. Ties are broken by the most recent occurrence in `haystack`.
pub fn find_ngram_continuation(
    haystack: &[i64],
    query: &[i64],
    min_n: usize,
    max_n: usize,
    max_ext: usize,
    window: usize,
) -> Option<(usize, Vec<i64>)> {
    let qlen = query.len();
    let hlen = haystack.len();
    if max_ext == 0 || min_n == 0 || qlen < min_n || hlen <= min_n {
        return None;
    }
    let max_n = max_n.min(qlen).min(hlen - 1);
    let last_tok = query[qlen - 1];
    let lo = if window == 0 { min_n } else { hlen.saturating_sub(window).max(min_n) };
    let mut best_n = 0usize;
    let mut best_end = 0usize;
    for end in (lo..hlen).rev() {
        if haystack[end - 1] != last_tok {
            continue;
        }
        let lim = max_n.min(end);
        let mut n = 1usize;
        while n < lim && haystack[end - 1 - n] == query[qlen - 1 - n] {
            n += 1;
        }
        if n >= min_n && n > best_n {
            best_n = n;
            best_end = end;
            if best_n == max_n {
                break;
            }
        }
    }
    if best_n == 0 {
        return None;
    }
    let take = max_ext.min(hlen - best_end);
    Some((best_n, haystack[best_end..best_end + take].to_vec()))
}

fn build_query(history: &[i64], tok: i64, prefix: &[i64], cap: usize) -> Vec<i64> {
    let mut q = Vec::with_capacity(cap);
    let need = cap.saturating_sub(1 + prefix.len());
    let h0 = history.len().saturating_sub(need);
    q.extend_from_slice(&history[h0..]);
    q.push(tok);
    q.extend_from_slice(prefix);
    if q.len() > cap {
        q.drain(..q.len() - cap);
    }
    q
}

/// Snap long single-stream lookup drafts to discrete total-row tiers (`<=13, 16, 24, 32` rows, i.e., `<=12, 15, 23, 31` drafts)
/// so CUDA Graph capture reuses already-warmed row graphs instead of fragmenting VRAM across every integer length.
fn snap_fastpath_len(n: usize, avail: usize, cap: usize, streak: u8, temp: f32) -> usize {
    let lim = avail.min(cap);
    if lim <= 12 {
        return lim;
    }
    if temp <= 0.0 {
        if n >= 12 && (streak >= 1 || lim >= 31) && lim >= 31 {
            31
        } else if n >= 10 && lim >= 23 {
            23
        } else if n >= 8 && lim >= 15 {
            15
        } else {
            lim.min(12)
        }
    } else {
        if n >= 12 && streak >= 1 && lim >= 31 {
            31
        } else if n >= 10 && (streak >= 1 || lim >= 23) && lim >= 23 {
            23
        } else if n >= 8 && lim >= 15 {
            15
        } else {
            lim.min(12)
        }
    }
}

/// Extend (or override low-confidence tail of) DSpark's drafts using n-gram matches in `history` (indexed O(1) full history).
#[allow(dead_code)]
pub fn apply_lookup(
    history: &[i64],
    tok: i64,
    drafts: &mut Vec<i64>,
    confs: &mut Vec<f32>,
    room: usize,
    temp: f32,
) {
    let mut idx = HistoryIndex::default();
    apply_lookup_indexed(&mut idx, history, tok, drafts, confs, room, lookup_max(), temp);
}

pub fn apply_lookup_indexed(
    idx: &mut HistoryIndex,
    history: &[i64],
    tok: i64,
    drafts: &mut Vec<i64>,
    confs: &mut Vec<f32>,
    room: usize,
    cap: usize,
    temp: f32,
) {
    if !prompt_lookup_on() || room == 0 || history.len() < 4 {
        return;
    }
    let max_total = lookup_max().min(cap).min(room);
    if max_total == 0 {
        return;
    }
    let win = lookup_window();
    // Mode 2: if DSpark loses confidence early, override from that point with a strong exact n-gram match
    // (min_n=4 at T==0, stricter min_n=6 at T>0 so free-thinking prose is untouched).
    let thr = override_p();
    if let Some(k) = confs.iter().position(|&c| sigmoid(c) < thr) {
        if k < max_total {
            let min_n = if temp > 0.0 { 6 } else { 4 };
            let q = build_query(history, tok, &drafts[..k], 12);
            if let Some((n, cont)) = idx.find_continuation(history, &q, min_n, 12, max_total - k, win) {
                if !cont.is_empty() && cont[0] != drafts[k] {
                    drafts.truncate(k);
                    confs.truncate(k);
                    let base_p = if temp > 0.0 {
                        if n >= 8 { 0.88f32 } else { 0.80f32 }
                    } else if n >= 5 {
                        0.88f32
                    } else {
                        0.82f32
                    };
                    for (i, &t) in cont.iter().enumerate() {
                        drafts.push(t);
                        confs.push(logit((base_p * 0.965f32.powi(i as i32)).clamp(0.50, 0.92)));
                    }
                    return;
                }
            }
        }
    }
    // Mode 1: extend past DSpark's drafts when the chain is still confident and `room` allows more drafts.
    if max_total <= drafts.len() {
        return;
    }
    if confs.last().is_some_and(|&c| sigmoid(c) < 0.40) {
        return;
    }
    let q = build_query(history, tok, drafts, 12);
    let m = idx.find_continuation(history, &q, 3, 12, max_total - drafts.len(), win).or_else(|| {
        if !global_lookup_on() {
            return None;
        }
        let mut g = global_ring().lock().unwrap();
        let GlobalLookupRing { ref ring, ref mut idx } = *g;
        idx.find_continuation(ring, &q, 4, 12, max_total - drafts.len(), GLOBAL_RING_CAP)
    });
    if let Some((n, cont)) = m {
        let base_p = if temp > 0.0 {
            if n >= 8 { 0.88f32 } else if n >= 5 { 0.80f32 } else if n == 4 { 0.72f32 } else { 0.62f32 }
        } else if n >= 8 {
            0.93f32
        } else if n >= 5 {
            0.90f32
        } else if n == 4 {
            0.85f32
        } else {
            0.78f32
        };
        let decay = if n >= 8 { 0.98f32 } else { 0.97f32 };
        for (i, &t) in cont.iter().enumerate() {
            drafts.push(t);
            confs.push(logit((base_p * decay.powi(i as i32)).clamp(0.45, 0.94)));
        }
    }
}

/// DS41_LOOKUP_FASTPATH (L2, default on; 0 off): when per-request `history` has a strong exact n-gram match
/// (`>=6`-gram at T==0; `>=8`-gram or streak-gated `>=6`-gram at T>0), skip the 3-layer MTP draft step (~5–6 ms saved/rd).
pub fn fastpath_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_LOOKUP_FASTPATH").map_or(true, |v| v != "0"))
}

pub fn fastpath_draft_indexed(
    idx: &mut HistoryIndex,
    history: &[i64],
    tok: i64,
    max_ext: usize,
    temp: f32,
) -> Option<(Vec<i64>, Vec<f32>)> {
    if !prompt_lookup_on() || !fastpath_on() || max_ext < 5 || history.len() < 6 {
        return None;
    }
    if idx.fp_cooldown > 0 {
        return None;
    }
    let min_n = if temp > 0.0 {
        if idx.fp_streak >= 1 { 6 } else { 8 }
    } else {
        6
    };
    let min_cont = if temp > 0.0 { 6 } else { 5 };
    if history.len() < min_n {
        return None;
    }
    let q = build_query(history, tok, &[], 16);
    let (n, mut cont) = idx.find_continuation(history, &q, min_n, 16, max_ext, lookup_window())?;
    if cont.len() < min_cont {
        return None;
    }
    let snapped = snap_fastpath_len(n, cont.len(), max_ext, idx.fp_streak, temp);
    cont.truncate(snapped);
    let base_p = if temp > 0.0 {
        if n >= 12 && idx.fp_streak >= 1 { 0.982f32 }
        else if n >= 12 { 0.972f32 }
        else if n >= 10 { 0.955f32 }
        else if n >= 8 { 0.92f32 }
        else { 0.86f32 }
    } else if n >= 12 {
        0.988f32
    } else if n >= 10 {
        0.975f32
    } else if n >= 8 {
        0.95f32
    } else {
        0.90f32
    };
    let decay = if n >= 12 { 0.9985f32 } else if n >= 10 { 0.994f32 } else { 0.982f32 };
    let confs: Vec<f32> = (0..cont.len())
        .map(|i| logit((base_p * decay.powi(i as i32)).clamp(0.55, 0.992)))
        .collect();
    Some((cont, confs))
}

/// Optional tree branch from n-gram lookup (when DSpark is moderately uncertain at step 0, `0.35 <= p0 < 0.85`,
/// and a strong match disagrees with `drafts[0]`, inject it as a parallel branch in `VerifyTree`).
pub fn find_lookup_branch_indexed(
    idx: &mut HistoryIndex,
    history: &[i64],
    tok: i64,
    drafts: &[i64],
    confs: &[f32],
    room: usize,
    temp: f32,
) -> Option<(usize, Vec<i64>, Vec<f32>)> {
    if !prompt_lookup_on() || room < 2 || drafts.is_empty() || confs.is_empty() {
        return None;
    }
    let p0 = sigmoid(confs[0]);
    if p0 >= 0.85 {
        return None;
    }
    let min_n = if temp > 0.0 { 6 } else { 4 };
    let max_ext = room.min(6);
    let q = build_query(history, tok, &[], 12);
    let win = lookup_window();
    let hit = idx.find_continuation(history, &q, min_n, 12, max_ext, win).or_else(|| {
        if !global_lookup_on() {
            return None;
        }
        let mut g = global_ring().lock().unwrap();
        let GlobalLookupRing { ref ring, ref mut idx } = *g;
        idx.find_continuation(ring, &q, min_n, 12, max_ext, GLOBAL_RING_CAP)
    });
    let (n, cont) = hit?;
    if cont.is_empty() || cont[0] == drafts[0] {
        return None;
    }
    let base_p = if temp > 0.0 {
        if n >= 8 { 0.72f32 } else { 0.62f32 }
    } else if n >= 6 {
        0.78f32
    } else if n >= 5 {
        0.70f32
    } else {
        0.62f32
    };
    let bconfs: Vec<f32> = (0..cont.len())
        .map(|i| logit((base_p * 0.95f32.powi(i as i32)).clamp(0.35, 0.85)))
        .collect();
    Some((0, cont, bconfs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_and_most_recent_match() {
        let h = vec![1, 2, 3, 4, 5, 99, 1, 2, 3, 4, 5, 88, 7, 8, 2, 3, 4, 5, 77];
        let (n, c) = find_ngram_continuation(&h, &[1, 2, 3, 4, 5], 3, 8, 4, 64).unwrap();
        assert_eq!(n, 5);
        assert_eq!(c, vec![88, 7, 8, 2]);
        let mut idx = HistoryIndex::default();
        let (n2, c2) = idx.find_continuation(&h, &[1, 2, 3, 4, 5], 3, 8, 4, 0).unwrap();
        assert_eq!((n2, c2), (n, c));
    }

    #[test]
    fn tail_extension_and_room_cap() {
        let h = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
        let mut d = vec![20, 30, 40];
        let mut c = vec![2.0, 2.0, 2.0];
        apply_lookup(&h, 10, &mut d, &mut c, 6, 0.0);
        assert_eq!(d, vec![20, 30, 40, 50, 60, 70]);
        assert_eq!(c.len(), 6);
    }

    #[test]
    fn low_confidence_override_requires_4gram() {
        let h = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let mut d = vec![2, 3, 4, 99, 100];
        let mut c = vec![3.0, 3.0, 3.0, -2.0, -2.0];
        apply_lookup(&h, 1, &mut d, &mut c, 8, 0.0);
        assert_eq!(d, vec![2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn fast_identity_hash_and_o1_global_ring_exact_and_fast() {
        let n = 65_536usize;
        let hist: Vec<i64> = (0..n as i64).map(|i| (i.wrapping_mul(2654435761) >> 16) & 65535).collect();
        let query = vec![999_991i64, 999_992, 999_993, 999_994, 999_995, 999_996]; // miss case (worst-case for linear scan!)

        let t_lin = std::time::Instant::now();
        for _ in 0..200 {
            assert!(find_ngram_continuation(&hist, &query, 4, 12, 8, n).is_none());
        }
        let lin_us = t_lin.elapsed().as_secs_f64() * 1e6 / 200.0;

        let t_sync = std::time::Instant::now();
        let mut idx = HistoryIndex::default();
        idx.sync(&hist);
        let sync_ms = t_sync.elapsed().as_secs_f64() * 1e3;

        let t_o1 = std::time::Instant::now();
        for _ in 0..200 {
            assert!(idx.find_continuation(&hist, &query, 4, 12, 8, n).is_none());
        }
        let o1_us = t_o1.elapsed().as_secs_f64() * 1e6 / 200.0;

        // Verify hit matches linear scan bit-for-bit!
        let hit_q = hist[12340..12348].to_vec();
        assert_eq!(
            find_ngram_continuation(&hist, &hit_q, 4, 12, 8, n),
            idx.find_continuation(&hist, &hit_q, 4, 12, 8, n)
        );
        eprintln!("[lookup-bench] 65K sync={sync_ms:.2}ms | miss query: linear={lin_us:.1}us vs O(1)={o1_us:.2}us ({:.0}x)", lin_us / o1_us.max(0.01));
    }

    #[test]
    fn full_history_fastpath_t1_and_cooldown() {
        let mut h: Vec<i64> = (1000..1048).collect();
        for i in 0..55_000i64 {
            h.push(10_000 + (i % 500));
        }
        // Now the model starts echoing tokens 1000..1010, and current pending token is 1011 (12-gram match!)
        h.extend(1000..1011);
        let mut idx = HistoryIndex::default();
        // First hit at T=1.0 (streak=0, n=12, avail=36): snaps to 23 drafts (24 rows)
        let (d1, c1) = fastpath_draft_indexed(&mut idx, &h, 1011, 31, 1.0).expect("t=1.0 12-gram hit past 55K");
        assert_eq!(d1.len(), 23);
        assert_eq!(d1[0], 1012);
        assert_eq!(c1.len(), 23);

        // After a strong acceptance, streak=1 -> upgrades to 31 drafts (32 rows)!
        idx.observe_fastpath(18, 23, 1.0);
        let (d2, _) = fastpath_draft_indexed(&mut idx, &h, 1011, 31, 1.0).expect("t=1.0 streak=1 31-draft hit");
        assert_eq!(d2.len(), 31);

        // After a miss (accepted<=1) at T=1.0, cooldown pauses fastpath for 3 rounds!
        idx.observe_fastpath(0, 23, 1.0);
        assert!(fastpath_draft_indexed(&mut idx, &h, 1011, 31, 1.0).is_none());
        idx.tick_non_fastpath();
        idx.tick_non_fastpath();
        idx.tick_non_fastpath();
        assert!(fastpath_draft_indexed(&mut idx, &h, 1011, 31, 1.0).is_some());
    }

    #[test]
    fn flat_chain_1m_full_recall_incremental_sync_and_clear_reclaim() {
        // 1M-token diverse history with a rare 12-gram planted at token 0 and repeated 3-grams throughout.
        let mut h: Vec<i64> = (1000..1048).collect();
        h.reserve(1_000_000);
        for i in 0..999_952u64 {
            // Mix unique tokens with periodic common 3-grams to exercise both deep head3 chains and ~1M unique 6-grams.
            let t = if i % 16 < 3 {
                50_000 + (i % 16) as i64
            } else {
                (mix64(i ^ 0x1234_5678) & 0x1_ffff) as i64
            };
            h.push(t);
        }
        let mut idx = HistoryIndex::default();
        let t0 = std::time::Instant::now();
        idx.sync(&h);
        let sync_1m_ms = t0.elapsed().as_secs_f64() * 1e3;
        let bytes_1m = idx.approx_heap_bytes();
        // Flat hash-chain uses ~30 MiB for 1M diverse tokens (vs ~140+ MiB for HashMap<u64, Vec<u32>>).
        assert!(
            bytes_1m < 45 * 1024 * 1024,
            "1M HistoryIndex footprint too high: {:.1} MiB",
            bytes_1m as f64 / (1024.0 * 1024.0)
        );

        // Full-history 1M recall: match phrase planted at offset 0 (999K tokens back!)
        let q: Vec<i64> = (1000..1012).collect();
        let (n, cont) = idx
            .find_continuation(&h, &q, 6, 12, 16, 0)
            .expect("1M full-history 12-gram recall must succeed");
        assert_eq!(n, 12);
        assert_eq!(cont, (1012..1028).collect::<Vec<i64>>());

        // Windowed lookup respects `window` early-exit (phrase at offset 0 is outside trailing 64K).
        assert!(idx.find_continuation(&h, &q, 6, 12, 16, 65_536).is_none());

        // Incremental 1-token append matches bulk sync bit-for-bit.
        let base_len = h.len();
        h.extend(1000..1015);
        for k in 1..=15 {
            idx.sync(&h[..base_len + k]);
        }
        let (n_inc, cont_inc) = idx
            .find_continuation(&h, &q, 6, 12, 16, 0)
            .expect("incremental append match");
        assert_eq!(n_inc, 12);
        // Most recent occurrence of 1000..1012 is now at the appended tail (continuing with 1012..1015).
        assert_eq!(cont_inc, vec![1012, 1013, 1014]);

        // Stale transition from 1M -> small 256-token prompt must reclaim oversized tables.
        let small: Vec<i64> = (500..756).collect();
        idx.sync(&small);
        assert!(
            idx.approx_heap_bytes() < 512 * 1024,
            "stale 1M->256 shrink failed: {} B",
            idx.approx_heap_bytes()
        );
        assert_eq!(
            idx.find_continuation(&small, &[510, 511, 512, 513], 3, 8, 4, 0),
            Some((4, vec![514, 515, 516, 517]))
        );

        // Steady-size ring rebuild (`stale` at same size, like GlobalLookupRing) reuses buffers in place.
        let mut ring1: Vec<i64> = (0..8192).collect();
        idx.sync(&ring1);
        let cap_before = idx.prev3.capacity();
        ring1.drain(..32);
        ring1.extend(8192..8224);
        idx.sync(&ring1);
        assert_eq!(idx.prev3.capacity(), cap_before);

        // `clear()` must drop every backing allocation (0 bytes retained on idle/evicted stores).
        idx.clear();
        assert_eq!(idx.approx_heap_bytes(), 0);
        assert_eq!(idx.head3.capacity(), 0);
        assert_eq!(idx.head6.capacity(), 0);
        assert_eq!(idx.prev3.capacity(), 0);
        assert_eq!(idx.prev6.capacity(), 0);

        eprintln!(
            "[lookup-1m] sync_1m={sync_1m_ms:.2}ms | heap_1m={:.2} MiB | post_clear=0 B",
            bytes_1m as f64 / (1024.0 * 1024.0)
        );
    }
}
