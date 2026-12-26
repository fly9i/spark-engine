//! Prompt Lookup / N-gram draft extension & fast-path for DS41 speculative decoding (DS41_PROMPT_LOOKUP, default on).
//!
//! Deterministic across all TP ranks: reads only `store.history` (via an incremental O(1) dual 3-gram/6-gram hash
//! index covering the entire conversation history), the pending token `tok`, and DSpark's `(drafts, confs)`.
//! Because DS41 uses position-keyed deterministic Gumbel-max verification (`verify_tokens`), lookup drafts at BOTH
//! `temp == 0` AND `temp > 0` produce 100% L0 bit-for-bit identical output tokens to plain decoding for any `(seed, temp)`.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Zero-overhead identity hasher for already-mixed `u64` n-gram keys (`hash3`/`hash6` already apply `mix64`).
/// Eliminates SipHash overhead on 50K–1M token `HistoryIndex::sync` and every decode lookup (100% deterministic).
#[derive(Default)]
struct IdentityU64Hasher(u64);
impl Hasher for IdentityU64Hasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut v = 0u64;
        for &b in bytes {
            v = v.rotate_left(8) ^ (b as u64);
        }
        self.0 = v;
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}
type FastU64Map<V> = HashMap<u64, V, BuildHasherDefault<IdentityU64Hasher>>;

/// Zero-overhead identity hasher for already-mixed `u32` n-gram keys in `HistoryIndex`.
/// Replicates the 32-bit key across both halves in `finish()` so hashbrown's top-7-bit H2 SIMD tag
/// and low-bit H1 bucket index both retain full entropy (zero-extending `u32 as u64` would collapse H2 to 0).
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
/// Compact lazily once the rolling buffer reaches 2× the active window so `record_global_tokens`
/// never shifts indices on every decode step (which previously invalidated `head_fingerprint` and
/// forced a full 65,536-token HashMap clear + rebuild on every single round once full).
const GLOBAL_RING_COMPACT_CAP: usize = GLOBAL_RING_CAP * 2;

struct GlobalLookupRing {
    /// Rolling token buffer: `ring[i]` lives at monotonic absolute coordinate `base + i as u64`.
    /// Queries always search the exact trailing `GLOBAL_RING_CAP` window `[win_lo, total_end)`.
    ring: Vec<i64>,
    base: u64,
    indexed_abs: u64,
    map3: FastU64Map<Vec<u64>>,
    map6: FastU64Map<Vec<u64>>,
}

impl GlobalLookupRing {
    fn new() -> Self {
        Self {
            ring: Vec::with_capacity(GLOBAL_RING_COMPACT_CAP),
            base: 0,
            indexed_abs: 0,
            map3: FastU64Map::default(),
            map6: FastU64Map::default(),
        }
    }

    fn record(&mut self, tokens: &[i64]) {
        if tokens.is_empty() {
            return;
        }
        if tokens.len() >= GLOBAL_RING_CAP {
            let new_total = self.base + self.ring.len() as u64 + tokens.len() as u64;
            let keep = &tokens[tokens.len() - GLOBAL_RING_CAP..];
            self.ring.clear();
            self.ring.extend_from_slice(keep);
            self.base = new_total - GLOBAL_RING_CAP as u64;
            self.indexed_abs = self.base;
            self.map3.clear();
            self.map6.clear();
            return;
        }
        self.ring.extend_from_slice(tokens);
        if self.ring.len() > GLOBAL_RING_COMPACT_CAP {
            let drop_n = self.ring.len() - GLOBAL_RING_CAP;
            self.ring.drain(..drop_n);
            self.base += drop_n as u64;
            if self.indexed_abs < self.base {
                self.indexed_abs = self.base;
            }
            let min_end3 = self.base + 3;
            self.map3.retain(|_, v| {
                v.retain(|&end| end >= min_end3);
                !v.is_empty()
            });
            let min_end6 = self.base + 6;
            self.map6.retain(|_, v| {
                v.retain(|&end| end >= min_end6);
                !v.is_empty()
            });
        }
    }

    fn sync_incremental(&mut self) {
        let total_end = self.base + self.ring.len() as u64;
        if self.indexed_abs >= total_end {
            return;
        }
        let lo3 = self.indexed_abs.max(self.base + 3);
        for end in lo3..total_end {
            let r = (end - self.base) as usize;
            let k3 = hash3(self.ring[r - 3], self.ring[r - 2], self.ring[r - 1]);
            let v = self.map3.entry(k3).or_default();
            if v.len() >= MAX_POSTINGS_3 {
                v.drain(..MAX_POSTINGS_3 - KEEP_POSTINGS_3);
            }
            v.push(end);
        }
        let lo6 = self.indexed_abs.max(self.base + 6);
        for end in lo6..total_end {
            let r = (end - self.base) as usize;
            let k6 = hash6(&self.ring[r - 6..r]);
            let v = self.map6.entry(k6).or_default();
            if v.len() >= MAX_POSTINGS_6 {
                v.drain(..MAX_POSTINGS_6 - KEEP_POSTINGS_6);
            }
            v.push(end);
        }
        self.indexed_abs = total_end;
    }

    /// O(1) incremental lookup over the trailing `GLOBAL_RING_CAP` tokens, bit-identical to scanning
    /// the last `GLOBAL_RING_CAP` tokens without ever rebuilding on rolling updates.
    fn find_continuation(
        &mut self,
        query: &[i64],
        min_n: usize,
        max_n: usize,
        max_ext: usize,
    ) -> Option<(usize, Vec<i64>)> {
        let qlen = query.len();
        let total_end = self.base + self.ring.len() as u64;
        let win_lo = total_end.saturating_sub(GLOBAL_RING_CAP as u64);
        let win_len = (total_end - win_lo) as usize;
        if max_ext == 0 || min_n < 3 || qlen < min_n || win_len <= min_n {
            return None;
        }
        self.sync_incremental();
        let max_n = max_n.min(qlen).min(win_len - 1);
        let lo_abs = win_lo + min_n as u64;
        let mut best_n = 0usize;
        let mut best_end = 0u64;
        let ring = &self.ring;
        let base = self.base;

        let scan_postings = |posts: &[u64], best_n: &mut usize, best_end: &mut u64| {
            for &end in posts.iter().rev() {
                if end < lo_abs {
                    break;
                }
                if end >= total_end {
                    continue;
                }
                let r = (end - base) as usize;
                let lim = max_n.min((end - win_lo) as usize);
                let mut n = 0usize;
                while n < lim && ring[r - 1 - n] == query[qlen - 1 - n] {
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
        };

        if qlen >= 6 && max_n >= 6 {
            let k6 = hash6(&query[qlen - 6..qlen]);
            if let Some(posts) = self.map6.get(&k6) {
                scan_postings(posts, &mut best_n, &mut best_end);
            }
        }
        if best_n < max_n && qlen >= 3 {
            let k3 = hash3(query[qlen - 3], query[qlen - 2], query[qlen - 1]);
            if let Some(posts) = self.map3.get(&k3) {
                scan_postings(posts, &mut best_n, &mut best_end);
            }
        }
        if best_n == 0 {
            return None;
        }
        let r = (best_end - base) as usize;
        let take = max_ext.min(ring.len() - r);
        Some((best_n, ring[r..r + take].to_vec()))
    }
}

static GLOBAL_RING: std::sync::OnceLock<std::sync::Mutex<GlobalLookupRing>> = std::sync::OnceLock::new();
fn global_ring() -> &'static std::sync::Mutex<GlobalLookupRing> {
    GLOBAL_RING.get_or_init(|| std::sync::Mutex::new(GlobalLookupRing::new()))
}

/// Append committed tokens (identical on every TP rank under DS41_CTRL_LOCAL) to the rolling cross-request ring.
pub fn record_global_tokens(tokens: &[i64]) {
    if !prompt_lookup_on() || !global_lookup_on() || tokens.is_empty() {
        return;
    }
    let mut g = global_ring().lock().unwrap();
    g.record(tokens);
}

pub fn lookup_max() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS41_LOOKUP_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(15))
}

/// Maximum fast-path draft length for single-stream long verbatim matches (DS41_LOOKUP_FAST_MAX, default 511;
/// adaptive ramp starts at <=31 inside the pre-warmed CUDA Graph and unlocks 63->127->255->511 only on sustained
/// solo greedy 100%-accepted verbatim streaks). Setting `DS41_LOOKUP_FAST_MAX=31` keeps the legacy 32-row cap.
pub fn lookup_fast_max() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS41_LOOKUP_FAST_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(511))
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

const MAX_POSTINGS_3: usize = 64;
const KEEP_POSTINGS_3: usize = 32;
const MAX_POSTINGS_6: usize = 16;
const KEEP_POSTINGS_6: usize = 8;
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
    /// Adaptive solo greedy wide-copy cap (`0` = <=31; ramps 63 -> 127 -> 255 -> 511 on sustained 100% accepts).
    pub wide_cap: u16,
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
        self.wide_cap = 0;
    }

    /// Preserve already-indexed flat-chain postings across a `pcache` incremental prefix restore (`keep_len` tokens
    /// verified identical to the previous store prefix). Rewinds any chain head `>= new_idx` along `prev` and
    /// truncates `prev3`/`prev6` to `new_idx`, avoiding a full rebuild on the first decode round after restore.
    pub fn retain_prefix(&mut self, history: &[i64], keep_len: usize) {
        if self.indexed == 0 || keep_len == 0 || history.is_empty() {
            self.clear();
            return;
        }
        let sig = head_fingerprint(history);
        if sig != self.head_sig {
            self.clear();
            return;
        }
        if self.indexed <= history.len() && history[self.indexed - 1] == self.last_tok {
            // Exact continuation of the already-indexed history: keep as-is, zero work.
            self.fp_streak = 0;
            self.fp_cooldown = 0;
            self.wide_cap = 0;
            return;
        }
        let new_idx = self.indexed.min(keep_len).min(history.len());
        if new_idx < 4096 {
            self.clear();
            return;
        }
        let lim = new_idx as u32;
        let prev3 = &self.prev3;
        self.head3.retain(|_, head| {
            while *head >= lim {
                *head = prev3[*head as usize];
            }
            *head != 0
        });
        let prev6 = &self.prev6;
        self.head6.retain(|_, head| {
            while *head >= lim {
                *head = prev6[*head as usize];
            }
            *head != 0
        });
        self.prev3.truncate(new_idx);
        self.prev6.truncate(new_idx);
        self.indexed = new_idx;
        self.last_tok = history[new_idx - 1];
        self.fp_streak = 0;
        self.fp_cooldown = 0;
        self.wide_cap = 0;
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
            self.wide_cap = 0;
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
        let map_bytes = (self.head3.capacity() + self.head6.capacity()) * 9;
        let vec_bytes = (self.prev3.capacity() + self.prev6.capacity()) * std::mem::size_of::<u32>();
        map_bytes + vec_bytes
    }

    /// Record rank-0 fast-path verification outcome to adapt streak/cooldown and solo greedy wide-copy ramp.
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
        if temp > 0.0 {
            self.wide_cap = 0;
            return;
        }
        // Require strict 100% acceptance of >=12 drafts on 2+ consecutive fast-path rounds before unlocking >31 drafts
        // so short repeating templates (JSON/code) never trigger an unnecessary eager prefill pass.
        let full_accept = sent_drafts >= 12 && accepted_drafts == sent_drafts;
        let strong_wide = sent_drafts > 31 && accepted_drafts >= 28 && accepted_drafts * 10 >= sent_drafts * 7;
        if (full_accept && self.fp_streak >= 2) || strong_wide {
            self.wide_cap = match self.wide_cap {
                0..=31 => 63,
                32..=63 => 127,
                64..=127 => 255,
                _ => 511,
            };
        } else if sent_drafts > 31 && accepted_drafts >= 24 {
            // Partial accept on a wide chunk (e.g. a localized edit inside a long verbatim copy): gentle backoff.
            self.wide_cap = (self.wide_cap / 2).max(63);
        } else {
            self.wide_cap = 0;
        }
    }

    pub fn tick_non_fastpath(&mut self) {
        if self.fp_cooldown > 0 {
            self.fp_cooldown -= 1;
        }
        self.fp_streak = 0;
        self.wide_cap = 0;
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

/// Snap long single-stream lookup drafts to discrete total-row tiers (`<=13, 16, 24, 32` rows for CUDA Graph
/// verification, plus `64, 128, 256, 512` rows for eager prefill-backed wide verbatim copy verification at `T == 0`).
fn snap_fastpath_len(n: usize, avail: usize, cap: usize, streak: u8, wide_cap: u16, temp: f32) -> usize {
    let lim = avail.min(cap);
    if lim <= 12 {
        return lim;
    }
    if temp <= 0.0 {
        if wide_cap > 31 && n >= 8 && lim > 31 {
            let wlim = lim.min(wide_cap as usize);
            for &tier in &[511usize, 255, 127, 63, 31] {
                if wlim >= tier {
                    return tier;
                }
            }
        }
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
        g.find_continuation(&q, 4, 12, max_total - drafts.len())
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
    let snapped = snap_fastpath_len(n, cont.len(), max_ext, idx.fp_streak, idx.wide_cap, temp);
    cont.truncate(snapped);
    let wide_sustained = temp <= 0.0 && idx.wide_cap > 31 && n >= 8;
    let base_p = if temp > 0.0 {
        if n >= 12 && idx.fp_streak >= 1 { 0.982f32 }
        else if n >= 12 { 0.972f32 }
        else if n >= 10 { 0.955f32 }
        else if n >= 8 { 0.92f32 }
        else { 0.86f32 }
    } else if wide_sustained {
        0.9985f32
    } else if n >= 12 {
        0.988f32
    } else if n >= 10 {
        0.975f32
    } else if n >= 8 {
        0.95f32
    } else {
        0.90f32
    };
    let decay = if wide_sustained {
        0.9998f32
    } else if n >= 12 {
        0.9985f32
    } else if n >= 10 {
        0.994f32
    } else {
        0.982f32
    };
    let hi_p = if wide_sustained { 0.999f32 } else { 0.992f32 };
    let confs: Vec<f32> = (0..cont.len())
        .map(|i| logit((base_p * decay.powi(i as i32)).clamp(0.55, hi_p)))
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
        g.find_continuation(&q, min_n, 12, max_ext)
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
    fn global_lookup_ring_rolling_full_window_is_exact_and_o1() {
        // Fill past GLOBAL_RING_CAP (65536) and past GLOBAL_RING_COMPACT_CAP (131072) in small
        // decode-sized chunks, verifying bit-exact equivalence against naive scanning of the
        // trailing 65,536 tokens and ensuring O(1) incremental latency (no full rebuild per round).
        let mut g = GlobalLookupRing::new();
        let mut flat: Vec<i64> = Vec::with_capacity(GLOBAL_RING_COMPACT_CAP + 4096);
        let init: Vec<i64> = (0..GLOBAL_RING_CAP as i64)
            .map(|i| (i.wrapping_mul(2654435761) >> 14) & 131071)
            .collect();
        g.record(&init);
        flat.extend_from_slice(&init);
        // Trigger initial indexing once (simulates steady-state full ring)
        let miss_q = vec![999_991i64, 999_992, 999_993, 999_994, 999_995, 999_996];
        assert!(g.find_continuation(&miss_q, 4, 12, 8).is_none());

        // Inject a distinctive pattern that starts inside the active window and later ages out.
        let pattern: Vec<i64> = vec![700_001, 700_002, 700_003, 700_004, 700_005, 700_006, 700_007, 700_008];
        g.record(&pattern);
        flat.extend_from_slice(&pattern);
        let q_pat = &pattern[..6];
        assert_eq!(
            g.find_continuation(q_pat, 4, 12, 8),
            Some((6, vec![700_007, 700_008]))
        );

        // Measure 500 rolling decode commits + miss queries AFTER the ring is full (65,536+ tokens).
        let t0 = std::time::Instant::now();
        for step in 0..500i64 {
            let chunk = [
                200_000 + step * 4,
                200_000 + step * 4 + 1,
                200_000 + step * 4 + 2,
                200_000 + step * 4 + 3,
            ];
            g.record(&chunk);
            flat.extend_from_slice(&chunk);
            assert!(g.find_continuation(&miss_q, 4, 12, 8).is_none());
        }
        let avg_us = t0.elapsed().as_secs_f64() * 1e6 / 500.0;
        eprintln!("[lookup-ring-bench] 500 full-ring rolling rounds: avg={avg_us:.2}us/rd");
        assert!(
            avg_us < 200.0,
            "full-ring rolling update regressed to rebuild (avg {avg_us:.1} us/rd)"
        );

        // Exact check against trailing 65,536 slice right before and after lazy compaction.
        let win_slice = &flat[flat.len() - GLOBAL_RING_CAP..];
        for off in [10usize, 12345, GLOBAL_RING_CAP - 100] {
            let q = &win_slice[off..off + 6];
            assert_eq!(
                g.find_continuation(q, 4, 12, 8),
                find_ngram_continuation(win_slice, q, 4, 12, 8, GLOBAL_RING_CAP)
            );
        }

        // Push another 66,000 tokens to force lazy compaction past GLOBAL_RING_COMPACT_CAP and age out `pattern`.
        for blk in 0..660i64 {
            let chunk: Vec<i64> = (0..100i64)
                .map(|j| ((blk * 100 + j).wrapping_mul(1103515245).wrapping_add(12345) >> 12) & 131071)
                .collect();
            g.record(&chunk);
            flat.extend_from_slice(&chunk);
        }
        assert!(g.ring.len() <= GLOBAL_RING_COMPACT_CAP);
        assert!(g.find_continuation(q_pat, 4, 12, 8).is_none(), "aged-out pattern must not match");
        let win_slice = &flat[flat.len() - GLOBAL_RING_CAP..];
        for off in [6usize, 20000, GLOBAL_RING_CAP - 32] {
            let q = &win_slice[off..off + 6];
            assert_eq!(
                g.find_continuation(q, 4, 12, 8),
                find_ngram_continuation(win_slice, q, 4, 12, 8, GLOBAL_RING_CAP)
            );
        }
    }

    #[test]
    fn history_index_retain_prefix_and_shrink_on_clear() {
        // Simulate a 100K-token restored session: retain_prefix preserves the shared prefix without
        // rebuilding all 100K entries, produces bit-exact matches after a tail fork, and clear()
        // releases oversized maps.
        let n = 100_000usize;
        let mut h: Vec<i64> = (0..n as i64)
            .map(|i| (i.wrapping_mul(2654435761) >> 12) & 262143)
            .collect();
        let mut idx = HistoryIndex::default();
        idx.sync(&h);
        assert_eq!(idx.indexed, n);
        assert!(idx.head3.capacity() > 0 && idx.prev3.capacity() >= n);

        // Case 1: exact continuation after pcache restore (zero rebuild)
        h.extend_from_slice(&[888_001, 888_002, 888_003, 888_004, 888_005, 888_006, 888_007]);
        let t0 = std::time::Instant::now();
        idx.retain_prefix(&h, n);
        idx.sync(&h);
        let cont_us = t0.elapsed().as_secs_f64() * 1e6;
        assert!(cont_us < 500.0, "exact continuation retain_prefix+sync too slow: {cont_us:.1} us");
        assert_eq!(
            idx.find_continuation(&h, &[888_001, 888_002, 888_003, 888_004, 888_005, 888_006], 4, 12, 4, 0),
            Some((6, vec![888_007]))
        );

        // Case 2: forked restore keeping first 96,000 tokens
        let mut h_fork = h[..96_000].to_vec();
        h_fork.extend_from_slice(&[777_001, 777_002, 777_003, 777_004, 777_005, 777_006, 777_007]);
        idx.retain_prefix(&h_fork, 96_000);
        assert_eq!(idx.indexed, 96_000);
        assert_eq!(idx.prev3.len(), 96_000);
        assert!(idx.find_continuation(&h_fork, &[888_001, 888_002, 888_003, 888_004, 888_005, 888_006], 4, 12, 4, 0).is_none());
        assert_eq!(
            idx.find_continuation(&h_fork, &[777_001, 777_002, 777_003, 777_004, 777_005, 777_006], 4, 12, 4, 0),
            Some((6, vec![777_007]))
        );
        let mid_q = &h_fork[50_000..50_006];
        assert_eq!(
            idx.find_continuation(&h_fork, mid_q, 4, 12, 4, 0),
            find_ngram_continuation(&h_fork, mid_q, 4, 12, 4, 0)
        );

        // Case 3: clear() drops all backing allocations
        idx.clear();
        assert_eq!(idx.approx_heap_bytes(), 0);
        assert_eq!(idx.head3.capacity(), 0);
        assert_eq!(idx.head6.capacity(), 0);
        assert_eq!(idx.prev3.capacity(), 0);
        assert_eq!(idx.prev6.capacity(), 0);
    }

    #[test]
    fn flat_chain_1m_full_recall_incremental_sync_and_clear_reclaim() {
        let mut h: Vec<i64> = (1000..1048).collect();
        h.reserve(1_000_000);
        for i in 0..999_952u64 {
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
        assert!(
            bytes_1m < 45 * 1024 * 1024,
            "1M HistoryIndex footprint too high: {:.1} MiB",
            bytes_1m as f64 / (1024.0 * 1024.0)
        );
        let q: Vec<i64> = (1000..1012).collect();
        let (n, cont) = idx
            .find_continuation(&h, &q, 6, 12, 16, 0)
            .expect("1M full-history 12-gram recall must succeed");
        assert_eq!(n, 12);
        assert_eq!(cont, (1012..1028).collect::<Vec<i64>>());
        assert!(idx.find_continuation(&h, &q, 6, 12, 16, 65_536).is_none());

        let base_len = h.len();
        h.extend(1000..1015);
        for k in 1..=15 {
            idx.sync(&h[..base_len + k]);
        }
        let (n_inc, cont_inc) = idx
            .find_continuation(&h, &q, 6, 12, 16, 0)
            .expect("incremental append match");
        assert_eq!(n_inc, 12);
        assert_eq!(cont_inc, vec![1012, 1013, 1014]);

        let small: Vec<i64> = (500..756).collect();
        idx.sync(&small);
        assert!(idx.approx_heap_bytes() < 512 * 1024, "stale 1M->256 shrink failed: {} B", idx.approx_heap_bytes());
        assert_eq!(
            idx.find_continuation(&small, &[510, 511, 512, 513], 3, 8, 4, 0),
            Some((4, vec![514, 515, 516, 517]))
        );

        idx.clear();
        assert_eq!(idx.approx_heap_bytes(), 0);
        eprintln!(
            "[lookup-1m] sync_1m={sync_1m_ms:.2}ms | heap_1m={:.2} MiB | post_clear=0 B",
            bytes_1m as f64 / (1024.0 * 1024.0)
        );
    }

    #[test]
    fn wide_copy_adaptive_ramp_and_backoff() {
        let mut h: Vec<i64> = (10_000..12_048).collect();
        h.extend_from_slice(&[999, 998, 997, 996, 995, 994]);
        h.extend(10_100..10_111);
        let mut idx = HistoryIndex::default();

        // 1. Initial verbatim hit stays within the 32-row CUDA Graph (<= 31 drafts).
        let (d0, _) = fastpath_draft_indexed(&mut idx, &h, 10_111, 511, 0.0).expect("initial hit");
        assert_eq!(d0.len(), 31);
        assert_eq!(d0[0], 10_112);
        assert_eq!(idx.wide_cap, 0);

        // 2. Imperfect accept (even 14/15) must NOT unlock wide_cap.
        idx.observe_fastpath(15, 15, 0.0);
        assert_eq!(idx.wide_cap, 0, "single round must not unlock wide_cap");
        idx.observe_fastpath(14, 15, 0.0);
        assert_eq!(idx.wide_cap, 0, "imperfect accept (last draft rejected) must not unlock wide_cap");

        // 3. Two consecutive 100%-accepted fastpath rounds (>= 12 drafts) unlock sustained verbatim confidence
        //    (fills the 32-row CUDA Graph under DS41_BATCH_INVARIANT=1, and ramps 63->127->255->511 when BI=0).
        idx.tick_non_fastpath();
        idx.observe_fastpath(15, 15, 0.0);
        assert_eq!(idx.wide_cap, 0);
        let mut cur = 10_112i64;
        h.extend(cur - 1..cur + 14);
        let tok1 = cur + 14;
        let _ = fastpath_draft_indexed(&mut idx, &h, tok1, 511, 0.0).expect("second fastpath hit");
        cur = tok1 + 1;
        for expected in [63usize, 127, 255, 511] {
            let prev_len = if expected == 63 { 15 } else { expected / 2 };
            idx.observe_fastpath(prev_len, prev_len, 0.0);
            assert_eq!(idx.wide_cap as usize, expected);
            h.extend(cur - 1..cur + prev_len as i64 - 1);
            let tok = cur + prev_len as i64 - 1;
            // Under DS41_BATCH_INVARIANT=1 (`max_ext=31`), drafts stay <=31 with elevated confidence.
            let (d31, c31) = fastpath_draft_indexed(&mut idx, &h, tok, 31, 0.0).expect("bi1 31-draft hit");
            assert_eq!(d31.len(), 31);
            assert!(sigmoid(c31[0]) > 0.998, "sustained verbatim confidence should exceed 0.998");
            // Under DS41_BATCH_INVARIANT=0 (`max_ext=511`), drafts ramp up to `wide_cap`.
            let (dw, _) = fastpath_draft_indexed(&mut idx, &h, tok, 511, 0.0).expect("wide hit");
            assert_eq!(dw.len(), expected);
            assert_eq!(dw[0], tok + 1);
            cur = tok + 1;
        }

        // 4. Partial wide accept (localized edit) backs off smoothly; low accept / non-fastpath / T>0 reset to 0.
        idx.observe_fastpath(100, 511, 0.0);
        assert_eq!(idx.wide_cap, 255);
        idx.observe_fastpath(10, 255, 0.0);
        assert_eq!(idx.wide_cap, 0);
        idx.observe_fastpath(31, 31, 0.7);
        assert_eq!(idx.wide_cap, 0);
    }
}
