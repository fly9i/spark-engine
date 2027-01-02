//! Prompt Lookup / N-gram draft extension & fast-path for DS41 speculative decoding (DS41_PROMPT_LOOKUP, default on).
//!
//! The indexes select candidate drafts only. Search compares original tokens,
//! preferring the longest suffix and the newest occurrence on ties. Equal
//! histories, ring contents and draft state give equal lookup decisions.
//! Verification remains responsible for sampling and committing output.
//! End-to-end equality also requires invariant verification across batch shapes.

// Fixed-size buckets within a tier. Zero is the end-of-chain sentinel.
// A bucket clash adds a comparison, never a false match or eviction.
// Place bounds away from typical chunk sizes and subsequent draft rows.
#[inline]
fn local_buckets(len: usize) -> usize {
    match len {
        0..=1536 => 1024,
        1537..=24576 => 16384,
        24577..=147456 => 65536,
        147457..=393216 => 262144,
        _ => 1 << 19,
    }
}

// A concentration estimate affects only the number of buckets, never
// which positions are indexed. Sample short runs at dispersed offsets.
fn repetitive(h: &[i64]) -> bool {
    let mut seen = [0u64; 8];
    for j in 0..32 {
        let i = (h.len() - 24) * j / 31;
        for end in i + 6..i + 22 {
            let slot = hash6(&h[end - 6..end]) as usize & 511;
            seen[slot >> 6] |= 1u64 << (slot & 63);
        }
    }
    seen.iter().map(|x| x.count_ones()).sum::<u32>() < 112
}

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
const RING_MASK: usize = GLOBAL_RING_CAP - 1;
const _: () = assert!(GLOBAL_RING_CAP.is_power_of_two() && GLOBAL_RING_CAP == (1 << 16));

// End positions are exclusive and must have a continuation. One link per
// end and gram size. Once a slot wraps, its old absolute position is too
// old for a valid match and is rejected before following the new link.
// A hash is only a bucket selector. Always verify the original tokens.
struct GlobalLookupRing {
    ring: Box<[i64]>,
    head: Box<[[u32; 2]]>,
    prev: Box<[[u16; 2]]>,
    end: usize,
    indexed: usize,
}

impl GlobalLookupRing {
    fn new() -> Self {
        Self {
            ring: vec![0; GLOBAL_RING_CAP].into_boxed_slice(),
            head: vec![[0; 2]; GLOBAL_RING_CAP].into_boxed_slice(),
            prev: vec![[0; 2]; GLOBAL_RING_CAP].into_boxed_slice(),
            end: 0,
            indexed: 0,
        }
    }
    fn record(&mut self, tokens: &[i64]) {
        if tokens.is_empty() { return; }
        let t = &tokens[tokens.len().saturating_sub(GLOBAL_RING_CAP)..];
        if self.end > u32::MAX as usize - t.len() {
            // Rebase by a whole number of turns. No token moves.
            self.end = GLOBAL_RING_CAP + (self.end & RING_MASK);
            self.head.fill([0; 2]);
            self.indexed = 0;
        }
        let at = self.end & RING_MASK;
        let a = t.len().min(GLOBAL_RING_CAP - at);
        self.ring[at..at + a].copy_from_slice(&t[..a]);
        self.ring[..t.len() - a].copy_from_slice(&t[a..]);
        self.end += t.len();
    }
    #[inline]
    fn three(&self, end: usize) -> u64 {
        hash3(self.ring[(end - 3) & RING_MASK], self.ring[(end - 2) & RING_MASK],
              self.ring[(end - 1) & RING_MASK])
    }
    // A live predecessor is strictly older than end and both are
    // in the last 65536 positions. Zero means the chain has expired.
    #[inline]
    fn link(head: &mut u32, end: usize) -> u16 {
        let prev = std::mem::replace(head, end as u32) as usize;
        let distance = end - prev;
        if prev == 0 || distance >= GLOBAL_RING_CAP { 0 } else { distance as u16 }
    }
    fn sync_incremental(&mut self) {
        let floor = self.end.saturating_sub(GLOBAL_RING_CAP);
        let begin = self.indexed.max(floor + 3);
        let (mut x0, mut x1, mut x2) = (0u64, 0u64, 0u64);
        for end in begin..self.end {
            let idx = end & RING_MASK;
            let h = self.three(end);
            self.prev[idx][0] = Self::link(&mut self.head[h as usize & RING_MASK][0], end);
            if end >= floor + 6 {
                let first = if end - begin >= 3 { x0 } else { self.three(end - 3) };
                let h6 = paired_key(first, h);
                self.prev[idx][1] = Self::link(&mut self.head[h6 as usize & RING_MASK][1], end);
            }
            (x0, x1, x2) = (x1, x2, h);
        }
        self.indexed = self.end;
    }
    fn find_continuation(&mut self, query: &[i64], min_n: usize, max_n: usize, max_ext: usize) -> Option<(usize, Vec<i64>)> {
        let floor = self.end.saturating_sub(GLOBAL_RING_CAP);
        let len = self.end - floor;
        if max_ext == 0 || min_n < 3 || min_n > max_n || query.len() < min_n || len <= min_n {
            return None;
        }
        self.sync_incremental();
        let max_n = max_n.min(query.len()).min(len - 1);
        let (n, end) = longest(self, query, min_n, max_n, floor, floor + min_n)?;
        let take = max_ext.min(self.end - end);
        let at = end & RING_MASK;
        let a = take.min(GLOBAL_RING_CAP - at);
        let mut out = Vec::with_capacity(take);
        out.extend_from_slice(&self.ring[at..at + a]);
        out.extend_from_slice(&self.ring[..take - a]);
        Some((n, out))
    }
}

// Both indexes visit positions newest first. The ring checks absolute
// positions against floor before accessing a link. A local window only
// limits the continuation position, matching find_ngram_continuation.
trait Postings {
    #[inline]
    fn possible(&self, _q: &[i64], _need: usize) -> bool { true }
    fn head(&self, wide: bool, hash: u64) -> usize;
    fn prev(&self, wide: bool, end: usize) -> usize;
    fn tok(&self, i: usize) -> i64;
}
impl Postings for GlobalLookupRing {
    #[inline]
    fn head(&self, wide: bool, hash: u64) -> usize { self.head[hash as usize & RING_MASK][wide as usize] as usize }
    #[inline]
    fn prev(&self, wide: bool, end: usize) -> usize {
        let distance = self.prev[end & RING_MASK][wide as usize] as usize;
        if distance == 0 { 0 } else { end - distance }
    }
    #[inline]
    fn tok(&self, i: usize) -> i64 { self.ring[i & RING_MASK] }
}
struct LocalPostings<'a>(&'a HistoryIndex, &'a [i64]);
// Store the end position and a certificate in one link. Tags 0..12
// count short chains. Only on the 13th post do we inspect older
// entries. Tags 13..61 then certify the common suffix of all posts,
// capped at 48 and at each older post's available history.
const END_BITS: u32 = 26;
const POSITION: u32 = (1 << END_BITS) - 1;
const PENDING: u32 = 12;
const KNOWN: u32 = PENDING + 1;
const TAIL: usize = 48;
const _: () = assert!(KNOWN + (TAIL as u32) < 1 << (32 - END_BITS));

#[inline]
fn shared_tail(h: &[i64], end: usize, old: usize, limit: usize) -> usize {
    for i in 1..=limit.min(old) {
        if h[end - i] != h[old - i] { return i - 1; }
    }
    limit
}

#[inline(never)]
fn initial_tail(h: &[i64], end: usize, mut old: usize, links: &[u32]) -> usize {
    let mut n = TAIL;
    while old != 0 && n != 0 {
        n = shared_tail(h, end, old, n);
        old = (links[old] & POSITION) as usize;
    }
    n
}

impl Postings for LocalPostings<'_> {
    #[inline]
    fn possible(&self, q: &[i64], need: usize) -> bool {
        if need <= 3 || self.0.position == u32::MAX { return true; }
        let head = self.0.head3[gram::<3>(q, 0) as usize & (self.0.head3.len() - 1)];
        // The newest post has already been examined. If it did not
        // match this required suffix, neither can any of its ancestors.
        (head >> END_BITS) < KNOWN + need as u32
    }
    #[inline]
    fn head(&self, wide: bool, hash: u64) -> usize {
        debug_assert!(!wide);
        (self.0.head3[hash as usize & (self.0.head3.len() - 1)] & self.0.position) as usize
    }
    #[inline]
    fn prev(&self, wide: bool, end: usize) -> usize {
        debug_assert!(!wide);
        (self.0.prev3[end] & self.0.position) as usize
    }
    #[inline]
    fn tok(&self, i: usize) -> i64 { self.1[i] }
}

#[inline]
fn gram<const N: usize>(q: &[i64], off: usize) -> u64 {
    let end = q.len() - off;
    if N == 6 { hash6(&q[end - 6..end]) }
    else { hash3(q[end - 3], q[end - 2], q[end - 1]) }
}
#[inline]
fn matched(p: &impl Postings, q: &[i64], end: usize, floor: usize, max: usize) -> usize {
    let mut n = 0;
    while n < max.min(end - floor) && p.tok(end - 1 - n) == q[q.len() - 1 - n] { n += 1; }
    n
}

// A common suffix may have thousands of posts. Any older candidate
// must beat best (ties lose), so it must contain every gram in the
// last max(min, best + 1) query tokens. Switch to an earlier gram if
// its newest possible aligned end skips part of the remaining chain.
#[cold]
fn finish_chain<const N: usize>(p: &impl Postings, q: &[i64], range: (usize, usize),
    floor: usize, lo: usize, next: usize, best: &mut (usize, usize)) {
    let (mut hit, mut shift) = (next, 0);
    loop {
        let need = range.0.max(best.0 + 1);
        if !p.possible(q, need) { return; }
        let low = lo.max(floor + need);
        if hit < low - shift { return; }
        let bound = hit + shift;
        let mut score = bound;
        // The current posting is the newest unexamined aligned end.
        // A different gram may be used when its newest feasible end is
        // within that bound. Looking farther back ranks lists only: it
        // never changes the first position actually tested.
        for off in (0..=need - N).rev() {
            if off == shift { continue; }
            let mut head = p.head(N == 6, gram::<N>(q, off));
            if head > bound - off { head = p.prev(N == 6, head); }
            if head < low - off { return; }
            if head > bound - off { continue; }
            let sample = p.prev(N == 6, head);
            let age = if sample < low - off { off } else { sample + off };
            if age < score {
                score = age;
                hit = head;
                shift = off;
            }
        }
        loop {
            let end = hit + shift;
            let n = matched(p, q, end, floor, range.1);
            hit = p.prev(N == 6, hit);
            if n >= need {
                *best = (n, end);
                if n == range.1 { return; }
                // The next candidate has to satisfy a stronger suffix.
                break;
            }
            if hit < low - shift { return; }
        }
    }
}

#[inline]
fn chain<const N: usize>(p: &impl Postings, q: &[i64], min: usize, max: usize,
                          floor: usize, lo: usize) -> Option<(usize, usize)> {
    let lo = lo.max(floor + min);
    let mut end = p.head(N == 6, gram::<N>(q, 0));
    let mut best = (0, 0);
    let mut left = if N == 6 { 16 } else { 4 };
    while end >= lo {
        let n = matched(p, q, end, floor, max);
        if n >= min && n > best.0 {
            best = (n, end);
            if n == max { break; }
        }
        end = p.prev(N == 6, end);
        left -= 1;
        if left == 0 && end >= lo {
            finish_chain::<N>(p, q, (min, max), floor, lo, end, &mut best);
            break;
        }
    }
    (best.0 != 0).then_some(best)
}
#[inline]
fn longest(p: &impl Postings, q: &[i64], min: usize, max: usize, floor: usize, lo: usize) -> Option<(usize, usize)> {
    if min > max { return None; }
    if max >= 6 {
        if let Some(v) = chain::<6>(p, q, min.max(6), max, floor, lo) { return Some(v); }
    }
    if min >= 6 { return None; }
    chain::<3>(p, q, min, max.min(5), floor, lo)
}


static GLOBAL_RING: std::sync::OnceLock<std::sync::Mutex<GlobalLookupRing>> = std::sync::OnceLock::new();
fn global_ring() -> &'static std::sync::Mutex<GlobalLookupRing> {
    GLOBAL_RING.get_or_init(|| std::sync::Mutex::new(GlobalLookupRing::new()))
}

/// Touch the lookup pages before serving. Lazy zero pages otherwise
/// fault in scattered buckets on the first several decode rounds.
pub(super) fn prepare_global() {
    if !prompt_lookup_on() || !global_lookup_on() { return; }
    let mut g = global_ring().lock().unwrap();
    if g.end == 0 {
        g.ring.fill(0);
        g.head.fill([0; 2]);
        g.prev.fill([0; 2]);
    }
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

/// Search window in tokens (`0` = full history via incremental posting chains; explicit >0 restricts to trailing N tokens).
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
    // The three products are independent. Only the low bits select
    // local buckets, so fold high product bits down before indexing.
    let m = (a as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (b as u64).wrapping_mul(0xd6e8_feb8_6659_fd93).rotate_left(21)
        ^ (c as u64).wrapping_mul(0x94d0_49bb_1331_11eb).rotate_left(42);
    m ^ (m >> 32)
}

#[inline]
fn paired_key(first: u64, last: u64) -> u64 {
    mix64(first ^ last.rotate_left(29))
}

#[inline]
fn hash6(s: &[i64]) -> u64 {
    debug_assert!(s.len() >= 6);
    let h0 = hash3(s[0], s[1], s[2]);
    let h1 = hash3(s[3], s[4], s[5]);
    paired_key(h0, h1)
}

fn head_fingerprint(h: &[i64]) -> u64 {
    let n = h.len().min(8);
    let mut acc = 0x517c_c1b7_2722_0a95u64;
    for &t in &h[..n] {
        acc = mix64(acc.rotate_left(13) ^ (t as u64));
    }
    acc
}

/// Incremental three-token posting chains over a store's committed history.
/// A bucket head encodes the latest exclusive end plus an optional bound
/// on shared suffixes. Each link retains the full previous head, making
/// rollback exact. Long matches may use any mandatory three-token anchor.
/// The global sliding ring has a separate pair of fixed-width indexes.
///
/// - `clear()` drops all backing allocations immediately so idle/evicted stores retain 0 bytes.
/// - Also tracks rank-0 fast-path streak & cooldown for `temp > 0` adaptive gating.
#[derive(Default)]
pub struct HistoryIndex {
    position: u32,
    indexed: usize,
    head_sig: u64,
    last_tok: i64,
    head3: Vec<u32>,
    prev3: Vec<u32>,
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
        self.position = 0;
        self.last_tok = 0;
        self.head3 = Vec::new();
        self.prev3 = Vec::new();
        self.fp_streak = 0;
        self.fp_cooldown = 0;
        self.wide_cap = 0;
    }

    /// Old history is about to be discarded. Pop a short fork in reverse
    /// insertion order, O(discarded tokens) rather than a map-wide scan.
    /// A long fork, e.g. a short periodic key repeated many times, is
    /// cheaper to handle with retain_prefix once the load completes.
    pub(super) fn before_restore(&mut self, old: &[i64], keep: usize) {
        if keep == 0 || self.indexed == 0 || self.indexed > old.len()
            || old[self.indexed - 1] != self.last_tok || head_fingerprint(old) != self.head_sig {
            self.clear();
            return;
        }
        if keep >= self.indexed { return; }
        if keep < 4096 {
            self.clear();
            return;
        }
        let removed = self.indexed - keep;
        if removed > 8192 || removed.saturating_mul(8) > self.head3.capacity() {
            return;
        }
        self.pop_tail(old, keep);
    }

    // Snapshot ownership certifies the original history slice. Remove the
    // discarded continuation while its token ids are still available.
    // Unlike a disk restore, even a short prompt can keep its whole index.
    pub(super) fn rewind_prompt(&mut self, history: &mut Vec<i64>, keep: usize) {
        assert!(keep <= history.len());
        let lim = keep.max(4096).saturating_mul(4);
        if keep < 8 || self.indexed > history.len() || self.prev3.capacity() > lim
            || (self.indexed > 0 && (self.head_sig != head_fingerprint(history)
                || self.last_tok != history[self.indexed-1])) {
            self.clear();
        } else if self.indexed > keep && self.indexed - keep <= 8192 {
            self.pop_tail(history, keep);
        }
        history.truncate(keep);
        // Includes the partial/lazy-index case. Reset all adaptive draft
        // state even when no postings need to be removed.
        self.retain_prefix(history, keep);
    }

    fn pop_tail(&mut self, old: &[i64], keep: usize) {
        debug_assert!(keep >= 8 && keep < self.indexed && self.indexed <= old.len());
        fn pop(map: &mut [u32], key: u32, end: usize, prev: u32, position: u32) -> bool {
            let head = &mut map[key as usize & (map.len() - 1)];
            if (*head & position) != end as u32 { return false; }
            *head = prev;
            true
        }
        for end in (keep..self.indexed).rev() {
            let k3 = hash3(old[end - 3], old[end - 2], old[end - 1]) as u32;
            if !pop(&mut self.head3, k3, end, self.prev3[end], self.position) {
                self.clear();
                return;
            }
        }
        self.prev3.truncate(keep);
        self.indexed = keep;
        self.last_tok = old[keep - 1];
    }

    /// Preserve already-indexed flat-chain postings across a `pcache` incremental prefix restore (`keep_len` tokens
    /// verified identical to the previous store prefix). Rewinds any chain head `>= new_idx` along `prev` and
    /// truncates `prev3` to `new_idx`, avoiding a full rebuild on the first decode round after restore.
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
        // Matching endpoints alone cannot certify a reused middle.
        if self.indexed <= keep_len && self.indexed <= history.len() && history[self.indexed - 1] == self.last_tok {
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
        fn rewind(map: &mut [u32], prev: &[u32], lim: u32, position: u32) {
            for head in map {
                while (*head & position) >= lim { *head = prev[(*head & position) as usize]; }
            }
        }
        rewind(&mut self.head3, &self.prev3, lim, self.position);
        self.prev3.truncate(new_idx);
        self.indexed = new_idx;
        self.last_tok = history[new_idx - 1];
        self.fp_streak = 0;
        self.fp_cooldown = 0;
        self.wide_cap = 0;
    }

    /// The scoped worker never owns speculative rows or a model handle.
    /// On spawn failure the next lookup performs the ordinary lazy sync.
    pub(super) fn during_prompt<T>(
        &mut self, history: &[i64], last: bool, chunk: usize, run: impl FnOnce() -> T,
    ) -> T {
        if (!last && chunk < 4096) || history.len().saturating_sub(self.indexed) < 4096 {
            return run();
        }
        std::thread::scope(|scope| {
            let worker = std::thread::Builder::new().name("lookup".into())
                .spawn_scoped(scope, || self.sync(history));
            let output = run();
            if let Ok(thread) = worker {
                thread.join().expect("prompt lookup worker");
            }
            output
        })
    }

    /// Index an append-only history. On a fork call retain_prefix with
    /// the certified common length, or clear before replacing the history.
    /// A length, head or endpoint mismatch forces a rebuild as a safeguard.
    pub fn sync(&mut self, history: &[i64]) {
        if history.is_empty() {
            if self.indexed > 0 || self.prev3.capacity() > 0 {
                self.clear();
            }
            return;
        }
        assert!(history.len() <= u32::MAX as usize, "history exceeds 32-bit position range");
        let sig = head_fingerprint(history);
        let stale = history.len() < self.indexed
            || (self.indexed > 0 && (sig != self.head_sig || history[self.indexed - 1] != self.last_tok));
        let mut target = local_buckets(history.len());
        if target > 65536 {
            // Re-estimate only on the first build or at coarse boundaries.
            if !stale && self.indexed > 0 && self.indexed >> 16 == history.len() >> 16
                && local_buckets(self.indexed) == target {
                target = self.head3.len();
            } else if repetitive(history) {
                target = 65536;
            }
        }
        let buckets = self.head3.len();
        // Grow only at tier crossings. Retain a modestly larger table
        // after a fork, avoiding rebuilds for repeated short rollbacks.
        let position = if history.len() <= POSITION as usize + 1 { POSITION } else { u32::MAX };
        let resize = buckets < target || buckets > target * 4 || self.position != position;
        self.position = position;
        if !stale && !resize && self.indexed == history.len() {
            return;
        }
        if stale {
            self.wide_cap = 0;
            let lim = history.len().max(4096).saturating_mul(4);
            if self.prev3.capacity() > lim {
                self.prev3 = Vec::new();
                    }
        }
        if resize {
            self.indexed = 0;
            self.head3 = vec![0; target];
        } else if stale {
            self.indexed = 0;
            self.head3.fill(0);
        }
        let start = self.indexed;
        // Leave a bounded append margin when first indexing a long
        // prompt. Leave space for generation past common chunk boundaries.
        if history.len() >= 4096 && (start == 0 || self.prev3.capacity() < history.len()) {
            let target = if history.len() > 131072 {
                history.len().next_multiple_of(131072) + 1024
            } else {
                history.len() + 1024
            };
            self.prev3.reserve_exact(target.saturating_sub(self.prev3.len()));
        }
        self.prev3.resize(history.len(), 0);

        // Valid `end` values are >= 3 (so `0u32` is an unambiguous end-of-chain sentinel) and `< history.len()`.
        // Decoding the position in each link yields an earlier end or zero.
        let mask = self.head3.len() - 1;
        if position == u32::MAX {
            // Exceptionally large histories use all 32 position bits.
            for end in start.max(3)..history.len() {
                let k = hash3(history[end - 3], history[end - 2], history[end - 1]) as usize;
                self.prev3[end] = std::mem::replace(&mut self.head3[k & mask], end as u32);
            }
        } else {
            let mut aligned = (0usize, 0usize);
            for end in start.max(3)..history.len() {
                let k = hash3(history[end - 3], history[end - 2], history[end - 1]) as usize;
                let head = &mut self.head3[k & mask];
                let old = *head;
                self.prev3[end] = old;
                let tag = old >> END_BITS;
                if tag < PENDING {
                    aligned.0 = 0;
                    *head = ((old & !POSITION) + (1 << END_BITS)) | end as u32;
                    continue;
                }
                let next = if tag == KNOWN {
                    // A mismatch at the last token is permanent until rewind.
                    aligned.0 = 0;
                    KNOWN
                } else {
                    let prev = (old & POSITION) as usize;
                    let n = if tag == PENDING {
                        initial_tail(history, end, prev, &self.prev3)
                    } else if aligned.0 + 1 == prev && aligned.1 + 1 >= (tag - KNOWN) as usize {
                        // Consecutive pairs inherit a proven lower bound.
                        // Compare just the one new token, never the hash.
                        if history[end - 1] == history[prev - 1] {
                            (tag - KNOWN) as usize
                        } else {
                            0
                        }
                    } else {
                        shared_tail(history, end, prev, (tag - KNOWN) as usize)
                    };
                    aligned = (prev, n);
                    KNOWN + n as u32
                };
                *head = (next << END_BITS) | end as u32;
            }
        }
        self.indexed = history.len();
        self.head_sig = sig;
        self.last_tok = history[history.len() - 1];
    }

    #[cfg(test)]
    fn approx_heap_bytes(&self) -> usize {
        let map_bytes = self.head3.capacity() * std::mem::size_of::<u32>();
        let vec_bytes = self.prev3.capacity() * std::mem::size_of::<u32>();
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

    /// Newest-first lookup for the longest suffix of `query` (in `min_n..=max_n`) occurring anywhere in `history`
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
        if max_ext == 0 || min_n == 0 || min_n > max_n || qlen < min_n || hlen <= min_n {
            return None;
        }
        if min_n < 3 {
            let win = if window == 0 { hlen } else { window };
            return find_ngram_continuation(history, query, min_n, max_n, max_ext, win);
        }
        let (n, end) = self.match_end(history, query, min_n, max_n, max_ext, window)?;
        let take = max_ext.min(hlen - end);
        Some((n, history[end..end + take].to_vec()))
    }

    fn match_end(
        &mut self,
        history: &[i64],
        query: &[i64],
        min_n: usize,
        max_n: usize,
        max_ext: usize,
        window: usize,
    ) -> Option<(usize, usize)> {
        let qlen = query.len();
        let hlen = history.len();
        if max_ext == 0 || min_n < 3 || qlen < min_n || hlen <= min_n { return None; }
        self.sync(history);
        let max_n = max_n.min(qlen).min(hlen - 1);
        let lo = if window == 0 { min_n } else { hlen.saturating_sub(window).max(min_n) };
        if min_n > max_n { return None; }
        chain::<3>(&LocalPostings(self, history), query, min_n, max_n, 0, lo)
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
    if max_ext == 0 || min_n == 0 || min_n > max_n || qlen < min_n || hlen <= min_n {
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

fn build_query<'a>(buf: &'a mut [i64], history: &[i64], tok: i64, prefix: &[i64]) -> &'a [i64] {
    let cap = buf.len();
    if prefix.len() >= cap {
        buf.copy_from_slice(&prefix[prefix.len() - cap..]);
        return buf;
    }
    let n = history.len().min(cap - 1 - prefix.len());
    buf[..n].copy_from_slice(&history[history.len() - n..]);
    buf[n] = tok;
    let end = n + 1 + prefix.len();
    buf[n + 1..end].copy_from_slice(prefix);
    &buf[..end]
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

/// Extend (or override low-confidence tail of) DSpark's drafts using n-gram matches in `history` (indexed full history).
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

#[allow(dead_code)]
pub fn apply_lookup_indexed(
    idx: &mut HistoryIndex, history: &[i64], tok: i64,
    drafts: &mut Vec<i64>, confs: &mut Vec<f32>, room: usize, cap: usize, temp: f32,
) {
    edit_lookup(idx, history, tok, drafts, confs, room, cap, temp, None);
}

#[derive(Debug, Eq, PartialEq)]
pub(super) enum LookupEdit { Keep, Append, Replace }

/// Only mutate the candidate after checking the retained prefix and the
/// entire proposed suffix. This avoids cloning two vectors for rollback
/// on every row, including rows where there is no lookup hit.
pub(super) fn edit_lookup(
    idx: &mut HistoryIndex,
    history: &[i64],
    tok: i64,
    drafts: &mut Vec<i64>,
    confs: &mut Vec<f32>,
    room: usize,
    cap: usize,
    temp: f32,
    vocab: Option<i64>,
) -> LookupEdit {
    use LookupEdit::*;
    let valid = |prefix: &[i64], suffix: &[i64]| {
        vocab.is_none_or(|n| prefix.iter().chain(suffix).all(|&id| id >= 0 && id < n))
    };
    if !prompt_lookup_on() || room == 0 || history.len() < 4 {
        return Keep;
    }
    let max_total = lookup_max().min(cap).min(room);
    if max_total == 0 {
        return Keep;
    }
    let win = lookup_window();
    // Mode 2: if DSpark loses confidence early, override from that point with a strong exact n-gram match
    // (min_n=4 at T==0, stricter min_n=6 at T>0 so free-thinking prose is untouched).
    let thr = override_p();
    if let Some(k) = confs.iter().position(|&c| sigmoid(c) < thr) {
        if k < max_total {
            let min_n = if temp > 0.0 { 6 } else { 4 };
            let mut buf = [0; 12];
            let q = build_query(&mut buf, history, tok, &drafts[..k]);
            if let Some((n, end)) = idx.match_end(history, q, min_n, 12, max_total - k, win) {
                let cont = &history[end..end + (max_total - k).min(history.len() - end)];
                if !cont.is_empty() && cont[0] != drafts[k] {
                    if !valid(&drafts[..k], cont) { return Keep; }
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
                    return Replace;
                }
            }
        }
    }
    // Mode 1: extend past DSpark's drafts when the chain is still confident and `room` allows more drafts.
    if max_total <= drafts.len() {
        return Keep;
    }
    if confs.last().is_some_and(|&c| sigmoid(c) < 0.40) {
        return Keep;
    }
    let mut buf = [0; 12];
    let q = build_query(&mut buf, history, tok, drafts);
    let take = max_total - drafts.len();
    let owned;
    let (n, cont) = if let Some((n, end)) = idx.match_end(history, q, 3, 12, take, win) {
        (n, &history[end..end + take.min(history.len() - end)])
    } else if global_lookup_on() {
        let hit = global_ring().lock().unwrap().find_continuation(q, 4, 12, take);
        let Some((n, tokens)) = hit else { return Keep; };
        owned = tokens;
        (n, owned.as_slice())
    } else {
        return Keep;
    };
    if !valid(drafts, cont) { return Keep; }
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
    Append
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
    indexed_copy(idx, history, tok, max_ext, temp, false)
}

// A longer exact suffix can recover a distant verbatim copy when the last
// few words occur in multiple places. Only the rank-zero greedy planner
// enables this search. Never extend past an observed history boundary.
pub(super) fn indexed_copy(
    idx: &mut HistoryIndex, history: &[i64], tok: i64, max_ext: usize, temp: f32, stable: bool,
) -> Option<(Vec<i64>, Vec<f32>)> {
    let (v, c, _) = copy_plan(idx, history, tok, max_ext, temp, stable, None)?;
    Some((v, c))
}

mod forward;
pub(super) mod keyed;
pub(super) mod group;

pub(super) fn copy_plan(
    idx: &mut HistoryIndex, history: &[i64], tok: i64, max_ext: usize, temp: f32, stable: bool,
    answer: Option<&[i64]>,
) -> Option<(Vec<i64>, Vec<f32>, bool)> {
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
    let ctx = if stable && temp == 0.0 { 48 } else { 16 };
    let mut buf = [0; 48];
    let q = build_query(&mut buf[..ctx], history, tok, &[]);
    let hit = idx.match_end(history, q, min_n, ctx, max_ext, lookup_window());
    // match_end has synced the posting chain even if the current suffix
    // ends inside a replacement and the ordinary lookup missed.
    if let Some(a) = answer.filter(|a| stable && temp == 0. && a.last() == Some(&tok) && forward::enabled()) {
        if let Some(offer) = forward::offer(idx, history, a, max_ext, lookup_window()) {
            return Some(offer);
        }
    }
    let (n, end) = hit?;
    let proposal = answer.and_then(|output| super::repeat::align(history, output, end, max_ext, lookup_window()));
    let aligned = proposal.is_some();
    let avail = proposal.as_ref().map_or(max_ext.min(history.len() - end), Vec::len);
    if avail < min_cont {
        return None;
    }
    let wide = if stable && temp == 0.0 && n >= 32 { idx.wide_cap.max(63) } else { idx.wide_cap };
    let continuous = stable && temp == 0. && super::repeat::rate_mode() == 3;
    // Preserve an exact remaining copy past a power-of-two boundary.
    // A newly observed edit does not yet justify a full 64-row verify.
    let snapped = if aligned { avail.min(31) }
        else if continuous && n >= 32 && wide >= 63 { avail }
        else { snap_fastpath_len(n, avail, max_ext, idx.fp_streak, wide, temp) };
    let cont = if let Some(mut v) = proposal {
        v.truncate(snapped);
        v
    } else {
        history[end..end + snapped.min(avail)].to_vec()
    };
    let wide_sustained = temp <= 0.0 && wide > 31 && n >= 8;
    let base_p = if aligned { 0.989f32 } else if temp > 0.0 {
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
    let decay = if aligned { 0.9995f32 } else if wide_sustained {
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
    Some((cont, confs, aligned))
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
    let mut buf = [0; 12];
    let q = build_query(&mut buf, history, tok, &[]);
    let win = lookup_window();
    let hit = idx.find_continuation(history, q, min_n, 12, max_ext, win).or_else(|| {
        if !global_lookup_on() {
            return None;
        }
        let mut g = global_ring().lock().unwrap();
        g.find_continuation(q, min_n, 12, max_ext)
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
    fn long_same_suffix_and_newest_ties() {
        for (len, suffix) in [(4, 3), (5, 4), (7, 6), (12, 6), (48, 47)] {
            let q: Vec<i64> = (0..len as i64).collect();
            let mut h = q.clone();
            h.push(911);
            h.extend_from_slice(&q);
            h.push(912);
            for t in 0..257 {
                h.extend_from_slice(&q[len - suffix..]);
                h.push(10000 + t);
            }
            let mut local = HistoryIndex::default();
            let mut ring = GlobalLookupRing::new();
            ring.record(&h);
            for min in [3, 4, len] {
                let expected = Some((len, vec![912]));
                assert_eq!(local.find_continuation(&h, &q, min, len, 1, 0), expected);
                assert_eq!(ring.find_continuation(&q, min, len, 1), expected);
                assert_eq!(local.find_continuation(&h, &q, min, len, 1, 12),
                           find_ngram_continuation(&h, &q, min, len, 1, 12));
            }
        }
    }

    #[test]
    fn bucket_collision_never_skips_token_comparison() {
        // Find a pair with matching low bits in *both* tables.
        let mut seen = vec![0i64; GLOBAL_RING_CAP];
        let (first, second) = (1..=GLOBAL_RING_CAP as i64 + 1).find_map(|tok| {
            let b = hash3(1, 2, tok) as usize & RING_MASK;
            let last = std::mem::replace(&mut seen[b], tok);
            (last != 0).then_some((last, tok))
        }).unwrap();
        let q = [1, 2, first];
        let h = [1, 2, first, -11, 1, 2, second, -22];
        let mut local = HistoryIndex::default();
        let mut ring = GlobalLookupRing::new();
        ring.record(&h);
        let expected = Some((3, vec![-11]));
        assert_eq!(ring.find_continuation(&q, 3, 3, 1), expected);
        assert_eq!(local.find_continuation(&h, &q, 3, 3, 1, 0), expected);
        assert_eq!(local.find_continuation(&h, &q, 3, 3, 1, 1), None);
    }

    #[test]
    fn overwritten_ring_and_absolute_position_rollover() {
        let mut g = GlobalLookupRing::new();
        let cap = GLOBAL_RING_CAP;
        let h: Vec<i64> = (0..(cap * 4) as i64).collect();
        g.record(&h[..cap - 1]);
        g.sync_incremental();
        g.record(&h[cap - 1..cap * 2 - 1]);
        g.sync_incremental();
        assert_eq!(g.end & RING_MASK, usize::MAX & RING_MASK);
        g.end = usize::MAX;
        // Continuation crosses the physical end of the array.
        g.record(&h[cap * 2 - 1..cap * 2 + 7]);
        let q = &h[cap * 2 - 9..cap * 2 - 2];
        assert_eq!(g.find_continuation(q, 4, 8, 5),
                   Some((7, h[cap * 2 - 2..cap * 2 + 3].to_vec())));
        g.record(&h[cap * 2 + 7..]);
        assert_eq!(g.find_continuation(q, 4, 8, 1), None);
        let earliest = &h[cap * 3..cap * 3 + 6];
        assert_eq!(g.find_continuation(earliest, 6, 6, 1),
                   Some((6, vec![(cap * 3 + 6) as i64])));
        assert_eq!(g.find_continuation(&h[cap * 3 - 1..cap * 3 + 5], 6, 6, 1), None);
    }

    #[test]
    fn tier_boundaries_and_fork_reuse() {
        let mut h: Vec<i64> = (0..400000).collect();
        let mut idx = HistoryIndex::default();
        for boundary in [1536, 24576, 147456, 393216] {
            idx.sync(&h[..boundary]);
            let full = boundary + 13;
            idx.sync(&h[..full]);
            let heads = idx.head3.as_ptr();
            idx.before_restore(&h[..full], boundary);
            h[boundary..full].fill(-1);
            idx.retain_prefix(&h[..full], boundary);
            idx.sync(&h[..full]);
            if boundary > 1536 { assert_eq!(heads, idx.head3.as_ptr()); }
            for off in [0, boundary - 23, boundary - 6, boundary] {
                let q = &h[off..off + 6];
                assert_eq!(idx.find_continuation(&h[..full], q, 4, 12, 3, 0),
                           find_ngram_continuation(&h[..full], q, 4, 12, 3, 0));
            }
        }
    }

    #[test]
    fn shared_suffixes_are_certified_across_incremental_insert_and_rewind() {
        // Include very short first occurrences, repeated positions interrupted
        // by unrelated tokens, and collisions between different triples.
        let mut h = Vec::new();
        for i in 0..230 {
            h.extend(0i64..60);
            h.push(if i % 19 == 0 { -(i as i64) } else { 13 });
            h.extend_from_slice(&[9, 7, 5, 3, 1, 9, 7, 5]);
        }
        let mut idx = HistoryIndex::default();
        for n in (13..h.len()).step_by(97) { idx.sync(&h[..n]); }
        idx.sync(&h);
        let mut all = HistoryIndex::default();
        all.sync(&h);
        assert_eq!(idx.head3, all.head3);
        assert_eq!(idx.prev3, all.prev3);
        let mut checked = 0;
        for &head in &idx.head3 {
            let tag = head >> END_BITS;
            if tag <= KNOWN || idx.position == u32::MAX { continue; }
            let n = (tag - KNOWN) as usize;
            let end = (head & POSITION) as usize;
            let mut prior = (idx.prev3[end] & POSITION) as usize;
            while prior != 0 {
                let take = n.min(prior);
                assert_eq!(h[end - take..end], h[prior - take..prior]);
                prior = (idx.prev3[prior] & POSITION) as usize;
                checked += 1;
            }
        }
        if idx.position != u32::MAX { assert!(checked > 5000); }
        let keep = h.len() - 411;
        idx.before_restore(&h, keep);
        h[keep..].fill(-42);
        idx.retain_prefix(&h, keep);
        idx.sync(&h);
        let mut fresh = HistoryIndex::default();
        fresh.sync(&h);
        assert_eq!(idx.head3, fresh.head3);
        assert_eq!(idx.prev3, fresh.prev3);
    }

    #[test]
    fn partial_patterns_cannot_mask_an_older_full_match() {
        let mut idx = HistoryIndex::default();
        for len in [4, 5, 6, 7, 9, 12, 48] {
            let q: Vec<_> = (1..=len as i64).collect();
            let mut pattern = q[1..].to_vec();
            pattern.push(101);
            pattern.extend_from_slice(&q[..len - 1]);
            pattern.push(199);
            for full in [false, true] {
                let mut h = if full { [q.as_slice(), &[321]].concat() } else { vec![] };
                h.extend(pattern.repeat(400));
                idx.clear();
                for min in [3, len] {
                    for win in [0, 14, 150, h.len() - len] {
                        assert_eq!(idx.find_continuation(&h, &q, min, len, 5, win),
                            find_ngram_continuation(&h, &q, min, len, 5, win));
                    }
                }
            }
        }
    }

    #[test]
    fn validated_draft_edit_does_not_leak_placeholder_or_partial_changes() {
        let mut idx = HistoryIndex::default();
        for id in [-1, 64, i64::MAX, 7] {
            let h = [1, 2, 3, 4, 5, 6, id, 8];
            for append in [false, true] {
                let mut d = vec![2, 3, 4];
                let mut c = vec![3.0; 3];
                if !append { d.extend_from_slice(&[51, 53]); c.extend_from_slice(&[-2.0, -2.0]); }
                let before = (d.clone(), c.clone());
                idx.clear();
                let op = edit_lookup(&mut idx, &h, 1, &mut d, &mut c, 8, 8, 0.0, Some(64));
                if id == 7 {
                    assert_eq!(op, if append { LookupEdit::Append } else { LookupEdit::Replace });
                    assert_eq!(d, h[1..]);
                    assert_eq!(d.len(), c.len());
                } else {
                    assert_eq!(op, LookupEdit::Keep);
                    assert_eq!((d, c), before);
                }
            }
        }
    }

    #[test]
    fn ring_u32_rollover_with_valid_links_and_partial_first_turn() {
        let cap = GLOBAL_RING_CAP;
        let mut g = GlobalLookupRing::new();
        let h: Vec<_> = (0..cap + 13).map(|i| i as i64).collect();
        g.record(&h[..cap - 1]);
        g.sync_incremental();
        // The logical address moves by complete turns only.
        g.end = u32::MAX as usize;
        g.indexed = g.end;
        g.record(&h[cap - 1..]);
        assert_eq!(g.end & RING_MASK, 13);
        assert!(g.end < 3 * cap);
        for i in [13, 117, cap - 22, cap - 6, cap + 4] {
            let q = &h[i..i + 8];
            assert_eq!(g.find_continuation(q, 3, 8, 16),
                find_ngram_continuation(&h[13..], q, 3, 8, 16, 0));
        }
    }

    #[test]
    fn stack_query_keeps_exact_suffix() {
        let history: Vec<i64> = (0..80).collect();
        let prefix: Vec<i64> = (90..160).collect();
        for cap in [0, 1, 12, 16, 48] {
            for n in [0, 7, 12, 80] {
                for m in [0, 3, 11, 12, 13, 70] {
                    let mut scratch = [0; 48];
                    let whole = [&history[..n], &[81], &prefix[..m]].concat();
                    assert_eq!(build_query(&mut scratch[..cap], &history[..n], 81, &prefix[..m]),
                               &whole[whole.len().saturating_sub(cap)..]);
                }
            }
        }
    }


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
    fn indexed_ring_matches_scan() {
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
    fn longest_aligned_copy_avoids_recent_decoy() {
        let src: Vec<i64> = (701..861).collect();
        let mut h = src.clone();
        h.extend_from_slice(&src[32..48]);
        h.extend(501..601);
        h.extend_from_slice(&src[..47]);
        let snapshot = h.clone();
        let mut idx = HistoryIndex::default();
        let (d, _) = fastpath_draft_indexed(&mut idx, &h, src[47], 31, 0.).unwrap();
        assert_eq!(d[0], 501);
        for cap in [5, 7, 15, 23, 31, 63] {
            let (d, c) = indexed_copy(&mut idx, &h, src[47], cap, 0., true).unwrap();
            assert_eq!(d, src[48..48+cap]);
            assert!(c.iter().all(|x| x.is_finite()));
            assert_eq!(c.len(), d.len());
        }
        idx.observe_fastpath(0, 63, 0.);
        assert!(indexed_copy(&mut idx, &h, src[47], 63, 0., true).is_none());
        assert_eq!(h, snapshot);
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
    fn global_lookup_ring_rolling_full_window_is_exact() {
        // Fill past GLOBAL_RING_CAP (65536) and past (GLOBAL_RING_CAP * 2) (131072) in small
        // decode-sized chunks, verifying bit-exact equivalence against naive scanning of the
        // trailing 65,536 tokens and ensuring O(1) incremental latency (no full rebuild per round).
        let mut g = GlobalLookupRing::new();
        let mut flat: Vec<i64> = Vec::with_capacity((GLOBAL_RING_CAP * 2) + 4096);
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

        // Push another 66,000 tokens to cross two turns past (GLOBAL_RING_CAP * 2) and age out `pattern`.
        for blk in 0..660i64 {
            let chunk: Vec<i64> = (0..100i64)
                .map(|j| ((blk * 100 + j).wrapping_mul(1103515245).wrapping_add(12345) >> 12) & 131071)
                .collect();
            g.record(&chunk);
            flat.extend_from_slice(&chunk);
        }
        assert_eq!(g.ring.len(), GLOBAL_RING_CAP);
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
    fn same_endpoint_fork_is_not_an_exact_continuation() {
        fn equal(a: &HistoryIndex, b: &HistoryIndex) {
            assert_eq!(a.head3, b.head3);
            assert_eq!(a.prev3, b.prev3);
            assert_eq!((a.indexed, a.head_sig, a.last_tok), (b.indexed, b.head_sig, b.last_tok));
        }
        for cycle in [13usize, 65536] {
            for early in [false, true] {
                let mut h: Vec<i64> = (0..16384).map(|i| (i % cycle) as i64).collect();
                let mut idx = HistoryIndex::default();
                idx.sync(&h);
                for (i, keep) in [16384, 16380, 16310, 14000, 4096, 4095, 8192, 1, 0].into_iter().enumerate() {
                    idx.observe_fastpath(0, 31, 0.);
                    if early { idx.before_restore(&h, keep); }
                    if keep < h.len() {
                        let last = *h.last().unwrap();
                        for (j, token) in h[keep..].iter_mut().enumerate() {
                            *token = (100000 * (i + 1) + j % cycle) as i64;
                        }
                        *h.last_mut().unwrap() = last;
                    }
                    idx.retain_prefix(&h, keep);
                    idx.sync(&h);
                    let mut reference = HistoryIndex::default();
                    reference.sync(&h);
                    equal(&idx, &reference);
                    assert_eq!((idx.fp_streak, idx.fp_cooldown, idx.wide_cap), (0, 0, 0));
                    for off in [12, 5000, 16000, 16367] {
                        let q = &h[off..off+6];
                        assert_eq!(idx.find_continuation(&h, q, 3, 6, 9, 0),
                            reference.find_continuation(&h, q, 3, 6, 9, 0));
                    }
                }
            }
        }
    }

    #[test]
    fn lazy_and_overlapped_index_agree_across_chunks() {
        let mut h = Vec::new();
        let mut idx = HistoryIndex::default();
        let mut n = 0;
        for (chunk, last, expected) in [(4095, false, 0), (1, false, 0), (1, true, 4097),
            (4096, false, 8193), (1, true, 8193), (32768, false, 40962)] {
            h.extend((0..chunk).map(|j| (j % 1421) as i64));
            let calls = idx.during_prompt(&h, last, chunk, || { n += 1; n });
            assert_eq!(calls, n);
            assert_eq!(idx.indexed, expected);
        }
        assert_eq!(n, 6);
        let mut control = HistoryIndex::default();
        control.sync(&h);
        assert_eq!(idx.head3, control.head3);
        assert_eq!(idx.prev3, control.prev3);
    }

    #[test]
    fn sealed_prompt_rewind_matches_fresh_index() {
        fn equal(idx: &HistoryIndex, other: &HistoryIndex) {
            assert_eq!(idx.head3, other.head3);
            assert_eq!(idx.prev3, other.prev3);
            assert_eq!((idx.indexed, idx.last_tok, idx.head_sig),
                       (other.indexed, other.last_tok, other.head_sig));
            assert_eq!((idx.fp_streak, idx.fp_cooldown, idx.wide_cap), (0, 0, 0));
        }
        for n in [0usize, 1, 7, 8, 17, 2602, 4095, 4096, 32768] {
            for period in [7, 98317] {
                let prompt: Vec<i64> = (0..n).map(|k| (k % period) as i64).collect();
                let mut oracle = HistoryIndex::default();
                oracle.sync(&prompt);
                let mut idx = HistoryIndex::default();
                let mut h = prompt.clone();
                for (trial, len) in [9, 7, 0, 1, 32, 8192, 8193, 257, 65536, 7].into_iter().enumerate() {
                    h.extend((0..len).map(|j| ((j + trial * 131) % period) as i64));
                    let end = match trial { 0 => 0, 1 => n / 2, 2 => n, _ => h.len() - trial % 2 };
                    idx.sync(&h[..end]);
                    idx.fp_streak = 42;
                    idx.fp_cooldown = 31;
                    idx.wide_cap = 127;
                    idx.rewind_prompt(&mut h, n);
                    assert_eq!(h, prompt);
                    if len == 65536 && n < 8192 { assert_eq!(idx.approx_heap_bytes(), 0); }
                    idx.sync(&h);
                    equal(&idx, &oracle);
                }
            }
        }
    }

    #[test]
    fn sealed_prompt_full_rolls_without_reindex() {
        use std::time::Instant;
        const CAP: usize = 1024;
        const N: usize = 32768;
        let mut h: Vec<i64> = (0..N as i64).collect();
        let mut idx = HistoryIndex::default();
        idx.sync(&h);
        let ptr = idx.prev3.as_ptr();
        let mut peak = 0;
        let start = Instant::now();
        for i in 1..=CAP * 2 + 500 {
            h.extend((0..31).map(|j| ((i * 97 + j) % 131072) as i64));
            idx.sync(&h);
            idx.rewind_prompt(&mut h, N);
            peak = peak.max(idx.approx_heap_bytes());
            assert_eq!(idx.indexed, N);
            assert_eq!(idx.prev3.as_ptr(), ptr);
            if [CAP, CAP + 500, CAP * 2, CAP * 2 + 500].contains(&i) {
                let mut oracle = HistoryIndex::default();
                oracle.sync(&h);
                assert_eq!(idx.head3, oracle.head3);
                assert_eq!(idx.prev3, oracle.prev3);
            }
        }
        let us = start.elapsed().as_secs_f64() * 1e6 / (CAP * 2 + 500) as f64;
        eprintln!("[lookup-rewind] mean={us:.2}us peak={peak} bytes");
        assert!(peak < 4 * 1024 * 1024);
        assert!(us < 500.);
    }

    #[test]
    fn restore_can_keep_fewer_segments_than_requested() {
        let mut h: Vec<i64> = (0..12000).collect();
        let mut idx = HistoryIndex::default();
        idx.sync(&h);
        let mem = idx.prev3.as_ptr();
        h.extend(12000..12513);
        idx.sync(&h);
        assert_eq!(mem, idx.prev3.as_ptr());
        idx.before_restore(&h, 12400);
        assert_eq!(idx.indexed, 12400);
        h[10999] = 30001;
        idx.retain_prefix(&h, 10900);
        assert_eq!(idx.indexed, 10900);
        idx.sync(&h);
        let mut refidx = HistoryIndex::default();
        refidx.sync(&h);
        assert_eq!(idx.prev3, refidx.prev3);
        idx.before_restore(&h[..4000], 4000);
        assert_eq!(idx.approx_heap_bytes(), 0);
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
        assert_eq!(idx.prev3.capacity(), 0);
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
