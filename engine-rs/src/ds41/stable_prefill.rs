//! Cache eligibility for native text encoders and shape-stable checkpoints.
//!
//! An encoder chunk of N rows can use different FP32 reductions from
//! the first N rows of a longer chunk. A valid cache entry does not, by
//! itself, prove that the requested cold pass would use that chunk shape.
//! The shape-stable fallback restores full idle chunks and the matching
//! prompt-end cut. A long text tail can also reuse complete CED pieces
//! when the producer and consumer use the same per-piece geometry.
//! A tagged midpoint can resume only at an identical SP part boundary.
//! Never treat a generated row as a prompt endpoint.
//! DS41_STABLE_CUT=1 keeps the default last-row split threshold
//! when the store is explicitly disabled or its minimum is changed.
//! For the native 1214 text plan, distinguish encoder snapshots from
//! decoder-complete state. A hit may change the suffix's matrix shape.
//! The producer never splits its forward just to observe a fork.
use std::cell::OnceCell;

// Kept distinct from the original boundaries and the retired diagnostic formats.
pub(super) const ENCODER: usize = 5;
// Strict audit mode has separate provenance for isolated endpoints,
// complete subgroups and half-pieces. Never restore an arbitrary cut there.
pub(super) const STRICT_END: usize = 6;
const GROUP: usize = 7;
const HALF: usize = 8;

pub(super) fn encoder_checkpoint(which: usize) -> bool {
    matches!(which, ENCODER | STRICT_END | GROUP | HALF)
}

pub(super) fn plain(ids: &[i64]) -> bool {
    !ids.is_empty() && !ids.iter().any(|&t| crate::mm_canvas::is_salted(t))
}

pub(super) fn valid_history(ids: &[i64], history: &[i64], compress: impl Fn(i64) -> i64) -> bool {
    plain(ids) && history.len() == ids.len()
        && ids.iter().zip(history).all(|(&raw, &stored)| compress(raw) == stored)
}

type Disk = (u64, usize);
pub(super) const DEFAULT_MIN: usize = 1024;

#[derive(Clone, Copy)]
pub(super) struct Rules {
    stable: bool,
    width: usize,
    minimum: usize,
    disk_min: usize,
    requested: bool,
    tail_stride: Option<usize>,
    half: bool,
    pub(super) encoder: bool,
    strict: bool,
}

impl Rules {
    pub(super) fn new(stable: bool, width: usize, minimum: usize, requested: bool) -> Self {
        if stable {
            assert!(width > 0, "stable prefill needs a positive chunk size");
        }
        Self {
            stable,
            width,
            minimum,
            disk_min: minimum,
            requested,
            tail_stride: None,
            half: false,
            encoder: false,
            strict: false,
        }
    }

    pub(super) fn with_tail(mut self, stride: Option<usize>) -> Self {
        if self.stable && self.requested {
            self.tail_stride = stride.filter(|&s| s != 0 && self.width % s == 0);
        }
        self
    }

    // The last service chunk has no successor except the isolated logit
    // row. Resuming here cannot shift the grid of any following chunk.
    // Keep the complete pieces of the same shape. A short final piece,
    // or any image in the chunk, can change the encoder's dispatch.
    fn tail(self, ids: &[i64]) -> Option<(usize, usize)> {
        let sub = self.tail_stride?;
        let end = self.save_at(ids.len());
        if end >= ids.len() || (!self.half && end <= self.width) || end % sub < DEFAULT_MIN {
            return None;
        }
        let base = end - end % self.width;
        let cut = end - end % sub;
        if cut == base || (!self.half && cut - base < 2 * sub) || ids[base..end].iter().any(|&t| crate::mm_canvas::is_salted(t)) {
            return None;
        }
        Some((base, cut))
    }

    pub(super) fn with_strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    pub(super) fn endpoint(self) -> usize {
        if !self.encoder { 0 } else if self.strict { STRICT_END } else { ENCODER }
    }

    pub(super) fn with_half(mut self, enabled: bool) -> Self {
        self.half = enabled && self.tail_stride.is_some();
        self
    }

    pub(super) fn for_request(mut self, text: bool) -> Self {
        self.encoder = text && self.half;
        self
    }

    // One predicate for published disk entries and the writer's local handoff.
    pub(super) fn encoder_filter(self, query: &[i64]) -> impl Fn(usize, usize) -> bool {
        let n = query.len();
        let end = self.save_at(n);
        let tail = self.strict.then(|| self.tail(query)).flatten();
        let middle = self.strict.then(|| self.midpoint(query)).flatten();
        move |p, kind| {
            if !self.encoder || p < self.minimum.max(self.disk_min) || p >= n { return false; }
            if !self.strict { return kind == ENCODER; }
            match kind {
                STRICT_END => p == end || self.boundary(p, n),
                GROUP => tail.is_some_and(|(base, cut)| p > base && p <= cut
                    && p % self.tail_stride.unwrap() == 0),
                HALF => middle == Some(p),
                _ => false,
            }
        }
    }

    pub(super) fn observed_fork(self, from: usize, end: usize, fork: usize) -> Option<i64> {
        (self.encoder && !self.strict && fork >= self.disk_min.max(self.minimum) && from < fork && fork < end).then_some(fork as i64)
    }

    // A complete SP part is independent of the following part. The final
    // part may differ by one row, but both requests must start it at exactly
    // the same absolute position. A prompt ending here has a different
    // bisection, so its ordinary checkpoint must never match this one.
    pub(super) fn midpoint(self, ids: &[i64]) -> Option<usize> {
        if !self.half { return None; }
        // A single ungrouped SP piece also has two independent
        // parts. In particular 7098 rows on TP3 split at 3549.
        let cut = match self.tail(ids) {
            Some((_, cut)) => cut,
            None if self.encoder && self.strict => {
                let end = self.save_at(ids.len());
                if end >= ids.len() || end % self.width >= self.tail_stride? { return None; }
                let base = end - end % self.width;
                if !plain(&ids[base..end]) { return None; }
                base
            }
            _ => return None,
        };
        let half = (self.save_at(ids.len()) - cut) / 2;
        (half >= DEFAULT_MIN && cut + half >= self.disk_min).then_some(cut + half)
    }

    pub(super) fn kind(self, p: usize) -> usize {
        if self.encoder && !self.strict { return ENCODER; }
        if self.encoder {
            // Only an in-forward capture uses kind(). pc_save records
            // the isolated-row boundary and full service chunks separately.
            let sub = self.tail_stride.expect("encoder stride");
            return if p % sub == 0 { GROUP } else { HALF };
        }
        match self.tail_stride {
            Some(s) if self.half && p % s != 0 => 1,
            // The first complete piece of a group must never be used
            // for a request that runs just one ungrouped piece.
            Some(s) if self.half && p % self.width == s => 2,
            _ => 0,
        }
    }

    // Capture at most one additional full piece. It is observed inside the
    // existing forward, never by introducing a new service chunk.
    pub(super) fn capture(self, ids: &[i64], from: usize, end: usize) -> Option<i64> {
        if end != self.save_at(ids.len()) {
            return None;
        }
        let (_, cut) = self.tail(ids)?;
        (cut > from && cut >= self.disk_min).then_some(cut as i64)
    }

    // Pin the arithmetic schedule only. A real store and the original
    // disk floor are still required before sending a save to the peers.
    pub(super) fn fixed_cut(mut self, enabled: bool) -> Self {
        if self.stable && enabled {
            self.requested = true;
            self.minimum = DEFAULT_MIN;
        }
        self
    }

    pub(super) fn should_save(self, pos: usize, n: usize, fork: usize) -> bool {
        pos >= self.disk_min && (!self.encoder || pos >= self.minimum)
            && ((!self.strict && ((self.encoder && pos == n) || pos == fork)) || pos == self.save_at(n) || self.boundary(pos, n))
    }

    pub(super) fn chunk(self, busy: bool, step: usize) -> usize {
        if busy && !self.stable {
            step
        } else {
            self.width
        }
    }

    // Splitting off the final prompt row is part of the arithmetic
    // schedule. If rank agreement disables the store, keep the requested
    // cut. Actual reads, captures and writes still require a live store.
    pub(super) fn save_at(self, n: usize) -> usize {
        if self.requested && n >= self.minimum && n > 0 {
            n - 1
        } else {
            usize::MAX
        }
    }

    // The same arithmetic drives execution, next-chunk prefetch and
    // opportunistic reuse. Never cut a chunk just to get a match.
    pub(super) fn piece(self, from: usize, n: usize, width: usize, fork: usize, save: usize) -> usize {
        let mut rows = width.min(n - from);
        for cut in [if self.encoder { usize::MAX } else { fork }, save] {
            if cut > from {
                rows = rows.min(cut - from);
            }
        }
        rows
    }

    pub(super) fn boundary(self, pos: usize, end: usize) -> bool {
        self.stable && pos >= self.minimum && pos > 0 && pos < end && pos % self.width == 0
    }

    pub(super) fn ram(self, history: &[i64], prompt: &[i64]) -> usize {
        // In stable mode the caller supplies only the sealed prompt,
        // never the generated suffix that follows it in the store.
        if (!self.stable || (self.encoder && !self.strict)) && !history.is_empty() && history.len() < prompt.len() && prompt.starts_with(history)
        {
            history.len()
        } else {
            0
        }
    }
    pub(super) fn scan(self, n: usize) -> Scan {
        Scan {
            rules: self,
            memo: if self.stable {
                (0..n).map(|_| Candidate::default()).collect()
            } else {
                Vec::new()
            },
        }
    }
}

// Lifetime is exactly one admission decision. The queue cannot be
// reordered and no entries can be evicted between these lookups. In
// stable mode every store asks for the same candidate. Cache both an
// eligible hit and a miss while ranking stores and checking affinity.
#[derive(Default)]
struct Candidate {
    disk: OnceCell<Option<Disk>>,
    snapshot: OnceCell<Option<usize>>,
}

pub(super) struct Scan {
    rules: Rules,
    memo: Vec<Candidate>,
}
impl Scan {
    pub(super) fn snapshot(&self, i: usize, find: impl FnOnce() -> Option<usize>) -> Option<usize> {
        if !self.rules.stable { return None; }
        *self.memo[i].snapshot.get_or_init(find)
    }
    #[cfg(test)]
    pub(super) fn lookup(
        &self,
        index: usize,
        query: &[i64],
        longer: usize,
        find: impl FnOnce(&[i64], usize, usize, &dyn Fn(usize, usize) -> bool) -> Option<Disk>,
    ) -> Option<Disk> {
        self.lookup_for(index, query, longer, self.rules, find)
    }
    pub(super) fn lookup_for(
        &self, index: usize, query: &[i64], longer: usize, r: Rules,
        find: impl FnOnce(&[i64], usize, usize, &dyn Fn(usize, usize) -> bool) -> Option<Disk>,
    ) -> Option<Disk> {
        if !r.stable {
            return find(query, longer, r.minimum, &|p, kind| kind == 0 && p < query.len());
        }
        // The memo stores the longest disk match, independent of the RAM owner.
        self.memo[index].disk.get_or_init(|| {
            let min = r.minimum.max(r.disk_min);
            if r.encoder {
                let accept = r.encoder_filter(query);
                return find(query, 0, min, &accept);
            }
            let tail = r.tail(query);
            let middle = r.midpoint(query);
            let valid = |p: usize, kind: usize| {
                if p == 0 || p >= query.len() || p < min { return false; }
                if kind == 1 { return middle == Some(p); }
                if kind == 2 {
                    return r.half && tail.is_some_and(|(base, _)| p == base + r.tail_stride.unwrap());
                }
                if kind != 0 { return false; }
                if p + 1 == query.len() || r.boundary(p, query.len()) { return true; }
                match (tail, r.tail_stride) {
                    (Some((base, cut)), Some(sub)) => p >= base + 2 * sub && p <= cut && p % sub == 0,
                    _ => false,
                }
            };
            find(query, 0, min, &valid)
                .filter(|&(_, p)| valid(p, 0) || valid(p, 1) || valid(p, 2))
        }).filter(|&(_,p)| p > longer)
    }
}

#[cfg(test)]
mod fixed_cut_tests {
    use super::*;

    fn plan(r: Rules, ids: &[i64], mut at: usize) -> Vec<usize> {
        let mut cuts = Vec::new();
        while at < ids.len() {
            let n = r.piece(at, ids.len(), r.width, usize::MAX, r.save_at(ids.len()));
            assert!(n > 0 && at + n <= ids.len());
            at += n;
            cuts.push(at);
        }
        cuts
    }

    #[test]
    fn default_schedule_survives_store_changes() {
        for width in [8192, 16384, 32768] {
            let reference = Rules::new(true, width, 1024, true);
            for n in [0, 1, 127, 128, 1023, 1024, 1025, 8172, 32748, width, width + 1, 65516] {
                let q = vec![42; n];
                let target = plan(reference, &q, 0);
                for min in [0, 1, 128, 1024, 8192, 1048577, usize::MAX] {
                    for enabled in [false, true] {
                        let r = Rules::new(true, width, min, enabled).fixed_cut(true);
                        assert_eq!(plan(r, &q, 0), target);
                        assert_eq!(r.save_at(n), reference.save_at(n));
                        let old = Rules::new(false, width, min, enabled);
                        assert_eq!(old.fixed_cut(true).save_at(n), old.save_at(n));
                    }
                }
            }
        }
    }

    #[test]
    fn pinned_split_preserves_the_disk_floor() {
        let r = Rules::new(true, 8192, 4096, true).fixed_cut(true);
        for pos in [0, 1022, 1023, 1024, 1025, 4095, 4096, 4097, 8191, 8192, 8193] {
            let n = pos + 1;
            assert_eq!(r.save_at(n), if n >= DEFAULT_MIN { pos } else { usize::MAX });
            assert_eq!(r.should_save(pos, n, usize::MAX), pos >= 4096);
            assert_eq!(r.should_save(pos, 16384, usize::MAX), pos == 8192);
        }
        let q = vec![11; 16384];
        let high = Rules::new(true, 8192, 9000, true).fixed_cut(true);
        assert!(!high.should_save(8192, q.len(), usize::MAX));
        let mut calls = 0;
        let miss = high.scan(1).lookup(0, &q, 0, |_, _, min, _| {
            calls += 1;
            assert_eq!(min, 9000);
            Some((5, 9123))
        });
        assert_eq!(miss, None);
        assert_eq!(calls, 1);
        assert_eq!(Rules::new(true, 32768, 1048577, true).fixed_cut(false).save_at(32748), usize::MAX);
        assert_eq!(Rules::new(true, 32768, 1048577, true).fixed_cut(true).save_at(32748), 32747);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn schedule(r: Rules, n: usize, hit: usize, mode: usize) -> Vec<(usize, usize, bool)> {
        let at = r.save_at(n);
        let mut d = hit;
        let mut out = Vec::new();
        while d < n {
            let mut e = (d + r.chunk(mode == 1 || (mode == 2 && out.len() % 2 == 0), 2)).min(n);
            if at > d && e > at {
                e = at;
            }
            assert_eq!(r.piece(d, n, r.width, usize::MAX, at), e - d);
            assert!(e > d);
            out.push((d, e, e == n));
            d = e;
        }
        out
    }
    #[test]
    fn scan_exact_prompt_at_most_once_per_queue_position() {
        let scan = Rules::new(true, 8, 2, true).scan(2);
        assert_eq!(scan.snapshot(0, || Some(1)), Some(1));
        assert_eq!(scan.snapshot(0, || panic!()), Some(1));
        assert_eq!(scan.snapshot(1, || None), None);
        assert_eq!(scan.snapshot(1, || panic!()), None);
        assert_eq!(Rules::new(false, 8, 2, true).scan(0).snapshot(0, || panic!()), None);
    }

    #[test]
    fn any_accepted_history_is_a_prefix_of_the_cold_schedule() {
        for width in [1, 2, 3, 7, 8, 19] {
            let r = Rules::new(true, width, 2, true);
            for n in 1..=56 {
                let q = vec![1; n];
                let cold = schedule(r, n, 0, 0);
                assert_eq!(cold, schedule(r, n, 0, 1));
                for m in 1..=56 {
                    let donor = schedule(r, m, 0, 2);
                    let avail: Vec<_> = donor
                        .iter()
                        .map(|x| x.1)
                        .filter(|&k| k >= 2 && (k + 1 == m || r.boundary(k, m)))
                        .collect();
                    let scan = r.scan(1);
                    let mut calls = 0;
                    let mut lookup = || {
                        scan.lookup(0, &q, 0, |p, a, b, ok| {
                            calls += 1;
                            avail
                                .iter()
                                .copied()
                                .filter(|&v| v < p.len() && v > a && v >= b && ok(v, 0))
                                .max()
                                .map(|v| (v as u64, v))
                        })
                    };
                    let v = lookup();
                    assert_eq!(v, lookup());
                    assert!(calls <= 2);
                    if let Some((_, cut)) = v {
                        let mut resumed: Vec<_> = donor.iter().copied().filter(|x| x.1 <= cut).collect();
                        resumed.extend(schedule(r, n, cut, 2));
                        assert_eq!(resumed, cold, "width={width}, n={n}, donor={m}, cut={cut}");
                    }
                }
            }
        }
    }

    #[test]
    fn ambiguous_or_evicted_cuts_are_cold() {
        let r = Rules::new(true, 8, 2, true);
        let q = [1; 28];
        let plan = r.scan(3);
        assert_eq!(
            plan.lookup(0, &q, 0, |p, _, _, _| if p.len() == q.len() {
                Some((1, 20))
            } else {
                None
            }),
            None
        );
        assert_eq!(plan.lookup(0, &q, 0, |_, _, _, _| unreachable!()), None);
        assert_eq!(plan.lookup(1, &q, 0, |_, _, _, _| Some((8, 27))), Some((8, 27)));
        assert_eq!(plan.lookup(2, &q, 0, |_, _, _, _| Some((9, 28))), None);
        assert_eq!(r.ram(&q[..16], &q), 0);
        assert_eq!(r.save_at(1), usize::MAX);
        assert_eq!(Rules::new(true, 8, 2, false).save_at(20), usize::MAX);
    }

    #[test]
    fn requested_cut_is_independent_of_store_availability() {
        for stable in [false, true] {
            for minimum in [0, 1, 1024] {
                for n in [0, 1, 2, 1023, 1024, 1025, 32693, 32768, 32769] {
                    let on = Rules::new(stable, 32768, minimum, true);
                    let off = Rules::new(stable, 32768, minimum, false);
                    let end = if n > 0 && n >= minimum { n - 1 } else { usize::MAX };
                    assert_eq!(on.save_at(n), end);
                    assert_eq!(off.save_at(n), usize::MAX);
                }
            }
        }
    }

    #[test]
    fn regular_rules_keep_dynamic_and_incremental_behavior() {
        let r = Rules::new(false, 8, 2, true);
        let q = [1; 20];
        let plan = r.scan(0);
        assert_eq!(r.ram(&q[..16], &q), 16);
        assert_eq!(r.ram(&q, &q), 0);
        assert_eq!(r.ram(&[1, 2], &q), 0);
        assert_eq!(r.chunk(true, 4), 4);
        assert_eq!(r.piece(0, 40, 8, 5, 39), 5);
        assert_eq!(r.piece(5, 40, 8, 5, 39), 8);
        assert_eq!(r.piece(37, 40, 8, 5, 39), 2);
        assert_eq!(r.piece(39, 40, 8, 5, 39), 1);
        assert_eq!(r.save_at(20), 19);
        assert!(!r.boundary(8, 20));
        for m in [0, 16] {
            assert_eq!(
                plan.lookup(0, &q, m, |_, a, b, _| {
                    assert_eq!((a, b), (m, 2));
                    Some((1, 17))
                }),
                Some((1, 17))
            );
        }
    }

    fn disk(r: Rules, q: &[i64], offered: &[usize]) -> usize {
        let scan = r.scan(1);
        let mut calls = 0;
        let hit = scan.lookup(0, q, 0, |v, longer, min, ok| {
            calls += 1;
            assert_eq!(calls, 1);
            offered.iter().copied().filter(|&k| k >= min && k > longer && k < v.len() && ok(k, 0))
                .max().map(|k| (k as u64, k))
        });
        assert_eq!(hit, scan.lookup(0, q, 0, |_, _, _, _| unreachable!()));
        hit.map_or(0, |(_, p)| p)
    }

    #[test]
    fn long_fork_reuses_only_complete_text_pieces() {
        let original = Rules::new(true, 32768, 1024, true).fixed_cut(true);
        for (sub, first, second) in [(4096, 53248, 61440), (8192, 49152, 57344)] {
            let r = original.with_tail(Some(sub));
            let source = vec![17; 57291];
            assert_eq!(r.capture(&source, 32768, 57290), Some(first as i64));
            assert_eq!(r.capture(&source, 0, 32768), None);
            for n in [57274, 64706, 64705] {
                let q = vec![17; n];
                let end = n - 1;
                let cut = end - end % sub;
                assert_eq!(r.capture(&q, 32768, end), Some(cut as i64));
                assert_eq!(r.capture(&q, cut, end), None);
                assert_eq!(disk(original, &q, &[32768, cut]), 32768);
                assert_eq!(disk(r, &q, &[32768, first, 55555]), first);
                assert_eq!(disk(r, &q, &[32768, cut, end - 1]), cut);
                assert_eq!(disk(r, &q, &[32768, cut, end]), end);
                if n > 60000 {
                    assert_eq!(cut, second);
                    assert_eq!(r.capture(&q, first, end), Some(second as i64));
                    assert_eq!(disk(r, &q, &[32768, first, 56500, 63000, 64693]), first);
                }
                // The producer's complete CED pieces and the resumed
                // suffix must reconstruct the cold piece shapes exactly.
                let pieces = |a, b| q[a..b].chunks(sub).map(|v| v.len()).collect::<Vec<_>>();
                for k in [first, cut] {
                    let mut joined = pieces(32768, k);
                    joined.extend(pieces(k, end));
                    assert_eq!(joined, pieces(32768, end));
                    assert_eq!(r.piece(k, n, r.width, usize::MAX, end), end - k);
                }
            }
        }
    }

    #[test]
    fn tail_never_extends_a_match_across_the_first_changed_token() {
        let donor = vec![11; 64706];
        for sub in [4096, 8192] {
            let r = Rules::new(true, 32768, 1024, true).fixed_cut(true).with_tail(Some(sub));
            let cut = r.capture(&donor, 32768, donor.len() - 1).unwrap() as usize;
            for (changed, want) in [(32767, 0), (32768, 32768), (cut - 1, 32768), (cut, cut)] {
                let mut q = donor.clone();
                q[changed] += 1;
                let hit = r.scan(1).lookup(0, &q, 0, |v, longer, min, ok| {
                    [32768, cut, donor.len() - 1].into_iter()
                        .filter(|&k| k > longer && k >= min && k < v.len() && ok(k, 0) && v.starts_with(&donor[..k]))
                        .max().map(|k| (k as u64, k))
                });
                assert_eq!(hit.map_or(0, |(_, k)| k), want);
            }
        }
    }

    #[test]
    fn tail_rejects_images_short_remainders_and_shifted_grids() {
        let r = Rules::new(true, 32768, 1024, true).with_tail(Some(4096));
        let entries = [32768, 53248];
        for n in [53249 + 1, 53249 + 1023, 65537, 65538, 99330] {
            let q = vec![9; n];
            assert_eq!(disk(r, &q, &entries), 32768);
            assert_eq!(r.capture(&q, 32768, n - 1), None);
        }
        let mut q = vec![9; 53249 + 1024];
        assert_eq!(disk(r, &q, &entries), 53248);
        let high = Rules::new(true, 32768, 60000, true).fixed_cut(true).with_tail(Some(4096));
        assert_eq!(disk(high, &q, &entries), 0);
        assert_eq!(high.capture(&q, 32768, q.len() - 1), None);
        for p in [32768, 53247, 53248, q.len()-2] {
            q[p] = crate::mm_canvas::MM_BASE;
            assert_eq!(r.capture(&q, 32768, q.len()-1), None);
            assert_eq!(disk(r, &q, &entries), 32768);
            q[p] = 9;
        }
    }

    #[test]
    fn midpoint_has_distinct_provenance_and_preserves_the_original_part() {
        for (sub, base, mid) in [(4096, 61440, 63072), (8192, 57344, 61024)] {
            let r = Rules::new(true, 32768, 1024, true).fixed_cut(true).with_tail(Some(sub)).with_half(true);
            let donor = vec![8; 64706];
            let lookup = |r: Rules, q: &[i64], entries: &[(usize,usize)]| {
                r.scan(1).lookup(0, q, 0, |v, _, _, ok| {
                    entries.iter().copied().filter(|&(p, k)| ok(p,k) && v.starts_with(&donor[..p]))
                        .max().map(|(p,k)| (k as u64, p))
                })
            };
            let both = [(base, 0), (mid, 0), (mid, 1), (mid+7, 0)];
            for n in [64705, 64706] {
                let mut q = donor[..n].to_vec();
                q[mid] += 1;
                assert_eq!(r.midpoint(&q), Some(mid));
                assert_eq!((n - 1 - base)/2, mid - base);
                assert_eq!(lookup(r, &q, &both), Some((1, mid)));
                assert_eq!(lookup(r.with_half(false), &q, &both), Some((0, base)));
                assert_eq!(lookup(r, &q, &both[..2]), Some((0, base)));
                q[mid-1] += 1;
                assert_eq!(lookup(r, &q, &both), Some((0, base)));
                q[mid] = crate::mm_canvas::MM_BASE;
                assert_eq!(r.midpoint(&q), None);
            }
            assert_eq!(lookup(r, &donor[..mid+1], &both), Some((0, mid)));
            assert_eq!(lookup(r, &donor[..mid+1], &both[2..3]), None);
            assert_eq!(lookup(r, &donor[..64704], &both), Some((0, base)));
            assert_eq!(lookup(r, &donor, &[(mid, 2)]), None);
        }
    }

    #[test]
    fn first_piece_is_tagged_and_never_used_for_an_ungrouped_end() {
        for sub in [4096usize, 8192] {
            let r = Rules::new(true, 32768, 1024, true).fixed_cut(true).with_tail(Some(sub)).with_half(true);
            let ids = vec![11; sub + 2052];
            assert_eq!(r.capture(&ids, 0, ids.len() - 1), Some(sub as i64));
            assert_eq!(r.midpoint(&ids), Some(sub+1025));
            assert_eq!(r.kind(sub), 2);
            assert_eq!(r.kind(sub + 1025), 1);
            let hit = |q: &[i64], which| r.scan(1).lookup(0, q, 0,
                |_, _, _, ok| ok(sub, which).then_some((99, sub)));
            assert_eq!(hit(&ids, 2), Some((99, sub)));
            assert_eq!(hit(&ids, 0), None);
            assert_eq!(hit(&ids[..sub+1], 2), None);
            assert_eq!(hit(&ids[..sub+1], 0), Some((99, sub)));
            assert_eq!(hit(&ids[..sub+1024], 2), None);
        }
    }
}

#[cfg(test)]
mod encoder_tests {
    use super::*;

    fn native(sub: usize) -> Rules {
        Rules::new(true, 32768, 1024, true)
            .fixed_cut(true).with_tail(Some(sub)).with_half(true).for_request(true)
    }

    #[test]
    fn a_fork_is_an_observation_and_never_a_new_forward() {
        for sub in [4096, 8192] {
            let r = native(sub);
            for n in (1..=9).chain([1023,1024,1025,4096,6963,7099,8192,32768,32769,64706,65537]) {
                let end = r.save_at(n);
                assert_eq!(end, if n < 1024 {usize::MAX} else {n - 1});
                let mut at = 0;
                while at < n {
                    let stop = if at < end {end.min(n)} else {n};
                    let expected = (stop - at).min(32768);
                    for fork in [at, at+1, 6963, 64693, n-1, n, usize::MAX] {
                        assert_eq!(r.piece(at,n,32768,fork,end), expected);
                        let mark = r.observed_fork(at,at+expected,fork);
                        assert_eq!(mark.is_some(), fork>=1024 && at<fork && fork<at+expected);
                    }
                    at += expected;
                }
                assert_eq!(at,n);
            }
        }
    }

    #[test]
    fn a_longer_disk_candidate_wins_only_for_the_matching_request() {
        let r = native(8192);
        let scan = r.scan(1);
        let q = vec![44; 64706];
        assert_eq!(scan.lookup(0,&q,64693, |_,_,min,ok| {
            assert_eq!(min,1024);
            assert!(ok(64693,ENCODER));
            for wrong in 0..ENCODER { assert!(!ok(64693,wrong)); }
            for n in [0,1023,64706,64707] { assert!(!ok(n,ENCODER)); }
            Some((1,64693))
        }),None);
        assert_eq!(scan.lookup(0,&q,64512,|_,_,_,_|panic!()),Some((1,64693)));
        assert_eq!(scan.lookup(0,&q,64694,|_,_,_,_|panic!()),None);
        let media=r.for_request(false);
        assert!(!media.encoder);
        media.scan(1).lookup(0,&q,0, |_,_,_,ok| {
            assert!(!ok(64693,ENCODER));
            assert!(ok(64705,0));
            None
        });
        assert_eq!(media.observed_fork(0,4096,2048),None);
        assert!(r.should_save(6963,6963,usize::MAX));
        assert!(r.should_save(6962,6963,usize::MAX));
        assert!(!media.should_save(6963,6963,usize::MAX));
        let mut low = r;
        low.disk_min = 1;
        assert!(!low.should_save(8,8,usize::MAX));
        assert_eq!(low.observed_fork(0,2048,127),None);
    }

    #[test]
    fn raw_ids_and_compressed_history_are_separate_checks() {
        let r=native(4096);
        let ids = [33,24,17];
        let mapped = [1,0,1];
        let compress = |v| v%8;
        assert!(valid_history(&ids,&mapped,compress));
        assert!(!valid_history(&ids,&ids,compress));
        assert!(!valid_history(&ids,&mapped[..2],compress));
        assert!(!valid_history(&[crate::mm_canvas::MM_BASE],&[0],compress));
        let after_decode = [33,24,17,42,56];
        let extended = [33,24,17,42,56,75];
        assert_eq!(r.ram(&after_decode[..ids.len()],&extended),3);
        assert_eq!(r.ram(&ids,&[33,24,17,42]),3);
        assert_eq!(r.ram(&ids,&[33,24,25,42]),0);
        assert_eq!(r.ram(&ids,&ids),0);
        assert_eq!(r.for_request(false).ram(&ids,&[33,24,17,42]),0);
    }

    #[test]
    fn native_provenance_must_match_the_consumers_cold_plan() {
        for (sub,mid) in [(4096,63072),(8192,61024)] {
            let r = native(sub).with_strict(true);
            assert_eq!(r.endpoint(),STRICT_END);
            assert_eq!(r.ram(&[1], &[1,2]),0);
            assert_eq!(r.observed_fork(0,8192,4096),None);
            let q = vec![44; 64706];
            let scan = r.scan(1);
            assert_eq!(scan.lookup(0,&q,mid, |_,_,min,ok| {
                assert_eq!(min,1024);
                for k in 0..=9 {
                    assert!(!ok(64693,k));
                    assert_eq!(ok(mid,k),k==HALF);
                    assert_eq!(ok(64705,k),k==STRICT_END);
                    assert_eq!(ok(32768,k),k==STRICT_END);
                    assert_eq!(ok(32768+sub,k),k==GROUP);
                }
                assert!(!ok(64706, STRICT_END));
                Some((1,mid))
            }),None);
            assert_eq!(scan.lookup(0,&q,0,|_,_,_,_|panic!()),Some((1,mid)));
            assert_eq!(r.kind(mid),HALF);
            assert_eq!(r.kind(32768+sub),GROUP);
            assert!(!r.should_save(64693,64706,64693));
            assert!(!r.should_save(6963,6963,usize::MAX));
            assert!(r.should_save(6962,6963,usize::MAX));
            assert!(r.should_save(32768,64706,usize::MAX));
            assert_eq!(r.midpoint(&q[..7099]),Some(if sub==4096 {5597}else{3549}));
            assert_eq!(r.midpoint(&q[..6963]),Some(if sub==4096 {5529}else{3481}));
            let media=r.for_request(false);
            media.scan(1).lookup(0,&q,0, |_,_,_,ok| {
                for k in [5,STRICT_END,GROUP,HALF] { assert!(!ok(mid,k)); }
                assert!(ok(64705,0));
                None
            });
            let x = &q[..7099];
            r.scan(1).lookup(0,x,0, |_,_,_,ok| {
                assert!(!ok(6962,STRICT_END) && !ok(6963,STRICT_END));
                assert!(!ok(r.midpoint(&q[..6963]).unwrap(),HALF));
                assert_eq!(ok(4096,GROUP),sub==4096);
                assert!(ok(7098,STRICT_END));
                None
            });
        }
    }

    #[test]
    fn never_alias_a_standalone_end_with_a_group_or_half() {
        for sub in [4096,8192] {
            let r = native(sub).with_strict(true);
            assert_eq!(r.endpoint(),STRICT_END);
            assert_eq!(r.ram(&[1], &[1,2]),0);
            assert_eq!(r.observed_fork(0,8192,4096),None);
            let q=vec![9;sub+2049];
            for (n,group) in [(sub+1,false),(sub+1024,false),(sub+2049,true)] {
                r.scan(1).lookup(0,&q[..n],0,|_,_,_,ok|{
                    assert_eq!(ok(sub,GROUP),group);
                    assert_eq!(ok(sub,STRICT_END),n==sub+1);
                    assert!(!ok(sub,HALF));
                    None
                });
            }
            assert_eq!(r.midpoint(&q[..2048]),None);
            assert_eq!(r.midpoint(&q[..2049]),Some(1024));
        }
    }

}
