//! Optional rank-zero candidate selection for greedy invariant verification.
//! All symbols must still pass the target. Read only this request's output
//! and never carry a periodic prediction across a reset or rejection.
use std::sync::OnceLock;

mod rewrite;
pub(super) mod pack;

pub(super) fn batch_on() -> bool {
    static USE: OnceLock<bool> = OnceLock::new();
    *USE.get_or_init(|| {
        std::env::var("DS41_LOOKUP_BATCH").as_deref() == Ok("1")
            && enabled() && rate_mode() == 3
    })
}

const PERIOD: usize = 64;
const SCAN: usize = PERIOD * 3;
const MIN: usize = 12;

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DS41_LOOKUP_STABLE").as_deref() == Ok("1")
            && super::kern::inv_attn_split_on()
            && super::lookup::prompt_lookup_on()
            && super::lookup::fastpath_on()
            && !super::spec::rs_on()
            && !super::spec::stats_on()
            && !super::spec::ranks_on()
            && std::env::var_os("DS41_SPEC_MIN_P").is_none()
    })
}

// One root per stream. Multi groups must still take the <=16-row
// per-sequence reduction. Leave non-greedy and large batches unchanged.
pub(super) fn budget(temps: &[f32], rows: usize, window: usize, max: usize) -> Option<usize> {
    let b = temps.len();
    if !(1..=4).contains(&b) || temps.iter().any(|&t| t != 0.) {
        return None;
    }
    let cap = (rows / b)
        .min(window)
        .min(if b == 1 { 64 } else { 16 })
        .saturating_sub(1)
        .min(max);
    (cap >= 5).then_some(cap)
}

// Compute the prefix function on the reversed suffix, reading each
// candidate boundary once. A border of length k in a suffix of length
// m means an overlap at offset m-k. Keep the longest sufficiently
// supported suffix and its shortest period, including partial cycles.
fn period(answer: &[i64]) -> Option<usize> {
    let n = answer.len().min(SCAN);
    if n < MIN {
        return None;
    }
    let at = |i: usize| answer[answer.len() - 1 - i];
    let mut prefix = [0u8; SCAN];
    let mut best = None;
    for i in 1..n {
        let mut k = prefix[i - 1] as usize;
        while k > 0 && at(i) != at(k) {
            k = prefix[k - 1] as usize;
        }
        if at(i) == at(k) {
            k += 1;
        }
        prefix[i] = k as u8;
        let m = i + 1;
        let p = m - k;
        if m >= MIN && p <= PERIOD && m >= 3 * p {
            best = Some(p);
        }
    }
    best
}

pub(super) fn draft(answer: &[i64], cap: usize, window: usize) -> Option<(Vec<i64>, Vec<f32>)> {
    if cap < 5 {
        return None;
    }
    let a = if window == 0 {
        answer
    } else {
        &answer[answer.len().saturating_sub(window)..]
    };
    let stride = period(a)?;
    let cycle = &a[a.len() - stride..];
    let len = cap.min(63);
    let tokens = cycle.iter().copied().cycle().take(len).collect();
    // Planning score only. A mismatch uses the ordinary tree rollback.
    let scores = (0..len).map(|i| 5.1 - 0.018 * i as f32).collect();
    Some((tokens, scores))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn brute(a: &[i64]) -> Option<usize> {
        let a = &a[a.len().saturating_sub(SCAN)..];
        for n in (MIN..=a.len()).rev() {
            let x = &a[a.len() - n..];
            for p in 1..=PERIOD.min(n / 3) {
                if x[..n - p] == x[p..] {
                    return Some(p);
                }
            }
        }
        None
    }
    #[test]
    fn every_small_suffix() {
        for n in 0..=17 {
            for mask in 0..1usize << n {
                let x: Vec<_> = (0..n).map(|i| ((mask >> i) & 1) as i64).collect();
                assert_eq!(period(&x), brute(&x));
            }
        }
    }
    #[test]
    fn phase_edits_and_long_output() {
        let mut x = vec![-1; 1_000_000];
        for p in 1..=PERIOD {
            x.truncate(1_000_000);
            x.push(980);
            let head = x.len();
            x.extend((0..6 * p + 128).map(|i| (i % p) as i64));
            for i in 0..p {
                let end = head + MIN.max(3 * p) + i;
                let a = &x[..end];
                assert_eq!(period(a), Some(p));
                let (d, c) = draft(a, 128, 0).unwrap();
                assert_eq!(d, x[end..end + 63]);
                assert_eq!(c.len(), 63);
                assert!(draft(a, 3, 0).is_none());
                assert!(draft(a, 31, MIN - 1).is_none());
                let mut e = x[head..end].to_vec();
                let m = e.len();
                e[m - 1 - i] = 991;
                assert_eq!(period(&e), brute(&e));
            }
        }
    }
    #[test]
    fn row_window_and_sampling_caps() {
        for b in 0..=8 {
            for rows in 0..=80 {
                for window in [0, 5, 6, 15, 31, 128] {
                    for max in [0, 4, 7, 15, 31, 63, 511] {
                        let temps = vec![0f32; b];
                        let d = budget(&temps, rows, window, max);
                        if let Some(x) = d {
                            assert!(
                                (1..=4).contains(&b)
                                    && x >= 5
                                    && x <= max
                                    && x < window
                                    && (x + 1) * b <= rows
                            );
                            assert!(x < 64 && (b == 1 || x < 16));
                        } else {
                            assert!(!(1..=4).contains(&b) || rows < b * 6 || max < 5 || window < 6);
                        }
                    }
                }
            }
        }
        for t in [f32::NAN, 0.001, 1., -1., f32::INFINITY] {
            assert!(budget(&[0., t], 64, 128, 31).is_none());
        }
    }
}

// On GB10 a greedy, non-branching copy does not pay the MTP cost,
// and a 64-row copy is appreciably cheaper than two 32-row calls.
// This is a scheduling estimate only; it never alters target logits.
pub(super) fn rate_mode() -> usize {
    static MODE: OnceLock<usize> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DS41_LOOKUP_COST").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        Ok("3") => 3,
        _ => 0,
    })
}
fn price(tp: usize, rows: usize) -> f64 {
    match tp {
        2 => 41. + 2.40 * rows as f64,
        3 => 27. + 1.70 * rows.min(16) as f64 + 1.125 * rows.saturating_sub(16) as f64,
        _ => unreachable!(),
    }
}

// survive[i] is the probability of retaining all i proposed tokens.
// The root is unconditional. On rejection of token j the target supplies
// its own j-th token and the next state has exactly j fewer output slots.
// Within the finite budget use the same survival curve again as a prior.
fn finite(tp: usize, survive: &[f64], budget: usize) -> (usize, f64) {
    debug_assert!(budget > 0 && budget <= 128 && !survive.is_empty());
    let mut value = [0.; 129];
    let mut choice = 1;
    for n in 1..=budget {
        let mut fail = 0.;
        let mut best = f64::INFINITY;
        for r in 1..=survive.len().min(n) {
            let score = price(tp, r) + fail + survive[r - 1] * value[n - r];
            if score <= best {
                best = score;
                choice = r;
            }
            // Reusing this prefix keeps the whole calculation O(budget * rows).
            if r < survive.len() {
                fail += (survive[r - 1] - survive[r]) * value[n - r];
            }
        }
        value[n] = best;
    }
    (choice, value[budget])
}
#[cfg(test)]
fn width(tp: usize, confs: &[f32], room: usize, calib: (f64, f64), mode: usize) -> Option<usize> {
    width_to(tp, confs, room, calib, mode, false)
}

pub(super) fn width_to(tp: usize, confs: &[f32], room: usize, calib: (f64, f64), mode: usize,
                       terminal: bool) -> Option<usize> {
    if !(1..=3).contains(&mode)
        || !(2..=3).contains(&tp)
        || !(5..=63).contains(&confs.len())
        || room < confs.len()
        || !calib.0.is_finite()
        || !calib.1.is_finite()
    {
        return None;
    }
    let mut pr = [1.; 64];
    let mut gain = 1.;
    let mut rate = 1. / price(tp, 1);
    let mut take = 0;
    for (i, &c) in confs.iter().enumerate() {
        if !c.is_finite() {
            return None;
        }
        let prob = 1. / (1. + (-(calib.0 * c as f64 + calib.1)).exp());
        pr[i + 1] = pr[i] * prob;
        gain += pr[i + 1];
        let score = gain / price(tp, i + 2);
        if score > rate {
            rate = score;
            take = i + 1;
        }
    }
    let left = room.saturating_add(1);
    let rows = confs.len() + 1;
    // Do not infer another long copy from a short ambiguous hit.
    if mode == 3 {
        // When the predicted stop is itself on this path, price the
        // partition conditional on this path completing. A different
        // token invalidates that horizon on the very next round.
        take = if terminal && left == rows && pr[rows - 1] >= 0.5 {
            tiled(tp, &[1.; 64][..rows], left)
        } else {
            tiled(tp, &pr[..rows], left)
        } - 1;
    } else if mode == 2 && left <= 2 * rows && pr[confs.len()] >= 0.5 {
        take = finite(tp, &pr[..rows], left).0 - 1;
    }
    // A normal fast-path message always carries at least one token.
    // A zero decision falls back to the standard planner.
    (take > 0).then_some(take)
}

#[cfg(test)]
mod pricing {
    use super::*;
    #[test]
    fn finite_recurrence_matches_exhaustive() {
        fn direct(tp: usize, p: &[f64], n: usize) -> f64 {
            if n == 0 {
                return 0.;
            }
            let mut best = f64::INFINITY;
            for r in 1..=p.len().min(n) {
                let mut c = price(tp, r);
                for j in 1..=r {
                    let mass = if j == r { p[j - 1] } else { p[j - 1] - p[j] };
                    c += mass * direct(tp, p, n - j);
                }
                best = best.min(c);
            }
            best
        }
        for tp in [2, 3] {
            for a in [0., 0.2, 0.5, 0.9, 0.999, 1.] {
                let p: Vec<_> = (0..6).map(|i| f64::powi(a, i)).collect();
                for n in 1..=9 {
                    let (rows, ms) = finite(tp, &p, n);
                    assert!((1..=n.min(p.len())).contains(&rows));
                    assert!((direct(tp, &p, n) - ms).abs() < 1e-8);
                }
            }
        }
    }
    #[test]
    fn stable_width_boundaries() {
        let cal = (1.04, 0.11);
        for tp in [2, 3] {
            for m in [1, 2] {
                for d in 5..=63 {
                    let c = vec![5.1; d];
                    for room in [d, d + 1, 2 * d, 2 * d + 1, 2 * d + 2, 1000000, usize::MAX] {
                        let w = width(tp, &c, room, cal, m).unwrap();
                        assert!((1..=d).contains(&w));
                    }
                    assert_eq!(width(tp, &c, d - 1, cal, m), None);
                }
                assert_eq!(width(tp, &[f32::NAN; 12], 30, cal, m), None);
                assert_eq!(width(tp, &[f32::INFINITY; 8], 30, cal, m), None);
                assert_eq!(width(tp, &[5.1; 64], 128, cal, m), None);
                assert_eq!(width(tp, &[], 0, cal, m), None);
                assert_eq!(width(tp, &[-100.; 12], 12, cal, m), None);
                assert_eq!(width(tp, &[5.1; 63], 63, cal, m), Some(63));
            }
        }
        for (m, tp) in [(0, 2), (1, 4), (4, 3)] {
            assert_eq!(width(tp, &[5.1; 7], 7, cal, m), None);
        }
    }
}

// Above 32 the first hit to an arbitrary shape can cost almost
// another verify. Offer only the 48 and 64 row graphs. For a nearly
// deterministic tail work backwards from the true remaining budget.
// Any final part of less than six rows cannot use indexed_copy again.
fn grid_price(tp: usize, r: usize) -> f64 {
    match tp {
        3 if r <= 8 => 29. + 1.26 * r as f64,
        3 if r <= 16 => 39. + 2.05 * (r - 8) as f64,
        3 => 54. + 1.10 * (r - 16) as f64,
        2 => 41. + 2.25 * r as f64,
        _ => unreachable!(),
    }
}
fn grid(tp: usize, r: usize) -> bool {
    (1..=32).contains(&r) || (tp == 3 && (r == 48 || r == 64))
}
fn tiled(tp: usize, p: &[f64], left: usize) -> usize {
    let upper = p.len().min(left);
    let mut take = 1;
    let mut rate = 0.;
    let mut gain = 0.;
    for r in 1..=upper {
        gain += p[r - 1];
        if !grid(tp, r) {
            continue;
        }
        let q = gain / grid_price(tp, r);
        if q > rate {
            rate = q;
            take = r;
        }
    }
    if left > 2 * upper || p[upper - 1] < 0.5 {
        return take;
    }
    let mut v = [0.; 129];
    for n in 1..=left {
        let mut best = f64::INFINITY;
        let mut fail = 0.;
        for r in 1..=upper.min(n) {
            if grid(tp, r) && (n < 6 || r >= 6) {
                let score = grid_price(tp, r) + fail + p[r - 1] * v[n - r];
                if score <= best {
                    best = score;
                    take = r;
                }
            }
            if r < upper {
                fail += (p[r - 1] - p[r]) * v[n - r];
            }
        }
        // A remaining budget below six uses the ordinary short planner.
        v[n] = best + if n < 6 { 8. } else { 0. };
    }
    take
}

#[cfg(test)]
mod grid_tests {
    use super::*;
    #[test]
    fn reachable() {
        for tp in [2, 3] {
            let top = if tp == 2 { 32 } else { 64 };
            for cap in 6..=top {
                for left in cap..=1024 {
                    let p = [1.; 64];
                    let n = tiled(tp, &p[..cap], left);
                    assert!(grid(tp, n) && n <= cap && n >= 6);
                }
            }
            for left in 6..=128 {
                let mut p = [0.; 64];
                p[0] = 1.;
                for i in 1..64 {
                    p[i] = p[i - 1] * 0.99;
                }
                let r = tiled(tp, &p[..top.min(left)], left);
                assert!(grid(tp, r) && r <= left);
                for step in [3, 5, 8, 12, 31, 32, 48, 63] {
                    p[step..].fill(0.);
                    let r = tiled(tp, &p[..top.min(left)], left);
                    assert!(grid(tp, r) && r <= left);
                }
            }
        }
    }
    #[test]
    fn predicted_stop_affects_only_the_expected_cost() {
        let confs: Vec<f32> = (0..62).map(|i| 5.3 - i as f32 * 0.02).collect();
        let c = (1.165, 0.085);
        assert_eq!(width(3, &confs, 119, c, 3), Some(47));
        assert_eq!(width_to(3, &confs, 62, c, 3, true), Some(31));
        assert_eq!(width_to(3, &confs, 61, c, 3, true), None);
        for n in 5..64 {
            for tp in [2, 3] {
                let z = width_to(tp, &[5.; 63][..n], n, c, 3, true).unwrap();
                assert!(z <= n && grid(tp, z + 1));
                let weak = &[-0.1; 63][..n];
                assert_eq!(width_to(tp, weak, n, c, 3, true), width(tp, weak, n, c, 3));
            }
        }
    }
    #[test]
    fn shortest_path_for_certain_acceptance() {
        for tp in [2, 3] {
            let max = if tp == 2 { 32 } else { 64 };
            let mut opt = [0f64; 129];
            for n in 1..=128 {
                let z = (1..=max.min(n))
                    .filter(|&r| grid(tp, r) && (n < 6 || r >= 6))
                    .map(|r| grid_price(tp, r) + opt[n - r])
                    .fold(f64::INFINITY, f64::min);
                opt[n] = z + if n < 6 { 8. } else { 0. };
                if n >= 6 && n <= 2 * max {
                    let r = tiled(tp, &[1.; 64][..max.min(n)], n);
                    assert!((grid_price(tp, r) + opt[n - r] - z).abs() < 1e-6);
                }
            }
        }
    }
}

// Learn only from the current request's confirmed output. Work back
// through a bounded suffix. Anchor on both sides of a 1..3 token edit.
// A source seen unchanged as well, or two incompatible examples, cannot
// produce a rule. Recompute at each lookup, no cross-round state.
pub(super) fn align(
    history: &[i64],
    answer: &[i64],
    end: usize,
    cap: usize,
    window: usize,
) -> Option<Vec<i64>> {
    if rewrite::enabled() {
        if let Some(draft) = rewrite::propose(history, answer, end, cap, window) {
            static HIT: std::sync::Once = std::sync::Once::new();
            HIT.call_once(|| eprintln!("[ds41-rewrite] verified multi-field alignment used for a draft"));
            return Some(draft);
        }
    }
    const MIN: usize = 6;
    const RANGE: usize = 384;
    let prefix = history.len().checked_sub(answer.len().checked_sub(1)?)?;
    if end >= prefix || cap < 5 || cap > 63 || answer.len() < 2 * MIN + 1 {
        return None;
    }
    let lo = if window == 0 {
        0
    } else {
        history.len().saturating_sub(window)
    };
    let src = history.get(lo.max(end.saturating_sub(RANGE))..end)?;
    let dst = &answer[answer.len().saturating_sub(RANGE)..];
    if !history.ends_with(&dst[..dst.len() - 1]) {
        return None;
    }
    let (mut i, mut j) = (src.len(), dst.len());
    let mut rule = None;
    let mut anchor = 0;
    let mut unchanged = [(0usize, 0usize); 9];
    let mut blocks = 0;
    while i > 0 && j > 0 && blocks < unchanged.len() {
        let here = i;
        while i > 0 && j > 0 && src[i - 1] == dst[j - 1] {
            i -= 1;
            j -= 1;
        }
        anchor += here - i;
        unchanged[blocks] = (i, here);
        blocks += 1;
        if anchor < MIN || i <= MIN || j <= MIN {
            break;
        }
        let mut best = None;
        for u in 1..=3usize.min(i - MIN) {
            for v in 1..=3usize.min(j - MIN) {
                let a = i - u;
                let b = j - v;
                if src[a..a + u].first() == dst[b..b + v].first() {
                    continue;
                }
                if src[a - MIN..a] == dst[b - MIN..b] {
                    let pair = (&src[a..i], &dst[b..j]);
                    if best.is_some() {
                        return None;
                    }
                    best = Some(pair);
                }
            }
        }
        let Some(pair) = best else { break };
        if rule.is_some_and(|p| p != pair) {
            return None;
        }
        rule = Some(pair);
        i -= pair.0.len();
        j -= pair.1.len();
        anchor = 0;
    }
    let (from, to) = rule?;
    if unchanged[..blocks]
        .iter()
        .any(|&(a, b)| src[a..b].windows(from.len()).any(|s| s == from))
    {
        return None;
    }
    let rest = &history[end..prefix];
    let mut result = Vec::with_capacity(cap);
    let (mut k, mut hits) = (0, 0);
    while k < rest.len() && result.len() < cap {
        if rest[k..].starts_with(from) {
            let width = (cap - result.len()).min(to.len());
            result.extend_from_slice(&to[..width]);
            k += from.len();
            hits += 1;
        } else {
            result.push(rest[k]);
            k += 1;
        }
    }
    (hits > 0 && result.len() >= 5).then_some(result)
}

#[cfg(test)]
mod align_tests {
    use super::*;
    #[test]
    fn supported_edits() {
        for m in 1..=3 {
            for n in 1..=3 {
                let from: Vec<_> = (0..m).collect();
                let to: Vec<_> = (101..101 + n).collect();
                let make = |s: &[i64]| {
                    let mut v: Vec<i64> = (1000..1019).collect();
                    for i in 0..8 {
                        v.extend_from_slice(s);
                        v.extend(2000 + 15 * i..2015 + 15 * i);
                    }
                    v
                };
                let src = make(&from);
                let dst = make(&to);
                let end = (19 + 2 * (m + 15)) as usize;
                let len = (19 + 2 * (n + 15)) as usize;
                let mut history = src.clone();
                history.extend_from_slice(&dst[..len - 1]);
                for cap in 5..64 {
                    assert_eq!(
                        align(&history, &dst[..len], end, cap, 0).unwrap(),
                        dst[len..len + cap]
                    );
                }
                assert_eq!(align(&history, &dst[..len], end, 8, 10), None);
                assert_eq!(
                    align(&history, &dst[..len], end, 8, history.len()),
                    Some(dst[len..len + 8].to_vec())
                );
                let last = history.len() - 1;
                history[last] = 555;
                assert_eq!(align(&history, &dst[..len], end, 8, 0), None);
            }
        }
    }
    #[test]
    fn no_unconfirmed_alignment() {
        let mut s: Vec<i64> = (200..310).collect();
        for k in [10, 25, 56] {
            s[k] = 44;
        }
        for second in [44, 96, 97] {
            let mut out = s[..43].to_vec();
            out[10] = 96;
            out[25] = second;
            let mut h = s.clone();
            h.extend_from_slice(&out[..42]);
            let got = align(&h, &out, 43, 20, 0);
            if second == 96 {
                assert_eq!(got.unwrap()[13], 96);
            } else {
                assert!(got.is_none());
            }
            for len in 0..=12 {
                for end in [0, 2, 10, 43, h.len(), h.len() + 1, usize::MAX] {
                    for cap in [0, 4, 5, 63, 64, usize::MAX] {
                        assert!(align(&h, &out[..len], end, cap, 0).is_none());
                    }
                }
            }
            assert!(align(&h, &out, s.len(), 20, 0).is_none());
            assert!(align(&h, &out, 43, 20, 12).is_none());
        }
    }
}

// Extend only selected lanes, after the normal DSpark plan. Empty offers
// never change a row, even if another stream has a much longer copy.
// This routine runs on each local-control rank, using integer counts only.
pub(super) fn blend(
    trees: &mut [super::tree::VerifyTree],
    proposals: &[Vec<i64>],
    rooms: &[usize],
    temps: &[f32],
    vocab: i64,
    cap: usize,
    window: usize,
) -> u8 {
    let b = trees.len();
    if !(2..=4).contains(&b)
        || proposals.len() != b
        || rooms.len() != b
        || temps.len() != b
        || temps.iter().any(|&t| t != 0.0)
    {
        return 0;
    }
    let limit = window.min(16);
    if trees
        .iter()
        .any(|t| t.ids.is_empty() || t.len() > limit || !t.is_chain())
    {
        return 0;
    }
    let mut size = [0usize; 4];
    let mut target = [0usize; 4];
    for i in 0..b {
        let p = &proposals[i];
        if p.len() > rooms[i] || p.len() >= limit || p.iter().any(|&x| !(0..vocab).contains(&x)) {
            return 0;
        }
        size[i] = trees[i].len();
        target[i] = p.len() + 1;
    }
    // Do not remove a token from a teammate to make room for a guess.
    // Fill the shortest eligible lane first and stay in short row graphs.
    for _ in size.iter().sum::<usize>()..cap.min(32) {
        let Some(i) = (0..b).filter(|&i| size[i] < target[i]).min_by_key(|&i| size[i]) else {
            break;
        };
        size[i] += 1;
    }
    let mut changed = 0;
    for i in 0..b {
        if size[i] <= trees[i].len() {
            continue;
        }
        let mut ids = Vec::with_capacity(size[i]);
        ids.push(trees[i].ids[0]);
        ids.extend_from_slice(&proposals[i][..size[i] - 1]);
        trees[i] = super::tree::VerifyTree::chain(ids);
        changed |= 1 << i;
    }
    changed
}

#[cfg(test)]
mod mixed_tests {
    use super::super::tree::VerifyTree;
    use super::*;
    #[test]
    fn offer_keeps_teammates_and_respects_row_caps() {
        for b in 2..=4 {
            for mask in 0..(1 << b) {
                for limit in [1, 4, 7, 16, 23, 24, 26, 30, 31, 32, 48, 64] {
                    let base = (0..b)
                        .map(|i| VerifyTree::chain(vec![i as i64, 9, 7]))
                        .collect::<Vec<_>>();
                    let mut t = base.clone();
                    let p = (0..b)
                        .map(|i| {
                            if mask & (1 << i) != 0 {
                                vec![10 + i as i64; 15]
                            } else {
                                vec![]
                            }
                        })
                        .collect::<Vec<_>>();
                    let changed = blend(&mut t, &p, &vec![15; b], &vec![0.; b], 100, limit, 128);
                    assert!(t.iter().map(|u| u.len()).sum::<usize>() <= (b * 3).max(limit.min(32)));
                    assert_eq!(changed & !mask, 0);
                    for i in 0..b {
                        assert!((3..=16).contains(&t[i].len()) && t[i].is_chain());
                        assert_eq!(t[i].ids[0], i as i64);
                        if changed & (1 << i) == 0 {
                            assert_eq!(t[i], base[i]);
                        } else {
                            assert_eq!(t[i].ids[1..], p[i][..t[i].len() - 1]);
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn refuse_invalid_offers_or_sampling() {
        let a = VerifyTree::chain(vec![9, 1, 3]);
        let mut fork = a.clone();
        fork.parents[2] = 0;
        let ok = vec![1; 15];
        for (token, n, room, temp, window, branch) in [
            (1, 15, 15, 0.1, 64, false),
            (1, 15, 15, 0., 64, true),
            (1, 15, 15, 0., 15, false),
            (1, 15, 14, 0., 64, false),
            (1, 16, 16, 0., 64, false),
            (10, 15, 15, 0., 64, false),
            (-1, 15, 15, 0., 64, false),
        ] {
            let mut t = vec![a.clone(), if branch { fork.clone() } else { a.clone() }];
            let before = t.clone();
            assert_eq!(
                blend(
                    &mut t,
                    &[ok.clone(), vec![token; n]],
                    &[15, room],
                    &[0., temp],
                    10,
                    32,
                    window
                ),
                0
            );
            assert_eq!(t, before);
        }
    }
}
