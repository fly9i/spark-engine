//! Bound a batch of confident linear copies to prewarmed totals. Only
//! rank zero runs the optimizer. The chosen token lists are broadcast
//! in the existing sdraft packet and verified normally on every rank.
use super::{grid, grid_price};

pub(in crate::ds41) const STREAMS: usize = 4;
const LIMIT: usize = 64;
const PER_SEQ: usize = 32;
const MIN: usize = 6; // one root and at least five predictions

/// None keeps the unmodified path. A single proposal must leave room
/// for every other sequence to remain on the same fast path.
pub(in crate::ds41) fn cap(
    tp: usize,
    b: usize,
    rows: usize,
    window: usize,
    max: usize,
    warm: bool,
) -> Option<usize> {
    if !(2..=3).contains(&tp) || !(2..=STREAMS).contains(&b) {
        return None;
    }
    let total = rows.min(if tp == 3 && warm { LIMIT } else { PER_SEQ });
    let k = total
        .saturating_sub((b - 1) * MIN)
        .min(window)
        .min(PER_SEQ)
        .saturating_sub(1)
        .min(max);
    (k >= MIN - 1).then_some(k)
}

// Expected committed rows, including the root. A tail that is too
// short for another copy pays another draft launch (~8 ms), shared
// across the batch. Penalize it only if the proposed prefix survives.
// Use a tiny quadratic tie breaker to balance equally good offers.
fn gains(scores: &[f32], left: usize, calib: (f64, f64), tail: f64) -> Option<[f64; PER_SEQ + 1]> {
    if !(MIN - 1..PER_SEQ).contains(&scores.len()) || left < scores.len() || scores[0] < 2.4 {
        return None;
    }
    let mut gain = [0.; PER_SEQ + 1];
    let (mut reach, mut progress) = (1., 1.);
    for (j, &x) in scores.iter().enumerate() {
        if !x.is_finite() {
            return None;
        }
        reach /= 1. + (-(calib.0 * x as f64 + calib.1)).exp();
        progress += reach;
        let r = j + 2;
        let rem = left - (r - 1);
        let debt = if (1..MIN).contains(&rem) {
            reach * tail
        } else {
            0.
        };
        gain[r] = progress - debt - (r * r) as f64 * 0.00001;
    }
    Some(gain)
}

/// Row budget is shared across requests but each KV pool, stop and
/// verification boundary remains private. Nonempty offers only. Widths
/// returned here exclude the root. No new batch-indexed state.
pub(in crate::ds41) fn choose(
    tp: usize,
    scores: &[Vec<f32>],
    rooms: &[usize],
    rows: usize,
    calib: (f64, f64),
    warm: bool,
) -> Option<[usize; STREAMS]> {
    let b = scores.len();
    if !(2..=3).contains(&tp)
        || !(2..=STREAMS).contains(&b)
        || rooms.len() != b
        || !calib.0.is_finite()
        || !calib.1.is_finite()
        || calib.0 <= 0.
    {
        return None;
    }
    let rows = rows.min(if tp == 3 && warm { LIMIT } else { PER_SEQ });
    if rows < b * MIN {
        return None;
    }
    let mut prev = [f64::NEG_INFINITY; LIMIT + 1];
    let mut take = [[0u8; LIMIT + 1]; STREAMS];
    prev[0] = 0.;
    let mut hi = 0;
    let tail = 8. / ((grid_price(tp, 32) - grid_price(tp, 31)) * b as f64);
    for (i, s) in scores.iter().enumerate() {
        let v = gains(s, rooms[i], calib, tail)?;
        let mut next = [f64::NEG_INFINITY; LIMIT + 1];
        let end = rows - (b - 1 - i) * MIN;
        for used in i * MIN..=hi {
            let limit = (s.len() + 1).min(end - used);
            for r in MIN..=limit {
                let value = prev[used] + v[r];
                if value > next[used + r] {
                    next[used + r] = value;
                    take[i][used + r] = r as u8;
                }
            }
        }
        prev = next;
        hi = (hi + s.len() + 1).min(end);
    }
    let mut best = 0.;
    let mut n = 0;
    for r in b * MIN..=hi {
        if !grid(tp, r) {
            continue;
        }
        let rate = prev[r] / grid_price(tp, r);
        if rate > best {
            best = rate;
            n = r;
        }
    }
    if n == 0 {
        return None;
    }
    let mut result = [0usize; STREAMS];
    for i in (0..b).rev() {
        let r = take[i][n] as usize;
        assert!(r >= MIN && r <= n && r <= scores[i].len() + 1);
        result[i] = r - 1;
        n -= r;
    }
    debug_assert_eq!(n, 0);
    Some(result)
}

/// Preserve the old ceilings for weak/partial proposals that will
/// go back through the ordinary tree and confidence planner.
pub(in crate::ds41) fn trim(drafts: &mut [Vec<i64>], scores: &mut [Vec<f32>], sizes: &[usize]) {
    assert!(sizes.len() >= drafts.len() && scores.len() == drafts.len());
    for ((d, c), &n) in drafts.iter_mut().zip(scores).zip(sizes) {
        assert_eq!(d.len(), c.len());
        d.truncate(n);
        c.truncate(n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const CAL: (f64, f64) = (1.165, 0.085);

    #[test]
    fn capacity_leaves_each_peer_a_root_and_five_candidates() {
        for tp in 1..=4 {
            for b in 0..=8 {
                for rows in 0..=80 {
                    for window in [0, 5, 6, 12, 32, 128] {
                        for max in [0, 4, 5, 9, 63, 511] {
                            for warm in [false, true] {
                                let v = cap(tp, b, rows, window, max, warm);
                                let total = rows.min(if tp == 3 && warm { 64 } else { 32 });
                                if let Some(k) = v {
                                    assert!((2..=3).contains(&tp) && (2..=4).contains(&b));
                                    assert!((5..32).contains(&k) && k <= max && k < window);
                                    assert!(k + 1 + 6 * (b - 1) <= total);
                                } else {
                                    assert!(
                                        !(2..=3).contains(&tp)
                                            || !(2..=4).contains(&b)
                                            || total < 6 * b
                                            || window < 6
                                            || max < 5
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn wide_copies_fit_warm_graphs_and_short_tails() {
        let s = vec![vec![6.; 31]; 4];
        let rooms = [255; 4];
        for b in 2..=4 {
            let widths = choose(3, &s[..b], &rooms[..b], 64, CAL, true).unwrap();
            assert_eq!(widths.iter().sum::<usize>() + b, 64);
            let w = &widths[..b];
            assert!(w.iter().max().unwrap() - w.iter().min().unwrap() <= 1);
            for (tp, warm) in [(2, true), (3, false)] {
                let v = choose(tp, &s[..b], &rooms[..b], 64, CAL, warm).unwrap();
                assert_eq!(v.iter().sum::<usize>() + b, 32);
            }
        }
        let scores = [vec![6.; 31], vec![6.; 7]];
        let a = choose(2, &scores, &[95, 7], 32, CAL, false).unwrap();
        assert_eq!(a, [23, 7, 0, 0]);
        let d = choose(3, &[vec![6.; 21], vec![6.; 21]], &[21, 21], 64, CAL, true).unwrap();
        assert_eq!(d, [15, 15, 0, 0]);
    }

    #[test]
    fn fallback_and_truncate_preserve_candidate_identity() {
        let s = [vec![3.; 8], vec![5.; 9]];
        for a in [
            vec![],
            vec![7.; 4],
            vec![2.2; 8],
            vec![f32::NAN; 9],
            vec![5.; 32],
        ] {
            assert_eq!(
                choose(3, &[s[0].clone(), a], &[255, 255], 64, CAL, true),
                None
            );
        }
        assert_eq!(choose(4, &s, &[10, 10], 32, CAL, true), None);
        assert_eq!(choose(2, &s, &[10, 10], 11, CAL, false), None);
        assert_eq!(choose(2, &s, &[10, 8], 32, CAL, false), None);
        assert_eq!(choose(2, &s, &[10, 10], 32, (1., f64::NAN), false), None);
        let mut ds = [vec![10, 11, 12], vec![]];
        let mut cs = [vec![1., 2., 3.], vec![]];
        trim(&mut ds, &mut cs, &[2, 8, 0, 0]);
        assert_eq!(ds, [vec![10, 11], vec![]]);
        assert_eq!(cs, [vec![1., 2.], vec![]]);
    }

    #[test]
    fn compare_every_allowed_partition() {
        fn visit(
            values: &[(usize, [f64; PER_SEQ + 1])],
            tp: usize,
            limit: usize,
            n: usize,
            gain: f64,
        ) -> f64 {
            if let Some(((m, a), tail)) = values.split_first() {
                let mut best = 0.0f64;
                for i in 6..=(*m + 1).min(limit - n) {
                    best = best.max(visit(tail, tp, limit, n + i, gain + a[i]));
                }
                return best;
            }
            if grid(tp, n) {
                gain / grid_price(tp, n)
            } else {
                0.
            }
        }
        for tp in [2, 3] {
            for (limit, lens, left) in [
                (32, vec![11, 5, 9, 8], vec![11, 5, 9, 8]),
                (48, vec![17, 22, 14], vec![33, 22, 19]),
                (64, vec![31, 28], vec![34, 35]),
                (64, vec![20, 21, 18, 8], vec![37, 24, 18, 33]),
                (64, vec![20, 28, 27, 23], vec![120, 280, 360, 230]),
            ] {
                let b = lens.len();
                let scores: Vec<Vec<f32>> = lens
                    .iter()
                    .enumerate()
                    .map(|(i, &n)| {
                        (0..n)
                            .map(|j| 5.9 - 0.1 * j as f32 - 0.8 * i as f32)
                            .collect()
                    })
                    .collect();
                let widths = choose(tp, &scores, &left, limit, CAL, true).unwrap();
                let v = 8. / ((grid_price(tp, 32) - grid_price(tp, 31)) * b as f64);
                let a: Vec<_> = (0..b)
                    .map(|i| (lens[i], gains(&scores[i], left[i], CAL, v).unwrap()))
                    .collect();
                let r = widths.iter().sum::<usize>() + b;
                let cap = limit.min(if tp == 2 { 32 } else { 64 });
                assert!(r <= cap && grid(tp, r));
                let score = (0..b).map(|i| a[i].1[widths[i] + 1]).sum::<f64>() / grid_price(tp, r);
                let oracle = visit(&a, tp, cap, 0, 0.);
                assert!((score - oracle).abs() < 1e-12);
            }
        }
    }
}
