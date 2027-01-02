// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Plan disjoint, ordered runs for the encoder's hidden-state handoff.
//! A fixed checkpoint reads at most W preceding positions. If that
//! reaches into the previous piece, ced_window uses its complete tail.
use super::SpPart;

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Run {
    pub part: usize,
    pub rank: usize,
    pub local: i64,
    pub len: i64,
    pub packed: i64,
}

pub(super) struct Plan {
    pub counts: [i64; 3],
    pub runs: Vec<Run>,
    pub rows: Vec<i64>,
    pub order: Vec<i64>, // empty when rank order already is position order
}

// A checkpoint on a boundary also needs that boundary's window. A short
// next piece may itself contribute to a window crossing several pieces.
fn targets(base: i64, groups: &[(i64, i64)], checkpoints: &[i64], w: i64) -> Vec<i64> {
    let &(a, n) = groups.last().unwrap();
    let total = a + n;
    let mut ends: Vec<_> = checkpoints
        .iter()
        .copied()
        .filter(|&p| p > base && p <= base + total)
        .map(|p| p - base)
        .collect();
    ends.push(total);
    ends.sort_unstable();
    let saved = ends.len();
    let mut at = 0;
    for &(end, n) in groups.iter().skip(1) {
        while at < saved && ends[at] < end {
            at += 1;
        }
        if n < w || (at < saved && ends[at] - end < w) {
            ends.push(end);
        }
    }
    if ends.len() > saved {
        ends.sort_unstable();
    }
    ends.dedup();
    ends
}

pub(super) fn plan(
    world: usize,
    base: i64,
    parts: &[SpPart],
    groups: &[(i64, i64)],
    checkpoints: &[i64],
    w: i64,
) -> Plan {
    assert!((2..=3).contains(&world) && w > 0);
    let mut spans: Vec<(i64, i64)> = vec![];
    for end in targets(base, groups, checkpoints, w) {
        let start = (end - w).max(0);
        if let Some((_, b)) = spans.last_mut().filter(|(_, b)| start <= *b) {
            *b = end;
        } else {
            spans.push((start, end));
        }
    }
    // Walk the ordered intersections of real owners and live windows.
    // No temporary mask or scan proportional to the prompt length.
    let mut counts = [0i64; 3];
    let mut runs = Vec::with_capacity(spans.len());
    let mut rows = Vec::with_capacity(spans.iter().map(|(a, b)| (b - a) as usize).sum());
    let mut k = 0;
    for (part, &(a, n, l, _, _)) in parts.iter().enumerate() {
        for (rank, count) in counts.iter_mut().enumerate().take(world) {
            let left = a + l * rank as i64;
            let right = (a + n).min(left + l);
            while k < spans.len() && spans[k].0 < right {
                let (lo, hi) = spans[k];
                let from = lo.max(left);
                let end = hi.min(right);
                if end > from {
                    runs.push(Run {
                        part,
                        rank,
                        local: from - left,
                        len: end - from,
                        packed: *count,
                    });
                    *count += end - from;
                    rows.extend(base + from..base + end);
                }
                if hi > right {
                    break;
                }
                k += 1;
            }
        }
    }
    assert!(k == spans.len() && !rows.is_empty());
    let offsets = [0, counts[0], counts[0] + counts[1]];
    let mut order = vec![];
    if runs.windows(2).any(|v| v[0].rank > v[1].rank) {
        order.reserve(rows.len());
        for r in &runs {
            let i = offsets[r.rank] + r.packed;
            order.extend(i..i + r.len);
        }
    }
    Plan {
        counts,
        runs,
        rows,
        order,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn holds_boundary_only_if_consumed() {
        let g = [(0, 300), (300, 301), (601, 299)];
        assert_eq!(targets(500, &g, &[], 128), vec![900]);
        assert_eq!(targets(500, &g, &[800, 800, 1400], 128), vec![300, 900]);
        assert_eq!(
            targets(500, &g, &[927, 0, 1110], 128),
            vec![300, 427, 601, 610, 900]
        );
        assert_eq!(targets(500, &g, &[928, 0, 1229], 128), vec![428, 729, 900]);
        assert_eq!(
            targets(0, &[(0, 67), (67, 123), (190, 39)], &[], 128),
            vec![67, 190, 229]
        );
    }
    #[test]
    fn drops_unused_parts_and_orders_real_rows() {
        let p = plan(
            3,
            2,
            &[(0, 200, 67, 0, 67), (200, 199, 67, 0, 67)],
            &[(0, 399)],
            &[48, 222, 246, 224],
            32,
        );
        let mut got: [Vec<_>; 3] = std::array::from_fn(|_| vec![]);
        for r in p.runs {
            let i = 2 + 200 * r.part as i64 + r.rank as i64 * 67 + r.local;
            assert_eq!(r.packed, got[r.rank].len() as i64);
            got[r.rank].extend(i..i + r.len);
        }
        let flat = got.concat();
        let sorted: Vec<_> = p.order.iter().map(|&i| flat[i as usize]).collect();
        let expect: Vec<_> = (16..48).chain(190..246).chain(369..401).collect();
        assert_eq!(sorted, expect);
        assert_eq!(sorted, p.rows);
    }
}
