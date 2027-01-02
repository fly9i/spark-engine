//! One-stream, unmodified greedy draft only. Each accepted row changes
//! where the next round starts. Estimate the time it saves there, then
//! subtract the cost of the extra verify rows. The selected prefix is
//! still checked in full by the target and may be rolled back normally.
use super::{margin, DraftBranch, PhysCost, VerifyTree};

pub(super) fn mode() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("DS41_DRAFT_VALUE").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

// Pooled ridge fit. The response for position j, conditional on reaching
// j, is zero on rejection. On acceptance it is the difference of two
// adjacent costs to finish the same continuation under the frozen policy,
// normalized by its mean cost/token. Only the current five probabilities
// are available here. No request data or on-line changes to the fit.
pub(super) fn saving(p: &[f64; 5], i: usize) -> f64 {
    let x = p[i];
    // No saving is possible if the next row certainly fails.
    if x == 0. {
        return 0.;
    }
    let left = p[i.saturating_sub(1)];
    let right = p[(i + 1).min(4)];
    let prefix = p[..=i].iter().sum::<f64>() / (i + 1) as f64;
    let suffix = p[i..].iter().sum::<f64>() / (5 - i) as f64;
    (0.17509 + 0.95992 * x - 0.11902 * (i as f64 / 4.)
        + if i == 0 { 0.02853 } else { 0. }
        + if i == 4 { 0.14857 } else { 0. }
        - 0.06933 * left
        - 0.41732 * right
        + 0.02489 * prefix
        + 0.13681 * suffix
        + 0.04786 * (x - left).abs()
        + 0.35591 * (x - right).abs()
        - 0.67909 * x * right
        + 0.02647 * x * left
        + 0.40266 * x * x)
        .clamp(0., 2.)
}

// The TP3-specific estimate comes from complete rounds, excluding
// the extra draft block (a sunk cost by the time we pick the prefix).
const TP3: [f64; 12] = [
    0., 26.2, 30.5, 34.7, 38.3, 41.9, 45.25, 48.6, 51.7, 54.6, 57.3, 60.0,
];

fn price(phys: PhysCost, rows: usize, depth: bool) -> f64 {
    if depth {
        return TP3[rows];
    }
    let (cost, hi) = match phys {
        PhysCost::Coupon { .. } => ([0., 42.83, 47.61, 53.97, 59.46, 65.11, 71.90], 5.65),
        PhysCost::Depth { .. } => ([0., 29.88, 31.57, 35.62, 39.27, 42.89, 46.11], 3.48),
    };
    cost[rows.min(6)] + rows.saturating_sub(6) as f64 * hi
}

fn count(phys: PhysCost, p: &[f64; 10], limit: usize, steps: &[(usize, f64)]) -> usize {
    count_with(phys, p, limit, steps, mode())
}

fn count_with(
    phys: PhysCost,
    p: &[f64; 10],
    limit: usize,
    steps: &[(usize, f64)],
    level: u8,
) -> usize {
    let depth = level == 2 && matches!(phys, PhysCost::Depth { .. });
    let time: f64 = match phys {
        PhysCost::Depth { .. } if depth => 15.785,
        PhysCost::Coupon { .. } => 22.794,
        PhysCost::Depth { .. } => 14.747,
    };
    let tail = if depth { time } else { time.round() };
    count_priced(phys, p, limit, steps, depth, time, tail)
}

// Use the same full prefix search and price sheet for the sampled
// policy. Coupon uses expected tokens / elapsed time directly.
pub(super) fn count_sample(
    phys: PhysCost,
    p: &[f64; 10],
    limit: usize,
    steps: &[(usize, f64)],
) -> usize {
    if matches!(phys, PhysCost::Depth { .. }) {
        return count_priced(phys, p, limit, steps, true, 14., 14.);
    }
    let (mut survival, mut count) = (1., 1.);
    let mut best = 1;
    let mut rate = 1. / price(phys, 1, false);
    for (i, &q) in p.iter().take(limit).enumerate() {
        survival *= q;
        count += survival;
        let rows = i + 2;
        let extra: f64 = steps
            .iter()
            .filter(|&&(r, _)| rows > r)
            .map(|&(_, t)| t)
            .sum();
        let current = count / (price(phys, rows, false) + extra);
        if current > rate {
            best = rows;
            rate = current;
        }
    }
    best
}

fn count_priced(
    phys: PhysCost,
    p: &[f64; 10],
    limit: usize,
    steps: &[(usize, f64)],
    depth: bool,
    time: f64,
    tail: f64,
) -> usize {
    let first = std::array::from_fn(|i| p[i]);
    let mut best = 1;
    let mut best_gain = -price(phys, 1, depth);
    let (mut survival, mut saved) = (1., 0.);
    for i in 0..limit.min(p.len()) {
        saved += if i < 5 {
            time * survival * saving(&first, i)
        } else {
            tail * survival * p[i]
        };
        survival *= p[i];
        let rows = i + 2;
        let extra = steps
            .iter()
            .filter(|&&(r, _)| rows > r)
            .map(|&(_, t)| t)
            .sum::<f64>();
        let benefit = saved - price(phys, rows, depth) - extra;
        if benefit > best_gain {
            best = rows;
            best_gain = benefit;
        }
    }
    best
}
pub(super) fn select(
    root: i64,
    draft: &[i64],
    cf: &[f32],
    br: &DraftBranch,
    phys: PhysCost,
    cap: usize,
    steps: &[(usize, f64)],
) -> Option<Vec<VerifyTree>> {
    if cf.len() != draft.len() || !matches!(cf.len(), 5 | 8 | 10) || cap == 0 {
        return None;
    }
    let mut p = [0.; 10];
    for (j, &c) in cf.iter().enumerate() {
        p[j] = margin::main(c, j, br);
    }
    let n = count(phys, &p, cf.len().min(cap - 1), steps);
    let mut ids = Vec::with_capacity(n);
    ids.push(root);
    ids.extend_from_slice(&draft[..n - 1]);
    Some(vec![VerifyTree::chain(ids)])
}
// A second candidate is already present in each margin packet. Price one
// sibling at any depth against every feasible main prefix. It saves a row
// only when its ancestors match, the main child fails and this sibling wins.
// No extra Markov pass, continuation on that sibling or reused target state.
fn price_leaf(
    p: &[f64; 10],
    alternate: &[f64; 5],
    cap: usize,
    nodes: usize,
    steps: &[(usize, f64)],
) -> Option<(usize, usize)> {
    const SAVED_MS: f64 = 15.785;
    const FORK_MS: f64 = 0.5;
    let cost = |rows: usize| {
        TP3[rows]
            + steps
                .iter()
                .filter(|&&(r, _)| rows > r)
                .map(|&(_, ms)| ms)
                .sum::<f64>()
    };
    let prob = std::array::from_fn(|i| p[i]);
    let mut chain = -cost(1);
    let mut fork = f64::NEG_INFINITY;
    let mut choice = None;
    let mut best_leaf = (0., 0);
    let mut saved = 0.;
    let mut survival = 1.;
    for j in 0..5.min(cap.saturating_sub(1)) {
        let candidate = survival * (1. - prob[j]) * alternate[j];
        if candidate > best_leaf.0 {
            best_leaf = (candidate, j);
        }
        saved += SAVED_MS * survival * saving(&prob, j);
        survival *= prob[j];
        let rows = j + 2;
        chain = chain.max(saved - cost(rows));
        if rows < cap.min(nodes) && best_leaf.0 > 0. {
            let gain = saved + SAVED_MS * best_leaf.0 - cost(rows + 1) - FORK_MS;
            if gain > fork {
                fork = gain;
                choice = Some((rows, best_leaf.1));
            }
        }
    }
    if fork > chain {
        choice
    } else {
        None
    }
}

fn attach(root: i64, draft: &[i64], rows: usize, parent: usize, sibling: i64) -> VerifyTree {
    debug_assert!(parent + 1 < rows && draft[parent] != sibling);
    let mut tree = VerifyTree::chain(
        std::iter::once(root)
            .chain(draft[..rows - 1].iter().copied())
            .collect(),
    );
    tree.ids.push(sibling);
    tree.parents.push(parent as i32);
    tree.depths.push(parent as i32 + 1);
    tree
}

#[allow(clippy::too_many_arguments)]
pub(in crate::ds41) fn try_leaf(
    root: i64,
    draft: &[i64],
    cf: &[f32],
    br: &DraftBranch,
    vocab: i64,
    cap: usize,
    nodes: usize,
    steps: &[(usize, f64)],
) -> Option<VerifyTree> {
    if cap < 3 || nodes < 3 || draft.len() != 5 || cf.len() != 5 || !margin::valid(cf, br) {
        return None;
    }
    let mut p = [0.; 10];
    let mut alternate = [0.; 5];
    for j in 0..5 {
        p[j] = margin::main(cf[j], j, br);
        let second = br.alt_toks[j];
        if second != draft[j] && (0..vocab).contains(&second) {
            alternate[j] = margin::rescue(cf[j], br.alt_margins[j]);
        }
    }
    let (rows, parent) = price_leaf(&p, &alternate, cap, nodes, steps)?;
    Some(attach(root, draft, rows, parent, br.alt_toks[parent]))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cannot_exceed_room_or_skip_root() {
        let tp2 = PhysCost::parse("33.86,5.84,58.28,2.00,3.5").unwrap();
        let tp3 = PhysCost::parse("depth:25.0,3.6,2.75,3.65,3.15,0.78,2.8").unwrap();
        for phys in [tp2, tp3] {
            for n in 0..=10 {
                for level in [1, 2] {
                    assert_eq!(count_with(phys, &[1.; 10], n, &[], level), n + 1);
                    assert_eq!(count_with(phys, &[0.; 10], n, &[], level), 1);
                    for t in 1..=11 {
                        let k = count_with(phys, &[1.; 10], n, &[(t, 1e6)], level);
                        assert_eq!(k, (n + 1).min(t));
                    }
                }
            }
        }
    }

    #[test]
    fn leaf_caps_and_first_winner() {
        for cap in 1..=12 {
            for nodes in 1..=16 {
                let ones = [1.; 5];
                let zero = [0.; 10];
                assert_eq!(price_leaf(&[1.; 10], &ones, cap, nodes, &[]), None);
                let selected = price_leaf(&zero, &ones, cap, nodes, &[]);
                assert_eq!(selected, (cap.min(nodes) >= 3).then_some((2, 0)));
                assert_eq!(price_leaf(&zero, &ones, cap, nodes, &[(2, 1e5)]), None);
            }
        }
    }

    #[test]
    fn leaf_paths_are_always_verified() {
        use super::super::accept_tree_path;
        let draft = [11, 12, 13, 14, 15];
        for rows in 2..=6 {
            for parent in 0..rows - 1 {
                let t = attach(10, &draft, rows, parent, 7);
                let mut y = vec![11, 12, 13, 14, 15, 16, 17];
                y[rows] = 19;
                assert!(!t.is_chain());
                assert_eq!(t.main_chain_len(), rows);
                let (got, out) = accept_tree_path(&t, &y, &[]);
                assert_eq!(got, (0..rows).collect::<Vec<_>>());
                assert_eq!(out, y[..rows]);
                y[parent] = 7;
                let (got, out) = accept_tree_path(&t, &y, &[]);
                let path: Vec<_> = (0..=parent).chain([rows]).collect();
                assert_eq!(got, path);
                assert_eq!(out, path.iter().map(|&j| y[j]).collect::<Vec<_>>());
                let (stop, out) = accept_tree_path(&t, &y, &[7]);
                assert_eq!(stop, (0..=parent).collect::<Vec<_>>());
                assert_eq!(out, y[..=parent]);
                y[parent] = 22;
                assert_eq!(accept_tree_path(&t, &y, &[]).0, stop);
            }
        }
    }
}
