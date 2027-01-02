//! Compare unrestricted paths with bounded branching trees.
//!
//! Taking an alternate greedily can lock the *whole* batch into 16
//! rows. Compute the best path at each depth independently. For the
//! branching budget, combine children bottom-up and distinguish a
//! single path from a real fork. Only forks pay the tree costs. This
//! optimizes the supplied expected token masses, not the unknown future.
use super::{Cand, PhysCost, VerifyTree};

const LIMIT: usize = 16;
const MASK: usize = 128;
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS41_TREE_JOINT").as_deref() == Ok("1"))
}
#[derive(Clone, Copy)]
struct Pick {
    gain: f64,
    mask: u128,
}
const NONE: Pick = Pick {
    gain: f64::NEG_INFINITY,
    mask: 0,
};
const EMPTY: Pick = Pick { gain: 0.0, mask: 0 };
impl Pick {
    #[inline]
    fn offer(&mut self, x: Pick) {
        if x.gain > self.gain {
            *self = x
        }
    }
    #[inline]
    fn combine(self, other: Pick) -> Pick {
        Pick {
            gain: self.gain + other.gain,
            mask: self.mask | other.mask,
        }
    }
}

struct Partial {
    len: usize,
    best: [[Pick; 2]; LIMIT + 1],
}
impl Partial {
    fn singleton(node: Pick) -> Self {
        let mut tab = Self {
            len: 1,
            best: [[NONE; 2]; LIMIT + 1],
        };
        tab.best[1][0] = node;
        tab
    }
    fn add(&mut self, child: &Self, cap: usize) {
        // Descending order preserves the option of not using this child.
        // A previous child and this one imply a real fork at the root.
        for i in (1..=self.len.min(cap - 1)).rev() {
            let a = self.best[i];
            let preferred = if a[1].gain > a[0].gain { a[1] } else { a[0] };
            for j in 1..=child.len.min(cap - i) {
                let b = child.best[j];
                if i == 1 {
                    self.best[i + j][0].offer(a[0].combine(b[0]));
                    self.best[i + j][1].offer(a[0].combine(b[1]));
                } else {
                    let other = if b[1].gain > b[0].gain { b[1] } else { b[0] };
                    self.best[i + j][1].offer(preferred.combine(other));
                }
            }
        }
        self.len = cap.min(self.len + child.len);
    }
}

struct Options {
    paths: Vec<Pick>,
    short: Partial,
}
fn options(pool: &[Cand], lim: usize, cap: usize) -> Options {
    let mut paths = vec![NONE; 1 + lim.min(pool.len())];
    let mut ancestors = Vec::<Pick>::with_capacity(pool.len());
    let mut sub = Vec::with_capacity(pool.len());
    for (i, c) in pool.iter().enumerate() {
        let node = Pick {
            gain: c.prob,
            mask: 1 << i,
        };
        let path = if i == 0 {
            node
        } else {
            ancestors[c.parent_key].combine(node)
        };
        ancestors.push(path);
        let len = c.depth + 1;
        if len < paths.len() {
            paths[len].offer(path)
        }
        sub.push(Partial::singleton(node));
    }
    for i in (1..pool.len()).rev() {
        if pool[i].depth >= cap {
            continue;
        }
        let (p, q) = sub.split_at_mut(i);
        p[pool[i].parent_key].add(&q[0], cap);
    }
    Options {
        paths,
        short: sub.swap_remove(0),
    }
}

fn unpack(pool: &[Cand], mask: u128) -> VerifyTree {
    let n = mask.count_ones() as usize;
    let mut x = VerifyTree {
        ids: Vec::with_capacity(n),
        parents: Vec::with_capacity(n),
        depths: Vec::with_capacity(n),
    };
    let mut idx = [-1; MASK];
    for (k, c) in pool.iter().enumerate() {
        if mask & (1 << k) == 0 {
            continue;
        }
        let p = if k == 0 { -1 } else { idx[c.parent_key] };
        assert!(k == 0 || p >= 0);
        idx[k] = x.ids.len() as i32;
        x.ids.push(c.tok);
        x.parents.push(p);
        x.depths.push(c.depth as i32);
    }
    x
}

pub(super) fn select(
    pools: &[Vec<Cand>],
    max_rows: usize,
    max_nodes: usize,
    phys: PhysCost,
    ctx: i64,
    fast: bool,
    steps: &[(usize, f64)],
) -> Option<Vec<VerifyTree>> {
    let b = pools.len();
    if !(1..=2).contains(&b)
        || max_rows < b
        || max_nodes < 2
        || pools.iter().any(|p| p.is_empty() || p.len() > MASK)
        || !pools.iter().flatten().any(|c| c.is_branch)
    {
        return None;
    }
    if pools
        .iter()
        .flatten()
        .any(|c| !c.prob.is_finite() || c.prob < 0.0)
    {
        return None;
    }
    let lim = max_rows.min(pools.iter().map(Vec::len).sum());
    let cap = max_nodes.min(LIMIT);
    let opts: Vec<_> = pools.iter().map(|p| options(p, lim + 1 - b, cap)).collect();
    let mut cost = phys.ordered_cost(b, ctx, fast);
    let mut top = f64::NEG_INFINITY;
    let mut masks = [0u128; 2];
    let mut consider = |x: Pick, y: Pick, ms: f64| {
        let rate = (x.gain + y.gain) / ms;
        if rate > top {
            top = rate;
            masks = [x.mask, y.mask]
        }
    };
    for r in b..=lim {
        let base = cost(r);
        if !(base > 0.0 && base.is_finite()) {
            return None;
        }
        let linear = base
            + steps
                .iter()
                .filter(|(th, _)| r > *th)
                .map(|(_, extra)| extra)
                .sum::<f64>();
        let lo = if b == 1 {
            r
        } else {
            r.saturating_sub(opts[1].paths.len() - 1).max(1)
        };
        let hi = (r + 1 - b).min(opts[0].paths.len() - 1);
        for i in lo..=hi {
            let j = r - i;
            let y = if b == 1 { EMPTY } else { opts[1].paths[j] };
            consider(opts[0].paths[i], y, linear);
            if r > LIMIT || i > cap || j > cap {
                continue;
            }
            let a = opts[0].short.best[i];
            let d = if b == 1 {
                [EMPTY, NONE]
            } else {
                opts[1].short.best[j]
            };
            consider(a[1], d[0], base);
            consider(a[0], d[1], base);
            consider(a[1], d[1], base);
        }
    }
    if !top.is_finite() {
        return None;
    }
    Some(pools.iter().zip(masks).map(|(p, m)| unpack(p, m)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn push(p: &mut Vec<Cand>, par: usize, prob: f64, branch: bool) {
        let dep = if p.is_empty() { 0 } else { p[par].depth + 1 };
        let tok = p.len() as i64;
        p.push(Cand {
            parent_key: par,
            tok,
            depth: dep,
            prob,
            is_branch: branch,
        })
    }
    fn cost() -> PhysCost {
        PhysCost::Depth {
            t0: 25.,
            c_seq: 3.6,
            row_b1_lo: 2.75,
            row_b1_hi: 3.65,
            row_batch: 3.15,
            alpha: 0.78,
            c_ctx: 2.8,
        }
    }
    #[test]
    fn hedge_does_not_preclude_long_path() {
        let mut p = vec![];
        push(&mut p, 0, 1., false);
        for i in 0..31 {
            push(&mut p, i, 0.46, false);
        }
        push(&mut p, 0, 0.47, true);
        let t = select(&[p], 32, 12, cost(), 8192, false, &[]).unwrap();
        assert_eq!(t[0].len(), 32);
        assert!(t[0].is_chain());
    }
    fn subsets(p: &[Cand]) -> Vec<(usize, bool, f64)> {
        let mut v = vec![];
        for m in (1usize..(1 << p.len())).step_by(2) {
            let mut depth = 0;
            let mut gain = 0.0;
            let mut valid = true;
            for (i, node) in p.iter().enumerate() {
                if m >> i & 1 == 0 {
                    continue;
                }
                valid &= m >> node.parent_key & 1 != 0;
                depth = depth.max(node.depth);
                gain += node.prob;
            }
            let n = m.count_ones() as usize;
            if valid {
                v.push((n, depth + 1 < n, gain))
            }
        }
        v
    }
    #[test]
    fn all_masks_and_cost_breaks() {
        let mut p = vec![];
        let mut q = vec![];
        for (v, a) in [(&mut p, 0.35), (&mut q, 0.51)] {
            push(v, 0, 1., false);
            push(v, 0, 0.65, false);
            push(v, 1, 0.48, false);
            push(v, 2, 0.36, false);
            push(v, 0, a, true);
            push(v, 4, 0.20, true);
            push(v, 1, 0.14, true);
            push(v, 6, 0.03, true);
        }
        let pools = [p, q];
        let candidates = [subsets(&pools[0]), subsets(&pools[1])];
        for r in 2..=16 {
            for cap in [2, 3, 5, 12] {
                for penalty in [0., 10., 19.] {
                    let steps = [(3, penalty), (7, 0.75)];
                    let rate = |n: usize, fork: bool, gain: f64| {
                        let pen = if fork {
                            0.
                        } else {
                            steps.iter().filter(|(k, _)| *k < n).map(|(_, u)| *u).sum::<f64>()
                        };
                        gain / (cost().eval(2, n, 100, false) + pen)
                    };
                    let mut best = 0.0f64;
                    for &(a, f, x) in &candidates[0] {
                        for &(b, g, y) in &candidates[1] {
                            if a + b <= r && (!(f || g) || a.max(b) <= cap) {
                                best = best.max(rate(a + b, f || g, x + y))
                            }
                        }
                    }
                    let trees = select(&pools, r, cap, cost(), 100, false, &steps).unwrap();
                    let n = trees.iter().map(|t| t.len()).sum();
                    let mut gain = 0.0;
                    for (t, pool) in trees.iter().zip(&pools) {
                        for (j, &k) in t.ids.iter().enumerate() {
                            let node = &pool[k as usize];
                            gain += node.prob;
                            if j > 0 {
                                assert_eq!(t.ids[t.parents[j] as usize], node.parent_key as i64);
                            }
                        }
                    }
                    let got = rate(n, trees.iter().any(|t| !t.is_chain()), gain);
                    assert!((got - best).abs() < 1e-12, "{r} {cap} {penalty}: {got} vs {best}")
                }
            }
        }
    }
}
