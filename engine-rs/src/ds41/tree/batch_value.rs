//! Greedy or position-keyed sampling microbatches. Price the next row by its expected saving
//! in *future* draft rounds. These savings need not decrease with depth,
//! so sort-by-next-token is insufficient. A small multiple-choice
//! knapsack picks one prefix per request, including all required roots.
use super::{margin, sample, value, DraftBranch, PhysCost, VerifyTree};

pub(crate) fn mode() -> u8 {
    static M: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *M.get_or_init(|| match std::env::var("DS41_DRAFT_BATCH_VALUE").as_deref() {
        Ok("1") => 1,
        Ok("check") => 2,
        _ => 0,
    })
}
pub(crate) fn sample_mode() -> u8 {
    static M: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *M.get_or_init(|| match std::env::var("DS41_SAMPLE_BATCH").as_deref() {
        Ok("1") => 1,
        Ok("check") => 2,
        _ => 0,
    })
}

const B: usize = 4;
const D: usize = 10;
const N: usize = B * D + 1;
type Benefits = [[f64; D + 1]; B];

fn price(phys: PhysCost, b: usize) -> (f64, f64, f64) {
    // Rounded 1214 timing curves for two, three and four concurrent
    // requests. The constant part cancels when comparing prefixes.
    let j = b - 2;
    match phys {
        PhysCost::Coupon { .. } => (1.10 * [15.5, 12.7, 11.4][j], [5.26, 4.93, 4.74][j], 0.032),
        PhysCost::Depth { .. } => (1.25 * [10.15, 8.3, 7.5][j], [3., 2.85, 2.66][j], 0.014),
    }
}

fn solve(gain: &Benefits, limits: &[usize], cap: usize, cost: impl Fn(usize) -> f64) -> [usize; B] {
    let mut take = [[0u8; N]; B];
    let mut best = [f64::NEG_INFINITY; N];
    best[0] = 0.;
    let mut count = 0;
    for (s, &lim) in limits.iter().enumerate() {
        let mut next = [f64::NEG_INFINITY; N];
        for j in 0..=lim.min(cap) {
            for k in 0..=count.min(cap - j) {
                let v = best[k] + gain[s][j];
                if v > next[k + j] {
                    next[k + j] = v;
                    take[s][k + j] = j as u8;
                }
            }
        }
        count = cap.min(count + lim);
        best = next;
    }
    let mut n = 0;
    let mut score = best[0] - cost(0);
    for (j, &saving) in best[..=count].iter().enumerate().skip(1) {
        let v = saving - cost(j);
        if v > score {
            n = j;
            score = v;
        }
    }
    let mut result = [0; B];
    for i in (0..limits.len()).rev() {
        result[i] = take[i][n] as usize;
        n -= result[i];
    }
    result
}

#[allow(clippy::too_many_arguments)]
pub(super) fn select(
    toks: &[i64],
    drafts: &[Vec<i64>],
    confs: &[Vec<f32>],
    branches: &[Option<DraftBranch>],
    rooms: &[usize],
    temps: &[f32],
    max_rows: usize,
    phys: PhysCost,
    steps: &[(usize, f64)],
    sampled: Option<&dyn Fn(f32) -> (f64, f64)>,
) -> Option<Vec<VerifyTree>> {
    let b = toks.len();
    if !(2..=B).contains(&b) || max_rows < b {
        return None;
    }
    let (mut time, slope, decay) = price(phys, b);
    // Frozen using prompt-level folds. Only the pricing of unmodified
    // draft prefixes changes. All roots, verification and random keys
    // are shared with the ordinary speculative path.
    let mut mix = 1.;
    if sampled.is_some() {
        if !temps.iter().any(|&t| t > 0.) {
            return None;
        }
        match phys {
            PhysCost::Coupon { .. } => {
                time = 1.05 * [15.5, 12.7, 11.4][b - 2];
                mix = 0.5;
            }
            PhysCost::Depth { .. } => time = 1.10 * [10.15, 8.3, 7.5][b - 2],
        }
    }
    let mut benefit = [[0.; D + 1]; B];
    let mut limits = [0; B];
    for i in 0..b {
        let br = branches[i].as_ref()?;
        let cf = &confs[i];
        if !margin::valid(cf, br) || cf.len() != drafts[i].len() || cf.len() > D {
            return None;
        }
        let t = temps[i];
        let probs = if t == 0. {
            std::array::from_fn(|j| {
                if j < cf.len() {
                    margin::main(cf[j], j, br)
                } else {
                    0.
                }
            })
        } else {
            let tail = sampled?(t);
            if !sample::in_range(t) || !tail.0.is_finite() || !tail.1.is_finite() {
                return None;
            }
            sample::estimates(cf, &br.alt_margins, t, tail)
        };
        let first = std::array::from_fn(|j| probs[j]);
        limits[i] = rooms[i].min(cf.len());
        let mut survival = 1.;
        for j in 0..limits[i] {
            let p = probs[j];
            let credit = if j < 5 {
                mix * value::saving(&first, j) + (1. - mix) * p
            } else {
                p
            };
            benefit[i][j + 1] = benefit[i][j] + time * survival * credit;
            survival *= p;
        }
    }
    let start = if matches!(phys, PhysCost::Coupon { .. }) {
        6
    } else {
        8
    };
    let take = solve(&benefit, &limits[..b], max_rows - b, |extra| {
        let r = b + extra;
        let tail = r.saturating_sub(start) as f64;
        slope * r as f64 - decay * tail * tail
            + steps
                .iter()
                .filter(|&&(threshold, _)| r > threshold)
                .map(|&(_, ms)| ms)
                .sum::<f64>()
    });
    Some(
        (0..b)
            .map(|i| {
                let mut ids = Vec::with_capacity(1 + take[i]);
                ids.push(toks[i]);
                ids.extend_from_slice(&drafts[i][..take[i]]);
                VerifyTree::chain(ids)
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn whole_prefix_optimum_even_after_an_unprofitable_row() {
        let mut gains = [[0.; D + 1]; B];
        gains[0][1] = 0.1;
        gains[0][2] = 8.;
        gains[1][1] = 3.;
        assert_eq!(solve(&gains, &[2, 1], 2, |r| r as f64), [2, 0, 0, 0]);
        assert_eq!(
            solve(&gains, &[2, 1], 2, |r| if r >= 2 { 10. } else { 0. }),
            [0, 1, 0, 0]
        );
    }
    #[test]
    fn matches_exhaustive_prefix_search() {
        let mut seed = 2971_u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) % 200) as f64 / 32.
        };
        for t in 0..128 {
            let mut gains = [[0.; D + 1]; B];
            let mut lim = [0; B];
            let b = 2 + t % 3;
            let cap = t % (b * D + 1);
            for s in 0..b {
                lim[s] = ((next() * 32.) as usize) % (D + 1);
                for j in 1..=lim[s] {
                    gains[s][j] = gains[s][j - 1] + next();
                }
            }
            let cost = |r: usize| 2.5 * r as f64 + if r > 12 { 8. } else { 0. };
            let pick = solve(&gains, &lim[..b], cap, cost);
            let score = |p: [usize; B]| {
                let n = p.iter().sum::<usize>();
                if n > cap {
                    return f64::NEG_INFINITY;
                }
                (0..B).map(|s| gains[s][p[s]]).sum::<f64>() - cost(n)
            };
            assert!(pick.iter().zip(lim).all(|(&a, b)| a <= b));
            let mut best = f64::NEG_INFINITY;
            for a in 0..=lim[0] {
                for b in 0..=lim[1] {
                    for c in 0..=lim[2] {
                        for e in 0..=lim[3] {
                            best = best.max(score([a, b, c, e]));
                        }
                    }
                }
            }
            assert_eq!(score(pick), best);
        }
    }
    #[test]
    fn empty_room_sampling_override_and_room_caps() {
        let br = DraftBranch {
            raw_margin: true,
            alt_toks: vec![2; 5],
            alt_margins: vec![4.; 5],
            alt0_chain: vec![],
            alt0_confs: vec![],
            alt1_chain: vec![],
            alt1_confs: vec![],
            lookup_branch: None,
        };
        let solve = |t: f32, cap, br: DraftBranch| {
            select(
                &[3, 4],
                &[vec![7; 5], vec![8; 5]],
                &[vec![5.; 5], vec![5.; 5]],
                &[Some(br.clone()), Some(br)],
                &[0, 3],
                &[0., t],
                cap,
                PhysCost::parse("33.86,5.84,58.28,2.00,3.5").unwrap(),
                &[],
                None,
            )
        };
        assert!(solve(0., 1, br.clone()).is_none());
        assert!(solve(0.1, 8, br.clone()).is_none());
        let out = solve(0., 4, br.clone()).unwrap();
        assert_eq!(out[0].ids, vec![3]);
        assert_eq!(out[1].ids, vec![4, 8, 8]);
        let mut bad = br.clone();
        bad.raw_margin = false;
        assert!(solve(0., 7, bad).is_none());
        let mut bad = br;
        bad.alt_margins[3] = f32::NAN;
        assert!(solve(0., 7, bad).is_none());
    }

    #[test]
    fn sample_prefixes_respect_per_request_and_joint_limits() {
        let br = DraftBranch {
            raw_margin: true,
            alt_toks: vec![2; 5],
            alt_margins: vec![4.; 5],
            alt0_chain: vec![],
            alt0_confs: vec![],
            alt1_chain: vec![],
            alt1_confs: vec![],
            lookup_branch: None,
        };
        for model in [
            "33.86,5.84,58.28,2.00,3.5",
            "depth:25.0,3.6,2.75,3.65,3.15,0.78,2.8",
        ] {
            let phys = PhysCost::parse(model).unwrap();
            for b in 2..=4 {
                let mut temps = [0., 0.2, 0.8, 1.2];
                let check = |t: &[f32], cap: usize, branch: &DraftBranch, scale: f64| {
                    select(
                        &[4, 5, 6, 7][..b],
                        &vec![vec![8; 5]; b],
                        &vec![vec![6.; 5]; b],
                        &vec![Some(branch.clone()); b],
                        &[0, 2, 3, 4][..b],
                        &t[..b],
                        cap,
                        phys,
                        &[(7, 1.5)],
                        Some(&|_| (scale, 0.11)),
                    )
                };
                for limit in b..=24 {
                    let trees = check(&temps, limit, &br, 1.1).unwrap();
                    assert_eq!(trees.len(), b);
                    let rows = trees.iter().map(VerifyTree::len).sum::<usize>();
                    assert!(rows <= limit && rows >= b);
                    for (j, tree) in trees.iter().enumerate() {
                        assert_eq!(tree.ids[0], 4 + j as i64);
                        assert!(tree.ids[1..].iter().all(|&id| id == 8));
                        assert!(tree.ids.len() <= [1, 3, 4, 5][j]);
                    }
                }
                let mut bad = br.clone();
                bad.raw_margin = false;
                assert!(check(&temps, 8, &bad, 1.1).is_none());
                assert!(check(&temps, 8, &br, f64::NAN).is_none());
                assert!(check(&[0.; 4], 8, &br, 1.1).is_none());
                for t in [-0.5, 0.1, 1.25, f32::NAN] {
                    temps[1] = t;
                    assert!(check(&temps, 8, &br, 1.1).is_none());
                }
            }
        }
    }
}
