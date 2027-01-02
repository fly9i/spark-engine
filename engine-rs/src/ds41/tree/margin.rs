//! Greedy, one-stream scheduling. The draft confidence and the gap
//! between the top two Markov candidates estimate different events.
//! In particular the alternate frequency is conditional on the first
//! token being wrong, never an extra independent probability.
use super::{DraftBranch, PhysCost};

pub(crate) fn mode() -> u8 {
    static M: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *M.get_or_init(|| match std::env::var("DS41_DRAFT_MARGIN").as_deref() {
        Ok("1") => 1,
        Ok("check") => 2,
        _ => 0,
    })
}

pub(super) fn eligible(t: f32, cf: &[f32], br: &DraftBranch) -> bool {
    t == 0. && valid(cf, br)
}

pub(super) fn valid(cf: &[f32], br: &DraftBranch) -> bool {
    br.raw_margin
        && br.lookup_branch.is_none()
        && matches!(cf.len(), 5 | 8 | 10)
        && br.alt_margins.len() == 5
        && br.alt_toks.len() == 5
        && cf.iter().all(|x| x.is_finite())
        && br
            .alt_margins
            .iter()
            .all(|&m| m.is_finite() && (0.0..1e20).contains(&m))
}

fn sigmoid(x: f64) -> f64 {
    1. / (1. + (-x).exp())
}
// Rounded logistic fits to fully observed, single-token greedy traces of
// 1214. No request-local updates, future observations or model changes.
pub(super) fn main(cf: f32, j: usize, br: &DraftBranch) -> f64 {
    let c = (cf as f64).clamp(-5., 7.);
    if j >= 5 {
        return sigmoid(-0.35 + 0.80 * c);
    }
    let m = (br.alt_margins[j] as f64).min(5.);
    sigmoid(-0.9 + 0.7 * c + 0.48 * m + 0.28 * (c - 3.).max(0.))
}
pub(super) fn rescue(cf: f32, margin: f32) -> f64 {
    let c = (cf as f64).clamp(-5., 7.);
    let m = (margin as f64).min(5.);
    sigmoid(-0.15 + 0.78 * c + 0.50 * c.min(0.) - 0.27 * m + 0.20 * m.min(1.5))
}

/// Leave the price of the required root intact. Charge the marginal
/// work at a premium for sparse extra rows, including alternate nodes.
/// Only applies to a greedy singleton. The original cost remains usable
/// for the other batches and for the exact same config with this off.
pub(super) fn price(phys: PhysCost) -> PhysCost {
    match phys {
        PhysCost::Depth {
            t0,
            c_seq,
            row_b1_lo,
            row_b1_hi,
            row_batch,
            alpha,
            c_ctx,
        } => {
            let f = 1.30;
            PhysCost::Depth {
                t0,
                c_seq: c_seq - (f - 1.) * row_b1_lo,
                row_b1_lo: f * row_b1_lo,
                row_b1_hi: f * row_b1_hi,
                row_batch,
                alpha,
                c_ctx,
            }
        }
        PhysCost::Coupon {
            t0,
            c_seq,
            c_exp,
            c_lin,
            c_ctx,
            rho,
        } => {
            let f = 1.40;
            PhysCost::Coupon {
                t0,
                c_seq: c_seq - (f - 1.) * (c_exp * rho + c_lin),
                c_exp: f * c_exp,
                c_lin: f * c_lin,
                c_ctx,
                rho,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_raw_finite_greedy() {
        let mut b = DraftBranch {
            raw_margin: true,
            alt_toks: vec![1; 5],
            alt_margins: vec![1.; 5],
            alt0_chain: vec![],
            alt0_confs: vec![],
            alt1_chain: vec![],
            alt1_confs: vec![],
            lookup_branch: None,
        };
        assert!(eligible(0., &[0.; 5], &b));
        assert!(!eligible(0.1, &[0.; 5], &b));
        assert!(!eligible(0., &[0.; 6], &b));
        assert!(!eligible(0., &[f32::NAN; 8], &b));
        b.raw_margin = false;
        assert!(!eligible(0., &[0.; 8], &b));
        b.raw_margin = true;
        b.alt_margins[0] = 1e30;
        assert!(!eligible(0., &[0.; 10], &b));
        b.alt_margins[0] = f32::NAN;
        assert!(!eligible(0., &[0.; 10], &b));
        b.alt_margins[0] = 0.;
        assert!(main(0., 0, &b) < main(0., 1, &b));
        assert!(main(0., 0, &b) < main(1., 0, &b));
        b.lookup_branch = Some((0, vec![7], vec![1.]));
        assert!(!eligible(0., &[0.; 5], &b));
        for c in [-1e20, -4., -1., 0., 1., 4., 1e20] {
            for m in [0., 0.1, 1., 2., 6.] {
                b.alt_margins[0] = m;
                let p = main(c, 0, &b);
                let q = (1. - p) * rescue(c, m);
                assert!(p > 0. && q > 0. && p + q <= 1.);
            }
        }
    }
    #[test]
    fn required_root_cost_and_marginal_prices() {
        for (s, f) in [
            ("depth:25.0,3.6,2.75,3.65,3.15,0.78,2.8", 1.3),
            ("33.86,5.84,58.28,2.00,3.5", 1.4),
        ] {
            let p = PhysCost::parse(s).unwrap();
            for ctx in [0, 8192, 131071] {
                let base = p.eval(1, 1, ctx, false);
                for r in 1..=16 {
                    let estimate = base + f * (p.eval(1, r, ctx, false) - base);
                    assert!((price(p).eval(1, r, ctx, false) - estimate).abs() < 1e-10);
                }
            }
        }
    }
}
