//! Admission of rows for key-coupled sampling. Temperature and the
//! *perturbed* gap carry information that draft confidence alone misses.
//! Only a prefix length changes. The original positions, random keys,
//! target sampling and rollback are authoritative for every accepted row.
use super::{margin, value, DraftBranch, PhysCost, VerifyTree};
pub(crate) fn mode() -> u8 {
    static M: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *M.get_or_init(|| match std::env::var("DS41_SAMPLE_MARGIN").as_deref() {
        Ok("1") => 1,
        Ok("check") => 2,
        _ => 0,
    })
}
pub(super) fn in_range(t: f32) -> bool {
    (0.2..=1.2).contains(&t)
}

// Logistic model selected by prompt-level held-out folds. Inputs come
// from the current block only. No in-service updates or request history.
pub(super) fn estimates(cf: &[f32], gaps: &[f32], temp: f32, tail: (f64, f64)) -> [f64; 10] {
    let t = temp as f64;
    let mut p = [0.; 10];
    for (i, &v) in cf.iter().enumerate() {
        let z = if i < 5 {
            let c = (v as f64).clamp(-5., 7.);
            let gap = (gaps[i] as f64).min(8.);
            let m = gap.min(4.);
            -1.130
                + 0.526 * c
                + 0.090 * t
                + 0.283 * m
                + 0.107 * (c - 3.).max(0.)
                + 0.160 * (i as f64 * 0.25)
                + 0.055 * m * t
                + 0.006 * c * t
                + 0.095 * m.min(1.)
                + 0.181 * (m + 0.01).sqrt()
                + 0.546 * (gap - m)
                - 0.054 * (-c).max(0.)
                - 0.180 * (t - 0.7).max(0.)
                - 0.136 * (-c).max(0.) * t
                + 0.057 * if i == 0 { 1. } else { 0. }
        } else {
            tail.0 * v as f64 + tail.1
        };
        p[i] = 1. / (1. + (-z).exp());
    }
    p
}
#[allow(clippy::too_many_arguments)]
pub(super) fn select(
    root: i64,
    draft: &[i64],
    cf: &[f32],
    br: &DraftBranch,
    temp: f32,
    tail: (f64, f64),
    phys: PhysCost,
    cap: usize,
    steps: &[(usize, f64)],
) -> Option<Vec<VerifyTree>> {
    if !in_range(temp)
        || cap == 0
        || cf.len() != draft.len()
        || !margin::valid(cf, br)
        || !tail.0.is_finite()
        || !tail.1.is_finite()
    {
        return None;
    }
    let p = estimates(cf, &br.alt_margins, temp, tail);
    let n = value::count_sample(phys, &p, (cap - 1).min(draft.len()), steps);
    static LOG: std::sync::Once = std::sync::Once::new();
    LOG.call_once(|| eprintln!("[ds41-sample] temperature and keyed margin for draft prefixes"));
    let mut ids = Vec::with_capacity(n);
    ids.push(root);
    ids.extend_from_slice(&draft[..n - 1]);
    Some(vec![VerifyTree::chain(ids)])
}
#[cfg(test)]
mod tests {
    use super::*;
    fn raw() -> DraftBranch {
        DraftBranch {
            raw_margin: true,
            alt_toks: vec![8; 5],
            alt_margins: vec![2.; 5],
            alt0_chain: vec![],
            alt0_confs: vec![],
            alt1_chain: vec![],
            alt1_confs: vec![],
            lookup_branch: None,
        }
    }
    #[test]
    fn rejects_uncalibrated_or_modified_drafts() {
        let mut b = raw();
        let phys = PhysCost::parse("33.86,5.84,58.28,2.00,3.5").unwrap();
        let s =
            |br: &DraftBranch, t| select(5, &[1; 5], &[2.; 5], br, t, (1.1, 0.11), phys, 6, &[]);
        for t in [0., 0.19, 1.21, -1., f32::NAN, f32::INFINITY] {
            assert!(s(&b, t).is_none())
        }
        for t in [0.2, 0.6, 1., 1.2] {
            assert!(s(&b, t).is_some())
        }
        b.raw_margin = false;
        assert!(s(&b, 1.).is_none());
        b.raw_margin = true;
        b.alt_margins[2] = -1.;
        assert!(s(&b, 1.).is_none());
        b.alt_margins[2] = f32::NAN;
        assert!(s(&b, 1.).is_none());
    }
    #[test]
    fn frozen_example() {
        let z = estimates(
            &[-0.25, 5., 0.5, 1.5, 2.25, 0., 1., -1.],
            &[0.25, 6., 2., 0.5, 0.],
            1.,
            (1.1, 0.11),
        );
        let first = [
            0.2656204180352466,
            0.9911763094552083,
            0.5694510461508415,
            0.5423383354888509,
            0.5698158829379062,
        ];
        for (i, x) in first.iter().enumerate() {
            assert!((z[i] - x).abs() < 1e-12)
        }
        assert_eq!(z[5], 1. / (1. + (-0.11f64).exp()));
        assert_eq!(z[6], 1. / (1. + (-(1.1f64 + 0.11)).exp()));
        assert_eq!(z[8], 0.);
    }
    #[test]
    fn prefix_always_fits() {
        let b = raw();
        for p in [
            "33.86,5.84,58.28,2.00,3.5",
            "depth:25.0,3.6,2.75,3.65,3.15,0.78,2.8",
        ] {
            let phys = PhysCost::parse(p).unwrap();
            for size in [5, 8, 10] {
                let seq = (0..size as i64).collect::<Vec<_>>();
                let cf = vec![5.; size];
                for cap in 1..=13 {
                    for max in 1..=11 {
                        let v = select(
                            101,
                            &seq,
                            &cf,
                            &b,
                            0.6,
                            (1.1, 0.11),
                            phys,
                            cap,
                            &[(max, 1e8)],
                        )
                        .unwrap();
                        assert_eq!(v.len(), 1);
                        let t = &v[0];
                        assert!(t.len() <= cap.min(max) && t.is_chain());
                        assert_eq!(t.ids[0], 101);
                        assert_eq!(t.ids[1..], seq[..t.len() - 1]);
                    }
                }
            }
        }
    }
}
