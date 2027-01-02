//! Optional independent proposals for 2..4 requests. Never join histories,
//! pool samples, or persist a compiled substitution. Only the *number* of
//! rows chosen for each verified chain can depend on the other requests.
//! In particular, a failed proposal in a sampled group must leave the
//! original draft generator in charge of all lanes.
use std::sync::OnceLock;

pub(in crate::ds41) fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DS41_LOOKUP_GROUP").as_deref() {
        Ok("1") => 1, // also try alignment in greedy groups
        Ok("2") => 2, // extend keyed proposals and series as well
        _ => 0,
    })
}

pub(in crate::ds41) fn edits(n: usize, mode: u8, batch: bool) -> bool {
    matches!(mode, 1 | 2) && batch && (2..=4).contains(&n)
}

// The single-lane keyed copy keeps the original opt-in policy. A sampled
// pack uses the stricter keyed mode. The caller must still require split
// verification. batch_on() in turn requires batch invariance, fast lookup,
// split attention and no rejection sampling, fixed budgets or diagnostics.
pub(in crate::ds41) fn sampled(temps: &[f32], group: u8, keyed: u8, batch: bool) -> bool {
    super::keyed::eligible(temps, keyed)
        || (group == 2
            && keyed == 2
            && edits(temps.len(), group, batch)
            && temps.iter().all(|t| (0.0..=1.0).contains(t))
            && temps.iter().any(|&t| t > 0.))
}

type Offer = (Vec<i64>, Vec<f32>, &'static str);

pub(in crate::ds41) fn offer(
    primary: Option<(Vec<i64>, Vec<f32>, bool)>,
    series: impl FnOnce() -> Option<(Vec<i64>, Vec<f32>)>,
    cap: usize,
    vocab: i64,
) -> Option<Offer> {
    let (ids, confidence, source) = if let Some((ids, c, edit)) = primary {
        (ids, c, if edit { "keyed_edit" } else { "keyed_copy" })
    } else {
        let (ids, c) = series()?;
        (ids, c, "keyed_series")
    };
    if ids.is_empty()
        || ids.len() > cap
        || ids.len() != confidence.len()
        || ids.iter().any(|&t| t < 0 || t >= vocab)
        || confidence.iter().any(|c| !c.is_finite())
    {
        return None;
    }
    Some((ids, confidence, source))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ds41::repeat::pack;

    #[test]
    fn edit_scope_is_local_to_opted_in_small_batches() {
        for n in 0..10 {
            for m in 0..4 {
                assert!(!edits(n, m, false));
                assert_eq!(
                    edits(n, m, true),
                    (2..=4).contains(&n) && (1..=2).contains(&m)
                );
            }
        }
    }

    #[test]
    fn solo_preserves_the_existing_keyed_gate() {
        for t in [0., 0.25, 1., 1.01, f32::NAN, f32::INFINITY] {
            for group in 0..4 {
                for keyed in 0..4 {
                    for batch in [true, false] {
                        assert_eq!(
                            sampled(&[t], group, keyed, batch),
                            super::super::keyed::eligible(&[t], keyed)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn reject_invalid_or_large_sampled_groups() {
        for n in 0..=8 {
            assert!(!sampled(&vec![0.; n], 2, 2, true));
            assert_eq!(sampled(&vec![1.; n], 2, 2, true), (1..=4).contains(&n));
        }
        for t in [-0.01, 1.01, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert!(!sampled(&[0., 1., t], 2, 2, true));
        }
    }

    #[test]
    fn independent_temperatures_require_both_switches() {
        for group in 0..4 {
            for keyed in 0..4 {
                let t = [1., 0.5, 0., 0.];
                assert_eq!(sampled(&t, group, keyed, true), group == 2 && keyed == 2);
                assert!(!sampled(&t, group, keyed, false));
            }
        }
    }

    #[test]
    fn do_not_scan_for_series_after_a_match() {
        for edit in [true, false] {
            let a = offer(Some((vec![0, 3], vec![4.; 2], edit)), || panic!(), 2, 4).unwrap();
            assert_eq!(a.2, if edit { "keyed_edit" } else { "keyed_copy" });
        }
        let b = offer(None, || Some((vec![7; 5], vec![3.; 5])), 6, 8).unwrap();
        assert_eq!(b.2, "keyed_series");
        assert!(offer(None, || None, 6, 8).is_none());
    }

    #[test]
    fn invalid_candidates_never_reach_verify() {
        for (d, c) in [
            (vec![], vec![]),
            (vec![0; 9], vec![3.; 9]),
            (vec![1], vec![3.; 2]),
            (vec![-1], vec![4.]),
            (vec![8], vec![4.]),
            (vec![1], vec![f32::NAN]),
            (vec![0], vec![f32::INFINITY]),
        ] {
            assert!(offer(Some((d.clone(), c.clone(), false)), || panic!(), 8, 8).is_none());
            assert!(offer(None, || Some((d, c)), 8, 8).is_none());
        }
    }

    #[test]
    fn pack_never_spends_another_lanes_short_tail() {
        for tp in [2, 3] {
            for b in 2..=4 {
                for warm in [false, true] {
                    let cap = pack::cap(tp, b, 64, 128, 63, warm).unwrap();
                    let rooms = vec![cap; b];
                    let mut cs = vec![vec![4.6; cap]; b];
                    let w = pack::choose(tp, &cs, &rooms, 64, (0.90, 0.05), warm).unwrap();
                    assert!(w[..b].iter().all(|&n| n >= 5 && n < 32 && n <= cap));
                    let rows = b + w.iter().sum::<usize>();
                    assert!(rows <= 32 || (tp == 3 && warm && matches!(rows, 48 | 64)));
                    cs[b - 1].truncate(4);
                    assert!(pack::choose(tp, &cs, &rooms, 64, (0.90, 0.05), warm).is_none());
                }
            }
        }
    }
}
