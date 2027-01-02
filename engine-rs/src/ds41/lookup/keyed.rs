//! A proposal for single-stream, position-keyed target sampling. The prompt
//! and the committed part of the answer are the only sources. No draft RNG,
//! target logits, probability correction, speculative state or sampled keys
//! are retained here. Rejection sampling must continue to use its own draft.
use super::{forward, logit, HistoryIndex};
use crate::ds41::repeat;
use std::sync::OnceLock;

pub(in crate::ds41) fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        if !repeat::enabled() || repeat::rate_mode() != 3 {
            return 0;
        }
        match std::env::var("DS41_LOOKUP_KEYED").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            _ => 0,
        }
    })
}

pub(in crate::ds41) fn eligible(temps: &[f32], mode: u8) -> bool {
    matches!(mode, 1 | 2) && temps.len() == 1 && temps[0] > 0. && temps[0] <= 1.
}

pub(in crate::ds41) fn propose(
    idx: &mut HistoryIndex,
    history: &[i64],
    answer: &[i64],
    cap: usize,
    window: usize,
    mode: u8,
) -> Option<(Vec<i64>, Vec<f32>, bool)> {
    // Bound the history check even for very long agent responses. Never
    // traverse from a prompt match into the generated part of the history.
    if !matches!(mode, 1 | 2)
        || !(6..=63).contains(&cap)
        || answer.len() < 16
        || idx.fp_cooldown != 0
    {
        return None;
    }
    let prefix = history.len().checked_sub(answer.len() - 1)?;
    let start = answer.len().saturating_sub(48);
    let query = &answer[start..];
    if prefix < 6 || !history.ends_with(&query[..query.len() - 1]) {
        return None;
    }
    let hit = idx.match_end(history, query, 6, 48, cap, window);
    if forward::enabled() {
        if let Some(offer) = forward::offer(idx, history, answer, cap, window) {
            return Some(offer);
        }
    }
    let (n, end) = hit?;
    let left = prefix.checked_sub(end)?;
    if let Some(data) = repeat::align(history, answer, end, cap.min(31), window) {
        let conf = confidence(data.len(), 0.989, 0.9995);
        return Some((data, conf, true));
    }
    // A long, exact match in the prompt provides evidence for widening a
    // sampled copy. Shorter runs fall back to the normal sampled policy.
    if mode != 2 || n < 32 || left < 16 {
        return None;
    }
    let len = cap.min(left);
    let conf = confidence(len, 0.9985, 0.9998);
    Some((history[end..end + len].to_vec(), conf, false))
}

fn confidence(len: usize, base: f32, decay: f32) -> Vec<f32> {
    (0..len)
        .map(|i| logit(base * decay.powi(i as i32)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_mixed_or_out_of_range_sampling() {
        for mode in 0..=3 {
            for t in [-1., 0., 0.25, 1., 1.01, f32::INFINITY, f32::NAN] {
                let want = matches!(mode, 1 | 2) && matches!(t, 0.25 | 1.);
                assert_eq!(eligible(&[t], mode), want);
                assert!(!eligible(&[t, t], mode));
                assert!(!eligible(&[0., t], mode));
            }
            assert!(!eligible(&[], mode));
        }
    }

    #[test]
    fn strict_prompt_boundary_and_budget() {
        let mut idx = HistoryIndex::default();
        let prompt: Vec<_> = (100..225).collect();
        let output = &prompt[22..54];
        let mut h = prompt.clone();
        h.extend_from_slice(&output[..31]);
        for cap in 0..=66 {
            for m in 0..=3 {
                let got = propose(&mut idx, &h, output, cap, 0, m);
                if m == 2 && (6..=63).contains(&cap) {
                    let (d, c, edit) = got.unwrap();
                    assert_eq!(d, prompt[54..54 + cap]);
                    assert_eq!(d.len(), c.len());
                    assert!(!edit && c.iter().all(|x| x.is_finite()));
                } else {
                    assert!(got.is_none());
                }
            }
        }
        assert!(propose(&mut idx, &h, output, 63, 31, 2).is_none());
        idx.fp_cooldown = 1;
        assert!(propose(&mut idx, &h, output, 63, 0, 2).is_none());
    }

    #[test]
    fn stale_short_and_generated_spans_are_not_prompt() {
        let xs: Vec<_> = (0..128).collect();
        let predict = |h: &[i64], a: &[i64]| propose(&mut HistoryIndex::default(), h, a, 63, 0, 2);
        let mut h = xs.clone();
        h.extend_from_slice(&xs[80..111]);
        let (d, _, _) = predict(&h, &xs[80..112]).unwrap();
        assert_eq!(d, xs[112..]);
        assert!(predict(&h, &xs[81..112]).is_none());
        assert!(predict(&h, &xs[0..32]).is_none());
        assert!(predict(&xs[..20], &xs).is_none());
        let mut generated = xs[..64].to_vec();
        generated.extend_from_slice(&xs[..32]);
        let mut history = vec![190; 70];
        history.extend_from_slice(&generated[..generated.len() - 1]);
        assert!(predict(&history, &generated).is_none());
    }

    #[test]
    fn repeated_change_uses_only_prefix() {
        let make = |word| {
            let mut out: Vec<i64> = (0..20).collect();
            for i in 0..10 {
                out.push(word);
                out.extend(40 + i * 13..53 + i * 13);
            }
            out
        };
        let prompt = make(1001);
        let answer = make(999);
        let mut h = prompt;
        h.extend_from_slice(&answer[..47]);
        let mut idx = HistoryIndex::default();
        for cap in [6, 15, 23, 31, 47, 63] {
            let (d, c, edit) = propose(&mut idx, &h, &answer[..48], cap, 0, 1).unwrap();
            assert!(edit && d.len() <= cap && d.len() >= 5);
            assert_eq!(d, answer[48..48 + d.len()]);
            assert_eq!(c.len(), d.len());
        }
    }
}
