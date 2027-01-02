//! Optional proposals for several simultaneous, local substitutions.
//! Infer rules only between a fragment of this prompt and the verified
//! answer so far. Every application is still a draft checked by the target.
use std::sync::OnceLock;

const SPAN: usize = 512;
const ANCHOR: usize = 4;
const MAX_FIELDS: usize = 8;
const MAX_EDITS: usize = 24;
const WIDTH: usize = 6;
type Pair<'a> = (&'a [i64], &'a [i64]);

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS41_LOOKUP_REWRITE").as_deref() == Ok("1"))
}

// At a mismatch, require exactly one pair of short, nonempty spans
// with a matching left context. Matching first symbols belong to the
// context, and would otherwise generate many equivalent longer pairs.
fn preceding<'a>(left: &'a [i64], right: &'a [i64]) -> Result<Option<Pair<'a>>, ()> {
    let mut found = None;
    for u in 1..=WIDTH.min(left.len().saturating_sub(ANCHOR)) {
        let i = left.len() - u;
        for v in 1..=WIDTH.min(right.len().saturating_sub(ANCHOR)) {
            let j = right.len() - v;
            if left[i] != right[j] && left[i - ANCHOR..i] == right[j - ANCHOR..j] {
                if found.is_some() {
                    return Err(());
                }
                found = Some((&left[i..], &right[j..]));
            }
        }
    }
    Ok(found)
}

fn next<'a>(source: &'a [i64], pairs: &[Pair<'a>]) -> (usize, &'a [i64], bool) {
    for &(from, to) in pairs {
        if source.starts_with(from) {
            return (from.len(), to, true);
        }
    }
    (1, &source[..1], false)
}

pub(super) fn propose(
    history: &[i64],
    answer: &[i64],
    end: usize,
    cap: usize,
    window: usize,
) -> Option<Vec<i64>> {
    let prefix = history.len().checked_sub(answer.len().checked_sub(1)?)?;
    if end >= prefix || !(5..=63).contains(&cap) || answer.len() < 6 + 2 * (1 + ANCHOR) {
        return None;
    }
    let low = if window == 0 {
        0
    } else {
        history.len().saturating_sub(window)
    };
    let src = history.get(low.max(end.saturating_sub(SPAN))..end)?;
    let dst = &answer[answer.len().saturating_sub(SPAN)..];
    if !history.ends_with(&dst[..dst.len() - 1]) || !src.ends_with(&dst[dst.len() - 6..]) {
        return None;
    }
    let (mut i, mut j) = (src.len(), dst.len());
    let mut pairs: [Pair<'_>; MAX_FIELDS] = [(&[], &[]); MAX_FIELDS];
    let (mut size, mut edits) = (0, 0);
    loop {
        let start = i;
        while i > 0 && j > 0 && src[i - 1] == dst[j - 1] {
            i -= 1;
            j -= 1;
        }
        if start - i < ANCHOR {
            return None;
        }
        if i <= ANCHOR || j <= ANCHOR || edits == MAX_EDITS {
            break;
        }
        // A prompt can have instructions before the copied text, and
        // the answer can have its own preamble. Do not cross an unaligned
        // boundary. Multiple possible alignments are a separate error.
        let Some((from, to)) = preceding(&src[..i], &dst[..j]).ok()? else {
            break;
        };
        let mut duplicate = false;
        for &(a, b) in &pairs[..size] {
            if a == from && b == to {
                duplicate = true;
            } else if a.starts_with(from) || from.starts_with(a) {
                // A source prefix must have a unique interpretation.
                return None;
            }
        }
        if !duplicate {
            *pairs.get_mut(size)? = (from, to);
            size += 1;
        }
        i -= from.len();
        j -= to.len();
        edits += 1;
    }
    if size < 2 {
        return None;
    }
    // Replay forward to reject rules that also rewrite an unchanged
    // occurrence. Substitutions are simultaneous, never recursive.
    let rules = &pairs[..size];
    while i < src.len() {
        let (step, out, _) = next(&src[i..], rules);
        if !dst[j..].starts_with(out) {
            return None;
        }
        i += step;
        j += out.len();
    }
    if j != dst.len() {
        return None;
    }
    // Never extend the source into the generated portion of history.
    let future = &history[end..prefix];
    let mut output = Vec::with_capacity(cap);
    let (mut at, mut changed) = (0, false);
    while at < future.len() && output.len() < cap {
        let (step, chunk, rewrite) = next(&future[at..], rules);
        output.extend_from_slice(&chunk[..chunk.len().min(cap - output.len())]);
        at += step;
        changed |= rewrite;
    }
    (changed && output.len() >= 5).then_some(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn stream(changes: &[Vec<i64>], tail: &[i64]) -> Vec<i64> {
        let mut v = Vec::new();
        for (i, c) in changes.iter().enumerate() {
            let a = 1000 + i as i64 * 13;
            v.extend(a..a + 9);
            v.extend(c);
        }
        v.extend(2200..2208);
        v.extend(tail);
        v
    }
    fn run(before: &[Vec<i64>], after: &[Vec<i64>], rest: &[i64], cap: usize) -> Option<Vec<i64>> {
        let mut h = stream(before, rest);
        let end = h.len() - rest.len();
        let a = stream(after, &[]);
        h.extend_from_slice(&a[..a.len() - 1]);
        propose(&h, &a, end, cap, 0)
    }

    #[test]
    fn simultaneous_substitutions_keep_token_boundaries() {
        for n in 1..=WIDTH as i64 {
            for m in 1..=WIDTH as i64 {
                let a: Vec<_> = (1..1 + n).collect();
                let b: Vec<_> = (71..71 + m).collect();
                let before = [a.clone(), b.clone(), a.clone()];
                let after = [b.clone(), a.clone(), b.clone()];
                let mut src = Vec::new();
                let mut dst = Vec::new();
                for i in 0..24 {
                    src.extend_from_slice(&a);
                    dst.extend_from_slice(&b);
                    src.push(900 + i);
                    dst.push(900 + i);
                    src.extend_from_slice(&b);
                    dst.extend_from_slice(&a);
                }
                for cap in 5..=63 {
                    assert_eq!(run(&before, &after, &src, cap).unwrap(), dst[..cap]);
                }
            }
        }
    }

    #[test]
    fn reject_ambiguous_and_conflicting_edits() {
        let before = [vec![1], vec![7], vec![1]];
        let f = [7, 22, 1, 2, 3, 4];
        for last in [1, 9] {
            // A previously changed source was unchanged or changed differently.
            assert_eq!(run(&before, &[vec![2], vec![5], vec![last]], &f, 12), None);
        }
        let after = [vec![2], vec![3], vec![2]];
        assert_eq!(
            run(&[vec![1, 4], vec![1], vec![1, 4]], &after, &f, 12),
            None
        );
        assert_eq!(run(&before, &after, &[44; 12], 12), None);
        assert_eq!(run(&before, &after, &[1, 7], 12), None);
        assert_eq!(run(&before, &before, &f, 12), None);
        assert_eq!(run(&[vec![1]], &[vec![5]], &f, 12), None);
        let too_many: Vec<_> = (1..=9).map(|t| vec![t]).collect();
        let to: Vec<_> = (101..=109).map(|t| vec![t]).collect();
        assert_eq!(run(&too_many, &to, &f, 12), None);
        // Two different matching left contexts, both within the span cap.
        assert_eq!(preceding(&[1, 1, 1, 1, 1, 5], &[1, 1, 1, 1, 1, 7]), Err(()));
    }
    #[test]
    fn unrelated_preambles_do_not_become_rules() {
        let mut h = vec![42; 800];
        h.extend(stream(&[vec![1], vec![3]], &[1, 42, 3, 33, 44]));
        let end = h.len() - 5;
        let mut a = vec![987; 701];
        a.extend(stream(&[vec![2], vec![4]], &[]));
        h.extend_from_slice(&a[..a.len() - 1]);
        assert_eq!(propose(&h, &a, end, 63, 0), Some(vec![2, 42, 4, 33, 44]));
    }
    #[test]
    fn bounded_prompt_and_verified_suffix_only() {
        let mut h: Vec<_> = vec![22; 200_000];
        h.extend(stream(&[vec![1], vec![2]], &[1, 3, 2, 6, 7]));
        let end = h.len() - 5;
        let mut a = stream(&[vec![2], vec![7, 7]], &[]);
        h.extend_from_slice(&a[..a.len() - 1]);
        assert_eq!(propose(&h, &a, end, 63, 90), Some(vec![2, 3, 7, 7, 6, 7]));
        assert_eq!(propose(&h, &a, end, 63, 48), None);
        for k in [0, 1, 4, 64, 65, usize::MAX] {
            assert_eq!(propose(&h, &a, end, k, 0), None);
        }
        for k in [0, end + 5, h.len(), usize::MAX] {
            assert_eq!(propose(&h, &a, k, 63, 0), None);
        }
        let j = a.len() - 1;
        a[j] += 1;
        assert_eq!(propose(&h, &a, end, 63, 0), None);
        a[j] -= 1;
        a[j - 2] += 1;
        assert_eq!(propose(&h, &a, end, 63, 0), None);
        assert_eq!(propose(&[], &a, end, 63, 0), None);
        assert_eq!(propose(&h, &[], end, 63, 0), None);
    }
}
