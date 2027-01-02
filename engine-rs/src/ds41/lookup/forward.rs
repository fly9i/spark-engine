//! Reconstruct a verified portion of a transformation from a prompt anchor.
//! The confirmed answer can end anywhere, including halfway through a field.
//! Bounded attempts, no cursor or dictionary surviving a request or a round.
use super::{gram, logit, HistoryIndex, LocalPostings, Postings};
use std::sync::OnceLock;

const ANCHOR: usize = 5;
const WIDTH: usize = 6;
const RULES: usize = 8;
const CAP: usize = 63;
const SPAN: usize = 256;
const MAX_TRIES: usize = 6;
const MAX_POSTS: usize = 32;

#[derive(Clone, Copy, Default)]
struct Rule<'a> {
    from: &'a [i64],
    to: &'a [i64],
}

impl Rule<'_> {
    fn applies(&self, source: &[i64], at: usize) -> bool {
        source[at..].starts_with(self.from)
    }
    fn conflicts(&self, other: &Self) -> bool {
        self.from.starts_with(other.from) || other.from.starts_with(self.from)
    }
}

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DS41_LOOKUP_FORWARD").as_deref() == Ok("1")
            && std::env::var("DS41_LOOKUP_REWRITE").as_deref() == Ok("1")
    })
}

#[derive(Debug)]
struct Plan {
    ids: [i64; CAP],
    len: usize,
    strong: bool,
}

impl Plan {
    fn push(&mut self, part: &[i64], cap: usize) {
        let n = part.len().min(cap - self.len);
        self.ids[self.len..self.len + n].copy_from_slice(&part[..n]);
        self.len += n;
    }
}

// Adjacent replacements can have two valid synchronisation points.
// Prefer the earlier pair only when the later one lies *beyond* it on
// both sides. Crossing or overlapping anchors remain ambiguous. A
// deletion also retains the matching pair so both advances are positive.
fn boundary(s: &[i64], d: &[i64]) -> Option<(usize, usize)> {
    const PAIR: usize = 2;
    let mut first = None;
    for i in 0..=WIDTH.min(s.len().checked_sub(PAIR)?) {
        for j in 0..=WIDTH.min(d.len().checked_sub(PAIR)?) {
            if (i == 0 && j == 0) || (i != 0 && j != 0 && s[i - 1] == d[j - 1]) {
                continue;
            }
            if s[i..i + PAIR] != d[j..j + PAIR] {
                continue;
            }
            match first {
                None => first = Some((i, j)),
                Some((a, b)) if a + PAIR <= i && b + PAIR <= j => (),
                _ => return None,
            }
        }
    }
    let (a, b) = first?;
    // No source span would make the rule depend on an unverified
    // left context. Do not skip over that anchor to find a later one.
    match (a, b) {
        (0, _) => None,
        (_, 0) => Some((a + PAIR, PAIR)),
        pair => Some(pair),
    }
}

fn replay<'a>(s: &'a [i64], d: &'a [i64], cap: usize) -> Option<Plan> {
    if !s.starts_with(&d[..ANCHOR]) {
        return None;
    }
    let mut rules: [Rule<'a>; RULES] = [Rule::default(); RULES];
    let (mut i, mut j, mut size, mut count, mut same) = (0, 0, 0, 0, 0);
    let mut out = Plan {
        ids: [0; CAP],
        len: 0,
        strong: false,
    };
    let mut seen = 0usize;
    while j < d.len() {
        let src = s.get(i..)?;
        let dst = &d[j..];
        if src.is_empty() {
            return None;
        }
        if let Some((k, rule)) = rules[..size]
            .iter()
            .enumerate()
            .find(|(_, r)| r.applies(s, i))
        {
            let (a, b) = (rule.from, rule.to);
            let consumed = b.len().min(dst.len());
            if !dst.starts_with(&b[..consumed]) {
                return None;
            }
            i += a.len();
            j += consumed;
            if consumed == b.len() {
                count += 1;
                seen |= 1 << k;
            } else {
                out.push(&b[consumed..], cap);
            }
        } else if src[0] == dst[0] {
            i += 1;
            j += 1;
            same += 1;
        } else {
            if size == RULES {
                return None;
            }
            let (a, b) = boundary(src, dst)?;
            let rule = Rule {
                from: &src[..a],
                to: &dst[..b],
            };
            if rules[..size].iter().any(|r| rule.conflicts(r)) {
                return None;
            }
            rules[size] = rule;
            size += 1;
            count += 1;
            i += a;
            j += b;
        }
    }
    if size < 2 || same < 10 || 3 * same < d.len() {
        return None;
    }
    // A late rule must not retroactively rewrite any earlier plain text.
    // Re-evaluate the complete aligned prefix with the final dictionary.
    let (mut x, mut y) = (0, 0);
    while y < d.len() {
        let (step, chunk) = if let Some(r) = rules[..size].iter().find(|r| r.applies(s, x)) {
            (r.from.len(), r.to)
        } else {
            (1, s.get(x..x + 1)?)
        };
        let n = chunk.len().min(d.len() - y);
        if d[y..y + n] != chunk[..n] {
            return None;
        }
        x += step;
        y += n;
    }
    if x != i {
        return None;
    }
    out.strong = count >= 4 && seen.count_ones() >= 2 && same >= 28;
    let limit = if out.strong { cap } else { cap.min(31) };
    let mut changed = out.len > 0;
    while i < s.len() && out.len < limit {
        if let Some(r) = rules[..size].iter().find(|r| r.applies(s, i)) {
            i += r.from.len();
            out.push(r.to, limit);
            changed = true;
        } else {
            out.push(&s[i..i + 1], limit);
            i += 1;
        }
    }
    (changed && out.len >= 5).then_some(out)
}

fn plan(idx: &HistoryIndex, h: &[i64], a: &[i64], cap: usize, window: usize) -> Option<Plan> {
    if !(5..=CAP).contains(&cap) || a.len() < 16 || h.len() != idx.indexed || idx.head3.is_empty() {
        return None;
    }
    let prefix = h.len().checked_sub(a.len() - 1)?;
    let floor = if window == 0 {
        0
    } else {
        h.len().saturating_sub(window)
    };
    if prefix < floor + ANCHOR + 10 {
        return None;
    }
    let out = &a[a.len().saturating_sub(SPAN)..];
    if !h.ends_with(&out[..out.len() - 1]) {
        return None;
    }
    let mut tries = MAX_TRIES;
    let p = LocalPostings(idx, h);
    let offsets: &[usize] = &[0, 2, 5, 7, 9, 12, 15, 19, 24, 32, 42, 56, 72, 96];
    'anchor: for &skip in offsets {
        if tries == 0 || out.len() < skip + 16 {
            break;
        }
        let dst = &out[skip..];
        let gram_end = gram::<3>(&dst[..ANCHOR], 0);
        let mut pos = p.head(false, gram_end);
        // Skip saturated anchors before spending the round's alignment
        // budget. Never pick just the newest candidate from such an anchor.
        let mut posts = [0usize; MAX_TRIES];
        let mut used = 0;
        for _ in 0..MAX_POSTS {
            if pos < floor + ANCHOR {
                break;
            }
            if pos < prefix && h[pos - ANCHOR..pos] == dst[..ANCHOR] {
                if used == tries {
                    continue 'anchor;
                }
                posts[used] = pos;
                used += 1;
            }
            pos = p.prev(false, pos);
        }
        // The chain also contains generated rows and hash collisions.
        // An unseen earlier match could disagree with the apparent one.
        if pos >= floor + ANCHOR {
            return None;
        }
        tries -= used;
        let mut result: Option<Plan> = None;
        for &end in &posts[..used] {
            if let Some(q) = replay(&h[end - ANCHOR..prefix], dst, cap) {
                if let Some(r) = result.as_mut() {
                    if r.ids[..r.len] != q.ids[..q.len] {
                        return None;
                    }
                    r.strong &= q.strong;
                } else {
                    result = Some(q);
                }
            }
        }
        if result.is_some() {
            return result;
        }
    }
    None
}

pub(super) fn offer(
    idx: &HistoryIndex,
    h: &[i64],
    a: &[i64],
    cap: usize,
    window: usize,
) -> Option<(Vec<i64>, Vec<f32>, bool)> {
    let p = plan(idx, h, a, cap, window)?;
    static USED: std::sync::Once = std::sync::Once::new();
    USED.call_once(|| eprintln!("[ds41-forward-edit] confirmed prefix replay"));
    let (base, decay) = if p.strong {
        (0.9985f32, 0.9999f32)
    } else {
        (0.989f32, 0.9995f32)
    };
    let c = (0..p.len)
        .map(|i| logit(base * decay.powi(i as i32)))
        .collect();
    Some((p.ids[..p.len].to_vec(), c, true))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn documents(k: i64, count: usize) -> (Vec<i64>, Vec<i64>) {
        let mut s = Vec::new();
        let mut d = Vec::new();
        for i in 0..count as i64 {
            for (v, edit) in [(&mut s, false), (&mut d, true)] {
                let u = k + 40 * i;
                v.extend(u..u + 9);
                if edit {
                    v.extend([941, 942, 943]);
                } else {
                    v.push(901);
                }
                v.extend(u + 10..u + 17);
                if edit {
                    v.push(944);
                } else {
                    v.extend([902, 903]);
                }
                v.extend(u + 20..u + 24);
            }
        }
        (s, d)
    }

    fn check(s: &[i64], d: &[i64], cap: usize, w: usize) -> Option<Plan> {
        let mut h = s.to_vec();
        if !d.is_empty() {
            h.extend_from_slice(&d[..d.len() - 1]);
        }
        let mut idx = HistoryIndex::default();
        idx.sync(&h);
        plan(&idx, &h, d, cap, w)
    }

    #[test]
    fn fields_and_boundaries() {
        let (source, answer) = documents(3000, 26);
        let mut count = 0;
        for i in 50..answer.len() {
            for cap in [5, 7, 11, 15, 31, 47, 63] {
                if let Some(q) = check(&source, &answer[..i], cap, 0) {
                    assert!((5..=cap).contains(&q.len));
                    assert!(answer[i..].starts_with(&q.ids[..q.len]));
                    count += 1;
                }
            }
        }
        assert!(count > 3000, "{count}");
        // Ends one or two tokens into a three-token replacement.
        for j in [10, 11] {
            let i = 3 * 24 + j;
            let p = check(&source, &answer[..i], 63, 0).unwrap();
            assert!(p.strong);
            assert_eq!(p.len, 63);
            assert_eq!(answer[i..i + 63], p.ids[..]);
        }
    }

    #[test]
    fn no_lookahead_or_cross_request_state() {
        let (source, answer) = documents(5000, 10);
        let n = 74;
        let h = [&source[..], &answer[..n - 1]].concat();
        let mut idx = HistoryIndex::default();
        idx.sync(&h);
        let fp = || {
            (
                idx.indexed,
                idx.head_sig,
                idx.fp_streak,
                idx.fp_cooldown,
                idx.wide_cap,
            )
        };
        let before = fp();
        let p = plan(&idx, &h, &answer[..n], 47, 0).unwrap();
        assert_eq!(p.ids[..p.len], answer[n..n + p.len]);
        assert_eq!(before, fp());
        assert!(plan(&idx, &h, &answer[..n], 47, n + 3).is_none());
        assert!(plan(&idx, &h, &answer[..n], 47, h.len()).is_some());
        let mut other = answer[..n].to_vec();
        other[n - 2] += 200;
        assert!(plan(&idx, &h, &other, 47, 0).is_none());
        idx.clear();
        assert!(plan(&idx, &h, &answer[..n], 47, 0).is_none());
        let (s, d) = documents(20000, 9);
        let h2 = [&s[..], &d[..n - 1]].concat();
        idx.sync(&h2);
        let q = plan(&idx, &h2, &d[..n], 47, 0).unwrap();
        assert_eq!(q.ids[..q.len], d[n..n + q.len]);
        assert_ne!(q.ids[..q.len], p.ids[..p.len]);
    }

    #[test]
    fn conflicts_aliases_and_identical_copies() {
        let (s, d) = documents(5000, 8);
        let mut t = s.clone();
        let n = 100;
        t[105] += 1;
        assert!(check(&[&s[..], &t[..]].concat(), &d[..n], 31, 0).is_none());
        assert!(check(&s, &s[..n], 31, 0).is_none());
        assert!(check(&d, &d[..n], 31, 0).is_none());
        let mut bad = d.clone();
        bad[24 + 10] += 1;
        assert!(replay(&s, &bad[..n], 31).is_none());
        // A newly discovered rule also occurs untouched in the prefix.
        let mut s1 = s.clone();
        s1[5] = 901;
        let mut d1 = d.clone();
        d1[5] = 901;
        assert!(replay(&s1, &d1[..n], 31).is_none());
        assert_eq!(boundary(&[1, 2, 3], &[4, 2, 3]), Some((1, 1)));
    }

    #[test]
    fn damaged_and_short_inputs() {
        let (s, d) = documents(12000, 5);
        for n in 0..16 {
            assert!(check(&s, &d[..n], 24, 0).is_none());
        }
        for n in [0, 1, 2, 3, 4, 64, usize::MAX] {
            assert!(check(&s, &d[..80], n, 0).is_none());
        }
        for n in 0..=10 {
            assert!(check(&s[..n], &d[..80], 31, 0).is_none());
        }
        let mut seed = 589i64;
        let mut token = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 30) & 3
        };
        for m in 0..500 {
            let a: Vec<_> = (0..(m * 773 % 530)).map(|_| token()).collect();
            let b: Vec<_> = (0..(m * 13 % 330)).map(|_| token()).collect();
            let cap = m % 65;
            if let Some(p) = check(&a, &b, cap, m % 83) {
                assert!((5..=cap).contains(&p.len));
                assert!(p.ids[..p.len].iter().all(|x| (0..=3).contains(x)));
            }
        }
    }
}

#[cfg(test)]
mod splice_tests {
    use super::*;

    #[test]
    fn aligned_edits_require_two_nonoverlapping_tokens() {
        let s = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        let d = [9, 2, 3, 4, 10, 6, 7, 8, 9];
        assert_eq!(boundary(&s, &d), Some((1, 1)));
        assert_eq!(boundary(&[3, 1, 2], &[5, 1, 2]), Some((1, 1)));
        assert_eq!(boundary(&[3, 1], &[5, 1]), None);
        assert_eq!(boundary(&[1, 2, 3, 5, 6], &[5, 6, 7, 1, 2]), None);
        assert_eq!(boundary(&[1, 2, 8, 9], &[3, 2, 8, 2, 8]), None);
        assert_eq!(boundary(&[], &[]), None);
        assert_eq!(boundary(&[1, 2, 3], &[9, 1, 2, 3]), None);
        assert_eq!(boundary(&[1, 9, 7, 8], &[7, 8]), Some((4, 2)));
    }

    fn sequence(n: i64, insert: bool) -> (Vec<i64>, Vec<i64>) {
        let mut source = Vec::new();
        let mut answer = Vec::new();
        for i in 0..n {
            for (z, v) in [(&mut source, false), (&mut answer, true)] {
                z.extend([
                    101,
                    102,
                    103,
                    104,
                    105,
                    i + 1000,
                    201,
                    202,
                    203,
                    204,
                    205,
                    206,
                    207,
                ]);
                if insert {
                    // 201,202 alone must not match the earlier plain pair.
                    if v {
                        z.extend([508, 509, 510]);
                    }
                    z.extend([201, 202, 301, 302, 303, 304]);
                    if !v {
                        z.extend([601, 602]);
                    }
                    z.extend([305, 306, 307, 308]);
                } else {
                    z.push(if v { 505 } else { 501 });
                    z.extend([700 + i, 240]);
                    if v {
                        z.extend([801, 802]);
                    } else {
                        z.push(800);
                    }
                    z.extend([401, 402, 403, 404]);
                }
            }
        }
        (source, answer)
    }

    fn make(h: &[i64], d: &[i64], cap: usize, window: usize) -> Option<Plan> {
        let mut idx = HistoryIndex::default();
        let mut history = h.to_vec();
        history.extend_from_slice(&d[..d.len().saturating_sub(1)]);
        idx.sync(&history);
        plan(&idx, &history, d, cap, window)
    }

    #[test]
    fn repeated_adjacent_edits_find_a_rare_anchor() {
        let (src, dst) = sequence(24, false);
        let q = make(&src, &dst[..137], 63, 0).unwrap();
        assert_eq!(q.len, 63);
        assert!(q.strong);
        assert_eq!(q.ids[..q.len], dst[137..137 + q.len]);
        assert!(make(&src, &dst[..137], 63, 70).is_none());
        assert!(make(&src, &dst[..137], 64, 0).is_none());
    }

    #[test]
    fn reject_empty_source_and_both_prefix_orders() {
        let (src, dst) = sequence(22, true);
        for n in [100, 101, 105, 150, 241, 250, 281, 303, 428] {
            assert!(replay(&src, &dst[..n], 63).is_none());
        }
        let small = Rule {
            from: &[1, 2],
            to: &[5],
        };
        let large = Rule {
            from: &[1, 2, 3],
            to: &[6],
        };
        assert!(large.conflicts(&small) && small.conflicts(&large));
        assert!(small.conflicts(&small));
        assert!(!large.conflicts(&Rule {
            from: &[1, 3],
            to: &[4]
        }));
    }

    #[test]
    fn deletion_keeps_both_anchor_tokens_and_makes_progress() {
        let (mut src, mut dst) = (vec![], vec![]);
        for i in 0..10 {
            src.extend((10..23).map(|v| v + 20 * i));
            dst.extend((10..23).map(|v| v + 20 * i));
            src.extend([600, 601, 602, 603, 604 + i, 800, 900, 901, 902]);
            dst.extend([602, 603, 604 + i, 801, 900, 901, 902]);
        }
        for n in 50..dst.len() - 64 {
            let p = replay(&src, &dst[..n], 31).expect("unique deletion after confirmed pair");
            assert_eq!(p.ids[..p.len], dst[n..n + p.len]);
        }
    }

    #[test]
    fn conflict_and_identical_answers_decline() {
        let (s, d) = sequence(5, false);
        let mut second = s.clone();
        second[98] += 100;
        let h = [&s[..], &second[..]].concat();
        assert!(make(&h, &d[..84], 31, 0).is_none());
        assert!(make(&s, &s[..84], 31, 0).is_none());
        assert!(make(&d, &d[..84], 31, 0).is_none());
        assert!(make(&s, &d[..12], 31, 0).is_none());
    }

    #[test]
    fn verify_caps_at_every_transition() {
        for insert in [false, true] {
            let (s, d) = sequence(20, insert);
            let mut emitted = 0;
            for n in 0..d.len() - 64 {
                for cap in [5, 7, 12, 31, 35, 63] {
                    if let Some(q) = make(&s, &d[..n], cap, 0) {
                        assert!((5..=cap).contains(&q.len));
                        assert_eq!(q.ids[..q.len], d[n..n + q.len], "insert={insert} n={n}");
                        emitted += 1;
                    }
                }
            }
            if insert {
                assert_eq!(emitted, 0, "unanchored insertion");
            } else {
                assert!(emitted > 1200, "emitted={emitted}");
            }
        }
    }

    #[test]
    fn crowded_postings_do_not_change_the_index() {
        let mut idx = HistoryIndex::default();
        let history = vec![2; 1 << 20];
        idx.sync(&history);
        let d = [2; 420];
        let count = idx.indexed;
        let before = idx.prev3.capacity();
        for _ in 0..64 {
            assert!(plan(&idx, &history, &d, 63, 0).is_none());
        }
        assert_eq!(count, idx.indexed);
        assert_eq!(before, idx.prev3.capacity());
        let mut x = 1_234_567u64;
        for _ in 0..1024 {
            let mut v = [0i64; 160];
            for t in &mut v {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                *t = (x >> 60) as i64;
            }
            let (a, b) = v.split_at_mut(80);
            b[..ANCHOR].copy_from_slice(&a[..ANCHOR]);
            if let Some(p) = replay(a, b, 32) {
                assert!((5..=32).contains(&p.len));
            }
        }
    }
}
