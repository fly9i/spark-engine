//! Bounded draft-only continuation of repeated records with changing fields.
//!
//! Detect templates in the current answer only. Adjacent groups of up to
//! three decimal digits form a single field. In each column require equal
//! literal tokens or constant first differences in four complete records.
//! An optional higher-order rule uses at least six numeric observations.
//! A single mismatch discards the hypothesis. No regex, external data,
//! draft cache, prompt search or access to other requests. The target
//! verifier still decides every token and owns all sequence state.
use std::path::{Path, PathBuf};

const BASE: [usize; 4] = [0, 0, 10, 110];
const CODES: usize = 1110;
const COLS: usize = 48;
const PERIODS: usize = 4;
const LONG: usize = 6;
const MAX_ATOMS: usize = LONG * COLS;
const MAX_DIGITS: usize = 15;

pub(super) struct Patterns {
    digits: Box<[u16]>,
    token: Box<[i64]>,
    limit: usize,
    poly: bool,
    pub(super) batch: usize,
}
#[derive(Clone, Copy, Default, Debug)]
struct Atom {
    value: i64,   // token ID for a literal
    width: usize, // zero for a literal
}
impl Atom {
    fn padded(self) -> bool {
        self.width > 1 && self.value < 10_i64.pow(self.width as u32 - 1)
    }
    fn delta(self, last: Self) -> Option<i64> {
        match (self.width == 0, last.width == 0) {
            (true, true) if self.value == last.value => Some(0),
            (false, false) if self.width == last.width || (!self.padded() && !last.padded()) => {
                self.value.checked_sub(last.value)
            }
            _ => None,
        }
    }
}

// Six observations are required before leaving the affine case. This
// recognizer has no request state, unbounded history or rounding.
#[derive(Clone, Copy, Default)]
enum Step {
    #[default]
    Fixed,
    Diff(i64, i64), // latest first difference, constant second difference
    Multiply(i64),
    AddPrevious(i64),
}
impl Step {
    fn advance(&mut self, value: i64) -> Option<i64> {
        match self {
            Self::Fixed => Some(value),
            Self::Diff(d, a) => {
                *d = d.checked_add(*a)?;
                value.checked_add(*d)
            }
            Self::Multiply(m) => value.checked_mul(*m),
            Self::AddPrevious(v) => {
                let x = value.checked_add(*v)?;
                *v = value;
                Some(x)
            }
        }
    }
}
fn fit(atoms: &[Atom], period: usize, poly: bool) -> Option<(Step, usize)> {
    let a = atoms[0];
    let at = |i: usize| atoms[i * period];
    let d = a.delta(at(1))?;
    let affine = (1..PERIODS - 1).all(|i| at(i).delta(at(i + 1)) == Some(d));
    let count = if affine { PERIODS } else { LONG };
    if (count - 1) * period >= atoms.len() {
        return None;
    }
    let step = if affine {
        if d == 0 {
            Step::Fixed
        } else {
            Step::Diff(d, 0)
        }
    } else {
        if !poly || a.width == 0 {
            return None;
        }
        let mut ds = [0; LONG - 1];
        for (i, d) in ds.iter_mut().enumerate() {
            *d = at(i).delta(at(i + 1))?;
        }
        let s = ds[0].checked_sub(ds[1])?;
        let prev = at(1).value;
        if ds.windows(2).all(|v| v[0].checked_sub(v[1]) == Some(s)) {
            Step::Diff(d, s)
        } else if prev > 0
            && a.value % prev == 0
            && (2..=1000).contains(&(a.value / prev))
            && (1..LONG - 1).all(|i| at(i + 1).value.checked_mul(a.value / prev) == Some(at(i).value))
        {
            Step::Multiply(a.value / prev)
        } else if (0..LONG - 2).all(|i| at(i + 1).value.checked_add(at(i + 2).value) == Some(at(i).value)) {
            Step::AddPrevious(prev)
        } else {
            return None;
        }
    };
    let pad = if (0..count).any(|r| at(r).padded()) {
        if (1..count).any(|r| at(r).width != a.width) {
            return None;
        }
        a.width
    } else {
        0
    };
    Some((step, pad))
}

impl Patterns {
    pub(super) fn open(shard: &Path, vocab: i64) -> Option<Self> {
        let limit = std::env::var("DS41_PATTERN_DRAFT")
            .ok()?
            .parse::<usize>()
            .ok()?
            .min(63);
        if limit < 4 {
            return None;
        }
        let path = std::env::var_os("DS41_TOKENIZER")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::var_os("DS41_CKPT")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| shard.to_path_buf())
                    .join("tokenizer.json")
            });
        let result = (|| {
            let bytes = std::fs::read(path).ok()?;
            let t: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
            let ids = t.get("model")?.get("vocab")?.as_object()?;
            Self::build(usize::try_from(vocab).ok()?, limit, |s| ids.get(s)?.as_i64())
        })();
        let mut result = result;
        if let Some(p) = result.as_mut() {
            p.poly = std::env::var("DS41_PATTERN_POLY").as_deref() == Ok("1");
            p.batch = std::env::var("DS41_PATTERN_BATCH")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1usize)
                .clamp(1, 4);
            eprintln!(
                "[ds41-pattern] rank0 ready, draft limit={limit}, batch={}, extra={}",
                p.batch, p.poly
            );
        } else {
            eprintln!("[ds41-pattern] no valid decimal vocabulary, using standard lookup");
        }
        result
    }
    fn build(vocab: usize, limit: usize, get: impl Fn(&str) -> Option<i64>) -> Option<Self> {
        if !(CODES..=1 << 20).contains(&vocab) {
            return None;
        }
        let mut digits = vec![u16::MAX; vocab].into_boxed_slice();
        let mut token = vec![-1i64; CODES].into_boxed_slice();
        for width in 1..=3 {
            for n in 0..10usize.pow(width as u32) {
                let id = get(&format!("{n:0width$}"))?;
                let d = digits.get_mut(usize::try_from(id).ok()?)?;
                if *d != u16::MAX {
                    return None;
                }
                let code = BASE[width] + n;
                *d = code as u16;
                token[code] = id;
            }
        }
        Some(Self {
            digits,
            token,
            limit,
            poly: true,
            batch: 1,
        })
    }
    fn read(&self, id: i64) -> Option<Atom> {
        let code = *self.digits.get(usize::try_from(id).ok()?)? as usize;
        if code == u16::MAX as usize {
            return Some(Atom { value: id, width: 0 });
        }
        let width = if code >= 110 {
            3
        } else if code >= 10 {
            2
        } else {
            1
        };
        Some(Atom {
            value: (code - BASE[width]) as i64,
            width,
        })
    }
    fn push(&self, a: Atom, min_width: usize, ids: &mut Vec<i64>, lim: usize) -> Option<()> {
        if a.width == 0 {
            ids.push(a.value);
            return Some(());
        }
        let next = a.value;
        if !(0..10_i64.pow(MAX_DIGITS as u32)).contains(&next) {
            return None;
        }
        let mut remaining = min_width.max(next.max(1).ilog10() as usize + 1);
        while remaining > 0 && ids.len() < lim {
            let n = remaining.min(3);
            remaining -= n;
            let piece = (next / 10_i64.pow(remaining as u32)) % 10_i64.pow(n as u32);
            ids.push(self.token[BASE[n] + piece as usize]);
        }
        Some(())
    }
    // Walk backwards so the scan is bounded even for an answer with
    // millions of tokens. The first atom in this buffer is the newest.
    fn suffix(&self, answer: &[i64], atoms: &mut [Atom; MAX_ATOMS]) -> Option<usize> {
        let mut n = 0;
        for &id in answer.iter().rev().take(MAX_ATOMS * 5 + 1) {
            if n == MAX_ATOMS && atoms[n - 1].width == 0 {
                break;
            }
            let x = self.read(id)?;
            if x.width > 0 && n > 0 && atoms[n - 1].width > 0 {
                let a = &mut atoms[n - 1];
                if x.width != 3 || a.width + x.width > MAX_DIGITS {
                    // Keep only complete younger fields when the boundary is ambiguous.
                    n -= 1;
                    break;
                }
                a.value += x.value * 10_i64.pow(a.width as u32);
                a.width += 3;
            } else if n < MAX_ATOMS {
                atoms[n] = x;
                n += 1;
            } else {
                break;
            }
            if n == COLS && atoms[..n].iter().all(|a| a.width == 0) {
                return None;
            }
        }
        Some(n)
    }
    pub(super) fn draft(&self, answer: &[i64], cap: usize) -> Option<(Vec<i64>, Vec<f32>)> {
        let cap = cap.min(self.limit);
        if answer.len() < PERIODS * 2 || cap < 4 {
            return None;
        }
        let ids = self.candidate(answer, cap).or_else(|| {
            // A verified prefix sometimes ends inside a long number. Try
            // the preceding delimiter and consume only an exact prefix
            // match for the already committed numeric token groups.
            let mut n = 0;
            for &id in answer.iter().rev().take(MAX_DIGITS / 3) {
                if self.read(id)?.width != 3 {
                    break;
                }
                n += 1;
            }
            if n == 0 || n >= MAX_DIGITS / 3 {
                return None;
            }
            let (before, known) = answer.split_at(answer.len() - n);
            let mut ids = self.candidate(before, cap + n)?;
            if ids.len() < n + 4 || !ids.starts_with(known) {
                return None;
            }
            ids.copy_within(n.., 0);
            ids.truncate(ids.len() - n);
            Some(ids)
        })?;
        // Soft scores only size the draft. They are never used to
        // sample the output or bypass an acceptance check.
        let c = (0..ids.len()).map(|j| 5.3f32 - j as f32 * 0.02).collect();
        Some((ids, c))
    }
    fn candidate(&self, answer: &[i64], cap: usize) -> Option<Vec<i64>> {
        let mut atoms = [Atom::default(); MAX_ATOMS];
        let n = self.suffix(answer, &mut atoms)?;
        'stride: for period in 2..=(n / PERIODS).min(COLS) {
            let mut step = [Step::Fixed; COLS];
            let mut pad = [0; COLS];
            let mut change = false;
            let mut literal = false;
            for j in 0..period {
                let Some((s, p)) = fit(&atoms[j..n], period, self.poly) else {
                    continue 'stride;
                };
                step[j] = s;
                pad[j] = p;
                change |= !matches!(s, Step::Fixed);
                literal |= atoms[j].width == 0;
            }
            if !change || !literal {
                continue;
            }
            let mut ids = Vec::with_capacity(cap);
            'emit: while ids.len() < cap {
                for j in (0..period).rev() {
                    if ids.len() == cap {
                        break 'emit;
                    }
                    let Some(next) = step[j].advance(atoms[j].value) else {
                        break 'emit;
                    };
                    atoms[j].value = next;
                    if self.push(atoms[j], pad[j], &mut ids, cap).is_none() {
                        break 'emit;
                    }
                }
            }
            return (ids.len() >= 4).then_some(ids);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn patterns() -> Patterns {
        // No relationship between order in the vocabulary and numeric value.
        Patterns::build(1200, 63, |s| {
            Some(((BASE[s.len()] + s.parse::<usize>().ok()?) * 37 % 1111) as i64)
        })
        .unwrap()
    }
    fn encode(p: &Patterns, text: &str) -> Vec<i64> {
        let mut a = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i].is_ascii_digit() {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() && i - start < 3 {
                    i += 1;
                }
                a.push(p.token[BASE[i - start] + text[start..i].parse::<usize>().unwrap()]);
            } else {
                a.push(1112 + bytes[i] as i64 % 80);
                i += 1;
            }
        }
        a
    }
    #[test]
    fn multiple_fields_and_width_changes() {
        let p = patterns();
        for (h, f) in [
            ("6 7 8 9 ", "10 11 12 13 14 15 "),
            ("997,998,999,1000,", "1001,1002,1003,1004,"),
            ("0015:0012:0009:0006:", "0003:0000:"),
            ("x[5]=1;x[7]=4;x[9]=7;x[11]=10;", "x[13]=13;x[15]=16;"),
            (
                "a 1010 b 1012 a 1014 b 1016 a 1018 b 1020 a 1022 b 1024 ",
                "a 1026 b 1028 ",
            ),
            (",41,38,35,32", ",29,26,23"),
            ("a3100019 a3100021 a3100023 a3100025 ", "a3100027 a3100029 "),
        ] {
            let f = encode(&p, f);
            let (d, c) = p
                .draft(&encode(&p, h), f.len())
                .unwrap_or_else(|| panic!("no pattern for {h}"));
            assert_eq!(f, d, "{h}");
            assert_eq!(d.len(), c.len());
            for k in 4..f.len() {
                assert_eq!(p.draft(&encode(&p, h), k).unwrap().0, &d[..k]);
            }
        }
    }
    #[test]
    fn declines_ambiguous_templates_and_invalid_inputs() {
        let p = patterns();
        for s in [
            "1 2 3 ",
            "1 2 3 5 ",
            "1 1 1 1 1 ",
            "1 02 3 04 ",
            "1 2 3,4 ",
            "hey hey hey hey ",
            "999999999999996,999999999999997,999999999999998,999999999999999,",
            "9 6 3 0 ",
            "012345678901234567890",
        ] {
            assert!(p.draft(&encode(&p, s), 31).is_none(), "{s}");
        }
        let mut a = encode(&p, "1 2 3 4 ");
        assert!(p.draft(&a, 3).is_none());
        for id in [-1, 1200, i64::MAX] {
            a.push(id);
            assert!(p.draft(&a, 63).is_none());
            a.pop();
        }
        assert!(Patterns::build(1200, 15, |_| Some(0)).is_none());
        assert!(Patterns::build(1200, 15, |_| None).is_none());
        assert!(Patterns::build(1200, 15, |_| Some(1500)).is_none());
    }
    #[test]
    fn arithmetic_continuations_and_partial_fields() {
        let mut p = patterns();
        for (h, f) in [
            ("1 4 9 16 25 36 ", "49 64 81 100 "),
            ("0|0\n1|1\n2|4\n3|9\n4|16\n5|25\n", "6|36\n7|49\n"),
            ("3,9,27,81,243,729,", "2187,6561,"),
            ("1,1,2,3,5,8,13,", "21,34,55,"),
            ("1001,1002,1003,1004,100", "5,1006,1007,"),
            ("1234560-1234561-1234562-1234563-123456", "4-1234565-"),
        ] {
            let f = encode(&p, f);
            assert_eq!(
                p.draft(&encode(&p, h), f.len())
                    .unwrap_or_else(|| panic!("{h}"))
                    .0,
                f,
                "{h}"
            );
        }
        for h in [
            "1 4 9 16 25 ",
            "1,2,3,5,8,14,",
            "1,3,6,12,24,48,",
            "0001,0002,0003,0004,001",
        ] {
            assert!(p.draft(&encode(&p, h), 31).is_none(), "{h}");
        }
        p.poly = false;
        assert!(p.draft(&encode(&p, "1 4 9 16 25 36 "), 31).is_none());
    }
    #[test]
    fn bounded_tail_and_every_cut() {
        let p = patterns();
        let fields = (961..2108)
            .map(|i| format!("tr[{i}]={};\n", i * 7 + 43))
            .collect::<String>();
        let h = encode(&p, &fields);
        let mut hits = 0;
        for start in 100..h.len() - 64 {
            if let Some((ids, _)) = p.draft(&h[..start], 15) {
                // A cut through a multi-token field may decline. Every
                // candidate remains a hypothesis until target verification.
                hits += usize::from(ids == h[start..start + ids.len()]);
                assert!(ids.len() <= 15);
            }
        }
        assert!(hits > h.len() / 2);
        let mut a = vec![1178; 1_000_000];
        a.extend(encode(&p, "84 86 88 90 "));
        assert_eq!(p.draft(&a, 200).unwrap().0.len(), 63);
        assert!(p.draft(&[1175; 1024], 31).is_none());
    }
}
