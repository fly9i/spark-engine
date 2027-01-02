//! Compute the table rows owned by this SP rank once per prefill piece.
//! The halo is in the original sequence, not the preceding local slice.
//! Reuse is keyed by exact token, left context and ownership comparisons.
use super::super::model::SpPart;
use super::Hash;
use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS41_ENGRAM_SPANS").as_deref() == Ok("1")) && super::io::explicit()
}

pub(crate) fn supported(hs: &Hash, enc: usize, len: usize, parts: &[SpPart]) -> bool {
    enabled()
        && len >= 256
        && hs.max_ngram() == 4
        && hs.layer_ids.iter().all(|&l| l < enc)
        && local_len(parts) * hs.cols() >= super::io::min_rows()
}
fn local_len(parts: &[SpPart]) -> usize {
    parts.iter().map(|p| p.4 as usize).sum()
}
pub(crate) type Local = Vec<Arc<Vec<i64>>>;
pub(crate) enum Rows {
    Full(Vec<Vec<i64>>),
    Local(Local),
}
impl Rows {
    pub(crate) fn full(&self) -> &[Vec<i64>] {
        match self {
            Self::Full(r) => r,
            Self::Local(_) => unreachable!("SP rows used outside SP"),
        }
    }
    pub(crate) fn select<'a>(&'a self, k: usize, parts: &[SpPart], cols: usize) -> Cow<'a, [i64]> {
        match self {
            Self::Full(r) => Cow::Owned(super::super::model::Model::sp_local_rows(parts, &r[k], cols)),
            Self::Local(r) => {
                assert_eq!(r[k].len(), local_len(parts) * cols);
                Cow::Borrowed(r[k].as_slice())
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct Plans(std::collections::VecDeque<Plan>);

pub(crate) struct Plan {
    before: Vec<i64>,
    ids: Vec<i64>,
    parts: Vec<SpPart>,
    hist: Vec<i64>,
    pub(crate) rows: Local,
}
fn tail(s: &[i64]) -> &[i64] {
    &s[s.len().saturating_sub(3)..]
}
impl Plan {
    pub(crate) fn build(hs: &Hash, before: &[i64], ids: &[i64], parts: &[SpPart]) -> Self {
        let before = tail(before);
        let mut hist = Vec::with_capacity(before.len() + ids.len());
        hist.extend_from_slice(before);
        hist.extend(ids.iter().map(|&id| hs.compress(id)));
        let n = local_len(parts) * hs.cols();
        let mut rows: Vec<_> = (0..hs.layer_ids.len()).map(|_| Vec::with_capacity(n)).collect();
        for &(a, len, _, lo, nr) in parts {
            if nr == 0 {
                continue;
            }
            assert!(a >= 0 && lo >= 0 && nr > 0 && lo + nr <= len && (a + len) as usize <= ids.len());
            let start = before.len() + (a + lo) as usize;
            for i in start..start + nr as usize {
                hs.at_into(&hist[(i + 1).saturating_sub(4)..=i], &mut rows);
            }
        }
        Self {
            before: before.to_vec(),
            ids: ids.to_vec(),
            parts: parts.to_vec(),
            hist,
            rows: rows.into_iter().map(Arc::new).collect(),
        }
    }
    fn retained_bytes(&self) -> usize {
        use std::mem::size_of;
        let words = self.ids.capacity() + self.before.capacity() + self.hist.capacity();
        let vector_header = size_of::<Vec<i64>>() + 2 * size_of::<usize>();
        words * size_of::<i64>()
            + self.parts.capacity() * size_of::<SpPart>()
            + self.rows.capacity() * size_of::<Arc<Vec<i64>>>()
            + self
                .rows
                .iter()
                .map(|r| r.capacity() * size_of::<i64>() + vector_header)
                .sum::<usize>()
    }

    fn matches(&self, before: &[i64], ids: &[i64], parts: &[SpPart]) -> bool {
        self.parts == parts && self.before == tail(before) && self.ids == ids
    }
    pub(crate) fn commit(self, hist: &mut Vec<i64>) -> Local {
        assert_eq!(self.before, tail(hist));
        hist.extend_from_slice(&self.hist[self.before.len()..]);
        self.rows
    }
}
impl Plans {
    pub(crate) fn remember(&mut self, p: Plan) {
        // Two pieces per model. This bounds retained CPU memory even after cancellation.
        if p.retained_bytes() > 16 * 1024 * 1024 {
            return;
        }
        if self.0.len() >= 2 {
            self.0.pop_front();
        }
        self.0.push_back(p)
    }
    pub(crate) fn take(&mut self, before: &[i64], ids: &[i64], parts: &[SpPart]) -> Option<Plan> {
        let i = self.0.iter().position(|p| p.matches(before, ids, parts))?;
        self.0.remove(i)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn table() -> Hash {
        Hash {
            fixed: None,
            layer_ids: vec![1, 14],
            max_ngram: 4,
            n_heads: 2,
            pad: 123,
            primes: vec![vec![vec![101, 103], vec![107, 109], vec![113, 127]]; 2],
            offsets: vec![vec![0, 101, 204, 311, 420, 533]; 2],
            multipliers: vec![vec![i64::MAX, 13, 5, 17], vec![11, 89, 3, i64::MAX]],
            token_map: (0..60).map(|i| i % 53).collect(),
            head_dim: 256,
        }
    }
    #[test]
    fn owned_rows_equal_full_then_slice() {
        let h = table();
        for before in [vec![], vec![11], vec![23, 25], vec![2, 5, 7], vec![1, 2, -1, 3]] {
            for n in [1, 5, 15, 255, 256, 257, 1025] {
                let ids: Vec<_> = (0..n)
                    .map(|x| if x % 13 == 0 { -42 } else { x * 31 % 62 })
                    .collect();
                let mut hist = before.clone();
                let mut all = vec![vec![], vec![]];
                for &id in &ids {
                    hist.push(h.compress(id));
                    h.at_into(&hist, &mut all)
                }
                for w in [2, 3] {
                    for rank in 0..w {
                        let parts: Vec<_> = [(0, n / 4), (n / 4, n / 2 - n / 4), (n / 2, n - n / 2)]
                            .into_iter()
                            .map(|(a, len)| {
                                let l = (len + w - 1) / w;
                                let lo = rank * l;
                                (a, len, l, lo, (len - lo).clamp(0, l))
                            })
                            .collect();
                        let mut got = before.clone();
                        let rows = Plan::build(&h, &got, &ids, &parts).commit(&mut got);
                        assert_eq!(hist, got);
                        for (k, full) in all.iter().enumerate() {
                            let expect: Vec<i64> = parts
                                .iter()
                                .flat_map(|&(a, _, _, lo, nr)| {
                                    (a + lo..a + lo + nr).flat_map(|i| {
                                        let start = i as usize * h.cols();
                                        full[start..start + h.cols()].iter().copied()
                                    })
                                })
                                .collect();
                            assert_eq!(rows[k].as_slice(), expect);
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn plans_cross_capacity_boundary_without_losing_the_survivor() {
        use std::time::{Duration, Instant};
        let h = table();
        let parts = [(0, 256, 128, 0, 128)];
        let mut cache = Plans::default();
        let ids = vec![11; 256];
        let mut slow = Duration::ZERO;
        let mut saved = None;
        let mut queue_cap = 0;
        for step in 0..504i64 {
            let new = Plan::build(&h, &[step], &ids, &parts);
            let ptr = new.rows[0].clone();
            let start = Instant::now();
            cache.remember(new);
            if step > 0 {
                assert_eq!(cache.0.len(), 2);
                if step == 1 {
                    queue_cap = cache.0.capacity();
                }
                assert_eq!(cache.0.capacity(), queue_cap);
                assert!(cache.take(&[step - 2], &ids, &parts).is_none());
                assert!(Arc::ptr_eq(&cache.0[0].rows[0], saved.as_ref().unwrap()));
            }
            assert!(cache.0.iter().map(Plan::retained_bytes).sum::<usize>() <= 32 << 20);
            slow = slow.max(start.elapsed());
            saved = Some(ptr);
        }
        assert!(slow < Duration::from_millis(25), "{slow:?}");
        let mut excess = Plan::build(&h, &[999], &ids, &parts);
        excess.ids.reserve_exact(2 << 20);
        cache.remember(excess);
        assert!(cache.take(&[999], &ids, &parts).is_none());
        let p = cache.take(&[503], &ids, &parts).unwrap();
        assert!(Arc::ptr_eq(&p.rows[0], &saved.unwrap()));
        assert!(cache.take(&[502], &ids, &parts).is_some());
        assert!(cache.0.is_empty());
    }

    #[test]
    fn exact_request_ownership_and_eviction() {
        let h = table();
        let ids = vec![31; 512];
        let p = [(0, 512, 256, 256, 256)];
        let mut plans = Plans::default();
        plans.remember(Plan::build(&h, &[1, 2, 3], &ids, &p));
        assert!(plans.take(&[1, 2, 4], &ids, &p).is_none());
        assert!(plans.take(&[2, 3], &ids, &p).is_none());
        let mut changed = ids.clone();
        changed[0] = 12;
        assert!(plans.take(&[1, 2, 3], &changed, &p).is_none());
        assert!(plans.take(&[1, 2, 3], &ids, &[(0, 512, 256, 0, 256)]).is_none());
        let a = plans.take(&[9, 1, 2, 3], &ids, &p).unwrap();
        let mut hist = vec![9, 1, 2, 3];
        let _ = a.commit(&mut hist);
        assert_eq!(hist.len(), 516);
        for i in 1..=3 {
            plans.remember(Plan::build(&h, &[i], &ids, &p));
        }
        assert!(plans.take(&[1], &ids, &p).is_none());
        assert!(plans.take(&[3], &ids, &p).is_some());
        assert!(plans.take(&[3], &ids, &p).is_none());
        assert!(plans.take(&[2], &ids, &p).is_some());
    }
}
