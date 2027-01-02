//! Only store distinct reads and let the existing coherent requantizer
//! follow a one-owner map. Preserve physical IO order, including scale
//! index misses. No new copy of an expanded table enters the hot path.
use super::{stamp, Index, Table, S, W};
use crate::ds41::engram::{buf, give, host};

fn profitable(sorted: &[u64]) -> bool {
    // Limit the upfront cost on near-random input. The sample only
    // decides which exact layout to use, never which rows to read.
    let pairs = sorted.windows(2).step_by(17);
    let n = pairs.len();
    n > 0 && pairs.filter(|w| w[0] >> 32 == w[1] >> 32).count() * 6 >= n
}

// The low words start as a permutation of the logical output positions.
// Compact in place. All later consumers use the rewritten low words as
// positions in one contiguous allocation of distinct rows.
fn compact(sorted: &mut Vec<u64>) -> Vec<u32> {
    let mut map = vec![0_u32; sorted.len()];
    let mut last = u64::MAX;
    let mut len = 0;
    for j in 0..sorted.len() {
        let tag = sorted[j];
        let r = tag >> 32;
        if r != last {
            last = r;
            sorted[len] = (r << 32) | len as u64;
            len += 1;
        }
        map[tag as u32 as usize] = (len - 1) as u32;
    }
    sorted.truncate(len);
    map
}

impl Index {
    pub(in crate::ds41::engram::io) fn mapped(
        &self,
        table: &Table,
        ids: &[i64],
        check: bool,
    ) -> Option<host::Rows> {
        if self.hot.is_some()
            || !self.overlap
            || !self.alive()
            || stamp(&table.file) != Some(self.original)
        {
            return None;
        }
        let mut tags = self.sorted(ids)?;
        let map = if check || profitable(&tags) {
            Some(compact(&mut tags))
        } else {
            None
        };
        let n = tags.len();
        let mut w = if map.is_some() {
            host::scratch(n * W)
        } else {
            buf(n * W)
        };
        let mut s = if map.is_some() {
            host::scratch(n * S)
        } else {
            buf(n * S)
        };
        let (missing, runs) = self.concurrent(&table.file, &tags, &mut w, &mut s)?;
        if !self.alive() || stamp(&table.file) != Some(self.original) {
            return None;
        }
        if std::env::var("DS41_ENGRAM_STATS").as_deref() == Ok("1") {
            eprintln!(
                "[ds41-engram] L{} indexed {} rows {missing} missing {runs} runs",
                self.src.layer,
                ids.len()
            );
            eprintln!(
                "[ds41-engram-map] L{} slots {n}/{}",
                self.src.layer,
                ids.len()
            );
        }
        let Some(map) = map else {
            return Some(host::Rows::Flat((w, s)));
        };
        if check {
            let (rw, rs) = table.gather(ids, W as i64);
            for (i, &p) in map.iter().enumerate() {
                let j = p as usize;
                assert!(
                    w[j * W..(j + 1) * W] == rw[i * W..(i + 1) * W],
                    "mapped weight at {i}"
                );
                assert!(
                    s[j * S..(j + 1) * S] == rs[i * S..(i + 1) * S],
                    "mapped scales at {i}"
                );
            }
            give(rw);
            give(rs);
            eprintln!(
                "[ds41-engram-map] L{} verified {n}/{} weights and scales",
                self.src.layer,
                ids.len()
            );
        }
        Some(host::Rows::Shards(vec![(w, s)], map))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_duplicates_only_duplicates_and_shuffled_sets() {
        for n in [0usize, 1, 2, 16, 127, 4096, 395424, 524288] {
            for unique in [1, 17, 65537, n.max(1)] {
                let r = |i: usize| (((i % unique) as u64 * 613 + 11) % 384006168) << 32;
                let mut tags: Vec<_> = (0..n).map(|i| r(i) | i as u64).collect();
                tags.sort_unstable();
                if n > 1 && unique == 1 {
                    assert!(profitable(&tags));
                }
                if unique >= n {
                    assert!(!profitable(&tags));
                }
                let map = compact(&mut tags);
                assert_eq!(tags.len(), n.min(unique));
                assert_eq!(map.len(), n);
                for (i, &p) in map.iter().enumerate() {
                    assert_eq!(tags[p as usize], r(i) | u64::from(p));
                }
            }
        }
    }
}
