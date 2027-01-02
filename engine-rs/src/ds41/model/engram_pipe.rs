//! Overlap the tail of the first Engram gather with work on early SP
//! parts. Keep the model's projection, padding and activation shapes
//! unchanged. All state here belongs to exactly one encoder layer.
use super::{engram, engram_q_on, ERows, Engram, Model, SpPart, Tensor};
use std::{cell::OnceCell, sync::OnceLock, time::Instant};

#[derive(Clone, Copy)]
struct Mode {
    eighths: usize,
    check: bool,
    stats: bool,
}

fn mode() -> Mode {
    static M: OnceLock<Mode> = OnceLock::new();
    *M.get_or_init(|| {
        let v = std::env::var("DS41_ENGRAM_PIPE").unwrap_or_default();
        let check = v.starts_with("check");
        let e = v.strip_prefix("check").unwrap_or(&v);
        let eighths = match e {
            "3" => 3,
            "4" => 4,
            "5" => 5,
            "6" => 6,
            _ => 0,
        };
        Mode {
            eighths,
            check,
            stats: std::env::var("DS41_ENGRAM_STATS").as_deref() == Ok("1"),
        }
    })
}

// Return a cut in *local positions*, exactly between complete consumers.
// Neither partial projections nor padding rows can escape a part.
fn boundary(parts: &[SpPart], rows: usize, cols: usize, min: usize, e: usize) -> Option<usize> {
    if cols == 0 || e == 0 || parts.len() < 2 || rows % cols != 0 {
        return None;
    }
    let n = rows / cols;
    if n < 4096 || n > 32768 {
        return None;
    }
    let mut cut = None;
    let mut sum = 0usize;
    let mut best = usize::MAX;
    for &(_, _, len, _, nr) in parts {
        if nr < 0 || nr > len || nr > (n - sum) as i64 {
            return None;
        }
        sum += nr as usize;
        if sum == 0 || sum == n || sum.min(n - sum) * cols < min {
            continue;
        }
        let loss = (sum * 8).abs_diff(n * e);
        if loss < best {
            best = loss;
            cut = Some(sum);
        }
    }
    if sum == n {
        cut
    } else {
        None
    }
}

pub(super) fn cut(layer: usize, parts: &[SpPart], rows: usize, cols: usize) -> Option<usize> {
    if layer != 1 || mode().eighths == 0 || !engram_q_on() {
        return None;
    }
    boundary(parts, rows, cols, engram::io::min_rows(), mode().eighths)
}

struct Later<'a> {
    ids: &'a [i64],
    cols: usize,
    split: i64,
    all: i64,
    ready: OnceCell<ERows>,
}

pub(super) struct Input<'a> {
    head: ERows,
    later: Option<Later<'a>>,
}

impl<'a> Input<'a> {
    pub(super) fn load(
        m: &Model,
        layer: usize,
        hashes: &'a engram::spans::Rows,
        k: usize,
        parts: &[SpPart],
        cols: usize,
        n: i64,
    ) -> Self {
        if let engram::spans::Rows::Local(local) = hashes {
            let ids = local[k].as_slice();
            if let Some(a) = cut(layer, parts, ids.len(), cols) {
                assert_eq!(ids.len(), n as usize * cols);
                let t = Instant::now();
                let head = m.engram_rows_q(layer, &ids[..a * cols], a as i64);
                if mode().stats {
                    eprintln!(
                        "[ds41-engram-pipe] head {a}/{n} wait_us={}",
                        t.elapsed().as_micros()
                    );
                }
                let later = Later {
                    ids,
                    cols,
                    split: a as i64,
                    all: n,
                    ready: OnceCell::new(),
                };
                return Self {
                    head,
                    later: Some(later),
                };
            }
        }
        let rows = hashes.select(k, parts, cols);
        let start = (layer == 1 && mode().stats).then(Instant::now);
        let head = m.engram_rows_q(layer, &rows, n);
        if let Some(t) = start {
            eprintln!(
                "[ds41-engram-pipe] whole {n}/{n} wait_us={}",
                t.elapsed().as_micros()
            );
        }
        Self { head, later: None }
    }

    pub(super) fn project(
        &self,
        m: &Model,
        e: &Engram,
        offset: i64,
        nr: i64,
        padded: i64,
    ) -> Tensor {
        let Some(tail) = &self.later else {
            return m.sp_engram_kv(e, &self.head, offset, nr, padded);
        };
        if offset < tail.split {
            assert!(offset + nr <= tail.split);
            return m.sp_engram_kv(e, &self.head, offset, nr, padded);
        }
        let rest = tail.ready.get_or_init(|| {
            let t = Instant::now();
            let rest = m.engram_rows_q(
                1,
                &tail.ids[tail.split as usize * tail.cols..],
                tail.all - tail.split,
            );
            if mode().stats {
                eprintln!(
                    "[ds41-engram-pipe] tail {}/{} wait_us={}",
                    tail.all - tail.split,
                    tail.all,
                    t.elapsed().as_micros()
                );
            }
            if mode().check {
                let full = m.engram_rows_q(1, tail.ids, tail.all);
                match (&self.head, &rest, &full) {
                    (ERows::Q(h, hs), ERows::Q(r, rs), ERows::Q(q, s)) => {
                        for (a, b, c) in [(h, r, q), (hs, rs, s)] {
                            assert!(c.narrow(0, 0, tail.split).equal(a));
                            assert!(c.narrow(0, tail.split, tail.all - tail.split).equal(b));
                        }
                        eprintln!(
                            "[ds41-engram-pipe] verified {}/{} weights and scales",
                            tail.split, tail.all
                        );
                    }
                    _ => unreachable!("split Engram input requires quantized rows"),
                }
            }
            rest
        });
        m.sp_engram_kv(e, rest, offset - tail.split, nr, padded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_too_many_local_rows() {
        let parts = [(0, 4096, 2048, 0, 4096); 2];
        assert!(boundary(&parts, 8192 * 24, 24, 4096, 4).is_none());
    }

    #[test]
    fn split_stays_inside_full_parts_even_with_padding() {
        for world in [2, 3] {
            for rank in 0..world {
                for len in [0, 1, 2, 17, 2048, 4001, 4096, 8193] {
                    let mut v = Vec::new();
                    let mut n = 0;
                    for i in 0..9 {
                        let r = if i % 3 == 2 { len / 2 } else { len };
                        let l = (r + world - 1) / world;
                        let nr = (r - l * rank).clamp(0, l);
                        n += nr as usize;
                        v.push((0, r, l, l * rank, nr));
                        for e in 3..=6 {
                            let got = boundary(&v, n * 24, 24, 4096, e);
                            let cuts = (1..v.len())
                                .map(|j| v[..j].iter().map(|p| p.4 as usize).sum::<usize>())
                                .filter(|&k| {
                                    (4096..=32768).contains(&n) && k.min(n - k) * 24 >= 4096
                                })
                                .min_by_key(|k| (k * 8).abs_diff(e * n));
                            assert_eq!(got, cuts);
                        }
                        assert!(boundary(&v, n * 24 + 24, 24, 0, 4).is_none());
                        assert!(boundary(&v, n * 24, 24, 4096, 0).is_none());
                    }
                }
            }
        }
    }
}
