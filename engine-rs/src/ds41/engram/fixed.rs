//! Exact fixed-divisor indexing for four-token, eight-head Engram tables.
//! The generic path covers all other shapes, divisor ranges and offsets.

use super::Hash;

const SHIFT: u32 = 23;
const DEN: u128 = 1 << (64 + SHIFT);

#[derive(Clone, Copy)]
struct Column {
    reciprocal: u64,
    divisor: i64,
    offset: i64,
}

impl Column {
    fn new(d: i64, offset: i64) -> Option<Self> {
        if d <= 1 << SHIFT || d >= 2 << SHIFT || offset < 0 || offset.checked_add(d).is_none() {
            return None;
        }
        Some(Self {
            reciprocal: DEN.div_ceil(d as u128) as u64,
            divisor: d,
            offset,
        })
    }

    // For 0 <= x < 2^63, multiplying by ceil(2^87/d) and dropping 87 bits
    // adds < 2^-24 before truncation. The distance to the next integer is
    // at least 1/d > 2^-24. The quotient is exact, including multiples.
    // For a negative input t use x = -1-t and r(t) = d-1-r(x). This also
    // handles i64::MIN, whose absolute value would violate the bound.
    #[inline(always)]
    fn index(self, x: u64, mask: i64) -> i64 {
        let q = (u128::from(x) * u128::from(self.reciprocal)) >> (64 + SHIFT);
        let r = x as i64 - q as i64 * self.divisor;
        self.offset + ((r ^ mask) + (self.divisor & mask))
    }
}

struct Layer {
    mul: [i64; 4],
    groups: [[Column; 8]; 3],
}

pub(super) struct Fixed {
    layers: Vec<Layer>,
    pub(super) check: bool,
}

impl Fixed {
    pub(super) fn new(h: &Hash, check: bool) -> Option<Self> {
        if h.max_ngram != 4 || h.n_heads != 8 {
            return None;
        }
        let mut layers = Vec::with_capacity(h.layer_ids.len());
        for l in 0..h.layer_ids.len() {
            let mul = h.multipliers.get(l)?.as_slice().try_into().ok()?;
            let mut groups = [[Column {
                reciprocal: 0,
                divisor: 0,
                offset: 0,
            }; 8]; 3];
            for (g, group) in groups.iter_mut().enumerate() {
                for (i, dst) in group.iter_mut().enumerate() {
                    *dst = Column::new(
                        *h.primes.get(l)?.get(g)?.get(i)?,
                        *h.offsets.get(l)?.get(g * 8 + i)?,
                    )?;
                }
            }
            layers.push(Layer { mul, groups });
        }
        Some(Self { layers, check })
    }

    pub(super) fn append(&self, tokens: [i64; 4], out: &mut [Vec<i64>]) {
        for (layer, dst) in self.layers.iter().zip(out) {
            let mut rolling = tokens[0].wrapping_mul(layer.mul[0]);
            let mut rows = [0_i64; 24];
            for (g, group) in layer.groups.iter().enumerate() {
                rolling ^= tokens[g + 1].wrapping_mul(layer.mul[g + 1]);
                let mask = rolling >> 63;
                let x = (rolling ^ mask) as u64;
                for (i, col) in group.iter().enumerate() {
                    rows[g * 8 + i] = col.index(x, mask);
                }
            }
            dst.extend_from_slice(&rows);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn index_matches_euclidean_remainder_including_negative_multiples() {
        for d in [0, -1, 1, 1 << SHIFT, 2 << SHIFT, i64::MAX] {
            assert!(Column::new(d, 0).is_none());
        }
        assert!(Column::new(16000057, i64::MAX).is_none());
        assert!(Column::new(16000057, -1).is_none());
        let mut seed = 17_i64;
        for d in [8388609, 16000057, 16000889, 16777215] {
            let col = Column::new(d, 340000000).unwrap();
            let check = |t: i64| {
                let mask = t >> 63;
                assert_eq!(
                    col.index((t ^ mask) as u64, mask),
                    340000000 + t.rem_euclid(d)
                );
            };
            check(i64::MIN);
            check(i64::MAX);
            for k in [i64::MIN / d, -12345, -1, 0, 1, 1001, i64::MAX / d] {
                for i in -2..=2 {
                    check((k * d).saturating_add(i));
                }
            }
            for _ in 0..100000 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                check(seed);
            }
        }
    }
}
