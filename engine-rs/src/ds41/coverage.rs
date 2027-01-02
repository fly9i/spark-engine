//! Read-only TP2 warm-start tilt, before the first expert is fetched.
//! One vote per (request, layer, expert). A long repetitive request cannot
//! acquire hundreds of times the influence of an unrelated short request.
use std::path::Path;

const KEYS: usize = 40 * 384;
const MAGIC: &[u8; 8] = b"DS41CV01";
pub(super) fn requested() -> bool {
    std::env::var_os("DS41_EXPERT_COVERAGE").is_some_and(|s| !s.is_empty())
}
fn valid(bytes: &[u8]) -> Option<&[u8]> {
    if bytes.len() != KEYS + 9 || &bytes[..8] != MAGIC {
        return None;
    }
    let rows = bytes[8];
    let cov = &bytes[9..];
    (rows != 0 && cov.iter().all(|&x| x <= rows) && cov.iter().any(|&x| x != 0)).then_some(cov)
}

fn read(path: &Path) -> Option<Vec<u8>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let meta = f.metadata().ok()?;
    if !meta.is_file() || meta.len() != (9 + KEYS) as u64 {
        return None;
    }
    let mut raw = vec![0; 9 + KEYS];
    f.read_exact(&mut raw).ok()?;
    valid(&raw)?;
    Some(raw)
}

// 90% normalized coverage, 10% old counts; cap before normalizing to
// preserve the count scale seen by the admission and prefetch policies.
// Use integers for both normalizations. With 15360 u32 hits and u8 votes,
// the largest product is below 2^112. Round exact halves to the even count.
fn blend(hits: &mut [u32], cov: &[u8]) -> bool {
    if hits.len() != cov.len() || hits.len() > KEYS {
        return false;
    }
    let old_sum = hits.iter().map(|&x| u128::from(x)).sum::<u128>();
    let n = cov.iter().map(|&x| u128::from(x)).sum::<u128>();
    if old_sum == 0 || n == 0 {
        return false;
    }
    let weight = |x: u32, c: u8| {
        let x = u128::from(x);
        (n * x + 9 * u128::from(c) * old_sum).min(10 * n * (2 * x + 512))
    };
    let den = hits.iter().zip(cov).map(|(&x, &c)| weight(x, c)).sum::<u128>();
    for (h, &c) in hits.iter_mut().zip(cov) {
        let a = weight(*h, c) * old_sum;
        let q = a / den;
        let r = (a % den) * 2;
        *h = (q + u128::from(r > den || (r == den && q & 1 != 0))).min(u32::MAX as u128) as u32;
    }
    true
}

// Both participants call this only after the same request bit has been
// observed in the existing hot-list agreement. Compare the entire record
// and both halves of each original count. All terms fit in f32 exactly.
// For *two* peers, either both see sum == 2*mine, or both reject it.
pub(super) fn apply(hits: &mut [u32], allowed: bool, dev: crate::rtorch::Device) -> bool {
    use crate::rtorch::Tensor;
    let data = std::env::var_os("DS41_EXPERT_COVERAGE").and_then(|p| read(Path::new(&p)));
    let mut own = vec![0f32; 2 + 3 * KEYS];
    if let Some(raw) = &data {
        own[0] = f32::from(allowed && hits.len() == KEYS);
        own[1] = f32::from(raw[8]);
        for ((t, &v), &h) in own[2..].chunks_exact_mut(3).zip(&raw[9..]).zip(hits.iter()) {
            t[0] = f32::from(v);
            t[1] = (h & 65535) as f32;
            t[2] = (h >> 16) as f32;
        }
    }
    let wire = Tensor::from_slice(&own).to_device(dev);
    crate::tp::allreduce(&wire);
    let all: Vec<f32> = Vec::try_from(wire.to_device(crate::rtorch::Device::Cpu)).unwrap();
    if !identical(&own, &all) {
        return false;
    }
    blend(hits, &data.unwrap()[9..])
}

fn identical(own: &[f32], all: &[f32]) -> bool {
    own.len() == all.len() && own.first() == Some(&1.) && own.iter().zip(all).all(|(&a, &b)| 2. * a == b)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_bad_records() {
        let mut a = [0; KEYS + 9];
        a[..8].copy_from_slice(MAGIC);
        a[8] = 20;
        assert!(valid(&a).is_none());
        a[9] = 20;
        assert_eq!(valid(&a).unwrap()[0], 20);
        assert!(valid(&a[1..]).is_none());
        assert!(valid(&a[..12]).is_none());
        a[14] = 21;
        assert!(valid(&a).is_none());
        a[14] = 17;
        a[2] ^= 1;
        assert!(valid(&a).is_none());
        assert!(read(Path::new("/nonexistent/ds41-no-coverage")).is_none());
    }
    #[test]
    fn require_identical_votes_and_hits() {
        let a = [1., 20., 7., 65535., 0.];
        let mut b = a;
        for i in 0..5 {
            let c = a.iter().zip(b).map(|(x, y)| *x + y).collect::<Vec<_>>();
            assert!(identical(&a, &c));
            b[i] += 1.;
            let c = a.iter().zip(b).map(|(x, y)| *x + y).collect::<Vec<_>>();
            assert!(!identical(&a, &c) && !identical(&b, &c));
            b[i] -= 1.;
        }
        assert!(!identical(&[0.], &[0.]));
    }
    #[test]
    fn bounded_and_normalized() {
        let mut a = [1000, 2000, 3000];
        assert!(!blend(&mut a, &[0; 3]));
        assert!(blend(&mut a, &[1, 1, 1]));
        assert_eq!(a, [1900, 2000, 2100]);
        assert!(!blend(&mut a, &[1; 2]));
        let mut b = [u32::MAX; KEYS];
        assert!(blend(&mut b, &[255; KEYS]));
        assert!(b.iter().all(|&x| x == u32::MAX));
        let mut h = [1, 10000, 30000];
        assert!(blend(&mut h, &[20, 1, 1]));
        assert!(h[0] < 3000);
        assert!(h.iter().sum::<u32>().abs_diff(40001) <= 1);
    }
}