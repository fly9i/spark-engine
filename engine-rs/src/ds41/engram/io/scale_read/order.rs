// High 32 bits hold the row ID. Destination indices in the low word
// are strictly increasing at both producers, so stable row passes recover
// the exact lexicographic order including duplicates.
fn offsets<const N: usize>(counts: &mut [u32; N]) {
    let mut x = 0_u32;
    for v in counts.iter_mut() {
        let n = *v;
        *v = x;
        x += n;
    }
}
#[inline(always)]
fn distribute<const SHIFT: usize, const N: usize>(
    a: &[u64],
    b: &mut [u64],
    buckets: &mut [u32; N],
) {
    offsets(buckets);
    for &key in a {
        let dst = &mut buckets[((key >> SHIFT) as usize) & (N - 1)];
        b[*dst as usize] = key;
        *dst += 1;
    }
}
fn radix3<
    const K: usize,
    const N: usize,
    const L: usize,
    const H: usize,
    const Y: usize,
    const Z: usize,
>(
    a: &mut Vec<u64>,
    b: &mut Vec<u64>,
) {
    let mut x = [0_u32; N];
    let mut y = [0_u32; N];
    let mut z = [0_u32; H];
    for &v in a.iter() {
        let r = (v >> 32) as usize;
        x[r & (N - 1)] += 1;
        y[(r >> K) & (N - 1)] += 1;
        z[(r >> L) & (H - 1)] += 1;
    }
    distribute::<32, N>(a, b, &mut x);
    distribute::<Y, N>(b, a, &mut y);
    distribute::<Z, H>(a, b, &mut z);
    std::mem::swap(a, b);
}

const MIN: usize = 4096;
const MAX: usize = 524288;
const LIMIT: usize = 1 << 29;
pub(super) fn sort(a: &mut Vec<u64>, n: usize) {
    static USE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    if !(MIN..=MAX).contains(&a.len()) || n > LIMIT {
        a.sort_unstable();
        return;
    }
    let mode = *USE.get_or_init(|| match std::env::var("DS41_ENGRAM_RADIX").as_deref() {
        Ok("1") => 1,
        Ok("check") => 2,
        _ => 0,
    });
    if mode == 0 {
        a.sort_unstable();
        return;
    }
    if mode == 1 && a.windows(2).all(|t| t[0] <= t[1]) {
        return;
    }
    let orig = (mode == 2).then(|| a.clone());
    let mut b = vec![0u64; a.len()];
    // Bound the final random scatter. On GB10 larger batches benefit
    // from keeping just 512 destinations live during the first two passes.
    if a.len() < 65536 {
        radix3::<10, 1024, 20, 512, 42, 52>(a, &mut b);
    } else {
        radix3::<9, 512, 18, 2048, 41, 50>(a, &mut b);
    }
    if let Some(mut expected) = orig {
        expected.sort_unstable();
        assert!(a == &expected, "Engram tag order differs");
        static NOTE: std::sync::Once = std::sync::Once::new();
        NOTE.call_once(|| eprintln!("[ds41-engram] verified stable row order"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tags_match_full_key_order() {
        for n in [0, 1, MIN - 1, MIN, MIN + 1, 65535, 65536, MAX, MAX + 1] {
            for scenario in 0..5 {
                let cap = if scenario == 4 {
                    u32::MAX as usize
                } else {
                    LIMIT
                };
                let mut x = 47_u64;
                let mut a = (0..n)
                    .map(|i| {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let row = match scenario {
                            0 => cap - 1,
                            1 => ((x >> 32) as usize) % 32768,
                            2 => cap - 1 - i,
                            _ => ((x >> 32) as usize) % cap,
                        };
                        ((row as u64) << 32) | (u32::MAX as usize - (n - i) * 5) as u64
                    })
                    .collect::<Vec<_>>();
                let mut expected = a.clone();
                expected.sort_unstable();
                sort(&mut a, cap);
                assert!(a == expected);
            }
        }
    }
}
