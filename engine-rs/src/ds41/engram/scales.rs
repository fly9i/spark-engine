//! A reclaimable side index for the eight original E8M0 exponents.
//! A page covers 3072 rows. Each 64-row group has a byte per row,
//! a bitmap of exceptional rows and its prefix count. A second byte
//! indicates which lanes use the outer pair of exponents. Eight raw
//! scales per page cover unusual rows. Anything else is a precise miss:
//! the caller adds the original 8-byte item to the same IO plan.
use super::pages::{Check, Source, PAGE, S};
use std::fs::File;

pub const COUNT: usize = 3072;
const GROUP: usize = 64;
const GROUP_BYTES: usize = GROUP + 8 + 2;
const EXTRA: usize = COUNT / GROUP * GROUP_BYTES;
const RAW: usize = 8;
const RAW_BASE: usize = PAGE - 8 - S * RAW;
const LIMIT: usize = RAW_BASE - EXTRA;
const ONES: u64 = 0x0101_0101_0101_0101;
const _: () = assert!(S == 8 && COUNT % GROUP == 0 && LIMIT == 472);

pub fn name(l: usize) -> String {
    format!("engram-{l}.es8")
}
pub fn bytes(n: usize) -> u64 {
    (1 + n.div_ceil(COUNT) as u64) * PAGE as u64
}
pub fn header(src: Source, input: &File) -> std::io::Result<[u8; PAGE]> {
    let mut h = src.header(input)?;
    h[..8].copy_from_slice(b"DS41ES08");
    Ok(h)
}

// The first third of some tables is much denser in secondary
// exponents. A page can interleave three distant blocks of 1024
// consecutive rows. This balances the number of exceptions without
// changing a byte of the per-row representation or the file size.
pub const STRIPE: usize = 1024;
const _: () = assert!(3 * STRIPE == COUNT);
pub const STRIPED: &[u8; 8] = b"DS41ES09";
pub fn mapped_header(src: Source, input: &File, striped: bool) -> std::io::Result<[u8; PAGE]> {
    let mut h = header(src, input)?;
    if striped {
        h[..8].copy_from_slice(STRIPED);
    }
    Ok(h)
}
#[inline]
pub fn address(page_count: usize, row: usize) -> (usize, usize) {
    if page_count == 0 {
        return (row / COUNT, row % COUNT);
    }
    let block = row / STRIPE;
    let part = usize::from(block >= page_count) + usize::from(block >= 2 * page_count);
    (block - part * page_count, part * STRIPE + row % STRIPE)
}

const fn spread() -> [u64; 256] {
    let mut lut = [0u64; 256];
    let mut i = 0;
    while i < 256 {
        let mut j = 0;
        while j < S {
            lut[i] |= (((i >> j) & 1) as u64) << (8 * j);
            j += 1
        }
        i += 1
    }
    lut
}
const LANES: [u64; 256] = spread();
#[inline]
fn expand(base: u8, extra: u8) -> u64 {
    // Parity selects 119 or 120. Exceptional lanes select 121 or 118
    // respectively. All intermediate values lie in one unsigned byte.
    let p = LANES[base as usize];
    let e = LANES[extra as usize];
    120 * ONES - p + (p & e) * 4 - e * 2
}

#[inline]
pub fn get(page: &[u8], i: usize) -> Option<[u8; S]> {
    debug_assert!(page.len() == PAGE && i < COUNT);
    let start = (i / GROUP) * GROUP_BYTES;
    let lane = i % GROUP;
    let base = page[start + lane];
    let meta = &page[start + GROUP..start + GROUP_BYTES];
    let bits = u64::from_le_bytes(meta[..8].try_into().unwrap());
    let flag = 1u64 << lane;
    if bits & flag == 0 {
        return Some((120 * ONES - LANES[base as usize]).to_le_bytes());
    }
    let slot = u16::from_le_bytes(meta[8..].try_into().unwrap()) as usize
        + (bits & (flag - 1)).count_ones() as usize;
    if slot >= LIMIT {
        return None;
    }
    let extra = page[EXTRA + slot];
    if extra == 0 {
        let raw = base as usize;
        if raw >= RAW {
            return None;
        }
        let j = RAW_BASE + raw * S;
        return Some(page[j..j + S].try_into().unwrap());
    }
    Some(expand(base, extra).to_le_bytes())
}

pub fn valid(check: Check, num: u32, page: &[u8]) -> bool {
    page.len() == PAGE
        && page[PAGE - 8..PAGE - 4] == num.to_le_bytes()
        && page[PAGE - 4..] == check.page_crc(num, &page[..PAGE - 8]).to_le_bytes()
}

#[allow(dead_code)]
fn parity(x: u64) -> u8 {
    ((x & ONES).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8
}

/// Returns the number of rows which must use the original scale item.
#[allow(dead_code)]
pub fn encode(check: Check, num: u32, src: &[u8], page: &mut [u8]) -> usize {
    assert!(src.len() <= COUNT * S && src.len() % S == 0 && page.len() == PAGE);
    page.fill(0);
    let mut ne = 0;
    let mut nr = 0;
    let mut missing = 0;
    for (group, rows) in src.chunks(GROUP * S).enumerate() {
        let base = group * GROUP_BYTES;
        let mut bits = 0u64;
        let before = ne as u16;
        for (lane, row) in rows.chunks_exact(S).enumerate() {
            let x = u64::from_le_bytes(row.try_into().unwrap());
            let b = parity(x);
            page[base + lane] = b;
            let common = expand(b, 0);
            if x == common {
                continue;
            }
            bits |= 1u64 << lane;
            if ne < LIMIT {
                let outer = parity((x ^ common) >> 1);
                if outer != 0 && x == expand(b, outer) {
                    page[EXTRA + ne] = outer
                } else if nr < RAW {
                    page[base + lane] = nr as u8;
                    let j = RAW_BASE + nr * S;
                    page[j..j + S].copy_from_slice(row);
                    nr += 1;
                } else {
                    page[base + lane] = u8::MAX;
                    missing += 1;
                }
            } else {
                missing += 1
            }
            ne += 1;
        }
        let pos = base + GROUP;
        page[pos..pos + 8].copy_from_slice(&bits.to_le_bytes());
        page[pos + 8..pos + 10].copy_from_slice(&before.to_le_bytes());
    }
    let checksum = check.page_crc(num, &page[..PAGE - 8]);
    page[PAGE - 8..PAGE - 4].copy_from_slice(&num.to_le_bytes());
    page[PAGE - 4..].copy_from_slice(&checksum.to_le_bytes());
    missing
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check() -> Check {
        Check::new(&[0; PAGE])
    }
    #[test]
    fn balanced_pages_are_invertible_with_ragged_tails() {
        for n in [
            1,
            63,
            64,
            1023,
            1024,
            1025,
            3071,
            3072,
            3073,
            4095,
            6143,
            6144,
            6145,
            73729,
            COUNT * 513 + 13,
        ] {
            let pages = n.div_ceil(COUNT);
            for j in 0..n {
                assert_eq!(address(0, j), (j / COUNT, j % COUNT));
                let (p, r) = address(pages, j);
                assert!(p < pages && r < COUNT);
                assert_eq!(((r / STRIPE) * pages + p) * STRIPE + r % STRIPE, j);
            }
        }
        for n in [384_006_168usize, 384_016_682] {
            let pages = n.div_ceil(COUNT);
            for j in [
                0,
                pages * STRIPE - 1,
                pages * STRIPE,
                2 * pages * STRIPE - 1,
                2 * pages * STRIPE,
                n - 1,
            ] {
                let (p, r) = address(pages, j);
                assert_eq!(((r / STRIPE) * pages + p) * STRIPE + r % STRIPE, j);
            }
        }
    }
    #[test]
    fn dense_head_and_sparse_tail_share_space() {
        let c = check();
        let mut out = [0; PAGE];
        let mut raw = vec![119; 3 * COUNT * S];
        for i in 0..COUNT {
            if i % 4 == 0 {
                raw[i * S + 1] = 121;
            }
        }
        assert_eq!(encode(c, 0, &raw[..COUNT * S], &mut out), 768 - LIMIT);
        for num in 0..3 {
            let mut rows = Vec::new();
            for part in 0..3 {
                let at = (part * 3 + num) * STRIPE * S;
                rows.extend_from_slice(&raw[at..at + STRIPE * S]);
            }
            assert_eq!(encode(c, num as u32, &rows, &mut out), 0);
            for j in 0..COUNT {
                let orig = ((j / STRIPE) * 3 + num) * STRIPE + j % STRIPE;
                let (p, r) = address(3, orig);
                assert!(p == num && r == j);
                assert_eq!(get(&out, r).unwrap(), raw[orig * S..orig * S + S]);
            }
        }
    }
    #[test]
    fn all_pairs() {
        for x in 0..65536usize {
            let a = x as u8;
            let b = (x >> 8) as u8;
            let t = expand(a, b);
            assert_eq!(parity(t), a);
            assert_eq!(parity((t ^ expand(a, 0)) >> 1), b);
            for (j, c) in t.to_le_bytes().iter().enumerate() {
                assert_eq!(
                    *c,
                    [120, 119, 118, 121][((a >> j) & 1 | ((b >> j) & 1) << 1) as usize]
                );
            }
        }
    }
    #[test]
    fn all_bytes_and_lanes() {
        let mut p = [0; PAGE];
        let c = check();
        for lane in 0..S {
            for base in (0..256).step_by(RAW) {
                let mut s = [119; S * RAW];
                for i in 0..RAW {
                    s[i * S + lane] = (base + i) as u8
                }
                assert_eq!(encode(c, 561, &s, &mut p), 0);
                for i in 0..RAW {
                    assert_eq!(get(&p, i).unwrap(), s[i * S..i * S + S])
                }
            }
        }
    }
    #[test]
    fn corruption_dense_and_short_pages() {
        let c = check();
        let mut p = [0; PAGE];
        for len in [0, 1, 63, 64, 65, COUNT - 1, COUNT] {
            for mode in [0, 1, 2, 3] {
                let s: Vec<_> = (0..len * S)
                    .map(|i| match mode {
                        0 => 119 + (i % 2) as u8,
                        1 => 118 + (i % 4) as u8,
                        2 => (i.wrapping_mul(9831)) as u8,
                        _ => {
                            if i % 163 == 2 {
                                117
                            } else if i % 53 == 0 {
                                121
                            } else {
                                119
                            }
                        }
                    })
                    .collect();
                let miss = encode(c, 41, &s, &mut p);
                assert!(valid(c, 41, &p));
                assert!(!valid(c, 42, &p));
                let mut count = 0;
                for i in 0..len {
                    match get(&p, i) {
                        Some(x) => assert_eq!(x, s[i * S..i * S + S]),
                        None => count += 1,
                    }
                }
                assert_eq!(count, miss);
                if mode == 2 {
                    assert_eq!(count, len.saturating_sub(RAW))
                }
                if mode == 1 {
                    assert_eq!(count, len.saturating_sub(LIMIT))
                }
                for i in [0, GROUP, GROUP + 8, EXTRA, RAW_BASE, PAGE - 8, PAGE - 1] {
                    p[i] ^= 0x80;
                    assert!(!valid(c, 41, &p));
                    p[i] ^= 0x80;
                }
            }
        }
    }
}
