//! Optional read-only derivative of one Engram table. One 4 KiB read
//! covers both pieces of any requested row. Unused bytes are zero. The
//! original safetensors file is authoritative for every fallback.
//!
//! Header word 0 identifies the format. All integers are little endian.
//! A data page stores 15 adjacent 256-byte rows and then 15 records of
//! 16 bytes each (eight scale bytes, absolute u32 row and CRC32C). Sixteen
//! bytes of padding end the page. The CRC covers file identity, row id,
//! weight and scale. This is an integrity check for trusted local files.
use std::fs::File;
use std::io;
use std::os::unix::fs::MetadataExt;

pub const PAGE: usize = 4096;
pub const ROWS: usize = 15;
pub const W: usize = 256;
pub const S: usize = 8;
pub const TRAILER: usize = 16;
pub const META: usize = W * ROWS;
const _: () = assert!(META + ROWS * TRAILER <= PAGE);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Source {
    pub layer: usize,
    pub n: usize,
    pub w0: usize,
    pub s0: usize,
}
pub fn filename(layer: usize) -> String {
    format!("engram-{layer}.ep15")
}

impl Source {
    pub fn bytes(self) -> u64 {
        (1 + self.n.div_ceil(ROWS) as u64) * PAGE as u64
    }

    pub fn header(self, f: &File) -> io::Result<[u8; PAGE]> {
        let m = f.metadata()?;
        let range = |base: usize, elem| {
            self.n
                .checked_mul(elem)
                .and_then(|size| base.checked_add(size))
                .is_some_and(|end| end as u64 <= m.len())
        };
        if self.n == 0 || self.n > u32::MAX as usize || !range(self.w0, W) || !range(self.s0, S) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid Engram table span",
            ));
        }
        let mut h = [0u8; PAGE];
        h[..8].copy_from_slice(b"DS41EP15");
        for (dst, v) in h[8..].chunks_exact_mut(8).zip([
            self.layer as u64,
            self.n as u64,
            self.w0 as u64,
            self.s0 as u64,
            m.dev(),
            m.ino(),
            m.len(),
            m.mtime() as u64,
            m.mtime_nsec() as u64,
            m.ctime() as u64,
            m.ctime_nsec() as u64,
        ]) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        Ok(h)
    }
}

#[inline]
fn soft(mut state: u32, b: &[u8]) -> u32 {
    for &x in b {
        state ^= x as u32;
        for _ in 0..8 {
            state = (state >> 1) ^ (0x82f63b78u32 & 0u32.wrapping_sub(state & 1));
        }
    }
    state
}
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn fast(mut state: u32, w: &[u8], s: &[u8]) -> u32 {
    use std::arch::aarch64::__crc32cd;
    for p in w.chunks_exact(8) {
        state = __crc32cd(state, u64::from_le_bytes(p.try_into().unwrap()));
    }
    __crc32cd(state, u64::from_le_bytes(s.try_into().unwrap()))
}
#[derive(Clone, Copy)]
pub struct Check {
    seed: u32,
    #[cfg(target_arch = "aarch64")]
    fast: bool,
}
impl Check {
    pub fn new(header: &[u8; PAGE]) -> Self {
        Self {
            seed: soft(!0, header),
            #[cfg(target_arch = "aarch64")]
            fast: std::arch::is_aarch64_feature_detected!("crc"),
        }
    }

    /// Check a page's payload together with its logical position.
    pub fn page_crc(self, num: u32, data: &[u8]) -> u32 {
        assert_eq!(data.len(), PAGE - 8);
        let init = soft(self.seed, &num.to_le_bytes());
        #[cfg(target_arch = "aarch64")]
        if self.fast {
            let n = data.len() - S;
            // SAFETY: the feature was detected in Check::new. Both slices
            // have lengths divisible by eight. Loads are by value.
            return !unsafe { fast(init, &data[..n], &data[n..]) };
        }
        !soft(init, data)
    }

    #[inline]
    fn checksum(self, row: u32, w: &[u8], s: &[u8]) -> u32 {
        debug_assert_eq!(w.len(), W);
        debug_assert_eq!(s.len(), S);
        let init = soft(self.seed, &row.to_le_bytes());
        #[cfg(target_arch = "aarch64")]
        if self.fast {
            // SAFETY: selected by runtime CRC32C support. Chunks are
            // 8 bytes wide and copied by value even on unaligned inputs.
            return !unsafe { fast(init, w, s) };
        }
        !soft(soft(init, w), s)
    }

    #[inline]
    pub fn trailer(self, row: u32, w: &[u8], s: &[u8]) -> [u8; TRAILER] {
        let mut v = [0u8; TRAILER];
        v[..8].copy_from_slice(s);
        v[8..12].copy_from_slice(&row.to_le_bytes());
        v[12..].copy_from_slice(&self.checksum(row, w, s).to_le_bytes());
        v
    }

    #[inline]
    pub fn valid(self, row: u32, w: &[u8], meta: &[u8]) -> bool {
        w.len() == W
            && meta.len() == TRAILER
            && meta[8..12] == row.to_le_bytes()
            && meta[12..] == self.checksum(row, w, &meta[..8]).to_le_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn crc32c_rows_offsets_and_versions() {
        assert_eq!(!soft(!0, b"123456789"), 0xe3069283);
        let mut header = [0u8; PAGE];
        let check = Check::new(&header);
        let mut w = [177u8; W];
        let mut s = [100u8; S];
        for row in [0u32, 1, 14, 15, 16, 255, 256, 384_006_167, u32::MAX] {
            w[1] = row as u8;
            s[3] = row.wrapping_sub(1) as u8;
            let mut m = check.trailer(row, &w, &s);
            assert!(check.valid(row, &w, &m));
            assert!(!check.valid(row.wrapping_add(1), &w, &m));
            let expected = !soft(soft(soft(check.seed, &row.to_le_bytes()), &w), &s);
            assert_eq!(m[12..], expected.to_le_bytes());
            header[9] = 1;
            assert!(!Check::new(&header).valid(row, &w, &m));
            w[255] ^= 1;
            assert!(!check.valid(row, &w, &m));
            w[255] ^= 1;
            for index in [0, 7, 8, 12, 15] {
                m[index] ^= 1;
                assert!(!check.valid(row, &w, &m));
                m[index] ^= 1;
            }
        }
    }
}
