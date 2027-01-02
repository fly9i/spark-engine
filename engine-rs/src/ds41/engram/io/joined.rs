//! Joined-page read path for the explicit direct IO backend only.
//! Nothing here writes the derivative or changes the checkpoint mapping.
use super::super::pages::{self, Check, Source, META, PAGE, ROWS, S, TRAILER, W};
use super::{Buf, Checkpoint, ItemC, RunC, RUN};
use rayon::prelude::*;
use std::fs::File;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicBool, Ordering};

pub(super) struct Joined {
    source: Source,
    file: File,
    check: Check,
    failed: AtomicBool,
}

impl Joined {
    pub(super) fn open(ck: &Checkpoint, layer: usize, original: &File, w0: usize, s0: usize) -> Option<Self> {
        let dir = std::env::var_os("DS41_ENGRAM_PAGES")?;
        if dir.is_empty() || super::mode() != super::Mode::Direct || !super::uring_on() {
            return None;
        }
        let w = ck.info(&format!("layers.{layer}.engram.embed.weight"));
        let s = ck.info(&format!("layers.{layer}.engram.embed.scale"));
        if w.dtype != "F8_E4M3"
            || s.dtype != "F8_E8M0"
            || w.shape.len() != 2
            || w.shape[1] != W as i64
            || w.shape[0] <= 0
            || s.shape != [w.shape[0], S as i64]
        {
            return None;
        }
        let source = Source {
            layer,
            n: w.shape[0] as usize,
            w0,
            s0,
        };
        let path = std::path::Path::new(&dir).join(pages::filename(layer));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(super::super::super::load::O_DIRECT)
            .open(path)
            .ok()?;
        let out = Self::checked(source, original, file);
        eprintln!(
            "[ds41-engram] L{layer} joined pages {}",
            if out.is_some() {
                "ready"
            } else {
                "ignored (stale or short)"
            }
        );
        out
    }
    fn checked(source: Source, original: &File, file: File) -> Option<Self> {
        if file.metadata().ok()?.len() != source.bytes() {
            return None;
        }
        let expected = source.header(original).ok()?;
        let mut hdr = Buf::new(PAGE);
        file.read_exact_at(hdr.slice(PAGE), 0).ok()?;
        if hdr.slice(PAGE) != expected {
            return None;
        }
        Some(Self {
            source,
            file,
            check: Check::new(&expected),
            failed: AtomicBool::new(false),
        })
    }

    fn plan(&self, rows: &[i64]) -> Option<(Vec<ItemC>, Vec<RunC>)> {
        if rows.is_empty() || rows.len() > u32::MAX as usize / 2 {
            return None;
        }
        let mut sorted = Vec::with_capacity(rows.len());
        for (i, &r) in rows.iter().enumerate() {
            if r < 0 || r as usize >= self.source.n {
                return None;
            }
            sorted.push(((r as u64) << 32) | i as u64);
        }
        sorted.sort_unstable();
        let mut items = Vec::with_capacity(2 * rows.len());
        let mut runs: Vec<RunC> = Vec::with_capacity(rows.len());
        for z in sorted {
            let idx = z as u32 as u64;
            let id = (z >> 32) as usize;
            let p = (1 + id / ROWS) as u64;
            let row = id % ROWS;
            let lo = items.len() as u32;
            // One page contains both pieces. The scatter reads each
            // source address independently, preserving destination order.
            items.push(ItemC {
                addr: p * PAGE as u64 + (row * W) as u64,
                dst: idx * W as u64,
                len: W as u32,
                scale: 0,
            });
            items.push(ItemC {
                addr: p * PAGE as u64 + (META + row * TRAILER) as u64,
                dst: idx * TRAILER as u64,
                len: TRAILER as u32,
                scale: 1,
            });
            if let Some(last) = runs.last_mut() {
                let end = last.p0 + last.np as u64;
                if p < end || p == end && last.np < RUN as u32 {
                    last.np += u32::from(p == end);
                    last.hi += 2;
                    continue;
                }
            }
            runs.push(RunC {
                p0: p,
                np: 1,
                lo,
                hi: lo + 2,
            });
        }
        Some((items, runs))
    }
    pub(super) fn gather(&self, rows: &[i64]) -> Option<(Vec<u8>, Vec<u8>)> {
        if self.failed.load(Ordering::Relaxed) {
            return None;
        }
        let (items, runs) = self.plan(rows)?;
        let mut weights = super::super::buf(rows.len() * W);
        let mut meta = super::super::buf(rows.len() * TRAILER);
        let mut scales = super::super::buf(rows.len() * S);
        // SAFETY: runs are nonempty and bounded, every item lies in its
        // named page. Input indices form a permutation. Each worker thus
        // writes disjoint slices and all workers finish before return.
        let rc = unsafe {
            super::ds41_uring_engram_gather(
                self.file.as_raw_fd(),
                runs.as_ptr(),
                runs.len(),
                items.as_ptr(),
                weights.as_mut_ptr(),
                meta.as_mut_ptr(),
                super::uring_threads(),
                super::uring_qd(),
            )
        };
        let valid = rc == 0
            && scales.par_chunks_mut(S * 1024).enumerate().all(|(block, out)| {
                for (j, dst) in out.chunks_exact_mut(S).enumerate() {
                    let i = block * 1024 + j;
                    let m = &meta[i * TRAILER..(i + 1) * TRAILER];
                    if !self.check.valid(rows[i] as u32, &weights[i * W..(i + 1) * W], m) {
                        return false;
                    }
                    dst.copy_from_slice(&m[..S]);
                }
                true
            });
        super::super::give(meta);
        if valid {
            if std::env::var("DS41_ENGRAM_STATS").as_deref() == Ok("1") {
                let pages: u64 = runs.iter().map(|r| r.np as u64).sum();
                eprintln!(
                    "[ds41-engram] L{} joined {} rows {} pages {} runs",
                    self.source.layer,
                    rows.len(),
                    pages,
                    runs.len()
                );
            }
            Some((weights, scales))
        } else {
            if !self.failed.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "[ds41-engram] L{} joined read rejected (rc={rc}), retrying original table",
                    self.source.layer
                );
            }
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Table;
    use super::*;
    use std::fs::OpenOptions;

    #[test]
    fn turns_duplicates_corruption_and_new_source() {
        let dir = std::env::temp_dir().join(format!("ds41_ep15_{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let open = |name: &str| {
            OpenOptions::new()
                .write(true)
                .read(true)
                .create_new(true)
                .open(dir.join(name))
                .unwrap()
        };
        let src = open("source");
        let disk = open("pages");
        let n = (RUN + 2) * ROWS + 1;
        let id = Source {
            layer: 1,
            n,
            w0: 640,
            s0: 640 + n * W + 24,
        };
        let plain: Vec<_> = (0..id.s0 + n * S).map(|i| (i * 17 ^ (i >> 5)) as u8).collect();
        src.write_all_at(&plain, 0).unwrap();
        let hdr = id.header(&src).unwrap();
        let check = Check::new(&hdr);
        let mut encoded = vec![0u8; id.bytes() as usize];
        encoded[..PAGE].copy_from_slice(&hdr);
        for i in 0..n {
            let w = &plain[id.w0 + i * W..id.w0 + (i + 1) * W];
            let s = &plain[id.s0 + i * S..id.s0 + (i + 1) * S];
            let start = (i / ROWS + 1) * PAGE;
            let j = start + i % ROWS * W;
            let t = start + META + i % ROWS * TRAILER;
            encoded[j..j + W].copy_from_slice(w);
            encoded[t..t + TRAILER].copy_from_slice(&check.trailer(i as u32, w, s));
        }
        disk.write_all_at(&encoded, 0).unwrap();
        let open_pages = || Joined::checked(id, &src, disk.try_clone().unwrap());
        let joined = open_pages().unwrap();
        let mut rows: Vec<i64> = (0..n as i64).rev().collect();
        rows.extend([15, 14, 0, 1, n as i64 - 1, 15, 14]);
        assert!(joined.plan(&[-1]).is_none());
        assert!(joined.plan(&[n as i64]).is_none());
        let (items, runs) = joined.plan(&rows).unwrap();
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].np, RUN as u32);
        for r in runs {
            for it in &items[r.lo as usize..r.hi as usize] {
                assert!(it.addr >= r.p0 * PAGE as u64);
                assert!(it.addr + (it.len as u64) <= (r.p0 + r.np as u64) * PAGE as u64);
            }
        }
        let compare = |a: &[u8], b: &[u8]| {
            for (i, &r) in rows.iter().enumerate() {
                let r = r as usize;
                assert_eq!(&a[i * W..(i + 1) * W], &plain[id.w0 + r * W..id.w0 + (r + 1) * W]);
                assert_eq!(&b[i * S..(i + 1) * S], &plain[id.s0 + r * S..id.s0 + (r + 1) * S]);
            }
        };
        let (a, b) = joined.gather(&rows).unwrap();
        compare(&a, &b);
        let table = Table {
            file: src.try_clone().unwrap(),
            w0: id.w0,
            s0: id.s0,
            joined: Some(joined),
            index: None,
        };
        for offset in [PAGE + 255, PAGE + META, PAGE + META + 9, 2 * PAGE + META + 15] {
            disk.write_all_at(&[encoded[offset] ^ 1], offset as u64).unwrap();
            assert!(open_pages().unwrap().gather(&rows).is_none());
            let (x, y) = table.gather(&rows, W as i64);
            compare(&x, &y);
            disk.write_all_at(&encoded[offset..offset + 1], offset as u64)
                .unwrap();
        }
        assert!(table.joined.unwrap().failed.load(Ordering::Relaxed) || !super::super::uring_on());
        disk.set_len(id.bytes() - 1).unwrap();
        assert!(open_pages().is_none());
        disk.set_len(id.bytes()).unwrap();
        src.set_len(plain.len() as u64 + 1).unwrap();
        assert!(open_pages().is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }
}