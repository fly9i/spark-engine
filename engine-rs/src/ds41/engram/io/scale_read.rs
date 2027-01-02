//! Coalesce direct reads of original weights plus only the unindexed scales.
//! The optional index is a private immutable local file like the checkpoint.
//! The mapping is read-only and clean (reclaimable). No page is pinned.
use super::super::{
    pages::{Check, Source, PAGE, S, W},
    scales,
};
use super::{ItemC, RunC, Table, RUN};
use rayon::prelude::*;
use std::fs::File;
use std::os::unix::fs::MetadataExt;
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicBool, Ordering};

extern "C" {
    fn ds41_uring_engram_unit(fd: i32, requested: i32) -> i32;
    fn ds41_uring_engram_sectors(
        fd: i32,
        runs: *const RunC,
        n_runs: usize,
        items: *const ItemC,
        wbuf: *mut u8,
        sbuf: *mut u8,
        n_workers: i32,
        qd_per_worker: i32,
        unit: i32,
    ) -> i32;
}

fn aligned_unit(f: &File, requested: i32) -> usize {
    if !matches!(requested, 512 | 1024 | 2048) {
        return PAGE;
    }
    // SAFETY: the syscall only looks up alignment constraints on the live fd.
    match unsafe { ds41_uring_engram_unit(f.as_raw_fd(), requested) } {
        u if u == requested => u as usize,
        _ => PAGE,
    }
}

struct Plan {
    unit: usize,
    items: Vec<ItemC>,
    runs: Vec<RunC>,
}

impl Plan {
    fn new(unit: usize, n: usize) -> Self {
        Self {
            unit,
            items: Vec::with_capacity(n),
            runs: Vec::with_capacity(n),
        }
    }
    fn append(&mut self, a: usize, dst: usize, len: usize, scale: bool) {
        let k = self.items.len() as u32;
        self.items.push(ItemC {
            addr: a as u64,
            dst: dst as u64,
            len: len as u32,
            scale: u32::from(scale),
        });
        let unit = self.unit;
        let p = (a / unit) as u64;
        let end = (a + len).div_ceil(unit) as u64;
        if let Some(last) = self.runs.last_mut() {
            let hi = last.p0 + last.np as u64;
            if p >= last.p0 && p <= hi && (end.max(hi) - last.p0) * unit as u64 <= (RUN * PAGE) as u64 {
                last.np = (end.max(hi) - last.p0) as u32;
                last.hi = k + 1;
                return;
            }
        }
        self.runs.push(RunC {
            p0: p,
            np: (end - p) as u32,
            lo: k,
            hi: k + 1,
        });
    }
    fn scales(&mut self, src: Source, missing: &[(usize, usize)]) {
        for &(i, r) in missing {
            self.append(src.s0 + r * S, i * S, S, true);
        }
    }
    // The caller must supply all disjoint output regions in this plan.
    unsafe fn read(&self, f: &File, weights: &mut [u8], scales: &mut [u8]) -> i32 {
        debug_assert!(self.items.iter().all(|it| it.dst as usize + it.len as usize
            <= if it.scale == 0 {
                weights.len()
            } else {
                scales.len()
            }));
        // The C++ pool waits for all workers even on error. Empty slices
        // are never targeted. No file or pointer escapes this call.
        unsafe {
            ds41_uring_engram_sectors(
                f.as_raw_fd(),
                self.runs.as_ptr(),
                self.runs.len(),
                self.items.as_ptr(),
                weights.as_mut_ptr(),
                scales.as_mut_ptr(),
                super::uring_threads(),
                super::uring_qd(),
                self.unit as i32,
            )
        }
    }
}

mod hot;
mod mapped;
mod order;
use hot::Hot;
use std::sync::Mutex;

pub(super) struct Index {
    original: (u64, i64, i64),
    hot: Option<Mutex<Hot>>,
    unit: usize,
    overlap: bool,
    src: Source,
    stripe_pages: usize,
    map: memmap2::Mmap,
    file: File,
    stamp: (u64, i64, i64),
    bad: AtomicBool,
}

fn stamp(f: &File) -> Option<(u64, i64, i64)> {
    let m = f.metadata().ok()?;
    Some((m.len(), m.ctime(), m.ctime_nsec()))
}
impl Index {
    pub(super) fn open(ck: &super::Checkpoint, layer: usize, f: &File, w0: usize, s0: usize) -> Option<Self> {
        let dir = std::env::var_os("DS41_ENGRAM_SCALES")?;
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
        let src = Source {
            layer,
            n: w.shape[0] as usize,
            w0,
            s0,
        };
        let path = std::path::Path::new(&dir).join(scales::name(layer));
        let begin = std::time::Instant::now();
        let idx = File::open(path).ok()?;
        let out = Self::checked(src, f, idx);
        if let Some(v) = &out {
            eprintln!(
                "[ds41-engram] L{layer} read unit {} concurrent scales {}",
                v.unit, v.overlap
            );
        }
        eprintln!(
            "[ds41-engram] L{layer} scale index {} {} bytes {:.1} ms",
            if out.is_some() { "ready" } else { "ignored" },
            scales::bytes(src.n),
            begin.elapsed().as_secs_f64() * 1000.0
        );
        out
    }
    fn checked(src: Source, original: &File, file: File) -> Option<Self> {
        let original_stamp = stamp(original)?;
        let before = stamp(&file)?;
        if before.0 != scales::bytes(src.n) {
            return None;
        }
        // SAFETY: deployment publishes the derivative by hard-linking only
        // complete, fsynced files. Replacing the path does not change this fd.
        // In-place writes or truncation of a live mapping are unsupported.
        let map = unsafe { memmap2::MmapOptions::new().map(&file).ok()? };
        let striped = &map[..8] == scales::STRIPED;
        let h = scales::mapped_header(src, original, striped).ok()?;
        let check = Check::new(&h);
        if map[..PAGE] != h
            || !map[PAGE..]
                .par_chunks_exact(PAGE)
                .enumerate()
                .all(|(i, p)| scales::valid(check, i as u32, p))
            || stamp(&file)? != before
            || stamp(original)? != original_stamp
        {
            return None;
        }
        let req = std::env::var("DS41_ENGRAM_SECTOR")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(PAGE as i32);
        let hot = Self::hot(src.layer);
        Some(Self {
            original: original_stamp,
            unit: aligned_unit(original, req),
            overlap: hot.is_some() || std::env::var("DS41_ENGRAM_INDEX_OVERLAP").as_deref() == Ok("1"),
            hot,
            src,
            stripe_pages: if striped { src.n.div_ceil(scales::COUNT) } else { 0 },
            file,
            map,
            stamp: before,
            bad: AtomicBool::new(false),
        })
    }
    fn alive(&self) -> bool {
        if self.bad.load(Ordering::Relaxed) {
            return false;
        }
        if stamp(&self.file) == Some(self.stamp) {
            return true;
        }
        if !self.bad.swap(true, Ordering::Relaxed) {
            eprintln!(
                "[ds41-engram] L{} scale index changed; using checkpoint",
                self.src.layer
            )
        }
        false
    }

    fn sorted(&self, rows: &[i64]) -> Option<Vec<u64>> {
        if rows.is_empty() || rows.len() > u32::MAX as usize / 2 || self.src.n > u32::MAX as usize {
            return None;
        }
        let mut sorted = Vec::with_capacity(rows.len());
        for (i, &r) in rows.iter().enumerate() {
            if r < 0 || r as usize >= self.src.n {
                return None;
            }
            sorted.push((r as u64) << 32 | i as u64);
        }
        order::sort(&mut sorted, self.src.n);
        Some(sorted)
    }
    fn weights(&self, sorted: &[u64]) -> Plan {
        let mut plan = Plan::new(self.unit, sorted.len());
        for &tag in sorted {
            let (r, i) = ((tag >> 32) as usize, tag as u32 as usize);
            plan.append(self.src.w0 + r * W, i * W, W, false);
        }
        plan
    }
    fn expand(&self, sorted: &[u64], scales: &mut [u8]) -> Vec<(usize, usize)> {
        let mut missing = Vec::new();
        for &tag in sorted {
            let (r, i) = ((tag >> 32) as usize, tag as u32 as usize);
            let (page, slot) = scales::address(self.stripe_pages, r);
            let p = (1 + page) * PAGE;
            if let Some(s) = scales::get(&self.map[p..p + PAGE], slot) {
                scales[i * S..i * S + S].copy_from_slice(&s);
            } else {
                missing.push((i, r));
            }
        }
        missing
    }
    fn plan(&self, rows: &[i64], scales: &mut [u8]) -> Option<(Plan, usize)> {
        let sorted = self.sorted(rows)?;
        let mut plan = self.weights(&sorted);
        let missing = self.expand(&sorted, scales);
        plan.scales(self.src, &missing);
        Some((plan, missing.len()))
    }
    fn hot(layer: usize) -> Option<Mutex<Hot>> {
        if layer != 1 || std::env::var("SPARK_TP_WORLD").as_deref() != Ok("2") {
            return None;
        }
        let mb = std::env::var("DS41_ENGRAM_HOT_MB").ok()?.parse::<usize>().ok()?;
        if !(1..=512).contains(&mb) {
            return None;
        }
        // A local-only prefill replica. Keep the configured OS reserve
        // and extra headroom for the later cold-start allocations.
        let floor = (crate::ds41::engram_dist::free_floor_gb() * (1u64 << 30) as f64) as i64;
        if crate::ds41::mem::mem_available_bytes().saturating_sub(floor) < (1024 + mb as i64) << 20 {
            eprintln!("[ds41-engram] L1 local replica skipped at memory floor");
            return None;
        }
        let h = Hot::new(mb)?;
        eprintln!("[ds41-engram] L1 local replica {} bytes", h.bytes());
        Some(Mutex::new(h))
    }
    fn weights_alive(&self, original: &File) -> bool {
        if self.hot.is_none() || stamp(original) == Some(self.original) {
            return true;
        }
        if !self.bad.swap(true, Ordering::Relaxed) {
            eprintln!(
                "[ds41-engram] L{} source changed; bypassing index and replica",
                self.src.layer
            );
        }
        false
    }
    fn read_weights(&self, f: &File, sorted: &[u64], weights: &mut [u8]) -> (i32, usize) {
        // Never delay a concurrent call on a disk-bound holder. Only one
        // query can publish rows to this particular cache at a time.
        let mut guard = self.hot.as_ref().and_then(|c| c.try_lock().ok());
        let misses = guard.as_mut().map(|c| c.probe(sorted, weights));
        let tags = misses.as_ref().map_or(sorted, |m| m.tags.as_slice());
        let plan = self.weights(tags);
        // SAFETY: filtering preserves unique destinations in the same allocation.
        let rc = unsafe { plan.read(f, weights, &mut []) };
        if rc == 0 {
            if let (Some(cache), Some(m)) = (guard.as_mut(), misses.as_ref()) {
                cache.insert(m, weights);
                if std::env::var("DS41_ENGRAM_STATS").as_deref() == Ok("1") {
                    eprintln!(
                        "[ds41-engram] L{} local replica {} hits {} unique {} rows",
                        self.src.layer,
                        m.unique - m.cold,
                        m.unique,
                        sorted.len()
                    );
                }
            }
        }
        (rc, plan.runs.len())
    }

    fn read_rows(
        &self,
        f: &File,
        rows: &[i64],
        weights: &mut [u8],
        scales: &mut [u8],
    ) -> Option<(usize, usize)> {
        if weights.len() != rows.len().checked_mul(W)? || scales.len() != rows.len().checked_mul(S)? {
            return None;
        }
        if !self.overlap || rows.len() < 1024 {
            let (plan, missing) = self.plan(rows, scales)?;
            // SAFETY: tags encode a permutation of the output indices.
            // Every row has one W-byte weight writer and at most one S-byte
            // fallback. Duplicates have separate destinations.
            let rc = unsafe { plan.read(f, weights, scales) };
            return (rc == 0).then_some((missing, plan.runs.len()));
        }
        let sorted = self.sorted(rows)?;
        self.concurrent(f, &sorted, weights, scales)
    }
    /// Write missing rows into nonadjacent slots of a fully-owned reply.
    /// Every checked slot has a unique destination even when row IDs repeat.
    /// On a failed read the caller rewrites ALL requested slots via its fallback.
    pub(super) fn scatter(&self, f: &File, ids: &[u32], pos: &[usize], w: &mut [u8], s: &mut [u8]) -> bool {
        if self.hot.is_some()
            || ids.is_empty()
            || ids.len() != pos.len()
            || ids.len() > u32::MAX as usize / 2
            || w.len() % W != 0
            || s.len() != w.len() / W * S
            || !self.alive()
            || stamp(f) != Some(self.original)
        {
            return false;
        }
        let mut tags = Vec::with_capacity(ids.len());
        for (j, (&id, &p)) in ids.iter().zip(pos).enumerate() {
            if (j > 0 && p <= pos[j - 1])
                || p > u32::MAX as usize
                || p >= w.len() / W
                || id as usize >= self.src.n
            {
                return false;
            }
            tags.push(((id as u64) << 32) | p as u64);
        }
        order::sort(&mut tags, self.src.n);
        let counts = if self.overlap && ids.len() >= 1024 {
            self.concurrent(f, &tags, w, s)
        } else {
            let mut plan = self.weights(&tags);
            let missing = self.expand(&tags, s);
            plan.scales(self.src, &missing);
            // SAFETY: each slot occurs at most once, and all the live slots
            // are inside the two user-owned destination allocations.
            let rc = unsafe { plan.read(f, w, s) };
            (rc == 0).then_some((missing.len(), plan.runs.len()))
        };
        if let Some((missing, runs)) = counts {
            if self.alive() && stamp(f) == Some(self.original) {
                if std::env::var("DS41_ENGRAM_STATS").as_deref() == Ok("1") {
                    eprintln!(
                        "[ds41-engram] L{} indexed {} rows {} missing {} runs in-place {}",
                        self.src.layer,
                        ids.len(),
                        missing,
                        runs,
                        w.len() / W
                    );
                }
                return true;
            }
        }
        false
    }

    fn concurrent(
        &self,
        f: &File,
        sorted: &[u64],
        weights: &mut [u8],
        scales: &mut [u8],
    ) -> Option<(usize, usize)> {
        // Use the resident Rayon pool. While NVMe requests are in flight
        // no weight task holds a mutable pointer into the scale allocation.
        let ((rc, n), missing) = rayon::join(
            || self.read_weights(f, sorted, weights),
            || self.expand(sorted, scales),
        );
        if rc != 0 {
            return None;
        }
        if missing.is_empty() {
            return Some((0, n));
        }
        // Decode misses have no scale writer until both tasks have finished.
        let mut tail = Plan::new(self.unit, missing.len());
        tail.scales(self.src, &missing);
        // SAFETY: all items are missing scales, each index still unique.
        let rc = unsafe { tail.read(f, &mut [], scales) };
        (rc == 0).then_some((missing.len(), n + tail.runs.len()))
    }

    pub(super) fn gather(&self, table: &Table, rows: &[i64]) -> Option<(Vec<u8>, Vec<u8>)> {
        if !self.alive() || !self.weights_alive(&table.file) || rows.is_empty() {
            return None;
        }
        let mut scales = super::super::buf(rows.len().checked_mul(S)?);
        let mut weights = super::super::buf(rows.len().checked_mul(W)?);
        let counts = self.read_rows(&table.file, rows, &mut weights, &mut scales);
        if counts.is_none() || !self.alive() || !self.weights_alive(&table.file) {
            super::super::give(weights);
            super::super::give(scales);
            return None;
        }
        if std::env::var("DS41_ENGRAM_STATS").as_deref() == Ok("1") && rows.len() >= 256 {
            let (missing, runs) = counts?;
            eprintln!(
                "[ds41-engram] L{} indexed {} rows {} missing {} runs",
                self.src.layer,
                rows.len(),
                missing,
                runs
            );
        }
        Some((weights, scales))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_runs_contain_every_straddle_and_duplicate() {
        for unit in [512, 1024, 2048, PAGE] {
            for off in [0, 1, 664, 672, 2048, 4095] {
                let mut plan = Plan::new(unit, 0);
                for i in 0..(2 * RUN + 5) * 16 {
                    plan.append(12 * PAGE + off + i * W, i * W, W, false);
                    if i % 16 == 13 {
                        plan.append(12 * PAGE + off + i * W, (1000000 + i) * W, W, false)
                    }
                }
                plan.append(2 * PAGE - 3, 0, S, true);
                let mut next = 0;
                let v = plan.items;
                for r in plan.runs {
                    assert_eq!(r.lo, next);
                    assert!(r.np > 0 && r.np as usize * unit <= RUN * PAGE);
                    for i in &v[r.lo as usize..r.hi as usize] {
                        assert!(i.addr >= r.p0 * unit as u64);
                        assert!(i.addr + i.len as u64 <= (r.p0 + r.np as u64) * unit as u64);
                    }
                    next = r.hi;
                }
                assert_eq!(next as usize, v.len());
            }
        }
    }

    #[test]
    fn mixed_index_and_checkpoint_plan_round_trip() {
        use std::os::unix::fs::{FileExt, OpenOptionsExt};
        let mut files = Vec::new();
        for i in 0..2 {
            let p = std::env::temp_dir().join(format!("ds41-scale-{}-{i}", std::process::id()));
            let f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&p)
                .unwrap();
            std::fs::remove_file(p).unwrap();
            files.push(f);
        }
        let src = Source {
            layer: 14,
            n: scales::COUNT + 1,
            s0: 101,
            w0: 8 * PAGE + 664,
        };
        let original = &files[0];
        let out = &files[1];
        let mut raw: Vec<u8> = (0..src.w0 + src.n * W)
            .map(|i| ((i * 17 + i / 256) % 251) as u8)
            .collect();
        raw[src.s0..src.s0 + src.n * S].fill(119);
        for r in 0..17 {
            raw[src.s0 + r * S] = 33;
        }
        for r in 150..1350 {
            raw[src.s0 + r * S + 3] = 118;
        }
        original.write_all_at(&raw, 0).unwrap();
        let header = scales::header(src, original).unwrap();
        let c = Check::new(&header);
        out.write_all_at(&header, 0).unwrap();
        for (i, s) in raw[src.s0..src.s0 + src.n * S]
            .chunks(scales::COUNT * S)
            .enumerate()
        {
            let mut p = [0; PAGE];
            scales::encode(c, i as u32, s, &mut p);
            out.write_all_at(&p, ((i + 1) * PAGE) as u64).unwrap();
        }
        let open = || Index::checked(src, original, out.try_clone().unwrap());
        let mut idx = open().unwrap();
        assert!(idx.alive());
        let rows = [3072, 1, 13, 21, 180, 529, 1060, 3071, 13, 3072, 1060, 58, 1200];
        let mut s = vec![0; rows.len() * S];
        let mut w = vec![0; rows.len() * W];
        let (plan, n) = idx.plan(&rows, &mut s).unwrap();
        let (items, runs) = (plan.items, plan.runs);
        assert_eq!(n, 5);
        for run in runs {
            for x in &items[run.lo as usize..run.hi as usize] {
                let to = if x.scale == 1 { &mut s } else { &mut w };
                let a = x.addr as usize;
                let b = x.dst as usize;
                let l = x.len as usize;
                to[b..b + l].copy_from_slice(&raw[a..a + l]);
            }
        }
        for (j, &id) in rows.iter().enumerate() {
            for (dst, base, len) in [(&w, src.w0, W), (&s, src.s0, S)] {
                let a = base + id as usize * len;
                assert_eq!(dst[j * len..j * len + len], raw[a..a + len]);
            }
        }
        assert!(idx.plan(&[-1], &mut s).is_none());
        assert!(idx.plan(&[src.n as i64], &mut s).is_none());

        assert!(idx.plan(&[], &mut s).is_none());
        for u in [64, 768, 1536, 4096, -1] {
            assert_eq!(aligned_unit(original, u), PAGE);
        }
        // Exercise the real native pool including the partial last sector.
        let batch: Vec<_> = rows.into_iter().cycle().take(13 * 97).collect();
        let mut w2 = vec![0; batch.len() * W];
        let mut s2 = vec![0; batch.len() * S];
        for unit in [512, 1024, 2048, PAGE] {
            idx.unit = unit;
            for overlap in [false, true] {
                idx.overlap = overlap;
                w2.fill(0x5a);
                s2.fill(0x5a);
                let (m, nruns) = idx.read_rows(original, &batch, &mut w2, &mut s2).unwrap();
                assert_eq!(m, 5 * 97);
                assert!(nruns > 1);
                for chunk in w2.chunks_exact(w.len()) {
                    assert_eq!(chunk, w);
                }
                for chunk in s2.chunks_exact(s.len()) {
                    assert_eq!(chunk, s);
                }
                assert!(idx.read_rows(original, &batch, &mut w2, &mut s2[1..]).is_none());
                let mut outw = vec![0x91; 3 * w2.len()];
                let mut outs = vec![0x7b; 3 * s2.len()];
                let pos: Vec<usize> = (0..batch.len()).map(|j| 3 * j + 2).collect();
                let ids: Vec<u32> = batch.iter().map(|&r| r as u32).collect();
                let call = |ids: &[u32], pos: &[usize], w: &mut [u8], s: &mut [u8]| {
                    idx.scatter(original, ids, pos, w, s)
                };
                assert!(call(&ids, &pos, &mut outw, &mut outs));
                for (j, &p) in pos.iter().enumerate() {
                    assert_eq!(outw[p * W..p * W + W], w2[j * W..j * W + W]);
                    assert_eq!(outs[p * S..p * S + S], s2[j * S..j * S + S]);
                    assert!(outw[(p - 2) * W..p * W].iter().all(|&c| c == 0x91));
                    assert!(outs[(p - 2) * S..p * S].iter().all(|&c| c == 0x7b));
                }
                assert!(!call(&ids, &pos, &mut outw[W..], &mut outs[S..]));
                assert!(!call(&ids, &pos, &mut outw[1..], &mut outs));
                assert!(!call(&ids, &pos, &mut outw, &mut outs[1..]));
                assert!(!call(&ids, &pos[1..], &mut outw, &mut outs));
                for bad in [[3, 3], [3, 1], [0, batch.len() * 3], [0, usize::MAX]] {
                    assert!(!call(&ids[..2], &bad, &mut outw, &mut outs));
                }
                assert!(!call(&[0, u32::MAX], &[1, 2], &mut outw, &mut outs));
                assert!(!idx.scatter(out, &ids, &pos, &mut outw, &mut outs));
            }
        }
        // The short file lacks all weight rows. Reject it without overwriting the original.
        assert!(idx.read_rows(out, &batch, &mut w2, &mut s2).is_none());
        assert!(open().is_some());

        assert!(idx.weights_alive(original));
        idx.hot = Some(Mutex::new(Hot::new(1).unwrap()));
        idx.overlap = true;
        assert!(idx.weights_alive(original));
        let sorted = idx.sorted(&batch).unwrap();
        let misses = idx.expand(&sorted, &mut s2);
        let mut tail = Plan::new(idx.unit, misses.len());
        tail.scales(src, &misses);
        for j in 0..3 {
            w2.fill(33);
            s2.fill(44);
            let (m, n) = idx.read_rows(original, &batch, &mut w2, &mut s2).unwrap();
            assert_eq!(m, 5 * 97);
            if j > 0 {
                assert_eq!(n, tail.runs.len());
            }
            for chunk in w2.chunks_exact(w.len()) {
                assert_eq!(chunk, w);
            }
            for chunk in s2.chunks_exact(s.len()) {
                assert_eq!(chunk, s);
            }
        }
        assert!(!idx.weights_alive(out));
        assert!(!idx.alive());
        drop(idx);
        out.write_all_at(&[0x10], PAGE as u64 + 3).unwrap();
        assert!(open().is_none());
        out.set_len(PAGE as u64 * 2).unwrap();
        assert!(open().is_none());
    }
}