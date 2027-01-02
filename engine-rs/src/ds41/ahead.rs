//! Advisory S1 only. Actual routes, eviction and experts never consume
//! these scores. The caller keeps the normal read cap and settles misses.
use crate::rtorch::{Device, Kind, Tensor};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::sync::OnceLock;

const EXPERTS: usize = 384;
const WIDTH: usize = 5120;
const LAYERS: usize = 39;
const N: usize = EXPERTS * WIDTH;
const STRIDE: usize = N + N / 1024;
const BYTES: usize = 24 + LAYERS * STRIDE + 32;
// v2 appends one row-major BF16 [previous expert, proposed expert]
// table per transition before the digest. Version 1 stays byte compatible.
const EXTRA: usize = EXPERTS * EXPERTS * 2;
const BYTES_V2: usize = BYTES + LAYERS * EXTRA;

#[derive(Clone, Copy)]
pub enum Ranking<'a> {
    Weights(&'a [f32]),
    Margins(&'a [f32]),
}

pub(super) fn gap() -> Option<f32> {
    static MODE: OnceLock<Option<f32>> = OnceLock::new();
    *MODE.get_or_init(|| {
        // Requires direct mapped handoff and the integer selector. Never
        // reinterpret legacy prediction weights or S2/L+2 data as margins.
        if std::env::var("DS41_ROUTE_HOST").as_deref() != Ok("2")
            || std::env::var("DS41_ROUTE_REDUX").as_deref() != Ok("1")
            || std::env::var("DS41_EXPERT_FORECAST").is_ok_and(|s| s != "0" && !s.is_empty())
        {
            return None;
        }
        std::env::var("DS41_EXPERT_GAP")
            .ok()?
            .parse::<u16>()
            .ok()
            .filter(|&v| v <= 500)
            .map(|v| v as f32 * 0.001)
    })
}

pub(super) fn feedback() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| gap().is_some() && std::env::var("DS41_EXPERT_GAP_EMA").as_deref() != Ok("0"))
}

/// Additional price for reads predicted to extend beyond the next gate.
/// Only changes which speculative reads we submit. No cache insertions,
/// slot order, model parameters or arithmetic depend on this policy.
pub(super) fn price_enabled() -> bool {
    static PRICE: OnceLock<bool> = OnceLock::new();
    *PRICE.get_or_init(|| {
        gap().is_some() && std::env::var("DS41_EXPERT_GAP_PRICE").as_deref() == Ok("1")
    })
}

// Estimates in us for the TP2 S2 record on this host. The observed hot
// intervals before destination layers 1, 2, 14 and 20 are longer than
// the regular layers. The next gate can usually hide a whole first read.
// Window growth is bounded even for a wide verification batch.
fn read_window(layer: usize, rows: i64) -> u32 {
    let extra = match layer {
        1 => 780,
        2 => 180,
        14 => 590,
        20 => 230,
        _ => 0,
    };
    617 + 140 * rows.clamp(1, 16) as u32 + extra
}

// k counts already selected pages, not predicted expert occurrences.
// Media takes ~105 us of startup plus 725 us per record. Allow 100 us
// of slack, then require a margin growing as excess time to the 3/2.
// Only evaluate this for unique, nonresident and otherwise eligible keys.
fn read_price(window: u32, k: usize) -> f32 {
    let issue = 725 * (k.min(EXPERTS) as u32 + 1) + 5;
    let debt = issue.saturating_sub(window);
    if debt == 0 {
        return 0.;
    }
    let x = debt as f32 * (1.4_f32 / 550.);
    (0.030 * x * x.sqrt()).min(0.512)
}

pub(super) fn select(
    slots: &[i32],
    layer: usize,
    ids: &[i64],
    margin: &[f32],
    rows: i64,
    limit: usize,
    rank_cap: usize,
    threshold: f32,
) -> Vec<usize> {
    select_impl(slots, layer, ids, margin, rows, limit, rank_cap, threshold, price_enabled())
}

fn select_impl(
    slots: &[i32],
    layer: usize,
    ids: &[i64],
    margin: &[f32],
    rows: i64,
    limit: usize,
    rank_cap: usize,
    threshold: f32,
    priced: bool,
) -> Vec<usize> {
    if limit == 0
        || !(1..=32).contains(&rows)
        || ids.len() != 6 * rows as usize
        || margin.len() != ids.len()
        || layer >= slots.len() / EXPERTS
    {
        return Vec::new();
    }
    let base = layer * EXPERTS;
    let mut best = [-1.0_f32; EXPERTS];
    let mut out = Vec::new();
    for (j, (&e, &score)) in ids.iter().zip(margin).enumerate() {
        if j % 6 >= rank_cap {
            continue;
        }
        if !(0..EXPERTS as i64).contains(&e) || !score.is_finite() || score < threshold {
            continue;
        }
        let i = e as usize;
        if slots[base + i] >= 0 || score <= best[i] {
            continue;
        }
        if best[i] < 0.0 {
            out.push(i);
        }
        best[i] = score;
    }
    out.sort_unstable_by(|&a, &b| best[b].partial_cmp(&best[a]).unwrap().then(a.cmp(&b)));
    out.truncate(limit);
    if priced {
        let w = read_window(layer, rows);
        // Lower ranked margins can never cover a higher price.
        if let Some(i) = out.iter().enumerate()
            .position(|(k, &e)| best[e] < threshold + read_price(w, k))
        {
            out.truncate(i);
        }
    }
    for item in &mut out {
        *item += base;
    }
    out
}

pub(super) struct Guide {
    digest: String,
    per_layer: Vec<(Tensor, Tensor)>,
    prior: Vec<Tensor>,
}

fn verify(buf: &[u8]) -> Result<String, &'static str> {
    if !((buf.len() == BYTES && &buf[..8] == b"DS41PF01")
        || (buf.len() == BYTES_V2 && &buf[..8] == b"DS41PF02"))
    {
        return Err("invalid size or header");
    }
    for (v, t) in buf[8..24].chunks_exact(4).zip([LAYERS, EXPERTS, WIDTH, 32]) {
        if v != (t as u32).to_le_bytes() {
            return Err("incompatible dimensions");
        }
    }
    let (body, trailer) = buf.split_at(buf.len() - 32);
    let tag = Sha256::digest(body);
    if tag[..] != trailer[..] {
        return Err("checksum mismatch");
    }
    let (projections, prior) = body.split_at(BYTES - 32);
    for row in projections[24..].chunks_exact(STRIDE) {
        if row[..N].iter().any(|&v| v & 127 == 127) || row[N..].iter().any(|&v| !(1..=254).contains(&v)) {
            return Err("invalid FP8 data");
        }
    }
    if prior.chunks_exact(2).any(|v| u16::from_le_bytes([v[0], v[1]]) & 0x7f80 == 0x7f80) {
        return Err("nonfinite advisory coefficient");
    }
    Ok(format!("{tag:x}"))
}

// Reject special files before opening them. A named pipe would otherwise
// block one rank before it could participate in the startup exchange.
pub(super) fn open_table(path: &std::ffi::OsStr, bytes: usize) -> Result<std::fs::File, String> {
    let valid = |m: std::fs::Metadata| m.is_file() && m.len() == bytes as u64;
    if !valid(std::fs::metadata(path).map_err(|e| e.to_string())?) {
        return Err("wrong predictor size or type".into());
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    // Guard a regular-file to FIFO replacement between stat and open too.
    // Linux O_NONBLOCK, verified against <fcntl.h> on both build targets.
    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(0o4000);
    }
    let f = opts.open(path).map_err(|e| e.to_string())?;
    if !valid(f.metadata().map_err(|e| e.to_string())?) {
        return Err("wrong predictor size or type".into());
    }
    Ok(f)
}

impl Guide {
    /// Optional fitted predictor. A malformed file cannot change the model.
    /// Keep a single copy on device, read by all graphs in stream order.
    pub(super) fn open(dev: Device, scale: f64) -> Option<Self> {
        let path = std::env::var_os("DS41_EXPERT_AHEAD_FILE")?;
        if path.is_empty() {
            return None;
        }
        let read = || -> Result<_, String> {
            let file_len = std::fs::metadata(&path).map_err(|e| e.to_string())?.len();
            let bytes = if file_len == BYTES_V2 as u64 {
                if scale != 1.5 || std::env::var("DS41_ROUTE_BLOCK").as_deref() != Ok("1") {
                    return Err("six-term predictor requires 1.5 route scale and DS41_ROUTE_BLOCK=1".into());
                }
                BYTES_V2
            } else {
                BYTES
            };
            let f = open_table(&path, bytes)?;
            let mut buf = Vec::with_capacity(bytes);
            f.take(bytes as u64 + 1)
                .read_to_end(&mut buf)
                .map_err(|e| e.to_string())?;
            if buf.len() != bytes {
                return Err("advisory file size changed during read".into());
            }
            let digest = verify(&buf)?;
            // One allocation and one upload. Every table view keeps the
            // whole storage alive and every submatrix is 128-byte aligned.
            const _: () = assert!(STRIDE % 128 == 0 && N % 128 == 0);
            const _: () = assert!(EXTRA % 128 == 0);
            let flat = Tensor::from_slice(&buf[24..bytes - 32]).to_device(dev);
            let prior = if bytes == BYTES_V2 {
                (0..LAYERS)
                    .map(|l| flat.narrow(0, (LAYERS * STRIDE + l * EXTRA) as i64, EXTRA as i64))
                    .collect()
            } else {
                Vec::new()
            };
            let per_layer = (0..LAYERS)
                .map(|l| {
                    let off = (l * STRIDE) as i64;
                    let w = flat.narrow(0, off, N as i64).view([EXPERTS as i64, WIDTH as i64]);
                    let s = flat.narrow(0, off + N as i64, (N / 1024) as i64)
                        .view([(EXPERTS / 32) as i64, (WIDTH / 32) as i64]);
                    (w, s)
                })
                .collect();
            Ok(Self { digest, per_layer, prior })
        };
        match read() {
            Ok(m) => {
                eprintln!(
                    "[ds41-ahead] mapped {LAYERS} advisory projections, {} bytes",
                    LAYERS * STRIDE + m.prior.len() * EXTRA
                );
                Some(m)
            }
            Err(e) => {
                eprintln!("[ds41-ahead] ignored advisory file: {e}");
                None
            }
        }
    }
    pub(super) fn signature(&self) -> &str {
        &self.digest
    }
    pub(super) fn prior(&self, i: usize) -> Option<&Tensor> {
        self.prior.get(i)
    }
    pub(super) fn logits(&self, i: usize, pre: &Tensor, norm: &Tensor, eps: f64) -> Option<Tensor> {
        let (w, s) = self.per_layer.get(i)?;
        if pre.kind() != Kind::BFloat16
            || norm.kind() != Kind::BFloat16
            || pre.size().len() != 2
            || pre.size()[1] != WIDTH as i64
            || norm.numel() as usize != WIDTH
            || !super::kern::hc_jobs_done()
        {
            return None;
        }
        let (_, q, qs) = super::kern::rms_norm_cl_q8(pre, norm, eps, None, pre.size()[0], false)?;
        if pre.size()[0] > 32 {
            return Some(super::kern::fp8_gemm_mx_q(&q, &qs, w, s));
        }
        Some(super::kern::fp8_gemv_mx_q(&q, &qs, w, s, false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn best_margin_is_cold_only_unique_and_bounded() {
        let mut slots = vec![-1; EXPERTS * 3];
        slots[EXPERTS + 3] = 9;
        let ids = [3, 0, 1, 2, -1, 7, 7, 384, 8, 9, 4, 5];
        let w = [
            4.,
            0.2,
            0.3,
            0.3,
            0.,
            0.1,
            0.4,
            1.,
            f32::NAN,
            f32::INFINITY,
            0.15,
            0.,
        ];
        let run = |l, t, k| select(&slots, l, &ids, &w, t, k, 6, 0.2);
        assert_eq!(run(1, 2, 4), [EXPERTS + 7, EXPERTS + 1, EXPERTS + 2, EXPERTS]);
        assert_eq!(select(&slots, 1, &ids, &w, 2, 4, 1, 0.2), [EXPERTS + 7]);
        assert_eq!(run(2, 2, 1), [2 * EXPERTS + 3]);
        assert!(run(1, 2, 0).is_empty());
        assert!(run(1, 1, 4).is_empty());
        assert!(run(3, 2, 4).is_empty());
        assert!(run(usize::MAX, 2, 4).is_empty());
        assert!(select(&slots, 0, &ids, &w[..2], 2, 2, 6, 0.).is_empty());
        assert!(select(&slots, 0, &ids, &w, 33, 2, 6, 0.).is_empty());
    }
    #[test]
    fn priced_schedule_uses_the_physical_order_after_deduplication() {
        let mut slots = vec![-1; EXPERTS * 41];
        let ids = [9, 3, 7, 7, -1, 19, 7, 9, 2, 6, 8, 8];
        let val = [0.9, 0.08, 0.02, 0.04, 0.9, 0.01, 0.08, 0.1, 0.19, 0.02, 0.08, 0.12];
        for l in 0..40 {
            slots[l * EXPERTS + 9] = 0;
        }
        let run = |l, k, cap, floor, price| {
            select_impl(&slots, l, &ids, &val, 2, k, cap, floor, price)
                .into_iter().map(|x| x % EXPERTS).collect::<Vec<_>>()
        };
        assert_eq!(run(3, 8, 6, 0., false), [2, 8, 3, 7, 6, 19]);
        assert_eq!(run(3, 8, 6, 0., true), [2, 8]);
        assert_eq!(run(1, 8, 6, 0., true), [2, 8, 3]);
        assert_eq!(run(14, 8, 6, 0., true), [2, 8, 3]);
        assert_eq!(run(14, 2, 6, 0., true), [2, 8]);
        assert_eq!(run(1, 8, 1, 0., true), [7]);
        assert_eq!(run(1, 8, 6, 0.15, true), [2]);
        assert!(run(3, 8, 0, 0., true).is_empty());
        assert!(run(3, 0, 6, 0., true).is_empty());
        assert!(run(41, 8, 6, 0., true).is_empty());
        assert!(select_impl(&slots, 1, &ids, &val, 4, 8, 6, 0., true).is_empty());
    }

    #[test]
    fn price_is_monotone_bounded_and_free_for_one_page() {
        for l in 1..40 {
            for r in 1..=32 {
                let w = read_window(l, r);
                assert_eq!(read_price(w, 0), 0.);
                let mut prev = 0.;
                for k in 0..=EXPERTS {
                    let price = read_price(w, k);
                    assert!((prev..=0.512).contains(&price));
                    assert!(read_price(read_window(l, r + 1), k) <= price);
                    prev = price;
                }
            }
        }
        assert_eq!(read_price(0, usize::MAX), 0.512);
        assert_eq!(read_price(1455, 1), 0.);
        assert!(read_price(1454, 1) > 0.);
    }

    #[test]
    fn price_filters_invalid_advice_and_preserves_ties() {
        let slots = vec![-1; EXPERTS * 2];
        let ids = [3, 3, 1, 2, 4, 6];
        for k in 0..=4 {
            let val = [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, 0.0, -0.01, 0.0];
            let q = select_impl(&slots, 1, &ids, &val, 1, k, 6, 0., true);
            assert_eq!(q, [EXPERTS + 2, EXPERTS + 6][..k.min(2)]);
        }
        for l in [0, 1] {
            let p = read_price(read_window(l, 1), 1);
            let scores = [1., 0., p, 0., f32::NAN, f32::INFINITY];
            assert_eq!(select_impl(&slots, l, &ids, &scores, 1, 2, 6, 0., true),
                       [l*EXPERTS + 3, l*EXPERTS + 1]);
        }
    }

    #[test]
    fn refuse_special_and_short_advice() {
        assert!(open_table(std::ffi::OsStr::new("/dev/null"), 0).is_err());
        assert!(open_table(std::ffi::OsStr::new("Cargo.toml"), BYTES).is_err());
        assert!(open_table(std::ffi::OsStr::new("."), 4096).is_err());
    }

    #[test]
    fn optional_six_term_table_validates_body_version_and_finiteness() {
        fn seal(b: &mut [u8]) {
            let n = b.len() - 32;
            let tag = Sha256::digest(&b[..n]);
            b[n..].copy_from_slice(&tag);
        }
        let mut b = vec![0u8; BYTES_V2];
        b[..8].copy_from_slice(b"DS41PF02");
        for (v, n) in b[8..24].chunks_exact_mut(4).zip([LAYERS, EXPERTS, WIDTH, 32]) {
            v.copy_from_slice(&(n as u32).to_le_bytes());
        }
        assert_eq!(verify(&b[..BYTES]), Err("invalid size or header"));
        for row in b[24..BYTES - 32].chunks_exact_mut(STRIDE) {
            row[N..].fill(127);
        }
        seal(&mut b);
        assert!(verify(&b).is_ok());
        b[BYTES_V2 - 34..BYTES_V2 - 32].copy_from_slice(&0xffc1u16.to_le_bytes());
        assert_eq!(verify(&b), Err("checksum mismatch"));
        seal(&mut b);
        assert_eq!(verify(&b), Err("nonfinite advisory coefficient"));
        b[7] = b'1';
        assert_eq!(verify(&b), Err("invalid size or header"));
        seal(&mut b[..BYTES]);
        assert!(verify(&b[..BYTES]).is_ok());
    }

    #[test]
    fn malformed_advice_never_allocates_a_device_table() {
        assert!(verify(b"DS41PF01").is_err());
        let mut b = vec![0u8; BYTES];
        b[..8].copy_from_slice(b"DS41PF01");
        assert_eq!(verify(&b), Err("incompatible dimensions"));
        for (v, n) in b[8..24].chunks_exact_mut(4).zip([LAYERS, EXPERTS, WIDTH, 32]) {
            v.copy_from_slice(&(n as u32).to_le_bytes());
        }
        assert_eq!(verify(&b), Err("checksum mismatch"));
    }
}
