//! Qwen forward (Qwen3.8-Flash-Next = qwen4_exp, Qwen4-35B-A3B = qwen4_moe: one architecture, sizes from cfg.rs) for decode /
//! verify chains of <= 64 rows (one sequence, or up to 8
//! sequences batched: linears / HC / MoE run on all rows at once, the recurrent and attention state per segment).
//! Weight formats behind two interfaces: `Linear` (projections: EXL3 | BF16) and `Experts` (routed experts: EXL3 | FP8 128x128).
//! Shapes in the comments are Qwen3.8's (hidden 2560, HC rank 320, GDN conv 10240 / out 6144, 24 q heads, 512 experts top-10).
//! Data flow per layer: [PLE] -> attn HC mix -> GDN | QSA -> apply -> MLP HC mix -> MoE -> apply.
//! Speculative chains: `step(.., commit = false)` evaluates rows without writing GDN state / conv windows;
//! `commit(.., n)` replays the first n rows of the last chain into the state (attention caches are
//! position-addressed and need no commit).
use super::ffi;
use super::cfg;
use super::ldump;
use super::load::Checkpoint;
use std::path::Path;
use crate::rtorch::{Device, Kind, Tensor};

/// HC streams (the hidden size is the loaded model's: cfg::d())
pub const H: i64 = cfg::HC_STREAMS;
pub const MAX_ROWS: i64 = 16;
/// Rows of one decode / verify forward (several sequences batched) that the decode kernels take in one weight pass.
pub const DEC_ROWS: i64 = 64;
thread_local! {
    /// Inside a prompt prefill: chunks above MAX_ROWS rows take the prefill kernels.
    static PREFILLING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
/// Forwards of up to this many rows use the decode kernels: DEC_ROWS for decode / verify (batched sequences give the
/// same rows as one sequence), MAX_ROWS inside a prompt prefill (for 17..64-row chunks the prefill kernels are closer
/// to the fp32 reference: last-48-row KL 0.00091 vs 0.00144).
pub fn dec_rows() -> i64 { if PREFILLING.with(|p| p.get()) { MAX_ROWS } else { DEC_ROWS } }
/// Marks a prompt prefill for its lifetime.
struct PrefillScope(bool);
impl PrefillScope {
    fn new() -> Self { PrefillScope(PREFILLING.with(|p| p.replace(true))) }
}
impl Drop for PrefillScope { fn drop(&mut self) { PREFILLING.with(|p| p.set(self.0)); } }
/// Row count above which linears switch to decode-once + GEMM (prefill)
pub const BIG_ROWS: i64 = 64;
/// Attention sub-chunk rows of a layer-major prefill (QWEN_PREFILL_CHUNK, read per pass; default 2048: 1% faster than 1024).
/// The tail-512 KL of 4 prompts against the fp32 reference moves by up to 10x per prompt with this size (0.0024..0.0141 for
/// one, 0.008..0.052 for another): the FP8 KV cache turns rounding-level differences into flipped fp8 codes (6% steps) that
/// grow over the layers, so any rounding change acts like a new random seed there; compare L1 changes over many prompts.
pub fn prefill_chunk() -> i64 {
    std::env::var("QWEN_PREFILL_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(2048)
}
const SEL_LD: i64 = 2052;
const P: &str = "model.language_model.";

fn f32(t: &Tensor) -> Tensor { t.to_kind(Kind::Float) }

thread_local! {
    /// Decoded EXL3 weights (keyed by trellis address and form: inner, or folded W^T) while a layer-major prefill works
    /// on one layer.
    static INNER: std::cell::RefCell<Option<std::collections::HashMap<(usize, bool), Tensor>>> = const { std::cell::RefCell::new(None) };
}

/// Rows per MoE call in a layer-major prefill (QWEN_PREFILL_MOE_ROWS, read per call; default 16384, since M5b also for the FP8
/// experts (Qwen4): their GEMM path keeps fp32 per-pair outputs, 8 x 8 KiB per row, so 16384 rows take 1.8 GB of scratch; each
/// expert's weights are read once per call and its tiles are fuller: 32K prefill -2.4% vs 8192; per-row results bitwise).
fn prefill_moe_rows() -> i64 {
    let d = 16384;
    std::env::var("QWEN_PREFILL_MOE_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}
/// Tokens per layer-major pass (QWEN_PREFILL_MACRO, read per call; default 16384): the whole pass's stacks stay resident.
pub fn prefill_macro() -> i64 {
    std::env::var("QWEN_PREFILL_MACRO").ok().and_then(|v| v.parse().ok()).unwrap_or(16384)
}
fn emp(shape: &[i64], kind: Kind) -> Tensor { Tensor::empty(shape, (kind, Device::Cuda(0))) }

/// QWEN_EXL3_FOLD=1 (read per call; L1, off): many-row EXL3 linears use the effective weight W = diag(suh) H inner H
/// diag(svh) in fp16 with a cuBLASLt GEMM instead of transforming the activations (had_in, GEMM with the decoded inner
/// weight, finish). 2026-10-07: 12K prefill -3.8%, but tail-512 KL vs the fp32 reference 0.0032 -> 0.0108 (folding
/// even only the shared experts: 0.0041): the transformed weights do not fit fp16 as well as the codebook values.
fn fold_on() -> bool { std::env::var("QWEN_EXL3_FOLD").as_deref() == Ok("1") }

/// EXL3 linear: y = x @ W, W = ((H inner) * suh) H * svh.
/// `pf` (M9, Qwen4 only): the same linear's BF16 weight (the checkpoint's shadowed `.weight`) for prefill rows when
/// QWEN4_PREFILL_W=bf16 (prefill option A: prompts through the exact BF16 GEMM, decode / verify rows through the trellis).
pub struct Exl3 { tr: Tensor, suh: Tensor, svh: Tensor, pub k: i64, pub n: i64, bits: i32, cnt: Tensor, pf: Option<Bf16Lin> }
impl Exl3 {
    pub fn load(ck: &Checkpoint, key: &str) -> Self {
        let x = Self::load_any(ck, key);
        assert!(x.bits <= 6, "{key}: half-integer trellis width (code {}) is supported for routed experts only", x.bits);
        x
    }
    /// `load` that also takes exllamav3's (>= 1.5.1) half-integer width K = 2.5 (40 uint16 per tile): `bits` is then the
    /// code 25 (10 K, qexl3::ktile_h), which only the MoE expert kernels decode.
    fn load_any(ck: &Checkpoint, key: &str) -> Self { Self::load_k(ck, key, true) }
    /// `load_any`; without `cnt` (M12: Qwen4's routed experts, run only by the MoE kernels, which keep their own counters:
    /// 30720 small device allocations + fills less at load)
    fn load_k(ck: &Checkpoint, key: &str, cnt: bool) -> Self {
        let tr = ck.get(&format!("{key}.trellis"));
        let s = tr.size();
        // 16 K uint16 per 16x16 tile
        let bits = match (s[2] % 16, s[2] / 16) {
            (0, k @ 2..=6) => k as i32,
            (8, 2) => 25,
            _ => panic!("{key}: unsupported trellis width {} uint16 per tile (K = {})", s[2], s[2] as f64 / 16.0),
        };
        Exl3 { suh: ck.get(&format!("{key}.suh")), svh: ck.get(&format!("{key}.svh")), k: s[0] * 16, n: s[1] * 16,
               bits, cnt: if cnt { Tensor::zeros([s[1] / 8], (Kind::Int, Device::Cuda(0))) } else { Tensor::empty([0], (Kind::Int, Device::Cpu)) }, tr, pf: None }
    }
    /// (Shape-keyed tuning measured on Qwen3.8's EXL3 shapes; other EXL3 checkpoints fall through to the general rule.)
    /// K slices: about 512 blocks per launch (8+ waves on 48 SMs) while keeping >= 8 k-tiles per slice; 10 for K = 6144 and 6
    /// for N >= 6144 (QWEN_EXL3_SLICES_TUNED=0, read per call: the general rule). 2026-10-07: the tuned slices are 1..2% faster
    /// per round; their round-3 rejection (one prompt's last 48 rows, KL 0.00144 -> 0.00186) was within that test's noise:
    /// over 4 prompts x 512 rows the paired KL difference is -0.0042 +- 0.0029.
    fn slices(&self) -> i32 {
        let kt = self.k / 16;
        if std::env::var("QWEN_EXL3_SLICES_TUNED").as_deref() != Ok("0") {
            if self.k == 6144 { return 10; }
            if self.n >= 6144 { return 6; }
        }
        // M9 (Qwen4 EXL3, K <= 512: the shared expert's down, 512 -> 2048): 2 k-tiles per slice (cold microbench
        // S 4 -> 16 7.54 -> 6.32 us); the other Qwen4 shapes are at their best within ~3% by the rule
        if cfg::get().arch == cfg::Arch::Qwen4 && self.k <= 512 { return (kt / 2).clamp(1, 16) as i32; }
        (512 / (self.n / 128).max(1)).min(16).min(kt / 8).max(1) as i32
    }
    /// The decoded inner weight transposed, [N, K] fp16 (W = diag(suh) H inner H diag(svh), H the 128-block Hadamard), and
    /// suh / svh: for products that do the Hadamards themselves (the vision tower's exact linears).
    pub fn inner_t(&self) -> Tensor {
        let inner = emp(&[self.k, self.n], Kind::Half);
        ffi::exl3_reconstruct(&self.tr, &inner, self.k, self.n, self.bits);
        inner.tr().contiguous()
    }
    pub fn scales(&self) -> (&Tensor, &Tensor) { (&self.suh, &self.svh) }
    /// x [M, K] (fp32, row-contiguous) -> [M, N] fp32
    pub fn fwd(&self, x: &Tensor) -> Tensor {
        let m = x.size()[0];
        if m > BIG_ROWS { return self.fwd_big(x); }
        // QWEN_EXL3_FUSED=1 (read per call; off): up to 8 rows in one launch (had_in + gemv + finish, bitwise equal).
        // 2026-10-07 same-process A/B at one sequence: 5% slower per round (each block's input transform and barrier
        // delay its weight stream), although it removes two launches per linear.
        if m <= 8 && x.kind() == Kind::Float && std::env::var("QWEN_EXL3_FUSED").as_deref() == Ok("1") {
            let s = self.slices();
            let y = emp(&[m, self.n], Kind::Float);
            let part = emp(&[s as i64, m, self.n], Kind::Float);
            ffi::exl3_linear(&x.contiguous(), &self.suh, &self.tr, &self.svh, &part, &y, &self.cnt, m, self.k, self.n, self.bits, s);
            return y;
        }
        let y = emp(&[m, self.n], Kind::Float);
        let s = self.slices();
        let mut r0 = 0;
        while r0 < m {
            let mm = (m - r0).min(dec_rows());
            let xs = x.narrow(0, r0, mm);
            let xh = emp(&[mm, self.k], Kind::Half);
            let part = emp(&[s as i64, mm, self.n], Kind::Float);
            ffi::exl3_had_in(&xs, &self.suh, &xh, mm, self.k);
            ffi::exl3_gemv(&xh, &self.tr, &part, mm, self.k, self.n, self.bits, s);
            ffi::exl3_finish(&part, s, &self.svh, &y.narrow(0, r0, mm), mm, self.n);
            r0 += mm;
        }
        y
    }
    /// Many rows: decode the inner weight to fp16 once, tensor-core GEMM, Hadamards on both sides. Inside a
    /// layer-major prefill (INNER cache on) the decoded weight is kept for the layer's other sub-chunks.
    fn inner_w(&self, fold: bool) -> Tensor {
        INNER.with(|c| {
            let mut c = c.borrow_mut();
            let key = (self.tr.data_ptr() as usize, fold);
            if let Some(map) = c.as_mut() {
                if let Some(t) = map.get(&key) { return t.shallow_clone(); }
            }
            let w = if fold {
                let wt = emp(&[self.n, self.k], Kind::Half);
                ffi::exl3_fold(&self.tr, &self.suh, &self.svh, self.k, self.n, self.bits, &wt);
                wt
            } else {
                let inner = emp(&[self.k, self.n], Kind::Half);
                ffi::exl3_reconstruct(&self.tr, &inner, self.k, self.n, self.bits);
                inner
            };
            if let Some(map) = c.as_mut() { map.insert(key, w.shallow_clone()); }
            w
        })
    }
    fn fwd_big(&self, x: &Tensor) -> Tensor {
        let m = x.size()[0];
        // M9 (Qwen4, BF16-projection models with EXL3 linears): fp32 GEMM output (QWEN4_EXL3_PF16=1, read per call: the
        // Qwen3.8 form below, fp16 GEMM output)
        if cfg::get().linear == cfg::LinearFormat::Bf16 && std::env::var("QWEN4_EXL3_PF16").as_deref() != Ok("1") { return self.fwd_big32(x); }
        if fold_on() {
            // y = x @ W: fp16 x (as given, or converted once here), fp32 out, no Hadamard passes
            let inner = self.inner_w(true);
            let x16 = if x.kind() == Kind::Half { x.contiguous() } else { x.to_kind(Kind::Half) };
            let y = emp(&[m, self.n], Kind::Float);
            ffi::lt_mm16(&x16, &inner, &y);
            return y;
        }
        self.finish_big(&self.big_part(x, None))
    }
    /// M9 many-row form for Qwen4: xh = fp16(had128(x * suh)) (as the decode GEMV), part = xh @ inner in fp32 (cuBLASLt,
    /// fp16 operands: the codebook values and xh exactly, fp32 accumulation and output), y = had128(part) * svh.
    fn fwd_big32(&self, x: &Tensor) -> Tensor {
        let m = x.size()[0];
        let x = if x.kind() == Kind::Float && x.stride()[1] == 1 { x.shallow_clone() } else { x.to_kind(Kind::Float).contiguous() };
        let xh = emp(&[m, self.k], Kind::Half);
        ffi::exl3_had_in(&x, &self.suh, &xh, m, self.k);
        let part = emp(&[m, self.n], Kind::Float);
        ffi::lt_mm16(&xh, &self.inner_t_cached(), &part);
        let y = emp(&[m, self.n], Kind::Float);
        ffi::exl3_finish(&part, 1, &self.svh, &y, m, self.n);
        y
    }
    /// inner^T [N, K] fp16, kept in the layer's INNER cache (key: trellis address + 1).
    fn inner_t_cached(&self) -> Tensor {
        INNER.with(|c| {
            let mut c = c.borrow_mut();
            let key = (self.tr.data_ptr() as usize + 1, false);
            if let Some(t) = c.as_ref().and_then(|m| m.get(&key)) { return t.shallow_clone(); }
            let w = self.inner_t();
            if let Some(map) = c.as_mut() { map.insert(key, w.shallow_clone()); }
            w
        })
    }
    /// The unfinished many-row product had128(x * suh) @ inner (fp16 [M, N]); `xh`: the input transform if done already.
    fn big_part(&self, x: &Tensor, xh: Option<Tensor>) -> Tensor {
        let m = x.size()[0];
        let xh = xh.unwrap_or_else(|| { let xh = emp(&[m, self.k], Kind::Half); ffi::exl3_had_in(x, &self.suh, &xh, m, self.k); xh });
        xh.matmul(&self.inner_w(false))
    }
    /// y = had128(part) * svh (fp32)
    fn finish_big(&self, part: &Tensor) -> Tensor {
        let m = part.size()[0];
        let y = emp(&[m, self.n], Kind::Float);
        if std::env::var("QWEN_EXL3_FIN_F32").as_deref() == Ok("1") {   // A/B: convert the GEMM output first
            ffi::exl3_finish(&part.to_kind(Kind::Float), 1, &self.svh, &y, m, self.n);
        } else {
            ffi::exl3_finish_h(part, &self.svh, &y, m, self.n);
        }
        y
    }
    /// Output columns [c0, c0 + nc) (multiples of 128) of the many-row form: x [M, K] fp32 -> [M, nc] fp32.
    pub fn fwd_cols(&self, x: &Tensor, c0: i64, nc: i64) -> Tensor {
        let m = x.size()[0];
        let tr = self.tr.narrow(1, c0 / 16, nc / 16).contiguous();
        let inner = emp(&[self.k, nc], Kind::Half);
        ffi::exl3_reconstruct(&tr, &inner, self.k, nc, self.bits);
        let xh = emp(&[m, self.k], Kind::Half);
        ffi::exl3_had_in(x, &self.suh, &xh, m, self.k);
        let part = xh.matmul(&inner);
        let y = emp(&[m, nc], Kind::Float);
        ffi::exl3_finish_h(&part, &self.svh.narrow(0, c0, nc).contiguous(), &y, m, nc);
        y
    }
    pub fn tensors(&self) -> [&Tensor; 3] { [&self.tr, &self.suh, &self.svh] }
}

/// Decode linears with the same input in three launches (QWEN_EXL3_MULTI=0, read per call: one at a time; bitwise equal
/// either way). Returns (the input, the outputs); flags as ffi::exl3_multi (silu: the first output is silu(a) * b).
fn exl3_multi(lins: &[&Exl3], inp: &MixIn, flags: i32) -> (Tensor, Vec<Tensor>) {
    let (x, mix, mixed) = match inp {
        MixIn::Ready(x) => (Some(x), None, x.shallow_clone()),
        MixIn::Lazy { g, n, mixed } => (None, Some((g, n)), mixed.shallow_clone()),
    };
    let (m, k) = (mixed.size()[0], lins[0].k);
    let ml: Vec<ffi::MultiLin> = lins.iter().map(|l| {
        let s = l.slices();
        ffi::MultiLin { suh: &l.suh, tr: &l.tr, svh: &l.svh, bits: l.bits, s, xh: emp(&[m, k], Kind::Half), part: emp(&[s as i64, m, l.n], Kind::Float),
                        y: emp(&[m, l.n], Kind::Float) }
    }).collect();
    ffi::exl3_multi(x, mix, mix.is_some().then_some(&mixed), m, k, &ml, flags);
    (mixed, ml.into_iter().map(|l| l.y).collect())
}
/// A projection (GDN qkv / z / out, QSA q / k / v / o / indexer, shared expert, lm_head, MTP fc) in its checkpoint's format
/// (cfg::LinearFormat). Call sites use `fwd` / `lin_multi`; the EXL3-only fusions (one input transform for several linears,
/// finishes fused into their consumers) check `exl3()` and otherwise take the generic path, so a format plugs in here
/// without touching them.
pub enum Linear {
    /// Qwen3.8: EXL3 trellis
    Exl3(Exl3),
    /// Qwen4 (FP8 checkpoint): plain BF16 W [N, K] as stored, exact BF16 GEMV (shim/bf16_gemv.cu).
    Bf16(Bf16Lin),
}
/// BF16 linear W [N, K] (checkpoint orientation), y = x W^T with the weights exact and x (fp32) carried exactly (three
/// bf16 terms per element, shim/bf16_gemv.cu), fp32 accumulation: the products of the fp32 reference up to summation
/// order. Decode / verify rows (<= DEC_ROWS) take this GEMV; more rows (prefill) the GEMM of shim/bf16_gemm.cu (bf16_terms).
/// The weight stream is the kernel's `Src` policy: a C12-coded copy (shim/c12*.cuh, bit-exact) replaces only that.
/// M5a: `c12` is the load-time C12 coding of w (crate::c12::encode_parts: m8, e4, eb, escape ptr / col / val; shim/c12.cuh) read by
/// the decode GEMV instead of w (12 instead of 16 bits per weight; decoded to the same BF16 operands: bitwise the BF16 path, L0;
/// load-time bit-exact check with the GEMV's own decoder); prefill GEMMs keep reading w. `cnt`: the GEMV's K-slice counters.
/// `cn`: rows the C12 copy covers (trailing all-zero padding rows, e.g. the router's, are left out: escapes only; their outputs
/// are not written by the C12 GEMV and have no readers).
pub struct Bf16Lin { w: Tensor, n: i64, k: i64, tag: String, c12: Option<[Tensor; 6]>, cn: i64, cnt: Tensor }
/// QWEN4_C12 (read at load): tag prefixes whose BF16 linears get a C12 copy ("all", "0" = none; comma list, e.g.
/// "gdn,qsa,hc,shared,head"). Default C12_DEFAULT (same-process A/B): every class except HC (HC down
/// 260 x 8192 read as C12 was 0.45 ms / token slower end to end, HC up neutral; the small k/v/idx/shared/router/a|b neutral).
pub const C12_DEFAULT: &str = "gdn,qsa,shared,router,ple,head,mtp";
fn c12_scope(tag: &str) -> bool {
    let v = std::env::var("QWEN4_C12").unwrap_or_else(|_| C12_DEFAULT.to_string());
    match v.as_str() { "0" | "" => false, "all" | "1" => true, _ => v.split(',').any(|p| !p.is_empty() && tag.starts_with(p)) }
}
thread_local! {
    /// C12 load totals: (weights, coded bytes incl. escapes, escapes, tensors)
    static C12_STATS: std::cell::Cell<(i64, i64, i64, i64)> = const { std::cell::Cell::new((0, 0, 0, 0)) };
}
/// Totals of the C12 copies made so far (weights, coded bytes, escapes, tensors).
pub fn c12_stats() -> (i64, i64, i64, i64) { C12_STATS.with(|c| c.get()) }
/// C12 coding of a BF16 W [n, k] for the decode GEMV, or None when the format does not take it (k % 128, a row whose largest
/// exponent is below 15). Rows are padded to a multiple of 16 with copies of the last row (the encoder's row granularity; the
/// GEMV reads rows < n only). Every weight is decoded back with the GEMV's decoder and compared bit for bit (asserted).
fn c12_code(w: &Tensor, n: i64, k: i64) -> Option<[Tensor; 6]> {
    if k % 128 != 0 { return None; }
    let pad = (16 - n % 16) % 16;
    let src = if pad > 0 { Tensor::cat(&[w.shallow_clone(), w.narrow(0, n - 1, 1).expand([pad, k], false)], 0).contiguous() } else { w.shallow_clone() };
    let c = crate::c12::encode_parts(&src);
    drop(src);
    if c[2].narrow(0, 0, n).min().int64_value(&[]) < 15 { return None; }
    let bad = ffi::bf16_c12_verify(w, &c, n, k);
    assert_eq!(bad, 0, "C12: {bad} of {} decoded weights differ from the BF16 source [{n}, {k}]", n * k);
    let esc = c[3].int64_value(&[n]);
    let bytes: i64 = c.iter().map(|t| t.numel() as i64 * t.kind().elt_size_in_bytes() as i64).sum();
    C12_STATS.with(|s| { let (a, b, e, t) = s.get(); s.set((a + n * k, b + bytes, e + esc, t + 1)); });
    Some(c)
}
impl HeadFp8 {
    fn build(l: &Bf16Lin) -> Self {
        let (v, k) = (l.n, l.k);
        let q = emp(&[v, k], Kind::Uint8);
        let sc = emp(&[v], Kind::Float);
        let b = emp(&[v, 2], Kind::Float);
        ffi::head_fp8_encode(&l.w, v, k, &q, &sc, &b);
        eprintln!("[qwen] output head: FP8 copy for the coarse pass ({:.2} GB, QWEN4_HEAD={})", (v * k) as f64 / 1e9, head_mode());
        HeadFp8 { q, sc, b, cert: Tensor::zeros([DEC_ROWS], (Kind::Int, Device::Cuda(0))), guard: Tensor::zeros([1], (Kind::Int, Device::Cuda(0))) }
    }
}
/// QWEN4_GEMV (read per call, i.e. at graph capture): "v1" = the M2b single-linear GEMV with its separate K-slice sum kernel (A/B);
/// "single" = one launch per linear; default: the grouped launch with the slice sum fused (bitwise equal). QWEN4_GEMV_ORDER=given:
/// jobs in call order (default: smallest weight first). QWEN4_C12_OFF=1 (read per call): the BF16 rows even
/// where a C12 copy exists (same-process A/B).
fn gemv_v1() -> bool { std::env::var("QWEN4_GEMV").as_deref() == Ok("v1") }
/// QWEN4_GEMV_PDL=1 (read per call): the grouped GEMV launched with PDL (weight prefetch over the previous kernel's tail).
fn gemv_pdl() -> bool { std::env::var("QWEN4_GEMV_PDL").as_deref() == Ok("1") }
fn c12_off() -> bool { std::env::var("QWEN4_C12_OFF").as_deref() == Ok("1") }
/// QWEN4_C12_SKIP (read per call): tag prefixes whose C12 copies are not read (per-class same-process A/B).
fn c12_skip(tag: &str) -> bool { std::env::var("QWEN4_C12_SKIP").is_ok_and(|v| v.split(',').any(|p| !p.is_empty() && tag.starts_with(p))) }
/// BF16 terms of the fp32 activations in the many-row GEMM (shim/bf16_gemm.cu) of the linear tagged `tag`: QWEN_BF16_TERMS
/// (read per call) = "<default>[,<tag prefix>=<n>...]", e.g. "2,hc=3" (the last matching prefix wins; '/' also separates, for
/// qwen-gen's QWEN_TAIL_ARMS lists). 3 = exact operands
/// (the decode GEMV's numerics up to summation order), 2 = hi + lo (2^-17 relative), 1 = x rounded to bf16 (lossy, L3).
/// Default: PREFILL_TERMS_DEFAULT.
pub const PREFILL_TERMS_DEFAULT: i32 = 2;
pub fn bf16_terms(tag: &str) -> i32 {
    let v = std::env::var("QWEN_BF16_TERMS").unwrap_or_else(|_| "1,hc=2".to_string());
    let mut n = PREFILL_TERMS_DEFAULT;
    for (i, item) in v.split([',', '/']).filter(|s| !s.is_empty()).enumerate() {
        match item.split_once('=') {
            Some((k, t)) if tag.starts_with(k) => n = t.parse().expect("QWEN_BF16_TERMS"),
            None if i == 0 => n = item.parse().expect("QWEN_BF16_TERMS"),
            _ => {}
        }
    }
    assert!((1..=3).contains(&n), "QWEN_BF16_TERMS: 1..3");
    n
}
/// Role of a projection in QWEN_BF16_TERMS (gdn_qkv, gdn_z, gdn_out, qsa_q, qsa_kv, qsa_o, qsa_idx, shared, head, mtp, ..).
fn lin_tag(key: &str) -> String {
    let last = key.rsplit('.').next().unwrap_or(key);
    let role = match last {
        "in_proj_qkv" => "gdn_qkv", "in_proj_z" => "gdn_z", "out_proj" => "gdn_out", "q_proj" => "qsa_q", "k_proj" | "v_proj" => "qsa_kv",
        "o_proj" => "qsa_o", "index_qk_proj" => "qsa_idx", "lm_head" => "head", "fc_embedding" | "fc_hidden" => "mtp",
        _ if key.contains("shared_expert") => "shared", _ => last,
    };
    if key.starts_with("mtp.") && role != "mtp" { format!("mtp_{role}") } else { role.to_string() }
}
/// M5b diagnostic (QWEN_BF16_LO8=1, read per call; precision study only, slow): the lo term of a T = 2 prefill GEMM as an FP8 x FP8
/// product would compute it -- lo = x - bf16(x) and W each rounded to e4m3 with one fp32 scale per 128-wide k group (amax / 448), the
/// products summed in fp32 -- while the hi term stays the exact bf16 GEMM. Emulated with torch fp32 ops (no TF32).
fn fq_e4m3(v: &Tensor) -> Tensor {
    let (r, k) = (v.size()[0], v.size()[1]);
    let g = v.view([r, k / 128, 128]);
    let s = (g.abs().amax([2].as_slice(), true) / 448.0).clamp_min(1e-30);
    let a = &g / &s;
    // e4m3: 3 mantissa bits, normals from 2^-6, subnormal step 2^-9; RN-even via round(); |a| <= 448 by construction
    let e = a.abs().clamp_min(1e-30).log2().floor().clamp_min(-6.0);
    let step = (e - 3.0).exp2();
    ((a / &step).round() * &step * &s).view([r, k])
}
fn lo8_on() -> bool { std::env::var("QWEN_BF16_LO8").as_deref() == Ok("1") }
static LO8_W: std::sync::Mutex<Vec<(usize, Tensor)>> = std::sync::Mutex::new(Vec::new());
impl Bf16Lin {
    /// y = bf16 GEMM of hi = bf16(x) + fp32 (e4m3(lo) @ e4m3(W)^T) (see fq_e4m3)
    fn fwd_lo8(&self, x: &Tensor) -> Tensor {
        let m = x.size()[0];
        let x = Self::gemv_input(x);
        let planes = emp(&[1, m, self.k], Kind::BFloat16);
        ffi::bf16_split(&x, m, self.k, 1, &planes);
        let y = emp(&[m, self.n], Kind::Float);
        ffi::bf16_gemm_planes(&planes, m, self.k, &self.w, self.n, &y, 1);
        let lo = &x - planes.get(0).to_kind(Kind::Float);
        let key = self.w.data_ptr() as usize;
        let w8 = {
            let mut c = LO8_W.lock().unwrap();
            match c.iter().find(|(k, _)| *k == key) { Some((_, t)) => t.shallow_clone(), None => {
                let t = fq_e4m3(&self.w.to_kind(Kind::Float));
                c.push((key, t.shallow_clone()));
                t
            } }
        };
        y + fq_e4m3(&lo).matmul(&w8.tr())
    }
    fn load(ck: &Checkpoint, key: &str) -> Self {
        let w = ck.get(&format!("{key}.weight"));
        assert_eq!(w.kind(), Kind::BFloat16, "{key}: BF16 weight expected");
        Self::new(w, &lin_tag(key))
    }
    /// `new` without a C12 copy (M9: an EXL3 linear's BF16 prefill weight; only many-row GEMMs read it).
    fn new_plain(w: Tensor, tag: &str) -> Self {
        let (n, k) = (w.size()[0], w.size()[1]);
        Bf16Lin { cnt: Tensor::zeros([(n + 127) / 128], (Kind::Int, Device::Cuda(0))), w: w.contiguous(), n, k, tag: tag.to_string(), c12: None, cn: n }
    }
    fn new(w: Tensor, tag: &str) -> Self {
        assert_eq!(w.kind(), Kind::BFloat16);
        let s = w.size();
        assert!(s.len() == 2 && s[1] % 32 == 0, "BF16 linear {s:?}: K must be a multiple of 32");
        let w = w.contiguous();
        // trailing all-zero rows (padding)
        let nz = w.ne(0).any_dim(1, false).to_kind(Kind::Int).nonzero();
        let cn = if nz.size()[0] == 0 { s[0] } else { nz.int64_value(&[nz.size()[0] - 1, 0]) + 1 };
        let c12 = if c12_scope(tag) && cn > 0 { c12_code(&w.narrow(0, 0, cn), cn, s[1]) } else { None };
        Bf16Lin { cnt: Tensor::zeros([(s[0] + 127) / 128], (Kind::Int, Device::Cuda(0))), w, n: s[0], k: s[1], tag: tag.to_string(), c12, cn }
    }
    /// The grouped GEMV's job for output y (rows of stride y.stride(0)).
    fn job(&self, y: &Tensor) -> ffi::GemvJob {
        let nul = std::ptr::null();
        let (w, e4, eb, ep, ec, ev, n) = match (&self.c12, c12_off() || c12_skip(&self.tag)) {
            (Some(c), false) => (c[0].data_ptr() as *const _, c[1].data_ptr() as *const _, c[2].data_ptr() as *const _, c[3].data_ptr() as *const _,
                                 c[4].data_ptr() as *const _, c[5].data_ptr() as *const _, self.cn),
            _ => (self.w.data_ptr() as *const _, nul, nul, nul, nul, nul, self.n),
        };
        ffi::GemvJob { w, e4, eb, ep, ec, ev, y: y.data_ptr(), ldy: y.stride()[0], cnt: self.cnt.data_ptr(), n: n as i32, k: self.k as i32 }
    }
    /// Decode rows (<= DEC_ROWS) of several linears on one fp32 input x [M, K] (row-contiguous, 16-byte aligned rows): one grouped
    /// launch per <= 6 of them (QWEN4_GEMV=v1: one GEMV each).
    fn gemv_rows(lins: &[&Bf16Lin], x: &Tensor) -> Vec<Tensor> {
        let m = x.size()[0];
        let ys: Vec<Tensor> = lins.iter().map(|l| emp(&[m, l.n], Kind::Float)).collect();
        if gemv_v1() {
            for (l, y) in lins.iter().zip(&ys) {
                let ws = emp(&[ffi::bf16_ws_bytes(m, l.n, l.k)], Kind::Uint8);
                ffi::bf16_gemv(x, m, &l.w, l.k, l.n, y, &ws);
            }
            return ys;
        }
        // QWEN4_GEMV=single (read per call): one grouped launch per linear (A/B of the grouping)
        let per = if std::env::var("QWEN4_GEMV").as_deref() == Ok("single") { 1 } else { 6 };
        // jobs in the grid: the small ones first (their latency-bound blocks start before the large weight streams)
        let mut ord: Vec<usize> = (0..lins.len()).collect();
        if std::env::var("QWEN4_GEMV_ORDER").as_deref() != Ok("given") { ord.sort_by_key(|&i| lins[i].n * lins[i].k); }
        for c in ord.chunks(per) {
            let jobs: Vec<ffi::GemvJob> = c.iter().map(|&i| lins[i].job(&ys[i])).collect();
            ffi::bf16_gemv_multi(x, m, &jobs, gemv_pdl());
        }
        ys
    }
    /// Decode rows of this linear on silu(g) * u (g, u [M, K] fp32, same row stride), the product formed while loading.
    fn fwd_gated(&self, g: &Tensor, u: &Tensor) -> Tensor {
        let m = g.size()[0];
        assert!(m <= DEC_ROWS && g.size()[1] == self.k && u.size() == g.size() && g.stride()[1] == 1 && u.stride()[1] == 1);
        let y = emp(&[m, self.n], Kind::Float);
        ffi::bf16_gemv_multi_gu(g, u, m, &[self.job(&y)]);
        y
    }
    /// x as the GEMV takes it: fp32, unit column stride, 16-byte aligned rows (else a contiguous fp32 copy)
    fn gemv_input(x: &Tensor) -> Tensor {
        if x.kind() == Kind::Float && x.stride()[1] == 1 && x.stride()[0] % 4 == 0 && x.data_ptr() as usize % 16 == 0 { x.shallow_clone() }
        else { x.to_kind(Kind::Float).contiguous() }
    }
    /// x [M, K] fp32 -> [M, N] fp32: decode rows (<= DEC_ROWS) the exact GEMV, more rows (prefill) the GEMM with
    /// bf16_terms(tag) activation terms (the same weights, no derived copy).
    fn fwd(&self, x: &Tensor) -> Tensor {
        let m = x.size()[0];
        assert_eq!(x.size()[1], self.k, "BF16 linear input width");
        let x = Self::gemv_input(x);
        if m > DEC_ROWS {
            if lo8_on() && bf16_terms(&self.tag) == 2 && self.tag != "head" && !self.tag.starts_with("mtp") { return self.fwd_lo8(&x); }
            let y = emp(&[m, self.n], Kind::Float);
            let terms = bf16_terms(&self.tag);
            let planes = emp(&[terms as i64, m, self.k], Kind::BFloat16);
            ffi::bf16_split(&x, m, self.k, terms, &planes);
            ffi::bf16_gemm_planes(&planes, m, self.k, &self.w, self.n, &y, terms);
            return y;
        }
        Self::gemv_rows(&[self], &x).pop().unwrap()
    }
}
impl Bf16Lin {
    /// Many rows (> DEC_ROWS) of several linears on the same input x [M, K] fp32: one split into bf16 planes for all of them
    /// (when their QWEN_BF16_TERMS agree; else each its own), then one GEMM each. Per linear the same result as `fwd`.
    fn fwd_many(lins: &[&Bf16Lin], x: &Tensor) -> Vec<Tensor> {
        let m = x.size()[0];
        if m <= DEC_ROWS {
            let k = lins[0].k;
            assert!(lins.iter().all(|l| l.k == k) && x.size()[1] == k);
            return Self::gemv_rows(lins, &Self::gemv_input(x));
        }
        let terms: Vec<i32> = lins.iter().map(|l| bf16_terms(&l.tag)).collect();
        if terms.iter().any(|&t| t != terms[0]) || x.kind() != Kind::Float || x.stride()[1] != 1 || lo8_on() {
            return lins.iter().map(|l| l.fwd(x)).collect();
        }
        let k = lins[0].k;
        assert!(lins.iter().all(|l| l.k == k) && x.size()[1] == k);
        let planes = emp(&[terms[0] as i64, m, k], Kind::BFloat16);
        ffi::bf16_split(x, m, k, terms[0], &planes);
        Self::fwd_many_planes(lins, &planes, m, terms[0])
    }
    /// GEMM directly on pre-split BF16 planes [terms, m, k] produced by a fused upstream kernel.
    fn fwd_planes(&self, planes: &Tensor, m: i64, terms: i32) -> Tensor {
        let y = emp(&[m, self.n], Kind::Float);
        ffi::bf16_gemm_planes(planes, m, self.k, &self.w, self.n, &y, terms);
        y
    }
    fn fwd_many_planes(lins: &[&Bf16Lin], planes: &Tensor, m: i64, terms: i32) -> Vec<Tensor> {
        lins.iter().map(|l| l.fwd_planes(planes, m, terms)).collect()
    }
}
/// fuse producer-side BF16 plane splits (hc_mid2, hca_mix, gdn_onorm, qsa_attn_flb, moe_silu_mul)
/// and zero-copy layer_attn output slices; bitwise equal to separate split_kernel (QWEN4_PF_FUSE_SPLIT=0 disables).
fn pf_fuse_split() -> bool { std::env::var("QWEN4_PF_FUSE_SPLIT").as_deref() != Ok("0") }
/// The BF16 forms of `lins` if all are BF16 (Linear::Bf16 or a BF16 F16Lin).
fn bf16_all<'a>(lins: &[Option<&'a Bf16Lin>]) -> Option<Vec<&'a Bf16Lin>> { lins.iter().copied().collect() }
impl Linear {
    fn bf(&self) -> Option<&Bf16Lin> { match self { Linear::Bf16(l) => Some(l), _ => None } }
    /// Whether the checkpoint has the linear `key` in a format this enum takes.
    pub fn present(ck: &Checkpoint, key: &str) -> bool { ck.has(&format!("{key}.trellis")) || ck.has(&format!("{key}.weight")) }
    /// EXL3 if the checkpoint has its trellis, else BF16. M9 (Qwen4): a trellis shadows the same-named BF16 `.weight`; with
    /// QWEN4_PREFILL_W=bf16 (read at load) that weight is kept for prefill rows (Exl3::pf; not for lm_head / MTP).
    pub fn load(ck: &Checkpoint, key: &str) -> Self {
        if ck.has(&format!("{key}.trellis")) {
            let mut x = Exl3::load(ck, key);
            if cfg::get().linear == cfg::LinearFormat::Bf16 {
                exl3_count_add();
                if prefill_w_bf16() && key != "lm_head" && !key.starts_with("mtp.") && ck.has(&format!("{key}.weight")) {
                    x.pf = Some(Bf16Lin::new_plain(ck.get(&format!("{key}.weight")), &lin_tag(key)));
                    PF_LINEARS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            Linear::Exl3(x)
        } else { Linear::Bf16(Bf16Lin::load(ck, key)) }
    }
    /// The BF16 form for `r` rows: a BF16 linear, or an EXL3 linear's prefill copy for more than DEC_ROWS rows (QWEN4_PREFILL_W=bf16).
    fn bfr(&self, r: i64) -> Option<&Bf16Lin> {
        match self { Linear::Bf16(l) => Some(l), Linear::Exl3(x) if r > DEC_ROWS => x.pf.as_ref(), _ => None }
    }
    /// The EXL3 form for `r` rows (None where the prefill copy takes them).
    fn exr(&self, r: i64) -> Option<&Exl3> {
        match self { Linear::Exl3(x) if !(r > DEC_ROWS && x.pf.is_some()) => Some(x), _ => None }
    }
    /// Output features
    pub fn n(&self) -> i64 { match self { Linear::Exl3(l) => l.n, Linear::Bf16(l) => l.n } }
    pub fn exl3(&self) -> Option<&Exl3> { match self { Linear::Exl3(l) => Some(l), _ => None } }
    /// x [M, K] (fp32, row-contiguous) -> [M, N] fp32
    pub fn fwd(&self, x: &Tensor) -> Tensor {
        match self {
            Linear::Exl3(l) => match (&l.pf, x.size()[0] > DEC_ROWS) { (Some(b), true) => b.fwd(x), _ => l.fwd(x) },
            Linear::Bf16(l) => l.fwd(x),
        }
    }
    /// Output columns [c0, c0 + nc) of many rows (see Exl3::fwd_cols).
    pub fn fwd_cols(&self, x: &Tensor, c0: i64, nc: i64) -> Tensor {
        match self { Linear::Exl3(l) => l.fwd_cols(x, c0, nc), Linear::Bf16(l) => l.fwd(x).narrow(1, c0, nc) }
    }
}
/// The EXL3 forms of `lins` if all are EXL3.
fn exl3_all<'a>(lins: &[&'a Linear]) -> Option<Vec<&'a Exl3>> { lins.iter().map(|l| l.exl3()).collect() }
/// `exl3_all` for `r` rows (Linear::exr).
fn exl3_all_r<'a>(lins: &[&'a Linear], r: i64) -> Option<Vec<&'a Exl3>> { lins.iter().map(|l| l.exr(r)).collect() }
/// M9: Qwen4 linears loaded as EXL3 (load-time report and stats `config.backbone`)
static EXL3_LINEARS: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
fn exl3_count_add() { EXL3_LINEARS.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
/// QWEN4_PREFILL_W (read at load; M9): "bf16" (default) = prefill rows (> DEC_ROWS) through the shadowed BF16 weights (Exl3::pf, the
/// exact BF16 GEMM; only where the checkpoint keeps them), decode / verify rows through the trellis; "exl3" = prefill through the
/// trellis weights too (Exl3::fwd_big32). Measured: same prefill speed, same acceptance, long-prompt
/// tails KL(F8||) -0.0034 +- 0.0005 with bf16; +2.7 GiB resident.
pub fn prefill_w_bf16() -> bool { std::env::var("QWEN4_PREFILL_W").as_deref() != Ok("exl3") }
/// EXL3 linears that carry a BF16 prefill weight (load-time report)
static PF_LINEARS: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
/// `exl3_multi` for any linears: all EXL3 -> exl3_multi itself, else one forward each on the mixed input (flags & 1: the
/// first output becomes silu(first) * second).
fn lin_multi(lins: &[&Linear], inp: &MixIn, flags: i32) -> (Tensor, Vec<Tensor>) {
    if let Some(ex) = exl3_all(lins) { return exl3_multi(&ex, inp, flags); }
    let x = inp.mixed();
    let mut ys: Vec<Tensor> = match bf16_all(&lins.iter().map(|l| l.bf()).collect::<Vec<_>>()) {
        Some(b) => Bf16Lin::fwd_many(&b, &x),
        None => lins.iter().map(|l| l.fwd(&x)).collect(),
    };
    if flags & 1 != 0 {
        let h = emp(&[x.size()[0], ys[0].size()[1]], Kind::Float);
        ffi::moe_silu_mul(&ys[0], &ys[1], &h);
        ys[0] = h;
    }
    (x, ys)
}
/// Many-row linears on one fp32 input: one input-transform launch for all (QWEN_PREFILL_HAD_MULTI=0, read per call: one
/// each; bitwise equal), then the GEMMs; returns the unfinished products (see Exl3::big_part).
fn big_parts(lins: &[&Exl3], x: &Tensor) -> Vec<Tensor> {
    if lins.len() == 1 || std::env::var("QWEN_PREFILL_HAD_MULTI").as_deref() == Ok("0") { return lins.iter().map(|l| l.big_part(x, None)).collect(); }
    let m = x.size()[0];
    let xh: Vec<Tensor> = lins.iter().map(|l| emp(&[m, l.k], Kind::Half)).collect();
    ffi::exl3_had_multi(x, &lins.iter().map(|l| &l.suh).collect::<Vec<_>>(), &xh.iter().collect::<Vec<_>>());
    lins.iter().zip(xh).map(|(l, h)| l.big_part(x, Some(h))).collect()
}
/// Prefill chunks whose projections' finishes are fused into their consumers (QWEN_PREFILL_FIN_SPLIT=1, read per call: off)
/// (M9: never for Qwen4: its EXL3 linears take the fp32-output many-row form, Exl3::fwd_big32, whose consumers are the generic ones)
fn fin_fuse(r: i64) -> bool {
    r > BIG_ROWS && !fold_on() && cfg::get().linear != cfg::LinearFormat::Bf16 && std::env::var("QWEN_PREFILL_FIN_SPLIT").as_deref() != Ok("1")
}

/// Whether rows r take exl3_multi (decode rows; QWEN_EXL3_MULTI=0 read per call)
/// QWEN_MOE_ROUTE_SIDE=1 / QWEN_GDN_AB_SIDE=1 (off; read per call, i.e. at graph capture; L0, schedule only): in the
/// decode multi path the small latency-bound F16 gemvs (MoE router + top-k, GDN a/b) run on a pool side stream forked
/// right after the shared input transform, next to the bandwidth-bound EXL3 gemvs on the main stream.
/// Only engine kernels run on the side stream (no cuBLAS: F16Lin takes its gemv for <= dec_rows rows).
/// 2026-10-08 same-process A/B: outputs identical, round time unchanged within noise, so off.
fn side_on(var: &str) -> bool { std::env::var(var).as_deref() == Ok("1") }
extern "C" { fn rs_stream_set(i: i32) -> i32; fn rs_stream_join(n: i32) -> i32; }
fn on_side(side: bool) { if side { assert_eq!(unsafe { rs_stream_set(0) }, 0, "side stream"); } }
fn on_main(side: bool) { if side { assert_eq!(unsafe { rs_stream_set(-1) }, 0, "main stream"); } }
fn join_side(side: bool) { if side { assert_eq!(unsafe { rs_stream_join(1) }, 0, "side join"); } }
fn multi_on(r: i64) -> bool { r <= dec_rows() && std::env::var("QWEN_EXL3_MULTI").as_deref() != Ok("0") }

/// A block input: the mixed rows, or (decode rows) the HC mix operands g, n [R, 10240] whose mix the first consumer's input
/// transform computes into `mixed` (QWEN_MIX_LAZY=0, read per call: always mixed first).
pub enum MixIn { Ready(Tensor), Lazy { g: Tensor, n: Tensor, mixed: Tensor } }
impl MixIn {
    /// The mixed rows (mixing now if lazy).
    fn ready(self) -> Tensor {
        match self {
            MixIn::Ready(x) => x,
            MixIn::Lazy { g, n, mixed } => { ffi::hc_mix2(&g, &n, &mixed, mixed.size()[0]); mixed }
        }
    }
    fn rows(&self) -> i64 { match self { MixIn::Ready(x) => x.size()[0], MixIn::Lazy { mixed, .. } => mixed.size()[0] } }
    /// The mixed rows without consuming the input (mixing now if lazy).
    fn mixed(&self) -> Tensor {
        match self {
            MixIn::Ready(x) => x.shallow_clone(),
            MixIn::Lazy { g, n, mixed } => { ffi::hc_mix2(g, n, mixed, mixed.size()[0]); mixed.shallow_clone() }
        }
    }
}

/// QWEN_Q8_DENSE=1 (L3, lossy): Q8 copies of the F16 dense weights (HC, router, PLE / GDN a,b projections) for
/// decode / verify rows; QWEN_Q8_OFF=1 (read per call, i.e. at graph capture) falls back to F16 for A/B.
fn q8_dense() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("QWEN_Q8_DENSE").as_deref() == Ok("1"))
}

/// Plain F16 linear (checkpoint orientation W [N, K]): skinny kernel for <= 16 rows, tensor-core GEMM above.
/// Qwen4 (cfg::LinearFormat::Bf16, BF16 checkpoint tensors): these small dense weights (HC, router + shared gate, GDN a/b,
/// PLE key/value) stay BF16 and take the exact BF16 GEMV (`bf`): converting them to F16 would flush 0.08..3.6% of their
/// elements into F16 subnormals (some to zero), and HC is the model's most sensitive part.
/// `ex` (M9, Qwen4): the linear as EXL3 (checkpoint trellis; PLE key / value projections), see `F16Lin::load`.
pub struct F16Lin { w: Tensor, n: i64, k: i64, q8: Option<(Tensor, Tensor)>, cnt: Tensor, bf: Option<Bf16Lin>, ex: Option<Exl3> }
impl F16Lin {
    /// `tag` (hc_down, hc_up, router, gdn_ab, ple) selects the Q8 copy with QWEN_Q8_SCOPE (comma list, default all)
    fn tagged(w: Tensor, tag: &str) -> Self {
        let s = w.size();
        if w.kind() == Kind::BFloat16 && cfg::get().linear == cfg::LinearFormat::Bf16 {
            return F16Lin { w: Tensor::empty([0], (Kind::Half, Device::Cuda(0))), n: s[0], k: s[1], q8: None,
                            cnt: Tensor::empty([0], (Kind::Int, Device::Cuda(0))), bf: Some(Bf16Lin::new(w, tag)), ex: None };
        }
        let w = w.to_kind(Kind::Half).contiguous();
        let scope = std::env::var("QWEN_Q8_SCOPE").ok();
        let in_scope = scope.as_deref().map_or(true, |v| v.split(',').any(|t| t == tag));
        let q8 = (q8_dense() && in_scope && s[1] % 64 == 0).then(|| {
            let q = emp(&[s[0], s[1]], Kind::Int8);
            let sc = emp(&[s[0], s[1] / 64], Kind::Float);
            ffi::q8_encode(&w, s[0], s[1], &q, &sc);
            (q, sc)
        });
        F16Lin { w, n: s[0], k: s[1], q8, cnt: Tensor::zeros([(s[0] + 3) / 4 + 1], (Kind::Int, Device::Cuda(0))), bf: None, ex: None }
    }
    /// `key`'s linear: EXL3 if the checkpoint has its trellis (Qwen4 only, M9), else `tagged` on its `.weight`.
    fn load(ck: &Checkpoint, key: &str, tag: &str) -> Self {
        if cfg::get().linear == cfg::LinearFormat::Bf16 && ck.has(&format!("{key}.trellis")) {
            let x = Exl3::load(ck, key);
            exl3_count_add();
            return F16Lin { w: Tensor::empty([0], (Kind::Half, Device::Cuda(0))), n: x.n, k: x.k, q8: None,
                            cnt: Tensor::empty([0], (Kind::Int, Device::Cuda(0))), bf: None, ex: Some(x) };
        }
        Self::tagged(ck.get(&format!("{key}.weight")), tag)
    }
    fn bf(&self) -> Option<&Bf16Lin> { self.bf.as_ref() }
    /// BF16 weight without a C12 copy (M9 stage C: an EXL3 HC site's BF16 prefill weights)
    fn plain(w: Tensor, tag: &str) -> Self {
        let s = w.size();
        F16Lin { w: Tensor::empty([0], (Kind::Half, Device::Cuda(0))), n: s[0], k: s[1], q8: None,
                 cnt: Tensor::empty([0], (Kind::Int, Device::Cuda(0))), bf: Some(Bf16Lin::new_plain(w, tag)), ex: None }
    }
    /// No weight (M9 stage C: an EXL3 HC site without BF16 prefill weights; never called)
    fn none() -> Self {
        F16Lin { w: Tensor::empty([0], (Kind::Half, Device::Cuda(0))), n: 0, k: 0, q8: None, cnt: Tensor::empty([0], (Kind::Int, Device::Cuda(0))), bf: None, ex: None }
    }
    /// x [M, K] fp32 (row-contiguous) -> [M, N] fp32
    fn fwd(&self, x: &Tensor) -> Tensor {
        if let Some(b) = &self.bf { return b.fwd(x); }
        if let Some(e) = &self.ex { return e.fwd(x); }
        let m = x.size()[0];
        if m > dec_rows() { return x.to_kind(Kind::Half).matmul(&self.w.tr()).to_kind(Kind::Float); }
        if let (Some((q, sc)), true) = (&self.q8, m <= MAX_ROWS) {
            if std::env::var("QWEN_Q8_OFF").as_deref() != Ok("1") {
                let y = emp(&[m, self.n], Kind::Float);
                let ws = emp(&[ffi::q8_ws_bytes(m, self.n, self.k)], Kind::Uint8);
                ffi::q8_gemv(x, m, q, sc, self.k, self.n, &y, &ws);
                return y;
            }
        }
        let y = emp(&[m, self.n], Kind::Float);
        let ws = emp(&[ffi::f16_ws_bytes(m, self.n, self.k)], Kind::Uint8);
        // QWEN_F16_FUSED=1 (read per call; off, no faster): the slice sum in the gemv's last blocks
        if std::env::var("QWEN_F16_FUSED").as_deref() == Ok("1") { ffi::f16_gemv_c(x, m, &self.w, self.k, self.n, &y, &ws, &self.cnt); }
        else { ffi::f16_gemv(x, m, &self.w, self.k, self.n, &y, &ws); }
        y
    }
}

/// `bf` (Qwen4): the down / up weights stay BF16 and every row count takes the fp32 v2 kernels (norm, mid2, mix2) around
/// the BF16 linears (decode rows: exact GEMV; prefill rows: GEMM with QWEN_BF16_TERMS tags hc_down / hc_up); the many-row
/// paths with F16 operands (prefill: hc_norm_h, mix_tail, hc_upmix) are Qwen3.8-only.
/// `x` (M9 stage C, Qwen4): the site's down / up as EXL3 (checkpoint `{key}.input_mix_weight_{down,up}.trellis`): decode / verify
/// rows take the fused EXL3 kernels (mix_x), other rows the unfused EXL3 form (mix_xg) unless the shadowed BF16 originals are
/// loaded for prefill (QWEN4_PREFILL_W=bf16, `has_bf`): then prefill rows keep the BF16 path above.
pub struct Hc { w1: Tensor, w: Tensor, up: Tensor, inject: bool, down_l: F16Lin, up_l: F16Lin, rk: i64, bf: bool, hcnt: Tensor, x: Option<HcX>, has_bf: bool }
/// EXL3 HC weights (M9 stage C): down [4 D -> RK], up [RK -> 4 D]; the inject rows [4, 4 D] stay BF16 (`inj` for the fused
/// norm kernel, `inj_l` the same rows as a linear for the unfused form; None for the final mixer).
pub struct HcX { down: Exl3, up: Exl3, inj: Option<Tensor>, inj_l: Option<Bf16Lin> }
/// QWEN4_HCX_FUSE=0 (read per call, i.e. at graph capture): decode rows of EXL3 HC through the unfused form (A/B).
fn hcx_fuse() -> bool { std::env::var("QWEN4_HCX_FUSE").as_deref() != Ok("0") }
impl Hc {
    fn load(ck: &Checkpoint, key: &str, inject: bool) -> Self {
        if cfg::get().linear == cfg::LinearFormat::Bf16 && ck.has(&format!("{key}.input_mix_weight_down.trellis")) { return Self::load_x(ck, key, inject); }
        let w1 = f32(&ck.get(&format!("{key}.hc_norm.weight"))) + 1.0;
        let mut w = ck.get(&format!("{key}.input_mix_weight_down.weight"));
        if inject { w = Tensor::cat(&[w, ck.get(&format!("{key}.block_inject_weight.weight"))], 0); }
        let bf = cfg::get().linear == cfg::LinearFormat::Bf16;
        let kind = if bf { Kind::BFloat16 } else { Kind::Half };
        let w = w.to_kind(kind).contiguous();
        let up = ck.get(&format!("{key}.input_mix_weight_up.weight")).to_kind(kind).contiguous();
        let rk = up.size()[1];
        assert_eq!((rk, up.size()[0]), (cfg::get().hc_rank, H * cfg::d()), "{key}: HC up shape");
        let hcnt = Tensor::zeros([16], (Kind::Int, Device::Cuda(0)));
        Hc { w1, down_l: F16Lin::tagged(w.shallow_clone(), "hc_down"), up_l: F16Lin::tagged(up.shallow_clone(), "hc_up"), w, up, inject, rk, bf, hcnt,
             x: None, has_bf: false }
    }
    /// M9 stage C: the EXL3 HC site (see `Hc`).
    fn load_x(ck: &Checkpoint, key: &str, inject: bool) -> Self {
        let (f, rk) = (H * cfg::d(), cfg::get().hc_rank);
        let down = Exl3::load(ck, &format!("{key}.input_mix_weight_down"));
        let up = Exl3::load(ck, &format!("{key}.input_mix_weight_up"));
        assert!(down.k == f && down.n == rk && up.k == rk && up.n == f, "{key}: EXL3 HC shapes {}x{} / {}x{}", down.k, down.n, up.k, up.n);
        exl3_count_add();
        exl3_count_add();
        let w1 = f32(&ck.get(&format!("{key}.hc_norm.weight"))) + 1.0;
        let inj = inject.then(|| ck.get(&format!("{key}.block_inject_weight.weight")).to_kind(Kind::BFloat16).contiguous());
        let inj_l = inj.as_ref().map(|t| Bf16Lin::new_plain(t.shallow_clone(), "hc_inject"));
        let hcnt = Tensor::zeros([16], (Kind::Int, Device::Cuda(0)));
        let x = Some(HcX { down, up, inj: inj.as_ref().map(|t| t.shallow_clone()), inj_l });
        let dk = format!("{key}.input_mix_weight_down.weight");
        if prefill_w_bf16() && ck.has(&dk) {
            // prefill rows: the shadowed BF16 originals through the BF16 path (no C12 copies: decode rows never read them)
            let mut w = ck.get(&dk);
            if let Some(t) = &inj { w = Tensor::cat(&[w.to_kind(Kind::BFloat16), t.shallow_clone()], 0); }
            let w = w.to_kind(Kind::BFloat16).contiguous();
            let upw = ck.get(&format!("{key}.input_mix_weight_up.weight")).to_kind(Kind::BFloat16).contiguous();
            PF_LINEARS.fetch_add(2, std::sync::atomic::Ordering::Relaxed);
            return Hc { w1, down_l: F16Lin::plain(w.shallow_clone(), "hc_down"), up_l: F16Lin::plain(upw.shallow_clone(), "hc_up"), w, up: upw, inject,
                        rk, bf: true, hcnt, x, has_bf: true };
        }
        let e = || Tensor::empty([0], (Kind::BFloat16, Device::Cuda(0)));
        Hc { w1, down_l: F16Lin::none(), up_l: F16Lin::none(), w: e(), up: e(), inject, rk, bf: true, hcnt, x, has_bf: false }
    }
    /// M9 stage C, decode / verify rows (<= DEC_ROWS) of an EXL3 HC site: five launches (shim/qwen_hcx.cu).
    fn mix_x(&self, hx: &HcX, x: &Tensor, apply: Option<(&Tensor, &Tensor)>) -> (Option<Tensor>, Tensor) {
        let (r, f) = (x.size()[0], H * cfg::d());
        // QWEN4_HCX_CHECK=1 (eager runs only): the unfused form on a copy of the input, max differences printed
        if std::env::var("QWEN4_HCX_CHECK").as_deref() == Ok("1") {
            let xc = x.copy();
            let (pg, mg) = self.mix_xg(hx, &xc, apply);
            let (pf, mf) = { std::env::set_var("QWEN4_HCX_CHECK", "0"); let v = self.mix_x(hx, x, apply); std::env::set_var("QWEN4_HCX_CHECK", "1"); v };
            let rel = |a: &Tensor, b: &Tensor| f64::try_from((a - b).abs().max()).unwrap() / f64::try_from(b.abs().max()).unwrap().max(1e-30);
            eprintln!("[hcx] r={r} mixed rel {:.3e} x rel {:.3e} post rel {:.3e}", rel(&mf, &mg), rel(x, &xc),
                      match (&pf, &pg) { (Some(a), Some(b)) => rel(a, b), _ => 0.0 });
            return (pf, mf);
        }
        let post = self.inject.then(|| emp(&[r, H], Kind::Float));
        let n = emp(&[r, f], Kind::Float);
        let xh = emp(&[r, f], Kind::Half);
        let injp = emp(&[r, H, 4], Kind::Float);
        ffi::hcx_norm(x, apply, &self.w1, &hx.down.suh, hx.inj.as_ref(), &n, &xh, &injp, r);
        // QWEN4_HCX_S=down,up (read per call): K slices of the two gemvs (tuning)
        let ov: Vec<i32> = std::env::var("QWEN4_HCX_S").ok().map(|v| v.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or_default();
        let s = ov.first().copied().unwrap_or(32);   // down 4 D -> RK: 32 slices (16 k-tiles each; the general rule's 16: +0.5 ms per step)
        let part = emp(&[s as i64, r, hx.down.n], Kind::Float);
        ffi::exl3_gemv(&xh, &hx.down.tr, &part, r, hx.down.k, hx.down.n, hx.down.bits, s);
        let xh2 = emp(&[r, self.rk], Kind::Half);
        ffi::hcx_mid(&part, s, &hx.down.svh, &hx.up.suh, &injp, &xh2, post.as_ref(), r);
        let s2 = ov.get(1).copied().unwrap_or_else(|| hx.up.slices());
        let part2 = emp(&[s2 as i64, r, hx.up.n], Kind::Float);
        ffi::exl3_gemv(&xh2, &hx.up.tr, &part2, r, hx.up.k, hx.up.n, hx.up.bits, s2);
        let mixed = emp(&[r, cfg::d()], Kind::Float);
        ffi::hcx_upmix(&part2, s2, &hx.up.svh, &n, &mixed, r);
        (post, mixed)
    }
    /// M9 stage C, any rows of an EXL3 HC site, unfused: norm, down (Exl3::fwd) and inject (BF16) into d, mid2, up, mix2.
    fn mix_xg(&self, hx: &HcX, x: &Tensor, apply: Option<(&Tensor, &Tensor)>) -> (Option<Tensor>, Tensor) {
        let (r, f) = (x.size()[0], H * cfg::d());
        let post = self.inject.then(|| emp(&[r, H], Kind::Float));
        let n = emp(&[r, f], Kind::Float);
        match apply {
            Some((po, y)) => ffi::hc_apply_norm(x, po, y, &self.w1, &n, r),
            None => ffi::hc_norm(x, r, &self.w1, &n),
        }
        let d = emp(&[r, self.rk + H], Kind::Float);
        d.narrow(1, 0, self.rk).copy_(&hx.down.fwd(&n));
        if let Some(l) = &hx.inj_l { d.narrow(1, self.rk, H).copy_(&l.fwd(&n)); }
        let t = emp(&[r, self.rk], Kind::Float);
        ffi::hc_mid2(&d, &t, post.as_ref(), r, self.inject);
        let g = hx.up.fwd(&t);
        let mixed = emp(&[r, cfg::d()], Kind::Float);
        ffi::hc_mix2(&g, &n, &mixed, r);
        (post, mixed)
    }
    /// X [R, 4, 2560] -> (post [R, 4] if inject, mixed [R, 2560])
    fn mix(&self, x: &Tensor) -> (Option<Tensor>, Tensor) { self.mix_after(x, None) }

    /// `mix`, optionally preceded by the residual update X += post * y of the previous site (prefill rows: fused with
    /// this site's norm, bitwise equal to hc_apply + mix)
    fn mix_after(&self, x: &Tensor, apply: Option<(&Tensor, &Tensor)>) -> (Option<Tensor>, Tensor) {
        self.mix_after_into(x, apply, None)
    }
    /// prefill BF16 HC writing `mixed` directly as `out_terms` BF16 planes [out_terms, R, D]
    /// (bitwise mix_after + bf16_split; returns None when not applicable).
    fn mix_after_planes(&self, x: &Tensor, apply: Option<(&Tensor, &Tensor)>, out_terms: i32) -> Option<(Option<Tensor>, Tensor)> {
        let r = x.size()[0];
        if r <= DEC_ROWS || !self.bf || (self.x.is_some() && !self.has_bf) || out_terms < 1 || out_terms > 2
           || !pf_fuse_split() || crate::ablate::clamp().is_some()
           || std::env::var("QWEN_HC_PLANES").as_deref() == Ok("0")
           || std::env::var("QWEN_HC_UPMIX").as_deref() == Ok("0") {
            return None;
        }
        let (down, up) = (self.down_l.bf()?, self.up_l.bf()?);
        let ut = bf16_terms(&up.tag);
        if ut < 1 || ut > 2 { return None; }
        let post = self.inject.then(|| emp(&[r, H], Kind::Float));
        let terms = bf16_terms(&down.tag);
        let sc = emp(&[r * H], Kind::Float);
        let d = emp(&[r, down.n], Kind::Float);
        if terms <= 2 && std::env::var("QWEN_HC_NORMDOWN").as_deref() != Ok("0") {
            ffi::bf16_hc_norm_down(x, apply, &self.w1, cfg::d(), r, &sc, &down.w, down.n, &d, terms);
        } else {
            let planes = emp(&[terms as i64, r, H * cfg::d()], Kind::BFloat16);
            ffi::hc_norm_p(x, apply, &self.w1, &planes, &sc, r, terms);
            ffi::bf16_gemm_planes(&planes, r, down.k, &down.w, down.n, &d, terms);
        }
        let tp = emp(&[ut as i64, r, self.rk], Kind::BFloat16);
        ffi::hc_mid2_planes(&d, &tp, post.as_ref(), r, self.inject, ut);
        let out_planes = emp(&[out_terms as i64, r, cfg::d()], Kind::BFloat16);
        ffi::bf16_gemm_hcmix_planes(&tp, r, self.rk, &up.w, cfg::d(), x, &sc, &self.w1, &out_planes, ut, out_terms);
        Some((post, out_planes))
    }
    fn mix_after_into(&self, x: &Tensor, apply: Option<(&Tensor, &Tensor)>, out: Option<(&Tensor, &Tensor)>) -> (Option<Tensor>, Tensor) {
        let (post, mixed) = self.mix_after_into_raw(x, apply, out);
        if let Some(cl) = crate::ablate::clamp() { cl.apply_input(&self.w1, &mixed); }
        (post, mixed)
    }
    fn mix_after_into_raw(&self, x: &Tensor, apply: Option<(&Tensor, &Tensor)>, out: Option<(&Tensor, &Tensor)>) -> (Option<Tensor>, Tensor) {
        let r = x.size()[0];
        if let Some(hx) = &self.x {
            if r <= DEC_ROWS && hcx_fuse() { return self.mix_x(hx, x, apply); }
            if r <= DEC_ROWS || !self.has_bf { return self.mix_xg(hx, x, apply); }
        }
        if self.bf {
            // BF16 HC (Qwen4), any row count: the fp32 v2 kernels with the BF16 GEMV (decode rows) / GEMM (prefill rows) in
            // between; no fp16 operands anywhere (the Qwen3.8 prefill forms below round n and t to fp16)
            assert!(std::env::var("QWEN_HC_V1").is_err(), "QWEN_HC_V1: not with BF16 HC weights");
            let post = self.inject.then(|| out.map(|(p, _)| p.shallow_clone()).unwrap_or_else(|| emp(&[r, H], Kind::Float)));
            let mixed = out.map(|(_, m)| m.shallow_clone()).unwrap_or_else(|| emp(&[r, cfg::d()], Kind::Float));
            // prefill rows: the norm writes the down GEMM's bf16 planes directly and the mix recomputes n from x (no fp32 n
            // [R, 4 D]: per row 32 KB written, read by a split and by the mix, saved); bitwise equal to the form below
            // (QWEN_HC_PLANES=0, read per call: that form)
            if r > DEC_ROWS && std::env::var("QWEN_HC_PLANES").as_deref() != Ok("0") {
                let (down, up) = (self.down_l.bf().unwrap(), self.up_l.bf().unwrap());
                let terms = bf16_terms(&down.tag);
                let sc = emp(&[r * H], Kind::Float);
                let d = emp(&[r, down.n], Kind::Float);
                // M5b: the norm's planes formed inside the down GEMM (no [terms, R, 4 D] bf16 planes in memory; bitwise;
                // QWEN_HC_NORMDOWN=0 read per call: norm_p + GEMM)
                if terms <= 2 && std::env::var("QWEN_HC_NORMDOWN").as_deref() != Ok("0") {
                    ffi::bf16_hc_norm_down(x, apply, &self.w1, cfg::d(), r, &sc, &down.w, down.n, &d, terms);
                } else {
                    let planes = emp(&[terms as i64, r, H * cfg::d()], Kind::BFloat16);
                    ffi::hc_norm_p(x, apply, &self.w1, &planes, &sc, r, terms);
                    ffi::bf16_gemm_planes(&planes, r, down.k, &down.w, down.n, &d, terms);
                }
                // M5b: the up GEMM fused with the mix (g [R, 4 D] never stored; bitwise the split form,
                // QWEN_HC_UPMIX=0 read per call)
                let ut = bf16_terms(&up.tag);
                if ut <= 2 && std::env::var("QWEN_HC_UPMIX").as_deref() != Ok("0") {
                    let tp = emp(&[ut as i64, r, self.rk], Kind::BFloat16);
                    if pf_fuse_split() {
                        ffi::hc_mid2_planes(&d, &tp, post.as_ref(), r, self.inject, ut);
                    } else {
                        let t = emp(&[r, self.rk], Kind::Float);
                        ffi::hc_mid2(&d, &t, post.as_ref(), r, self.inject);
                        ffi::bf16_split(&t, r, self.rk, ut, &tp);
                    }
                    ffi::bf16_gemm_hcmix(&tp, r, self.rk, &up.w, cfg::d(), x, &sc, &self.w1, &mixed, ut);
                    return (post, mixed);
                }
                let t = emp(&[r, self.rk], Kind::Float);
                ffi::hc_mid2(&d, &t, post.as_ref(), r, self.inject);
                let g = up.fwd(&t);
                ffi::hc_mix2x(&g, x, &sc, &self.w1, &mixed, r);
                return (post, mixed);
            }
            let post = match self.mix_fused(x, apply, post) { Ok(v) => return v, Err(p) => p };
            let (post, g, n) = self.mix_parts(x, apply, post);
            ffi::hc_mix2(&g, &n, &mixed, r);
            return (post, mixed);
        }
        if r <= dec_rows() && std::env::var("QWEN_HC_V1").is_err() && apply.is_some() {
            let post = self.inject.then(|| emp(&[r, H], Kind::Float));
            let mixed = emp(&[r, cfg::d()], Kind::Float);
            let (post, g, n) = self.mix_parts(x, apply, post);
            ffi::hc_mix2(&g, &n, &mixed, r);
            return (post, mixed);
        }
        if let Some((post, y)) = apply {
            if r <= dec_rows() || std::env::var("QWEN_PREFILL_HC_TORCH").as_deref() == Ok("1")
               || std::env::var("QWEN_HC_APPLY_SPLIT").as_deref() == Ok("1") { ffi::hc_apply(x, post, y, r); }
            else {
                let mixed = emp(&[r, cfg::d()], Kind::Float);
                let post2 = self.inject.then(|| emp(&[r, H], Kind::Float));
                let nh = emp(&[r, H * cfg::d()], Kind::Half);
                let sc = emp(&[r * H], Kind::Float);
                ffi::hc_apply_norm_h(x, post, y, &self.w1, &nh, &sc, r);
                return self.mix_tail(x, nh, sc, post2, mixed);
            }
        }
        // prefill rows go through the v2 kernels too (L1: rounding only; 11% faster prefill and closer to the fp32
        // reference); QWEN_PREFILL_HC_TORCH=1: the former torch-op path
        if r > dec_rows() && std::env::var("QWEN_PREFILL_HC_TORCH").as_deref() == Ok("1") {
            let n = x * (x.square().mean_dim(-1, true, Kind::Float) + 1e-6).rsqrt() * self.w1.view([H, cfg::d()]);
            let d = n.flatten(1, 2).to_kind(Kind::Half).matmul(&self.w.tr()).to_kind(Kind::Float);
            let t = (d.narrow(1, 0, self.rk) / 4.0).silu().to_kind(Kind::Half);
            let g = t.matmul(&self.up.tr()).to_kind(Kind::Float).sigmoid().view([r, H, cfg::d()]);
            let mixed = (g * &n).mean_dim(1, false, Kind::Float).contiguous();
            let post = self.inject.then(|| ((d.narrow(1, self.rk, H) / 4.0).sigmoid() * 2.0).contiguous());
            return (post, mixed);
        }
        let mixed = emp(&[r, cfg::d()], Kind::Float);
        let post = self.inject.then(|| emp(&[r, H], Kind::Float));
        if r > dec_rows() {
            // prefill rows: fp16 matmul operands straight from the kernels (no fp32 n, no dtype conversions)
            let nh = emp(&[r, H * cfg::d()], Kind::Half);
            let sc = emp(&[r * H], Kind::Float);
            ffi::hc_norm_h(x, r, &self.w1, &nh, &sc);
            return self.mix_tail(x, nh, sc, post, mixed);
        }
        if r <= MAX_ROWS && std::env::var("QWEN_HC_V1").is_ok() {
            let ws = emp(&[ffi::hc_ws_bytes(r)], Kind::Uint8);
            ffi::hc_mix(x, r, &self.w1, &self.w, self.inject, &self.up, &mixed, post.as_ref(), &ws);
            return (post, mixed);
        }
        let (post, g, n) = self.mix_parts(x, None, post);
        ffi::hc_mix2(&g, &n, &mixed, r);
        (post, mixed)
    }

    /// M5b, decode rows of the BF16 HC: norm (fused with the previous site's apply), the down GEMV with mid2 in its slice sum, the
    /// up GEMV with the mix in its epilogue (d and g never stored; bitwise mix_parts + hc_mix2). None when not applicable
    /// (QWEN4_HC_FUSE=0 read per call, prefill rows, a C12-coded HC linear in use).
    fn mix_fused(&self, x: &Tensor, apply: Option<(&Tensor, &Tensor)>, post: Option<Tensor>) -> Result<(Option<Tensor>, Tensor), Option<Tensor>> {
        let r = x.size()[0];
        let (down, up) = match (self.bf, self.down_l.bf(), self.up_l.bf()) { (true, Some(d), Some(u)) => (d, u), _ => return Err(post) };
        if r > DEC_ROWS || std::env::var("QWEN4_HC_FUSE").as_deref() == Ok("0") { return Err(post); }
        fn use_c12(l: &Bf16Lin) -> Option<&[Tensor; 6]> { if !c12_off() && !c12_skip(&l.tag) { l.c12.as_ref() } else { None } }
        let n = emp(&[r, H * cfg::d()], Kind::Float);
        match apply {
            Some((po, y)) if std::env::var("QWEN_HC_APPLY_SPLIT").as_deref() != Ok("1") => ffi::hc_apply_norm(x, po, y, &self.w1, &n, r),
            Some((po, y)) => { ffi::hc_apply(x, po, y, r); ffi::hc_norm(x, r, &self.w1, &n); }
            None => ffi::hc_norm(x, r, &self.w1, &n),
        }
        let t = emp(&[r, self.rk], Kind::Float);
        ffi::bf16_hc_down(&n, r, &down.w, use_c12(down), down.n, down.k, self.rk, &t, post.as_ref(), &self.hcnt);
        let mixed = emp(&[r, cfg::d()], Kind::Float);
        ffi::bf16_hc_upmix(&t, r, &up.w, use_c12(up), cfg::d(), up.k, &n, &mixed);
        Ok((post, mixed))
    }

    /// Decode rows: norm, down, mid2, up; returns (post, g, n) (the mix itself left to the caller). `apply` (the previous
    /// site's residual update) is fused with the norm (QWEN_HC_APPLY_SPLIT=1, read per call: apply, then norm).
    fn mix_parts(&self, x: &Tensor, apply: Option<(&Tensor, &Tensor)>, post: Option<Tensor>) -> (Option<Tensor>, Tensor, Tensor) {
        let r = x.size()[0];
        let n = emp(&[r, H * cfg::d()], Kind::Float);
        match apply {
            Some((po, y)) if std::env::var("QWEN_HC_APPLY_SPLIT").as_deref() != Ok("1") => ffi::hc_apply_norm(x, po, y, &self.w1, &n, r),
            Some((po, y)) => { ffi::hc_apply(x, po, y, r); ffi::hc_norm(x, r, &self.w1, &n); }
            None => ffi::hc_norm(x, r, &self.w1, &n),
        }
        let d = self.down_l.fwd(&n);
        let t = emp(&[r, self.rk], Kind::Float);
        ffi::hc_mid2(&d, &t, post.as_ref(), r, self.inject);
        let g = self.up_l.fwd(&t);
        (post, g, n)
    }

    /// `mix_after` with the result as a block input: decode rows (v2 path) leave the mix to the consumer (MixIn::Lazy).
    fn mix_after_in(&self, x: &Tensor, apply: Option<(&Tensor, &Tensor)>) -> (Option<Tensor>, MixIn) {
        let r = x.size()[0];
        if r > dec_rows() || std::env::var("QWEN_HC_V1").is_ok() || self.x.is_some() {
            let (post, m) = self.mix_after(x, apply);
            return (post, MixIn::Ready(m));
        }
        let post = self.inject.then(|| emp(&[r, H], Kind::Float));
        let post = match self.mix_fused(x, apply, post) {
            Ok((p, m)) => {
                if let Some(cl) = crate::ablate::clamp() { cl.apply_input(&self.w1, &m); }
                return (p, MixIn::Ready(m));
            }
            Err(p) => p,
        };
        let (post, g, n) = self.mix_parts(x, apply, post);
        if std::env::var("QWEN_MIX_LAZY").as_deref() == Ok("0") || crate::ablate::clamp().is_some() {
            let mixed = emp(&[r, cfg::d()], Kind::Float);
            ffi::hc_mix2(&g, &n, &mixed, r);
            if let Some(cl) = crate::ablate::clamp() { cl.apply_input(&self.w1, &mixed); }
            return (post, MixIn::Ready(mixed));
        }
        (post, MixIn::Lazy { g, n, mixed: emp(&[r, cfg::d()], Kind::Float) })
    }
}

impl Hc {
    /// Prefill rows after the norm: fp16 matmuls, mid2h, mix2h.
    fn mix_tail(&self, x: &Tensor, nh: Tensor, sc: Tensor, post: Option<Tensor>, mixed: Tensor) -> (Option<Tensor>, Tensor) {
        let r = x.size()[0];
        let d = nh.matmul(&self.w.tr());
        let t = emp(&[r, self.rk], Kind::Half);
        ffi::hc_mid2h(&d, &t, post.as_ref(), r, self.inject);
        // up GEMM fused with the mix (g stays fp32 in registers: L1); QWEN_HC_UPMIX_SPLIT=1: cuBLAS g (fp16) + mix2h
        if std::env::var("QWEN_HC_UPMIX_SPLIT").as_deref() == Ok("1") {
            let g = t.matmul(&self.up.tr());
            ffi::hc_mix2h(&g, x, &sc, &self.w1, &mixed, r);
        } else {
            ffi::hc_upmix(&t, &self.up, x, &sc, &self.w1, &mixed, r);
        }
        (post, mixed)
    }
}

pub struct Gdn { qkv: Linear, z: Linear, o: Linear, ab: F16Lin, conv: Tensor, a_log: Tensor, dt_bias: Tensor, norm: Tensor }
impl Gdn {
    fn load(ck: &Checkpoint, key: &str) -> Self {
        let ab = Tensor::cat(&[ck.get(&format!("{key}.in_proj_a.weight")), ck.get(&format!("{key}.in_proj_b.weight"))], 0);
        Gdn { qkv: Linear::load(ck, &format!("{key}.in_proj_qkv")), z: Linear::load(ck, &format!("{key}.in_proj_z")),
              o: Linear::load(ck, &format!("{key}.out_proj")), ab: F16Lin::tagged(ab, "gdn_ab"),
              conv: ck.get(&format!("{key}.conv1d.weight")).contiguous(), a_log: ck.get(&format!("{key}.A_log")),
              dt_bias: ck.get(&format!("{key}.dt_bias")), norm: ck.get(&format!("{key}.norm.weight")) }
    }
}

pub struct Qsa { q: Linear, k: Linear, v: Linear, o: Linear, idx: Linear, qn: Tensor, kn: Tensor, iqn: Tensor, ikn: Tensor }
impl Qsa {
    fn load(ck: &Checkpoint, key: &str) -> Self {
        let e = |n: &str| Linear::load(ck, &format!("{key}.{n}"));
        let g = |n: &str| ck.get(&format!("{key}.{n}.weight"));
        Qsa { q: e("q_proj"), k: e("k_proj"), v: e("v_proj"), o: e("o_proj"), idx: e("indexer.index_qk_proj"),
              qn: g("q_norm"), kn: g("k_norm"), iqn: g("indexer.q_layernorm"), ikn: g("indexer.k_layernorm") }
    }
}

/// Routed experts of a MoE layer: the backend of the checkpoint's expert format (cfg::ExpertFormat). `run` takes the router's
/// top-k (idx / w [R, topk]) and adds the weighted sum of the picked experts' outputs to `add` (the shared expert) into out.
pub enum Experts {
    /// EXL3 trellis per expert (the shared moe_exl3.cuh, config moex::QwenMoe): tab [10, E] (rows 0..9: gate / up / down
    /// tensor pointers; row 9: each expert's trellis width), kmask the widths present
    Exl3 { tab: Tensor, kmask: i32, _experts: Vec<Exl3> },
    /// FP8 E4M3 with an F32 scale per 128 x 128 block (Qwen4's official FP8 checkpoint; shim/fp8_b128.cu): tab [6, E] device
    /// pointers (gate / up / down weights as stored [I, H] / [I, H] / [H, I], then their weight_scale_inv), pointing into the
    /// layer's loaded tensors (no copy); `keep` holds those.
    Fp8B128 { tab: Tensor, inter: i64, _keep: Vec<Tensor> },
}

/// Activation numerics of the FP8 experts (QWEN_FP8_ACT, read per call, i.e. at graph capture): `a16` (default) = W8A16, the
/// weights widened exactly, activations not quantized (golden arm F16); `a8` = W8A8, the official dynamic per-token-group-128
/// FP8 quantization of the expert inputs and of silu(gate) * up (golden arm F8). The default is to be settled by the KL data.
pub fn fp8_act_mode() -> i32 { if std::env::var("QWEN_FP8_ACT").as_deref() == Ok("a8") { 0 } else { 1 } }
impl Experts {
    fn load(ck: &Checkpoint, key: &str) -> Self {
        let e = cfg::get().experts as usize;
        // M12: per layer, EXL3 when the checkpoint has the experts' trellis tensors (Qwen4 X6 directories: the 40 layers' experts
        // shadow the official FP8 ones, which are not loaded; the MTP layer keeps FP8)
        let fmt = if ck.has(&format!("{key}.experts.0.gate_proj.trellis")) { cfg::ExpertFormat::Exl3 } else { cfg::get().experts_fmt };
        match fmt {
            cfg::ExpertFormat::Exl3 => {
                let mut experts = Vec::with_capacity(e * 3);
                // rows 0..9: tensor pointers (3 tensors x gate / up / down); row 9: each expert's trellis width (mixed-K kernels)
                let mut ptrs = vec![0i64; 10 * e];
                let mut kmask = 0i32;
                for ei in 0..e {
                    for (t, n) in ["gate", "up", "down"].iter().enumerate() {
                        let x = Exl3::load_k(ck, &format!("{key}.experts.{ei}.{n}_proj"), cfg::get().arch != cfg::Arch::Qwen4);
                        assert_eq!(if t == 2 { x.k } else { x.n }, cfg::get().moe_inter, "{key}.experts.{ei}.{n}_proj: intermediate size");
                        for (j, ten) in x.tensors().iter().enumerate() { ptrs[(j * 3 + t) * e + ei] = ten.data_ptr() as i64; }
                        assert!(t == 0 || x.bits as i64 == ptrs[9 * e + ei], "expert {ei} of {key}: gate / up / down widths differ");
                        ptrs[9 * e + ei] = x.bits as i64;
                        kmask |= 1 << x.bits;
                        experts.push(x);
                    }
                }
                if cfg::get().arch == cfg::Arch::Qwen4 { EXL3_EXPERTS.fetch_add(3 * e as i64, std::sync::atomic::Ordering::Relaxed); }
                Experts::Exl3 { tab: Tensor::from_slice(&ptrs).view([10, e as i64]).to_device(Device::Cuda(0)), kmask, _experts: experts }
            }
            cfg::ExpertFormat::Fp8B128 => {
                let (h, i) = (cfg::d(), cfg::get().moe_inter);
                let mut keep = Vec::with_capacity(e * 6);
                let mut ptrs = vec![0i64; 6 * e];
                for ei in 0..e {
                    for (t, (n, shape)) in [("gate", [i, h]), ("up", [i, h]), ("down", [h, i])].iter().enumerate() {
                        let k = format!("{key}.experts.{ei}.{n}_proj");
                        let tr = &ck.tensors[&format!("{k}.weight")];
                        assert!(tr.dtype == "F8_E4M3" && tr.shape == shape.to_vec(), "{k}.weight: {} {:?}, want F8_E4M3 {shape:?}", tr.dtype, tr.shape);
                        let sr = &ck.tensors[&format!("{k}.weight_scale_inv")];
                        let ss = vec![(shape[0] + 127) / 128, (shape[1] + 127) / 128];
                        assert!(sr.dtype == "F32" && sr.shape == ss, "{k}.weight_scale_inv: {} {:?}, want F32 {ss:?}", sr.dtype, sr.shape);
                        let (w, sc) = (ck.get(&format!("{k}.weight")).contiguous(), ck.get(&format!("{k}.weight_scale_inv")).contiguous());
                        ptrs[t * e + ei] = w.data_ptr() as i64;
                        ptrs[(3 + t) * e + ei] = sc.data_ptr() as i64;
                        keep.push(w);
                        keep.push(sc);
                    }
                }
                Experts::Fp8B128 { tab: Tensor::from_slice(&ptrs).view([6, e as i64]).to_device(Device::Cuda(0)), inter: i, _keep: keep }
            }
        }
    }
    /// Device scratch of `run` for r rows and s K slices.
    fn ws(&self, r: i64, s: i32) -> Tensor {
        match self {
            Experts::Exl3 { .. } => emp(&[ffi::moe_ws_bytes(r, s)], Kind::Uint8),
            Experts::Fp8B128 { inter, .. } => {
                let c = cfg::get();
                let b = if r > DEC_ROWS { ffi::fp8_b128_moe_gemm_ws_bytes(r, c.topk, c.experts, cfg::d(), *inter) }
                        else { ffi::fp8_b128_moe_ws_bytes(r, c.topk, c.experts, cfg::d(), *inter) };
                emp(&[b], Kind::Uint8)
            }
        }
    }
    /// out [R, D] = add + sum_k w[r][k] * expert idx[r][k] (x[r]) (x [R, D] fp32, row stride free), s: K slices (decode rows).
    #[allow(clippy::too_many_arguments)]
    fn run(&self, x: &Tensor, r: i64, idx: &Tensor, w: &Tensor, add: Option<&Tensor>, out: &Tensor, ws: &Tensor, s: i32) {
        match self {
            Experts::Exl3 { tab, kmask, .. } => ffi::moe_experts(x, r, idx, w, tab, add, out, ws, s, *kmask),
            // decode rows: one weight pass for all rows (GEMV form); prefill rows: grouped GEMMs (the same per-row bits)
            Experts::Fp8B128 { tab, inter, .. } if r > DEC_ROWS => {
                let c = cfg::get();
                ffi::fp8_b128_moe_gemm(x, r, idx, w, c.topk, tab, c.experts, cfg::d(), *inter, add, out, fp8_act_mode(), ws)
            }
            Experts::Fp8B128 { tab, inter, .. } => {
                let c = cfg::get();
                ffi::fp8_b128_moe(x, r, idx, w, c.topk, tab, c.experts, cfg::d(), *inter, add, out, fp8_act_mode(), ws)
            }
        }
    }
}

/// M12: Qwen4 routed-expert linears loaded as EXL3 (X6; load-time report and stats `config.backbone.exl3_experts`)
static EXL3_EXPERTS: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
pub fn exl3_experts() -> i64 { EXL3_EXPERTS.load(std::sync::atomic::Ordering::Relaxed) }
impl Experts {
    /// The routed experts take the shared expert's sigmoid gate folded into their combine (`run_gate`): Qwen4's FP8 and EXL3 forms.
    fn gate_fold(&self) -> bool {
        match self { Experts::Fp8B128 { .. } => true, Experts::Exl3 { .. } => cfg::get().arch == cfg::Arch::Qwen4 }
    }
    /// out [R, D] = sum_k w[r][k] * expert idx[r][k] (x[r]) + sigmoid(gl[r, gcol]) * dd[r] (`run` with add = the gated shared
    /// expert, bitwise; no add buffer). FP8: the decode-row kernels up to DEC_ROWS rows, the grouped GEMMs above.
    #[allow(clippy::too_many_arguments)]
    fn run_gate(&self, x: &Tensor, r: i64, idx: &Tensor, w: &Tensor, gl: &Tensor, gcol: i64, dd: &Tensor, out: &Tensor, ws: &Tensor, s: i32) {
        let c = cfg::get();
        match self {
            Experts::Fp8B128 { tab, inter, .. } if r > DEC_ROWS =>
                ffi::fp8_b128_moe_gemm_gate(x, r, idx, w, c.topk, tab, c.experts, cfg::d(), *inter, gl, gcol, dd, out, fp8_act_mode(), ws),
            Experts::Fp8B128 { tab, inter, .. } =>
                ffi::fp8_b128_moe_gate(x, r, idx, w, c.topk, tab, c.experts, cfg::d(), *inter, gl, gcol, dd, out, fp8_act_mode(), ws),
            Experts::Exl3 { tab, kmask, .. } => ffi::moe_experts_gate(x, r, idx, w, tab, gl, gcol, dd, out, ws, s, *kmask),
        }
    }
}

thread_local! {
    /// the layer whose MoE routing the layer dump records (ldump)
    static DUMP_LAYER: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// MoE layer: router (+ shared-expert gate row) as one F16 GEMV, the shared expert, the routed experts.
/// `router_x`: the router as an EXL3 linear (checkpoint `<mlp>.gate.trellis`); `gate` then holds only the shared-expert gate
/// row (+ 3 zero rows) and router_logits concatenates the two into the usual [R, E + 4] logits.
pub struct Moe { gate: F16Lin, sh: [Linear; 3], experts: Experts, router_x: Option<Exl3> }
impl Moe {
    fn load(ck: &Checkpoint, key: &str) -> Self {
        let e = cfg::get().experts;
        let experts = Experts::load(ck, key);
        let sh = [Linear::load(ck, &format!("{key}.shared_expert.gate_proj")), Linear::load(ck, &format!("{key}.shared_expert.up_proj")),
                  Linear::load(ck, &format!("{key}.shared_expert.down_proj"))];
        assert_eq!(sh[0].n(), cfg::get().shared_inter, "{key}: shared expert intermediate size");
        // router rows 0..E, shared-expert gate row E, zero rows to a multiple of 4
        let sg = ck.get(&format!("{key}.shared_expert_gate.weight"));
        let pad = (4 - (e + 1) % 4) % 4;
        // Qwen4: BF16 as stored (F16Lin's exact BF16 form)
        let kind = if cfg::get().linear == cfg::LinearFormat::Bf16 { Kind::BFloat16 } else { Kind::Half };
        if cfg::get().linear == cfg::LinearFormat::Bf16 && ck.has(&format!("{key}.gate.trellis")) {
            let rx = Exl3::load(ck, &format!("{key}.gate"));
            assert_eq!((rx.n, rx.k), (e, cfg::d()), "{key}: router shape");
            exl3_count_add();
            let gate = Tensor::cat(&[sg.to_kind(kind), Tensor::zeros([pad, cfg::d()], (kind, Device::Cuda(0)))], 0);
            return Moe { gate: F16Lin::tagged(gate, "router"), sh, experts, router_x: Some(rx) };
        }
        let g = ck.get(&format!("{key}.gate.weight"));
        assert_eq!(g.size(), [e, cfg::d()], "{key}: router shape");
        let gate = Tensor::cat(&[g.to_kind(kind), sg.to_kind(kind), Tensor::zeros([pad, cfg::d()], (kind, Device::Cuda(0)))], 0);
        Moe { gate: F16Lin::tagged(gate, "router"), sh, experts, router_x: None }
    }
    /// Router + shared-expert gate logits [R, E + 4] (column E: the shared gate).
    fn router_logits(&self, x: &Tensor) -> Tensor {
        match &self.router_x {
            None => self.gate.fwd(x),
            Some(rx) => Tensor::cat(&[rx.fwd(x), self.gate.fwd(x)], 1),
        }
    }
    /// MoE on a block input: decode rows run the shared expert's gate / up first (one multi launch that also mixes the
    /// input), then the router on the mixed rows.
    fn fwd_in(&self, inp: MixIn) -> Tensor {
        let r = inp.rows();
        if !(multi_on(r) && std::env::var("QWEN_SHARED_UNFUSED").as_deref() != Ok("1")) { return self.fwd(&inp.ready()); }
        let [g, u, d] = &self.sh;
        let side = r <= dec_rows() && side_on("QWEN_MOE_ROUTE_SIDE");
        let (e, topk) = (cfg::get().experts, cfg::get().topk);
        let idx = emp(&[r, topk], Kind::Int);
        let w = emp(&[r, topk], Kind::Float);
        let gb = if side || self.router_x.is_some() { None } else { bf16_all(&[g.bf(), u.bf(), self.gate.bf()]) };
        // QWEN4_MOE_FUSE (read per call; default on, 0: the separate kernels): silu * up formed inside the shared down GEMV, the
        // shared expert's gate folded into the routed combine, grouping + x quantization in one launch (bitwise equal)
        let fuse = std::env::var("QWEN4_MOE_FUSE").as_deref() != Ok("0");
        if let (Some(b), true, true, Some(dl)) = (&gb, fuse, self.experts.gate_fold(), d.bf()) {
            let x = inp.mixed();
            let ys = Bf16Lin::fwd_many(b, &x);
            let gl = &ys[2];
            ffi::moe_route_ld(gl, r, &idx, &w);
            let dd = dl.fwd_gated(&ys[0], &ys[1]);
            let ws = self.experts.ws(r, 4);
            let out = emp(&[r, cfg::d()], Kind::Float);
            if let Some(i) = DUMP_LAYER.with(|d| d.get()) {
                ldump::put(&ldump::lname(i, "router_logits"), &gl.narrow(1, 0, e));
                ldump::put(&ldump::lname(i, "route"), &idx);
                ldump::put(&ldump::lname(i, "route_w"), &w);
            }
            let (idx, w) = moe_pad(idx, w);
            self.experts.run_gate(&x, r, &idx, &w, gl, e, &dd, &out, &ws, 4);
            return out;
        }
        // M9: EXL3 shared expert (decode rows) with FP8 experts: gate / up in one multi launch (silu * up in its finish), the
        // shared expert's gate folded into the routed combine as in the BF16 form above (QWEN4_MOE_FUSE=0: the separate kernels)
        if let (true, false, true, Some(_)) = (fuse, side, self.experts.gate_fold(), exl3_all(&[g, u, d])) {
            let (x, o) = lin_multi(&[g, u], &inp, 1);
            let gl = self.router_logits(&x);
            ffi::moe_route_ld(&gl, r, &idx, &w);
            let dd = d.fwd(&o[0]);
            let ws = self.experts.ws(r, 4);
            let out = emp(&[r, cfg::d()], Kind::Float);
            if let Some(i) = DUMP_LAYER.with(|d| d.get()) {
                ldump::put(&ldump::lname(i, "router_logits"), &gl.narrow(1, 0, e));
                ldump::put(&ldump::lname(i, "route"), &idx);
                ldump::put(&ldump::lname(i, "route_w"), &w);
            }
            let (idx, w) = moe_pad(idx, w);
            self.experts.run_gate(&x, r, &idx, &w, &gl, e, &dd, &out, &ws, 4);
            return out;
        }
        let (x, o, gl) = if let Some(b) = gb {
            // BF16 (Qwen4): the shared expert's gate / up and the router in one grouped GEMV launch
            let x = inp.mixed();
            let mut ys = Bf16Lin::fwd_many(&b, &x);
            let gl = ys.pop().unwrap();
            let h = emp(&[r, ys[0].size()[1]], Kind::Float);
            ffi::moe_silu_mul(&ys[0], &ys[1], &h);
            ffi::moe_route_ld(&gl, r, &idx, &w);
            (x, vec![h], gl)
        } else {
            let (x, o) = lin_multi(&[g, u], &inp, 1 | if side { 4 } else { 0 });
            // side stream: router logits + top-k on the mixed rows || main: shared gate/up gemv, finish, shared down
            on_side(side);
            let gl = self.router_logits(&x);
            ffi::moe_route_ld(&gl, r, &idx, &w);
            on_main(side);
            (x, o, gl)
        };
        let dd = d.fwd(&o[0]);
        let sh = emp(&[r, cfg::d()], Kind::Float);
        join_side(side);
        ffi::moe_gate_scale(&gl, e, &dd, &sh);
        let ws = self.experts.ws(r, 4);
        let out = emp(&[r, cfg::d()], Kind::Float);
        if let Some(i) = DUMP_LAYER.with(|d| d.get()) {
            ldump::put(&ldump::lname(i, "router_logits"), &gl.narrow(1, 0, e));
            ldump::put(&ldump::lname(i, "route"), &idx);
            ldump::put(&ldump::lname(i, "route_w"), &w);
        }
        let (idx, w) = moe_pad(idx, w);
        self.experts.run(&x, r, &idx, &w, Some(&sh), &out, &ws, 4);
        out
    }
    fn fwd(&self, x: &Tensor) -> Tensor {
        let r = x.size()[0];
        // QWEN_MOE_DUMP=n: write the input rows of the n-th prefill MoE call to /tmp/moe_x_<n>.f32 (kernel benchmarks)
        if r > MAX_ROWS {
            static CALLS: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
            let c = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if std::env::var("QWEN_MOE_DUMP").ok().and_then(|v| v.parse::<i64>().ok()) == Some(c) {
                let v: Vec<f32> = Vec::try_from(x.to_device(Device::Cpu).contiguous().view([-1])).unwrap();
                let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
                std::fs::write(format!("/tmp/moe_x_{c}.f32"), b).unwrap();
                eprintln!("[qwen] dumped MoE input {} x {} to /tmp/moe_x_{c}.f32", r, cfg::d());
            }
        }
        let [g, u, d] = &self.sh;
        // BF16 prefill rows: the router and the shared expert's gate / up share one split of x
        let many = match (r > DEC_ROWS && self.router_x.is_none(), bf16_all(&[self.gate.bf(), g.bfr(r), u.bfr(r)])) {
            (true, Some(b)) => Some(Bf16Lin::fwd_many(&b, &x.contiguous())),
            _ => None,
        };
        let gl = match &many { Some(v) => v[0].shallow_clone(), None => self.router_logits(x) };
        let (e, topk) = (cfg::get().experts, cfg::get().topk);
        let idx = emp(&[r, topk], Kind::Int);
        let w = emp(&[r, topk], Kind::Float);
        // decode rows: the shared expert's elementwise ops in two kernels and the router read in place (QWEN_SHARED_UNFUSED=1,
        // read at graph capture: the torch ops and a contiguous copy of the logits)
        // (BF16 projections, Qwen4: these kernels at any row count, no torch ops)
        // (M9: Qwen4's EXL3 shared experts too: their many-row form is the generic fp32 one)
        let bf = matches!(g, Linear::Bf16(_)) || cfg::get().linear == cfg::LinearFormat::Bf16;
        let shared = if (r <= dec_rows() || bf) && std::env::var("QWEN_SHARED_UNFUSED").as_deref() != Ok("1") {
            let (gg, uu) = match &many { Some(v) => (v[1].shallow_clone(), v[2].shallow_clone()), None => (g.fwd(x), u.fwd(x)) };
            let dd = match (r > DEC_ROWS && pf_fuse_split() && !lo8_on(), d.bfr(r)) {
                (true, Some(db)) if bf16_terms(&db.tag) <= 2 => {
                    let dt = bf16_terms(&db.tag);
                    let hp = emp(&[dt as i64, r, gg.size()[1]], Kind::BFloat16);
                    ffi::moe_silu_mul_planes(&gg, &uu, &hp, dt);
                    db.fwd_planes(&hp, r, dt)
                }
                _ => {
                    let h = emp(&[r, gg.size()[1]], Kind::Float);
                    ffi::moe_silu_mul(&gg, &uu, &h);
                    d.fwd(&h)
                }
            };
            // M5b, FP8 prefill rows: the shared expert's gate folded into the routed combine (no sh buffer, no gate_scale
            // kernel; bitwise; QWEN4_MOE_GATE_FOLD=0 read per call: the separate kernel)
            // (M12: Qwen4's EXL3 experts too)
            if r > DEC_ROWS && std::env::var("QWEN4_MOE_GATE_FOLD").as_deref() != Ok("0") && self.experts.gate_fold() {
                ffi::moe_route_ld(&gl, r, &idx, &w);
                let ws = self.experts.ws(r, 1);
                let out = emp(&[r, cfg::d()], Kind::Float);
                if let Some(i) = DUMP_LAYER.with(|d| d.get()) {
                    ldump::put(&ldump::lname(i, "router_logits"), &gl.narrow(1, 0, e));
                    ldump::put(&ldump::lname(i, "route"), &idx);
                    ldump::put(&ldump::lname(i, "route_w"), &w);
                }
                let (idx, w) = moe_pad(idx, w);
                self.experts.run_gate(x, r, &idx, &w, &gl, e, &dd, &out, &ws, 1);
                return out;
            }
            let sh = emp(&[r, cfg::d()], Kind::Float);
            ffi::moe_gate_scale(&gl, e, &dd, &sh);
            ffi::moe_route_ld(&gl, r, &idx, &w);
            sh
        } else if let (true, Some([g, u])) = (fin_fuse(r) && std::env::var("QWEN_PREFILL_SHARED_TORCH").as_deref() != Ok("1"),
                                              exl3_all_r(&[g, u], r).map(|v| [v[0], v[1]])) {
            // prefill: one input transform for gate / up, the elementwise ops in the decode kernels (the torch ops' expressions:
            // bitwise equal; QWEN_PREFILL_SHARED_TORCH=1: torch ops), the router read in place
            let p = big_parts(&[g, u], x);
            let (gg, uu) = (g.finish_big(&p[0]), u.finish_big(&p[1]));
            let h = emp(&[r, gg.size()[1]], Kind::Float);
            ffi::moe_silu_mul(&gg, &uu, &h);
            let dd = d.fwd(&h);
            let sh = emp(&[r, cfg::d()], Kind::Float);
            ffi::moe_gate_scale(&gl, e, &dd, &sh);
            ffi::moe_route_ld(&gl, r, &idx, &w);
            sh
        } else {
            let sh = (gl.narrow(1, e, 1).sigmoid() * d.fwd(&(g.fwd(x).silu() * u.fwd(x)))).contiguous();
            ffi::moe_route(&gl.narrow(1, 0, e).contiguous(), r, &idx, &w);
            sh
        };
        let s = if r > dec_rows() { 1 } else { 4 };
        let ws = self.experts.ws(r, s);
        let out = emp(&[r, cfg::d()], Kind::Float);
        if let Some(i) = DUMP_LAYER.with(|d| d.get()) {
            ldump::put(&ldump::lname(i, "router_logits"), &gl.narrow(1, 0, e));
            ldump::put(&ldump::lname(i, "route"), &idx);
            ldump::put(&ldump::lname(i, "route_w"), &w);
        }
        let (idx, w) = moe_pad(idx, w);
        self.experts.run(x, r, &idx, &w, Some(&shared), &out, &ws, s);
        out
    }
}

/// RAM tiers in front of the n-gram table (39 GB, mmapped: page cache / NVMe). Rows are 122 bytes and random, so a
/// 4 KiB page holds ~33 unrelated rows: per byte, a row-level cache keeps ~16x more useful rows than the page cache.
///   hot  : QWEN_NGRAM_HOT=<file from ngram_hot.py, e.g. models/ngram_hot_2m.bin> (off by default): the most frequent
///          rows on a corpus (2M rows, 244 MB: 65% of the accesses on unseen text), read at start-up
///   cache: QWEN_NGRAM_CACHE_MB (default 0 = off): rows read from the table at run time, 2-way set associative
/// Off by default: with the parallel table reads in `pack` a fully cold 12K-token prefill spends 0.21 s packing rows
/// (2.7% of it) and the tiers did not shorten that (0.25 s), at 0.75 GB of RAM. They cut SSD reads by 34-72%, which
/// helps only when the page cache is squeezed.
struct NgramTiers { hot_ids: Vec<u32>, hot: Vec<u8>, sets: usize, tags: Vec<[u32; 2]>, age: Vec<u8>, data: Vec<u8>, rb: usize,
                    stats: [u64; 4] }
impl NgramTiers {
    fn open(rb: usize) -> Self {
        let mut t = NgramTiers { hot_ids: vec![], hot: vec![], sets: 0, tags: vec![], age: vec![], data: vec![], rb, stats: [0; 4] };
        let path = std::env::var("QWEN_NGRAM_HOT").unwrap_or_default();
        if !path.is_empty() && path != "0" {
            if let Ok(b) = std::fs::read(&path) {
                assert!(&b[..4] == b"QNGH", "n-gram hot file magic");
                let n = u64::from_le_bytes(b[4..12].try_into().unwrap()) as usize;
                assert_eq!(u64::from_le_bytes(b[12..20].try_into().unwrap()) as usize, rb, "n-gram hot file row size");
                t.hot_ids = b[20..20 + 4 * n].chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                t.hot = b[20 + 4 * n..20 + 4 * n + n * rb].to_vec();
                eprintln!("[qwen] n-gram hot rows: {} ({:.0} MB) from {}", n, (n * rb) as f64 / 1e6, path);
            }
        }
        let mb: usize = std::env::var("QWEN_NGRAM_CACHE_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        t.sets = mb * 1_000_000 / rb / 2;
        if t.sets > 0 {
            t.tags = vec![[u32::MAX; 2]; t.sets];
            t.age = vec![0; t.sets];
            t.data = vec![0; t.sets * 2 * rb];
        }
        t
    }
    fn hot_row(&self, row: u32) -> Option<&[u8]> {
        self.hot_ids.binary_search(&row).ok().map(|i| &self.hot[i * self.rb..(i + 1) * self.rb])
    }
    fn set_of(&self, row: u32) -> usize { ((row as u64).wrapping_mul(0x9E3779B97F4A7C15) >> 32) as usize % self.sets }
    fn cached(&mut self, row: u32) -> Option<&[u8]> {
        if self.sets == 0 { return None; }
        let s = self.set_of(row);
        let w = self.tags[s].iter().position(|&t| t == row)?;
        self.age[s] = w as u8 ^ 1;   // the other way is the eviction candidate
        Some(&self.data[(s * 2 + w) * self.rb..(s * 2 + w + 1) * self.rb])
    }
    fn insert(&mut self, row: u32, src: &[u8]) {
        if self.sets == 0 { return; }
        let s = self.set_of(row);
        if self.tags[s].contains(&row) { return; }
        let w = self.age[s] as usize;
        self.tags[s][w] = row;
        self.age[s] = w as u8 ^ 1;
        self.data[(s * 2 + w) * self.rb..(s * 2 + w + 1) * self.rb].copy_from_slice(src);
    }
}

/// PLE block. The n-gram table is either Qwen3.8's EXL3 ring codec (mmapped, rows packed on the host: `pack_rows`) or the
/// official FP8 table (`fp8`: [rows, RD] e4m3 resident on the device, one global scale; per row the host only sends the
/// token and its two predecessors in the segment, 24 bytes, and the GPU hashes and gathers: Ple::ctx_at, ffi::ple_fp8_gather).
pub struct Ple {
    kp: F16Lin, vp: F16Lin, nk1: Tensor, nq1: Tensor, nc1: Tensor, conv: Tensor, bias: Tensor,
    mult: [i64; 3], off: Vec<i64>, size: Vec<i64>, hpn: usize, eos: i64, bits: i32, words: i64, table: (*const u8, usize),
    tiers: std::sync::Mutex<NgramTiers>, fp8: Option<(Tensor, f32)>,
    nvme: Option<(std::sync::Arc<super::ple_nvme::PleNvme>, f32)>,
}
/// Bytes per row of the official FP8 table's packed input (t0, t1, t2 as int64).
const PLE_CTX_BYTES: i64 = 24;
unsafe impl Send for Ple {}
unsafe impl Sync for Ple {}
impl Ple {
    fn load(ck: &Checkpoint, key: &str, eos: i64) -> Self {
        if ck.has(&format!("{key}.ple_embedding.layer_multipliers")) { return Self::load_fp8(ck, key, eos); }
        let pre = format!("{key}.ple_embedding.ngram_embedding.");
        let i64s = |n: &str| -> Vec<i64> { Vec::<i64>::try_from(ck.get_on(&format!("{pre}{n}"), Device::Cpu)).unwrap() };
        let (m, o, s) = (i64s("layer_multipliers"), i64s("head_offsets"), i64s("head_vocab_sizes"));
        // single tensor or row shards (load.rs row_table); K from the row width, 1 + RD K / 16 words, RD the head width
        // (exllamav3 ngram_codec.words_per_row; Qwen3.8, RD 160: NG4 41, NG6 61, NG8 81)
        let (nh, rd) = (cfg::get().ple_heads as usize, cfg::get().ple_head_dim);
        assert!(o.len() == nh && s.len() == nh, "{key}: {} n-gram heads, config has {nh}", o.len());
        let (tp, tlen, rows, words) = ck.row_table_random(&pre);
        assert!((words - 1) * 16 % rd == 0, "n-gram row width {words} is not 1 + {rd} K / 16");
        let bits = ((words - 1) * 16 / rd) as i32;
        assert!((1..=8).contains(&bits), "n-gram table K = {bits}");
        assert!(o[nh - 1] + s[nh - 1] <= rows, "n-gram heads address {} rows, table has {rows}", o[nh - 1] + s[nh - 1]);
        eprintln!("[qwen] n-gram table: {rows} rows, K = {bits}, {:.1} GB", tlen as f64 / 1e9);
        let g1 = |n: &str| (f32(&ck.get(&format!("{key}.{n}.weight"))) + 1.0).contiguous();
        Ple { kp: F16Lin::tagged(ck.get(&format!("{key}.key_proj.weight")), "ple"),
              vp: F16Lin::tagged(ck.get(&format!("{key}.value_proj.weight")), "ple"),
              nk1: g1("norm_key"), nq1: g1("norm_query"), nc1: g1("norm_conv"),
              conv: ck.get(&format!("{key}.conv1d.weight")).contiguous(), bias: ck.get(&format!("{pre}head_bias")).contiguous(),
              mult: [m[0], m[1], m[2]], off: o, size: s, hpn: cfg::get().ple_heads_per_ngram as usize, eos,
              bits, words, table: (tp, tlen), tiers: std::sync::Mutex::new(NgramTiers::open((words * 2) as usize)), fp8: None, nvme: None }
    }
    /// The official layout (Qwen4): ple_embedding.{layer_multipliers, ngram_heads_offsets, ngram_heads_vocab_sizes} and the
    /// FP8 row shards ngram_embedding.shard_<i>.weight with ngram_embedding.weight_scale (BF16 [1]); dense parts BF16.
    fn load_fp8(ck: &Checkpoint, key: &str, eos: i64) -> Self {
        let pre = format!("{key}.ple_embedding.");
        let i64s = |n: &str| -> Vec<i64> { Vec::<i64>::try_from(ck.get_on(&format!("{pre}{n}"), Device::Cpu)).unwrap() };
        let (m, o, s) = (i64s("layer_multipliers"), i64s("ngram_heads_offsets"), i64s("ngram_heads_vocab_sizes"));
        let (nh, rd) = (cfg::get().ple_heads as usize, cfg::get().ple_head_dim);
        assert!(m.len() == 3 && o.len() == nh && s.len() == nh, "{key}: {} multipliers, {} / {} n-gram heads, config has {nh}", m.len(), o.len(), s.len());
        let scale = ck.get_on(&format!("{pre}ngram_embedding.weight_scale"), Device::Cpu).to_kind(Kind::Float).double_value(&[0]) as f32;
        let (fp8, nvme, rows) = if super::ple_nvme::enabled() {
            let meta = ck.ngram_shards_fp8(&format!("{pre}ngram_embedding."));
            assert_eq!(meta.width, rd, "{key}: n-gram row width");
            let rows = meta.total_rows;
            assert!(o.iter().zip(&s).all(|(a, b)| a + b <= rows && *a >= 0 && *b > 0), "n-gram heads address past the table's {rows} rows");
            let reader = std::sync::Arc::new(super::ple_nvme::PleNvme::open(meta));
            (None, Some((reader, scale)), rows)
        } else {
            let (table, secs) = ck.ngram_table_fp8(&format!("{pre}ngram_embedding."));
            let rows = table.size()[0];
            assert_eq!(table.size()[1], rd, "{key}: n-gram row width");
            assert!(o.iter().zip(&s).all(|(a, b)| a + b <= rows && *a >= 0 && *b > 0), "n-gram heads address past the table's {rows} rows");
            eprintln!("[qwen] n-gram table: {rows} rows x {rd} FP8 (scale {scale}), {:.2} GB resident on the device, read in {secs:.1}s",
                      (rows * rd) as f64 / 1e9);
            (Some((table, scale)), None, rows)
        };
        let _ = rows;
        let g1 = |n: &str| (f32(&ck.get(&format!("{key}.{n}.weight"))) + 1.0).contiguous();
        let conv = ck.get(&format!("{key}.conv1d.weight")).contiguous();
        assert_eq!(conv.kind(), Kind::BFloat16, "{key}.conv1d: BF16 (the Qwen4 kernel instantiation reads BF16)");
        Ple { kp: F16Lin::load(ck, &format!("{key}.key_proj"), "ple"), vp: F16Lin::load(ck, &format!("{key}.value_proj"), "ple"),
              nk1: g1("norm_key"), nq1: g1("norm_query"), nc1: g1("norm_conv"), conv, bias: Tensor::empty([0], (Kind::Half, Device::Cuda(0))),
              mult: [m[0], m[1], m[2]], off: o, size: s, hpn: cfg::get().ple_heads_per_ngram as usize, eos,
              bits: 0, words: 0, table: (std::ptr::null(), 0), tiers: std::sync::Mutex::new(NgramTiers::open(PLE_CTX_BYTES as usize)),
              fp8, nvme }
    }
    /// Bytes per row of the packed input `apply` takes.
    fn row_bytes(&self) -> i64 {
        if self.fp8.is_some() { PLE_CTX_BYTES }
        else if let Some((nv, _)) = &self.nvme { self.off.len() as i64 * nv.row_bytes as i64 }
        else { self.words * 2 * self.off.len() as i64 }
    }
    /// The packed input of positions [p0, p0 + n) (token at position i: `id(i)`): FP8 resident table: (t0, t1, t2) per row;
    /// FP8 NVMe table: gathered FP8 bytes [n, 16, 128]; ring table: the rows' rings (pack_rows).
    fn pack_at(&self, id: impl Fn(usize) -> i64, p0: usize, n: usize) -> Vec<u8> {
        if let Some((nv, _)) = &self.nvme { return nv.gather(&self.rows_at(id, p0, n)); }
        if self.fp8.is_none() { return self.pack_rows(self.rows_at(id, p0, n)); }
        let mut out = Vec::with_capacity(n * PLE_CTX_BYTES as usize);
        for t in p0..p0 + n {
            for v in self.ctx_at(&id, t) { out.extend_from_slice(&v.to_le_bytes()); }
        }
        out
    }
    /// batch-pack multiple sequences into one parallel NVMe gather (huge C4 decode win).
    fn pack_batch(&self, seqs: &[&Seq], rows: &[Vec<i64>]) -> Vec<u8> {
        let v = super::vision::vocab_id;
        if let Some((nv, _)) = &self.nvme {
            let total_toks: usize = rows.iter().map(|r| r.len()).sum();
            let mut all_rows = Vec::with_capacity(total_toks * self.off.len());
            for (seq, rids) in seqs.iter().zip(rows) {
                let h = seq.ids.len();
                assert_eq!(h as i64, seq.pos);
                let id = |i: usize| v(if i < h { seq.ids[i] } else { rids[i - h] });
                for t in h..h + rids.len() {
                    let [t0, t1, t2] = self.ctx_at(&id, t);
                    let bi = t0.wrapping_mul(self.mult[0]) ^ t1.wrapping_mul(self.mult[1]);
                    let tri = bi ^ t2.wrapping_mul(self.mult[2]);
                    for k in 0..self.off.len() {
                        let vv = if k < self.hpn { bi } else { tri };
                        all_rows.push(vv.rem_euclid(self.size[k]) + self.off[k]);
                    }
                }
            }
            return nv.gather(&all_rows);
        }
        seqs.iter().zip(rows).flat_map(|(seq, rids)| {
            let h = seq.ids.len();
            assert_eq!(h as i64, seq.pos);
            self.pack_at(|i| v(if i < h { seq.ids[i] } else { rids[i - h] }), h, rids.len())
        }).collect()
    }
    /// spawn an asynchronous NVMe prefetch for `full_ids[start..start+len]`.
    fn spawn_prefetch(&self, full_ids: &[i64], start: usize, len: usize) -> Option<PlePrefetch> {
        let (nv, _) = self.nvme.as_ref()?;
        let nv = std::sync::Arc::clone(nv);
        let lo = start.saturating_sub(2);
        let rel_p0 = start - lo;
        let slice: Vec<i64> = full_ids[lo..start + len].iter().map(|&x| super::vision::vocab_id(x)).collect();
        let (mult, off, size, hpn, eos) = (self.mult, self.off.clone(), self.size.clone(), self.hpn, self.eos);
        let handle = std::thread::spawn(move || {
            let mut rows = Vec::with_capacity(len * off.len());
            for t in rel_p0..rel_p0 + len {
                let sh = |sh_s: usize| if t >= sh_s && (t - sh_s..t).all(|i| slice[i] != eos) { slice[t - sh_s] } else { eos };
                let (t0, t1, t2) = (sh(0), sh(1), sh(2));
                let bi = t0.wrapping_mul(mult[0]) ^ t1.wrapping_mul(mult[1]);
                let tri = bi ^ t2.wrapping_mul(mult[2]);
                for h in 0..off.len() {
                    let v = if h < hpn { bi } else { tri };
                    rows.push(v.rem_euclid(size[h]) + off[h]);
                }
            }
            nv.gather(&rows)
        });
        Some(PlePrefetch { handle: Some(handle) })
    }
    /// (t0, t1, t2) of position t: token t - s if it lies in t's segment (no EOS in t - s .. t - 1), else EOS.
    fn ctx_at(&self, id: &impl Fn(usize) -> i64, t: usize) -> [i64; 3] {
        let sh = |s: usize| if t >= s && (t - s..t).all(|i| id(i) != self.eos) { id(t - s) } else { self.eos };
        [sh(0), sh(1), sh(2)]
    }
    /// Global table rows [rows, heads] for positions [p0, p0 + n), the token at position i given by `id(i)`: only positions
    /// t - 2..t are read (token t - s belongs to t's segment unless an EOS lies in t - s..t - 1). Heads: bigram heads, then
    /// trigram heads (heads_per_ngram each).
    fn rows_at(&self, id: impl Fn(usize) -> i64, p0: usize, n: usize) -> Vec<i64> {
        let mut out = Vec::with_capacity(n * self.off.len());
        for t in p0..p0 + n {
            let [t0, t1, t2] = self.ctx_at(&id, t);
            let bi = t0.wrapping_mul(self.mult[0]) ^ t1.wrapping_mul(self.mult[1]);
            let tri = bi ^ t2.wrapping_mul(self.mult[2]);
            for h in 0..self.off.len() {
                let v = if h < self.hpn { bi } else { tri };
                out.push(v.rem_euclid(self.size[h]) + self.off[h]);
            }
        }
        out
    }
    /// Host side: the 16 n-gram ring rows of the given table rows, packed. The table (39 GB) stays in the page cache / on
    /// disk and the rows are random: all their pages are requested at once (MADV_WILLNEED queues the reads) and copied in
    /// parallel, so missing pages load concurrently instead of one fault at a time.
    fn pack_rows(&self, rows: Vec<i64>) -> Vec<u8> {
        use rayon::prelude::*;
        extern "C" { fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32; }
        let rb = (self.words * 2) as usize;
        let base = self.table.0 as usize;
        static SERIAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *SERIAL.get_or_init(|| std::env::var("QWEN_PLE_SERIAL").is_ok()) {   // A/B: one fault at a time
            return rows.iter().flat_map(|&r| unsafe { std::slice::from_raw_parts((base + r as usize * rb) as *const u8, rb) }.to_vec()).collect();
        }
        // RAM tiers first (hot rows, run-time cache), then the table for the rest
        let t_start = std::time::Instant::now();
        let mut host = vec![0u8; rows.len() * rb];
        let mut miss = Vec::new();
        {
            let mut t = self.tiers.lock().unwrap();
            for (i, &row) in rows.iter().enumerate() {
                let r = row as u32;
                if let Some(src) = t.hot_row(r) { host[i * rb..(i + 1) * rb].copy_from_slice(src); t.stats[0] += 1; continue; }
                if let Some(src) = t.cached(r) { host[i * rb..(i + 1) * rb].copy_from_slice(src); t.stats[1] += 1; continue; }
                miss.push(i);
            }
            t.stats[2] += miss.len() as u64;
        }
        if miss.is_empty() { self.tiers.lock().unwrap().stats[3] += t_start.elapsed().as_nanos() as u64; return host; }
        let mut mpages: Vec<usize> = miss.iter().flat_map(|&i| {
            let a = base + rows[i] as usize * rb;
            [a & !4095, (a + rb - 1) & !4095]
        }).collect();
        mpages.sort_unstable();
        mpages.dedup();
        for &pg in &mpages { unsafe { madvise(pg as *mut _, 4096, 3 /* MADV_WILLNEED */); } }
        let got: Vec<(usize, Vec<u8>)> = miss.par_iter().with_min_len(4).map(|&i| {
            let src = unsafe { std::slice::from_raw_parts((base + rows[i] as usize * rb) as *const u8, rb) };
            (i, src.to_vec())
        }).collect();
        let mut t = self.tiers.lock().unwrap();
        for (i, v) in &got {
            host[i * rb..(i + 1) * rb].copy_from_slice(v);
            t.insert(rows[*i] as u32, v);
        }
        t.stats[3] += t_start.elapsed().as_nanos() as u64;
        host
    }

    /// (hot, cache, table) row lookups and pack nanoseconds so far
    pub fn tier_stats(&self) -> [u64; 4] { self.tiers.lock().unwrap().stats }
    /// X += PLE(X) for the rows whose packed rings are in `packed` (device), segment g against window wins[g];
    /// returns the normed rows (window commit).
    fn apply(&self, x: &Tensor, packed: &Tensor, rows: &[(i64, i64)], wins: &[&Tensor]) -> Tensor {
        let r = x.size()[0];
        let emb = emp(&[r, cfg::d()], Kind::Float);
        if let Some((_, scale)) = &self.nvme {
            ffi::ple_fp8_decode(packed, *scale, &emb, r);
        } else {
            match &self.fp8 {
                Some((table, scale)) => {
                    let ctx = packed.narrow(0, 0, r * PLE_CTX_BYTES).view_dtype(Kind::Int64);
                    ffi::ple_fp8_gather(&ctx, table, &self.mult, &self.size, &self.off, self.hpn as i64, *scale, &emb, r);
                }
                None => ffi::ple_decode(packed, self.words, self.bits, &self.bias, &emb, r),
            }
        }
        let (key, value) = match bf16_all(&[self.kp.bf(), self.vp.bf()]) {
            Some(b) => { let mut v = Bf16Lin::fwd_many(&b, &emb); let val = v.pop().unwrap(); (v.pop().unwrap(), val) }
            _ => (self.kp.fwd(&emb), self.vp.fwd(&emb)),
        };
        let gated = emp(&[r, H * cfg::d()], Kind::Float);
        let nrm = emp(&[r, H * cfg::d()], Kind::Float);
        for (&(r0, t), win) in rows.iter().zip(wins) {
            let n = |a: &Tensor| a.narrow(0, r0, t);
            ffi::ple_apply(&n(x), &n(&key), &n(&value), &self.nk1, &self.nq1, &self.nc1, &self.conv, win, &n(&gated), &n(&nrm), t);
        }
        nrm
    }
}

pub enum Attn { Gdn(Gdn), Qsa(Qsa) }

type GdnPending = Option<(Tensor, Tensor, Tensor, Tensor)>;

/// One decoder block on the stream stack x [R, 4, 2560] (updated in place): attn HC mix, GDN | QSA,
/// apply, MLP HC mix, MoE, apply. Segment g = rows [r0, r0 + t) of sequence state sts[g] at position pos[g]
/// (device int [segments]). Returns the GDN inputs to replay when `commit` is false.
fn block(l: &Layer, sts: &[&LayerState], x: &Tensor, rows: &[(i64, i64)], pos: &Tensor, commit: bool) -> GdnPending {
    let (pending, upd) = block_pend(l, sts, x, rows, pos, commit, None);
    flush_apply(x, upd);
    pending
}

/// `block` with the previous block's residual update `apply` fused into this block's attn HC norm, and this block's MoE
/// update returned (not yet added to x). Decode rows: the HC mixes are left to their consumers (MixIn).
fn block_pend(l: &Layer, sts: &[&LayerState], x: &Tensor, rows: &[(i64, i64)], pos: &Tensor, commit: bool,
              apply: Option<(&Tensor, &Tensor)>) -> (GdnPending, PendApply) {
    let (pending, post, m_in) = block_attn_in(l, sts, x, rows, pos, commit, apply);
    let m = DUMP_LAYER.with(|d| { d.set(if ldump::on() { l.idx } else { None }); l.moe.fwd_in(m_in) });
    DUMP_LAYER.with(|d| d.set(None));
    if let (Some(i), true) = (l.idx, ldump::on()) { ldump::put(&ldump::lname(i, "moe_out"), &m); }
    if let Some(i) = l.idx { crate::ablate::apply(i, &m); }
    (pending, Some((post, m)))
}

/// `block_attn_after` with the MoE input as a MixIn (decode rows: mixed by the MoE's first launch).
fn block_attn_in(l: &Layer, sts: &[&LayerState], x: &Tensor, rows: &[(i64, i64)], pos: &Tensor, commit: bool,
                 apply: Option<(&Tensor, &Tensor)>) -> (GdnPending, Tensor, MixIn) {
    block_attn_in_into(l, sts, x, rows, pos, commit, apply, None)
}

fn block_attn_in_into(l: &Layer, sts: &[&LayerState], x: &Tensor, rows: &[(i64, i64)], pos: &Tensor, commit: bool,
                      apply: Option<(&Tensor, &Tensor)>, hcm_out: Option<(&Tensor, &Tensor)>) -> (GdnPending, Tensor, MixIn) {
    let r = x.size()[0];
    let dl = if ldump::on() { l.idx } else { None };
    let cap = crate::ablate::capturing() && l.idx.is_some();
    // prefill BF16 attn HC writes directly to BF16 planes for GDN (qkv/z/ab) or QSA (q/k/v/idx) when terms agree
    let mut a_in_planes: Option<(Tensor, i32)> = None;
    let (post, a_in) = if dl.is_none() && !cap && r > DEC_ROWS && pf_fuse_split() && !lo8_on() {
        let out_terms = match &l.attn {
            Attn::Gdn(g) => bf16_all(&[g.qkv.bfr(r), g.z.bfr(r), g.ab.bf()]).and_then(|b| {
                let t0 = bf16_terms(&b[0].tag);
                (t0 <= 2 && b.iter().all(|x| bf16_terms(&x.tag) == t0)).then_some(t0)
            }),
            Attn::Qsa(q) => bf16_all(&[q.q.bfr(r), q.k.bfr(r), q.v.bfr(r), q.idx.bfr(r)]).and_then(|b| {
                let t0 = bf16_terms(&b[0].tag);
                (t0 <= 2 && b.iter().all(|x| bf16_terms(&x.tag) == t0)).then_some(t0)
            }),
        };
        if let Some(ot) = out_terms {
            if let Some((po, pl)) = l.hca.mix_after_planes(x, apply, ot) {
                a_in_planes = Some((pl, ot));
                (po, None)
            } else {
                let (po, m) = l.hca.mix_after_in(x, apply);
                (po, Some(m))
            }
        } else {
            let (po, m) = l.hca.mix_after_in(x, apply);
            (po, Some(m))
        }
    } else {
        let (po, m) = l.hca.mix_after_in(x, apply);
        (po, Some(m))
    };
    if let (Some(i), Some(m)) = (dl, &a_in) {
        ldump::put(&ldump::lname(i, "attn_in"), &m.mixed());
        if let Some(p) = &post { ldump::put(&ldump::lname(i, "attn_post"), p); }
    }
    // refusal-direction extraction (crate::ablate): the block's mixed input, last row
    let a_in = match (cap, l.idx, a_in) {
        (true, Some(i), Some(m)) => { let mm = m.ready(); crate::ablate::capture(i, &mm); Some(MixIn::Ready(mm)) }
        (_, _, m) => m,
    };
    let multi = multi_on(r);
    let mut pending = None;
    let a = match &l.attn {
        Attn::Gdn(g) => {
            let (ss, cs): (Vec<&Tensor>, Vec<&Tensor>) =
                sts.iter().map(|st| match st { LayerState::Gdn { s, conv } => (s, conv), _ => unreachable!() }).unzip();
            let (ss, cs) = (ffi::Segs::new(rows, &ss), ffi::Segs::new(rows, &cs));
            let cf = cfg::get();
            if let (false, true, true, Some([gq, gz])) = (multi, commit, fin_fuse(r), exl3_all_r(&[&g.qkv, &g.z], r).map(|v| [v[0], v[1]])) {
                // prefill: qkv's finish inside the conv and its commit, z's inside the output norm (bitwise equal)
                let a_in = a_in.unwrap().ready();
                let parts = big_parts(&[gq, gz], &a_in);
                let ab = g.ab.fwd(&a_in);
                let y = emp(&[r, cf.gdn_conv_dim()], Kind::Float);
                let out = emp(&[r, cf.gdn_out()], Kind::Float);
                // the recurrence's prep inside the conv too (QWEN_PREFILL_PREP_SPLIT=1, read per call: separate prep)
                if std::env::var("QWEN_PREFILL_PREP_SPLIT").as_deref() == Ok("1") {
                    ffi::gdn_conv_h(&parts[0], &gq.svh, &cs, &g.conv, &y);
                    ffi::gdn_recur_segs_z(&y, &ab, &parts[1], &gz.svh, &g.a_log, &g.dt_bias, &g.norm, &ss, &out, true);
                } else {
                    let ws = emp(&[ffi::gdn_ws_bytes(r)], Kind::Uint8);
                    ffi::gdn_conv_hq(&parts[0], &gq.svh, &cs, &g.conv, &y, &ab, &g.a_log, &g.dt_bias, &ws);
                    ffi::gdn_recur_segs_zq(&y, &ab, &parts[1], &gz.svh, &g.a_log, &g.dt_bias, &g.norm, &ss, &out, true, &ws);
                }
                ffi::gdn_conv_commit_h(&parts[0], &gq.svh, &cs);
                let o = g.o.fwd(&out);
                if let Some(i) = l.idx { crate::ablate::apply(i, &o); }
                let (post2, m_in) = l.hcm.mix_after_in(x, Some((post.as_ref().unwrap(), &o)));
                return (None, post2.unwrap(), m_in);
            }
            // decode rows: the input transforms (and the mix) shared, one gemv launch each (2026-10-07: one combined gemv
            // launch was no faster for these two large linears)
            // side stream (QWEN_GDN_AB_SIDE): a/b gemv on the mixed rows || main: qkv / z gemvs, finish, conv
            let side = multi && r <= dec_rows() && side_on("QWEN_GDN_AB_SIDE");
            // (the mixed rows a_in stay alive until the join: the side stream reads them)
            let gb = if side { None } else { bf16_all(&[g.qkv.bf(), g.z.bf(), g.ab.bf()]) };
            let (a_in, qkv, z, ab) = if let Some((pl, ot)) = a_in_planes.take() {
                let b = bf16_all(&[g.qkv.bfr(r), g.z.bfr(r), g.ab.bf()]).unwrap();
                let mut ys = Bf16Lin::fwd_many_planes(&b, &pl, r, ot);
                let ab = ys.pop().unwrap();
                let z = ys.pop().unwrap();
                (None, ys.pop().unwrap(), z, ab)
            } else if let (true, Some(b)) = (multi, gb) {
                // BF16 (Qwen4) decode rows: the three in one grouped GEMV launch
                let a = a_in.unwrap().mixed();
                let mut ys = Bf16Lin::fwd_many(&b, &a);
                let ab = ys.pop().unwrap();
                let z = ys.pop().unwrap();
                (Some(a), ys.pop().unwrap(), z, ab)
            } else if multi {
                let (a, mut o) = lin_multi(&[&g.qkv, &g.z], a_in.as_ref().unwrap(), 2 | if side { 4 } else { 0 });
                on_side(side);
                let ab = g.ab.fwd(&a);
                on_main(side);
                let z = o.pop().unwrap();
                (Some(a), o.pop().unwrap(), z, ab)
            } else {
                let a_in = a_in.unwrap().ready();
                // many rows with folded EXL3 weights: the projections share one fp16 copy of their input
                let a_in = if r > BIG_ROWS && fold_on() { a_in.to_kind(Kind::Half) } else { a_in };
                // BF16 (Qwen4) prefill rows: one bf16 split of the input for the three
                if let (true, Some(b)) = (r > DEC_ROWS, bf16_all(&[g.qkv.bfr(r), g.z.bfr(r), g.ab.bf()])) {
                    let mut ys = Bf16Lin::fwd_many(&b, &a_in);
                    let ab = ys.pop().unwrap();
                    let z = ys.pop().unwrap();
                    (Some(a_in.shallow_clone()), ys.pop().unwrap(), z, ab)
                } else {
                    let ab = g.ab.fwd(&a_in);
                    (Some(a_in.shallow_clone()), g.qkv.fwd(&a_in), g.z.fwd(&a_in), ab)
                }
            };
            let y = emp(&[r, cf.gdn_conv_dim()], Kind::Float);
            let out = emp(&[r, cf.gdn_out()], Kind::Float);
            let gp = GPTRS.with(|g| g.borrow_mut().take());
            let mut o_done: Option<Tensor> = None;
            if commit && r > 16 && !side && gp.is_none()
               && std::env::var("QWEN4_GDN_CONV_PREP").as_deref() != Ok("0")
               && std::env::var("QWEN_GDN_V1").as_deref() != Ok("1")
            {
                let ws = emp(&[ffi::gdn_ws_bytes(r)], Kind::Uint8);
                ffi::gdn_conv_prep_segs(&qkv, &cs, &g.conv, &y, &ab, &g.a_log, &g.dt_bias, &ws);
                drop(a_in);
                if let (true, Some(ob)) = (r > DEC_ROWS && pf_fuse_split() && !lo8_on(), g.o.bfr(r)) {
                    let ot = bf16_terms(&ob.tag);
                    if ot <= 2 {
                        let out_pl = emp(&[ot as i64, r, cf.gdn_out()], Kind::BFloat16);
                        ffi::gdn_recur_segs_qp(&y, &ab, &z, &g.a_log, &g.dt_bias, &g.norm, &ss, &out, &out_pl, ot, true, &ws);
                        ffi::gdn_conv_commit_segs(&qkv, &cs, None);
                        o_done = Some(ob.fwd_planes(&out_pl, r, ot));
                    } else {
                        ffi::gdn_recur_segs_q(&y, &ab, &z, &g.a_log, &g.dt_bias, &g.norm, &ss, &out, true, &ws);
                        ffi::gdn_conv_commit_segs(&qkv, &cs, None);
                    }
                } else {
                    ffi::gdn_recur_segs_q(&y, &ab, &z, &g.a_log, &g.dt_bias, &g.norm, &ss, &out, true, &ws);
                    ffi::gdn_conv_commit_segs(&qkv, &cs, None);
                }
            } else {
                ffi::gdn_conv_segs(&qkv, &cs, &g.conv, &y);
                join_side(side);
                drop(a_in);
                match gp {
                    Some(pp) => ffi::gdn_recur_segs_p(&y, &ab, &z, &g.a_log, &g.dt_bias, &g.norm, &ss, None, Some(&out), commit, &pp),
                    None => ffi::gdn_recur_segs(&y, &ab, &z, &g.a_log, &g.dt_bias, &g.norm, &ss, None, Some(&out), commit),
                }
                if commit { ffi::gdn_conv_commit_segs(&qkv, &cs, None); } else { pending = Some((qkv, y, ab, z)); }
            }
            let o = o_done.unwrap_or_else(|| g.o.fwd(&out));
            if let Some(i) = l.idx { crate::ablate::apply(i, &o); }
            o
        }
        Attn::Qsa(q) => {
            // prefill: one input transform for the four, q_proj's finish inside qsa_prep (bitwise equal)
            let mut qpart = None;
            let ex = exl3_all_r(&[&q.q, &q.k, &q.v, &q.idx], r);
            let (qp, kp, vp, ip) = if let Some((pl, ot)) = a_in_planes.take() {
                let b = bf16_all(&[q.q.bfr(r), q.k.bfr(r), q.v.bfr(r), q.idx.bfr(r)]).unwrap();
                let ys = Bf16Lin::fwd_many_planes(&b, &pl, r, ot);
                (ys[0].shallow_clone(), ys[1].shallow_clone(), ys[2].shallow_clone(), ys[3].shallow_clone())
            } else if multi {
                let (_, o) = lin_multi(&[&q.q, &q.k, &q.v, &q.idx], a_in.as_ref().unwrap(), 0);
                (o[0].shallow_clone(), o[1].shallow_clone(), o[2].shallow_clone(), o[3].shallow_clone())
            } else if let (true, Some(ex)) = (fin_fuse(r), &ex) {
                let a_in = a_in.unwrap().ready();
                let p = big_parts(ex, &a_in);
                qpart = Some((p[0].shallow_clone(), &ex[0].svh));
                (p[0].shallow_clone(), ex[1].finish_big(&p[1]), ex[2].finish_big(&p[2]), ex[3].finish_big(&p[3]))
            } else {
                let a_in = a_in.unwrap().ready();
                let a_in = if r > BIG_ROWS && fold_on() { a_in.to_kind(Kind::Half) } else { a_in };
                if let (true, Some(b)) = (r > DEC_ROWS, bf16_all(&[q.q.bfr(r), q.k.bfr(r), q.v.bfr(r), q.idx.bfr(r)])) {
                    let ys = Bf16Lin::fwd_many(&b, &a_in);
                    (ys[0].shallow_clone(), ys[1].shallow_clone(), ys[2].shallow_clone(), ys[3].shallow_clone())
                } else {
                    (q.q.fwd(&a_in), q.k.fwd(&a_in), q.v.fwd(&a_in), q.idx.fwd(&a_in))
                }
            };
            let hq = cfg::get().qsa_heads;
            let qsa_ob = if rows.len() == 1 && r > DEC_ROWS && pf_fuse_split() && !lo8_on() {
                q.o.bfr(r).and_then(|ob| { let ot = bf16_terms(&ob.tag); (ot <= 2).then_some((ob, ot)) })
            } else { None };
            let mut out_pl_done: Option<(Tensor, &Bf16Lin, i32)> = None;
            let mut out_fp32: Option<Tensor> = None;
            for (g, (&(r0, t), st)) in rows.iter().zip(sts).enumerate() {
                let LayerState::Qsa { kc, ks, vc, vs, pooled, ring, yarn, mtab, mctl } = st else { unreachable!() };
                let yarn = *yarn;
                let n = |a: &Tensor| a.narrow(0, r0, t);
                let p0 = pos.narrow(0, g as i64, 1);
                let qq = emp(&[t, hq, cfg::QSA_HEAD], Kind::Float);
                let gate = emp(&[t, hq, cfg::QSA_HEAD], Kind::Float);
                let qi = emp(&[t, 4, 128], Kind::Float);
                // pool before prep: a group straddling the chunk start reads its earlier raw keys from the ring, which prep
                // overwrites with the chunk's last 32 rows (prefill chunks of >= 29 rows starting off a multiple of 4: after a
                // reused prefix, the MTP catch-up)
                ffi::qsa_pool(ring, &n(&ip), t, &p0, &q.ikn, pooled, yarn, mtab, mctl);
                match &qpart {
                    Some((qh, qsvh)) => ffi::qsa_prep_h(&n(qh), qsvh, &n(&kp), &n(&vp), &n(&ip), t, &p0, &q.qn, &q.kn, &q.iqn, &qq, &gate, kc, ks, vc, vs, &qi, ring, yarn, mtab, mctl),
                    None => ffi::qsa_prep(&n(&qp), &n(&kp), &n(&vp), &n(&ip), t, &p0, &q.qn, &q.kn, &q.iqn, &qq, &gate, kc, ks, vc, vs, &qi, ring, yarn, mtab, mctl),
                }
                // QWEN_KV_FAKE=k|v|kv (diagnostic, with QWEN_KV=f32; read per call): round the K and / or V cache to bf16 in place
                // (an fp32 cache with one side at bf16 precision: which side's rounding the bf16 cache's KL comes from)
                // (M7: K / V = round to fp16 instead; QWEN_KV_FAKE_SKIP=<layer>[,..]: leave those layers exact)
                let skip = std::env::var("QWEN_KV_FAKE_SKIP").ok().is_some_and(|v| v.split(',').any(|x| x.parse::<usize>().ok() == l.idx));
                if let (Ok(f), Kind::Float, false) = (std::env::var("QWEN_KV_FAKE"), kc.kind(), skip) {
                    if f.contains('k') { let _ = kc.shallow_clone().copy_(&kc.to_kind(Kind::BFloat16).to_kind(Kind::Float)); }
                    if f.contains('v') { let _ = vc.shallow_clone().copy_(&vc.to_kind(Kind::BFloat16).to_kind(Kind::Float)); }
                    if f.contains('K') { let _ = kc.shallow_clone().copy_(&kc.to_kind(Kind::Half).to_kind(Kind::Float)); }
                    if f.contains('V') { let _ = vc.shallow_clone().copy_(&vc.to_kind(Kind::Half).to_kind(Kind::Float)); }
                }
                // (layer dump, M7: the rows' roped q, the cache rows K / V as stored, and the output gate)
                if let Some(i) = dl {
                    let ph = p0.int64_value(&[0]);
                    ldump::put(&ldump::lname(i, "qsa_q"), &qq);
                    ldump::put(&ldump::lname(i, "qsa_k"), &kc.narrow(0, ph, t));
                    ldump::put(&ldump::lname(i, "qsa_v"), &vc.narrow(0, ph, t));
                    ldump::put(&ldump::lname(i, "qsa_gate"), &gate);
                }
                let ld = pooled.size()[0];
                let sel = emp(&[t, SEL_LD], Kind::Int);
                let cnt = emp(&[t], Kind::Int);
                // indexer scores of at most 32M floats at a time (a long context's 2048-row prefill chunk would need GBs)
                // (QWEN4_SCORE_MFLOATS, read per call: the budget in M floats, M5b A/B)
                let mf: i64 = std::env::var("QWEN4_SCORE_MFLOATS").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
                let rb = ((mf << 20) / ld.max(1)).clamp(1, t);
                let scores = emp(&[rb, ld], Kind::Float);
                let mut a = 0;
                while a < t {
                    let m = rb.min(t - a);
                    let pa = if a == 0 { p0.shallow_clone() } else { &p0 + a };
                    ffi::qsa_select(&qi.narrow(0, a, m), pooled, m, &pa, &scores, ld, &sel.narrow(0, a, m), &cnt.narrow(0, a, m), SEL_LD);
                    a += m;
                }
                if let Some((ob, ot)) = qsa_ob {
                    let pl = emp(&[ot as i64, t, cfg::get().qsa_out()], Kind::BFloat16);
                    if ffi::qsa_attn_planes(&qq, t, &p0, Some((&sel, &cnt, SEL_LD)), kc, vc, &gate, &pl, ot) {
                        out_pl_done = Some((pl, ob, ot));
                        continue;
                    }
                }
                let out = out_fp32.get_or_insert_with(|| emp(&[r, cfg::get().qsa_out()], Kind::Float));
                let splits = (2051 + 127) / 128;
                let ml = emp(&[t * hq * splits * 2], Kind::Float);
                let acc = emp(&[t * hq * splits * cfg::QSA_HEAD], Kind::Float);
                ffi::qsa_attn(&qq, t, &p0, Some((&sel, &cnt, SEL_LD)), kc, ks, vc, vs, &gate, &ml, &acc, splits, &n(out));
            }
            let o = match out_pl_done {
                Some((pl, ob, ot)) => ob.fwd_planes(&pl, r, ot),
                None => q.o.fwd(out_fp32.as_ref().unwrap()),
            };
            if let Some(i) = l.idx { crate::ablate::apply(i, &o); }
            o
        }
    };
    let (post, m_in) = if let Some(dst) = hcm_out {
        let (po, m) = l.hcm.mix_after_into(x, Some((post.as_ref().unwrap(), &a)), Some(dst));
        (po, MixIn::Ready(m))
    } else {
        l.hcm.mix_after_in(x, Some((post.as_ref().unwrap(), &a)))
    };
    if let Some(i) = dl {
        ldump::put(&ldump::lname(i, "attn_out"), &a);
        ldump::put(&ldump::lname(i, "X_mid"), x);
        ldump::put(&ldump::lname(i, "moe_in"), &m_in.mixed());
        if let Some(p) = &post { ldump::put(&ldump::lname(i, "mlp_post"), p); }
    }
    (pending, post.unwrap(), m_in)
}

/// QWEN4_PREFILL=decode (read per call; BF16-projection models, Qwen4): prompts run through the decode / verify kernels in
/// chunks of decode_prefill_rows() rows (exact BF16 GEMVs, FP8 expert GEMVs; M2b's path, kept for comparisons). Default: the
/// layer-major prefill with the BF16 / FP8 GEMMs (M3).
pub fn decode_prefill() -> bool { cfg::get().linear == cfg::LinearFormat::Bf16 && std::env::var("QWEN4_PREFILL").as_deref() == Ok("decode") }
/// QWEN4_PREFILL_ROWS (read per call; default DEC_ROWS = 64, at most 64)
pub fn decode_prefill_rows() -> usize {
    std::env::var("QWEN4_PREFILL_ROWS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(DEC_ROWS as usize).clamp(1, DEC_ROWS as usize)
}

/// The previous layer's MoE residual update (post [T, 4], m [T, 2560]) not yet added to the stream stack.
pub type PendApply = Option<(Tensor, Tensor)>;

/// Add a pending update to x now.
fn flush_apply(x: &Tensor, pend: PendApply) {
    if let Some((post, m)) = pend { ffi::hc_apply(x, &post, &m, x.size()[0]); }
}

/// QWEN_PREFILL_APPLY_SPLIT=1: apply each layer's MoE update right away (no fusion into the next layer's norm).
fn apply_split() -> bool { std::env::var("QWEN_PREFILL_APPLY_SPLIT").as_deref() == Ok("1") }

/// Layer-major prefill of one layer for x [T, 4, 2560] (one sequence, positions p0..p0 + T, state committed):
/// the attention half runs in sub-chunks of `sub` rows in order (recurrent state, KV cache, PLE window), the
/// layer's decoded dense weights are reused across them, then the MoE runs on all T rows at once (each expert's
/// weights read once for the pass, its rows fill the GEMM row tiles). Per row the same operations as `block`.
/// `pend` (the previous layer's MoE update) is fused into this layer's attn HC norm (bitwise equal to applying it
/// first; a PLE layer reads x before that and applies it first); returns this layer's MoE update, pending.
fn layer_prefill(l: &Layer, st: &LayerState, ple: Option<(&Tensor, i64, &Tensor)>, x: &Tensor, pos: &Tensor, sub: i64, pend: PendApply) -> PendApply {
    let t = x.size()[0];
    INNER.with(|c| *c.borrow_mut() = Some(Default::default()));
    let (post_all, min_all) = layer_attn(l, st, ple, x, pos, sub, pend);
    INNER.with(|c| *c.borrow_mut() = None);
    let mr = prefill_moe_rows();
    DUMP_LAYER.with(|d| d.set(if ldump::on() { l.idx } else { None }));
    let m_all = if mr >= t { l.moe.fwd(&min_all) } else {
        let m_all = emp(&[t, cfg::d()], Kind::Float);
        let mut a = 0;
        while a < t {
            let n = mr.min(t - a);
            m_all.narrow(0, a, n).shallow_clone().copy_(&l.moe.fwd(&min_all.narrow(0, a, n)));
            a += n;
        }
        m_all
    };
    DUMP_LAYER.with(|d| d.set(None));
    if let Some(i) = l.idx { crate::ablate::apply(i, &m_all); }
    if let (Some(i), true) = (l.idx, ldump::on()) { ldump::put(&ldump::lname(i, "moe_out"), &m_all); }
    let out = Some((post_all, m_all));
    // (layer dump: the layer's output stack as a tensor)
    if apply_split() || ldump::on() {
        flush_apply(x, out);
        if let (Some(i), true) = (l.idx, ldump::on()) { ldump::put(&ldump::lname(i, "X"), x); }
        None
    } else { out }
}

/// The attention half of `layer_prefill` (PLE, attn HC, GDN | QSA, MLP HC) for rows x (positions p0..), the pending
/// update of the previous layer applied first; returns (MLP post [T, 4], MoE input [T, 2560]). The caller keeps the
/// layer's INNER cache.
/// `pos`: device int positions of the sub-chunks (p0, p0 + sub, ..: made on the device once per pass, no host copies).
fn layer_attn(l: &Layer, st: &LayerState, ple: Option<(&Tensor, i64, &Tensor)>, x: &Tensor, pos: &Tensor, sub: i64, pend: PendApply) -> (Tensor, Tensor) {
    let t = x.size()[0];
    let pend = if l.ple.is_some() || apply_split() { flush_apply(x, pend); None } else { pend };
    if let (Some(p), Some((packed, rb, win))) = (&l.ple, ple) {
        let mut a = 0;
        while a < t {
            let n = sub.min(t - a);
            let x0 = ldump::on().then(|| x.narrow(0, a, n).copy());
            let nrm = p.apply(&x.narrow(0, a, n), &packed.narrow(0, a * rb, n * rb), &[(0, n)], &[win]);
            if let (Some(x0), Some(i)) = (x0, l.idx) { ldump::put(&ldump::lname(i, "ple_out"), &(x.narrow(0, a, n) - x0)); }
            // the PLE kernel adds into the residual streams directly: keep them orthogonal to an ablated direction
            if let Some(i) = l.idx { crate::ablate::apply(i, &x.narrow(0, a, n)); }
            ffi::ple_commit(win, &nrm, n, None);
            a += n;
        }
    }
    let post_all = emp(&[t, H], Kind::Float);
    let min_all = emp(&[t, cfg::d()], Kind::Float);
    let mut a = 0;
    while a < t {
        let n = sub.min(t - a);
        let pos = pos.narrow(0, a / sub, 1);
        let ap = pend.as_ref().map(|(po, m)| (po.narrow(0, a, n), m.narrow(0, a, n)));
        let dp = post_all.narrow(0, a, n);
        let dm = min_all.narrow(0, a, n);
        let dst = pf_fuse_split().then_some((&dp, &dm));
        crate::ablate::set_row_base(a);
        let (_, post, m_in) = block_attn_in_into(l, &[st], &x.narrow(0, a, n), &[(0, n)], &pos, true,
                                                 ap.as_ref().map(|(p, m)| (p, m)), dst);
        crate::ablate::set_row_base(0);
        let m_in = m_in.ready();
        if post.data_ptr() != dp.data_ptr() { dp.shallow_clone().copy_(&post); }
        if m_in.data_ptr() != dm.data_ptr() { dm.shallow_clone().copy_(&m_in); }
        a += n;
    }
    (post_all, min_all)
}

/// A zero GDN state: S [v heads, 128, 128] and the conv window [channels, 3] (fp32).
fn gdn_state() -> LayerState {
    let c = cfg::get();
    LayerState::Gdn { s: Tensor::zeros([c.gdn_v_heads, cfg::GDN_HEAD, cfg::GDN_HEAD], (Kind::Float, Device::Cuda(0))),
                      conv: Tensor::zeros([c.gdn_conv_dim(), cfg::GDN_CONV - 1], (Kind::Float, Device::Cuda(0))) }
}

/// QSA KV cache element type (QWEN_KV, read when a cache is allocated): `fp8` = e4m3 + one scale per (token, kv head), the
/// original kernels (Qwen3.8's only form; 0.5 KiB per token and layer); `bf16` / `f16` / `f32` = the K / V values (attn_w_kernel,
/// fp32 math; 2 / 2 / 4 KiB per token and layer). M3 chose bf16 for Qwen4 (1M tokens of KV 20 GB instead of 40; tail-512 KL
/// against the F16 arm 0.0041 vs 0.0011 for f32; fp8 KV adds ~2% relative error at the first QSA layer and KL 0.010,
/// measured). Qwen4 default: f16 (same bytes as bf16, 8x finer rounding; K / V stay within
/// +-84 on real prompts, far inside fp16's range, the store saturates at +-65504): the first QSA layer's image rows carry K
/// values up to ~43 in one rope pair (dims 2 / 34), where bf16 rounding gave 10x the text rows' attention error; tail KL
/// text 0.0042 -> 0.0029 (f32 0.0013), M6 image prompts 0.077 -> 0.047 (f32 0.023), prefill attention 3% faster ("22" terms).
pub fn kv_kind() -> Kind {
    match std::env::var("QWEN_KV").as_deref() {
        Ok("fp8") => Kind::Uint8, Ok("bf16") => Kind::BFloat16, Ok("f16") => Kind::Half, Ok("f32") => Kind::Float,
        Ok(v) => panic!("QWEN_KV={v}: fp8, bf16, f16 or f32"),
        Err(_) => if cfg::get().arch == cfg::Arch::Qwen38 { Kind::Uint8 } else { Kind::Half },
    }
}

fn qsa_state(cap: i64, mtab: &Tensor, mctl: &Tensor) -> LayerState {
    let d = Device::Cuda(0);
    LayerState::Qsa {
        kc: Tensor::zeros([cap, cfg::QSA_KV_HEADS, cfg::QSA_HEAD], (kv_kind(), d)), ks: Tensor::ones([cap, cfg::QSA_KV_HEADS], (Kind::Float, d)),
        vc: Tensor::zeros([cap, cfg::QSA_KV_HEADS, cfg::QSA_HEAD], (kv_kind(), d)), vs: Tensor::ones([cap, cfg::QSA_KV_HEADS], (Kind::Float, d)),
        pooled: Tensor::zeros([cap / 4, 128], (Kind::BFloat16, d)), ring: Tensor::zeros([32, 128], (Kind::Float, d)), yarn: yarn_for(cap),
        mtab: mtab.shallow_clone(), mctl: mctl.shallow_clone() }
}

/// Native context of the checkpoint (max_position_embeddings: Qwen3.8 262144, Qwen4 1048576).
pub fn native_ctx() -> i64 { cfg::get().native_ctx }
/// RoPE mode of a sequence with room for `cap` positions: YaRN (factor 4, as the Qwen3.8 model card recommends up to 1M tokens)
/// above the native context, so shorter sequences keep the plain RoPE (static YaRN costs some quality on short texts). QWEN_YARN=1 /
/// 0: always / never.
pub fn yarn_for(cap: i64) -> i32 {
    match std::env::var("QWEN_YARN").as_deref() { Ok("1") => 1, Ok("0") => 0, _ => (cap > native_ctx()) as i32 }
}

/// Attention caches of all sequence stores (as GLM's KV pool): one allocation per QSA layer (and the MTP layer) of `tokens`
/// positions; a store takes a contiguous range, so one sequence can use any part of the budget up to all of it.
pub struct KvPool { pub tokens: i64, layers: Vec<Option<[Tensor; 5]>>, mtp: Option<[Tensor; 5]>, mtab: Tensor }
fn pool_layer(tokens: i64) -> [Tensor; 5] {
    let d = Device::Cuda(0);
    [Tensor::zeros([tokens, cfg::QSA_KV_HEADS, cfg::QSA_HEAD], (kv_kind(), d)), Tensor::ones([tokens, cfg::QSA_KV_HEADS], (Kind::Float, d)),
     Tensor::zeros([tokens, cfg::QSA_KV_HEADS, cfg::QSA_HEAD], (kv_kind(), d)), Tensor::ones([tokens, cfg::QSA_KV_HEADS], (Kind::Float, d)),
     Tensor::zeros([tokens / 4, 128], (Kind::BFloat16, d))]
}
fn pool_view(p: &[Tensor; 5], base: i64, len: i64, mtab: &Tensor, mctl: &Tensor) -> LayerState {
    LayerState::Qsa { kc: p[0].narrow(0, base, len), ks: p[1].narrow(0, base, len), vc: p[2].narrow(0, base, len), vs: p[3].narrow(0, base, len),
                      pooled: p[4].narrow(0, base / 4, len / 4), ring: Tensor::zeros([32, 128], (Kind::Float, Device::Cuda(0))),
                      yarn: yarn_for(len - 16), mtab: mtab.shallow_clone(), mctl: mctl.shallow_clone() }
}

/// MTP draft head: one qwen4_exp block (QSA + MoE) on e' + h'_s, own KV cache, own collapse mixer;
/// row i sits at the target position i and reads (target stack at i, token i + 1).
pub struct Mtp { fc_e: Linear, fc_h: Linear, ne1: Tensor, nh1: Tensor, layer: Layer, mixer: Hc }
impl Mtp {
    fn load(ck: &Checkpoint) -> Self {
        let g1 = |k: &str| (f32(&ck.get(k)) + 1.0).contiguous();
        let key = "mtp.layers.0";
        Mtp { fc_e: Linear::load(ck, "mtp.fc_embedding"), fc_h: Linear::load(ck, "mtp.fc_hidden"),
              ne1: g1("mtp.pre_fc_norm_embedding.weight"), nh1: g1("mtp.pre_fc_norm_hidden.weight"),
              layer: Layer { idx: None, ple: None, hca: Hc::load(ck, &format!("{key}.attn_hyper_connection"), true),
                             attn: Attn::Qsa(Qsa::load(ck, &format!("{key}.self_attn"))),
                             hcm: Hc::load(ck, &format!("{key}.mlp_hyper_connection"), true), moe: Moe::load(ck, &format!("{key}.mlp")) },
              mixer: Hc::load(ck, "mtp.hyper_connection_mixer", false) }
    }
}
pub struct Layer { ple: Option<Ple>, hca: Hc, attn: Attn, hcm: Hc, moe: Moe, idx: Option<usize> }

/// Draft-side output head (L2: only the MTP drafts use it): the lm_head columns of a frequent sub-vocabulary
/// (sorted token ids) as int8 + FP32 scale per 128 (GLM's Q8 GEMV) or, with q4, affine 4-bit + (scale, minimum)
/// per 128 (GLM's INT4 draft GEMM).
/// QWEN_DRAFT_Q4_TILED (default on, read at load; L0): the Q4 copy in the tiled layout (shim/draft_q4.cu: contiguous 512 B
/// warp loads, bitwise equal logits).
pub struct DraftHead { pub keep: Vec<i64>, keep_d: Tensor, q: Tensor, s: Tensor, q4: bool, tiled: bool }
extern "C" {
    fn rs_q8_encode(w: *const std::ffi::c_void, n: i32, k: i32, mse: i32, s: *mut f32, q: *mut std::ffi::c_void, err: *mut f64) -> i32;
    fn rs_q8_gemm(x: *const f32, q: *const u8, s: *const f32, n: i32, k: i32, y: *mut std::ffi::c_void, m: i32, out: i32, ks: i32) -> i32;
    fn glm53_draft_q4_encode_cuda(w: *const std::ffi::c_void, n: i32, k: i32, mse: i32, sm: *mut std::ffi::c_void, q: *mut std::ffi::c_void, s: *mut std::ffi::c_void) -> i32;
    fn glm53_draft_q4_gemm2_cuda(x: *const std::ffi::c_void, xf: i32, q: *const std::ffi::c_void, sm: *const std::ffi::c_void, y: *mut std::ffi::c_void,
                                 yb: i32, m: i32, n: i32, k: i32, s: *mut std::ffi::c_void) -> i32;
    fn glm53_draft_q4t_gemm2_cuda(x: *const std::ffi::c_void, xf: i32, q: *const std::ffi::c_void, sm: *const std::ffi::c_void, y: *mut std::ffi::c_void,
                                  yb: i32, m: i32, n: i32, k: i32, s: *mut std::ffi::c_void) -> i32;
    fn glm53_draft_q4t_tile_cuda(q: *const std::ffi::c_void, sm: *const std::ffi::c_void, n: i32, k: i32, qt: *mut std::ffi::c_void,
                                 smt: *mut std::ffi::c_void, s: *mut std::ffi::c_void) -> i32;
    fn rs_current_stream() -> *mut std::ffi::c_void;
}
impl DraftHead {
    fn build(lm: &Linear, mut keep: Vec<i64>, q4: bool, tiled: bool) -> Self {
        let _g = crate::rtorch::no_grad_guard();
        // the encoders take multiples of 16 rows: pad with the lowest unused token ids
        if keep.len() % 16 != 0 {
            let have: std::collections::HashSet<i64> = keep.iter().copied().collect();
            let pad: Vec<i64> = (0..lm.n()).filter(|t| !have.contains(t)).take(16 - keep.len() % 16).collect();
            keep.extend(pad);
            keep.sort_unstable();
        }
        let dev = Device::Cuda(0);
        let n = keep.len() as i64;
        // effective weight columns of the kept vocabulary, lm_head(I) = W [2560, V], in blocks of 16384 columns
        let by_forward = || {
            let eye = Tensor::eye(cfg::d(), (Kind::Float, dev));
            let sub = Tensor::empty([n, cfg::d()], (Kind::BFloat16, dev));
            let (mut ki, mut c0) = (0usize, 0i64);
            while c0 < lm.n() {
                let nc = 16384.min(lm.n() - c0);
                let end = ki + keep[ki..].partition_point(|&t| t < c0 + nc);
                if end > ki {
                    let y = lm.fwd_cols(&eye, c0, nc);
                    let local = Tensor::from_slice(&keep[ki..end].iter().map(|&t| t - c0).collect::<Vec<_>>()).to_device(dev);
                    sub.narrow(0, ki as i64, (end - ki) as i64).shallow_clone().copy_(&y.index_select(1, &local).tr());
                    ki = end;
                }
                c0 += nc;
            }
            assert_eq!(ki, keep.len(), "draft vocab ids beyond lm_head");
            sub
        };
        // M11: a BF16 head's columns are its rows: gather them (QWEN_DRAFT_GATHER=0: the forward above). The forward of
        // the identity gives each weight exactly (one product 1 * w, fp32 sum with +0 products), except that -0 comes out
        // +0: the gather adds +0 in fp32 for the same values. 16 full-head GEMMs of 2048 rows (0.9 s at load) -> one gather.
        // QWEN_DRAFT_BUILD_CHECK=1: both, compared bit for bit (asserted).
        let sub = match lm {
            Linear::Bf16(l) if std::env::var("QWEN_DRAFT_GATHER").as_deref() != Ok("0") => {
                assert!(keep.iter().all(|&t| t < l.n), "draft vocab ids beyond lm_head");
                let idx = Tensor::from_slice(&keep).to_device(dev);
                let g = (l.w.index_select(0, &idx).to_kind(Kind::Float) + 0.0).to_kind(Kind::BFloat16);
                if std::env::var("QWEN_DRAFT_BUILD_CHECK").as_deref() == Ok("1") {
                    let f = by_forward();
                    let same = g.view_dtype(Kind::Int16).equal(&f.view_dtype(Kind::Int16));
                    eprintln!("[qwen] draft head gather vs forward: {}", if same { "bitwise identical" } else { "DIFFERENT" });
                    assert!(same, "draft head: gathered rows differ from the identity forward");
                }
                g
            }
            _ => by_forward(),
        };
        let (q, s) = if q4 {
            let sm = Tensor::empty([n, cfg::d() / 128, 2], (Kind::Float, dev));
            let q = Tensor::empty([n, cfg::d() / 2], (Kind::Uint8, dev));
            assert_eq!(unsafe { glm53_draft_q4_encode_cuda(sub.data_ptr(), n as i32, cfg::d() as i32, 1, sm.data_ptr(), q.data_ptr(), rs_current_stream()) }, 0, "draft head Q4 encode");
            eprintln!("[qwen] draft head: {} tokens, Q4 ({} MB)", n, n * cfg::d() / 2 / 1_000_000);
            (q, sm)
        } else {
            let s = Tensor::empty([n, cfg::d() / 128], (Kind::Float, dev));
            let q = Tensor::empty([n, cfg::d()], (Kind::Uint8, dev));
            let err = Tensor::zeros([2], (Kind::Double, dev));
            assert_eq!(unsafe { rs_q8_encode(sub.data_ptr(), n as i32, cfg::d() as i32, 1, s.data_ptr().cast(), q.data_ptr(), err.data_ptr().cast()) }, 0, "draft head Q8 encode");
            eprintln!("[qwen] draft head: {} tokens, Q8 relative rms error {:.4}", n, (err.double_value(&[0]) / err.double_value(&[1])).sqrt());
            (q, s)
        };
        let tiled = q4 && tiled;
        let (q, s) = if tiled {
            let (qt, st) = (q.empty_like(), s.empty_like());
            assert_eq!(unsafe { glm53_draft_q4t_tile_cuda(q.data_ptr(), s.data_ptr(), n as i32, cfg::d() as i32, qt.data_ptr(), st.data_ptr(), rs_current_stream()) }, 0,
                       "draft head Q4 tile");
            (qt, st)
        } else { (q, s) };
        let keep_d = Tensor::from_slice(&keep).to_device(dev);
        DraftHead { keep, keep_d, q, s, q4, tiled }
    }
    /// x [M, 2560] fp32 -> logits over the kept vocabulary [M, Vd]
    fn fwd(&self, x: &Tensor) -> Tensor {
        let m = x.size()[0];
        let n = self.keep.len() as i64;
        let y = emp(&[m, n], Kind::Float);
        let x = x.contiguous();
        if self.q4 {
            let gemm = if self.tiled { glm53_draft_q4t_gemm2_cuda } else { glm53_draft_q4_gemm2_cuda };
            assert_eq!(unsafe { gemm(x.data_ptr(), 1, self.q.data_ptr(), self.s.data_ptr(), y.data_ptr(), 0, m as i32, n as i32, cfg::d() as i32,
                                     rs_current_stream()) }, 0, "draft head Q4 GEMM");
        } else {
            assert_eq!(unsafe { rs_q8_gemm(x.data_ptr().cast(), self.q.data_ptr().cast(), self.s.data_ptr().cast(), n as i32, cfg::d() as i32, y.data_ptr(), m as i32, 0, 4) }, 0, "draft head Q8 GEMM");
        }
        y
    }
}

/// Rows of an MTP forward that get logits: all, the last, or device int64 row indices.
pub enum Pick<'a> { All, Last, Rows(&'a Tensor) }

pub struct Model { pub layers: Vec<Layer>, embed: Tensor, mixer: Hc, lm_head: Linear, pub vocab: i64, pub mtp: Option<Mtp>, pub draft_head: Option<DraftHead>,
                   draft_alts: Vec<DraftHead>, pub vision: Option<super::vision::Vision>, head_fp8: Option<HeadFp8> }

/// M5a: FP8 per-row copy of a BF16 output head (shim/bf16_gemv.cu spark_head_fp8_encode): q [V, K] e4m3, sc [V], b [V, 2] bound
/// coefficients. QWEN4_HEAD (read at load and per call): "coarse" (default) = coarse FP8 pass + exact rescoring of the top
/// QWEN4_HEAD_C (default 1024, per call) candidates with a per-row certificate that they hold the exact top-HEAD_CERT_TOP, the
/// full exact head otherwise; used only where the caller declared a top-k consumer (`with_head_topk`, k <= HEAD_CERT_TOP), else
/// the exact head. "fp8" = the FP8 head's logits everywhere (L3, lossy: +0.0011 KL); "exact" = no FP8 copy.
pub struct HeadFp8 { q: Tensor, sc: Tensor, b: Tensor, cert: Tensor, guard: Tensor }
/// The certificate's k: the coarse head's logits equal the exact head's on the top HEAD_CERT_TOP of every row (official sampling top_k 20).
pub const HEAD_CERT_TOP: usize = 20;
thread_local! {
    /// top-k of the current logits consumer (0: the full logits are needed)
    static HEAD_TOPK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
/// Run `f` with a logits consumer that reads only the top `k` logits of each row (greedy: 1; top-k sampling: k): the output head may
/// then return exact values on the top-k only (QWEN4_HEAD=coarse: -inf outside the certified candidates). Consumers of the full
/// distribution (logprobs, sampling without top_k or top_k > 20, temperature over the whole vocabulary, KL dumps) must NOT use it.
/// Graphs capture the head form in use at capture time (StepGraphs keys it).
pub fn with_head_topk<T>(k: usize, f: impl FnOnce() -> T) -> T {
    let old = HEAD_TOPK.with(|c| c.replace(k));
    let r = f();
    HEAD_TOPK.with(|c| c.set(old));
    r
}
pub fn head_topk() -> usize { HEAD_TOPK.with(|c| c.get()) }
fn head_mode() -> String { std::env::var("QWEN4_HEAD").unwrap_or_else(|_| "coarse".into()) }

/// Embedding / n-gram ids of prompt ids (salted multimodal placeholders -> the pad tokens).
fn vocab_ids(ids: &[i64]) -> Vec<i64> { ids.iter().map(|&t| super::vision::vocab_id(t)).collect() }

pub enum LayerState {
    Gdn { s: Tensor, conv: Tensor },
    /// yarn: the sequence's RoPE mode (see yarn_for)
    /// mtab / mctl: the sequence's mRoPE table and (table length, text position delta) (see Model::set_mrope)
    Qsa { kc: Tensor, ks: Tensor, vc: Tensor, vs: Tensor, pooled: Tensor, ring: Tensor, yarn: i32, mtab: Tensor, mctl: Tensor },
}
pub struct Seq {
    /// mRoPE: positions [rows, 3] of a multimodal prompt and (its length, text delta) (`set_mrope`)
    pub mtab: Tensor,
    pub mctl: Tensor,
    pub layers: Vec<LayerState>,
    pub ple_win: Tensor,
    pub ids: Vec<i64>,
    pub pos: i64,
    pub cap: i64,
    pub pending: Option<Pending>,
    pub mtp: Option<LayerState>,
    /// fused commit (QWEN_GDN_FUSED_COMMIT): accepted rows not yet applied to the GDN states (`GPend`)
    pub gp: std::cell::OnceCell<GPend>,
}
/// QWEN_GDN_FUSED_COMMIT (default on, 0 off; read when the batch graphs are captured): a batched round's commit no longer replays the
/// accepted rows through the GDN recurrence (a read and a write of each 3.1 MB layer state); it copies their recurrence
/// inputs (y [C], ab [96] per row and layer) here, and the next verify's recurrence applies them to the state first, with
/// the commit's arithmetic, writes it back and goes on (one state read saved per layer and round; bitwise equal).
/// Paths outside the batch graphs (retirement, eager rounds, resets) flush or discard them. 2026-10-28 fixed-seed service
/// ABBA (outputs 30/30 identical): c4 prose / zh_prose / story / qa / structured +4.9 / +3.9 / +3.5 / +1.3 / +1.8%, c1 ~+0.3%.
pub struct GPend { y: Tensor, ab: Tensor, pn: Tensor }
/// Most rows a fused commit holds per sequence (a verify chain: at most kmax + 1 = 11).
pub const GP_ROWS: i64 = 16;
pub fn fused_commit_on() -> bool { std::env::var("QWEN_GDN_FUSED_COMMIT").as_deref() != Ok("0") }
thread_local! {
    /// set around a batch verify capture that should use the fused commit (graph.rs)
    static FUSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// the per-sequence pending pointers (y, ab, count) of the GDN layer being built, for gdn_recur_segs
    static GPTRS: std::cell::RefCell<Option<Vec<[usize; 3]>>> = const { std::cell::RefCell::new(None) };
}
/// Run `f` (a verify capture) with the fused commit.
pub fn with_fused_commit<T>(f: impl FnOnce() -> T) -> T { FUSE.with(|c| c.set(true)); let r = f(); FUSE.with(|c| c.set(false)); r }
thread_local! {
    /// set around a batch verify capture with per-sequence verify widths (graph.rs, QWEN_SPEC_RAGGED): src [rows] i64,
    /// the row whose routed experts each row uses (itself, or for a padding row past its sequence's width that
    /// sequence's first row)
    static MOE_SRC: std::cell::RefCell<Option<Tensor>> = const { std::cell::RefCell::new(None) };
}
/// Run `f` (a verify capture) with the MoE rows routed as `src` says (see MOE_SRC).
pub fn with_moe_src<T>(src: &Tensor, f: impl FnOnce() -> T) -> T {
    MOE_SRC.with(|c| *c.borrow_mut() = Some(src.shallow_clone()));
    let r = f();
    MOE_SRC.with(|c| *c.borrow_mut() = None);
    r
}
/// Padding rows take another row's experts and weights (MOE_SRC): they add no expert to the step, so the experts'
/// weights are read as for the valid rows alone; each row's own product is computed as before (rows independent),
/// and a padding row's output is never accepted.
fn moe_pad(idx: Tensor, w: Tensor) -> (Tensor, Tensor) {
    match MOE_SRC.with(|c| c.borrow().as_ref().map(|t| t.shallow_clone())) {
        Some(src) if src.size()[0] == idx.size()[0] => (idx.index_select(0, &src), w.index_select(0, &src)),
        _ => (idx, w),
    }
}
impl Seq {
    /// The fused-commit buffers (allocated on first use: call before a graph capture).
    pub fn gpend(&self) -> &GPend {
        self.gp.get_or_init(|| {
            let l = self.layers.len() as i64;
            let c = cfg::get();
            GPend { y: Tensor::zeros([l, GP_ROWS, c.gdn_conv_dim()], (Kind::Float, Device::Cuda(0))),
                    ab: Tensor::zeros([l, GP_ROWS, c.gdn_ab()], (Kind::Float, Device::Cuda(0))),
                    pn: Tensor::zeros([1], (Kind::Int, Device::Cuda(0))) }
        })
    }
    /// (y, ab, count) device pointers of layer li's pending rows.
    fn gptr(&self, li: usize) -> [usize; 3] {
        let g = self.gpend();
        [g.y.get(li as i64).data_ptr() as usize, g.ab.get(li as i64).data_ptr() as usize, g.pn.data_ptr() as usize]
    }
}
/// A prompt checkpoint (`Model::ckpt_save`): the prompt ids and copies of the state that is not per position.
pub struct Ckpt { pub ids: Vec<i64>, t: Vec<Tensor> }
impl Ckpt {
    /// The checkpoint's state tensors, in the order ckpt_save writes and ckpt_restore reads them (per layer GDN s/conv
    /// or QSA ring, then ple_win, then the pending MTP row). For the persistent cache (qwen::pcache).
    pub fn tensors(&self) -> &[Tensor] { &self.t }
    /// Rebuild a checkpoint from a persisted (ids, tensors) payload; the tensors must match this model's state shapes.
    pub fn from_parts(ids: Vec<i64>, t: Vec<Tensor>) -> Self { Ckpt { ids, t } }
}
/// Inputs of the last uncommitted chain, replayed by `commit`.
pub struct Pending { gdn: Vec<Option<(Tensor, Tensor, Tensor, Tensor)>>, ple_nrm: Option<Tensor>, ids: Vec<i64>, fused: bool }

impl Model {
    pub fn load(dir: &Path) -> Self {
        // the model's sizes and weight formats; selects the kernels' instantiation
        let cf = cfg::load(dir);
        let vis = super::vision::enabled();
        let todo = cf.unimplemented(vis);
        assert!(todo.is_empty(), "[qwen] {} ({:?} kernels, {:?} projections, {:?} routed experts) is recognized, but not implemented yet: {}",
                cf.model_type, cf.arch, cf.linear, cf.experts_fmt, todo.join("; "));
        eprintln!("[qwen] {}: {:?} kernels (hidden {}, {} layers, {} experts top-{}, vision out {:?}), {:?} projections, {:?} routed experts",
                  cf.model_type, cf.arch, cf.hidden, cf.layers, cf.experts, cf.topk, cf.vision_out, cf.linear, cf.experts_fmt);
        let mut extra = vec![];
        if dir.join("ngram_embedding.safetensors").exists() { extra.push("ngram_embedding.safetensors"); }
        if vis { extra.extend(super::vision::extra_files(dir)); }   // Qwen3.8: vision_k6.safetensors; Qwen4: in the shards
        // The 2.05 and 3.05 bpw revisions ship the MTP mixer in a file of its own that their index does not list.
        const MTP_MIXER: &str = "mtp_hyper_connection_mixer_patch.safetensors";
        if dir.join(MTP_MIXER).exists() { extra.push(MTP_MIXER); }
        let t_open = std::time::Instant::now();
        let ck = Checkpoint::open(dir, &extra, Device::Cuda(0));
        eprintln!("[qwen] checkpoint index: {} tensors in {:.2}s", ck.tensors.len(), t_open.elapsed().as_secs_f64());
        let (n, eos) = (cf.layers as i64, cf.eos);
        // Qwen4: no MTP yet (M4; QWEN_MTP=1 loads it anyway)
        let mtp_on = std::env::var("QWEN_MTP").map_or(cf.arch == cfg::Arch::Qwen38, |v| v != "0") && Linear::present(&ck, "mtp.fc_hidden");
        let t_load = std::time::Instant::now();
        // the preloads below, in their order
        let mut ahead: Vec<String> = (0..n).map(|i| format!("{P}layers.{i}.")).collect();
        ahead.extend([format!("{P}embed_tokens."), format!("{P}hyper_connection_mixer."), "lm_head.".into()]);
        if mtp_on { ahead.push("mtp.".into()); }
        if vis { ahead.push("model.visual.".into()); }
        ck.read_ahead(&ahead);
        let mut layers = Vec::new();
        for i in 0..n {
            let key = format!("{P}layers.{i}");
            ck.preload(&format!("{key}."));
            let attn = if cf.gdn_layer[i as usize] { Attn::Gdn(Gdn::load(&ck, &format!("{key}.linear_attn"))) }
                       else { Attn::Qsa(Qsa::load(&ck, &format!("{key}.self_attn"))) };
            let ple = cf.ple_layers.contains(&i).then(|| Ple::load(&ck, &format!("{key}.ple"), eos));
            let hca = Hc::load(&ck, &format!("{key}.attn_hyper_connection"), true);
            let hcm = Hc::load(&ck, &format!("{key}.mlp_hyper_connection"), true);
            if let Some(cl) = crate::ablate::clamp() {
                cl.register(&hca.w1, i as usize, 0);
                cl.register(&hcm.w1, i as usize, 1);
            }
            layers.push(Layer { idx: Some(i as usize), ple, hca, attn, hcm, moe: Moe::load(&ck, &format!("{key}.mlp")) });
            ck.clear_cache();
            if i % 8 == 7 { eprintln!("[qwen] loaded {} layers", i + 1); }
        }
        ck.preload(&format!("{P}embed_tokens."));
        let embed = ck.get(&format!("{P}embed_tokens.weight"));
        let embed = match crate::ablate::get() { Some(a) => a.ortho_rows(0, &embed), None => embed };
        let vocab = embed.size()[0];
        assert_eq!(vocab, cf.vocab, "embed_tokens rows");
        ck.preload(&format!("{P}hyper_connection_mixer."));
        let mixer = Hc::load(&ck, &format!("{P}hyper_connection_mixer"), false);
        ck.preload("lm_head.");
        let lm_head = Linear::load(&ck, "lm_head");
        ck.clear_cache();
        let mtp = mtp_on.then(|| {
            ck.preload("mtp.");
            let m = Mtp::load(&ck);
            ck.clear_cache();
            m
        });
        let vision = vis.then(|| {
            let t_vis = std::time::Instant::now();
            ck.preload("model.visual.");
            let v = super::vision::Vision::load(&ck, &ck.cfg);
            ck.clear_cache();
            crate::rtorch::Cuda::synchronize(0);
            let gib = v.bytes().map_or(String::new(), |b| format!(", {:.3} GiB resident", b as f64 / (1u64 << 30) as f64));
            eprintln!("[qwen-vision] {} in {:.2}s{gib}", v.describe(), t_vis.elapsed().as_secs_f64());
            v
        });
        ck.finish_ahead();
        // QWEN_KEEP_SHARD_CACHE=1: leave the loaded shards in the page cache
        if std::env::var("QWEN_KEEP_SHARD_CACHE").as_deref() != Ok("1") { ck.release_shards(&["ngram_embedding.safetensors"]); }
        std::mem::forget(ck);   // keep the mmaps (n-gram table rows are read from it)
        let t_dh = std::time::Instant::now();
        let vocab_file = |v: &str| super::draft_vocab::resolve(dir, v);   // M4b: next to the model (was the Qwen3.8 path for both)
        let load_keep = |f: &str| -> Vec<i64> { serde_json::from_slice(&std::fs::read(f).unwrap()).expect("draft vocab json") };
        let dv = vocab_file(&std::env::var("QWEN_DRAFT_VOCAB").unwrap_or_else(|_| "65536".into()));
        // L2 (drafts only), 2026-10-07 same-process A/B at one sequence: Q4 +3..7% tok/s over Q8, same acceptance
        let q4 = std::env::var("QWEN_DRAFT_Q4").as_deref() != Ok("0");
        let draft_head = (mtp.is_some() && !dv.is_empty() && !dv.ends_with("_0.json") && Path::new(&dv).exists())
            .then(|| DraftHead::build(&lm_head, load_keep(&dv), q4, std::env::var("QWEN_DRAFT_Q4_TILED").as_deref() != Ok("0")));
        // QWEN_DRAFT_ALTS="q4:65536;q8:49152": extra heads for same-process A/B (QWEN_DRAFT_PICK=i at graph capture);
        // q4 is tiled, q4r the row layout
        let draft_alts: Vec<DraftHead> = std::env::var("QWEN_DRAFT_ALTS").unwrap_or_default().split(';').filter(|a| a.contains(':')).map(|a| {
            let (kind, v) = a.split_once(':').unwrap();
            DraftHead::build(&lm_head, load_keep(&vocab_file(v)), kind.starts_with("q4"), kind == "q4")
        }).collect();
        if draft_head.is_some() { eprintln!("[qwen] draft heads built in {:.1}s", t_dh.elapsed().as_secs_f64()); }
        crate::rtorch::Cuda::synchronize(0);
        eprintln!("[qwen] weights loaded in {:.1}s", t_load.elapsed().as_secs_f64());
        let (cw, cb, ce, ct) = c12_stats();
        if ct > 0 {
            eprintln!("[qwen] C12 decode copies (QWEN4_C12): {ct} linears, {:.3} G weights in {:.2} GiB ({:.2} of BF16), escape rate {:.2e}",
                      cw as f64 / 1e9, cb as f64 / (1u64 << 30) as f64, cb as f64 / (2 * cw) as f64, ce as f64 / cw as f64);
        }
        let nx = EXL3_LINEARS.load(std::sync::atomic::Ordering::Relaxed);
        if nx > 0 {
            eprintln!("[qwen] EXL3 backbone: {nx} linears from trellis tensors (shadowing their BF16 weights); lm_head {}; prefill weights {}",
                      if lm_head.exl3().is_some() { "EXL3 (full-vocabulary GEMV, no FP8 coarse head)" } else { "BF16" },
                      match PF_LINEARS.load(std::sync::atomic::Ordering::Relaxed) { 0 => "EXL3 (fp32-output GEMM)".to_string(),
                          p => format!("BF16 for {p} of them (their shadowed originals; QWEN4_PREFILL_W=exl3: EXL3)") });
        }
        let nxe = EXL3_EXPERTS.load(std::sync::atomic::Ordering::Relaxed);
        if nxe > 0 { eprintln!("[qwen] EXL3 routed experts: {nxe} linears from trellis tensors (their FP8 originals not loaded)"); }
        let t_hf = std::time::Instant::now();
        let head_fp8 = match (&lm_head, head_mode().as_str()) {
            (Linear::Bf16(l), "coarse" | "fp8") => Some(HeadFp8::build(l)),
            _ => None,
        };
        if head_fp8.is_some() { crate::rtorch::Cuda::synchronize(0); eprintln!("[qwen] output head FP8 copy built in {:.2}s", t_hf.elapsed().as_secs_f64()); }
        Model { layers, embed, mixer, lm_head, vocab, mtp, draft_head, draft_alts, vision, head_fp8 }
    }

    /// The KV pool for sequence stores (`tokens` a multiple of 4).
    pub fn new_kv_pool(&self, tokens: i64) -> KvPool {
        KvPool { tokens, layers: self.layers.iter().map(|l| matches!(l.attn, Attn::Qsa(_)).then(|| pool_layer(tokens))).collect(),
                 mtp: self.mtp.as_ref().map(|_| pool_layer(tokens)), mtab: Tensor::zeros([tokens, 3], (Kind::Int, Device::Cuda(0))) }
    }

    /// A sequence whose attention caches are positions [base, base + len) of the pool (base, len multiples of 4); it holds
    /// len - 16 positions (the MTP draft steps write up to 16 past them).
    pub fn new_seq_in(&self, pool: &KvPool, base: i64, len: i64) -> Seq {
        assert!(base % 4 == 0 && len % 4 == 0 && base + len <= pool.tokens && len > 16);
        let (mtab, mctl) = (pool.mtab.narrow(0, base, len), Tensor::zeros([2], (Kind::Int, Device::Cuda(0))));
        let layers = self.layers.iter().zip(&pool.layers).map(|(l, p)| match l.attn {
            Attn::Gdn(_) => gdn_state(),
            Attn::Qsa(_) => pool_view(p.as_ref().unwrap(), base, len, &mtab, &mctl),
        }).collect();
        Seq { layers, ple_win: Tensor::zeros([cfg::PLE_WIN, H * cfg::d()], (Kind::Float, Device::Cuda(0))), ids: vec![], pos: 0, cap: len - 16, pending: None, gp: Default::default(),
              mtp: pool.mtp.as_ref().map(|p| pool_view(p, base, len, &mtab, &mctl)), mtab, mctl }
    }

    /// Move or extend a pool sequence to positions [base, base + len) (its RoPE mode stays): with `copy` its positional caches
    /// (attention KV, pooled index keys, mRoPE rows) are copied over from the old range first, which must not overlap the new
    /// one; without it the new range starts where the old one does and only grows. The state that is not per position
    /// (GDN states, index-key rings, PLE window, ids) stays as it is. Graphs captured on the old views must be dropped.
    pub fn reseat(&self, seq: &mut Seq, pool: &KvPool, base: i64, len: i64, copy: bool) {
        assert!(base % 4 == 0 && len % 4 == 0 && base + len <= pool.tokens && len > 16);
        let mtab = pool.mtab.narrow(0, base, len);
        let old = seq.mtab.size()[0];
        if copy { mtab.narrow(0, 0, old.min(len)).copy_(&seq.mtab.narrow(0, 0, old.min(len))); }
        let move_layer = |st: &mut LayerState, p: &[Tensor; 5], mtab: &Tensor| {
            let LayerState::Qsa { kc, ks, vc, vs, pooled, ring, yarn, mctl, .. } = st else { unreachable!() };
            let LayerState::Qsa { kc: k2, ks: s2, vc: v2, vs: w2, pooled: p2, .. } = pool_view(p, base, len, mtab, mctl) else { unreachable!() };
            if copy {
                let n = kc.size()[0].min(len);
                for (a, b) in [(&k2, &*kc), (&s2, &*ks), (&v2, &*vc), (&w2, &*vs)] { a.narrow(0, 0, n).copy_(&b.narrow(0, 0, n)); }
                p2.narrow(0, 0, n / 4).copy_(&pooled.narrow(0, 0, n / 4));
            }
            *st = LayerState::Qsa { kc: k2, ks: s2, vc: v2, vs: w2, pooled: p2, ring: ring.shallow_clone(), yarn: *yarn,
                                    mtab: mtab.shallow_clone(), mctl: mctl.shallow_clone() };
        };
        for (st, p) in seq.layers.iter_mut().zip(&pool.layers) {
            if let Some(p) = p { move_layer(st, p, &mtab); }
        }
        if let (Some(st), Some(p)) = (seq.mtp.as_mut(), pool.mtp.as_ref()) { move_layer(st, p, &mtab); }
        seq.mtab = mtab;
        seq.cap = len - 16;
    }

    /// Save the state of `seq` that is not per position (GDN states and conv windows, index-key rings, PLE window, ids) and the
    /// MTP head's pending row `pend` into `slot` (buffers reused): a prompt checkpoint. The positional caches stay in the
    /// sequence's range, valid as long as nothing rewrites the positions before the checkpoint.
    pub fn ckpt_save(&self, seq: &Seq, pend: &Tensor, slot: &mut Option<Ckpt>) {
        assert!(seq.pending.is_none(), "checkpoint with an uncommitted chain");
        let mut src: Vec<&Tensor> = Vec::new();
        for st in seq.layers.iter().chain(seq.mtp.iter()) {
            match st { LayerState::Gdn { s, conv } => { src.push(s); src.push(conv); } LayerState::Qsa { ring, .. } => src.push(ring) }
        }
        src.push(&seq.ple_win);
        src.push(pend);
        match slot {
            Some(c) if c.t.len() == src.len() && c.t.iter().zip(&src).all(|(a, b)| a.size() == b.size()) => {
                for (a, b) in c.t.iter().zip(&src) { a.shallow_clone().copy_(b); }
                c.ids.clone_from(&seq.ids);
            }
            _ => *slot = Some(Ckpt { ids: seq.ids.clone(), t: src.iter().map(|t| t.copy()).collect() }),
        }
    }

    /// RoPE mode of `seq` (0 = native, 1 = YaRN), from its QSA layers.
    pub fn yarn_mode(seq: &Seq) -> i32 {
        seq.layers.iter().find_map(|st| match st { LayerState::Qsa { yarn, .. } => Some(*yarn), _ => None }).unwrap_or(0)
    }

    /// Positional QSA KV slices [0..len) (and pooled [0..len/4]) of every QSA layer (main + MTP) for persistent prefix cache.
    pub fn pcache_qsa_slices(&self, seq: &Seq, len: i64) -> Vec<Tensor> {
        let mut out = Vec::new();
        for st in seq.layers.iter().chain(seq.mtp.iter()) {
            if let LayerState::Qsa { kc, ks, vc, vs, pooled, .. } = st {
                out.push(kc.narrow(0, 0, len));
                out.push(ks.narrow(0, 0, len));
                out.push(vc.narrow(0, 0, len));
                out.push(vs.narrow(0, 0, len));
                out.push(pooled.narrow(0, 0, len / 4));
            }
        }
        out
    }

    /// Restore positional QSA KV slices [0..len) (and pooled [0..len/4]) from a persistent prefix cache entry.
    pub fn pcache_qsa_restore(&self, seq: &mut Seq, len: i64, qsa: &[Tensor]) -> bool {
        let mut it = qsa.iter();
        for st in seq.layers.iter_mut().chain(seq.mtp.iter_mut()) {
            if let LayerState::Qsa { kc, ks, vc, vs, pooled, .. } = st {
                let (Some(k), Some(s), Some(v), Some(w), Some(p)) = (it.next(), it.next(), it.next(), it.next(), it.next()) else { return false };
                if k.size()[0] != len || s.size()[0] != len || v.size()[0] != len || w.size()[0] != len || p.size()[0] != len / 4 { return false; }
                let _ = kc.narrow(0, 0, len).copy_(k);
                let _ = ks.narrow(0, 0, len).copy_(s);
                let _ = vc.narrow(0, 0, len).copy_(v);
                let _ = vs.narrow(0, 0, len).copy_(w);
                let _ = pooled.narrow(0, 0, len / 4).copy_(p);
            }
        }
        it.next().is_none()
    }

    /// Return `seq` to the checkpoint (position ckpt.ids.len()); returns the MTP head's pending row there.
    pub fn ckpt_restore(&self, seq: &mut Seq, c: &Ckpt) -> Tensor {
        Self::gdn_discard(seq);
        let mut it = c.t.iter();
        for st in seq.layers.iter_mut().chain(seq.mtp.iter_mut()) {
            match st {
                LayerState::Gdn { s, conv } => { s.copy_(it.next().unwrap()); conv.copy_(it.next().unwrap()); }
                LayerState::Qsa { ring, .. } => { ring.copy_(it.next().unwrap()); }
            }
        }
        seq.ple_win.copy_(it.next().unwrap());
        seq.ids.clone_from(&c.ids);
        seq.pos = c.ids.len() as i64;
        seq.pending = None;
        it.next().unwrap().copy()
    }

    pub fn new_seq(&self, cap: i64) -> Seq {
        let cap = (cap + 3) / 4 * 4;
        let (mtab, mctl) = (Tensor::zeros([cap + 16, 3], (Kind::Int, Device::Cuda(0))), Tensor::zeros([2], (Kind::Int, Device::Cuda(0))));
        let layers = self.layers.iter().map(|l| match l.attn {
            Attn::Gdn(_) => gdn_state(),
            Attn::Qsa(_) => qsa_state(cap, &mtab, &mctl),
        }).collect();
        let mtp = self.mtp.as_ref().map(|_| { let mut st = qsa_state(cap + 16, &mtab, &mctl); if let LayerState::Qsa { yarn, .. } = &mut st { *yarn = yarn_for(cap); } st });
        Seq { layers, ple_win: Tensor::zeros([cfg::PLE_WIN, H * cfg::d()], (Kind::Float, Device::Cuda(0))), ids: vec![], pos: 0, cap, pending: None, mtp, mtab, mctl, gp: Default::default() }
    }

    /// The sequence's mRoPE positions: `pos` [n][3] for its first n tokens (a prompt with images / videos) and the delta of
    /// the tokens after them (position = index - delta); an empty table for text (position = index).
    pub fn set_mrope(&self, seq: &Seq, pos: &[[i32; 3]], delta: i64) {
        let n = pos.len() as i64;
        assert!(n <= seq.mtab.size()[0], "mRoPE table");
        if n > 0 {
            let flat: Vec<i32> = pos.iter().flat_map(|p| p.iter().copied()).collect();
            let _ = seq.mtab.narrow(0, 0, n).copy_(&Tensor::from_slice(&flat).view([n, 3]).to_device(Device::Cuda(0)));
        }
        let _ = seq.mctl.shallow_clone().copy_(&Tensor::from_slice(&[n as i32, delta as i32]).to_device(Device::Cuda(0)));
    }

    /// Reuse a sequence for a new prompt: zero the recurrent state (attention caches are position-addressed
    /// and every read is preceded by a write at the new positions).
    /// Apply a fused commit's pending rows to the GDN states (and clear them): before anything else uses the states.
    pub fn gdn_flush(&self, seq: &Seq) {
        let Some(gp) = seq.gp.get() else { return };
        for (li, l) in self.layers.iter().enumerate() {
            if let (Attn::Gdn(g), LayerState::Gdn { s, .. }) = (&l.attn, &seq.layers[li]) {
                let y = gp.y.get(li as i64);
                ffi::gdn_recur_segs_p(&y, &gp.ab.get(li as i64), &y, &g.a_log, &g.dt_bias, &g.norm, &ffi::Segs::new(&[(0, 0)], &[s]), None, None,
                                      false, &[seq.gptr(li)]);
            }
        }
        let _ = gp.pn.shallow_clone().zero_();
    }
    /// Drop a fused commit's pending rows (the states are being replaced).
    fn gdn_discard(seq: &Seq) { if let Some(gp) = seq.gp.get() { let _ = gp.pn.shallow_clone().zero_(); } }

    pub fn reset(&self, seq: &mut Seq) {
        Self::gdn_discard(seq);
        for st in seq.layers.iter_mut() {
            if let LayerState::Gdn { s, conv } = st { let _ = s.zero_(); let _ = conv.zero_(); }
        }
        let _ = seq.ple_win.zero_();
        let _ = seq.mctl.zero_();
        seq.ids.clear();
        seq.pos = 0;
        seq.pending = None;
    }

    /// Rows `ids` (<= 16) at the sequence's position; returns logits [R, vocab]. With commit = false the
    /// recurrent state is left untouched (call `commit` with the accepted row count afterwards).
    pub fn step(&self, seq: &mut Seq, ids: &[i64], commit: bool) -> Tensor {
        assert!(ids.len() as i64 <= MAX_ROWS);
        self.run(seq, ids, commit, false).0
    }

    /// Prompt rows (layer-major passes of prefill_macro() tokens); returns the logits of the last row [1, vocab].
    pub fn prefill(&self, seq: &mut Seq, ids: &[i64]) -> Tensor {
        let mut last = None;
        if decode_prefill() {
            for c in ids.chunks(decode_prefill_rows()) { last = Some(self.run(seq, c, true, true).0); }
            return last.expect("empty prompt");
        }
        if std::env::var("QWEN_PREFILL_CM").as_deref() == Ok("1") {   // A/B: chunk-major (a whole forward per chunk)
            let _p = PrefillScope::new();
            for c in ids.chunks(prefill_chunk() as usize) { last = Some(self.run(seq, c, true, true).0); }
            return last.expect("empty prompt");
        }
        let mc = prefill_macro() as usize;
        let mut pre: Option<PlePrefetch> = None;
        let mut off = 0usize;
        while off < ids.len() {
            let end = (off + mc).min(ids.len());
            let next_pre = if end < ids.len() {
                let nend = (end + mc).min(ids.len());
                self.ple_prefetch(ids, end, nend - end)
            } else { None };
            last = Some(self.prefill_lm_mm_pre(seq, &ids[off..end], None, pre.take()).0);
            pre = next_pre;
            off = end;
        }
        last.expect("empty prompt")
    }

    /// Prefill `ids` (as `prefill`) and return the logits of its last n rows [n, vocab] (n <= the last pass's rows): the prefill
    /// path's own logits (tail KL against the golden arms, QWEN_TAIL_PREFILL in qwen-gen). With a layer dump on, n is all rows
    /// and the dump gets `mixed` / `logits` too.
    pub fn prefill_tail(&self, seq: &mut Seq, ids: &[i64], n: usize) -> Tensor {
        let _g = crate::rtorch::no_grad_guard();
        assert!(!decode_prefill() && n >= 1 && n <= ids.len());
        let mc = prefill_macro() as usize;
        let mut pre: Option<PlePrefetch> = None;
        let mut x = None;
        let mut off = 0usize;
        while off < ids.len() {
            let end = (off + mc).min(ids.len());
            let next_pre = if end < ids.len() {
                let nend = (end + mc).min(ids.len());
                self.ple_prefetch(ids, end, nend - end)
            } else { None };
            let (_, xc) = self.prefill_lm_mm_pre(seq, &ids[off..end], None, pre.take());
            if end == ids.len() { x = Some(xc); }
            pre = next_pre;
            off = end;
        }
        let x = x.unwrap();
        let t = x.size()[0];
        assert!(n as i64 <= t, "tail longer than the last prefill pass");
        let (_, s) = self.mixer.mix(&x.narrow(0, t - n as i64, n as i64).contiguous());
        let s = crate::ablate::clamp_final(s);
        let lg = self.lm_head.fwd(&s);
        if ldump::on() { ldump::put("mixed", &s); ldump::put("logits", &lg); }
        lg
    }

    /// One layer-major prefill pass of `ids` at the sequence position (state committed): every layer runs on all
    /// rows (`layer_prefill`, attention sub-chunks of prefill_chunk()). Returns (last-row logits [1, vocab],
    /// stacks of all rows [T, 4, 2560]).
    pub fn prefill_lm(&self, seq: &mut Seq, ids: &[i64]) -> (Tensor, Tensor) { self.prefill_lm_mm_pre(seq, ids, None, None) }

    /// `prefill_lm` with multimodal rows: vrows = (rows of the chunk, their vision embeddings [k, 2560]) replace the
    /// placeholders' token embeddings (in every stream, as a token embedding).
    pub fn prefill_lm_mm(&self, seq: &mut Seq, ids: &[i64], vrows: Option<(Vec<i64>, Tensor)>) -> (Tensor, Tensor) {
        self.prefill_lm_mm_pre(seq, ids, vrows, None)
    }

    /// `prefill_lm_mm` with an optional pre-launched NVMe PLE prefetch for this macro-chunk.
    pub fn prefill_lm_mm_pre(&self, seq: &mut Seq, ids: &[i64], vrows: Option<(Vec<i64>, Tensor)>, mut prefetched: Option<PlePrefetch>) -> (Tensor, Tensor) {
        let _g = crate::rtorch::no_grad_guard();
        if decode_prefill() {
            assert!(vrows.is_none(), "multimodal prompts: not with the decode-row prefill");
            let (mut last, mut xs) = (None, vec![]);
            for c in ids.chunks(decode_prefill_rows()) {
                let (lg, x) = self.run(seq, c, true, true);
                last = Some(lg);
                xs.push(x);
            }
            return (last.expect("empty prompt"), Tensor::cat(&xs, 0));
        }
        let _p = PrefillScope::new();
        let t = ids.len() as i64;
        assert!(t > 0 && seq.pending.is_none());
        assert!(seq.pos + t <= seq.cap, "sequence capacity");
        ldump::start();
        let idt = Tensor::from_slice(&vocab_ids(ids)).to_device(Device::Cuda(0));
        let mut x = f32(&self.embed.index_select(0, &idt)).unsqueeze(1).repeat([1, H, 1]).contiguous();
        if let Some((rows, emb)) = vrows {
            let k = rows.len() as i64;
            let src = emb.to_kind(Kind::Float).unsqueeze(1).expand([k, H, cfg::d()], false).contiguous();
            let _ = x.index_copy_(0, &Tensor::from_slice(&rows).to_device(Device::Cuda(0)), &src);
        }
        let rb = self.ple_row_bytes().unwrap_or(0);
        let sub = prefill_chunk();
        let pos = Tensor::arange_start_step(seq.pos, seq.pos + t, sub, (Kind::Int, Device::Cuda(0)));
        let mut pend = None;
        // the n-gram rows are packed on another thread while the layers before the first PLE layer are queued (QWEN_PLE_PACK_SYNC=1:
        // packed first)
        let first_ple = self.layers.iter().position(|l| l.ple.is_some()).unwrap_or(self.layers.len());
        let ple_ref = self.layers.iter().find_map(|l| l.ple.as_ref());
        let (hist, pos0) = (&seq.ids, seq.ids.len());
        let pack = |ple: &Ple| {
            let v = super::vision::vocab_id;
            ple.pack_at(|i| v(if i < pos0 { hist[i] } else { ids[i - pos0] }), pos0, ids.len())
        };
        let overlap = std::env::var("QWEN_PLE_PACK_SYNC").as_deref() != Ok("1");
        let packed: Option<Tensor> = std::thread::scope(|sc| {
            let mut pre = prefetched.take();
            let job = if pre.is_some() { None } else { ple_ref.filter(|_| overlap).map(|p| sc.spawn(move || pack(p))) };
            let mut packed = if pre.is_some() { None } else {
                ple_ref.filter(|_| !overlap).map(|p| {
                    let h = pack(p);
                    let t = Tensor::from_slice(&h).to_device(Device::Cuda(0));
                    super::ple_nvme::recycle_buf(h);
                    t
                })
            };
            let mut job = job;
            for (li, (l, st)) in self.layers.iter().zip(seq.layers.iter()).enumerate() {
                if li == first_ple {
                    if let Some(pf) = pre.take() {
                        let h = pf.take();
                        packed = Some(Tensor::from_slice(&h).to_device(Device::Cuda(0)));
                        super::ple_nvme::recycle_buf(h);
                    } else if let Some(j) = job.take() {
                        let h = j.join().unwrap();
                        packed = Some(Tensor::from_slice(&h).to_device(Device::Cuda(0)));
                        super::ple_nvme::recycle_buf(h);
                    }
                }
                let ple = packed.as_ref().map(|p| (p, rb, &seq.ple_win));
                pend = layer_prefill(l, st, ple, &x, &pos, sub, pend.take());
            }
            packed
        });
        drop(packed);
        flush_apply(&x, pend);
        self.advance(seq, ids, true);
        let (_, s) = self.mixer.mix(&x.narrow(0, t - 1, 1).contiguous());
        let s = crate::ablate::clamp_final(s);
        (self.lm_head.fwd(&s), x)
    }

    /// Logits [n, vocab] of the last n rows of the prefill stacks `x` [T, 4, D] (prefill_tail's head; M6 qwen-mm-tail).
    pub fn rows_logits(&self, x: &Tensor, n: i64) -> Tensor {
        let t = x.size()[0];
        let (_, s) = self.mixer.mix(&x.narrow(0, t - n, n).contiguous());
        let s = crate::ablate::clamp_final(s);
        self.lm_head.fwd(&s)
    }

    /// MTP catch-up over many prompt rows, layer-major: hidden [n, 4, 2560] (target stacks), ids [n] (next tokens) at
    /// positions pos0..; returns (logits of the last row [1, Vd], output stacks [n, 4, 2560]).
    pub fn mtp_prefill(&self, seq: &mut Seq, hidden: &Tensor, ids: &[i64], pos0: i64) -> (Tensor, Tensor) {
        let m = self.mtp.as_ref().expect("no MTP head");
        let n = ids.len() as i64;
        let _p = PrefillScope::new();
        if n <= MAX_ROWS { return self.mtp_run(seq, hidden, ids, pos0, true); }
        let idt = Tensor::from_slice(&vocab_ids(ids)).to_device(Device::Cuda(0));
        let e = f32(&self.embed.index_select(0, &idt));
        let e = m.fc_e.fwd(&((&e * (e.square().mean_dim(-1, true, Kind::Float) + 1e-6).rsqrt()) * &m.ne1).contiguous());
        let hf = hidden.reshape([n, H * cfg::d()]);
        let hn = (&hf * (hf.square().mean_dim(-1, true, Kind::Float) + 1e-6).rsqrt()) * &m.nh1;
        let h = m.fc_h.fwd(&hn.reshape([n * H, cfg::d()]).contiguous()).view([n, H, cfg::d()]);
        let x = (h + e.unsqueeze(1)).contiguous();
        let sub = prefill_chunk();
        let pos = Tensor::arange_start_step(pos0, pos0 + n, sub, (Kind::Int, Device::Cuda(0)));
        let pend = layer_prefill(&m.layer, seq.mtp.as_ref().unwrap(), None, &x, &pos, sub, None);
        flush_apply(&x, pend);
        let (_, s) = m.mixer.mix(&x.narrow(0, n - 1, 1).contiguous());
        let lg = match self.head() { Some(h) => h.fwd(&s), None => self.lm_head.fwd(&s) };
        (lg, x)
    }

    /// QWEN_MTP_PREFILL_TAIL=n (L2, drafts only; default 0 = off): a prompt's MTP catch-up covers only its last n rows. Returns
    /// the first position to catch up for a prompt of `len` tokens (positions before it are zeroed in the MTP cache).
    pub fn mtp_tail_from(&self, len: usize) -> i64 {
        let n: usize = std::env::var("QWEN_MTP_PREFILL_TAIL").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        if n == 0 || len <= n { 0 } else { (len - n) as i64 }
    }
    /// Debug: write the sequence state (fp32) to <prefix>_<layer>_<name>.f32 (layer 99: PLE window).
    pub fn dump_state(&self, seq: &Seq, prefix: &str) {
        let w = |t: &Tensor, name: String| {
            let v: Vec<f32> = Vec::try_from(t.to_kind(Kind::Float).to_device(Device::Cpu).flatten(0, -1)).unwrap();
            std::fs::write(format!("{prefix}_{name}.f32"), unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }).unwrap();
        };
        for (li, st) in seq.layers.iter().enumerate() {
            match st {
                LayerState::Gdn { s, conv } => { w(s, format!("{li}_s")); w(conv, format!("{li}_conv")); }
                LayerState::Qsa { kc, ks, vc, pooled, ring, .. } => {
                    let n = seq.pos;
                    w(&kc.narrow(0, 0, n), format!("{li}_kc")); w(&ks.narrow(0, 0, n), format!("{li}_ks")); w(&vc.narrow(0, 0, n), format!("{li}_vc"));
                    w(&pooled.narrow(0, 0, n / 4), format!("{li}_pooled")); w(ring, format!("{li}_ring"));
                }
            }
        }
        w(&seq.ple_win, "99_win".into());
    }

    /// Zero the MTP cache rows of positions [from, to) (skipped by a tail-only catch-up: no stale keys from an earlier
    /// sequence of the store).
    pub fn mtp_clear(&self, seq: &Seq, from: i64, to: i64) {
        if to <= from { return; }
        if let Some(LayerState::Qsa { kc, vc, pooled, .. }) = &seq.mtp {
            let _ = kc.narrow(0, from, to - from).zero_();
            let _ = vc.narrow(0, from, to - from).zero_();
            let (g0, g1) = (from / 4, (to + 3) / 4);
            let _ = pooled.narrow(0, g0, g1 - g0).zero_();
        }
    }

    /// The draft head in use: QWEN_DRAFT_PICK=i (read per call, i.e. at graph capture) selects QWEN_DRAFT_ALTS[i - 1].
    fn head(&self) -> Option<&DraftHead> {
        match std::env::var("QWEN_DRAFT_PICK").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(i) if i >= 1 && i <= self.draft_alts.len() => Some(&self.draft_alts[i - 1]),
            _ => self.draft_head.as_ref(),
        }
    }

    /// Rows `ids` at the sequence position; returns (logits [R or 1, vocab], stream stacks [R, 4, 2560]).
    pub fn run(&self, seq: &mut Seq, ids: &[i64], commit: bool, last_only: bool) -> (Tensor, Tensor) {
        let r = ids.len() as i64;
        assert!(r > 0 && seq.pending.is_none());
        assert!(seq.pos + r <= seq.cap, "sequence capacity");
        let idt = Tensor::from_slice(&vocab_ids(ids)).to_device(Device::Cuda(0));
        let pos = Tensor::from_slice(&[seq.pos as i32]).to_device(Device::Cuda(0));
        let packed = self.ple_pack(seq, ids).map(|h| Tensor::from_slice(&h).to_device(Device::Cuda(0)));
        let out = self.run_dev(seq, &idt, &pos, packed.as_ref(), r, commit, last_only);
        self.advance(seq, ids, commit);
        out
    }

    /// Host bookkeeping after a forward: committed rows extend the history, pending rows wait for `commit`.
    pub fn advance(&self, seq: &mut Seq, ids: &[i64], commit: bool) {
        if commit { seq.ids.extend_from_slice(ids); seq.pos += ids.len() as i64; }
        else if let Some(p) = seq.pending.as_mut() { p.ids = ids.to_vec(); }
    }

    /// n-gram row lookups served by (hot rows, run-time cache, table) so far
    pub fn ngram_stats(&self) -> Option<[u64; 4]> { self.layers.iter().find_map(|l| l.ple.as_ref()).map(|p| p.tier_stats()) }

    /// Packed n-gram rings for rows `ids` appended at the sequence position (None without a PLE layer).
    pub fn ple_row_bytes(&self) -> Option<i64> { self.layers.iter().find_map(|l| l.ple.as_ref()).map(|p| p.row_bytes()) }

    pub fn ple_pack(&self, seq: &Seq, ids: &[i64]) -> Option<Vec<u8>> {
        let ple = self.layers.iter().find_map(|l| l.ple.as_ref())?;
        let h = seq.ids.len();
        assert_eq!(h as i64, seq.pos);
        let v = super::vision::vocab_id;
        Some(ple.pack_at(|i| v(if i < h { seq.ids[i] } else { ids[i - h] }), h, ids.len()))
    }

    /// batch-pack multiple sequences into one parallel NVMe gather.
    pub fn ple_pack_batch(&self, seqs: &[&Seq], rows: &[Vec<i64>]) -> Option<Vec<u8>> {
        let ple = self.layers.iter().find_map(|l| l.ple.as_ref())?;
        Some(ple.pack_batch(seqs, rows))
    }

    /// whether the PLE n-gram table is kept on NVMe (QWEN4_PLE_NVME=1).
    pub fn ple_nvme(&self) -> bool {
        self.layers.iter().find_map(|l| l.ple.as_ref()).is_some_and(|p| p.nvme.is_some())
    }

    pub fn ple_nvme_io(&self) -> Option<&'static str> {
        self.layers.iter().find_map(|l| l.ple.as_ref()).and_then(|p| p.nvme.as_ref()).map(|(n, _)| super::ple_nvme::io_mode_name(n.mode))
    }

    pub fn ple_nvme_stats(&self) -> Option<(u64, u64, u64, u64)> {
        self.layers.iter().find_map(|l| l.ple.as_ref()).and_then(|p| p.nvme.as_ref()).map(|(n, _)| n.stats())
    }

    /// spawn asynchronous NVMe prefetch for `full_ids[start..start+len]`.
    pub fn ple_prefetch(&self, full_ids: &[i64], start: usize, len: usize) -> Option<PlePrefetch> {
        self.layers.iter().find_map(|l| l.ple.as_ref())?.spawn_prefetch(full_ids, start, len)
    }

    /// Device part of a forward: ids [R] int64, pos [1] int32 and the packed PLE rings live on the device, so the
    /// whole call is graph-capturable. Leaves `seq.pending` (commit = false) without its host ids.
    #[allow(clippy::too_many_arguments)]
    pub fn run_dev(&self, seq: &mut Seq, idt: &Tensor, pos: &Tensor, packed: Option<&Tensor>, r: i64, commit: bool, last_only: bool) -> (Tensor, Tensor) {
        let (lg, x, pend) = self.run_batch_dev(&[&*seq], idt, pos, packed, &[(0, r)], commit, last_only);
        if !commit { seq.pending = Some(pend); }
        (lg, x)
    }

    /// Batched forward of several sequences (segment g = rows [r0, r0 + t) of `seqs[g]` at position pos[g], device int
    /// [segments]; packed PLE rings concatenated in row order). Returns (logits [R or 1, vocab], stacks [R, 4, 2560],
    /// the pending chain of all rows when commit = false).
    #[allow(clippy::too_many_arguments)]
    pub fn run_batch_dev(&self, seqs: &[&Seq], idt: &Tensor, pos: &Tensor, packed: Option<&Tensor>, rows: &[(i64, i64)], commit: bool,
                         last_only: bool) -> (Tensor, Tensor, Pending) {
        let r = idt.size()[0];
        let x = f32(&self.embed.index_select(0, idt)).unsqueeze(1).repeat([1, H, 1]).contiguous();
        ldump::start();
        let dump = ldump::on();
        let mut pend = Pending { gdn: vec![], ple_nrm: None, ids: vec![], fused: false };
        pend.fused = !commit && FUSE.with(|c| c.get());
        // each layer's MoE update is added inside the next layer's attn HC norm (QWEN_DEC_APPLY_SPLIT=1, read per call:
        // added right away; bitwise equal)
        let split = dump || std::env::var("QWEN_DEC_APPLY_SPLIT").as_deref() == Ok("1");
        let mut upd: PendApply = None;
        for (li, l) in self.layers.iter().enumerate() {
            if let Some(ple) = &l.ple {
                flush_apply(&x, upd.take());
                let wins: Vec<&Tensor> = seqs.iter().map(|s| &s.ple_win).collect();
                let x0 = dump.then(|| x.copy());
                let nrm = ple.apply(&x, packed.expect("PLE rings"), rows, &wins);
                if let Some(x0) = x0 { ldump::put(&ldump::lname(li, "ple_out"), &(&x - x0)); }
                if let Some(i) = l.idx { crate::ablate::apply(i, &x); }
                if commit { for (&(r0, t), w) in rows.iter().zip(&wins) { ffi::ple_commit(w, &nrm.narrow(0, r0, t), t, None); } }
                else { pend.ple_nrm = Some(nrm); }
            }
            let sts: Vec<&LayerState> = seqs.iter().map(|s| &s.layers[li]).collect();
            let prev = upd.take();
            if pend.fused && matches!(l.attn, Attn::Gdn(_)) { GPTRS.with(|g| *g.borrow_mut() = Some(seqs.iter().map(|s| s.gptr(li)).collect())); }
            let (p, u) = block_pend(l, &sts, &x, rows, pos, commit, prev.as_ref().map(|(a, b)| (a, b)));
            // the recurrence must have applied the pending rows (the commit will only copy this round's)
            assert!(GPTRS.with(|g| g.borrow_mut().take()).is_none(), "fused commit: layer {li}'s recurrence did not take the pending rows");
            pend.gdn.push(p);
            upd = u;
            if split { flush_apply(&x, upd.take()); }
            if dump { ldump::put(&ldump::lname(li, "X"), &x); }
        }
        flush_apply(&x, upd);
        let xl = if last_only && !dump { x.narrow(0, r - 1, 1).contiguous() } else { x.shallow_clone() };
        let (_, s) = self.mixer.mix(&xl);
        let s = crate::ablate::clamp_final(s);
        let lg = self.out_head(&s);
        if dump {
            ldump::put("mixed", &s);
            ldump::put("logits", &lg);
            return (if last_only { lg.narrow(0, r - 1, 1) } else { lg }, x, pend);
        }
        (lg, x, pend)
    }

    /// Output head on the head inputs s [R, hidden] fp32: the exact head, or (decode rows, QWEN4_HEAD) the FP8 head / the
    /// coarse + exact-rescoring form for a declared top-k consumer (`with_head_topk`).
    fn out_head(&self, s: &Tensor) -> Tensor {
        let r = s.size()[0];
        let (Some(h), Linear::Bf16(l)) = (&self.head_fp8, &self.lm_head) else { return self.lm_head.fwd(s) };
        if r > DEC_ROWS { return self.lm_head.fwd(s); }
        let mode = head_mode();
        let k = head_topk();
        let x = Bf16Lin::gemv_input(s);
        let out = emp(&[r, self.vocab], Kind::Float);
        if mode == "fp8" { ffi::head_fp8(&x, r, &h.q, &h.sc, &out); return out; }
        if mode != "coarse" || k == 0 || k > HEAD_CERT_TOP { return self.lm_head.fwd(s); }
        let c: i64 = std::env::var("QWEN4_HEAD_C").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
        match super::sampler::head_rows() {   // M4b/M4c: per-row consumers with penalties (qwen-serve)
            Some(rows) => super::sampler::head_coarse_pen(&x, r, &h.q, &h.sc, &h.b, c, HEAD_CERT_TOP as i64, &l.job(&out), &out, &h.guard, &h.cert, rows),
            None => ffi::head_coarse(&x, r, &h.q, &h.sc, &h.b, c, HEAD_CERT_TOP as i64, &l.job(&out), &out, &h.guard, &h.cert),
        }
        out
    }
    /// Rows of the last coarse head call that were certified (diagnostics; device int [<= 64]).
    pub fn head_cert(&self) -> Option<&Tensor> { self.head_fp8.as_ref().map(|h| &h.cert) }

    /// The output head's input (final HC mix, fp32 [R, hidden]) of stream stacks x [R, 4, hidden].
    pub fn head_input(&self, x: &Tensor) -> Tensor { crate::ablate::clamp_final(self.mixer.mix(&x.contiguous()).1) }

    /// Token id of an MTP logits column (draft head columns are a sub-vocabulary).
    pub fn draft_token(&self, col: i64) -> i64 { self.head().map_or(col, |h| h.keep[col as usize]) }

    /// MTP rows: hidden [n, 4, 2560] (target or previous MTP stacks), ids [n] (the next tokens), positions
    /// pos0..; returns (logits [n or 1, vocab], output stacks [n, 4, 2560]).
    pub fn mtp_run(&self, seq: &mut Seq, hidden: &Tensor, ids: &[i64], pos0: i64, last_only: bool) -> (Tensor, Tensor) {
        let idt = Tensor::from_slice(&vocab_ids(ids)).to_device(Device::Cuda(0));
        let pos = Tensor::from_slice(&[pos0 as i32]).to_device(Device::Cuda(0));
        self.mtp_dev(seq, hidden, &idt, &pos, last_only)
    }

    pub fn mtp_dev(&self, seq: &mut Seq, hidden: &Tensor, idt: &Tensor, pos: &Tensor, last_only: bool) -> (Tensor, Tensor) {
        let n = idt.size()[0];
        self.mtp_batch_dev(&[&*seq], hidden, idt, pos, &[(0, n)], if last_only { Pick::Last } else { Pick::All })
    }

    /// Batched MTP rows: segment g = rows [r0, r0 + t) of seqs[g] (its MTP cache) at position pos[g] (device int
    /// [segments]); logits of the picked rows and the output stacks of all rows.
    pub fn mtp_batch_dev(&self, seqs: &[&Seq], hidden: &Tensor, idt: &Tensor, pos: &Tensor, rows: &[(i64, i64)], pick: Pick) -> (Tensor, Tensor) {
        let m = self.mtp.as_ref().expect("no MTP head");
        let n = idt.size()[0];
        let e = f32(&self.embed.index_select(0, idt));
        let e = m.fc_e.fwd(&((&e * (e.square().mean_dim(-1, true, Kind::Float) + 1e-6).rsqrt()) * &m.ne1).contiguous());
        let hf = hidden.reshape([n, H * cfg::d()]);
        let hn = (&hf * (hf.square().mean_dim(-1, true, Kind::Float) + 1e-6).rsqrt()) * &m.nh1;
        let h = m.fc_h.fwd(&hn.reshape([n * H, cfg::d()]).contiguous()).view([n, H, cfg::d()]);
        let x = (h + e.unsqueeze(1)).contiguous();
        let sts: Vec<&LayerState> = seqs.iter().map(|s| s.mtp.as_ref().unwrap()).collect();
        block(&m.layer, &sts, &x, rows, pos, true);
        let xl = match pick { Pick::All => x.shallow_clone(), Pick::Last => x.narrow(0, n - 1, 1).contiguous(), Pick::Rows(i) => x.index_select(0, i) };
        let (_, s) = m.mixer.mix(&xl);
        let lg = match self.head() { Some(h) => h.fwd(&s), None => self.lm_head.fwd(&s) };
        (lg, x)
    }

    /// Greedy draft tokens of MTP logits rows and their confidences (softmax max), on the device
    /// (int64 [rows], fp32 [rows]).
    pub fn draft_pick(&self, lg: &Tensor) -> (Tensor, Tensor) {
        let (mx, col) = lg.max_dim(-1, false);
        let conf = (mx - lg.logsumexp([-1], false)).exp();
        let tok = match self.head() { Some(h) => h.keep_d.index_select(0, &col), None => col };
        (tok, conf)
    }

    /// Coupled draft token of one MTP logits row (int64 [1]): the argmax of the logits plus the verify's Gumbel noise
    /// (`key`, full-vocabulary columns, scaled by `temp`) at the draft vocabulary's columns.
    pub fn draft_pick_coupled(&self, lg: &Tensor, temp: f32, key: u64) -> Tensor {
        extern "C" { fn rs_gumbel_noise(out: *mut f32, stride: i64, rows: i32, cols: i32, col_offset: i64, temps: *const f32, keys: *const u64) -> i32; }
        let l = lg.to_kind(Kind::Float).contiguous().view([1, -1]);
        let v = self.vocab;   // the noise of a column depends on (key, column) only, not on the row width
        let noise = Tensor::empty([1, v], (Kind::Float, l.device()));
        assert_eq!(unsafe { rs_gumbel_noise(noise.data_ptr().cast(), v, 1, v as i32, 0, [temp].as_ptr(), [key].as_ptr()) }, 0, "gumbel noise");
        match self.head() {
            Some(h) => h.keep_d.index_select(0, &(l + noise.index_select(1, &h.keep_d)).argmax(-1, false)),
            None => (l + noise).argmax(-1, false),
        }
    }

    /// `draft_pick` with coupled tokens on the device (graph-capturable): temps [b] f32 and keys [kc, b] u64 in device
    /// memory, the row of keys is *cnt (or 0); confidences as in `draft_pick`.
    pub fn draft_pick_coupled_dev(&self, lg: &Tensor, temps: &Tensor, keys: &Tensor, cnt: Option<&Tensor>) -> (Tensor, Tensor) {
        extern "C" { fn spark_coupled_pick_cuda(lg: *const f32, stride: i64, width: i32, keep: *const i64, temps: *const f32, keys: *const u64,
                                                cnt: *const i64, rows: i32, plain: *const i64, tok: *mut i64, st: *mut std::ffi::c_void) -> i32;
                     fn rs_current_stream() -> *mut std::ffi::c_void; }
        let (plain, conf) = self.draft_pick(lg);
        let plain = plain.contiguous();
        let l = lg.to_kind(Kind::Float).contiguous();
        let (b, w) = (l.size()[0], l.size()[1]);
        let tok = Tensor::empty([b], (Kind::Int64, l.device()));
        let keep = self.head().map_or(std::ptr::null(), |h| h.keep_d.data_ptr() as *const i64);
        let cnt = cnt.map_or(std::ptr::null(), |c| c.data_ptr() as *const i64);
        assert_eq!(unsafe { spark_coupled_pick_cuda(l.data_ptr().cast(), l.stride()[0], w as i32, keep, temps.data_ptr().cast(), keys.data_ptr().cast(),
                                                   cnt, b as i32, plain.data_ptr().cast(), tok.data_ptr().cast(), rs_current_stream()) }, 0, "coupled pick");
        (tok, conf)
    }

    /// Second-best draft token of each MTP logits row (int64 [rows], on the device; the QWEN_DRAFT_TOP2 measurement).
    pub fn draft_second(&self, lg: &Tensor) -> Tensor {
        let (_, idx) = lg.topk(2, -1, true, true);
        let col = idx.select(1, 1).contiguous();
        match self.head() { Some(h) => h.keep_d.index_select(0, &col), None => col }
    }

    /// Accept the first n rows of the pending chain: replay them into the GDN states / conv windows.
    pub fn commit(&self, seq: &mut Seq, n: i64) {
        self.commit_dev(seq, n);
        let pend = seq.pending.take().expect("no pending chain");
        seq.ids.extend_from_slice(&pend.ids[..n as usize]);
        seq.pos += n;
    }

    /// Device part of `commit` (graph-capturable): replay the first n pending rows into the recurrent state.
    pub fn commit_dev(&self, seq: &mut Seq, n: i64) {
        let pend = seq.pending.take().expect("no pending chain");
        self.commit_with(seq, &pend, n);
        seq.pending = Some(pend);
    }

    /// Replay the first n rows of `pend` (a verify forward's GDN inputs and PLE normed rows) into `seq`.
    pub fn commit_with(&self, seq: &mut Seq, pend: &Pending, n: i64) {
        if n > 0 { self.commit_segs(&[&*seq], pend, &[(0, n)], None); }
    }

    /// Replay a batched pending chain: segment g = rows [r0, r0 + t) into seqs[g]; with `nd` (device int [segments])
    /// only the first min(nd[g], t) rows of each segment.
    pub fn commit_segs(&self, seqs: &[&Seq], pend: &Pending, rows: &[(i64, i64)], nd: Option<&Tensor>) {
        for (li, (l, p)) in self.layers.iter().zip(pend.gdn.iter()).enumerate() {
            if let (Attn::Gdn(g), Some((qkv, y, ab, z))) = (&l.attn, p) {
                let (ss, cs): (Vec<&Tensor>, Vec<&Tensor>) = seqs.iter().map(|q| match &q.layers[li] {
                    LayerState::Gdn { s, conv } => (s, conv), _ => unreachable!() }).unzip();
                if pend.fused {
                    let pp: Vec<[usize; 3]> = seqs.iter().map(|q| q.gptr(li)).collect();
                    assert!(rows.iter().all(|r| r.1 <= GP_ROWS), "fused commit: chain longer than GP_ROWS");
                    ffi::gdn_pend_copy(y, ab, &ffi::Segs::new(rows, &ss), nd, &pp, rows.iter().map(|r| r.1).max().unwrap());
                } else {
                    ffi::gdn_recur_segs(y, ab, z, &g.a_log, &g.dt_bias, &g.norm, &ffi::Segs::new(rows, &ss), nd, None, true);
                }
                ffi::gdn_conv_commit_segs(qkv, &ffi::Segs::new(rows, &cs), nd);
            }
        }
        if let Some(nrm) = &pend.ple_nrm {
            for (g, (&(r0, t), q)) in rows.iter().zip(seqs).enumerate() {
                ffi::ple_commit(&q.ple_win, &nrm.narrow(0, r0, t), t, nd.map(|d| d.narrow(0, g as i64, 1)).as_ref());
            }
        }
    }
}


/// M4b: draft picks with the request's sampling transform (sampler.rs DraftX, shim/sampling.cu coupled_pick_x).
impl Model {
    /// `draft_pick_coupled_dev` with per-row penalties / top-k (xs: DraftX [rows] in device memory) on the draft head's logits;
    /// `chain`: (token, confidence) pairs [kc, rows, 2] f64 of the chain's earlier drafts (counted, *cnt of them); graph-capturable.
    pub fn draft_pick_coupled_x_dev(&self, lg: &Tensor, temps: &Tensor, keys: &Tensor, cnt: Option<&Tensor>, xs: &Tensor, chain: Option<&Tensor>) -> (Tensor, Tensor) {
        extern "C" { fn spark_coupled_pick_x_cuda(lg: *const f32, stride: i64, width: i32, keep: *const i64, temps: *const f32, keys: *const u64,
                                                  jcnt: *const i64, rows: i32, plain: *const i64, tok: *mut i64, xs: *const u8, chain: *const f64,
                                                  st: *mut std::ffi::c_void) -> i32;
                     fn rs_current_stream() -> *mut std::ffi::c_void; }
        let (plain, conf) = self.draft_pick(lg);
        let plain = plain.contiguous();
        let l = lg.to_kind(Kind::Float).contiguous();
        let (b, w) = (l.size()[0], l.size()[1]);
        let tok = Tensor::empty([b], (Kind::Int64, l.device()));
        let keep = self.head().map_or(std::ptr::null(), |h| h.keep_d.data_ptr() as *const i64);
        let cnt = cnt.map_or(std::ptr::null(), |c| c.data_ptr() as *const i64);
        let chain = chain.map_or(std::ptr::null(), |c| c.data_ptr() as *const f64);
        assert_eq!(unsafe { spark_coupled_pick_x_cuda(l.data_ptr().cast(), l.stride()[0], w as i32, keep, temps.data_ptr().cast(), keys.data_ptr().cast(),
                                                     cnt, b as i32, plain.data_ptr().cast(), tok.data_ptr().cast(), xs.data_ptr().cast(), chain,
                                                     rs_current_stream()) }, 0, "coupled pick x");
        (tok, conf)
    }
    /// Decode / verify rows declared as top-k consumers get the coarse output head (Qwen4 FP8 copy, QWEN4_HEAD=coarse).
    pub fn coarse_head(&self) -> bool { self.head_fp8.is_some() && head_mode() == "coarse" }
    /// M9: the backbone's weight formats for the stats `config` (EXL3 linears, the output head's form, prefill weights).
    pub fn backbone_json(&self) -> serde_json::Value {
        let n = EXL3_LINEARS.load(std::sync::atomic::Ordering::Relaxed);
        serde_json::json!({ "exl3_linears": n, "exl3_experts": EXL3_EXPERTS.load(std::sync::atomic::Ordering::Relaxed), "lm_head": if self.lm_head.exl3().is_some() { "exl3" } else { "bf16" },
                            "prefill_weights": match (n, PF_LINEARS.load(std::sync::atomic::Ordering::Relaxed)) { (0, _) => "bf16".to_string(), (_, 0) => "exl3".to_string(),
                                                       (_, p) => format!("bf16 originals ({p} linears)") } })
    }
}

/// Handle for an asynchronous NVMe PLE prefill chunk prefetch.
pub struct PlePrefetch { handle: Option<std::thread::JoinHandle<Vec<u8>>> }
impl PlePrefetch {
    pub fn take(mut self) -> Vec<u8> { self.handle.take().expect("PlePrefetch empty").join().expect("PlePrefetch thread panicked") }
}
