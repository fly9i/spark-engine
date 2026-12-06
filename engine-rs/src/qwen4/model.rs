//! Qwen4-35B-A3B (`qwen4_moe`) model, forward pass (decode, verify, layer-major prefill), KV pool, and CLI test.
use super::ffi;
use super::load::Checkpoint;
use std::collections::HashSet;
use std::path::Path;
use tch::{Device, Kind, Tensor};

pub const H: i64 = 4;
pub const D: i64 = 2048;
pub const F: i64 = H * D; // 8192
pub const RK: i64 = 256;
pub const GDN_C: i64 = 8192;
pub const GDN_NV: i64 = 32;
pub const GDN_D: i64 = 128;
pub const QSA_HQ: i64 = 16;
pub const QSA_HK: i64 = 2;
pub const QSA_D: i64 = 256;
/// Fused q_proj row block per head: [q 256 | sigmoid gate 256].
pub const QSA_QG: i64 = 2 * QSA_D;
/// Indexer projection rows: 4 query heads x 128 + 1 key x 128.
pub const QSA_IDX: i64 = 4 * 128 + 128;
/// Indexer budget (config indexer_budget): the top 512 pooled groups of 4 tokens (select2_kernel K = 512).
pub const QSA_BUDGET: i64 = 2048;
/// Most tokens one query attends to: the budget plus the 3 tokens of a not yet pooled group.
pub const QSA_SEL_MAX: i64 = QSA_BUDGET + 3;
pub const SEL_LD: i64 = QSA_BUDGET + 4;
/// Split-K blocks of the decode attention (128 selected tokens each).
pub const QSA_SPLITS: i64 = (QSA_SEL_MAX + 127) / 128;
pub const MOE_E: i64 = 256;
pub const MOE_TOPK: i64 = 8;
pub const MOE_I: i64 = 512;
/// Special tokens of the Qwen4 tokenizer: `<|endoftext|>`, `<|im_start|>`, `<|im_end|>` (EOS and IM_END end a reply).
pub const EOS: i64 = 248044;
pub const IM_START: i64 = 248045;
pub const IM_END: i64 = 248046;
/// `<|im_start|>user\nHello` (Hello = 9419): the short prompt of the warm-up passes before graph capture.
pub const WARM_PROMPT: [i64; 4] = [IM_START, 846, 198, 9419];
/// PLE n-gram heads per token and the width of one FP8 table row in bytes: a token's packed PLE input is
/// `[PLE_HEADS, PLE_W]` U8.
pub const PLE_HEADS: i64 = 16;
pub const PLE_W: i64 = 128;
/// Rows up to which the FP32 decode path (quantized decode weights) runs; larger row counts use the BF16 weights.
pub const DEC_ROWS: i64 = 16;
/// Rows of one store's fused GDN pending-commit buffer (`GdnPend`): a speculative verify of up to this many rows
/// commits its accepted rows inside the next verify (see `Model::commit_dev`).
pub const GDN_PEND_ROWS: i64 = 8;

/// QWEN4_GDN_FUSED_COMMIT (default on, `0` off; read once): a commit of <= GDN_PEND_ROWS accepted rows only copies their
/// recurrence inputs to `GdnPend`, and the next step applies them to S inside its own recurrence (one read and write of
/// each 2 MB layer state saved per round, same operations in the same order). `0`: the commit replays the accepted rows
/// through the recurrence right away (`write_state = 1`), as for longer commits; outputs identical on the 14-request
/// regression set (greedy, sampled, streamed, concurrent), decode speed the same within noise there.
pub fn gdn_fused_commit() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("QWEN4_GDN_FUSED_COMMIT").as_deref() != Ok("0"))
}

/// Target layers whose mixed attention input (`attn_mix`) is tapped for DFlash2 (config target_layer_ids + 1).
pub const TAP_LAYERS: [usize; 5] = [20, 24, 28, 32, 36];

const P: &str = "model.language_model.";

fn emp(shape: &[i64], kind: Kind) -> Tensor { Tensor::empty(shape, (kind, Device::Cuda(0))) }
fn f32(t: &Tensor) -> Tensor { t.to_kind(Kind::Float) }

fn env_i64(key: &str, default: i64) -> i64 {
    std::env::var(key).ok().filter(|v| !v.is_empty())
        .map_or(default, |v| v.trim().parse().unwrap_or_else(|_| panic!("qwen4: {key}={v:?} is not an integer")))
}

/// QWEN4_PREFILL_CHUNK: rows of one layer-major prefill sub-chunk (attention / GDN / dense projections; default 4096,
/// > 0, a multiple of 4).
pub fn prefill_chunk() -> i64 {
    static V: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let v = env_i64("QWEN4_PREFILL_CHUNK", 4096);
        assert!(v > 0 && v % 4 == 0, "qwen4: QWEN4_PREFILL_CHUNK={v} must be > 0 and a multiple of 4");
        v
    })
}

/// QWEN4_PREFILL_MACRO: prompt tokens per prefill macro chunk (embedding / PLE gather / MoE batch; default 8192, >= 1).
/// Every macro chunk streams all 40 x 256 experts once, so larger chunks amortise that sweep: 8192 / 4096 prefills
/// 13-14% faster than 2048 / 2048 at 2K-64K and 7-8% at 131K-250K, for ~0.5 GB more peak activations.
pub fn prefill_macro() -> i64 {
    static V: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let v = env_i64("QWEN4_PREFILL_MACRO", 8192);
        assert!(v >= 1, "qwen4: QWEN4_PREFILL_MACRO={v} must be >= 1");
        v
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DenseMode { Mixed, Fp8, Bf16 }

/// QWEN4_DENSE_MODE: precision of the decode copies of the dense (non-expert) linears (see `DenseLin::from_bf16`).
pub fn dense_mode() -> DenseMode {
    match std::env::var("QWEN4_DENSE_MODE").as_deref() {
        Err(_) | Ok("") | Ok("mixed") => DenseMode::Mixed,
        Ok("fp8") => DenseMode::Fp8,
        Ok("bf16") => DenseMode::Bf16,
        Ok(v) => panic!("qwen4: QWEN4_DENSE_MODE={v:?}: expected mixed, fp8 or bf16"),
    }
}

/// Decode-copy precision of one dense linear in QWEN4_DENSE_MODE=mixed; `fp8` caps every class at FP8, `bf16` keeps all
/// of them BF16. The checkpoint quantizes only the routed experts (NVFP4) and the PLE table (FP8), the vLLM recipe adds
/// GDN in_proj_qkvz / out_proj and the shared expert (NVFP4) and attention q/k/v/o (FP8). Mixed mode follows it and also
/// quantizes, per-row FP8: the hyper-connection down / up mixes (QWEN4_HC_FP4=1: NVFP4), the QSA indexer projection
/// (fused with q/k/v), the PLE key / value projections and lm_head; router, shared_expert_gate and GDN a / b stay BF16.
/// Decode logits vs. QWEN4_DENSE_MODE=bf16 (`qwen4-kl`, 1695 teacher-forced rows): KL 0.200 / top-1 0.866 (HC NVFP4:
/// 0.278 / 0.851; QWEN4_DENSE_MODE=fp8: 0.142 / 0.902); rounding the BF16 decode's activations to BF16, as prefill does,
/// alone gives 0.113 / 0.912. Prefill (> DEC_ROWS rows) always runs the BF16 weights.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Prec { Nvfp4, Fp8, Bf16 }

/// QWEN4_HC_FP4=1: hyper-connection mixes in NVFP4 (one RTN per-tensor scale) instead of per-row FP8 in mixed mode:
/// KL vs. BF16 0.278 instead of 0.200, and slightly slower than the fused FP8 hc_down_fp8_mid2 / hc_upmix_fp8 kernels
/// (k = 3 spec round 20.2 vs. 19.9 ms at short context).
fn hc_prec() -> Prec {
    if std::env::var("QWEN4_HC_FP4").as_deref() == Ok("1") { Prec::Nvfp4 } else { Prec::Fp8 }
}

pub enum DecWeight {
    Bf16,
    Fp8 { q: Tensor, row_scale: Tensor },
    Nvfp4 { codes: Tensor, scales: Tensor, scale2: f32 },
}

pub struct DenseLin {
    bf16: Option<Tensor>,
    dec: DecWeight,
    pub n: i64,
    pub k: i64,
}

impl DenseLin {
    /// Load a BF16 linear `[N, K]` with a decode copy at `prec` (see `Prec`); `keep_bf16` keeps the BF16 weight for
    /// prefill (> DEC_ROWS rows). The NVFP4 / FP8 decode GEMVs step K in 512-wide blocks (plus a K = 256 kernel), so other
    /// K stay BF16.
    pub fn from_bf16(w: Tensor, prec: Prec, keep_bf16: bool) -> Self {
        let w = w.to_kind(Kind::BFloat16).contiguous();
        let (n, k) = (w.size()[0], w.size()[1]);
        let prec = match dense_mode() {
            _ if !(k == 256 || k % 512 == 0) => Prec::Bf16,
            DenseMode::Bf16 => Prec::Bf16,
            DenseMode::Fp8 if prec == Prec::Nvfp4 => Prec::Fp8,
            _ => prec,
        };
        let dec = match prec {
            Prec::Bf16 => DecWeight::Bf16,
            Prec::Fp8 => Self::make_fp8(&w, n, k),
            Prec::Nvfp4 => Self::make_nvfp4(&w, n, k),
        };
        let keep = keep_bf16 || matches!(dec, DecWeight::Bf16);
        DenseLin { bf16: keep.then_some(w), dec, n, k }
    }

    pub fn make_fp8(w: &Tensor, n: i64, k: i64) -> DecWeight {
        let q = emp(&[n, k], Kind::Uint8);
        let rs = emp(&[n], Kind::Float);
        ffi::quant_fp8_bf16(w, n, k, &q, &rs);
        DecWeight::Fp8 { q, row_scale: rs }
    }

    pub fn make_nvfp4(w: &Tensor, n: i64, k: i64) -> DecWeight {
        let amax: f32 = f64::try_from(w.abs().max()).unwrap() as f32;
        let scale2 = if amax > 0.0 { amax / (6.0 * 448.0) } else { 1.0 };
        let codes = emp(&[n, k / 2], Kind::Uint8);
        let scales = emp(&[n, k / 16], Kind::Uint8);
        ffi::quant_nvfp4_bf16(w, n, k, scale2, &codes, &scales);
        DecWeight::Nvfp4 { codes, scales, scale2 }
    }

    /// `x`: `[M, K]` FP32 (row-contiguous) -> `[M, N]` FP32.
    pub fn fwd(&self, x: &Tensor) -> Tensor {
        let m = x.size()[0];
        if m > DEC_ROWS {
            if let Some(w) = &self.bf16 {
                return x.to_kind(Kind::BFloat16).matmul(&w.tr()).to_kind(Kind::Float);
            }
        }
        let y = emp(&[m, self.n], Kind::Float);
        match &self.dec {
            DecWeight::Bf16 => {
                let w = self.bf16.as_ref().unwrap();
                if self.k % 256 == 0 {
                    ffi::bf16_gemv(x, m, w, self.k, self.n, &y);
                } else {
                    return x.to_kind(Kind::BFloat16).matmul(&w.tr()).to_kind(Kind::Float);
                }
            }
            DecWeight::Fp8 { q, row_scale } => {
                let ws_b = ffi::gemv_ws_bytes(m.min(8), self.n, self.k);
                let ws = (ws_b > 256).then(|| emp(&[ws_b], Kind::Uint8));
                ffi::fp8_gemv(x, m, q, row_scale, self.k, self.n, &y, ws.as_ref());
            }
            DecWeight::Nvfp4 { codes, scales, scale2 } => {
                let ws_b = ffi::gemv_ws_bytes(m.min(8), self.n, self.k);
                let ws = (ws_b > 256).then(|| emp(&[ws_b], Kind::Uint8));
                ffi::nvfp4_gemv(x, m, codes, scales, *scale2, self.k, self.n, &y, ws.as_ref());
            }
        }
        y
    }

    /// Prefill matmul on BF16 activations; returns BF16 (no F32 round trip).
    pub fn fwd_bf16_raw(&self, x_bf16: &Tensor) -> Tensor {
        let w = self.bf16.as_ref().expect("bf16 weight kept for prefill");
        x_bf16.matmul(&w.tr())
    }
}

pub struct Hc {
    w1: Tensor,
    w_bf16: Tensor,
    up_bf16: Tensor,
    down_l: DenseLin,
    up_l: DenseLin,
    inject: bool,
}

impl Hc {
    fn load(ck: &Checkpoint, key: &str, inject: bool) -> Self {
        let w1 = (f32(&ck.get(&format!("{key}.hc_norm.weight"))) + 1.0).contiguous();
        let mut w = ck.get(&format!("{key}.input_mix_weight_down.weight")).to_kind(Kind::BFloat16);
        if inject {
            w = Tensor::cat(&[w, ck.get(&format!("{key}.block_inject_weight.weight")).to_kind(Kind::BFloat16)], 0);
        }
        let w = w.contiguous();
        let up = ck.get(&format!("{key}.input_mix_weight_up.weight")).to_kind(Kind::BFloat16).contiguous();
        let down_l = DenseLin::from_bf16(w.shallow_clone(), hc_prec(), true);
        let up_l = DenseLin::from_bf16(up.shallow_clone(), hc_prec(), true);
        assert!(down_l.k == F && up_l.k == RK, "qwen4: HC mix shapes (the fused FP8 decode kernels assume K = 8192 / 256)");
        Hc { w1, w_bf16: w, up_bf16: up, down_l, up_l, inject }
    }

    /// BF16-native prefill HC: `x_bf16` [R, 4, 2048] BF16, optional `apply` `(post F32, y F32|BF16)`.
    /// Writes `post` directly into `post_dst` (if provided) and `mixed` directly into `mixed_dst` [R, 2048] BF16.
    fn mix_after_xbf16_into(
        &self,
        x_bf16: &Tensor,
        apply: Option<(&Tensor, &Tensor)>,
        post_dst: Option<&Tensor>,
        mixed_dst: &Tensor,
    ) -> Option<Tensor> {
        let r = x_bf16.size()[0];
        let nh = emp(&[r, F], Kind::BFloat16);
        match apply {
            Some((po, y)) if y.kind() == Kind::BFloat16 => ffi::hc_apply_norm_bf16_xbf16_ybf16(x_bf16, po, y, &self.w1, &nh, r),
            Some((po, y)) => ffi::hc_apply_norm_bf16_xbf16_yf32(x_bf16, po, y, &self.w1, &nh, r),
            None => ffi::hc_norm_bf16_xbf16(x_bf16, r, &self.w1, &nh),
        }
        let d = nh.matmul(&self.w_bf16.tr());
        let t = emp(&[r, RK], Kind::BFloat16);
        let post_owned = if post_dst.is_none() && self.inject {
            Some(emp(&[r, H], Kind::Float))
        } else {
            None
        };
        let post_ref = post_dst.or(post_owned.as_ref());
        ffi::hc_mid2_bf16(&d, &t, post_ref, r, self.inject);
        ffi::hc_upmix_bf16_outbf16(&t, &self.up_bf16, &nh, mixed_dst, r);
        post_owned
    }

    /// Decode HC (`x` [R <= DEC_ROWS, 4, 2048] F32): optional pending `apply`, then the mix; returns `(post, mixed)`.
    fn mix_after(&self, x: &Tensor, apply: Option<(&Tensor, &Tensor)>) -> (Option<Tensor>, Tensor) {
        let r = x.size()[0];
        assert!(r <= DEC_ROWS, "qwen4: decode HC on {r} rows (> {DEC_ROWS}): prefill uses mix_after_xbf16_into");
        let post = self.inject.then(|| emp(&[r, H], Kind::Float));
        let mixed = emp(&[r, D], Kind::Float);
        let n = emp(&[r, F], Kind::Float);
        match apply {
            Some((po, y)) => ffi::hc_apply_norm(x, po, y, &self.w1, &n, r),
            None => ffi::hc_norm(x, r, &self.w1, &n),
        }
        let t = emp(&[r, RK], Kind::Float);
        match &self.down_l.dec {
            DecWeight::Nvfp4 { codes, scales, scale2 } => {
                let ws_b = ffi::gemv_ws_bytes(r.min(8), self.down_l.n, self.down_l.k);
                let ws = emp(&[ws_b], Kind::Uint8);
                ffi::hc_down_nvfp4_mid2(&n, r, codes, scales, *scale2, self.down_l.k, self.down_l.n, &t, post.as_ref(), self.inject, &ws);
            }
            // fused FP8 GEMV + split-K reduce + mid2 (K = 8192), bitwise equal to fp8_gemv + hc_mid2
            DecWeight::Fp8 { q, row_scale } => ffi::hc_down_fp8_mid2(&n, r, q, row_scale, self.down_l.n, &t, post.as_ref(), self.inject),
            DecWeight::Bf16 => {
                let d = self.down_l.fwd(&n);
                ffi::hc_mid2(&d, &t, post.as_ref(), r, self.inject);
            }
        }
        match &self.up_l.dec {
            DecWeight::Nvfp4 { codes, scales, scale2 } => ffi::hc_upmix_nvfp4(&t, r, codes, scales, *scale2, &n, &mixed),
            // fused FP8 GEMV + mix2, bitwise equal to fp8_gemv + hc_mix2
            DecWeight::Fp8 { q, row_scale } => ffi::hc_upmix_fp8(&t, r, q, row_scale, &n, &mixed),
            DecWeight::Bf16 => {
                let g = self.up_l.fwd(&t);
                ffi::hc_mix2(&g, &n, &mixed, r);
            }
        }
        (post, mixed)
    }
}

pub struct Gdn {
    qkvz: DenseLin, // fused [qkv(8192) | z(4096)] = [12288, 2048] NVFP4
    o: DenseLin,
    ab: DenseLin,
    conv: Tensor,
    a_log: Tensor,
    dt_bias: Tensor,
    norm: Tensor,
}

impl Gdn {
    fn load(ck: &Checkpoint, key: &str) -> Self {
        let qkvz = Tensor::cat(&[
            ck.get(&format!("{key}.in_proj_qkv.weight")),
            ck.get(&format!("{key}.in_proj_z.weight")),
        ], 0);
        let ab = Tensor::cat(&[
            ck.get(&format!("{key}.in_proj_a.weight")),
            ck.get(&format!("{key}.in_proj_b.weight")),
        ], 0);
        // GDN qkvz/out: NVFP4 in mixed mode (see Prec; 1.01B params -> 0.56 GB)
        Gdn {
            qkvz: DenseLin::from_bf16(qkvz, Prec::Nvfp4, true),
            o: DenseLin::from_bf16(ck.get(&format!("{key}.out_proj.weight")), Prec::Nvfp4, true),
            // a / b feed the decay and beta gates of every value head: BF16, as the checkpoint (see Prec)
            ab: DenseLin::from_bf16(ab, Prec::Bf16, true),
            conv: ck.get(&format!("{key}.conv1d.weight")).to_kind(Kind::BFloat16).contiguous(),
            a_log: f32(&ck.get(&format!("{key}.A_log"))).contiguous(),
            dt_bias: f32(&ck.get(&format!("{key}.dt_bias"))).contiguous(),
            norm: f32(&ck.get(&format!("{key}.norm.weight"))).contiguous(),
        }
    }
}

pub struct Qsa {
    qkv_idx: DenseLin, // fused [q+gate (8192) | k (512) | v (512) | idx (640)] = [9856, 2048] FP8
    o: DenseLin,
    qn: Tensor,
    kn: Tensor,
    iqn: Tensor,
    ikn: Tensor,
}

impl Qsa {
    fn load(ck: &Checkpoint, key: &str) -> Self {
        // QSA q/k/v/o/idx: FP8 in mixed mode (see Prec);
        // fused [q+gate | k | v | indexer] rows, see qsa_split
        let qkv_idx = Tensor::cat(&[
            ck.get(&format!("{key}.q_proj.weight")),
            ck.get(&format!("{key}.k_proj.weight")),
            ck.get(&format!("{key}.v_proj.weight")),
            ck.get(&format!("{key}.indexer.index_qk_proj.weight")),
        ], 0);
        let g = |n: &str| ck.get(&format!("{key}.{n}.weight")).to_kind(Kind::BFloat16).contiguous();
        Qsa {
            qkv_idx: DenseLin::from_bf16(qkv_idx, Prec::Fp8, true),
            o: DenseLin::from_bf16(ck.get(&format!("{key}.o_proj.weight")), Prec::Fp8, true),
            qn: g("q_norm"),
            kn: g("k_norm"),
            iqn: g("indexer.q_layernorm"),
            ikn: g("indexer.k_layernorm"),
        }
    }
}

pub struct Moe {
    gate: DenseLin,  // [257, 2048]: 256 router rows + 1 shared_expert_gate row
    sh_gu: DenseLin, // fused [sh_g(512) | sh_u(512)] = [1024, 2048] NVFP4
    sh_d: DenseLin,
    w1: Tensor, s1: Tensor, g1: Tensor, // [256, 512, 1024] U8, [256, 512, 128] U8, [256] F32
    w3: Tensor, s3: Tensor, g3: Tensor, // [256, 512, 1024] U8, [256, 512, 128] U8, [256] F32
    w2: Tensor, s2: Tensor, g2: Tensor, // [256, 2048, 256] U8, [256, 2048, 32] U8, [256] F32
}

impl Moe {
    fn load_experts_nvfp4(ck: &Checkpoint, key: &str, proj: &str, rows: i64, cols: i64) -> (Tensor, Tensor, Tensor) {
        use rayon::prelude::*;
        let e_n = MOE_E as usize;
        let w_bytes = (rows * cols / 2) as usize;
        let s_bytes = (rows * cols / 16) as usize;
        let is_compressed = ck.has(&format!("{key}.experts.0.{proj}.weight_packed"));
        let w_suffix = if is_compressed { "weight_packed" } else { "weight" };
        let g_suffix = if is_compressed { "weight_global_scale" } else { "weight_scale_2" };

        let w_host = Tensor::empty([MOE_E, rows, cols / 2], (Kind::Uint8, Device::Cpu));
        let s_host = Tensor::empty([MOE_E, rows, cols / 16], (Kind::Uint8, Device::Cpu));
        let wp = w_host.data_ptr() as usize;
        let sp = s_host.data_ptr() as usize;

        let srcs: Vec<(usize, usize, f32)> = (0..e_n).map(|e| {
            let ek = format!("{key}.experts.{e}.{proj}");
            let (wk, sk) = (format!("{ek}.{w_suffix}"), format!("{ek}.weight_scale"));
            // the raw copies below read exactly these sizes out of the mmap
            let (wb, sb) = (ck.bytes(&wk), ck.bytes(&sk));
            assert!(wb.len() == w_bytes && ck.tensors[&wk].dtype == "U8",
                    "qwen4: {wk}: {} {} bytes, expected U8 NVFP4 [{rows}, {}] ({w_bytes} bytes)", ck.tensors[&wk].dtype, wb.len(), cols / 2);
            assert!(sb.len() == s_bytes && ck.tensors[&sk].dtype == "F8_E4M3",
                    "qwen4: {sk}: {} {} bytes, expected F8_E4M3 [{rows}, {}] ({s_bytes} bytes)", ck.tensors[&sk].dtype, sb.len(), cols / 16);
            let gv = ck.get_f32_scalar(&format!("{ek}.{g_suffix}"));
            let sc = if is_compressed { if gv != 0.0 { 1.0 / gv } else { 0.0 } } else { gv };
            (wb.as_ptr() as usize, sb.as_ptr() as usize, sc)
        }).collect();

        srcs.par_iter().enumerate().for_each(|(e, &(ws_ptr, ss_ptr, _))| unsafe {
            std::ptr::copy_nonoverlapping(ws_ptr as *const u8, (wp + e * w_bytes) as *mut u8, w_bytes);
            std::ptr::copy_nonoverlapping(ss_ptr as *const u8, (sp + e * s_bytes) as *mut u8, s_bytes);
        });
        let g_vals: Vec<f32> = srcs.iter().map(|&(_, _, sc)| sc).collect();

        let w_dev = w_host.to_device(ck.dev);
        let s_dev = s_host.to_device(ck.dev);
        let g_dev = Tensor::from_slice(&g_vals).to_device(ck.dev);
        (w_dev, s_dev, g_dev)
    }

    fn load(ck: &Checkpoint, key: &str) -> Self {
        let (w1, s1, g1) = Self::load_experts_nvfp4(ck, key, "gate_proj", MOE_I, D);
        let (w3, s3, g3) = Self::load_experts_nvfp4(ck, key, "up_proj", MOE_I, D);
        let (w2, s2, g2) = Self::load_experts_nvfp4(ck, key, "down_proj", D, MOE_I);
        let gate_w = Tensor::cat(&[
            ck.get(&format!("{key}.gate.weight")),
            ck.get(&format!("{key}.shared_expert_gate.weight")),
        ], 0);
        let sh_gu_w = Tensor::cat(&[
            ck.get(&format!("{key}.shared_expert.gate_proj.weight")),
            ck.get(&format!("{key}.shared_expert.up_proj.weight")),
        ], 0);
        // Shared expert: NVFP4 in mixed mode (see Prec); router + shared_expert_gate pick the experts: BF16, as the
        // checkpoint (FP8 copies of them and GDN a / b would save ~0.1 ms per k = 3 verify)
        Moe {
            gate: DenseLin::from_bf16(gate_w, Prec::Bf16, true),
            sh_gu: DenseLin::from_bf16(sh_gu_w, Prec::Nvfp4, true),
            sh_d: DenseLin::from_bf16(ck.get(&format!("{key}.shared_expert.down_proj.weight")), Prec::Nvfp4, true),
            w1, s1, g1, w3, s3, g3, w2, s2, g2,
        }
    }

    /// Decode MoE on `x` [R <= DEC_ROWS, 2048] F32 (prefill uses `fwd_bf16`).
    fn fwd(&self, x: &Tensor) -> Tensor {
        let r = x.size()[0];
        assert!(r <= DEC_ROWS, "qwen4: decode MoE on {r} rows (> {DEC_ROWS}): prefill uses fwd_bf16");
        let (gl, gu) = (self.gate.fwd(x), self.sh_gu.fwd(x));
        let idx = emp(&[r, MOE_TOPK], Kind::Int64);
        let w = emp(&[r, MOE_TOPK], Kind::Float);
        ffi::moe_route(&gl, r, &idx, &w);
        let h = emp(&[r, MOE_I], Kind::Float);
        ffi::moe_silu_mul_packed(&gu, &h, r, MOE_I);
        let dd = self.sh_d.fwd(&h);
        let out = emp(&[r, D], Kind::Float);
        ffi::moe_gate_scale(&gl, MOE_E, &dd, &out);

        let ws = emp(&[ffi::moe_ws_bytes(r)], Kind::Uint8);
        ffi::moe_experts_nvfp4(
            x, r, &idx, &w,
            &self.w1, &self.s1, &self.g1,
            &self.w3, &self.s3, &self.g3,
            &self.w2, &self.s2, &self.g2,
            Some(&out), &out, &ws,
        );
        out
    }

    /// Prefill MoE on BF16 activations (no F32 <-> BF16 casts): the shared expert writes `out` (FP32) and the routed
    /// experts add to it in slot order (moe_combine_kernel, deterministic).
    fn fwd_bf16(&self, x_bf16: &Tensor) -> Tensor {
        let r = x_bf16.size()[0];
        let gl = self.gate.fwd_bf16_raw(x_bf16);
        let gu = self.sh_gu.fwd_bf16_raw(x_bf16);
        let idx = emp(&[r, MOE_TOPK], Kind::Int64);
        let w = emp(&[r, MOE_TOPK], Kind::Float);
        ffi::moe_route_bf16(&gl, r, &idx, &w);
        let h = emp(&[r, MOE_I], Kind::BFloat16);
        ffi::moe_silu_mul_packed_bf16(&gu, &h, r, MOE_I);
        let dd = self.sh_d.fwd_bf16_raw(&h);
        let out = emp(&[r, D], Kind::Float);
        ffi::moe_gate_scale_bf16(&gl, MOE_E, &dd, &out);

        let ws = emp(&[ffi::moe_ws_bytes(r)], Kind::Uint8);
        if ffi::moe_use_tc(r) {
            ffi::moe_experts_nvfp4_bf16(
                x_bf16, r, &idx, &w,
                &self.w1, &self.s1, &self.g1,
                &self.w3, &self.s3, &self.g3,
                &self.w2, &self.s2, &self.g2,
                Some(&out), &out, &ws,
            );
        } else {
            let x_f32 = x_bf16.to_kind(Kind::Float);
            ffi::moe_experts_nvfp4(
                &x_f32, r, &idx, &w,
                &self.w1, &self.s1, &self.g1,
                &self.w3, &self.s3, &self.g3,
                &self.w2, &self.s2, &self.g2,
                Some(&out), &out, &ws,
            );
        }
        out
    }
}

pub struct Ple {
    kp: DenseLin,
    vp: DenseLin,
    nk1: Tensor,
    nq1: Tensor,
    nc1: Tensor,
    conv: Tensor,
    mult: [i64; 3],
    off: [i64; 16],
    size: [i64; 16],
    weight_scale: f32,
    shards: Vec<(*const u8, i64, i64)>, // (ptr, rows, cols=128)
    shard_rows: i64,                   // uniform shard rows for O(1) lookup
}
unsafe impl Send for Ple {}
unsafe impl Sync for Ple {}

impl Ple {
    fn load(ck: &Checkpoint, key: &str) -> (Self, HashSet<usize>) {
        let pre = format!("{key}.ple_embedding.");
        let i64s = |n: &str| -> Vec<i64> { Vec::<i64>::try_from(ck.get_on(&format!("{pre}{n}"), Device::Cpu)).unwrap() };
        let m = i64s("layer_multipliers");
        let o = i64s("ngram_heads_offsets");
        let s = i64s("ngram_heads_vocab_sizes");
        let ws = ck.get_f32_scalar(&format!("{pre}ngram_embedding.weight_scale"));
        let (shards, keep_files) = ck.ple_shards(&format!("{pre}ngram_embedding."));
        let shard_rows = shards[0].1;
        let total_rows: i64 = shards.iter().map(|sh| sh.1).sum();
        // row_ptr finds a row's shard as row / shard_rows: every shard but the last holds exactly shard_rows rows
        let nsh = shards.len();
        for (i, sh) in shards.iter().enumerate() {
            assert_eq!(sh.2, 128, "qwen4: PLE shard {i} is {} wide, expected 128", sh.2);
            assert!(sh.1 == shard_rows || (i + 1 == nsh && sh.1 <= shard_rows),
                    "qwen4: PLE shard {i} has {} rows, expected uniform shards of {shard_rows}", sh.1);
        }
        assert!(m.len() == 3 && o.len() == 16 && s.len() == 16, "qwen4: PLE expects 3 multipliers and 16 n-gram heads");
        let top = (0..16).map(|h| o[h] + s[h]).max().unwrap();
        assert!(top <= total_rows, "qwen4: PLE heads address row {top} > {total_rows}");
        eprintln!("[qwen4] PLE FP8 table: {} shards, {} rows x 128 ({:.1} GB), scale={ws:.6}",
                  shards.len(), total_rows, (total_rows * 128) as f64 / 1e9);
        let g1 = |n: &str| (f32(&ck.get(&format!("{key}.{n}.weight"))) + 1.0).contiguous();
        let ple = Ple {
            kp: DenseLin::from_bf16(ck.get(&format!("{key}.key_proj.weight")), Prec::Fp8, true),
            vp: DenseLin::from_bf16(ck.get(&format!("{key}.value_proj.weight")), Prec::Fp8, true),
            nk1: g1("norm_key"),
            nq1: g1("norm_query"),
            nc1: g1("norm_conv"),
            conv: ck.get(&format!("{key}.conv1d.weight")).to_kind(Kind::BFloat16).contiguous(),
            mult: [m[0], m[1], m[2]],
            off: o.try_into().expect("16 offsets"),
            size: s.try_into().expect("16 sizes"),
            weight_scale: ws,
            shards,
            shard_rows,
        };
        (ple, keep_files)
    }

    pub fn rows_at(&self, id: impl Fn(usize) -> i64, p0: usize, n: usize) -> Vec<i64> {
        let mut out = Vec::with_capacity(n * 16);
        for t in p0..p0 + n {
            let sh = |s: usize| if t >= s && (t - s..t).all(|i| id(i) != EOS) { id(t - s) } else { EOS };
            let (t0, t1, t2) = (sh(0), sh(1), sh(2));
            let bi = t0.wrapping_mul(self.mult[0]) ^ t1.wrapping_mul(self.mult[1]);
            let tri = bi ^ t2.wrapping_mul(self.mult[2]);
            for h in 0..16 {
                let v = if h < 8 { bi } else { tri };
                out.push(v.rem_euclid(self.size[h]) + self.off[h]);
            }
        }
        out
    }

    #[inline]
    fn row_ptr(&self, row: i64) -> *const u8 {
        let si = (row / self.shard_rows) as usize;
        let lr = (row % self.shard_rows) as usize;
        debug_assert!(si < self.shards.len() && (lr as i64) < self.shards[si].1); // rows_at stays below off[h] + size[h]
        unsafe { self.shards[si].0.add(lr * 128) }
    }

    /// Gather `rows.len()` rows of 128 FP8 bytes from mmap'd PLE shards in parallel (with MADV_WILLNEED batching).
    pub fn pack_rows(&self, rows: &[i64]) -> Vec<u8> {
        use rayon::prelude::*;
        extern "C" { fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32; }
        let n = rows.len();
        let mut host = vec![0u8; n * 128];
        // MADV_WILLNEED + parallel gather: cold NVMe pages fault concurrently instead of one at a time
        let mut pages: Vec<usize> = rows.iter().map(|&r| (self.row_ptr(r) as usize) & !4095).collect();
        pages.sort_unstable();
        pages.dedup();
        for &pg in &pages { unsafe { madvise(pg as *mut _, 4096, 3 /* MADV_WILLNEED */); } }
        let hp = host.as_mut_ptr() as usize;
        (0..n).into_par_iter().for_each(|i| {
            let src = self.row_ptr(rows[i]);
            unsafe { std::ptr::copy_nonoverlapping(src, (hp + i * 128) as *mut u8, 128); }
        });
        host
    }

    pub fn pack_for_seq(&self, seq: &Seq, next_ids: &[i64]) -> Vec<u8> {
        let base = seq.tokens.len();
        let rows = self.rows_at(|i| if i < base { seq.tokens[i] } else { next_ids[i - base] }, base, next_ids.len());
        self.pack_rows(&rows)
    }

    fn apply(&self, x: &Tensor, packed_dev: &Tensor, rows: &[(i64, i64)], wins: &[&Tensor]) -> Tensor {
        let r = x.size()[0];
        let emb = emp(&[r, D], Kind::Float);
        ffi::ple_decode_fp8(packed_dev, self.weight_scale, &emb, r);
        let key = self.kp.fwd(&emb);
        let value = self.vp.fwd(&emb);
        let gated = emp(&[r, F], Kind::Float);
        let nrm = emp(&[r, F], Kind::Float);
        for (&(r0, t), win) in rows.iter().zip(wins) {
            let n = |a: &Tensor| a.narrow(0, r0, t);
            ffi::ple_apply(&n(x), &n(&key), &n(&value), &self.nk1, &self.nq1, &self.nc1, &self.conv, win, &n(&gated), &n(&nrm), t);
        }
        nrm
    }
}

pub enum Attn { Gdn(Gdn), Qsa(Qsa) }

pub struct Layer {
    pub idx: usize,
    pub hca: Hc,
    pub attn: Attn,
    pub hcm: Hc,
    pub moe: Moe,
}

pub enum LayerState {
    Gdn { s: Tensor, conv: Tensor },
    Qsa { kc: Tensor, ks: Tensor, vc: Tensor, vs: Tensor, pooled: Tensor, ring: Tensor },
}

pub struct KvPool {
    pub total: i64,
    kc: Vec<Tensor>,
    ks: Vec<Tensor>,
    vc: Vec<Tensor>,
    vs: Vec<Tensor>,
    pooled: Vec<Tensor>,
}

/// Fused pending commit of the GDN layers: `commit_dev` (n <= GDN_PEND_ROWS) copies the accepted rows' conv outputs `y`
/// and gates `ab` here and sets `pn`; the next `step_dev` on <= GDN_PEND_ROWS rows applies them to S (in the recurrence
/// kernel, before its own rows) instead of a separate commit pass. `pn` is not cleared by that verify (it is overwritten
/// by the following commit), so a verify must be followed by its commit; a commit step (`commit`) or one on more rows
/// clears it; `gdn_flush` / `gdn_discard` apply / drop pending rows explicitly.
pub struct GdnPend {
    y: Tensor,  // [n_layers, GDN_PEND_ROWS, GDN_C] F32
    ab: Tensor, // [n_layers, GDN_PEND_ROWS, 2 * GDN_NV] F32
    pn: Tensor, // [n_layers] I32
}

impl GdnPend {
    fn new(n_layers: usize) -> Self {
        let dev = Device::Cuda(0);
        GdnPend {
            y: Tensor::zeros([n_layers as i64, GDN_PEND_ROWS, GDN_C], (Kind::Float, dev)),
            ab: Tensor::zeros([n_layers as i64, GDN_PEND_ROWS, 2 * GDN_NV], (Kind::Float, dev)),
            pn: Tensor::zeros([n_layers as i64], (Kind::Int, dev)),
        }
    }
    fn ptr(&self, li: usize) -> [usize; 3] {
        [
            self.y.get(li as i64).data_ptr() as usize,
            self.ab.get(li as i64).data_ptr() as usize,
            (self.pn.data_ptr() as usize) + li * 4,
        ]
    }
}

pub struct Seq {
    pub states: Vec<LayerState>,
    pub ple_win: Tensor, // [9, 8192] F32
    pub pos: i64,
    pub cap: i64, // KV rows of this store (`new_seq_in`): positions >= cap would write the next store's rows
    pub tokens: Vec<i64>,
    pend_gdn: Vec<Option<(Tensor, Tensor, Tensor)>>, // (qkv, y, ab) per layer
    pend_ple: Option<Tensor>,
    gdn_gp: GdnPend, // fused pending-commit buffer for speculative verify/commit
}

pub struct Model {
    pub n_layers: usize,
    pub ple_layer: usize,
    pub embed: Tensor, // [248320, 2048] BF16
    pub layers: Vec<Layer>,
    pub ple: Ple,
    pub mixer: Hc,
    pub lm_head: DenseLin,
    pub qsa_indices: Vec<usize>,
    _ck: Checkpoint, // keeps the PLE table's mmap alive
}

/// Split the fused QSA projection rows `[q+gate 16 x 512 | k 512 | v 512 | indexer 640]` into (q+gate, k, v, idx).
fn qsa_split(all: &Tensor) -> [Tensor; 4] {
    let kv = QSA_HK * QSA_D;
    let q = QSA_HQ * QSA_QG;
    [all.narrow(1, 0, q), all.narrow(1, q, kv), all.narrow(1, q + kv, kv), all.narrow(1, q + 2 * kv, QSA_IDX)]
}

/// Copy the rows of `a_in` (prompt rows `g0..g0 + rows`) that fall in the tap window (rows from `tap0` on) into `dst`
/// (`[N_tap, 2048]`, row 0 = prompt row `tap0`).
fn copy_taps(dst: &Tensor, a_in: &Tensor, g0: usize, tap0: usize) {
    let g1 = g0 + a_in.size()[0] as usize;
    if g1 <= tap0 { return; }
    let s0 = tap0.saturating_sub(g0);
    let cnt = g1 - g0.max(tap0);
    dst.narrow(0, (g0.max(tap0) - tap0) as i64, cnt as i64).copy_(&a_in.narrow(0, s0 as i64, cnt as i64));
}

type PendApply = Option<(Tensor, Tensor)>;
fn flush_apply(x: &Tensor, pend: PendApply) {
    if let Some((post, m)) = pend { ffi::hc_apply(x, &post, &m, x.size()[0]); }
}

impl Model {
    pub fn load(dir: &Path) -> Self {
        let t0 = std::time::Instant::now();
        let dev = Device::Cuda(0);
        let ck = Checkpoint::open(dir, dev);
        let tc = ck.text_cfg();
        // the kernels and the glue hardcode the Qwen4-35B-A3B geometry: refuse any other config instead of running it wrong
        for (key, want) in [("num_hidden_layers", 40), ("hidden_size", D), ("hc_count", H), ("hc_lowrank", RK),
                            ("num_experts", MOE_E), ("num_experts_per_tok", MOE_TOPK), ("moe_intermediate_size", MOE_I),
                            ("shared_expert_intermediate_size", MOE_I), ("linear_num_value_heads", GDN_NV),
                            ("linear_num_key_heads", 16), ("linear_key_head_dim", GDN_D), ("linear_value_head_dim", GDN_D),
                            ("linear_conv_kernel_dim", 4), ("num_attention_heads", QSA_HQ), ("num_key_value_heads", QSA_HK),
                            ("head_dim", QSA_D), ("indexer_budget", QSA_BUDGET), ("indexer_compress_ratio", 4),
                            ("indexer_n_heads", 4), ("indexer_head_dim", 128), ("ngram_size", 3), ("heads_per_ngram", 8),
                            ("ple_conv_kernel_size", 4), ("vocab_size", 248320), ("eos_token_id", EOS)] {
            assert_eq!(tc[key].as_i64(), Some(want), "qwen4: config {key} = {}, the engine is built for {want}", tc[key]);
        }
        for (key, want) in [("partial_rotary_factor", 0.25), ("rope_theta", 1e7)] {
            let v = tc[key].as_f64().or_else(|| tc["rope_parameters"][key].as_f64());
            assert_eq!(v, Some(want), "qwen4: config {key} = {v:?}, the engine is built for {want}");
        }
        let n_layers = 40;
        let ple_ids: Vec<u64> = tc["ple_layer_ids"].as_array().expect("ple_layer_ids").iter().filter_map(|v| v.as_u64()).collect();
        assert_eq!(ple_ids, [2], "qwen4: config ple_layer_ids = {ple_ids:?}, the engine is built for [2] (0-based layer 1)");
        let ple_layer = 1;
        let layer_types: Vec<&str> = tc["layer_types"].as_array().expect("layer_types").iter().map(|v| v.as_str().expect("layer_types")).collect();
        assert_eq!(layer_types.len(), n_layers, "qwen4: config layer_types has {} entries", layer_types.len());

        eprintln!("[qwen4] loading {} (dense mode: {})...", dir.display(),
                  match dense_mode() { DenseMode::Mixed => "mixed", DenseMode::Fp8 => "fp8", DenseMode::Bf16 => "bf16" });
        let (_, _) = (prefill_chunk(), prefill_macro()); // fail on a bad value at startup, not at the first prompt

        let embed = ck.get(&format!("{P}embed_tokens.weight")).to_kind(Kind::BFloat16).contiguous();
        let mixer = Hc::load(&ck, &format!("{P}hyper_connection_mixer"), false);
        // lm_head only runs on <= 64 rows (last prompt row, verify chains), so no BF16 copy is kept: 1.02 GB saved
        let lm_head = DenseLin::from_bf16(ck.get("lm_head.weight"), Prec::Fp8, false);

        let (ple, keep_files) = Ple::load(&ck, &format!("{P}layers.{ple_layer}.ple"));

        let mut layers = Vec::with_capacity(n_layers);
        let mut qsa_indices = Vec::new();
        for (l, &lt) in layer_types.iter().enumerate() {
            let lp = format!("{P}layers.{l}");
            let hca = Hc::load(&ck, &format!("{lp}.attn_hyper_connection"), true);
            let attn = match lt {
                "full_attention" => { qsa_indices.push(l); Attn::Qsa(Qsa::load(&ck, &format!("{lp}.self_attn"))) }
                "linear_attention" => Attn::Gdn(Gdn::load(&ck, &format!("{lp}.linear_attn"))),
                t => panic!("qwen4: layer {l} has layer type {t:?}"),
            };
            let hcm = Hc::load(&ck, &format!("{lp}.mlp_hyper_connection"), true);
            let moe = Moe::load(&ck, &format!("{lp}.mlp"));
            layers.push(Layer { idx: l, hca, attn, hcm, moe });
            if (l + 1) % 10 == 0 {
                eprintln!("[qwen4] loaded layers 0..{l} ({:.1}s)", t0.elapsed().as_secs_f64());
            }
        }
        ck.release_shards(&keep_files);
        tch::Cuda::synchronize(0);
        eprintln!("[qwen4] model ready in {:.1}s ({} layers, {} QSA, {} GDN)",
                  t0.elapsed().as_secs_f64(), n_layers, qsa_indices.len(), n_layers - qsa_indices.len());
        Model { n_layers, ple_layer, embed, layers, ple, mixer, lm_head, qsa_indices, _ck: ck }
    }

    pub fn new_kv_pool(&self, total: i64) -> KvPool {
        assert_eq!(total % 4, 0);
        let n = self.qsa_indices.len();
        let mut kc = Vec::with_capacity(n);
        let mut ks = Vec::with_capacity(n);
        let mut vc = Vec::with_capacity(n);
        let mut vs = Vec::with_capacity(n);
        let mut pooled = Vec::with_capacity(n);
        for _ in 0..n {
            kc.push(emp(&[total, QSA_HK, QSA_D], Kind::Uint8));
            ks.push(emp(&[total, QSA_HK], Kind::Float));
            vc.push(emp(&[total, QSA_HK, QSA_D], Kind::Uint8));
            vs.push(emp(&[total, QSA_HK], Kind::Float));
            pooled.push(emp(&[total / 4, 128], Kind::BFloat16));
        }
        let gib = (total as f64 * (QSA_HK * QSA_D * 2 + QSA_HK * 8 + 64) as f64 * n as f64) / (1u64 << 30) as f64;
        eprintln!("[qwen4] KV pool: {total} tokens ({n} QSA layers, {:.2} GiB)", gib);
        KvPool { total, kc, ks, vc, vs, pooled }
    }

    pub fn new_seq_in(&self, pool: &KvPool, base: i64, cap: i64) -> Seq {
        assert!(base % 4 == 0 && cap % 4 == 0 && base + cap <= pool.total);
        let dev = Device::Cuda(0);
        let mut states = Vec::with_capacity(self.n_layers);
        let mut qi = 0usize;
        for l in &self.layers {
            match l.attn {
                Attn::Gdn(_) => states.push(LayerState::Gdn {
                    s: Tensor::zeros([GDN_NV, GDN_D, GDN_D], (Kind::Float, dev)),
                    conv: Tensor::zeros([GDN_C, 3], (Kind::Float, dev)),
                }),
                Attn::Qsa(_) => {
                    states.push(LayerState::Qsa {
                        kc: pool.kc[qi].narrow(0, base, cap),
                        ks: pool.ks[qi].narrow(0, base, cap),
                        vc: pool.vc[qi].narrow(0, base, cap),
                        vs: pool.vs[qi].narrow(0, base, cap),
                        pooled: pool.pooled[qi].narrow(0, base / 4, cap / 4),
                        ring: Tensor::zeros([32, 128], (Kind::Float, dev)),
                    });
                    qi += 1;
                }
            }
        }
        Seq {
            states,
            ple_win: Tensor::zeros([9, F], (Kind::Float, dev)),
            pos: 0,
            cap,
            tokens: Vec::new(),
            pend_gdn: (0..self.n_layers).map(|_| None).collect(),
            pend_ple: None,
            gdn_gp: GdnPend::new(self.n_layers),
        }
    }

    /// Flush any fused pending GDN rows into `seq.states` and clear `pn` (call before prefill/checkpoint/reuse).
    pub fn gdn_flush(&self, seq: &Seq) {
        let dummy = Tensor::empty([0], (Kind::Float, Device::Cuda(0)));
        for l in &self.layers {
            if let (Attn::Gdn(g), LayerState::Gdn { s, .. }) = (&l.attn, &seq.states[l.idx]) {
                let y = seq.gdn_gp.y.get(l.idx as i64);
                let ab = seq.gdn_gp.ab.get(l.idx as i64);
                ffi::gdn_recur_segs_p(&y, &ab, &dummy, &g.a_log, &g.dt_bias, &g.norm,
                                      &ffi::Segs::new(&[(0, 0)], &[s]), None, None, false, &[seq.gdn_gp.ptr(l.idx)]);
            }
        }
        let _ = seq.gdn_gp.pn.shallow_clone().zero_();
    }

    /// Discard pending GDN rows (when states are being zeroed or overwritten by a checkpoint restore).
    pub fn gdn_discard(&self, seq: &Seq) {
        let _ = seq.gdn_gp.pn.shallow_clone().zero_();
    }

    pub fn reset(&self, seq: &mut Seq) {
        self.gdn_discard(seq);
        for st in &mut seq.states {
            match st {
                LayerState::Gdn { s, conv } => { let _ = s.zero_(); let _ = conv.zero_(); }
                LayerState::Qsa { ring, .. } => { let _ = ring.zero_(); }
            }
        }
        let _ = seq.ple_win.zero_();
        seq.pos = 0;
        seq.tokens.clear();
        for p in &mut seq.pend_gdn { *p = None; }
        seq.pend_ple = None;
    }

    /// Move the pending rows of the last uncommitted `step_dev` out of `seq` (for a captured verify / commit graph pair).
    pub fn take_pending(&self, seq: &mut Seq) -> Vec<Tensor> {
        let mut out: Vec<Tensor> = seq.pend_gdn.iter_mut().filter_map(Option::take).flat_map(|(q, y, ab)| [q, y, ab]).collect();
        out.extend(seq.pend_ple.take());
        out
    }

    pub fn embed_stack(&self, ids: &Tensor) -> Tensor {
        let e = self.embed.index_select(0, ids).to_kind(Kind::Float);
        e.unsqueeze(1).expand([ids.size()[0], H, D], false).contiguous()
    }

    pub fn embed_stack_bf16(&self, ids: &Tensor) -> Tensor {
        let e = self.embed.index_select(0, ids);
        e.unsqueeze(1).expand([ids.size()[0], H, D], false).contiguous()
    }

    /// Decode / small-prefill QSA of one sequence's `t` rows (`all`: the fused FP32 projection rows, see `qsa_split`):
    /// pool the indexer keys, write the FP8 KV rows, select the top QSA_BUDGET tokens, attend over them into `out`.
    /// `mark(i)` runs after the prep (0), the selection (1) and the attention (2), for the profilers.
    fn qsa_rows(q: &Qsa, st: &LayerState, all: &Tensor, p0: &Tensor, out: &Tensor, mark: &mut dyn FnMut(usize)) {
        let LayerState::Qsa { kc, ks, vc, vs, pooled, ring } = st else { unreachable!() };
        let t = all.size()[0];
        let [qp, kp, vp, ip] = qsa_split(all);
        let qq = emp(&[t, QSA_HQ, QSA_D], Kind::Float);
        let gate = emp(&[t, QSA_HQ, QSA_D], Kind::Float);
        let qi = emp(&[t, 4, 128], Kind::Float);
        ffi::qsa_pool(ring, &ip, t, p0, &q.ikn, pooled, None, None);
        ffi::qsa_prep(&qp, &kp, &vp, &ip, t, p0, &q.qn, &q.kn, &q.iqn, &qq, &gate, kc, ks, vc, vs, &qi, ring, None, None);
        let ld = pooled.size()[0];
        let sel = emp(&[t, SEL_LD], Kind::Int);
        let cnt = emp(&[t], Kind::Int);
        // score rows in blocks of <= 32 MB (one block unless the store holds more than 8M tokens)
        let rb = ((32i64 << 20) / ld.max(1)).clamp(1, t);
        let scores = emp(&[rb, ld], Kind::Float);
        mark(0);
        let mut a0 = 0;
        while a0 < t {
            let m = rb.min(t - a0);
            let pa = if a0 == 0 { p0.shallow_clone() } else { p0 + a0 };
            ffi::qsa_select(&qi.narrow(0, a0, m), pooled, m, &pa, &scores, ld, &sel.narrow(0, a0, m), &cnt.narrow(0, a0, m), SEL_LD);
            a0 += m;
        }
        mark(1);
        let ml = emp(&[t * QSA_HQ * QSA_SPLITS * 2], Kind::Float);
        let acc = emp(&[t * QSA_HQ * QSA_SPLITS * QSA_D], Kind::Float);
        ffi::qsa_attn(&qq, t, p0, Some((&sel, &cnt, SEL_LD)), kc, ks, vc, vs, &gate, &ml, &acc, QSA_SPLITS, out);
        mark(2);
    }

    /// Single-layer attention + MLP HC mix (for decode/verify chains of <= DEC_ROWS rows).
    fn block_pend(
        l: &Layer,
        sts: &[&LayerState],
        x: &Tensor,
        rows: &[(i64, i64)],
        pos: &Tensor,
        commit: bool,
        gdn_pp: Option<&[[usize; 3]]>,
        apply: Option<(&Tensor, &Tensor)>,
        tap_out: Option<&Tensor>,
        prof: Option<&mut [f64; 10]>,
    ) -> (Option<(Tensor, Tensor, Tensor)>, PendApply) {
        let mut t = if prof.is_some() { tch::Cuda::synchronize(0); std::time::Instant::now() } else { std::time::Instant::now() };
        let mark = |idx: usize, p: &mut Option<&mut [f64; 10]>, t: &mut std::time::Instant| {
            if let Some(arr) = p.as_deref_mut() {
                tch::Cuda::synchronize(0);
                let now = std::time::Instant::now();
                arr[idx] += (now - *t).as_secs_f64() * 1e3;
                *t = now;
            }
        };
        let mut prof = prof;
        let r = x.size()[0];
        let (post, a_in) = l.hca.mix_after(x, apply);
        if let Some(tbuf) = tap_out {
            tbuf.shallow_clone().copy_(&a_in);
        }
        mark(0, &mut prof, &mut t);
        let mut pending = None;
        let a = match &l.attn {
            Attn::Gdn(g) => {
                let (ss, cs): (Vec<&Tensor>, Vec<&Tensor>) = sts.iter()
                    .map(|st| match st { LayerState::Gdn { s, conv } => (s, conv), _ => unreachable!() }).unzip();
                let (ss, cs) = (ffi::Segs::new(rows, &ss), ffi::Segs::new(rows, &cs));
                let qkvz = g.qkvz.fwd(&a_in);
                let qkv = qkvz.narrow(1, 0, GDN_C);
                let z = qkvz.narrow(1, GDN_C, GDN_NV * GDN_D);
                let ab = g.ab.fwd(&a_in);
                mark(1, &mut prof, &mut t);
                let y = emp(&[r, GDN_C], Kind::Float);
                let out = emp(&[r, GDN_NV * GDN_D], Kind::Float);
                ffi::gdn_conv_segs(&qkv, &cs, &g.conv, &y);
                match gdn_pp {
                    Some(pp) => ffi::gdn_recur_segs_p(&y, &ab, &z, &g.a_log, &g.dt_bias, &g.norm, &ss, None, Some(&out), commit, pp),
                    None => ffi::gdn_recur_segs(&y, &ab, &z, &g.a_log, &g.dt_bias, &g.norm, &ss, None, Some(&out), commit),
                }
                if commit {
                    ffi::gdn_conv_commit_segs(&qkv, &cs, None);
                } else {
                    pending = Some((qkv, y, ab));
                }
                mark(2, &mut prof, &mut t);
                let o = g.o.fwd(&out);
                mark(1, &mut prof, &mut t);
                o
            }
            Attn::Qsa(q) => {
                let all = q.qkv_idx.fwd(&a_in);
                mark(3, &mut prof, &mut t);
                let out = emp(&[r, QSA_HQ * QSA_D], Kind::Float);
                for (g_idx, (&(r0, t_len), st)) in rows.iter().zip(sts).enumerate() {
                    let p0 = pos.narrow(0, g_idx as i64, 1);
                    Self::qsa_rows(q, st, &all.narrow(0, r0, t_len), &p0, &out.narrow(0, r0, t_len),
                                   &mut |i| mark([4, 8, 9][i], &mut prof, &mut t));
                }
                let o = q.o.fwd(&out);
                mark(3, &mut prof, &mut t);
                o
            }
        };
        let (post2, m_in) = l.hcm.mix_after(x, Some((post.as_ref().unwrap(), &a)));
        mark(0, &mut prof, &mut t);
        let m = l.moe.fwd(&m_in);
        mark(5, &mut prof, &mut t);
        (pending, Some((post2.unwrap(), m)))
    }

    /// Forward one sequence on `ids_dev [R]` (R <= DEC_ROWS), with pre-packed FP8 PLE `ple_dev [R * 16, 128] U8`
    /// and device position `pos_dev [1] I32`.
    /// If `taps_dev` is `Some([5, R, 2048] F32)`, writes the 5 DFlash2 target taps (entering layers 20,24,28,32,36).
    /// `do_prof` (QWEN4_LAYER_PROFILE, eager `step` only: it synchronizes, which a graph capture cannot) prints per-part times.
    /// Returns `logits [R, VOCAB] F32`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_dev(
        &self,
        seq: &mut Seq,
        ids_dev: &Tensor,
        ple_dev: &Tensor,
        pos_dev: &Tensor,
        commit: bool,
        taps_dev: Option<&Tensor>,
        do_prof: bool,
    ) -> Tensor {
        let mut p_arr = [0.0f64; 10];
        let r = ids_dev.size()[0];
        // pending GDN rows of the last commit_dev go into S inside this step's recurrence (<= GDN_PEND_ROWS rows) or
        // before it; a commit step consumes them for good, so pn is cleared after it
        let fused = r <= GDN_PEND_ROWS;
        if !fused { self.gdn_flush(seq); }
        let x = self.embed_stack(ids_dev);
        let rows = [(0i64, r)];
        let mut pend: PendApply = None;
        for l in &self.layers {
            if l.idx == self.ple_layer {
                let tp = if do_prof { tch::Cuda::synchronize(0); Some(std::time::Instant::now()) } else { None };
                flush_apply(&x, pend.take());
                let nrm = self.ple.apply(&x, ple_dev, &rows, &[&seq.ple_win]);
                if commit {
                    ffi::ple_commit(&seq.ple_win, &nrm, r, None);
                } else {
                    seq.pend_ple = Some(nrm);
                }
                if let Some(t0) = tp { tch::Cuda::synchronize(0); p_arr[6] += t0.elapsed().as_secs_f64() * 1e3; }
            }
            let tap_slot = TAP_LAYERS.iter().position(|&tl| tl == l.idx);
            let tap_slice = tap_slot.and_then(|si| taps_dev.map(|tb| tb.select(0, si as i64)));
            let gpp = fused.then(|| [seq.gdn_gp.ptr(l.idx)]);
            let (gp, p2) = Self::block_pend(l, &[&seq.states[l.idx]], &x, &rows, pos_dev, commit,
                                            gpp.as_ref().map(|a| a.as_slice()),
                                            pend.as_ref().map(|(a, b)| (a, b)), tap_slice.as_ref(),
                                            if do_prof { Some(&mut p_arr) } else { None });
            if !commit {
                seq.pend_gdn[l.idx] = gp;
            }
            pend = p2;
        }
        if fused && commit { let _ = seq.gdn_gp.pn.shallow_clone().zero_(); }
        let tl = if do_prof { tch::Cuda::synchronize(0); Some(std::time::Instant::now()) } else { None };
        let (_, h) = self.mixer.mix_after(&x, pend.as_ref().map(|(a, b)| (a, b)));
        let lg = self.lm_head.fwd(&h);
        if let Some(t0) = tl {
            tch::Cuda::synchronize(0);
            p_arr[7] = t0.elapsed().as_secs_f64() * 1e3;
            let tot: f64 = p_arr.iter().sum();
            eprintln!("[lprof R={r} pos={}] hc={:.2} gdn_proj={:.2} gdn_k={:.2} qsa_proj={:.2} qsa_prep={:.2} qsa_sel={:.2} qsa_attn={:.2} moe={:.2} ple={:.2} lm_head={:.2} sum={:.2}ms",
                      seq.pos, p_arr[0], p_arr[1], p_arr[2], p_arr[3], p_arr[4], p_arr[8], p_arr[9], p_arr[5], p_arr[6], p_arr[7], tot);
        }
        lg
    }

    /// Commit the first `n` accepted rows of the last uncommitted `step_dev` into `seq`'s GDN/PLE states.
    /// For `n <= GDN_PEND_ROWS` (and QWEN4_GDN_FUSED_COMMIT on) the GDN rows only go into `seq.gdn_gp` (see `GdnPend`):
    /// S gets them inside the next `step_dev`, which saves a recurrence pass per layer; so every uncommitted step must be
    /// followed by its commit.
    /// `nd_dev`: optional device int32 `[1]` (for CUDA graphs); if None, commits `n` rows.
    pub fn commit_dev(&self, seq: &mut Seq, n: i64, nd_dev: Option<&Tensor>) {
        if let Some(nrm) = &seq.pend_ple {
            ffi::ple_commit(&seq.ple_win, nrm, n, nd_dev);
        }
        let rows = [(0i64, n)];
        for l in &self.layers {
            if let Attn::Gdn(g) = &l.attn {
                if let Some((qkv, y, ab)) = &seq.pend_gdn[l.idx] {
                    let LayerState::Gdn { s, conv } = &seq.states[l.idx] else { unreachable!() };
                    let ss = ffi::Segs::new(&rows, &[s]);
                    let cs = ffi::Segs::new(&rows, &[conv]);
                    if n <= GDN_PEND_ROWS && gdn_fused_commit() {
                        ffi::gdn_pend_copy(y, ab, &ss, nd_dev, &[seq.gdn_gp.ptr(l.idx)], n);
                    } else {
                        ffi::gdn_recur_segs(y, ab, &Tensor::empty([0], (Kind::Float, Device::Cuda(0))),
                                            &g.a_log, &g.dt_bias, &g.norm, &ss, nd_dev, None, true);
                    }
                    ffi::gdn_conv_commit_segs(qkv, &cs, nd_dev);
                }
            }
        }
    }

    /// Simple eager single-sequence step of <= DEC_ROWS rows (updates `seq.pos` and `seq.tokens` when `commit = true`).
    pub fn step(&self, seq: &mut Seq, ids: &[i64], commit: bool, taps_dev: Option<&Tensor>) -> Tensor {
        static LPROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let do_prof = *LPROF.get_or_init(|| std::env::var("QWEN4_LAYER_PROFILE").as_deref() == Ok("1"));
        let r = ids.len() as i64;
        assert!((1..=DEC_ROWS).contains(&r), "qwen4: step on {r} rows (1..={DEC_ROWS}; longer inputs go through prefill)");
        assert!(seq.pos + r <= seq.cap, "qwen4: KV overflow: step {r} rows at {} in a store of {}", seq.pos, seq.cap);
        let dev = Device::Cuda(0);
        let packed = self.ple.pack_for_seq(seq, ids);
        let ple_dev = Tensor::from_slice(&packed).to_device(dev);
        let ids_dev = Tensor::from_slice(ids).to_device(dev);
        let pos_dev = Tensor::from_slice(&[seq.pos as i32]).to_device(dev);
        let logits = self.step_dev(seq, &ids_dev, &ple_dev, &pos_dev, commit, taps_dev, do_prof);
        if commit {
            seq.pos += ids.len() as i64;
            seq.tokens.extend_from_slice(ids);
        }
        logits
    }

    /// Layer-major prefill of `ids` on `seq`. Commits all states and advances `seq.pos` / `seq.tokens`.
    /// If `tap_window > 0`, also returns the last `min(ids.len(), tap_window)` rows of the 5 DFlash2 taps
    /// as `[5, N_tap, 2048] F32` (for seeding DFlash2 context KV).
    /// Returns `(last_logits [1, VOCAB] F32, Option<taps [5, N_tap, 2048] F32>)`.
    pub fn prefill(&self, seq: &mut Seq, ids: &[i64], tap_window: usize) -> (Tensor, Option<Tensor>) {
        self.gdn_flush(seq);
        static PPROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let do_pprof = *PPROF.get_or_init(|| std::env::var("QWEN4_PREFILL_PROFILE").as_deref() == Ok("1"));
        let mut pf = [0.0f64; 10]; // 0:ple_host 1:ple_gpu 2:hc 3:gdn_proj 4:gdn_k 5:qsa_proj 6:qsa_sel 7:qsa_attn 8:moe 9:other
        let pm = |idx: usize, pf: &mut [f64; 10], t: &mut std::time::Instant| {
            if do_pprof {
                tch::Cuda::synchronize(0);
                let now = std::time::Instant::now();
                pf[idx] += (now - *t).as_secs_f64() * 1e3;
                *t = now;
            }
        };
        let total = ids.len();
        assert!(total > 0);
        // the KV rows of this store end at seq.cap: past it, writes land in the next store's rows (serve.rs admits within it)
        assert!(seq.pos + total as i64 <= seq.cap, "prefill past the store capacity: {} + {total} > {}", seq.pos, seq.cap);
        let dev = Device::Cuda(0);
        let macro_sz = prefill_macro() as usize;
        let sub_sz = prefill_chunk();
        let tap_keep = tap_window.min(total);
        let tap_start_global = total - tap_keep;
        let taps_out = (tap_keep > 0).then(|| emp(&[TAP_LAYERS.len() as i64, tap_keep as i64, D], Kind::Float));

        let mut last_logits: Option<Tensor> = None;
        let mut off = 0usize;
        while off < total {
            let mut t = std::time::Instant::now();
            let chunk_n = (total - off).min(macro_sz);
            let chunk_ids = &ids[off..off + chunk_n];
            let p0 = seq.pos;

            // Gather PLE rows for this macro chunk
            let base = seq.tokens.len();
            let ple_rows = self.ple.rows_at(
                |i| if i < base { seq.tokens[i] } else { chunk_ids[i - base] },
                base, chunk_n,
            );
            let ple_host = self.ple.pack_rows(&ple_rows);
            let ple_dev = Tensor::from_slice(&ple_host).view([chunk_n as i64 * PLE_HEADS, PLE_W]).to_device(dev);
            pm(0, &mut pf, &mut t);

            let ids_dev = Tensor::from_slice(chunk_ids).to_device(dev);
            let use_bf16_pf = chunk_n as i64 > DEC_ROWS;
            let x = if use_bf16_pf { self.embed_stack_bf16(&ids_dev) } else { self.embed_stack(&ids_dev) };
            let n_subs = ((chunk_n as i64) + sub_sz - 1) / sub_sz;
            let pos_subs: Vec<Tensor> = (0..n_subs)
                .map(|si| Tensor::from_slice(&[(p0 + si * sub_sz) as i32]).to_device(dev))
                .collect();
            let mut pend: PendApply = None;
            pm(9, &mut pf, &mut t);

            for l in &self.layers {
                if l.idx == self.ple_layer {
                    if use_bf16_pf {
                        if let Some((po, yy)) = pend.take() {
                            ffi::hc_apply_xbf16_yf32(&x, &po, &yy, chunk_n as i64);
                        }
                        let mut a = 0i64;
                        while a < chunk_n as i64 {
                            let m = sub_sz.min(chunk_n as i64 - a);
                            let xs_f32 = x.narrow(0, a, m).to_kind(Kind::Float);
                            let nrm = self.ple.apply(&xs_f32, &ple_dev.narrow(0, a * PLE_HEADS, m * PLE_HEADS), &[(0, m)], &[&seq.ple_win]);
                            ffi::ple_commit(&seq.ple_win, &nrm, m, None);
                            x.narrow(0, a, m).copy_(&xs_f32);
                            a += m;
                        }
                    } else {
                        flush_apply(&x, pend.take());
                        let mut a = 0i64;
                        while a < chunk_n as i64 {
                            let m = sub_sz.min(chunk_n as i64 - a);
                            let nrm = self.ple.apply(&x.narrow(0, a, m), &ple_dev.narrow(0, a * PLE_HEADS, m * PLE_HEADS), &[(0, m)], &[&seq.ple_win]);
                            ffi::ple_commit(&seq.ple_win, &nrm, m, None);
                            a += m;
                        }
                    }
                    pm(1, &mut pf, &mut t);
                }
                let tap_slot = TAP_LAYERS.iter().position(|&tl| tl == l.idx);
                if use_bf16_pf {
                    // Layer-major prefill on BF16 activations (no F32 <-> BF16 casts)
                    let post_all = emp(&[chunk_n as i64, H], Kind::Float);
                    let min_all = emp(&[chunk_n as i64, D], Kind::BFloat16);
                    let mut a = 0i64;
                    let mut si = 0usize;
                    while a < chunk_n as i64 {
                        let m = sub_sz.min(chunk_n as i64 - a);
                        let xs = x.narrow(0, a, m);
                        let ap_sub = pend.as_ref().map(|(po, yy)| (po.narrow(0, a, m), yy.narrow(0, a, m)));
                        let a_in = emp(&[m, D], Kind::BFloat16);
                        let post_a = l.hca.mix_after_xbf16_into(&xs, ap_sub.as_ref().map(|(p, y)| (p, y)), None, &a_in);
                        pm(2, &mut pf, &mut t);

                        if let (Some(ts), Some(tb)) = (tap_slot, &taps_out) {
                            copy_taps(&tb.select(0, ts as i64), &a_in, off + a as usize, tap_start_global);
                        }

                        let pos_sub = &pos_subs[si];
                        let attn_out = match &l.attn {
                            Attn::Gdn(g) => {
                                let LayerState::Gdn { s, conv } = &seq.states[l.idx] else { unreachable!() };
                                let (ss, cs) = (ffi::Segs::new(&[(0, m)], &[s]), ffi::Segs::new(&[(0, m)], &[conv]));
                                let qkvz = g.qkvz.fwd_bf16_raw(&a_in);
                                let ab = g.ab.fwd_bf16_raw(&a_in);
                                let qkv = qkvz.narrow(1, 0, GDN_C);
                                let z = qkvz.narrow(1, GDN_C, GDN_NV * GDN_D);
                                pm(3, &mut pf, &mut t);
                                let y = emp(&[m, GDN_C], Kind::Float);
                                let out = emp(&[m, GDN_NV * GDN_D], Kind::BFloat16);
                                ffi::gdn_conv_segs_bf16(&qkv, &cs, &g.conv, &y);
                                ffi::gdn_recur_segs_bf16(&y, &ab, &z, &g.a_log, &g.dt_bias, &g.norm, &ss, None, Some(&out), true);
                                ffi::gdn_conv_commit_segs_bf16(&qkv, &cs, None);
                                pm(4, &mut pf, &mut t);
                                let o = g.o.fwd_bf16_raw(&out);
                                pm(3, &mut pf, &mut t);
                                o
                            }
                            Attn::Qsa(q) => {
                                let LayerState::Qsa { kc, ks, vc, vs, pooled, ring } = &seq.states[l.idx] else { unreachable!() };
                                let all = q.qkv_idx.fwd_bf16_raw(&a_in);
                                let [qp, kp, vp, ip] = qsa_split(&all);
                                pm(5, &mut pf, &mut t);
                                let qq = emp(&[m, QSA_HQ, QSA_D], Kind::Float);
                                let gate = emp(&[m, QSA_HQ, QSA_D], Kind::Float);
                                let qi = emp(&[m, 4, 128], Kind::Float);
                                ffi::qsa_pool_bf16(ring, &ip, m, pos_sub, &q.ikn, pooled, None, None);
                                ffi::qsa_prep_bf16(&qp, &kp, &vp, &ip, m, pos_sub, &q.qn, &q.kn, &q.iqn,
                                                   &qq, &gate, kc, ks, vc, vs, &qi, ring, None, None);
                                let ld = pooled.size()[0];
                                let sel = emp(&[m, SEL_LD], Kind::Int);
                                let cnt = emp(&[m], Kind::Int);
                                let rb = ((32i64 << 20) / ld.max(1)).clamp(1, m);
                                let scores = emp(&[rb, ld], Kind::Float);
                                let mut s0 = 0;
                                while s0 < m {
                                    let sm = rb.min(m - s0);
                                    let pa = if s0 == 0 { pos_sub.shallow_clone() } else { pos_sub + s0 };
                                    ffi::qsa_select(&qi.narrow(0, s0, sm), pooled, sm, &pa, &scores, ld,
                                                    &sel.narrow(0, s0, sm), &cnt.narrow(0, s0, sm), SEL_LD);
                                    s0 += sm;
                                }
                                pm(6, &mut pf, &mut t);
                                let out = emp(&[m, QSA_HQ * QSA_D], Kind::BFloat16);
                                ffi::qsa_attn_bf16(&qq, m, pos_sub, Some((&sel, &cnt, SEL_LD)), kc, ks, vc, vs, &gate, &out);
                                pm(7, &mut pf, &mut t);
                                let o = q.o.fwd_bf16_raw(&out);
                                pm(5, &mut pf, &mut t);
                                o
                            }
                        };
                        let post_dst = post_all.narrow(0, a, m);
                        let min_dst = min_all.narrow(0, a, m);
                        l.hcm.mix_after_xbf16_into(&xs, Some((post_a.as_ref().unwrap(), &attn_out)), Some(&post_dst), &min_dst);
                        pm(2, &mut pf, &mut t);
                        a += m;
                        si += 1;
                    }
                    let moe_out = l.moe.fwd_bf16(&min_all);
                    pm(8, &mut pf, &mut t);
                    pend = Some((post_all, moe_out));
                } else {
                    // Small prompt (chunk_n <= 16): exact FP32 decode path (single sub-chunk, zero copies)
                    let m = chunk_n as i64;
                    let (post_a, a_in) = l.hca.mix_after(&x, pend.as_ref().map(|(p, y)| (p, y)));
                    pm(2, &mut pf, &mut t);
                    if let (Some(ts), Some(tb)) = (tap_slot, &taps_out) {
                        copy_taps(&tb.select(0, ts as i64), &a_in, off, tap_start_global);
                    }
                    let pos_sub = &pos_subs[0];
                    let attn_out = match &l.attn {
                        Attn::Gdn(g) => {
                            let LayerState::Gdn { s, conv } = &seq.states[l.idx] else { unreachable!() };
                            let (ss, cs) = (ffi::Segs::new(&[(0, m)], &[s]), ffi::Segs::new(&[(0, m)], &[conv]));
                            let qkvz = g.qkvz.fwd(&a_in);
                            let ab = g.ab.fwd(&a_in);
                            let qkv = qkvz.narrow(1, 0, GDN_C);
                            let z = qkvz.narrow(1, GDN_C, GDN_NV * GDN_D);
                            pm(3, &mut pf, &mut t);
                            let y = emp(&[m, GDN_C], Kind::Float);
                            let out = emp(&[m, GDN_NV * GDN_D], Kind::Float);
                            ffi::gdn_conv_segs(&qkv, &cs, &g.conv, &y);
                            ffi::gdn_recur_segs(&y, &ab, &z, &g.a_log, &g.dt_bias, &g.norm, &ss, None, Some(&out), true);
                            ffi::gdn_conv_commit_segs(&qkv, &cs, None);
                            pm(4, &mut pf, &mut t);
                            let o = g.o.fwd(&out);
                            pm(3, &mut pf, &mut t);
                            o
                        }
                        Attn::Qsa(q) => {
                            let all = q.qkv_idx.fwd(&a_in);
                            pm(5, &mut pf, &mut t);
                            let out = emp(&[m, QSA_HQ * QSA_D], Kind::Float);
                            Self::qsa_rows(q, &seq.states[l.idx], &all, pos_sub, &out,
                                           &mut |i| if i > 0 { pm([0, 6, 7][i], &mut pf, &mut t) });
                            let o = q.o.fwd(&out);
                            pm(5, &mut pf, &mut t);
                            o
                        }
                    };
                    let (post_m, m_in) = l.hcm.mix_after(&x, Some((post_a.as_ref().unwrap(), &attn_out)));
                    pm(2, &mut pf, &mut t);
                    let moe_out = l.moe.fwd(&m_in);
                    pm(8, &mut pf, &mut t);
                    pend = Some((post_m.unwrap(), moe_out));
                }
            }
            // final mixer + lm_head only on the prompt's last token
            if off + chunk_n == total {
                let last_idx = chunk_n as i64 - 1;
                let xl = if use_bf16_pf { x.narrow(0, last_idx, 1).to_kind(Kind::Float) } else { x.narrow(0, last_idx, 1) };
                let ap = pend.as_ref().map(|(po, yy)| (po.narrow(0, last_idx, 1), yy.narrow(0, last_idx, 1)));
                let (_, h) = self.mixer.mix_after(&xl, ap.as_ref().map(|(p, y)| (p, y)));
                last_logits = Some(self.lm_head.fwd(&h));
            }
            seq.pos += chunk_n as i64;
            seq.tokens.extend_from_slice(chunk_ids);
            off += chunk_n;
        }
        if do_pprof {
            let sum: f64 = pf.iter().sum();
            eprintln!("[pprof total={total}] ple_h={:.1} ple_g={:.1} hc={:.1} gdn_p={:.1} gdn_k={:.1} qsa_p={:.1} qsa_sel={:.1} qsa_a={:.1} moe={:.1} oth={:.1} sum={:.1}ms ({:.0} tok/s)",
                      pf[0], pf[1], pf[2], pf[3], pf[4], pf[5], pf[6], pf[7], pf[8], pf[9], sum, total as f64 * 1000.0 / sum);
        }
        (last_logits.unwrap(), taps_out)
    }
}

/// Quick CLI smoke test: `spark-engine qwen4-gen <model_dir> <comma_prompt_ids> <max_new>`
pub fn cli_gen(dir: &Path, ids_csv: &str, max_new: usize) {
    let _guard = tch::no_grad_guard();
    let prompt: Vec<i64> = ids_csv.split(',').filter(|s| !s.is_empty()).map(|s| s.trim().parse().unwrap()).collect();
    let m = Model::load(dir);
    let cap = ((prompt.len() + max_new).div_ceil(4) * 4).max(16384) as i64;
    let pool = m.new_kv_pool(cap);
    let mut seq = m.new_seq_in(&pool, 0, cap);

    let tp = std::time::Instant::now();
    let (logits, _) = m.prefill(&mut seq, &prompt, 0);
    tch::Cuda::synchronize(0);
    let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;
    let mut next: i64 = i64::try_from(logits.argmax(-1, false).to_device(Device::Cpu).get(0)).unwrap();
    let mut out = vec![next];

    let td = std::time::Instant::now();
    for _ in 1..max_new {
        if next == EOS || next == IM_END { break; }
        let lg = m.step(&mut seq, &[next], true, None);
        next = i64::try_from(lg.argmax(-1, false).to_device(Device::Cpu).get(0)).unwrap();
        out.push(next);
    }
    tch::Cuda::synchronize(0);
    let dec_s = td.elapsed().as_secs_f64();
    let dec_tps = if out.len() > 1 { (out.len() - 1) as f64 / dec_s } else { 0.0 };
    eprintln!("[qwen4-gen] prompt={} ({:.1} ms, {:.1} tok/s), gen={} ({:.2} s, {:.1} tok/s)",
              prompt.len(), prefill_ms, prompt.len() as f64 * 1000.0 / prefill_ms, out.len(), dec_s, dec_tps);
    println!("TOKENS:{}", out.iter().map(|id| id.to_string()).collect::<Vec<_>>().join(","));
}

/// Decode-precision probe: `spark-engine qwen4-kl <model_dir> <seqs.txt> <ref.pt> [keep=384]`. Teacher-forces every line of
/// comma-separated token ids through the decode path (`step`, 4 rows per call like a k = 3 verify, so every linear runs its
/// decode copy) and keeps the log-softmax of each line's last `keep` rows. Without `ref.pt` it writes them there (run it
/// with QWEN4_DENSE_MODE=bf16 for the reference); with it, it prints KL(ref || this run) and the top-1 agreement.
pub fn cli_kl(dir: &Path, seqs: &Path, ref_path: &Path, keep: usize) {
    let _guard = tch::no_grad_guard();
    let lines: Vec<Vec<i64>> = std::fs::read_to_string(seqs).expect("qwen4-kl: read the sequences").lines()
        .filter(|l| !l.trim().is_empty()).map(|l| l.split(',').map(|v| v.trim().parse().expect("token id")).collect()).collect();
    let m = Model::load(dir);
    let cap = (lines.iter().map(Vec::len).max().expect("no sequences") as i64 + 3) / 4 * 4;
    let pool = m.new_kv_pool(cap);
    let mut seq = m.new_seq_in(&pool, 0, cap);
    let (mut lps, mut rows) = (Vec::new(), Vec::new());
    for ids in &lines {
        m.reset(&mut seq);
        let k0 = ids.len().saturating_sub(keep);
        for (i, blk) in ids.chunks(4).enumerate() {
            let lg = m.step(&mut seq, blk, true, None);
            let (a, b) = (i * 4, i * 4 + blk.len());
            if b > k0 {
                let s0 = k0.saturating_sub(a);
                lps.push(lg.narrow(0, s0 as i64, (b - a - s0) as i64).log_softmax(-1, Kind::Float).to_device(Device::Cpu));
            }
        }
        rows.push(ids.len() - k0);
    }
    let lp = Tensor::cat(&lps, 0);
    if !ref_path.exists() {
        lp.save(ref_path).expect("qwen4-kl: save the reference");
        eprintln!("[qwen4-kl] wrote {} reference rows ({} sequences) to {}", lp.size()[0], lines.len(), ref_path.display());
        return;
    }
    let rf = Tensor::load(ref_path).expect("qwen4-kl: load the reference");
    assert_eq!(rf.size(), lp.size(), "qwen4-kl: the reference was written for other sequences");
    let kl = (rf.exp() * (&rf - &lp)).sum_dim_intlist([-1i64].as_slice(), false, Kind::Double);
    let top1 = rf.argmax(-1, false).eq_tensor(&lp.argmax(-1, false)).to_kind(Kind::Double);
    let f = |t: &Tensor| t.double_value(&[]);
    let mut r0 = 0i64;
    for (i, &n) in rows.iter().enumerate() {
        let (k, t) = (kl.narrow(0, r0, n as i64), top1.narrow(0, r0, n as i64));
        println!("seq {i}: rows {n} KL mean {:.5} max {:.4} top-1 {:.4}", f(&k.mean(Kind::Double)), f(&k.max()), f(&t.mean(Kind::Double)));
        r0 += n as i64;
    }
    println!("all: rows {} KL mean {:.5} max {:.4} top-1 {:.4}", kl.size()[0], f(&kl.mean(Kind::Double)), f(&kl.max()), f(&top1.mean(Kind::Double)));
}
