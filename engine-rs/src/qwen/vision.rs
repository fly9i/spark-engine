//! Qwen vision tower (qwen4_exp vision: 27 ViT blocks of 1152, 16 heads, 2D axial RoPE, learned 48x48 position grid
//! resampled per image, 2x2 patch merger to the text embedding width) and the Qwen side of the multimodal prompt plumbing:
//! the segment geometry / encoder handed to the shared crate::mm_canvas, salted placeholder kinds, 3D (mRoPE) positions.
//!
//! Two weight formats, one forward:
//!   - Qwen3.8-Flash-Next: `vision_k6.safetensors` (EXL3 6-bit linears with biases; the fused qkv as stored in F16), merger
//!     to 2560;
//!   - Qwen4-35B-A3B: the official BF16 tower inside the checkpoint shards (`model.visual.*`, identical in the BF16 and
//!     FP8 repositories), merger to 2048. Its linears run on the shared BF16 GEMM (shim/bf16_gemm.cu) with fp32 activations
//!     split into QWEN_VIS_TERMS bf16 planes (default 3: exact operands, fp32 accumulation and output); attention in fp32
//!     (QWEN_VIS_ATT; fp16 flash is a measurable logits KL term). The fp32
//!     attention runs on the shared shim/vit_attn.cu (fp16 tensor cores with hi / lo operands, fp32 accuracy).
//! Data flow (crate::mm_canvas, as DS41): the front end resizes every image / video to its canvas (uint8 HWC, frames
//! stacked, sides multiples of 32) and expands each placeholder into salted ids in [MM_BASE, 2^24) (even: image, odd:
//! video), distinct per content, so prefix reuse (plain id `starts_with`) separates different media. The engine encodes
//! the segments a prefill chunk touches straight from the canvas and writes their rows into the chunk's embedding.
use super::ffi;
use super::load::Checkpoint;
use super::model::Exl3;
use crate::mm_canvas;
use std::path::PathBuf;
use crate::rtorch::{Device, Kind, Tensor};

pub const MM_BASE: i64 = mm_canvas::MM_BASE;
pub const IMAGE_PAD: i64 = 248056;
pub const VIDEO_PAD: i64 = 248057;

/// The vocabulary id behind a prompt id: salted placeholders are the image / video pad tokens (the n-gram embedding and the
/// MTP head see the pad ids, as the reference passes input_ids).
pub fn vocab_id(t: i64) -> i64 { if t >= MM_BASE { if t & 1 == 1 { VIDEO_PAD } else { IMAGE_PAD } } else { t } }

/// QWEN_VISION=1: load the vision tower (Qwen3.8 about 0.5 GB, Qwen4 0.83 GiB) and accept image / video requests.
pub fn enabled() -> bool { std::env::var("QWEN_VISION").as_deref() == Ok("1") }

/// The checkpoint files the tower needs besides the index's shards (Qwen3.8: vision_k6.safetensors; Qwen4: none).
pub fn extra_files(dir: &std::path::Path) -> Vec<&'static str> {
    if dir.join("vision_k6.safetensors").exists() { vec!["vision_k6.safetensors"] } else { vec![] }
}

/// A BF16 linear of the Qwen4 tower: W [N, Kp] bf16 as stored, K zero-padded to a multiple of 32 (the BF16 GEMM's k step;
/// only the MLP's fc2, K 4304 -> 4320; the padded input columns are zeros, so the sum is unchanged).
struct BLin { w: Tensor, n: i64, k: i64, kp: i64 }
impl BLin {
    fn load(ck: &Checkpoint, key: &str) -> Self {
        let w = ck.get(&format!("{key}.weight"));
        assert_eq!(w.kind(), Kind::BFloat16, "{key}: BF16 weight expected");
        let (n, k) = (w.size()[0], w.size()[1]);
        let kp = (k + 31) / 32 * 32;
        let w = if kp > k { w.constant_pad_nd([0, kp - k]) } else { w };
        BLin { w: w.contiguous(), n, k, kp }
    }
    /// x [M, K] fp32 -> [M, N] fp32: x split into `terms` bf16 planes, BF16 tensor-core products, fp32 accumulation / output.
    fn fwd(&self, x: &Tensor, terms: i32) -> Tensor {
        let m = x.size()[0];
        assert_eq!(x.size()[1], self.k, "vision linear input width");
        let x = x.to_kind(Kind::Float);
        let x = if self.kp > self.k { x.constant_pad_nd([0, self.kp - self.k]) } else { x.contiguous() };
        let planes = Tensor::empty([terms as i64, m, self.kp], (Kind::BFloat16, x.device()));
        ffi::bf16_split(&x, m, self.kp, terms, &planes);
        let y = Tensor::empty([m, self.n], (Kind::Float, x.device()));
        ffi::bf16_gemm_planes(&planes, m, self.kp, &self.w, self.n, &y, terms);
        y
    }
}

/// A projection of either tower.
enum VLin { Exl3(Exl3), Bf16(BLin) }
impl VLin {
    fn n(&self) -> i64 { match self { VLin::Exl3(l) => l.n, VLin::Bf16(l) => l.n } }
}
/// The fused qkv: Qwen3.8 stores it in F16 (cuBLASLt, fp16 input, fp32 output), Qwen4 in BF16 (as every other linear).
enum Qkv { F16(Tensor), Bf16(BLin) }

struct VBlock { n1w: Tensor, n1b: Tensor, qkv: Qkv, qkv_b: Tensor, proj: VLin, proj_b: Tensor, n2w: Tensor, n2b: Tensor,
                fc1: VLin, fc1_b: Tensor, fc2: VLin, fc2_b: Tensor }

pub struct Vision {
    hidden: i64, heads: i64, patch: i64, merge: i64, tps: i64, side: i64,
    pe_w: Tensor, pe_b: Tensor, pos: Tensor, blocks: Vec<VBlock>,
    mn_w: Tensor, mn_b: Tensor, m_fc1: VLin, m_fc1_b: Tensor, m_fc2: VLin, m_fc2_b: Tensor,
    inv_freq: Tensor, dev: Device,
    /// the official BF16 tower (Qwen4) rather than EXL3 vision_k6 (Qwen3.8)
    bf16: bool,
    /// output width (the text embedding: 2560 Qwen3.8, 2048 Qwen4)
    pub out: i64,
}

fn f32t(t: Tensor) -> Tensor { t.to_kind(Kind::Float).contiguous() }

/// QWEN_VIS_EXACT (read per call; default on): the vision tower's EXL3 linears take the GEMM output in fp32 (cuBLASLt) and
/// finish in fp32, instead of the many-row path's fp16 GEMM output. 2026-10-07 vs an fp32 reference (3 images + a video):
/// screen relL2 0.0246 -> 0.0032, worst merged row cos 0.797 -> 0.998, the others 0.0046/0.0036/0.0081 -> 0.0028/0.0029/
/// 0.0069, at +3..10% encode time. The error was the fp16 output, not the fp16 input (a hi/lo input split on top changed
/// nothing). For scale: bf16 activations, as in a bf16 ViT, give relL2 0.0169 and a worst row of 0.926 there.
fn exact_on() -> bool { std::env::var("QWEN_VIS_EXACT").as_deref() != Ok("0") }
/// Attention numerics (read per call): QWEN_VIS_ATT = f32 | f16 (flash) | bf16 | auto (f32 for segments of at most
/// QWEN_VIS_ATT32_MAX patches, default 16384 = 4096 merged tokens, f16 beyond); QWEN_VIS_ATT32=1 is the older spelling of
/// f32. Default: Qwen3.8 f16 (f32 measured 0.0032 -> 0.0022 relL2 at +55% time); Qwen4 f32. Against the official fp32
/// tower: f32 relL2 0.7..2.7e-5, f16 1.0..2.6e-3, bf16 0.9..2.3e-2; and in the logits (tail KL vs the fp32 reference, KV f32 to
/// isolate the tower): f32 1e-4 (cat) / 9e-4 (video) / 3.5e-3 (two images), f16 0.20 / 0.008 / 0.014 -- fp16 attention is a
/// measurable KL term. Cost: f32 is 1.5..2.3x the f16 encode time on images of 1..2.4K tokens and 4x at 12K tokens (38 s vs
/// 9 s). (A hi / lo fp16 split of q, k, v in one flash call of head dim 216 gave 0.7..4.5e-3 at 2x the f16 time: the error is
/// the fp16 P.V / output, not q.k.)
/// M7: `f32x` (Qwen4 default) = the same fp32-accurate attention on tensor cores (shim/vit_attn.cu spark_vit_attn_f32x: q / k / v
/// split into fp16 hi + lo, three products per MMA tile, flash form, no segment transposes; 1.5e-6 vs fp64 where the fp32
/// SDPA gives 1.1e-6); `f32` = the earlier fp32 SDPA; `auto` keeps its meaning with f32x below the size limit.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Att { F16, Bf16, F32, F32x, Auto }
extern "C" {
    // shim/vit_attn.cu (model independent): workspace size (halves), split of q / k / v rows into it (fp16 hi / lo), and the
    // non-causal attention per segment of n rows -> out fp32 [g*n, heads, hd]
    fn spark_vit_attn_ws_halves(g: i32, n: i32, heads: i32, hd: i32) -> i64;
    fn spark_vit_attn_split(x: *const f32, xrs: i64, cos: *const f32, sin: *const f32, which: i32, r0: i32, nr: i32, g: i32, n: i32,
                            heads: i32, hd: i32, scale: f32, ws: *mut std::ffi::c_void, st: *mut std::ffi::c_void) -> i32;
    fn spark_vit_attn_f32x(ws: *const std::ffi::c_void, out: *mut f32, g: i32, n: i32, heads: i32, hd: i32, st: *mut std::ffi::c_void) -> i32;
    fn rs_current_stream() -> *mut std::ffi::c_void;
}
fn att32_max() -> i64 { std::env::var("QWEN_VIS_ATT32_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(16384) }
/// QWEN_VIS_TERMS (read per call, 1..3; default VIS_TERMS_DEFAULT): bf16 planes of the fp32 activations in the Qwen4 tower's
/// BF16 GEMMs (3 = exact operands, 2 = hi + lo 2^-17, 1 = bf16 activations as the official bf16 inference).
const VIS_TERMS_DEFAULT: i32 = 3;
fn vis_terms() -> i32 {
    let t = std::env::var("QWEN_VIS_TERMS").ok().and_then(|v| v.parse().ok()).unwrap_or(VIS_TERMS_DEFAULT);
    assert!((1..=3).contains(&t), "QWEN_VIS_TERMS: 1..3");
    t
}

impl Vision {
    pub fn load(ck: &Checkpoint, cfg: &serde_json::Value) -> Self {
        let vc = &cfg["vision_config"];
        let num = |k: &str, d: f64| vc.get(k).and_then(|x| x.as_f64()).unwrap_or(d);
        let (hidden, heads, depth) = (num("hidden_size", 1152.) as i64, num("num_heads", 16.) as i64, num("depth", 27.) as usize);
        let (patch, merge, tps) = (num("patch_size", 16.) as i64, num("spatial_merge_size", 2.) as i64, num("temporal_patch_size", 2.) as i64);
        let side = (num("num_position_embeddings", 2304.) as f64).sqrt() as i64;
        let theta = vc.get("rope_parameters").and_then(|r| r.get("rope_theta")).and_then(|x| x.as_f64()).unwrap_or(10000.);
        assert!(vc.get("deepstack_visual_indexes").and_then(|d| d.as_array()).map_or(true, |a| a.is_empty()), "deepstack vision layers");
        let g = |n: &str| ck.get(&format!("model.visual.{n}"));
        // the official BF16 tower names its projections <name>.weight (EXL3: <name>.trellis)
        let bf16 = ck.has("model.visual.blocks.0.attn.proj.weight");
        let e = |n: &str| if bf16 { VLin::Bf16(BLin::load(ck, &format!("model.visual.{n}"))) } else { VLin::Exl3(Exl3::load(ck, &format!("model.visual.{n}"))) };
        let pe = g("patch_embed.proj.weight");
        assert_eq!(pe.size(), [hidden, 3, tps, patch, patch], "patch_embed shape");
        let pe_w = f32t(pe.reshape([hidden, 3 * tps * patch * patch]));
        let blocks = (0..depth).map(|i| {
            let b = |n: &str| g(&format!("blocks.{i}.{n}"));
            let qkv = if bf16 { Qkv::Bf16(BLin::load(ck, &format!("model.visual.blocks.{i}.attn.qkv"))) }
                      else { Qkv::F16(b("attn.qkv.weight").to_kind(Kind::Half).contiguous()) };
            VBlock { n1w: f32t(b("norm1.weight")), n1b: f32t(b("norm1.bias")), qkv,
                     qkv_b: f32t(b("attn.qkv.bias")), proj: e(&format!("blocks.{i}.attn.proj")), proj_b: f32t(b("attn.proj.bias")),
                     n2w: f32t(b("norm2.weight")), n2b: f32t(b("norm2.bias")), fc1: e(&format!("blocks.{i}.mlp.linear_fc1")),
                     fc1_b: f32t(b("mlp.linear_fc1.bias")), fc2: e(&format!("blocks.{i}.mlp.linear_fc2")), fc2_b: f32t(b("mlp.linear_fc2.bias")) }
        }).collect();
        let dev = Device::Cuda(0);
        // axial rope (vllm qwen3_vl: neox, half the head dim): inv_freq = 1 / theta^(arange(0, spatial, 2) / spatial), spatial = head_dim / 2, float32
        let spatial = hidden / heads / 2;
        let ex = Tensor::arange_start_step(0, spatial, 2, (Kind::Float, dev)) / (spatial as f64);
        let inv_freq = Tensor::from(theta).to_kind(Kind::Float).to_device(dev).pow(&ex).reciprocal();
        let m_fc2 = e("merger.linear_fc2");
        let out = m_fc2.n();
        if let Some(o) = vc.get("out_hidden_size").and_then(|x| x.as_i64()) { assert_eq!(o, out, "merger output width"); }
        eprintln!("[qwen-vision] loaded: depth {depth}, hidden {hidden}, heads {heads}, out {out}, rope theta {theta}, weights {}",
                  if bf16 { "BF16 (official)" } else { "EXL3 vision_k6" });
        Vision { hidden, heads, patch, merge, tps, side, pe_w, pe_b: f32t(g("patch_embed.proj.bias")), pos: f32t(g("pos_embed.weight")), blocks,
                 mn_w: f32t(g("merger.norm.weight")), mn_b: f32t(g("merger.norm.bias")), m_fc1: e("merger.linear_fc1"),
                 m_fc1_b: f32t(g("merger.linear_fc1.bias")), m_fc2, m_fc2_b: f32t(g("merger.linear_fc2.bias")), inv_freq, dev, bf16, out }
    }

    /// Resident bytes of the tower's tensors (the BF16 tower; None for EXL3, whose linears this does not count).
    pub fn bytes(&self) -> Option<i64> {
        if !self.bf16 { return None; }
        let tb = |t: &Tensor| t.numel() as i64 * t.kind().elt_size_in_bytes() as i64;
        let lb = |l: &VLin| match l { VLin::Bf16(l) => tb(&l.w), VLin::Exl3(_) => 0 };
        let mut n = tb(&self.pe_w) + tb(&self.pe_b) + tb(&self.pos) + tb(&self.mn_w) + tb(&self.mn_b) + lb(&self.m_fc1) + tb(&self.m_fc1_b)
                    + lb(&self.m_fc2) + tb(&self.m_fc2_b);
        for b in &self.blocks {
            n += [&b.n1w, &b.n1b, &b.qkv_b, &b.proj_b, &b.n2w, &b.n2b, &b.fc1_b, &b.fc2_b].iter().map(|t| tb(t)).sum::<i64>();
            n += match &b.qkv { Qkv::F16(w) => tb(w), Qkv::Bf16(l) => tb(&l.w) } + lb(&b.proj) + lb(&b.fc1) + lb(&b.fc2);
        }
        Some(n)
    }

    /// Weight format / numerics for the start-up report.
    pub fn describe(&self) -> String {
        if self.bf16 { format!("tower out {}: BF16, {} bf16 terms, attention {:?}", self.out, vis_terms(), self.att_kind()) }
        else { format!("tower out {}: EXL3 vision_k6, exact {}, attention {:?}", self.out, exact_on(), self.att_kind()) }
    }

    fn att_kind(&self) -> Att {
        match std::env::var("QWEN_VIS_ATT").as_deref() {
            Ok("f16") => Att::F16, Ok("bf16") => Att::Bf16, Ok("f32") => Att::F32, Ok("f32x") => Att::F32x, Ok("auto") => Att::Auto,
            _ if std::env::var("QWEN_VIS_ATT32").as_deref() == Ok("1") => Att::F32,
            _ => if self.bf16 { Att::F32x } else { Att::F16 },
        }
    }

    /// Canvas (uint8 [F, H, W, 3] on the device; F = 1 for an image, 2 G for G video groups) -> patch rows [G*gh*gw, 3*2*16*16]
    /// fp32 in the processor's merge-major order (normalized as below), an image duplicated in time.
    pub fn pixels(&self, canvas: &Tensor) -> (Tensor, i64, i64, i64) {
        let s = canvas.size();
        let (f, h, w) = (s[0], s[1], s[2]);
        let (p, m, t) = (self.patch, self.merge, self.tps);
        assert!(h % (p * m) == 0 && w % (p * m) == 0, "canvas {h}x{w} not aligned to {}", p * m);
        // Qwen4: the official (torchvision) processors' fused rescale + normalize, (x - 127.5) / 127.5 in IEEE float32, as a
        // 256-entry table (the device's division by a scalar rounds differently). Qwen3.8 keeps
        // its x * (1 / 255), (x - 0.5) / 0.5 (1 ulp apart at some levels).
        let x = if self.bf16 {
            let lut: Vec<f32> = (0..256).map(|v| (v as f32 - 127.5f32) / 127.5f32).collect();
            let lut = Tensor::from_slice(&lut).to_device(canvas.device());
            lut.index_select(0, &canvas.to_kind(Kind::Int64).reshape([-1])).view([f, h, w, 3])
        } else { (canvas.to_kind(Kind::Float) * (1.0 / 255.0) - 0.5) / 0.5 };
        let x = x.permute([0, 3, 1, 2]);   // [F, 3, H, W]
        let (g, x) = if f == 1 { (1, x.unsqueeze(0).expand([1, t, 3, h, w], false)) } else {
            assert_eq!(f % t, 0, "video frames must be a multiple of the temporal patch");
            (f / t, x.reshape([f / t, t, 3, h, w]))
        };
        let (gh, gw) = (h / p, w / p);
        // rtorch's CUDA strided-copy kernel (Shape8) supports at most 8 dims;
        // permute (t, 3) -> (3, t) first so 3 * t folds into one dim.
        let x = x.permute([0, 2, 1, 3, 4]).contiguous(); // [g, 3, t, h, w]
        let x = x.reshape([g, 3 * t, gh / m, m, p, gw / m, m, p]).permute([0, 2, 5, 3, 6, 1, 4, 7]).reshape([g * gh * gw, 3 * t * p * p]);
        (x.contiguous(), g, gh, gw)
    }

    /// Merge-major (row, col) of the patches of one gh x gw frame.
    fn coords(&self, gh: i64, gw: i64) -> Vec<(i64, i64)> {
        let m = self.merge;
        let mut v = Vec::with_capacity((gh * gw) as usize);
        for br in 0..gh / m { for bc in 0..gw / m { for ir in 0..m { for ic in 0..m { v.push((br * m + ir, bc * m + ic)); } } } }
        v
    }

    /// The learned 48 x 48 position grid resampled to gh x gw (bilinear, align_corners, float32 as vllm
    /// qwen3_vl pos_embed_interpolate_native), merge-major rows [gh*gw, hidden].
    fn pos_embed(&self, gh: i64, gw: i64) -> Tensor {
        let side = self.side;
        let taps = |i: i64, size: i64| -> [(i64, f32); 2] {
            let src = i as f32 * (side - 1) as f32 / ((size - 1).max(1)) as f32;
            let fl = src.floor();
            let t = |o: i64| (((fl as i64) + o).clamp(0, side - 1), (1.0 - (src - fl - o as f32).abs()).max(0.0));
            [t(0), t(1)]
        };
        let (mut idx, mut wt) = (Vec::new(), Vec::new());
        for (r, c) in self.coords(gh, gw) {
            let (hr, hc) = (taps(r, gh), taps(c, gw));
            for &(ti, wi) in &hr { for &(tj, wj) in &hc { idx.push(ti * side + tj); wt.push(wi * wj); } }
        }
        let n = gh * gw;
        let idx = Tensor::from_slice(&idx).to_device(self.dev);
        let wt = Tensor::from_slice(&wt).to_device(self.dev).view([n, 4, 1]);
        (self.pos.index_select(0, &idx).view([n, 4, self.hidden]) * wt).sum_dim_intlist(&[1i64][..], false, Kind::Float)
    }

    /// Axial rotary cos / sin [gh*gw, head_dim] (fp32) for one frame ([h | w | h | w]).
    fn rope(&self, gh: i64, gw: i64) -> (Tensor, Tensor) {
        let (hs, ws): (Vec<f32>, Vec<f32>) = self.coords(gh, gw).into_iter().map(|(r, c)| (r as f32, c as f32)).unzip();
        let hp = Tensor::from_slice(&hs).to_device(self.dev).unsqueeze(1) * self.inv_freq.unsqueeze(0);
        let wp = Tensor::from_slice(&ws).to_device(self.dev).unsqueeze(1) * self.inv_freq.unsqueeze(0);
        let hw = Tensor::cat(&[hp, wp], 1);
        let full = Tensor::cat(&[&hw, &hw], 1);
        (full.cos(), full.sin())
    }

    fn rotate(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Tensor {
        // x [N, H, D] fp32: x * cos + rotate_half(x) * sin
        let d = x.size()[2];
        let (x1, x2) = (x.narrow(2, 0, d / 2), x.narrow(2, d / 2, d / 2));
        let rot = Tensor::cat(&[x2.neg(), x1], 2);
        x * cos.unsqueeze(1) + rot * sin.unsqueeze(1)
    }

    fn linear_bias(&self, l: &VLin, x: &Tensor, b: &Tensor) -> Tensor {
        let l = match l {
            VLin::Bf16(l) => return l.fwd(x, vis_terms()) + b,
            VLin::Exl3(l) => l,
        };
        if !exact_on() { return l.fwd(&x.contiguous()) + b.narrow(0, 0, l.n); }
        let (m, k, n) = (x.size()[0], l.k, l.n);
        let (suh, svh) = l.scales();
        let xh = Tensor::empty([m, k], (Kind::Half, self.dev));
        ffi::exl3_had_in(&x.contiguous(), suh, &xh, m, k);
        let part = Tensor::empty([m, n], (Kind::Float, self.dev));
        ffi::lt_mm16(&xh, &l.inner_t(), &part);
        let y = part.empty_like();
        ffi::exl3_finish(&part, 1, svh, &y, m, n);
        y + b.narrow(0, 0, n)
    }

    /// `g` segments (an image, or the groups of a video) of grid gh x gw: patch rows -> merged tokens [g*gh*gw/4, out] fp32.
    pub fn forward(&self, px: &Tensor, g: i64, gh: i64, gw: i64) -> Tensor {
        let _ng = crate::rtorch::no_grad_guard();
        let n = gh * gw;
        let rows = g * n;
        let (heads, hd) = (self.heads, self.hidden / self.heads);
        let mut x = px.matmul(&self.pe_w.tr()) + &self.pe_b;
        let pe = self.pos_embed(gh, gw);
        x += if g > 1 { pe.repeat([g, 1]) } else { pe };
        let (cos, sin) = self.rope(gh, gw);
        let (cos, sin) = if g > 1 { (cos.repeat([g, 1]), sin.repeat([g, 1])) } else { (cos, sin) };
        let scale = (hd as f64).powf(-0.5);
        // Row blocks bound the activations: a 16K-token image has 65536 patch rows, whose full fp32 qkv / MLP intermediates
        // are 0.9..1.1 GiB each (2026-10-07: MemAvailable fell from 29 to 12 GiB for such an image without blocks).
        const BLK: i64 = 8192;
        let blocks = |f: &mut dyn FnMut(i64, i64)| { let mut r0 = 0; while r0 < rows { let nr = (rows - r0).min(BLK); f(r0, nr); r0 += nr; } };
        // attention: Qwen3.8 fp16 (flash), Qwen4 fp32 unless QWEN_VIS_ATT (att_kind)
        let (ak, tc) = match self.att_kind() {
            Att::F16 => (Kind::Half, false), Att::Bf16 => (Kind::BFloat16, false), Att::F32 => (Kind::Float, false), Att::F32x => (Kind::Float, true),
            Att::Auto => if n <= att32_max() { (Kind::Float, true) } else { (Kind::Half, false) },
        };
        let terms = vis_terms();
        // the tensor-core path: q / k / v rows go straight into the kernel's split workspace (no fp32 q / k / v tensors)
        let ws = tc.then(|| {
            let nh = unsafe { spark_vit_attn_ws_halves(g as i32, n as i32, heads as i32, hd as i32) };
            assert!(nh > 0, "spark_vit_attn: head dim {hd}");
            Tensor::zeros([nh], (Kind::Half, self.dev))
        });
        // x: rows of q / k / v as a view of the fused qkv rows (row stride 3 * hidden, heads contiguous); rope fused for q / k
        // (the same fp32 products and sum as Self::rotate)
        let split = |x: &Tensor, rope: Option<(&Tensor, &Tensor)>, which: i32, r0: i64, sc: f64| {
            assert!(x.stride()[1] == hd && x.stride()[2] == 1);
            let (c, s) = rope.map_or((std::ptr::null(), std::ptr::null()), |(c, s)| {
                assert!(c.is_contiguous() && s.is_contiguous());
                (c.data_ptr() as *const f32, s.data_ptr() as *const f32)
            });
            let rc = unsafe { spark_vit_attn_split(x.data_ptr() as *const f32, x.stride()[0], c, s, which, r0 as i32, x.size()[0] as i32, g as i32,
                                                   n as i32, heads as i32, hd as i32, sc as f32, ws.as_ref().unwrap().data_ptr(), rs_current_stream()) };
            assert_eq!(rc, 0, "spark_vit_attn_split failed ({rc})");
        };
        for b in &self.blocks {
            let qs = if tc { [0, 0, 0] } else { [rows, heads, hd] };
            let (q, k, v) = (Tensor::empty(qs, (ak, self.dev)), Tensor::empty(qs, (ak, self.dev)), Tensor::empty(qs, (ak, self.dev)));
            blocks(&mut |r0, nr| {
                let h = x.narrow(0, r0, nr).layer_norm([self.hidden], Some(&b.n1w), Some(&b.n1b), 1e-6, false);
                let qkv = match &b.qkv {
                    Qkv::F16(w) => {
                        let qkv = Tensor::empty([nr, 3 * self.hidden], (Kind::Float, self.dev));
                        ffi::lt_mm16(&h.to_kind(Kind::Half), w, &qkv);
                        qkv
                    }
                    Qkv::Bf16(l) => l.fwd(&h, terms),
                };
                let qkv = (qkv + &b.qkv_b).view([nr, 3, heads, hd]);
                let (c, sn) = (cos.narrow(0, r0, nr), sin.narrow(0, r0, nr));
                if tc {
                    split(&qkv.select(1, 0), Some((&c, &sn)), 0, r0, scale);
                    split(&qkv.select(1, 1), Some((&c, &sn)), 1, r0, 1.0);
                    split(&qkv.select(1, 2), None, 2, r0, 1.0);
                    return;
                }
                q.narrow(0, r0, nr).copy_(&Self::rotate(&qkv.select(1, 0), &c, &sn));
                k.narrow(0, r0, nr).copy_(&Self::rotate(&qkv.select(1, 1), &c, &sn));
                v.narrow(0, r0, nr).copy_(&qkv.select(1, 2));
            });
            // non-causal attention inside each segment: the tensor-core kernel on [rows, heads, hd] as they are, or SDPA on
            // [g, heads, n, hd]
            let o = if tc {
                let o = Tensor::empty([rows, self.hidden], (Kind::Float, self.dev));
                let rc = unsafe { spark_vit_attn_f32x(ws.as_ref().unwrap().data_ptr(), o.data_ptr() as *mut f32, g as i32, n as i32,
                                                      heads as i32, hd as i32, rs_current_stream()) };
                assert_eq!(rc, 0, "spark_vit_attn_f32x failed ({rc})");
                drop((q, k, v));
                o
            } else {
                let seg = |t: &Tensor| t.view([g, n, heads, hd]).transpose(1, 2).contiguous();
                let o = Tensor::scaled_dot_product_attention(&seg(&q), &seg(&k), &seg(&v), None::<Tensor>, 0.0, false, scale, false);
                drop((q, k, v));
                o.transpose(1, 2).reshape([rows, self.hidden])
            };
            blocks(&mut |r0, nr| {
                let mut xb = x.narrow(0, r0, nr);
                xb += self.linear_bias(&b.proj, &o.narrow(0, r0, nr).to_kind(Kind::Float), &b.proj_b);
                let h = xb.layer_norm([self.hidden], Some(&b.n2w), Some(&b.n2b), 1e-6, false);
                let a = self.linear_bias(&b.fc1, &h, &b.fc1_b).gelu("tanh");
                xb += self.linear_bias(&b.fc2, &a, &b.fc2_b);
            });
        }
        let x = x.layer_norm([self.hidden], Some(&self.mn_w), Some(&self.mn_b), 1e-6, false).reshape([rows / 4, 4 * self.hidden]);
        let x = self.linear_bias(&self.m_fc1, &x, &self.m_fc1_b).gelu("none");
        self.linear_bias(&self.m_fc2, &x, &self.m_fc2_b)
    }

    /// mm_canvas::MmState's encoder: one [tokens, out] fp32 tensor per segment of `it` (an image: frame 0, duplicated in time;
    /// a video: the 2-frame group at the segment's frame). Video groups share one grid: up to ~16K patches per forward
    /// (bounded activations).
    pub fn encode_segments(&self, it: &MmItem, segs: &[usize]) -> Vec<Tensor> {
        let video = is_video(it);
        let per = (it.height / 16) * (it.width / 16);
        let batch = if video { ((16384 / per).max(1)) as usize } else { 1 };
        let mut out = Vec::with_capacity(segs.len());
        for group in segs.chunks(batch) {
            let firsts: Vec<i64> = group.iter().map(|&si| it.segments[si].2).collect();
            let canvas = mm_canvas::read_frames(it, &firsts, if video { 2 } else { 1 }, self.dev);
            let (px, g, gh, gw) = self.pixels(&canvas);
            let y = self.forward(&px, g, gh, gw);
            let tok = gh * gw / 4;
            for k in 0..group.len() { out.push(y.narrow(0, k as i64 * tok, tok)); }
        }
        out
    }
}

/// One media item of a request (crate::mm_canvas): a video is an item of more than one frame (its canvas holds an even
/// number of frames, one 2-frame group per segment); an image has one frame and one segment.
pub type MmItem = mm_canvas::MmItem;
pub fn is_video(it: &MmItem) -> bool { it.frames > 1 }

/// The request's "mm" array: [{"path","frames","height","width","segments":[[pos,len,frame],...]}] (mm_canvas::parse_items)
/// with Qwen's geometry: canvas sides multiples of 32 (one merged token per 32 x 32 pixels, per segment), a video's frames
/// even and its segments at even frames.
pub fn parse_items(v: &serde_json::Value) -> Result<Vec<MmItem>, String> {
    if let Some(a) = v.as_array() {
        for it in a {
            if let (Some(vid), Some(f)) = (it["video"].as_bool(), it["frames"].as_i64()) {
                if vid != (f > 1) { return Err(format!("mm item: video {vid} with {f} frames")); }
            }
        }
    }
    let items = mm_canvas::parse_items(v, |it| {
        if it.height < 32 || it.width < 32 || it.height % 32 != 0 || it.width % 32 != 0 || (is_video(it) && it.frames % 2 != 0) {
            return Err(format!("mm item has a bad canvas {}x{}x{}", it.frames, it.height, it.width));
        }
        Ok(((it.height / 32) * (it.width / 32)) as usize)
    })?;
    for it in &items {
        for &(pos, len, frame) in &it.segments {
            if is_video(it) && (frame % 2 != 0 || frame + 2 > it.frames) {
                return Err(format!("mm segment ({pos},{len},{frame}) does not fit the canvas"));
            }
        }
    }
    Ok(items)
}

/// Check a prompt's salted placeholders against its items (mm_canvas::validate) and their kind: image segments hold even
/// salted ids, video segments odd ones (vocab_id maps them to the image / video pad).
pub fn validate(ids: &[i64], vocab: i64, items: &[MmItem]) -> Result<(), String> {
    mm_canvas::validate(ids, vocab, items)?;
    for it in items {
        let odd = is_video(it) as i64;
        for &(pos, len, _) in &it.segments {
            if let Some(j) = (pos..pos + len).find(|&j| ids[j] & 1 != odd) {
                return Err(format!("placeholder id at {j} has no mm segment of its kind"));
            }
        }
    }
    Ok(())
}

/// mRoPE positions (t, h, w) of every prompt token (vllm Qwen3VL _get_mrope_input_positions / transformers qwen4_exp
/// get_rope_index: text runs advance by one; an image / video group of merged grid gh x gw starting at position s takes
/// (s, s + row, s + col) and advances the position by max(gh, gw)), and the delta of the text after the prompt (its
/// position = token index - delta).
pub fn rope_positions(n: usize, items: &[MmItem]) -> (Vec<[i32; 3]>, i64) {
    let mut seg: Vec<(usize, usize, i64, i64)> = items.iter()
        .flat_map(|it| it.segments.iter().map(move |&(p, l, _)| (p, l, it.height / 32, it.width / 32))).collect();
    seg.sort_unstable();
    let mut out = Vec::with_capacity(n);
    let (mut i, mut cur) = (0usize, 0i64);
    for (p, l, gh, gw) in seg {
        while i < p { out.push([cur as i32; 3]); cur += 1; i += 1; }
        assert_eq!((gh * gw) as usize, l);
        for r in 0..gh { for c in 0..gw { out.push([cur as i32, (cur + r) as i32, (cur + c) as i32]); } }
        i += l;
        cur += gh.max(gw);
    }
    while i < n { out.push([cur as i32; 3]); cur += 1; i += 1; }
    (out, n as i64 - cur)
}

/// Per-sequence encoder state: crate::mm_canvas::MmState with this tower as its encoder (fields such as encode_ms /
/// encoded_tokens through Deref).
pub struct MmState(mm_canvas::MmState);
impl std::ops::Deref for MmState {
    type Target = mm_canvas::MmState;
    fn deref(&self) -> &Self::Target { &self.0 }
}

impl MmState {
    pub fn new(items: Vec<MmItem>) -> Self { MmState(mm_canvas::MmState::new(items)) }

    /// Encode every segment that intersects [begin, end) and is not cached yet, then return (rows of this chunk that are
    /// placeholders, relative to begin; their embeddings [k, out] fp32) in position order (mm_canvas::MmState::chunk_rows).
    pub fn chunk_rows(&mut self, vision: &Vision, begin: usize, end: usize) -> Option<(Vec<i64>, Tensor)> {
        let enc0 = self.0.encoded_tokens;
        let r = self.0.chunk_rows(begin, end, |it, segs| vision.encode_segments(it, segs));
        // give large encodes' cached blocks back to the driver (unified memory: the caching allocator would keep them
        // out of MemAvailable, 8.5 GiB after a 16K-token image)
        if self.0.encoded_tokens > enc0 + 4096 {
            extern "C" { fn rs_empty_cache(); }
            crate::rtorch::Cuda::synchronize(0);
            unsafe { rs_empty_cache(); }
        }
        r
    }
}

/// `qwen-vision-probe <model_dir> <canvas.u8|pixels.f32> <frames> <height> <width> <out>`: encode one canvas with the serving
/// code and write <out>.pixels.f32 / <out>.embeds.f32 (comparison with an FP32 reference).
/// QWEN_VIS_PROBE_REPS=n (default 1): timed forwards after the warm-up (the reported time is their mean).
/// `<canvas>` = @<list file>: one job per line, `[VAR=value ...] <canvas> <frames> <height> <width> <out>` (the variables, e.g.
/// QWEN_VIS_TERMS / QWEN_VIS_ATT, are set for that job only; the other arguments are then ignored), one tower load.
pub fn probe(dir: &std::path::Path, canvas: &str, frames: i64, h: i64, w: i64, out: &str) {
    let _g = crate::rtorch::no_grad_guard();
    let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
    let t0 = std::time::Instant::now();
    let ck = Checkpoint::open(dir, &extra_files(dir), Device::Cuda(0));
    let v = Vision::load(&ck, &cfg);
    crate::rtorch::Cuda::synchronize(0);
    eprintln!("[qwen-vision-probe] tower loaded in {:.2} s ({})", t0.elapsed().as_secs_f64(), v.describe());
    if let Some(list) = canvas.strip_prefix('@') {
        for line in std::fs::read_to_string(list).unwrap().lines().filter(|l| !l.trim().is_empty()) {
            let toks: Vec<&str> = line.split_whitespace().collect();
            let nv = toks.iter().take_while(|t| t.contains('=')).count();
            let vars: Vec<(String, Option<String>)> = toks[..nv].iter().map(|t| {
                let (k, val) = t.split_once('=').unwrap();
                let old = std::env::var(k).ok();
                std::env::set_var(k, val);
                (k.to_string(), old)
            }).collect();
            let a = &toks[nv..];
            eprintln!("[qwen-vision-probe] job: {line} ({})", v.describe());
            probe_one(&v, a[0], a[1].parse().unwrap(), a[2].parse().unwrap(), a[3].parse().unwrap(), a[4]);
            for (k, old) in vars { match old { Some(o) => std::env::set_var(&k, o), None => std::env::remove_var(&k) } }
        }
        return;
    }
    probe_one(&v, canvas, frames, h, w, out);
}

fn probe_one(v: &Vision, canvas: &str, frames: i64, h: i64, w: i64, out: &str) {
    // a ".f32" input holds patch rows (the HF processor's pixel_values) instead of a uint8 canvas
    let (px, g, gh, gw) = if canvas.ends_with(".f32") {
        let b = std::fs::read(canvas).unwrap();
        let f: Vec<f32> = b.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let g = if frames == 1 { 1 } else { frames / 2 };
        let (gh, gw) = (h / 16, w / 16);
        (Tensor::from_slice(&f).view([g * gh * gw, 1536]).to_device(Device::Cuda(0)), g, gh, gw)
    } else {
        let it = MmItem { path: PathBuf::from(canvas), frames, height: h, width: w, segments: vec![] };
        let firsts: Vec<i64> = if frames == 1 { vec![0] } else { (0..frames / 2).map(|g| 2 * g).collect() };
        let c = mm_canvas::read_frames(&it, &firsts, if frames == 1 { 1 } else { 2 }, Device::Cuda(0));
        v.pixels(&c)
    };
    let _ = v.forward(&px, g, gh, gw);
    crate::rtorch::Cuda::synchronize(0);
    let reps: usize = std::env::var("QWEN_VIS_PROBE_REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
    let t0 = std::time::Instant::now();
    let mut y = None;
    for _ in 0..reps { y = Some(v.forward(&px, g, gh, gw)); }
    crate::rtorch::Cuda::synchronize(0);
    let y = y.unwrap();
    eprintln!("[qwen-vision-probe] grid {g}x{gh}x{gw}: forward {:.1} ms -> {:?}", t0.elapsed().as_secs_f64() * 1e3 / reps as f64, y.size());
    let dump = |t: &Tensor, s: &str| {
        let v = Vec::<f32>::try_from(t.to_kind(Kind::Float).to_device(Device::Cpu).reshape([-1])).unwrap();
        std::fs::write(format!("{out}.{s}.f32"), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    };
    dump(&px, "pixels");
    dump(&y, "embeds");
}

/// `qwen-mm-tail <model_dir> <request.json> <n> <out.f32>` (M6, QWEN_VISION=1): prefill one multimodal prompt as qwen-serve
/// does (request = the engine request's "prompt_ids" + "mm"; mRoPE positions, canvases encoded per prefill pass, rows written
/// into the embedding, QWEN_PREFILL_MACRO passes) and write the logits of its last n rows (float32 [n, vocab]) for the tail
/// KL against the reference.
pub fn mm_tail(dir: &std::path::Path, req: &str, n: usize, out: &str) {
    let _g = crate::rtorch::no_grad_guard();
    assert!(enabled(), "qwen-mm-tail needs QWEN_VISION=1");
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(req).unwrap()).unwrap();
    let ids: Vec<i64> = v["prompt_ids"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
    let m = super::model::Model::load(dir);
    let items = parse_items(&v["mm"]).and_then(|it| validate(&ids, m.vocab, &it).map(|_| it)).unwrap_or_else(|e| panic!("{e}"));
    let vis = m.vision.as_ref().expect("vision tower");
    let mut seq = m.new_seq(ids.len() as i64 + 64);
    let (rp, delta) = rope_positions(ids.len(), &items);
    m.set_mrope(&seq, &rp, delta);
    let mut mm = MmState::new(items);
    let t0 = std::time::Instant::now();
    let (mut lo, mut x) = (0usize, None);
    while lo < ids.len() {
        let hi = (lo + super::model::prefill_macro() as usize).min(ids.len());
        let mut vrows = mm.chunk_rows(vis, lo, hi);
        // QWEN_MM_TAIL_ROWS=<f32 file> (diagnostic): the vision rows of the whole prompt [k, out] from elsewhere (e.g. the
        // reference tower's), in position order, instead of this tower's
        if let (Ok(f), Some((offs, r))) = (std::env::var("QWEN_MM_TAIL_ROWS"), vrows.as_mut()) {
            let b = std::fs::read(f).unwrap();
            let all: Vec<f32> = b.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let all = Tensor::from_slice(&all).view([-1, r.size()[1]]);
            let before = ids[..lo].iter().filter(|&&t| crate::mm_canvas::is_salted(t)).count() as i64;
            *r = all.narrow(0, before, offs.len() as i64).to_device(r.device());
        }
        x = Some(m.prefill_lm_mm(&mut seq, &ids[lo..hi], vrows).1);
        lo = hi;
    }
    let x = x.unwrap();
    assert!(n as i64 <= x.size()[0], "tail longer than the last prefill pass");
    let lg = m.rows_logits(&x, n as i64);
    super::ldump::flush();      // QWEN_LAYER_DUMP=<dir>: the per-layer rows of the whole prompt (diagnostic)
    crate::rtorch::Cuda::synchronize(0);
    eprintln!("[qwen-mm-tail] {} ids ({} encoded) in {:.0} ms -> logits {:?}", ids.len(), mm.encoded_tokens, t0.elapsed().as_secs_f64() * 1e3, lg.size());
    let v = Vec::<f32>::try_from(lg.to_kind(Kind::Float).to_device(Device::Cpu).reshape([-1])).unwrap();
    std::fs::write(out, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
}
