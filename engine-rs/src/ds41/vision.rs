//! DeepSeek-V4.1-Flash image input (DS41_VISION=1, rank 0): the DeepSeek-ViT (32 blocks of 1024, 16 heads, 2D RoPE,
//! patch 14, BF16 as stored), the aligner (3x3 pixel-unshuffle + two-layer MLP to the 5120-wide embedding) and the
//! span delimiters, as the official inference/vision.py + model.py `merge_image_embeddings`.
//!
//! An image of canvas H x W (multiples of 14, gray-padded by the front end: serve/mm_ds41.py, official
//! image_processor.py) is a gh x gw token grid (gh = ceil(H / 42), gw = ceil(W / 42)) the prompt sees as
//!   [IMAGE_START] + ([IMAGE] * gw + [IMAGE_NEW_LINE]) * gh + [IMAGE_END]
//! Every position of the span is a salted placeholder (crate::mm_canvas); the backbone treats them as image tokens:
//! the MoE gates route them with `bias_vl`, the engram skips them (n-gram history DEAD, gate shut), as the official
//! model does with `token_types >= 0`.
use super::load::Checkpoint;
use crate::mm_canvas::{read_frames, MmItem};
use crate::rtorch::{Device, Kind, Tensor};

pub fn enabled() -> bool { std::env::var("DS41_VISION").as_deref() == Ok("1") }

fn vis_att_f32x() -> bool { std::env::var("DS41_VIS_ATT_F32X").as_deref() != Ok("0") }

extern "C" {
    fn spark_vit_attn_ws_halves(g: i32, n: i32, heads: i32, hd: i32) -> i64;
    fn spark_vit_attn_split_bf16(
        x: *const std::ffi::c_void, xrs: i64, cos: *const f32, sin: *const f32, which: i32, r0: i32, nr: i32,
        g: i32, n: i32, heads: i32, hd: i32, scale: f32, ws: *mut std::ffi::c_void, st: *mut std::ffi::c_void,
    ) -> i32;
    fn spark_vit_attn_f32x_bf16(
        ws: *const std::ffi::c_void, out: *mut std::ffi::c_void, g: i32, n: i32, heads: i32, hd: i32, st: *mut std::ffi::c_void,
    ) -> i32;
    fn rs_current_stream() -> *mut std::ffi::c_void;
}

/// Which rank hosts the DeepSeek-ViT weights when `DS41_VISION=1`.
/// In TP2 with cold-expert cache (`world == 2 && expert_cache`), rank 0 also hosts the front end and request buffers
/// (~1.3-1.7 GiB tighter than rank 1), so offloading Vision (~1.2 GiB + warm-up working set) to rank 1 balances both
/// ranks and frees +150-200 extra resident hot expert slots (`DS41_VISION_RANK=0` restores rank 0).
pub fn target_rank(world: usize, expert_cache: bool) -> usize {
    if world <= 1 { return 0; }
    if let Ok(v) = std::env::var("DS41_VISION_RANK") {
        if let Ok(r) = v.parse::<usize>() {
            return r.min(world - 1);
        }
    }
    if world == 3 { 2 } else if world == 2 && expert_cache { 1 } else { 0 }
}

/// Lightweight geometry metadata (0 GPU bytes) so rank 0 can validate image requests when another rank hosts `Vision`.
#[derive(Clone, Copy)]
pub struct VisionMeta {
    pub patch: i64,
    pub ratio: i64,
    pub max_tokens: i64,
}
impl VisionMeta {
    pub fn load(cfg_dir: &std::path::Path) -> Self {
        let v: serde_json::Value = serde_json::from_reader(
            std::fs::File::open(cfg_dir.join("inference/config.json")).expect("inference/config.json"),
        ).unwrap();
        let i = |k: &str| v[k].as_i64().unwrap_or_else(|| panic!("config {k}"));
        Self { patch: i("vision_patch_size"), ratio: i("vision_downsample_ratio"), max_tokens: i("vision_max_n_token") }
    }
    pub fn grid(&self, h: i64, w: i64) -> (i64, i64) {
        ((h / self.patch + self.ratio - 1) / self.ratio, (w / self.patch + self.ratio - 1) / self.ratio)
    }
    pub fn seg_len(&self, it: &MmItem) -> Result<usize, String> {
        if it.frames != 1 { return Err("DeepSeek-V4.1 takes images only (no video)".into()); }
        if it.height % self.patch != 0 || it.width % self.patch != 0 {
            return Err(format!("image canvas {}x{} is not a multiple of {}", it.height, it.width, self.patch));
        }
        let (gh, gw) = self.grid(it.height, it.width);
        let n = gh * (gw + 1) + 2;
        if n > self.max_tokens { return Err(format!("image canvas {}x{} is {n} tokens, above {}", it.height, it.width, self.max_tokens)); }
        Ok(n as usize)
    }
}

struct Block { n1: Tensor, wqkv: Tensor, bqkv: Tensor, wo: Tensor, bo: Tensor, n2: Tensor, w1: Tensor, w2: Tensor }

pub struct Vision {
    dim: i64, heads: i64, patch: i64, ratio: i64, max_tokens: i64,
    pe_w: Tensor, pe_b: Tensor, blocks: Vec<Block>, norm: Tensor,
    a_w1: Tensor, a_b1: Tensor, a_w2: Tensor, a_b2: Tensor,
    /// [3, dim] BF16: IMAGE_START, IMAGE_END, IMAGE_NEW_LINE
    delims: Tensor,
    inv_freq: Tensor,
    pub dev: Device,
}

impl Vision {
    /// Weights from the original checkpoint (`ck`: the shards do not carry them; ~0.95 GB BF16).
    pub fn load(ck: &Checkpoint, cfg_dir: &std::path::Path) -> Vision {
        let v: serde_json::Value = serde_json::from_reader(std::fs::File::open(cfg_dir.join("inference/config.json")).expect("inference/config.json")).unwrap();
        let i = |k: &str| v[k].as_i64().unwrap_or_else(|| panic!("config {k}"));
        let (layers, dim, heads, patch, ratio) = (i("vision_n_layers"), i("vision_dim"), i("vision_n_heads"), i("vision_patch_size"), i("vision_downsample_ratio"));
        let theta = v["vision_rope_theta"].as_f64().unwrap_or(10000.0);
        let g = |k: &str| ck.get(k, Kind::BFloat16);
        // RMSNorm weights in the checkpoint are BF16: keep BF16 so CUDA uses fused ds41_rms_norm
        // (FP32 internal accumulation, identical math to FP32 weight cast without 6x intermediate allocations).
        let blocks = (0..layers).map(|l| {
            let b = |n: &str| format!("vision.blocks.{l}.{n}");
            Block { n1: g(&b("norm1.weight")), wqkv: g(&b("attn.wqkv.weight")), bqkv: g(&b("attn.wqkv.bias")), wo: g(&b("attn.wo.weight")),
                    bo: g(&b("attn.wo.bias")), n2: g(&b("norm2.weight")), w1: g(&b("mlp.w1.weight")), w2: g(&b("mlp.w2.weight")) }
        }).collect();
        let dev = ck.dev;
        // inv_freq = 1 / theta^(arange(0, rope_dim, 2) / rope_dim), rope_dim = head_dim / 2, FP32
        let rd = dim / heads / 2;
        let ex = Tensor::arange_start_step(0, rd, 2, (Kind::Float, dev)) / (rd as f64);
        let p = Tensor::from(theta as f32).to_device(dev).pow(&ex);
        let inv_freq = p.ones_like() / p;
        let delims = Tensor::stack(&[g("image_start"), g("image_end"), g("image_newline")], 0);
        let vis = Vision { dim, heads, patch, ratio, max_tokens: i("vision_max_n_token"), pe_w: g("vision.patch_embed.proj.weight"),
            pe_b: g("vision.patch_embed.proj.bias"), blocks, norm: g("vision.norm.weight"), a_w1: g("aligner.w1.weight"), a_b1: g("aligner.w1.bias"),
            a_w2: g("aligner.w2.weight"), a_b2: g("aligner.w2.bias"), delims, inv_freq, dev };
        eprintln!("[ds41-vision] loaded: {layers} blocks of {dim}, {heads} heads, patch {patch}, downsample {ratio}, theta {theta}");
        vis
    }

    /// Token grid (gh, gw) of a canvas H x W.
    pub fn grid(&self, h: i64, w: i64) -> (i64, i64) {
        ((h / self.patch + self.ratio - 1) / self.ratio, (w / self.patch + self.ratio - 1) / self.ratio)
    }
    /// The span length of an item (mm_canvas::parse_items' `seg_len`): images only, canvas sides multiples of the patch.
    pub fn seg_len(&self, it: &MmItem) -> Result<usize, String> {
        if it.frames != 1 { return Err("DeepSeek-V4.1 takes images only (no video)".into()); }
        if it.height % self.patch != 0 || it.width % self.patch != 0 { return Err(format!("image canvas {}x{} is not a multiple of {}", it.height, it.width, self.patch)); }
        let (gh, gw) = self.grid(it.height, it.width);
        let n = gh * (gw + 1) + 2;
        if n > self.max_tokens { return Err(format!("image canvas {}x{} is {n} tokens, above {}", it.height, it.width, self.max_tokens)); }
        Ok(n as usize)
    }

    fn rms(x: &Tensor, w: &Tensor) -> Tensor {
        if x.device().is_cuda() && x.kind() == Kind::BFloat16 && w.kind() == Kind::BFloat16 {
            return super::kern::rms_norm(x, w, 1e-6);
        }
        let xf = x.to_kind(Kind::Float);
        let xf = &xf * (xf.square().mean_dim([-1i64].as_slice(), true, Kind::Float) + 1e-6).rsqrt();
        (w.to_kind(Kind::Float) * xf).to_kind(x.kind())
    }

    /// Canvas uint8 [1, H, W, 3] -> patches [nh * nw, 3 * p * p] BF16 (row-major patches, (c, y, x) inside).
    pub fn patches(&self, canvas: &Tensor) -> (Tensor, i64, i64) {
        let s = canvas.size();
        let (h, w, p) = (s[1], s[2], self.patch);
        let (nh, nw) = (h / p, w / p);
        let x = canvas.get(0).permute([2, 0, 1]).to_kind(Kind::Float) / 255.0;
        let x = ((x - 0.5) / 0.5).to_kind(Kind::BFloat16);
        (x.reshape([3, nh, p, nw, p]).permute([1, 3, 0, 2, 4]).reshape([nh * nw, 3 * p * p]), nh, nw)
    }

    /// ViT + aligner: patches [nh * nw, 588] -> aligner rows [gh * gw, dim_llm] BF16 (row-major grid).
    pub fn encode(&self, px: &Tensor, nh: i64, nw: i64) -> Tensor {
        let _g = crate::rtorch::no_grad_guard();
        let n = nh * nw;
        let (heads, hd) = (self.heads, self.dim / self.heads);
        let mut x = px.linear(&self.pe_w, Some(&self.pe_b));
        // 2D RoPE: [h * inv_freq, w * inv_freq] per patch, rotate-half over the head's two halves
        let hp = Tensor::arange(nh, (Kind::Int64, self.dev)).view([nh, 1]).expand([nh, nw], false).reshape([n, 1]).to_kind(Kind::Float);
        let wp = Tensor::arange(nw, (Kind::Int64, self.dev)).view([1, nw]).expand([nh, nw], false).reshape([n, 1]).to_kind(Kind::Float);
        let fr = Tensor::cat(&[hp * self.inv_freq.unsqueeze(0), wp * self.inv_freq.unsqueeze(0)], 1);
        let (cos_h, sin_h) = (fr.cos(), fr.sin());                           // [n, hd / 2] FP32
        let ws_halves = if self.dev.is_cuda() && vis_att_f32x() {
            unsafe { spark_vit_attn_ws_halves(1, n as i32, heads as i32, hd as i32) }
        } else { 0 };
        let use_f32x = ws_halves > 0;
        let (ws_opt, out_bf16_opt, cos_full_opt, sin_full_opt) = if use_f32x {
            let ws = Tensor::zeros([ws_halves], (Kind::Half, self.dev));
            let out_bf16 = Tensor::empty([n, self.dim], (Kind::BFloat16, self.dev));
            let cos_full = Tensor::cat(&[&cos_h, &cos_h], 1).contiguous();
            let sin_full = Tensor::cat(&[&sin_h, &sin_h], 1).contiguous();
            (Some(ws), Some(out_bf16), Some(cos_full), Some(sin_full))
        } else {
            (None, None, None, None)
        };
        let (cos, sin) = if use_f32x { (Tensor::new(), Tensor::new()) } else { (cos_h.unsqueeze(1), sin_h.unsqueeze(1)) };
        let rot = |t: &Tensor| {
            let tf = t.to_kind(Kind::Float);
            let (a, b) = (tf.narrow(2, 0, hd / 2), tf.narrow(2, hd / 2, hd / 2));
            Tensor::cat(&[&a * &cos - &b * &sin, &b * &cos + &a * &sin], 2).to_kind(t.kind())
        };
        let scale_f32 = (hd as f32).powf(-0.5);
        for b in &self.blocks {
            let qkv = Self::rms(&x, &b.n1).linear(&b.wqkv, Some(&b.bqkv));
            let attn_out = if use_f32x && qkv.kind() == Kind::BFloat16 {
                // Tensor-core FP32-accurate FlashAttention (shim/vit_attn.cu: direct BF16 QKV load + fused FP32 NeoX
                // 2D RoPE + hi/lo FP16 MMA + direct BF16 output, zero FP32 copies and zero n x n score materialization).
                let qkv_c = qkv.contiguous();
                let qkv_v = qkv_c.view([n, 3, heads, hd]);
                let ws_ptr = ws_opt.as_ref().unwrap().data_ptr();
                let out_bf16 = out_bf16_opt.as_ref().unwrap();
                let c_ptr = cos_full_opt.as_ref().unwrap().data_ptr() as *const f32;
                let s_ptr = sin_full_opt.as_ref().unwrap().data_ptr() as *const f32;
                let st = unsafe { rs_current_stream() };
                let xrs = qkv_v.stride()[0];
                let q_ptr = qkv_v.select(1, 0).data_ptr();
                let k_ptr = qkv_v.select(1, 1).data_ptr();
                let v_ptr = qkv_v.select(1, 2).data_ptr();
                let rc0 = unsafe { spark_vit_attn_split_bf16(q_ptr, xrs, c_ptr, s_ptr, 0, 0, n as i32, 1, n as i32, heads as i32, hd as i32, scale_f32, ws_ptr, st) };
                let rc1 = unsafe { spark_vit_attn_split_bf16(k_ptr, xrs, c_ptr, s_ptr, 1, 0, n as i32, 1, n as i32, heads as i32, hd as i32, 1.0, ws_ptr, st) };
                let rc2 = unsafe { spark_vit_attn_split_bf16(v_ptr, xrs, std::ptr::null(), std::ptr::null(), 2, 0, n as i32, 1, n as i32, heads as i32, hd as i32, 1.0, ws_ptr, st) };
                let rc3 = unsafe { spark_vit_attn_f32x_bf16(ws_ptr, out_bf16.data_ptr(), 1, n as i32, heads as i32, hd as i32, st) };
                assert_eq!((rc0, rc1, rc2, rc3), (0, 0, 0, 0), "ds41 vit_attn_f32x_bf16 failed");
                out_bf16.linear(&b.wo, Some(&b.bo))
            } else {
                let (q, k, v) = (qkv.narrow(1, 0, self.dim), qkv.narrow(1, self.dim, self.dim), qkv.narrow(1, 2 * self.dim, self.dim));
                let (q, k, v) = (rot(&q.view([n, heads, hd])), rot(&k.view([n, heads, hd])), v.reshape([n, heads, hd]));
                // [1, heads, n, hd]: the fused (memory-efficient / flash) kernels need 4-D inputs; the reference's 3-D call takes the
                // math path, which materializes heads x n x n scores (4.4 GB at the largest image)
                let sd = |t: &Tensor| t.transpose(0, 1).unsqueeze(0);
                let o = Tensor::scaled_dot_product_attention(&sd(&q), &sd(&k), &sd(&v), None::<Tensor>, 0.0, false, None::<f64>, false);
                o.squeeze_dim(0).transpose(0, 1).reshape([n, self.dim]).linear(&b.wo, Some(&b.bo))
            };
            x = x + attn_out;
            let gu = Self::rms(&x, &b.n2).linear::<Tensor>(&b.w1, None);
            let il = gu.size()[1] / 2;
            x = x + (gu.narrow(1, 0, il).silu() * gu.narrow(1, il, il)).linear::<Tensor>(&b.w2, None);
        }
        let x = Self::rms(&x, &self.norm);
        // aligner: zero-pad the grid to multiples of r, unfold r x r windows (feature c * r * r + ky * r + kx)
        let r = self.ratio;
        let (gh, gw) = ((nh + r - 1) / r, (nw + r - 1) / r);
        let pad = Tensor::zeros([gh * r, gw * r, self.dim], (x.kind(), self.dev));
        let _ = pad.narrow(0, 0, nh).narrow(1, 0, nw).copy_(&x.view([nh, nw, self.dim]));
        let u = pad.view([gh, r, gw, r, self.dim]).permute([0, 2, 4, 1, 3]).reshape([gh * gw, self.dim * r * r]);
        u.linear(&self.a_w1, Some(&self.a_b1)).gelu("none").linear(&self.a_w2, Some(&self.a_b2))
    }

    /// The rows of an image's whole span [gh * (gw + 1) + 2, dim_llm] BF16 from its canvas.
    pub fn span(&self, canvas: &Tensor) -> Tensor {
        let (px, nh, nw) = self.patches(canvas);
        let rows = self.encode(&px, nh, nw);
        let (gh, gw) = self.grid(nh * self.patch, nw * self.patch);
        // Assemble [IMAGE_START] + ([IMAGE] * gw + [IMAGE_NEW_LINE]) * gh + [IMAGE_END] purely on device:
        // avoids a post-encode pageable H2D index copy that would synchronously drain the async vision stream.
        Self::assemble_span(&rows, &self.delims, gh, gw)
    }

    fn assemble_span(rows: &Tensor, delims: &Tensor, gh: i64, gw: i64) -> Tensor {
        let dim = rows.size()[1];
        let nl = delims.narrow(0, 2, 1).unsqueeze(0).expand([gh, 1, dim], false);
        let grid = Tensor::cat(&[rows.view([gh, gw, dim]), nl], 1).reshape([gh * (gw + 1), dim]);
        Tensor::cat(&[delims.narrow(0, 0, 1), grid, delims.narrow(0, 1, 1)], 0)
    }

    /// mm_canvas::MmState's encoder: one span per segment (images: one segment, frame 0).
    pub fn encode_segments(&self, it: &MmItem, segs: &[usize]) -> Vec<Tensor> {
        segs.iter().map(|&si| self.span(&read_frames(it, &[it.segments[si].2], 1, self.dev))).collect()
    }
    /// Encode one canvas from raw RGB bytes [H * W * 3] (used when Vision is hosted on a non-zero rank).
    pub fn span_from_bytes(&self, h: i64, w: i64, bytes: &[u8]) -> Tensor {
        let canvas = Tensor::from_slice(bytes).view([1, h, w, 3]).to_device(self.dev);
        self.span(&canvas)
    }
}

/// `ds41-vision-probe <ckpt> <canvas.u8> <height> <width> <out>`: the span rows of one canvas with the serving code path,
/// raw little-endian FP32 in <out>.span.f32 (and the patches in <out>.pixels.f32), for the comparison with the official
/// vision.py (bench/ds41/vision_ref.py).
pub fn probe(args: &[String]) {
    let _g = crate::rtorch::no_grad_guard();
    let dev = Device::Cuda(0);
    let ckpt = std::path::Path::new(&args[2]);
    let ck = Checkpoint::open(ckpt, dev);
    let v = Vision::load(&ck, ckpt);
    let (h, w): (i64, i64) = (args[4].parse().unwrap(), args[5].parse().unwrap());
    let it = MmItem { path: args[3].clone().into(), frames: 1, height: h, width: w, segments: vec![(0, 0, 0)] };
    eprintln!("[ds41-vision-probe] span length {:?}", v.seg_len(&it));
    let canvas = read_frames(&it, &[0], 1, dev);
    let _ = v.span(&canvas);
    crate::rtorch::Cuda::synchronize(0);
    let t0 = std::time::Instant::now();
    let y = v.span(&canvas);
    crate::rtorch::Cuda::synchronize(0);
    eprintln!("[ds41-vision-probe] encode {:.1} ms -> {:?}", t0.elapsed().as_secs_f64() * 1e3, y.size());
    let dump = |t: &Tensor, suffix: &str| {
        let v = Vec::<f32>::try_from(t.to_kind(Kind::Float).to_device(Device::Cpu).reshape([-1])).unwrap();
        std::fs::write(format!("{}.{suffix}.f32", args[6]), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    };
    dump(&v.patches(&canvas).0, "pixels");
    dump(&y, "span");
}

#[cfg(test)]
mod vision_span_tests {
    use super::*;

    #[test]
    fn assemble_span_matches_index_select_order() {
        let (gh, gw, dim) = (3i64, 4i64, 8i64);
        let rows = Tensor::arange(gh * gw * dim, (Kind::Float, Device::Cpu)).view([gh * gw, dim]);
        let delims = Tensor::arange(3 * dim, (Kind::Float, Device::Cpu)).view([3, dim]) + 1000.0;
        let got = Vision::assemble_span(&rows, &delims, gh, gw);
        let l = gh * gw;
        let mut idx = Vec::with_capacity((gh * (gw + 1) + 2) as usize);
        idx.push(l);
        for y in 0..gh { idx.extend((0..gw).map(|x| y * gw + x)); idx.push(l + 2); }
        idx.push(l + 1);
        let want = Tensor::cat(&[rows, delims], 0).index_select(0, &Tensor::from_slice(&idx));
        assert_eq!(got.size(), want.size());
        assert_eq!(Vec::<f32>::try_from(got.reshape([-1])).unwrap(), Vec::<f32>::try_from(want.reshape([-1])).unwrap());
    }

    #[test]
    fn vit_attn_f32x_matches_fp32_sdpa() {
        let _g = crate::rtorch::no_grad_guard();
        let dev = Device::Cuda(0);
        let (n, heads, hd) = (257i64, 16i64, 64i64);
        let dim = heads * hd;
        let qkv = Tensor::randn([n, 3 * dim], (Kind::BFloat16, dev)) * 0.5;
        let fr = Tensor::randn([n, hd / 2], (Kind::Float, dev));
        let (cos_h, sin_h) = (fr.cos(), fr.sin());
        let cos_full = Tensor::cat(&[&cos_h, &cos_h], 1).contiguous();
        let sin_full = Tensor::cat(&[&sin_h, &sin_h], 1).contiguous();

        // Reference: FP32 RoPE + FP32 SDPA
        let (cos, sin) = (cos_h.unsqueeze(1), sin_h.unsqueeze(1));
        let rot_f = |t: &Tensor| {
            let tf = t.to_kind(Kind::Float);
            let (a, b) = (tf.narrow(2, 0, hd / 2), tf.narrow(2, hd / 2, hd / 2));
            Tensor::cat(&[&a * &cos - &b * &sin, &b * &cos + &a * &sin], 2)
        };
        let qf = rot_f(&qkv.narrow(1, 0, dim).view([n, heads, hd]));
        let kf = rot_f(&qkv.narrow(1, dim, dim).view([n, heads, hd]));
        let vf = qkv.narrow(1, 2 * dim, dim).reshape([n, heads, hd]).to_kind(Kind::Float);
        let sd = |t: &Tensor| t.transpose(0, 1).unsqueeze(0);
        let ref_f32 = Tensor::scaled_dot_product_attention(&sd(&qf), &sd(&kf), &sd(&vf), None::<Tensor>, 0.0, false, None::<f64>, false)
            .squeeze_dim(0).transpose(0, 1).reshape([n, dim]);

        // Reference BF16 SDPA (old vision.rs)
        let (qb, kb, vb) = (qf.to_kind(Kind::BFloat16), kf.to_kind(Kind::BFloat16), vf.to_kind(Kind::BFloat16));
        let ref_bf16 = Tensor::scaled_dot_product_attention(&sd(&qb), &sd(&kb), &sd(&vb), None::<Tensor>, 0.0, false, None::<f64>, false)
            .squeeze_dim(0).transpose(0, 1).reshape([n, dim]).to_kind(Kind::Float);

        // New: direct BF16 spark_vit_attn_split_bf16 + spark_vit_attn_f32x_bf16
        let nh_ws = unsafe { spark_vit_attn_ws_halves(1, n as i32, heads as i32, hd as i32) };
        let ws = Tensor::zeros([nh_ws], (Kind::Half, dev));
        let out_bf16 = Tensor::empty([n, dim], (Kind::BFloat16, dev));
        let qkv_c = qkv.contiguous();
        let qkv_v = qkv_c.view([n, 3, heads, hd]);
        let st = unsafe { rs_current_stream() };
        let xrs = qkv_v.stride()[0];
        let q_ptr = qkv_v.select(1, 0).data_ptr();
        let k_ptr = qkv_v.select(1, 1).data_ptr();
        let v_ptr = qkv_v.select(1, 2).data_ptr();
        let scale_f32 = (hd as f32).powf(-0.5);
        unsafe {
            assert_eq!(spark_vit_attn_split_bf16(q_ptr, xrs, cos_full.data_ptr() as *const f32, sin_full.data_ptr() as *const f32, 0, 0, n as i32, 1, n as i32, heads as i32, hd as i32, scale_f32, ws.data_ptr(), st), 0);
            assert_eq!(spark_vit_attn_split_bf16(k_ptr, xrs, cos_full.data_ptr() as *const f32, sin_full.data_ptr() as *const f32, 1, 0, n as i32, 1, n as i32, heads as i32, hd as i32, 1.0, ws.data_ptr(), st), 0);
            assert_eq!(spark_vit_attn_split_bf16(v_ptr, xrs, std::ptr::null(), std::ptr::null(), 2, 0, n as i32, 1, n as i32, heads as i32, hd as i32, 1.0, ws.data_ptr(), st), 0);
            assert_eq!(spark_vit_attn_f32x_bf16(ws.data_ptr(), out_bf16.data_ptr(), 1, n as i32, heads as i32, hd as i32, st), 0);
        }
        // Comparing against ref_f32.to_kind(Kind::BFloat16) checks exact BF16 output rounding from FP32 attention
        let ref_f32_rounded = ref_f32.to_kind(Kind::BFloat16).to_kind(Kind::Float);
        let out_f = out_bf16.to_kind(Kind::Float);
        let d_f32x = f64::try_from((&out_f - &ref_f32_rounded).abs().max()).unwrap();
        let l2_f32x = f64::try_from((&out_f - &ref_f32_rounded).pow_tensor_scalar(2).sum(Kind::Float).sqrt() / ref_f32_rounded.pow_tensor_scalar(2).sum(Kind::Float).sqrt()).unwrap();
        let l2_bf16 = f64::try_from((&ref_bf16 - &ref_f32).pow_tensor_scalar(2).sum(Kind::Float).sqrt() / ref_f32.pow_tensor_scalar(2).sum(Kind::Float).sqrt()).unwrap();
        eprintln!("single-layer f32x_bf16 vs fp32_sdpa(bf16-cast): relL2={l2_f32x:.3e} max_abs={d_f32x:.3e} (old bf16_sdpa relL2={l2_bf16:.3e})");
        assert!(l2_f32x < 1e-4, "f32x_bf16 error too large: {l2_f32x}");
    }
}
