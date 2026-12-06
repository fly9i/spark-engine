//! DFlash2 speculative drafter for Qwen4-35B-A3B (`RadixArk/Qwen4-35B-A3B-Dflash2`).
//! 5-layer causal sliding-window (2048) Qwen3 with dynamic grouped conv (G=128, GS=16, K=2) and candidate selector lattice (R=256, K=16).
use super::ffi;
use super::load::Checkpoint;
use super::model::{DenseLin, Model, Prec, D, TAP_LAYERS};
use std::path::Path;
use tch::{Device, Kind, Tensor};

pub const DF_LAYERS: usize = 5;
pub const DF_HQ: i64 = 16;
pub const DF_HK: i64 = 2;
pub const DF_HD: i64 = 128;
pub const DF_WIN: i64 = 2048;
pub const DF_SEL_K: i64 = 16;

fn emp(shape: &[i64], kind: Kind) -> Tensor { Tensor::empty(shape, (kind, Device::Cuda(0))) }

struct DfConv {
    base: Tensor, // [2, 2, 2048] BF16
    proj: DenseLin, // [512, 2048]
}

struct DfLayer {
    in_norm: Tensor,   // [2048] BF16 (plain w, NO +1)
    post_norm: Tensor, // [2048] BF16
    q_norm: Tensor,    // [128] BF16
    k_norm: Tensor,    // [128] BF16
    attn_conv: DfConv,
    mlp_conv: DfConv,
    q: DenseLin,
    k: DenseLin,
    v: DenseLin,
    o: DenseLin,
    gate: DenseLin,
    up: DenseLin,
    down: DenseLin,
}

pub struct DfState {
    pub ck: Vec<Tensor>, // 5 x [2048, 2, 128] BF16
    pub cv: Vec<Tensor>, // 5 x [2048, 2, 128] BF16
    pub meta: Tensor,    // [2] I32 on device: [ctx_len, ring_start]
}

impl DfState {
    pub fn new() -> Self {
        let dev = Device::Cuda(0);
        let mut ck = Vec::with_capacity(DF_LAYERS);
        let mut cv = Vec::with_capacity(DF_LAYERS);
        for _ in 0..DF_LAYERS {
            ck.push(Tensor::zeros([DF_WIN, DF_HK, DF_HD], (Kind::BFloat16, dev)));
            cv.push(Tensor::zeros([DF_WIN, DF_HK, DF_HD], (Kind::BFloat16, dev)));
        }
        DfState { ck, cv, meta: Tensor::zeros([2], (Kind::Int, dev)) }
    }

    pub fn reset(&self) {
        let _ = self.meta.shallow_clone().zero_();
    }

    pub fn copy_from(&self, other: &DfState) {
        for l in 0..DF_LAYERS {
            self.ck[l].shallow_clone().copy_(&other.ck[l]);
            self.cv[l].shallow_clone().copy_(&other.cv[l]);
        }
        self.meta.shallow_clone().copy_(&other.meta);
    }
}

pub struct DFlash {
    fc: DenseLin,          // [2048, 10240]
    hidden_norm: Tensor,   // [2048] BF16
    layers: Vec<DfLayer>,
    final_norm: Tensor,    // [2048] BF16
    sel_hidden: DenseLin,  // [256, 2048]
    sel_pred: Tensor,      // [248320, 256] BF16
    sel_succ: Tensor,      // [248320, 256] BF16
    draft_head: DenseLin,  // [248320, 2048] NVFP4 (full vocab, 286 MB)
    pub mask_id: i64,
    /// Draft block (anchor + mask slots): a round proposes at most `block_size - 1` tokens.
    pub block_size: usize,
}

impl DFlash {
    pub fn load(dir: &Path, target_dir: &Path) -> Self {
        let t0 = std::time::Instant::now();
        let dev = Device::Cuda(0);
        let ck = Checkpoint::open(dir, dev);
        let dcfg = &ck.cfg["dflash_config"];
        let mask_id = dcfg["mask_token_id"].as_i64().unwrap_or(248077);
        let block_size = dcfg["block_size"].as_u64().unwrap_or(8) as usize;
        // the drafter reads the taps of fixed target layers and the kernels hardcode its geometry: refuse another one
        let taps: Vec<usize> = dcfg["target_layer_ids"].as_array().expect("dflash_config.target_layer_ids").iter()
            .map(|v| v.as_u64().expect("target_layer_ids") as usize + 1).collect();
        assert_eq!(taps, TAP_LAYERS, "qwen4: DFlash2 target_layer_ids + 1 = {taps:?}, the engine taps {TAP_LAYERS:?}");
        for (cfg, key, want) in [(&ck.cfg, "num_hidden_layers", DF_LAYERS as i64), (&ck.cfg, "num_attention_heads", DF_HQ),
                                 (&ck.cfg, "num_key_value_heads", DF_HK), (&ck.cfg, "head_dim", DF_HD), (&ck.cfg, "hidden_size", D),
                                 (&ck.cfg, "sliding_window", DF_WIN), (dcfg, "conv_kernel_size", 2), (dcfg, "conv_group_size", 16),
                                 (dcfg, "selector_rank", 256), (dcfg, "selector_top_k", DF_SEL_K)] {
            assert_eq!(cfg[key].as_i64(), Some(want), "qwen4: DFlash2 config {key} = {}, the engine is built for {want}", cfg[key]);
        }
        assert!(block_size >= 2, "qwen4: DFlash2 block_size {block_size} < 2");
        let use_fp4 = std::env::var("QWEN4_DFLASH_FP4").as_deref() != Ok("0");
        let fp4 = if use_fp4 { Prec::Nvfp4 } else { Prec::Fp8 };

        let fc = DenseLin::from_bf16(ck.get("fc.weight"), Prec::Fp8, true);
        let hidden_norm = ck.get("hidden_norm.weight").to_kind(Kind::BFloat16).contiguous();
        let final_norm = ck.get("norm.weight").to_kind(Kind::BFloat16).contiguous();
        let sel_hidden = DenseLin::from_bf16(ck.get("candidate_selector.hidden_projection.weight"), Prec::Fp8, false);
        let sel_pred = ck.get("candidate_selector.predecessor_codebook").to_kind(Kind::BFloat16).contiguous();
        let sel_succ = ck.get("candidate_selector.successor_codebook").to_kind(Kind::BFloat16).contiguous();

        let mut layers = Vec::with_capacity(DF_LAYERS);
        for l in 0..DF_LAYERS {
            let p = format!("layers.{l}");
            let bf = |k: &str| ck.get(&format!("{p}.{k}")).to_kind(Kind::BFloat16).contiguous();
            let dl = |k: &str, prec: Prec, keep_bf: bool| DenseLin::from_bf16(ck.get(&format!("{p}.{k}")), prec, keep_bf);
            layers.push(DfLayer {
                in_norm: bf("input_layernorm.weight"),
                post_norm: bf("post_attention_layernorm.weight"),
                q_norm: bf("self_attn.q_norm.weight"),
                k_norm: bf("self_attn.k_norm.weight"),
                attn_conv: DfConv {
                    base: bf("attention_conv.base_kernel"),
                    proj: dl("attention_conv.kernel_projection.weight", Prec::Fp8, false),
                },
                mlp_conv: DfConv {
                    base: bf("mlp_conv.base_kernel"),
                    proj: dl("mlp_conv.kernel_projection.weight", Prec::Fp8, false),
                },
                q: dl("self_attn.q_proj.weight", fp4, false),
                k: dl("self_attn.k_proj.weight", Prec::Fp8, true), // keep BF16 for prompt absorb (>64 rows)
                v: dl("self_attn.v_proj.weight", Prec::Fp8, true),
                o: dl("self_attn.o_proj.weight", fp4, false),
                gate: dl("mlp.gate_proj.weight", fp4, false),
                up: dl("mlp.up_proj.weight", fp4, false),
                down: dl("mlp.down_proj.weight", fp4, false),
            });
        }

        // the target's lm_head as the draft head, NVFP4 (QWEN4_DFLASH_FP4=0: FP8): 286 MB; propose 2.14 vs. 3.19 ms per k = 3 round
        let tck = Checkpoint::open(target_dir, dev);
        let lm_w = tck.get("lm_head.weight").to_kind(Kind::BFloat16).contiguous();
        let draft_head = DenseLin::from_bf16(lm_w, fp4, false);
        drop(tck);

        tch::Cuda::synchronize(0);
        eprintln!("[qwen4] DFlash2 loaded from {} in {:.2}s (mask_id={mask_id}, block={block_size}, fp4={use_fp4})",
                  dir.display(), t0.elapsed().as_secs_f64());
        DFlash { fc, hidden_norm, layers, final_norm, sel_hidden, sel_pred, sel_succ, draft_head, mask_id, block_size }
    }

    /// Absorb `n` target tap rows (`taps`: `[5, n, 2048]` F32) at RoPE positions `[*pos0_dev .. *pos0_dev + n)`
    /// into `st`'s sliding-window context KV. CUDA-graph safe for a fixed `n`.
    pub fn absorb_dev(&self, st: &DfState, taps: &Tensor, pos0_dev: &Tensor, n: i64) {
        if n <= 0 { return; }
        // [5, n, 2048] -> [n, 5, 2048] -> [n, 10240]
        let cat = taps.transpose(0, 1).contiguous().view([n, 5 * D]);
        let h = self.fc.fwd(&cat);
        let ctx = emp(&[n, D], Kind::Float);
        ffi::df_rmsnorm(&h, None, &self.hidden_norm, &ctx, None, n, D);
        for (li, layer) in self.layers.iter().enumerate() {
            let kr = layer.k.fwd(&ctx);
            let kb = emp(&[n, DF_HK, DF_HD], Kind::BFloat16);
            ffi::df_head_norm_rope(&kr, &layer.k_norm, pos0_dev, &kb, n, DF_HK);
            let vb = layer.v.fwd(&ctx).to_kind(Kind::BFloat16).contiguous().view([n, DF_HK, DF_HD]);
            ffi::df_kv_append(&kb, &vb, &st.ck[li], &st.cv[li], &st.meta, n);
        }
        ffi::df_kv_advance(&st.meta, None, n);
    }

    /// Propose `k` draft tokens (1 <= k <= block_size - 1) given `anchor_dev [1]` I64 and `pos0_dev [1]` I32.
    /// `blk_ids` is a fixed `[k + 1]` I64 buffer pre-filled with `[0, mask_id, ..., mask_id]`; slot 0 is updated from `anchor_dev`.
    /// Returns `out_tokens [k]` I64 on device. CUDA-graph safe.
    pub fn propose_dev(
        &self,
        m: &Model,
        st: &DfState,
        blk_ids: &Tensor,
        anchor_dev: &Tensor,
        pos0_dev: &Tensor,
        k: usize,
    ) -> Tensor {
        assert!(k >= 1 && k < self.block_size, "qwen4: DFlash2 proposes 1..={} tokens, asked for {k}", self.block_size - 1);
        let n = (k + 1) as i64;
        blk_ids.narrow(0, 0, 1).copy_(anchor_dev);
        let mut x = m.embed.index_select(0, blk_ids).to_kind(Kind::Float).contiguous();
        let xn = emp(&[n, D], Kind::Float);
        let xc = emp(&[n, D], Kind::Float);
        let ao_c = emp(&[n, D], Kind::Float);
        let xn2 = emp(&[n, D], Kind::Float);
        let x_res = emp(&[n, D], Kind::Float);
        let xm = emp(&[n, D], Kind::Float);
        let mo_c = emp(&[n, D], Kind::Float);
        let q_bf = emp(&[n, DF_HQ, DF_HD], Kind::BFloat16);
        let k_bf = emp(&[n, DF_HK, DF_HD], Kind::BFloat16);
        let attn_out = emp(&[n, DF_HQ * DF_HD], Kind::Float);

        for (li, layer) in self.layers.iter().enumerate() {
            ffi::df_rmsnorm(&x, None, &layer.in_norm, &xn, None, n, D);
            let da = layer.attn_conv.proj.fwd(&xn);
            ffi::df_conv(&xn, &da, &layer.attn_conv.base, 0, &xc, n);

            let qr = layer.q.fwd(&xc);
            let kr = layer.k.fwd(&xc);
            let vb = layer.v.fwd(&xc).to_kind(Kind::BFloat16).contiguous().view([n, DF_HK, DF_HD]);
            ffi::df_head_norm_rope(&qr, &layer.q_norm, pos0_dev, &q_bf, n, DF_HQ);
            ffi::df_head_norm_rope(&kr, &layer.k_norm, pos0_dev, &k_bf, n, DF_HK);
            ffi::df_attn(&q_bf, &st.ck[li], &st.cv[li], &k_bf, &vb, &st.meta, &attn_out, n);
            let ao = layer.o.fwd(&attn_out);
            ffi::df_conv(&ao, &da, &layer.attn_conv.base, 1, &ao_c, n);

            ffi::df_rmsnorm(&ao_c, Some(&x), &layer.post_norm, &xn2, Some(&x_res), n, D);
            let dm = layer.mlp_conv.proj.fwd(&xn2);
            ffi::df_conv(&xn2, &dm, &layer.mlp_conv.base, 0, &xm, n);
            let gg = layer.gate.fwd(&xm);
            let uu = layer.up.fwd(&xm);
            let mh = emp(&[n, gg.size()[1]], Kind::Float);
            ffi::moe_silu_mul(&gg, &uu, &mh);
            let mo = layer.down.fwd(&mh);
            ffi::df_conv(&mo, &dm, &layer.mlp_conv.base, 1, &mo_c, n);
            x = &x_res + &mo_c;
        }

        let k_i64 = k as i64;
        let h_slots = emp(&[k_i64, D], Kind::Float);
        ffi::df_rmsnorm(&x.narrow(0, 1, k_i64), None, &self.final_norm, &h_slots, None, k_i64, D);
        let logits = self.draft_head.fwd(&h_slots);
        let vocab = logits.size()[1];
        let chunks = (vocab + 2047) / 2048;
        let part_val = emp(&[k_i64, chunks, DF_SEL_K], Kind::Float);
        let part_id = emp(&[k_i64, chunks, DF_SEL_K], Kind::Int);
        let unary = emp(&[k_i64, DF_SEL_K], Kind::Float);
        let ids = emp(&[k_i64, DF_SEL_K], Kind::Int64);
        ffi::df_topk16(&logits, k_i64, vocab, &part_val, &part_id, &unary, &ids);
        let gate = self.sel_hidden.fwd(&h_slots);
        let out_tokens = emp(&[k_i64], Kind::Int64);
        ffi::df_selector(&unary, &ids, &gate, &self.sel_pred, &self.sel_succ, anchor_dev, &out_tokens, k_i64);
        out_tokens
    }
}
