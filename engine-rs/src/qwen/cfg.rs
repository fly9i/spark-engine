//! Model configuration of the Qwen engine, from the checkpoint's config.json. Qwen3.8-Flash-Next (`qwen4_exp`) and
//! Qwen4-35B-A3B (`qwen4_moe`) are one architecture at two sizes (transformers' qwen4_moe inherits everything from
//! qwen4_exp), so the forward in model.rs is shared and takes its sizes from here.
//!
//! Three things are decided at load:
//! - `arch`: which instantiation of the CUDA kernels runs (shim/qwen_dims.cuh, `qwen_set_variant`). The kernels keep their
//!   sizes as compile-time constants, so a config must match one instantiation exactly (`KERNEL_DIMS`); anything else is
//!   rejected here with the mismatching field, not by a shape assertion deep in the forward.
//! - `linear`: the format of the projections (GDN / QSA / shared expert / lm_head / MTP fc): EXL3 trellis (Qwen3.8) or plain
//!   BF16 (Qwen4's FP8 checkpoint keeps every non-expert weight in BF16) -> model::Linear.
//! - `experts`: the routed experts' format: EXL3 (moe_exl3.cuh) or FP8 with 128 x 128 F32 block scales -> model::Experts.
//!
//! The config is process-wide (one model per engine process): `load` sets it once, `get` reads it.
use serde_json::Value;
use std::path::Path;
use std::sync::OnceLock;

/// Kernel instantiation (the `VARIANT` of shim/qwen_dims.cuh).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch { Qwen38 = 0, Qwen4 = 1 }

/// Projection weight format (model::Linear).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearFormat { Exl3, Bf16 }

/// Routed-expert weight format (model::Experts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertFormat { Exl3, Fp8B128 }

/// Sizes the CUDA kernels are compiled for, per instantiation (mirror of shim/qwen_dims.cuh).
struct KernelDims { arch: Arch, hidden: i64, hc_rank: i64, gdn_v_heads: i64, qsa_heads: i64, experts: i64, topk: i64, ple_head_dim: i64 }
const KERNEL_DIMS: [KernelDims; 2] = [
    KernelDims { arch: Arch::Qwen38, hidden: 2560, hc_rank: 320, gdn_v_heads: 48, qsa_heads: 24, experts: 512, topk: 10, ple_head_dim: 160 },
    KernelDims { arch: Arch::Qwen4, hidden: 2048, hc_rank: 256, gdn_v_heads: 32, qsa_heads: 16, experts: 256, topk: 8, ple_head_dim: 128 },
];

#[derive(Clone, Debug)]
pub struct QwenCfg {
    pub model_type: String,
    pub arch: Arch,
    pub linear: LinearFormat,
    pub experts_fmt: ExpertFormat,
    /// hidden size (one HC stream)
    pub hidden: i64,
    /// HC mix low rank
    pub hc_rank: i64,
    pub layers: usize,
    /// per layer: true = GDN (linear_attention), false = QSA (full_attention)
    pub gdn_layer: Vec<bool>,
    pub gdn_v_heads: i64,
    pub qsa_heads: i64,
    pub experts: i64,
    pub topk: i64,
    pub moe_inter: i64,
    pub shared_inter: i64,
    /// 0-based indices of the layers with a PLE block (config ple_layer_ids are 1-based)
    pub ple_layers: Vec<i64>,
    /// PLE n-gram heads (orders 2..ngram_size, heads_per_ngram each) and their width
    pub ple_heads: i64,
    pub ple_heads_per_ngram: i64,
    pub ple_head_dim: i64,
    pub vocab: i64,
    pub eos: i64,
    /// max_position_embeddings: the native context (YaRN above it)
    pub native_ctx: i64,
    /// vision tower output width (None: no vision_config)
    pub vision_out: Option<i64>,
}

/// Sizes both models share; the kernels keep them as plain constants.
pub const HC_STREAMS: i64 = 4;
pub const GDN_QK_HEADS: i64 = 16;
pub const GDN_HEAD: i64 = 128;
pub const GDN_CONV: i64 = 4;
pub const QSA_KV_HEADS: i64 = 2;
pub const QSA_HEAD: i64 = 256;
/// PLE conv window: the 9 previous rows (kernel 4, dilation 3)
pub const PLE_WIN: i64 = 9;

impl QwenCfg {
    /// GDN conv channels q | k | v (Qwen3.8 10240)
    pub fn gdn_conv_dim(&self) -> i64 { (2 * GDN_QK_HEADS + self.gdn_v_heads) * GDN_HEAD }
    /// GDN output / z width (Qwen3.8 6144)
    pub fn gdn_out(&self) -> i64 { self.gdn_v_heads * GDN_HEAD }
    /// GDN a | b width (Qwen3.8 96)
    pub fn gdn_ab(&self) -> i64 { 2 * self.gdn_v_heads }
    /// QSA attention output width (Qwen3.8 6144)
    pub fn qsa_out(&self) -> i64 { self.qsa_heads * QSA_HEAD }

    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let p = dir.join("config.json");
        let f = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        let v: Value = serde_json::from_slice(&f).map_err(|e| format!("{}: {e}", p.display()))?;
        Self::from_json(&v)
    }

    pub fn from_json(cfg: &Value) -> Result<Self, String> {
        let model_type = cfg["model_type"].as_str().unwrap_or("").to_string();
        if !matches!(model_type.as_str(), "qwen4_exp" | "qwen4_moe") {
            return Err(format!("model_type {model_type:?}: the Qwen engine takes qwen4_exp (Qwen3.8-Flash-Next) or qwen4_moe (Qwen4)"));
        }
        let t = &cfg["text_config"];
        let int = |k: &str| t[k].as_i64().ok_or_else(|| format!("text_config.{k} missing"));
        let flt = |k: &str| t[k].as_f64().ok_or_else(|| format!("text_config.{k} missing"));
        let want = |k: &str, v: i64| -> Result<(), String> {
            let got = int(k)?;
            if got == v { Ok(()) } else { Err(format!("text_config.{k} = {got}: the kernels support {v} only")) }
        };
        // fixed by the kernels for both models
        want("hc_count", HC_STREAMS)?;
        want("linear_num_key_heads", GDN_QK_HEADS)?;
        want("linear_key_head_dim", GDN_HEAD)?;
        want("linear_value_head_dim", GDN_HEAD)?;
        want("linear_conv_kernel_dim", GDN_CONV)?;
        want("num_key_value_heads", QSA_KV_HEADS)?;
        want("head_dim", QSA_HEAD)?;
        want("indexer_n_heads", 4)?;
        want("indexer_head_dim", 128)?;
        want("indexer_kv_heads", 1)?;
        want("indexer_budget", 2048)?;
        want("indexer_compress_ratio", 4)?;
        want("ngram_size", 3)?;
        want("heads_per_ngram", 8)?;
        want("ple_conv_kernel_size", 4)?;
        want("full_attention_interval", 4)?;
        if (flt("partial_rotary_factor")? - 0.25).abs() > 1e-9 { return Err("text_config.partial_rotary_factor: the kernels rotate 64 of 256 dims only".into()); }
        let theta = t["rope_parameters"]["rope_theta"].as_f64().or_else(|| t["rope_theta"].as_f64()).unwrap_or(0.0);
        if theta != 1e7 { return Err(format!("rope_theta {theta}: the kernels use 1e7")); }
        let layer_types: Vec<String> = t["layer_types"].as_array().ok_or("text_config.layer_types missing")?
            .iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
        let layers = int("num_hidden_layers")? as usize;
        if layer_types.len() != layers { return Err(format!("{} layer_types for {layers} layers", layer_types.len())); }
        let gdn_layer: Vec<bool> = layer_types.iter().map(|s| match s.as_str() {
            "linear_attention" => Ok(true), "full_attention" => Ok(false), o => Err(format!("layer type {o:?}")) }).collect::<Result<_, _>>()?;
        let (hidden, hc_rank) = (int("hidden_size")?, int("hc_lowrank")?);
        let ple_embed = int("ple_embed_dim")?;
        let ple_heads = (int("ngram_size")? - 1) * int("heads_per_ngram")?;
        if ple_embed != hidden || ple_embed % ple_heads != 0 { return Err(format!("ple_embed_dim {ple_embed} (hidden {hidden}, {ple_heads} heads)")); }
        let ple_layers: Vec<i64> = t["ple_layer_ids"].as_array().ok_or("text_config.ple_layer_ids missing")?
            .iter().map(|v| v.as_i64().map(|i| i - 1).ok_or("ple_layer_ids")).collect::<Result<_, _>>()?;
        let vision_out = cfg.get("vision_config").and_then(|v| v["out_hidden_size"].as_i64());
        if let Some(o) = vision_out { if o != hidden { return Err(format!("vision_config.out_hidden_size {o} != hidden_size {hidden}")); } }
        let mut c = QwenCfg {
            model_type, arch: Arch::Qwen38, linear: LinearFormat::Exl3, experts_fmt: ExpertFormat::Exl3,
            hidden, hc_rank, layers, gdn_layer, gdn_v_heads: int("linear_num_value_heads")?, qsa_heads: int("num_attention_heads")?,
            experts: int("num_experts")?, topk: int("num_experts_per_tok")?, moe_inter: int("moe_intermediate_size")?,
            shared_inter: int("shared_expert_intermediate_size")?, ple_layers, ple_heads, ple_heads_per_ngram: int("heads_per_ngram")?,
            ple_head_dim: ple_embed / ple_heads, vocab: int("vocab_size")?, eos: int("eos_token_id")?,
            native_ctx: int("max_position_embeddings")?, vision_out,
        };
        c.arch = c.kernel_arch()?;
        (c.linear, c.experts_fmt) = Self::formats(cfg)?;
        Ok(c)
    }

    /// The kernel instantiation whose sizes this config has.
    fn kernel_arch(&self) -> Result<Arch, String> {
        let have = [self.hidden, self.hc_rank, self.gdn_v_heads, self.qsa_heads, self.experts, self.topk, self.ple_head_dim];
        for k in &KERNEL_DIMS {
            if have == [k.hidden, k.hc_rank, k.gdn_v_heads, k.qsa_heads, k.experts, k.topk, k.ple_head_dim] { return Ok(k.arch); }
        }
        Err(format!("{}: no kernel instantiation for hidden {} / hc_lowrank {} / linear_num_value_heads {} / num_attention_heads {} / \
                     num_experts {} top-{} / PLE head width {} (shim/qwen_dims.cuh has Qwen3.8 2560/320/48/24/512/10/160 and \
                     Qwen4 2048/256/32/16/256/8/128)", self.model_type, self.hidden, self.hc_rank, self.gdn_v_heads, self.qsa_heads,
                    self.experts, self.topk, self.ple_head_dim))
    }

    /// (projection format, routed-expert format) from quantization_config.
    fn formats(cfg: &Value) -> Result<(LinearFormat, ExpertFormat), String> {
        let q = &cfg["quantization_config"];
        match q["quant_method"].as_str() {
            Some("exl3") => Ok((LinearFormat::Exl3, ExpertFormat::Exl3)),
            Some("fp8") => {
                let blk: Vec<i64> = q["weight_block_size"].as_array().map(|a| a.iter().filter_map(|v| v.as_i64()).collect()).unwrap_or_default();
                if blk != [128, 128] || q["activation_scheme"].as_str() != Some("dynamic") {
                    return Err(format!("fp8 quantization with weight_block_size {blk:?} / activation_scheme {}: only 128 x 128 blocks, dynamic",
                                       q["activation_scheme"]));
                }
                // the official FP8 checkpoint: routed experts (and the n-gram table) FP8, every other weight BF16
                Ok((LinearFormat::Bf16, ExpertFormat::Fp8B128))
            }
            Some(m) => Err(format!("quant_method {m:?}: the Qwen engine takes exl3 or fp8 (128 x 128 blocks)")),
            None => Err("unquantized checkpoint: no BF16 routed-expert backend (use the FP8 checkpoint)".into()),
        }
    }

    /// Parts of this config's forward that have no implementation yet (empty: the model runs). Qwen4's BF16 projections,
    /// FP8 experts and FP8 n-gram table run (M2b), its official BF16 vision tower too (M6, vision.rs).
    pub fn unimplemented(&self, vision: bool) -> Vec<&'static str> {
        let mut v = vec![];
        if vision && self.vision_out.is_none() { v.push("vision tower (config.json has no vision_config)"); }
        v
    }
}

static CFG: OnceLock<QwenCfg> = OnceLock::new();

/// Read and validate the config of the checkpoint in `dir`, make it the process's model config and select the kernels'
/// instantiation. Panics with the reason on an unsupported config (a second, different model in the same process too).
pub fn load(dir: &Path) -> &'static QwenCfg {
    let c = QwenCfg::from_dir(dir).unwrap_or_else(|e| panic!("[qwen] {}: {e}", dir.display()));
    let got = CFG.get_or_init(|| c.clone());
    assert!(got.model_type == c.model_type && got.arch == c.arch && got.hidden == c.hidden && got.layers == c.layers,
            "[qwen] one model per process: {} loaded, {} requested", got.model_type, c.model_type);
    super::ffi::set_variant(got.arch as i32);
    got
}

/// The loaded model's config (after `load`).
pub fn get() -> &'static QwenCfg { CFG.get().expect("[qwen] model config not loaded (qwen::cfg::load)") }

/// Hidden size of the loaded model.
#[inline] pub fn d() -> i64 { get().hidden }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn qwen38_and_qwen4_configs() {
        for (dir, arch, lin) in [("models/Qwen3.8-Flash-Next-exl3", Arch::Qwen38, LinearFormat::Exl3),
                                 ("models/Qwen4-35B-A3B-FP8", Arch::Qwen4, LinearFormat::Bf16)] {
            if !Path::new(dir).exists() { continue; }
            let c = QwenCfg::from_dir(Path::new(dir)).unwrap();
            assert_eq!((c.arch, c.linear), (arch, lin));
        }
    }
}
