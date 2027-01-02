//! Qwen4-35B-A3B. Validate the checkpoint before CUDA or any weight mappings.
//! The FP8 checkpoint can also contain trellis overrides on individual layers.
//! Per-tensor selection lives in model.rs. CUDA sizes follow shim/qwen_dims.cuh.
use serde_json::Value;
use std::path::Path;
use std::sync::OnceLock;

#[derive(Clone, Debug)]
pub struct QwenCfg {
    pub model_type: String,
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

/// Qwen4 dimensions shared by the Rust and CUDA implementations.
pub const HC_STREAMS: i64 = 4;
pub const GDN_QK_HEADS: i64 = 16;
pub const GDN_HEAD: i64 = 128;
pub const GDN_CONV: i64 = 4;
pub const QSA_KV_HEADS: i64 = 2;
pub const QSA_HEAD: i64 = 256;
/// PLE conv window: the 9 previous rows (kernel 4, dilation 3)
pub const PLE_WIN: i64 = 9;

impl QwenCfg {
    /// GDN conv channels q | k | v
    pub fn gdn_conv_dim(&self) -> i64 { (2 * GDN_QK_HEADS + self.gdn_v_heads) * GDN_HEAD }
    /// GDN output / z width
    pub fn gdn_out(&self) -> i64 { self.gdn_v_heads * GDN_HEAD }
    /// GDN a | b width
    pub fn gdn_ab(&self) -> i64 { 2 * self.gdn_v_heads }
    /// QSA attention output width
    pub fn qsa_out(&self) -> i64 { self.qsa_heads * QSA_HEAD }

    pub fn from_json(cfg: &Value) -> Result<Self, String> {
        let model_type = cfg["model_type"].as_str().unwrap_or("").to_string();
        if model_type != "qwen4_moe" {
            return Err(format!("unsupported model_type {model_type:?}, expected qwen4_moe"));
        }
        let t = &cfg["text_config"];
        if let Some(kind) = t.get("model_type") {
            if kind != "qwen4_moe_text" {
                return Err(format!("unsupported text_config.model_type {kind}"));
            }
        }
        let q = &cfg["quantization_config"];
        if q["quant_method"] != "fp8" || q["activation_scheme"] != "dynamic"
            || q["weight_block_size"] != serde_json::json!([128, 128]) {
            return Err("Qwen4 requires FP8 with dynamic scaling and 128 x 128 weight blocks".into());
        }
        let int = |k: &str| t[k].as_i64().ok_or_else(|| format!("text_config.{k} missing"));
        let flt = |k: &str| t[k].as_f64().ok_or_else(|| format!("text_config.{k} missing"));
        let want = |k: &str, v: i64| -> Result<(), String> {
            let got = int(k)?;
            if got == v { Ok(()) } else { Err(format!("text_config.{k} = {got}: the kernels support {v} only")) }
        };
        // Keep the single compiled layout and the routed expert geometry in sync.
        want("hidden_size", 2048)?;
        want("num_hidden_layers", 40)?;
        want("vocab_size", 248320)?;
        want("eos_token_id", 248044)?;
        want("shared_expert_intermediate_size", 512)?;
        want("hc_lowrank", 256)?;
        want("linear_num_value_heads", 32)?;
        want("num_attention_heads", 16)?;
        want("num_experts", 256)?;
        want("num_experts_per_tok", 8)?;
        want("moe_intermediate_size", 512)?;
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
        let layer_types = t["layer_types"].as_array().ok_or("text_config.layer_types missing")?;
        let layers = int("num_hidden_layers")? as usize;
        if layer_types.len() != layers { return Err(format!("{} layer_types for {layers} layers", layer_types.len())); }
        let mut gdn_layer = Vec::with_capacity(layers);
        for (i, kind) in layer_types.iter().enumerate() {
            let gdn = (i + 1) % 4 != 0;
            let expected = if gdn { "linear_attention" } else { "full_attention" };
            if kind != expected { return Err(format!("layer_types[{i}] = {kind}, expected {expected}")); }
            gdn_layer.push(gdn);
        }
        let (hidden, hc_rank) = (int("hidden_size")?, int("hc_lowrank")?);
        let ple_embed = int("ple_embed_dim")?;
        let ple_heads = (int("ngram_size")? - 1) * int("heads_per_ngram")?;
        if ple_embed != hidden || ple_embed % ple_heads != 0 { return Err(format!("ple_embed_dim {ple_embed} (hidden {hidden}, {ple_heads} heads)")); }
        if t["ple_layer_ids"] != serde_json::json!([2]) {
            return Err("expected 1-based ple_layer_ids [2]".into());
        }
        let ple_layers = vec![1];
        let vision_out = cfg.get("vision_config").and_then(|v| v["out_hidden_size"].as_i64());
        if let Some(o) = vision_out { if o != hidden { return Err(format!("vision_config.out_hidden_size {o} != hidden_size {hidden}")); } }
        Ok(QwenCfg {
            model_type,
            hidden, hc_rank, layers, gdn_layer, gdn_v_heads: int("linear_num_value_heads")?, qsa_heads: int("num_attention_heads")?,
            experts: int("num_experts")?, topk: int("num_experts_per_tok")?, moe_inter: int("moe_intermediate_size")?,
            shared_inter: int("shared_expert_intermediate_size")?, ple_layers, ple_heads, ple_heads_per_ngram: int("heads_per_ngram")?,
            ple_head_dim: ple_embed / ple_heads, vocab: int("vocab_size")?, eos: int("eos_token_id")?,
            native_ctx: int("max_position_embeddings")?, vision_out,
        })
    }
}

struct CheckpointConfig {
    dir: std::path::PathBuf,
    raw: Value,
    model: QwenCfg,
}

static CFG: OnceLock<CheckpointConfig> = OnceLock::new();

// Enforce the same policy in the preflight (before stopping another model)
// and in the native server. Offline precision probes run in a separate process.
const SERVING_VALUES: &[(&str, &[&str])] = &[
    ("QWEN_BF16_TERMS", &["3"]),
    ("QWEN_BF16_LO8", &["0"]),
    ("QWEN_FP8_ACT", &["a16"]),
    ("QWEN_Q8_DENSE", &["0"]),
    ("QWEN4_HEAD", &["coarse", "exact"]),
    ("QWEN_KV", &["f16", "bf16", "f32"]),
    ("QWEN_KV_FAKE", &[]),
    ("QWEN4_FP8_MOE_COMBINE", &["0"]),
    ("QWEN_VIS_TERMS", &["3"]),
    ("QWEN_VIS_ATT", &["f32x", "f32"]),
    ("QWEN4_EXL3_PF16", &["0"]),
];

pub fn check_serving_precision() -> Result<(), String> {
    for &(key, values) in SERVING_VALUES {
        if let Some(v) = std::env::var_os(key) {
            if !values.iter().any(|&s| v == s) {
                return Err(format!("unsupported {key} setting for Qwen4 serving"));
            }
        }
    }
    if let Some(v) = std::env::var_os("QWEN4_ATTN_TERMS") {
        let half = std::env::var("QWEN_KV").map_or(true, |kv| kv == "f16");
        if !(v == "scalar" || v == "33" || (half && v == "22")) {
            return Err("unsupported QWEN4_ATTN_TERMS setting for Qwen4 serving".into());
        }
    }
    Ok(())
}

/// One process owns one checkpoint. Probes and the loader use the same validated bytes.
pub fn init(dir: &Path) -> Result<(), String> {
    if std::env::var_os("QWEN_HC_V1").is_some() {
        return Err("QWEN_HC_V1 is incompatible with Qwen4".into());
    }
    let p = dir.join("config.json");
    let read = || {
        let raw = crate::rtorch::layout::json(&std::fs::read(&p)?)?;
        Ok::<_, std::io::Error>(raw)
    };
    let raw = read().map_err(|e| format!("{}: {e}", p.display()))?;
    let model = QwenCfg::from_json(&raw)?;
    CFG.set(CheckpointConfig { dir: dir.to_owned(), raw, model })
        .map_err(|_| "model already initialized".to_owned())
}

pub fn raw(dir: &Path) -> &'static Value {
    let c = CFG.get().expect("Qwen4 config not loaded");
    assert_eq!(dir, c.dir, "cannot use one model's config with another checkpoint");
    &c.raw
}

#[inline]
pub fn get() -> &'static QwenCfg {
    &CFG.get().expect("Qwen4 config not loaded").model
}

#[inline]
pub fn d() -> i64 { get().hidden }

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fixture() -> Value {
        let kinds = ["linear_attention", "linear_attention", "linear_attention", "full_attention"].repeat(10);
        json!({
            "model_type": "qwen4_moe",
            "quantization_config": {
                "quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]
            },
            "vision_config": {"out_hidden_size": 2048},
            "text_config": {
                "model_type": "qwen4_moe_text", "hidden_size": 2048, "hc_count": 4, "hc_lowrank": 256,
                "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
                "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "num_key_value_heads": 2,
                "num_attention_heads": 16, "head_dim": 256, "indexer_n_heads": 4, "indexer_head_dim": 128,
                "indexer_kv_heads": 1, "indexer_budget": 2048, "indexer_compress_ratio": 4,
                "ngram_size": 3, "heads_per_ngram": 8, "ple_conv_kernel_size": 4, "ple_embed_dim": 2048,
                "ple_layer_ids": [2], "full_attention_interval": 4, "partial_rotary_factor": 0.25, "rope_theta": 1e7,
                "layer_types": kinds,
                "num_hidden_layers": 40, "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512, "vocab_size": 248320, "eos_token_id": 248044,
                "max_position_embeddings": 1048576
            }
        })
    }

    #[test]
    fn accepts_qwen4_and_per_layer_overrides() {
        let mut v = fixture();
        let c = QwenCfg::from_json(&v).unwrap();
        assert_eq!((c.gdn_conv_dim(), c.gdn_out(), c.qsa_out(), c.ple_head_dim), (8192, 4096, 4096, 128));
        v["spark_experts"] = json!("X6");
        assert_eq!(QwenCfg::from_json(&v).unwrap().topk, 8);
    }

    #[test]
    fn rejects_unsupported_architecture_before_reading_weights() {
        for (path, value) in [
            ("/model_type", json!("qwen4_exp")),
            ("/text_config/model_type", json!("unknown")),
            ("/text_config/ple_layer_ids", json!([0, 2])),
            ("/text_config/ple_layer_ids", json!([-9223372036854775808i64])),
            ("/text_config/layer_types/3", json!("linear_attention")),
            ("/text_config/vocab_size", json!(0)),
            ("/text_config/num_hidden_layers", json!(-1)),
            ("/text_config/hidden_size", json!(2560)),
            ("/text_config/hc_lowrank", json!(320)),
            ("/text_config/linear_num_value_heads", json!(48)),
            ("/text_config/num_attention_heads", json!(24)),
            ("/text_config/num_experts", json!(512)),
            ("/text_config/num_experts_per_tok", json!(10)),
            ("/text_config/moe_intermediate_size", json!(640)),
            ("/vision_config/out_hidden_size", json!(2560)),
            ("/quantization_config/quant_method", json!("exl3")),
            ("/quantization_config/weight_block_size", json!([128, null, 128])),
            ("/quantization_config/activation_scheme", json!("fixed")),
        ] {
            let mut v = fixture();
            *v.pointer_mut(path).unwrap() = value;
            assert!(QwenCfg::from_json(&v).is_err(), "unexpectedly accepted {path}");
        }
    }
}
