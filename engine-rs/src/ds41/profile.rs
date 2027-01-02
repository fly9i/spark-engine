//! Built-in TP2 / TP3 serving topology profiles for DeepSeek-V4.1-Flash-1214.
//!
//! Single source of truth for topology-bound serving defaults (`world == 2` vs `world == 3`),
//! applied at the very start of `ds41::serve::serve` before `tp::init_from_env()`, CUDA context
//! initialization, or any `OnceLock` / C++ `static const` evaluation. Launch scripts and `.env`
//! files only supply topology (`SPARK_TP_WORLD`), cluster endpoints, paths, and operational
//! toggles rather than duplicating dozens of per-topology tuning knobs.

pub(super) mod stage;

/// Defaults shared by both TP2 and TP3 production serving.
pub const SHARED_SERVE_DEFAULTS: &[(&str, &str)] = &[
    // Transport & memory hygiene (SPARK_* primary; legacy GLM53_* still respected if set)
    ("SPARK_TP_NCCL", "0"),
    ("SPARK_RDMA_ARN_INIT", "1"),
    ("SPARK_RDMA_AR", "1"),
    ("SPARK_RDMA_ARN_ROWS_PIPE", "12"),
    ("SPARK_RDMA_ARN_WAIT_SPLIT", "1"),
    ("SPARK_COMM_STREAM_PRIO", "1"),
    ("SPARK_GRAPH_SHARED_WS", "1"),
    ("SPARK_RELEASE_FILE_CACHE", "1"),
    ("SPARK_HOST_TRIM", "1"),
    // Historical service recipe. Some prefill paths change floating-point arithmetic.
    ("DS41_MOE_OUT_MB", "2048"),
    ("DS41_MTP", "1"),
    ("DS41_SPEC", "1"),
    ("DS41_BATCH_INVARIANT", "1"),
    ("DS41_PCACHE", "1"),
    ("DS41_VISION", "1"),
    ("DS41_WOA_DIRECT_Q8", "1"),
    ("DS41_SPEC_CALIB", "1.04,0.11;1.10,0.11"),
    ("DS41_SPEC_COST_ONLINE", "0"),
    ("DS41_CHAIN2_CONF_BIAS", "1.0,1.0,0.0"),
    ("DS41_MEM_KEEP_PREFILL", "1"),
    ("DS41_MOE_PAIR_BF16", "1"),
    ("DS41_PF_WOA_MX", "1"),
    ("DS41_PF_HC_FUSE", "1"),
    ("DS41_PF_ATTN_HWDQ", "1"),
    ("DS41_PF_SH_Q8", "1"),
    ("DS41_MOE_SWIZZLE", "8"),
];

/// TP3-bound serving defaults (3x DGX Spark GB10, 100% RAM-resident experts).
pub const TP3_SERVE_DEFAULTS: &[(&str, &str)] = &[
    ("DS41_KV_TOKENS", "2000000"),
    ("DS41_MEM_MARGIN_GB", "7.0"),
    ("DS41_ENGRAM_DIST_CACHE", "1"),
    ("DS41_ENGRAM_FREE_FLOOR_GB", "7.2"),
    ("DS41_SERVE_STORES", "8"),
    ("DS41_SPEC_MAX_BATCH", "8"),
    ("DS41_INV_ROWS", "64"),
    ("DS41_SPEC_ROW_STEP_MS", "12"),
    ("DS41_SPEC_TREE", "0"),
    ("DS41_SPEC_COST", "28.0,1.0,2.8"),
    ("DS41_SPEC_PHYS", "depth:25.0,3.6,2.75,3.65,3.15,0.78,2.8"),
    ("DS41_CHAIN2_MIN_P", "0.82"),
    ("DS41_CHAIN2_MAX_D", "10"),
    ("DS41_CHAIN2_MAX_BATCH", "4"),
    ("DS41_ENGRAM_EARLY", "1"),
    ("DS41_CED_SUB", "8192"),
    ("DS41_CED_GROUP", "2"),
    ("DS41_VISION_RANK", "2"),
];

/// TP2-bound serving defaults (2x DGX Spark GB10, S2 lossless cold-expert NVMe cache).
pub const TP2_SERVE_DEFAULTS: &[(&str, &str)] = &[
    ("DS41_EXPERT_CACHE", "1"),
    ("DS41_EXPERT_CACHE_S2", "1"),
    ("DS41_EXPERT_IO_URING", "1"),
    ("DS41_EXPERT_COACT", "0"),
    ("DS41_EXPERT_PREFETCH", "1"),
    ("DS41_EXPERT_PREFETCH_K1", "3"),
    ("DS41_EXPERT_PREFETCH_KV", "4"),
    ("DS41_EXPERT_PREFETCH_S1", "1"),
    ("DS41_EXPERT_PREFETCH_S2", "0"),
    ("DS41_EXPERT_PREFETCH_L2", "0"),
    ("DS41_EXPERT_PREFETCH_L2_IDLE", "0"),
    ("DS41_EXPERT_PREFETCH_L0", "1"),
    ("DS41_EXPERT_SCAN_RESIST", "1"),
    ("DS41_EXPERT_PREFETCH_MIN_W", "0.12"),
    ("DS41_EXPERT_PREFETCH_RANK_CAP", "4"),
    ("DS41_EXPERT_PIECE_KB", "1024"),
    ("DS41_EXPERT_SPLIT_PREFILL", "1"),
    ("DS41_EXPERT_SPLIT_VERIFY", "1"),
    ("DS41_CACHE_MID_GRAPH", "0"),
    ("DS41_EXPERT_IO_THREADS", "16"),
    ("DS41_EXPERT_CACHE_HEADROOM_GB", "8.0"),
    ("DS41_KV_TOKENS", "1100000"),
    ("DS41_SERVE_STORES", "4"),
    ("DS41_SPEC_TREE", "1"),
    ("DS41_SPEC_COST", "41.5,2.0,5.3"),
    ("DS41_SPEC_PHYS", "33.86,5.84,58.28,2.00,3.5"),
    ("DS41_CHAIN2_MIN_P", "0.78"),
    ("DS41_CHAIN2_MAX_D", "8"),
    ("DS41_CHAIN2_MAX_BATCH", "2"),
    ("DS41_MARKOV_FP4", "1"),
    ("DS41_MTP_MAIN_PROJ_FP4", "1"),
    ("DS41_VISION_RANK", "1"),
    ("DS41_PF_ATTN_STG", "1"),
    ("DS41_PF_TOA", "1"),
];

pub fn topology_defaults(world: usize) -> &'static [(&'static str, &'static str)] {
    match world {
        2 => TP2_SERVE_DEFAULTS,
        3 => TP3_SERVE_DEFAULTS,
        _ => &[],
    }
}

fn is_env_set(key: &str) -> bool {
    if std::env::var_os(key).is_some() {
        return true;
    }
    if let Some(suffix) = key.strip_prefix("SPARK_") {
        let legacy = format!("GLM53_{suffix}");
        if std::env::var_os(&legacy).is_some() {
            return true;
        }
    }
    false
}

/// The reference rounds the grouped WO_A result to BF16 *before* it
/// computes the block scale for WO_B. The direct Lt FP8 output can skip
/// that step at M >= 256. Use the fused native BF16 -> MXFP8 epilogue.
/// Set this before CUDA initialisation and cache identity construction.
pub fn require_woa_bf16() {
    const KEY: &str = "DS41_PF_LT_WOA";
    if std::env::var_os(KEY).is_some_and(|v| v != "0") {
        eprintln!("[ds41] ignoring {KEY} override to preserve WO_A BF16 rounding");
    }
    std::env::set_var(KEY, "0");
}

/// Apply built-in TP2 / TP3 serving defaults before any threads, CUDA contexts, or `OnceLock`s
/// are initialized. Explicit process env overrides (e.g. `DS41_SERVE_EXTRA_ENV` or legacy
/// `GLM53_*`) override supported defaults. Removed options are inert.
pub fn apply_serve_defaults() {
    require_woa_bf16();
    let world: usize = crate::tp::spark_env("TP_WORLD")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let rank: usize = crate::tp::spark_env("TP_RANK")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    // Row probes copy tensors to the host and intentionally keep them
    // until a diagnostic consumer drains them. A server has no such reader.
    if std::env::var_os("DS41_DEBUG_ROWS").is_some() {
        eprintln!("[ds41] DS41_DEBUG_ROWS is only available in offline probes");
        std::env::remove_var("DS41_DEBUG_ROWS");
    }
    // Closing an encoder chunk with stale count rows could use a different
    // request's clamp gate. The historical A/B switch is offline-only.
    for key in ["DS41_HC_TF32", "DS41_WO_A_ACT", "DS41_TURN_TOKEN", "DS41_INV_CNT"] {
        if std::env::var_os(key).is_some() {
            eprintln!("[ds41] ignoring retired option {key}");
            std::env::remove_var(key);
        }
    }
    // Only the packaged 1214 candidate supplies its immutable table directory.
    // Resolve the overlay here, before the legacy fallback and all OnceLocks.
    stage::apply(world, rank);
    for &(k, v) in SHARED_SERVE_DEFAULTS.iter().chain(topology_defaults(world).iter()) {
        if !is_env_set(k) {
            std::env::set_var(k, v);
        }
    }
    if rank == 0 && (world == 2 || world == 3) {
        let tree = std::env::var("DS41_SPEC_TREE").unwrap_or_default();
        let kv = std::env::var("DS41_KV_TOKENS").unwrap_or_default();
        let stores = std::env::var("DS41_SERVE_STORES").unwrap_or_default();
        let vis = std::env::var("DS41_VISION_RANK").unwrap_or_default();
        if world == 2 {
            let hr = std::env::var("DS41_EXPERT_CACHE_HEADROOM_GB").unwrap_or_default();
            eprintln!(
                "[ds41-profile] TP2 built-in profile active (expert_cache=1, headroom={hr}GiB, spec_tree={tree}, kv={kv}, stores={stores}, vision_rank={vis})"
            );
        } else {
            eprintln!(
                "[ds41-profile] TP3 built-in profile active (expert_cache=0, spec_tree={tree}, kv={kv}, stores={stores}, vision_rank={vis})"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, HashSet};

    #[test]
    fn topology_profiles_are_consistent_and_non_overlapping() {
        let shared: HashSet<&str> = SHARED_SERVE_DEFAULTS.iter().map(|&(k, _)| k).collect();
        assert_eq!(shared.len(), SHARED_SERVE_DEFAULTS.len(), "duplicate key in SHARED_SERVE_DEFAULTS");

        for (name, slice) in [("TP2", TP2_SERVE_DEFAULTS), ("TP3", TP3_SERVE_DEFAULTS)] {
            let mut seen = HashSet::new();
            for &(k, _) in slice {
                assert!(seen.insert(k), "duplicate key {k} in {name}");
                assert!(!shared.contains(k), "key {k} in {name} duplicates SHARED_SERVE_DEFAULTS");
            }
        }

        let tp2: HashMap<&str, &str> = TP2_SERVE_DEFAULTS.iter().copied().collect();
        let tp3: HashMap<&str, &str> = TP3_SERVE_DEFAULTS.iter().copied().collect();

        assert_eq!(tp2.get("DS41_SPEC_TREE"), Some(&"1"));
        assert_eq!(tp3.get("DS41_SPEC_TREE"), Some(&"0"));
        assert_eq!(tp2.get("DS41_EXPERT_CACHE"), Some(&"1"));
        assert_eq!(tp3.get("DS41_EXPERT_CACHE"), None);
        assert_eq!(tp2.get("DS41_EXPERT_CACHE_HEADROOM_GB"), Some(&"8.0"));
        assert_eq!(tp2.get("DS41_KV_TOKENS"), Some(&"1100000"));
        assert_eq!(tp3.get("DS41_KV_TOKENS"), Some(&"2000000"));
        assert_eq!(tp3.get("DS41_MEM_MARGIN_GB"), Some(&"7.0"));
        assert_eq!(tp3.get("DS41_ENGRAM_DIST_CACHE"), Some(&"1"));
        assert_eq!(tp3.get("DS41_ENGRAM_FREE_FLOOR_GB"), Some(&"7.2"));
        assert_eq!(tp2.get("DS41_SERVE_STORES"), Some(&"4"));
        assert_eq!(tp3.get("DS41_SERVE_STORES"), Some(&"8"));
        assert_eq!(tp2.get("DS41_VISION_RANK"), Some(&"1"));
        assert_eq!(tp3.get("DS41_VISION_RANK"), Some(&"2"));
        assert_eq!(tp2.get("DS41_PF_TOA"), Some(&"1"));
        assert_eq!(tp3.get("DS41_SPEC_PHYS"), Some(&"depth:25.0,3.6,2.75,3.65,3.15,0.78,2.8"));
        assert_eq!(tp2.get("DS41_SPEC_PHYS"), Some(&"33.86,5.84,58.28,2.00,3.5"));
        let shared_map: HashMap<&str, &str> = SHARED_SERVE_DEFAULTS.iter().copied().collect();
        assert_eq!(shared_map.get("DS41_SPEC_COST_ONLINE"), Some(&"0"));
        assert_eq!(shared_map.get("DS41_MOE_SWIZZLE"), Some(&"8"));
    }
}
