//! Persistent NVMe prefix cache of DeepSeek-V4.1-Flash serving (DS41_PCACHE=1; docs/07 D5) on the engine's shared
//! cache core (crate::pcache_core, also under GLM's crate::pcache): at the end of every prompt of at least
//! DS41_PCACHE_MIN (1024) tokens each rank saves the sequence state; a later prompt extending a cached prefix restores
//! it instead of prefilling it again (multi-turn chats across store evictions and restarts).
//!
//! What a checkpoint holds (Model::pcache_rows / pcache_fixed / pcache_install):
//! - row arrays `ckv.<src>` / `ikv.<src>` per KV source (compressed KV and index keys, one row per `ratio` tokens,
//!   complete groups only): written in segments of DS41_PCACHE_SEG (4096) tokens shared along a store's lineage (a
//!   multi-turn chat only writes the new segments), straight from / back into the store's KV pool rows;
//! - fixed regions: window rings (`win`, stacked), the compressor's open groups (`csk.<src>` / `css.<src>`), the DSpark
//!   windows (`mtp_win`), the CED encoder tail (`ced_h` / `ced_pm`), the n-gram history (`hist`, host);
//! - header fields pos, dec_pos, ced_end.
//!
//! The state is replicated on every rank (the attention KV is not split by TP), so every rank saves the same entries at
//! the same points (the core's index is a replicated state machine; the startup agreement runs over the serve loop's
//! control connections) and restores the same entry; the ranks agree on a restore's success with one allreduce.
//! Identity: engine binary SHA-256, all ranks’ input generations and paths, TP world, segment size and the numerics-relevant
//! DS41_* settings; directory `DS41_PCACHE_DIR` (default ./ds41-prefix-cache). LRU within DS41_PCACHE_GB (100).
use crate::pcache_core::{self as core, Config, Link};
use std::path::Path;

fn env_u64(k: &str, d: u64) -> u64 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}
pub fn requested() -> bool {
    std::env::var("DS41_PCACHE").as_deref() == Ok("1")
}
pub fn min_tokens() -> usize {
    env_u64("DS41_PCACHE_MIN", super::stable_prefill::DEFAULT_MIN as u64) as usize
}
pub(super) fn fixed_cut() -> bool {
    std::env::var("DS41_STABLE_CUT").as_deref() == Ok("1") && std::env::var("DS41_STABLE_PREFILL").as_deref() == Ok("1")
}
/// Regions restored into CPU tensors.
pub const HOST: [&str; 1] = ["hist"];

// Keep the launch plan and the persisted plan on the same parser,
// including a custom non-8192 chunk with no separate idle override.
fn widths(chunk: Option<i64>, idle: Option<i64>) -> (usize, usize) {
    let chunk = chunk.unwrap_or(8192);
    let idle = idle.unwrap_or(if chunk == 8192 { 16384 } else { chunk });
    (chunk as usize, idle.max(chunk) as usize)
}

pub(super) fn prefill_widths() -> (usize, usize) {
    let get = |k| std::env::var(k).ok().and_then(|s| s.parse().ok());
    widths(get("DS41_PREFILL_CHUNK"), get("DS41_PREFILL_CHUNK_IDLE"))
}

// Match mx_stable() in shim/lt.cpp, including a zero with trailing
// characters. A timed tuner has no reproducible cross-process plan.
pub(super) fn fixed_plans() -> bool {
    let flag = std::env::var_os("DS41_PF_LT_STABLE");
    use_fixed(flag.as_deref().map(|s| s.as_encoded_bytes()))
}

fn use_fixed(flag: Option<&[u8]>) -> bool {
    flag.and_then(|s| s.first()) != Some(&b'0')
}

// Both shim/spark_env.cuh and tp::spark_env consult these aliases.
// Only handle shared selectors here, never device IDs or the local GID.
fn transport(k: &str) -> Option<&str> {
    let name = k.strip_prefix("SPARK_").or_else(|| k.strip_prefix("GLM53_"))?;
    matches!(
        name,
        "TP_NCCL"
            | "RDMA_AR"
            | "RDMA_ARN_INIT"
            | "RDMA_ARN_RSAG"
            | "RDMA_ARN_RS_BF16"
            | "RDMA_ARN_ROWS_PIPE"
            | "RDMA_ARN_PIPE"
            | "RDMA_ARN_COMB_VEC8"
            | "RDMA_ARN_WAIT_SPLIT"
            | "GRAPH_SHARED_WS"
    )
    .then_some(name)
}

// Exact exemptions only. In particular a new expert, KV, serving or
// vision setting does not inherit an old prefix exemption. Numeric
// variants and residency policies can affect grouping on legacy paths.
fn identity_env(k: &str, v: &str) -> bool {
    let Some(key) = k.strip_prefix("DS41_") else {
        return k == "SPARK_ABLATE"
            || k.starts_with("SPARK_ABLATE_")
            || matches!(k, "CUBLAS_WORKSPACE_CONFIG" | "NVIDIA_TF32_OVERRIDE")
            || transport(k).is_some();
    };
    match key {
        // Launcher inputs are either expanded to the above variables
        // or represented by binary, world, paths and input generation.
        "LOG" | "ROOT" | "ENV" | "ENV_FILE" | "PY" | "ENGINE_BIN" | "EXTRA_ENV" | "MODEL_NAME" | "WEIGHTS" | "CKPT"
        | "SHARDS" | "ENGRAM_HASH" | "TP" | "WORLD" | "ABLATE_CLAMP" | "ABLATE_MIN" | "MASTER_PORT" | "HTTP_PORT"
        | "SERVE_SOCKET" | "SERVE_EXTRA_ENV" | "PROMPT_LOG_DIR" | "MALLOC_TUNE" | "HOT_SEED" => false,
        // Storage and transport only. SEG, MIN, chunk and matrix plan
        // are bound by their parsed values below or the cache header.
        "PCACHE" | "PCACHE_DIR" | "PCACHE_GB" | "PCACHE_FREE_GB" | "PCACHE_SEG"
        | "PCACHE_STAGE_MB" | "PCACHE_READERS" | "PCACHE_LOG" => false,
        "ENGRAM_CACHE_MB" | "ENGRAM_CACHE_FORCE" | "ENGRAM_FREE_FLOOR_GB"
        | "KV_TOKENS" | "KV_GRANULE" | "KV_GROW_TOKENS" | "KV_ADMIT_EXTRA"
        | "MEM_MARGIN_GB" | "MEM_HEADROOM_GB" | "MEM_WATCH_SECS" | "INDEX_MB" => false,
        "GRAPH_MAX" | "WARM_GRAPHS" | "SERVE_CAP" | "SERVE_STORES" | "CTRL_IDS"
        | "CTRL_CHECK" | "CTRL_STATS" | "ADMIT_AGING_MS" | "ADMIT_AFFINITY"
        | "RESTORE_TICK_MS" | "EOS" => false,
        "SPEC_LOG" | "PROFILE" | "EXPERT_CACHE_LOG" | "ENGRAM_STATS" | "PREFILL_STATS"
        | "STEP_STATS" | "DEBUG_PREFILL_DIGEST" | "PF_LT_LOG" | "PF_LT_AUDIT" => false,
        // Timed tuning cannot open persistent storage. The other two
        // tables are bound by the digest of the copy actually installed.
        "PF_LT_CACHE" | "EXPERT_AHEAD_FILE" | "EXPERT_RETENTION_FILE" => false,
        // Drop only an actual built-in default. Unsupported spellings
        // stay isolated. Serve profile defaults are already in the env.
        "EXPERT_SPLIT_PREFILL" | "EXPERT_SPLIT_VERIFY" | "EXPERT_SPLIT_MIN_ROWS"
        | "EXPERT_SPLIT_MIN_MISS" | "EXPERT_PREWARM" | "EXPERT_HOT_SAVE" | "INV_CNT" | "PF_LT_STABLE" => v != "1",
        "EXPERT_SPLIT_MIN_HOT" => v != "4",
        "STRICT_PREFIX" | "STABLE_CUT" | "STABLE_PREFILL" | "INV_ATTN_SPLIT" | "EXPERT_WARM_KEEP" | "LOOKUP_STABLE"
        | "IMAGE_SNAPSHOT" | "VISION_REUSE" | "PROMPT_SNAPSHOT" | "PREFILL_SHARE" | "SHARE_ACTIVE" | "RESTORE_FORK" => {
            v != "0"
        }
        _ => true,
    }
}

// The response to missing settings must not depend on which rank's
// shell explicitly supplied an equivalent default. Unknowns stay in.
fn settings(
    vars: impl Iterator<Item = (String, String)>,
    (chunk, idle): (usize, usize),
    min: usize,
) -> Vec<(String, String)> {
    let mut env = vars.filter(|(k, v)| identity_env(k, v)).collect::<std::collections::BTreeMap<_, _>>();
    let legacy = env.keys().filter(|k| k.starts_with("GLM53_")).cloned().collect::<Vec<_>>();
    for key in legacy {
        let value = env.remove(&key).unwrap();
        env.entry(format!("SPARK_{}", transport(&key).unwrap())).or_insert(value);
    }
    for (k, v) in [("DS41_PREFILL_CHUNK", chunk), ("DS41_PREFILL_CHUNK_IDLE", idle), ("DS41_PCACHE_MIN", min)] {
        env.insert(k.into(), v.to_string());
    }
    for k in ["DS41_EXPERT_ORDERED", "DS41_KV_PACKED"] {
        env.entry(k.into()).or_insert_with(|| "1".to_string());
    }
    env.into_iter().collect()
}

// Advisory data can affect the grouping of hot/cold computations on
// older paths. Do not read an optional input a second time after load.
pub(super) fn input_key(generation: &str, ahead: Option<&str>, retention: Option<[u8; 32]>) -> String {
    use std::fmt::Write;
    let r = retention.map(|buf| {
        let mut s = String::with_capacity(64);
        for byte in buf { write!(s, "{byte:02x}").unwrap(); }
        s
    });
    format!("{generation};ahead={};retention={}", ahead.unwrap_or("-"), r.as_deref().unwrap_or("-"))
}

// The compiled plan table in shim/lt.cpp is keyed on cuBLASLt and
// device capability. Keep the loaded libraries in the cache namespace,
// including the fallback plan on other SMs. Do not bind to device ID.
fn platform() -> String {
    extern "C" {
        fn cudaGetDevice(device: *mut i32) -> i32;
        fn cudaDeviceGetAttribute(value: *mut i32, attr: i32, device: i32) -> i32;
        fn cudaDriverGetVersion(version: *mut i32) -> i32;
        fn cudaRuntimeGetVersion(version: *mut i32) -> i32;
        fn cublasLtGetVersion() -> usize;
    }
    let (mut dev, mut driver, mut runtime) = (0, 0, 0);
    let mut attrs = [0; 3];
    // cudaDevAttrComputeCapabilityMajor, Minor, MultiProcessorCount.
    let lt = unsafe {
        assert_eq!(cudaGetDevice(&mut dev), 0);
        assert_eq!(cudaDriverGetVersion(&mut driver), 0);
        assert_eq!(cudaRuntimeGetVersion(&mut runtime), 0);
        for (key, value) in [75, 76, 16].into_iter().zip(&mut attrs) {
            assert_eq!(cudaDeviceGetAttribute(value, key, dev), 0);
        }
        cublasLtGetVersion()
    };
    format!("{lt}/{driver}/{runtime}/{}.{}x{}", attrs[0], attrs[1], attrs[2])
}

#[test]
fn cache_inputs_match_loaded_tables() {
    let k = input_key("gen", Some("abc"), Some([0; 32]));
    assert_ne!(k, input_key("gen2", Some("abc"), Some([0; 32])));
    assert_ne!(k, input_key("gen", None, Some([0; 32])));
    assert_ne!(k, input_key("gen", Some("abc"), None));
    for i in 0..32 {
        let mut changed = [0; 32];
        changed[i] ^= 1;
        assert_ne!(k, input_key("gen", Some("abc"), Some(changed)));
    }
    assert!(use_fixed(None) && use_fixed(Some(b"")) && use_fixed(Some(b"1")));
    assert!(!use_fixed(Some(b"0")) && !use_fixed(Some(b"0-test")));
}

#[test]
fn explicit_defaults_match_but_unknown_names_are_isolated() {
    let make = |pairs: &[(&str, &str)]| {
        let get = |name| pairs.iter().find_map(|&(k, v)| (k == name).then_some(v));
        settings(
            pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())),
            widths(
                get("DS41_PREFILL_CHUNK").and_then(|v| v.parse().ok()),
                get("DS41_PREFILL_CHUNK_IDLE").and_then(|v| v.parse().ok()),
            ),
            get("DS41_PCACHE_MIN").and_then(|v| v.parse().ok()).unwrap_or(1024),
        )
    };
    let base = make(&[]);
    // Never share snapshots with a run that could emit FP8 before BF16.
    let bf16 = make(&[("DS41_PF_LT_WOA", "0")]);
    assert_ne!(bf16, base);
    assert_ne!(bf16, make(&[("DS41_PF_LT_WOA", "1")]));
    let mut explicit = [
        ("DS41_INV_CNT", "1"),
        ("DS41_PREFILL_CHUNK", "8192"),
        ("DS41_PREFILL_CHUNK_IDLE", "16384"),
        ("DS41_EXPERT_ORDERED", "1"),
        ("DS41_KV_PACKED", "1"),
        ("DS41_STABLE_PREFILL", "0"),
        ("DS41_PCACHE_MIN", "01024"),
        ("DS41_PROMPT_SNAPSHOT", "0"),
        ("DS41_PF_LT_STABLE", "1"),
    ];
    assert_eq!(base, make(&explicit));
    explicit.reverse();
    assert_eq!(base, make(&explicit));
    assert_eq!(
        make(&[("DS41_PREFILL_CHUNK", "4096")]),
        make(&[("DS41_PREFILL_CHUNK", "4096"), ("DS41_PREFILL_CHUNK_IDLE", "2048")])
    );
    let legacy = ("GLM53_RDMA_ARN_RS_BF16", "1");
    let primary = ("SPARK_RDMA_ARN_RS_BF16", "1");
    let off = ("SPARK_RDMA_ARN_RS_BF16", "0");
    assert_eq!(make(&[legacy]), make(&[primary]));
    assert_eq!(make(&[off]), make(&[legacy, off]));
    assert_ne!(make(&[off]), make(&[legacy]));
    assert_eq!(widths(None, None), (8192, 16384));
    assert_eq!(widths(Some(8192), Some(32768)), (8192, 32768));
    assert_eq!(widths(Some(4096), None), (4096, 4096));
    for k in [
        "DS41_SPEC_LOG",
        "DS41_SERVE_SOCKET",
        "DS41_PCACHE_DIR",
        "DS41_ENGRAM_CACHE_MB",
        "DS41_EXPERT_CACHE_LOG",
        "DS41_KV_GROW_TOKENS",
        "DS41_PF_LT_CACHE",
        "DS41_ADMIT_AGING_MS",
        "DS41_LOG",
        "DS41_HTTP_PORT",
        "DS41_EXPERT_RETENTION_FILE",
    ] {
        assert_eq!(base, make(&[(k, "123")]));
        assert_ne!(base, make(&[(&format!("{k}_NEW"), "123")]));
    }
    for k in [
        "DS41_CED_SUB",
        "DS41_PF_LT_STABLE",
        "DS41_EXPERT_ORDERED",
        "DS41_KV_PACKED",
        "DS41_PCACHE_MIN",
        "DS41_INV_CNT",
        "DS41_EXPERT_SCAN_PF",
        "SPARK_ABLATE",
        "SPARK_ABLATE_CLAMP_MIN",
        "CUBLAS_WORKSPACE_CONFIG",
        "DS41_PREFILL_CHUNK_IDLE",
        "DS41_EXPERT_SPLIT_TAIL",
        "DS41_VISION_NEW",
        "DS41_DEBUG_PRECISION",
        "DS41_KV_FORMAT",
        "DS41_SERVE_QUANT",
        "DS41_PF_LT_MX",
        "DS41_PF_LT_WOA",
        "DS41_SPEC_NUMERICS",
        "DS41_MOE_PAIR_BF16",
    ] {
        assert_ne!(base, make(&[(k, "32768")]), "{k}");
    }
}

#[test]
fn client_log_is_not_a_model_setting() {
    assert!(!identity_env("DS41_LOG", "/tmp/client-only.log"));
    assert!(!identity_env("DS41_LOG", ""));
    assert!(identity_env("DS41_LOGITS_SCALE", "1"));
    assert!(identity_env("DS41_LOG_MODE", "0"));
    assert!(identity_env("DS41_STABLE_CUT", "1"));
    assert!(identity_env("DS41_STRICT_PREFIX", "1"));
    assert!(!identity_env("DS41_STRICT_PREFIX", "0"));
    assert!(identity_env("DS41_PCACHE_MIN", "1024"));
}

#[test]
fn engram_budget_can_vary_by_rank() {
    for key in ["DS41_ENGRAM_CACHE_MB", "DS41_ENGRAM_CACHE_FORCE", "DS41_ENGRAM_FREE_FLOOR_GB"] {
        assert!(!identity_env(key, "32"), "{key}");
        assert!(identity_env(&format!("{key}_X"), "32"), "{key}");
    }
    for key in ["DS41_ENGRAM_SCALES", "DS41_ENGRAM_DIST_CACHE", "DS41_ENGRAM_SECTOR", "DS41_ENGRAM_SPANS"] {
        assert!(identity_env(key, "1"), "{key}");
    }
}

#[test]
fn expert_identity_isolates_numerical_changes() {
    for key in [
        "DS41_EXPERT_ORDERED",
        "DS41_EXPERT_SCAN_PF",
        "DS41_EXPERT_SCAN_SHORT",
        "DS41_EXPERT_PRIOR",
        "DS41_KV_PACKED",
        "DS41_BATCH_INVARIANT",
        "DS41_STABLE_PREFILL",
        "DS41_PREFILL_CHUNK",
        "DS41_PREFILL_CHUNK_IDLE",
        "SPARK_ABLATE_CLAMP",
    ] {
        assert!(identity_env(key, "1"), "{key}");
    }
    for (key, default) in [
        ("DS41_EXPERT_SPLIT_PREFILL", "1"),
        ("DS41_EXPERT_SPLIT_VERIFY", "1"),
        ("DS41_EXPERT_SPLIT_MIN_HOT", "4"),
        ("DS41_EXPERT_SPLIT_MIN_MISS", "1"),
        ("DS41_EXPERT_SPLIT_MIN_ROWS", "1"),
    ] {
        assert!(!identity_env(key, default), "{key}");
        assert!(identity_env(key, "0"), "{key}");
        assert!(identity_env(key, "2"), "{key}");
    }
    for key in ["DS41_EXPERT_CACHE_LOG", "DS41_EXPERT_HOT_SAVE", "DS41_PCACHE_DIR", "DS41_SERVE_EXTRA_ENV", "PATH"] {
        assert!(!identity_env(key, "1"), "{key}");
    }
}

fn identity(binary: &str, ckpt: &Path, hash: &Path, world: usize, seg: i64) -> String {
    let env = settings(std::env::vars(), prefill_widths(), min_tokens());
    let canon = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()).display().to_string();
    // a rank's shard directory (<root>/rank<r>): the root, the same on every rank
    let ckpt = match ckpt.file_name().and_then(|n| n.to_str()) {
        Some(n) if n.starts_with("rank") => ckpt.parent().unwrap_or(ckpt),
        _ => ckpt,
    };
    format!(
        "format={};model=ds41;binary={binary};ckpt={};engram={};world={world};seg={seg};platform={};env={env:?}",
        core::FORMAT,
        canon(ckpt),
        canon(hash),
        platform()
    )
}

/// Startup (every rank, after the control connections, before the warm-up so its pinned buffers count before the memory
/// budget): None when off or when the ranks' identities differ.
pub fn open(rank: usize, world: usize, ckpt: &Path, hash: &Path, generation: &str, link: Link) -> Option<core::Cache> {
    // All ranks agreed on fixed_plans before opening a cache. Keep
    // prompt splitting identical with an inactive persistence layer.
    if !fixed_plans() {
        eprintln!("[ds41-pcache] disabled: timed Lt plan selection");
        return None;
    }
    let seg = env_u64("DS41_PCACHE_SEG", 4096) as i64;
    assert!(seg >= 64 && seg % 64 == 0, "DS41_PCACHE_SEG must be a multiple of 64");
    let cfg = Config {
        root: std::env::var("DS41_PCACHE_DIR").unwrap_or_else(|_| "ds41-prefix-cache".into()).into(),
        seg,
        cap: env_u64("DS41_PCACHE_GB", 100) << 30,
        min: min_tokens(),
        free_margin: env_u64("DS41_PCACHE_FREE_GB", 20) << 30,
        // (unified memory: the staging ring is pinned host memory taken from the GPU's budget)
        stage_mb: env_u64("DS41_PCACHE_STAGE_MB", 128),
        readers: env_u64("DS41_PCACHE_READERS", 4) as usize,
        log: std::env::var("DS41_PCACHE_LOG").as_deref() == Ok("1"),
        tag: "[ds41-pcache]",
        test_delay_ms: None,
    };
    let binary = core::binary_sha256();
    let id = format!("{};inputs={generation}", identity(&binary, ckpt, hash, world, seg));
    core::open(rank, cfg, id, binary, link)
}
