//! The packaged 1214 candidate uses one settings table on both supported
//! topologies. Only a launch with the matching data directory selects it.
//! The regular profile supplies unchanged defaults such as MTP and SPEC.
//! Diagnostic logging is deliberately left to the benchmark harness.
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

type Settings = &'static [(&'static str, &'static str)];
const ROOT: &str = "DS41_1214_ASSETS";

const BOTH: Settings = &[
    // Communication, attention and C7 weight access
    ("DS41_ARN_COMB_FUSE", "1"),
    ("DS41_ARN_HC", "1"),
    ("DS41_ATTN_DIRECT_Q8", "1"),
    ("DS41_ATTN_PACK_IDX", "1"),
    ("DS41_ATTN_TILES", "3"),
    ("DS41_ATTN_WINDOW", "1"),
    ("DS41_C7", "5"),
    ("DS41_C7_INTERLEAVE", "1"),
    ("DS41_C7_NEIGHBOR", "1"),
    ("DS41_C7_NIBBLES", "3"),
    ("DS41_C7_QAKV", "1"),
    ("DS41_C7_QUADS", "1"),
    ("DS41_C7_REPLAY", "1"),
    ("DS41_C7_REPLAY_STAGE", "1"),
    ("DS41_C7_ROWS", "1"),
    ("DS41_C7_SHORT", "3"),
    ("DS41_C7_WOA_REPLAY", "1"),
    ("DS41_CED_GATHER", "2"),
    ("DS41_CED_LAST", "all"),
    ("DS41_HC_COLUMNS", "1"),
    ("DS41_HC_PACK12", "1"),
    ("DS41_HC_PAIRED", "1"),
    ("DS41_HC_REG_LOAD", "1"),
    ("DS41_HC_REPLAY", "1"),
    ("DS41_INV_ATTN_SPLIT", "1"),
    ("DS41_ROPE_SHARE", "1"),
    ("DS41_TOA_HALO", "2"),
    ("DS41_TOA_OB", "1"),
    ("DS41_TOA_PAIR", "2"),
    ("DS41_TOA_Q8", "1"),
    ("DS41_TOA_ROPE", "1"),
    ("DS41_WINDOW_LATE", "1"),
    // Embeddings and Engram caches
    ("DS41_EMBED_FIRST", "2"),
    ("DS41_EMBED_UNIQUE", "1"),
    ("DS41_ENGRAM_BULK", "1"),
    ("DS41_ENGRAM_CACHE_MB", "384"),
    ("DS41_ENGRAM_FIXED", "1"),
    ("DS41_ENGRAM_HOST_Q", "2"),
    ("DS41_ENGRAM_INDEX_OVERLAP", "1"),
    ("DS41_ENGRAM_LOCAL_MAP", "1"),
    ("DS41_ENGRAM_PIPE", "5"),
    ("DS41_ENGRAM_RADIX", "1"),
    ("DS41_ENGRAM_REUSE", "1"),
    ("DS41_ENGRAM_SCALES", "@scale26"),
    ("DS41_ENGRAM_SECTOR", "512"),
    ("DS41_ENGRAM_SPANS", "1"),
    // Head screening, matrix and expert kernels
    ("DS41_EXPERT_HEAT", "3"),
    ("DS41_FP8_SHAPE_U", "1"),
    ("DS41_HEAD_PACK5_FILE", "@h350.bin"),
    ("DS41_HEAD_PACK6", "1"),
    ("DS41_HEAD_REFINE", "1"),
    ("DS41_MOE_PACK12", "1"),
    ("DS41_MX_AHEAD", "1"),
    ("DS41_MX_DOWN_ALIGN", "1"),
    ("DS41_MX_DOWN_FOLD", "2"),
    ("DS41_MX_DOWN_S1", "1"),
    ("DS41_MX_DOWN_SELECT", "1"),
    ("DS41_MX_DOWN_STORE", "1"),
    ("DS41_MX_DOWN_X8", "1"),
    ("DS41_MX_FAST_PACK", "1"),
    ("DS41_MX_FOUR_WARPS", "1"),
    ("DS41_MX_NATURAL", "1"),
    ("DS41_MX_PAIRED", "1"),
    ("DS41_MX_PANELS", "1"),
    ("DS41_MX_QUAD_STORE", "1"),
    ("DS41_MX_QUAD_TRIM", "1"),
    ("DS41_MX_RS_FIRST", "11"),
    ("DS41_MX_SCALE_RING", "1"),
    ("DS41_MX_SCALE_SELECT", "1"),
    ("DS41_MX_SF", "2"),
    ("DS41_PF_LT_WOA", "0"),
    ("DS41_MX_STRIPE", "16"),
    ("DS41_MX_TALL", "1"),
    ("DS41_MX_X8", "1"),
    ("DS41_MX_X8_REUSE", "1"),
    ("DS41_MX_X8_SELECT", "1"),
    ("DS41_MX_X8_WORDS", "1"),
    ("DS41_ROUTE_BLOCK", "1"),
    ("DS41_ROUTE_HOST", "2"),
    ("DS41_ROUTE_PREFILL", "1"),
    ("DS41_ROUTE_R32", "1"),
    ("DS41_ROUTE_REDUX", "1"),
    ("DS41_ROUTE_SEGMENTS", "1"),
    ("DS41_SHARED_TAIL", "2"),
    ("DS41_TOPK_RESIDENT", "1"),
    ("DS41_UP_ROWS", "1"),
    // Draft generation, verification and sampling
    ("DS41_CHAIN2_MAX_BATCH", "1"),
    ("DS41_DRAFT_BATCH_VALUE", "1"),
    ("DS41_DRAFT_MARGIN", "1"),
    ("DS41_GLOBAL_LOOKUP", "0"),
    ("DS41_LOOKUP_ALIGN", "1"),
    ("DS41_LOOKUP_BATCH", "1"),
    ("DS41_LOOKUP_COST", "3"),
    ("DS41_LOOKUP_FORWARD", "1"),
    ("DS41_LOOKUP_GROUP", "2"),
    ("DS41_LOOKUP_KEYED", "2"),
    ("DS41_LOOKUP_MIX", "1"),
    ("DS41_LOOKUP_OVERLAP", "1"),
    ("DS41_LOOKUP_REWRITE", "1"),
    ("DS41_LOOKUP_STABLE", "1"),
    ("DS41_LOOKUP_WARM", "1"),
    ("DS41_PATTERN_BATCH", "4"),
    ("DS41_PATTERN_DRAFT", "63"),
    ("DS41_PATTERN_POLY", "1"),
    ("DS41_SAMPLE_BATCH", "1"),
    ("DS41_SAMPLE_MARGIN", "1"),
    ("DS41_SPEC_TAIL", "1"),
    ("DS41_SPEC_TREE", "0"),
    ("DS41_STOP_LOCAL", "1"),
    ("DS41_TOKENIZER", "@tokenizer.json"),
    // Prefill, prefix reuse, vision and graph allocation
    ("DS41_IMAGE_SNAPSHOT", "1"),
    ("DS41_PCACHE_MIN", "1024"),
    ("DS41_PREFILL_CHUNK_IDLE", "32768"),
    ("DS41_PREFILL_SHARE", "1"),
    ("DS41_PROMPT_SNAPSHOT", "fit4"),
    ("DS41_RESTORE_FORK", "1"),
    ("DS41_SEQ_ARENA", "1"),
    ("DS41_SHARE_ACTIVE", "1"),
    ("DS41_STABLE_CUT", "1"),
    ("DS41_STABLE_PREFILL", "1"),
    ("DS41_VISION_REUSE", "1"),
    ("DS41_WARM_DIRECT", "1"),
];

const TP2: Settings = &[
    ("DS41_CED_GROUP", "8"),
    ("DS41_DRAFT_VALUE", "1"),
    ("DS41_EXPERT_AHEAD_FILE", "@pf106.bin"),
    ("DS41_EXPERT_BRIDGE", "72"),
    ("DS41_EXPERT_BRIDGE_CARRY", "1"),
    ("DS41_EXPERT_BRIDGE_LAYERS", "12"),
    ("DS41_EXPERT_BRIDGE_SLOTS", "1"),
    ("DS41_EXPERT_CACHE_SLOTS", "9984"),
    ("DS41_EXPERT_EPISODES", "2"),
    ("DS41_EXPERT_GAP", "0"),
    ("DS41_EXPERT_GAP_EMA", "1"),
    ("DS41_EXPERT_GAP_PRICE", "1"),
    ("DS41_EXPERT_PF_BATCH", "64"),
    ("DS41_EXPERT_PREFETCH_RANK_CAP", "6"),
    ("DS41_EXPERT_RETENTION_FILE", "@keep788s.bin"),
    ("DS41_EXPERT_SCAN_COST", "1"),
    ("DS41_EXPERT_SCAN_HISTORY", "1"),
    ("DS41_EXPERT_SCAN_ORDER", "2"),
    ("DS41_EXPERT_SCATTER_GRID", "1"),
    ("DS41_EXPERT_SLACK", "1"),
    ("DS41_EXPERT_STAGE_ARENA", "1"),
    ("DS41_EXPERT_STAGE_KEEP", "1"),
    ("DS41_EXPERT_STAGE_SLOTS", "160"),
    ("DS41_EXPERT_VERIFY_FILL", "1"),
    ("DS41_EXPERT_VERIFY_PREFIX", "1"),
    ("DS41_EXPERT_VERIFY_WAVES", "1"),
    ("DS41_EXPERT_WAVES", "8"),
    ("DS41_EXPERT_WINDOW", "7"),
    ("DS41_EXPERT_WINDOW_EARLY", "6"),
    ("DS41_EXPERT_WINDOW_GAP", "50"),
    ("DS41_EXPERT_WINDOW_REFILL", "1"),
    ("DS41_EXPERT_WINDOW_SPLIT", "1"),
];

const TP3: Settings = &[("DS41_ARN_WIRE", "wide"), ("DS41_CED_GROUP", "4"), ("DS41_G12", "all")];

// File digests belong to this checkpoint and these tables. Never discover
// tables by scanning user directories or accept an unverified replacement.
const FILES: Settings = &[
    (
        "h350.bin",
        "94321746148afa130e51d0478e5e23b5a4fdb1a3dcd3c4eb141cdc84c087309e",
    ),
    (
        "scale26/engram-1.es8",
        "8df62ed7226b2700b70c4aac58d841660c85081d2684df933008b406ce06e4b2",
    ),
    (
        "scale26/engram-14.es8",
        "97efe924c23ff22469c3a9f48c005360d7d4229e6ed157323591c61818dbe52f",
    ),
    (
        "tokenizer.json",
        "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
    ),
];
const COLD_FILES: Settings = &[
    (
        "keep788s.bin",
        "6e0f194e0e71c3a034d2e29423c31f085faa7199f5e5cab0d195576e769e6e7f",
    ),
    (
        "pf106.bin",
        "578c3a171fff13c19b25bf53fd75121717168c184d163987f29e793453b1f42d",
    ),
];

fn directory(world: usize) -> Option<PathBuf> {
    std::env::var_os(ROOT)
        .filter(|s| !s.is_empty() && matches!(world, 2 | 3))
        .map(PathBuf::from)
}

fn settings(world: usize) -> impl Iterator<Item = (&'static str, &'static str)> {
    let extra = match world {
        2 => TP2,
        3 => TP3,
        _ => &[],
    };
    BOTH.iter().chain(extra).copied()
}

fn resolve(dir: &Path, value: &str) -> OsString {
    match value.strip_prefix('@') {
        Some(file) => dir.join(file).into_os_string(),
        None => value.into(),
    }
}

// Run before the ordinary profile, so explicit overrides always win.
// Only hash the selected keys. Never print raw process environment values.
pub(super) fn apply(world: usize, rank: usize) {
    let Some(dir) = directory(world) else { return };
    let mut effective = BTreeMap::new();
    let mut changed = Vec::new();
    for (key, value) in settings(world) {
        let expected = resolve(&dir, value);
        if !super::is_env_set(key) {
            std::env::set_var(key, &expected);
        }
        let actual = std::env::var_os(key).expect("installed setting");
        let canonical = if actual == expected {
            OsString::from(value)
        } else {
            changed.push(key);
            actual
        };
        effective.insert(key, canonical);
    }
    let mut sha = Sha256::new();
    for (k, v) in &effective {
        sha.update(k.as_bytes());
        sha.update(b"=");
        sha.update(v.as_bytes());
        sha.update(b"\n");
    }
    eprintln!(
        "[ds41-profile] rank{rank} stage1214 TP{world} keys={} sha256={:x} changed={:?}",
        effective.len(),
        sha.finalize(),
        changed,
    );
}

// Fail in the existing all-rank preflight exchange, never by taking a
// rank-local early exit while other ranks wait to load weights.
pub(in crate::ds41) fn inputs(world: usize) -> io::Result<Vec<(PathBuf, &'static str)>> {
    let Some(dir) = directory(world) else {
        return Ok(Vec::new());
    };
    validate_paths(world, &dir, |k| std::env::var_os(k))
}

fn validate_paths(
    world: usize,
    dir: &Path,
    get: impl Fn(&str) -> Option<OsString>,
) -> io::Result<Vec<(PathBuf, &'static str)>> {
    if !dir.is_absolute() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "1214 assets must use an absolute path",
        ));
    }
    for (key, v) in settings(world).filter(|(_, v)| v.starts_with('@')) {
        if get(key).as_deref() != Some(OsStr::new(&resolve(dir, v))) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("conflicting 1214 file: {key}"),
            ));
        }
    }
    let extra = if world == 2 { COLD_FILES } else { &[] };
    Ok(FILES
        .iter()
        .chain(extra)
        .map(|&(name, expected)| (dir.join(name), expected))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stage1214_inputs_and_topology_are_explicit() {
        let dir = Path::new("/test/1214");
        for world in [2, 3] {
            let opts: BTreeMap<_, _> = settings(world).collect();
            assert_eq!(opts.len(), settings(world).count());
            assert_eq!(opts["DS41_CED_GROUP"], if world == 2 { "8" } else { "4" });
            for key in [
                "DS41_MX_X8_REUSE",
                "DS41_HC_COLUMNS",
                "DS41_HC_PAIRED",
                "DS41_C7_NEIGHBOR",
            ] {
                assert_eq!(opts[key], "1");
            }
            assert_eq!(opts["DS41_SPEC_TREE"], "0");
            assert!(!opts.contains_key("DS41_TREE_JOINT"));
            assert_eq!(opts["DS41_PF_LT_WOA"], "0");
            assert_eq!(opts["DS41_CHAIN2_MAX_BATCH"], "1");
            assert_eq!(opts.contains_key("DS41_EXPERT_AHEAD_FILE"), world == 2);
            assert_eq!(opts.contains_key("DS41_ARN_WIRE"), world == 3);
            let read = |k: &str| opts.get(k).map(|v| resolve(dir, v));
            let files = validate_paths(world, dir, read).unwrap();
            assert_eq!(files.len(), if world == 2 { 6 } else { 4 });
            for (path, hash) in &files {
                assert_eq!(hash.len(), 64);
                assert!(hash.bytes().all(|b| b.is_ascii_hexdigit()));
                assert!(path.starts_with(dir));
            }
            assert!(validate_paths(world, Path::new("relative"), read).is_err());
            assert!(validate_paths(world, dir, |_| None).is_err());
            assert!(validate_paths(world, dir, |k| {
                if k == "DS41_ENGRAM_SCALES" {
                    Some("/different/scale26".into())
                } else {
                    read(k)
                }
            })
            .is_err());
        }
    }
}
