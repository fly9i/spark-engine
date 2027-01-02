//! TP2 cold-expert NVMe streaming cache (`DS41_EXPERT_CACHE=1`):
//!
//! Keeps hot routed experts in a single global GPU cache pool `[S, ...]` shared across all 40 layers, and streams cold
//! experts on demand from `experts_mx.bin` (4 KiB-aligned, pre-packed in `shim/ds41_mx.cu` MX-tile layout with raw E8M0
//! scales, zero runtime repacking).
//!
//! Key design points:
//! - Deterministic lockstep cache state across TP ranks: `S = min_rank(slots)` is synced once at load; eviction uses a
//!   deterministic windowed decayed-LFU clock hand driven solely by the identical `(idx, rw)` routing on every rank, so
//!   all TP ranks hold the exact same set of experts with zero inter-node cache traffic.
//! - Hybrid O_DIRECT I/O coordinator: by default 1 MiB aligned pieces for both the pread pool and io_uring.
//!   A 1214 TP2 S2 expert spans nine pieces. Physical NVMe transfers may be smaller than a submission.
//! - Two-tier priority queue (`Demand` > `Prefetch`, prefetch capped at half the workers) + full settlement on layer
//!   arrival (hit / promote / cancel / abandon / drop-without-polluting-GPU-slot).
//! - GB10 zero-stall GPU scatter copy (`ds41_scatter_expert_slots`): copies landed experts directly from 4 KiB-aligned
//!   `PageBuf` staging buffers into the GPU cache pool in one async kernel launch (~50 us/expert).

#[path = "expert_pages.rs"]
mod pages;
#[path = "admission.rs"]
mod admission;
#[path = "retention.rs"]
mod retention;
#[path = "coverage.rs"]
mod coverage;
#[path = "forecast.rs"]
mod forecast;
use crate::readahead::{PageBuf, ALIGN, O_DIRECT};
use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;
use crate::rtorch::{Device, Kind, Tensor};

#[inline]
fn prefill_batch() -> usize {
    static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *B.get_or_init(|| std::env::var("DS41_EXPERT_PF_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(40usize).clamp(8, 64))
}

#[inline]
fn uring_max_misses() -> usize {
    static M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("DS41_EXPERT_URING_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(12usize).clamp(0, 64))
}

#[inline]
fn adaptive_scan_budget(base_budget: usize, lookups: usize, prec_ema: f32, last_misses: usize) -> usize {
    if base_budget == 0 || lookups > 24576 {
        return base_budget;
    }
    let mut b = if prec_ema < 0.18 {
        0
    } else if prec_ema < 0.30 {
        (base_budget / 4).max(1)
    } else if prec_ema < 0.48 {
        (base_budget / 2).max(1)
    } else if prec_ema < 0.65 {
        (base_budget * 3 / 4).max(1)
    } else {
        base_budget
    };
    if last_misses > 0 {
        b = b.min(last_misses.saturating_add(4));
    }
    b
}

#[inline]
fn async_scatter_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS41_EXPERT_ASYNC_SCATTER").map_or(true, |v| v != "0"))
}

extern "C" {
    fn cudaStreamCreateWithFlags(stream: *mut *mut std::ffi::c_void, flags: u32) -> i32;
    fn cudaStreamDestroy(stream: *mut std::ffi::c_void) -> i32;
    fn cudaEventCreateWithFlags(ev: *mut *mut std::ffi::c_void, flags: u32) -> i32;
    fn cudaEventRecord(ev: *mut std::ffi::c_void, stream: *mut std::ffi::c_void) -> i32;
    fn cudaEventDestroy(ev: *mut std::ffi::c_void) -> i32;
    fn cudaStreamWaitEvent(stream: *mut std::ffi::c_void, ev: *mut std::ffi::c_void, flags: u32) -> i32;
}

/// Default staging slots: 80 x 9.4 MiB ≈ 716 MiB reusable PageBuf staging pool (DS41_EXPERT_STAGE_SLOTS overrides;
/// compile-time maximum is no longer fixed so the pool size and in-flight capacity can be tuned without a rebuild).
const EVICT_WINDOW: usize = 64;     // deterministic clock-hand scan window
const DECAY_BASE: f32 = 0.9985;     // per-step exponential decay factor for LFU score
const DECAY_LUT_LEN: usize = 2048;

// TP2 scan-prefetch and warm-start retention prior (default ON: SCAN_PF=1, PRIOR=0.6; set 0 to disable).
// Both use existing per-key hit counts (warm-start histogram plus subsequent requests).
pub(super) fn scan_pf() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_EXPERT_SCAN_PF").map_or(true, |v| v != "0"))
}

fn prior_scale() -> f32 {
    static E: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_EXPERT_PRIOR").ok()
        .and_then(|x| x.parse::<f32>().ok())
        .filter(|x| *x >= 0.0 && *x < f32::MAX / 2.0)
        .unwrap_or(0.6))
}

// The 1017 seed has a mean of 2937 hits/key; 1214 starts lower (~627). Keep 1017's calibration
// while allowing fresher hot-lists to scale properly across [0..2.0].
fn prior_denominator(hits: &[u32]) -> f32 {
    let sum = hits.iter().map(|&v| u64::from(v)).sum::<u64>();
    (sum as f64 / (2.0 * hits.len().max(1) as f64)).max(200.0) as f32
}

/// Zero-extra-RAM 80-slot host staging L2 cache inside `stage_bufs` (`DS41_EXPERT_STAGED_L2`, default 1):
/// preserves key tags on unused prefetches and released demand buffers in FIFO/LRU order so repeat misses
/// recover from pinned host RAM in ~0.05 ms instead of re-reading NVMe.
fn staged_l2_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_EXPERT_STAGED_L2").map_or(true, |v| v != "0"))
}

/// Early L+1 prefetch launch inside `begin_verify_split` when current layer has <= 3 cold misses
/// (`DS41_EXPERT_EARLY_PF`, default 1), eliminating the NVMe idle gap while GPU runs hot MoE.
fn early_pf_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| prefetch_s1_on() && std::env::var("DS41_EXPERT_EARLY_PF").map_or(true, |v| v != "0"))
}

// Limit speculative scan reads to the next layer's likely compute window. At 8 GiB/s
// the 8.58 MiB S2 records take about 1 ms each. Never raise a configured limit.
fn scan_budget(lookups: usize, limit: usize) -> usize {
    static SHORT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let short = *SHORT.get_or_init(|| std::env::var("DS41_EXPERT_SCAN_SHORT").ok()
        .and_then(|s| s.parse::<usize>().ok()).unwrap_or(3).min(10));
    scan_budget_for(lookups, limit, short)
}

fn scan_budget_capped(lookups: usize, limit: usize, short: usize, stage_max: usize) -> usize {
    let cap = limit.min(stage_max);
    cap.min(match lookups {
        0 => 0,
        1..=768 => short,
        769..=6144 => 10,
        6145..=24576 => 28,
        _ => cap,
    })
}

fn scan_budget_for(lookups: usize, limit: usize, short: usize) -> usize {
    scan_budget_capped(lookups, limit, short, stage_slots().saturating_sub(8))
}

// One layer has at most 384 distinct misses. Stable in both groups, one
// lookup per key. Keep staged requests first to release their buffers early.
fn staged_first(keys: &mut [usize], mut staged: impl FnMut(usize) -> bool) {
    let mut fresh = [0usize; 384];
    let mut n = 0;
    for i in 0..keys.len() {
        let k = keys[i];
        if staged(k) {
            keys[i - n] = k;
        } else {
            fresh[n] = k;
            n += 1;
        }
    }
    let start = keys.len() - n;
    keys[start..].copy_from_slice(&fresh[..n]);
}

#[cfg(test)]
#[path = "expert_io_tests.rs"]
mod io_tests;

#[cfg(test)]
mod prefetch_tests {
    use super::*;
    #[test]
    fn stages_once_in_stable_order() {
        for n in [0, 1, 2, 80, 384] {
            for mask in [0, 1, 3, 511] {
                let mut keys: Vec<_> = (384..384+n).collect();
                let mut want = keys.clone();
                want.sort_by_key(|k| (k & mask) != 0);
                let mut calls = 0;
                staged_first(&mut keys, |k| {
                    assert_eq!(k, 384 + calls);
                    calls += 1;
                    k & mask == 0
                });
                assert_eq!(calls, n);
                assert_eq!(keys, want);
            }
        }
    }

    #[test]
    fn adaptive_scan_budget_throttles_low_precision_short_prefills_only() {
        // Large prefill chunks (>24576 lookups) always keep full budget
        assert_eq!(adaptive_scan_budget(72, 98304, 0.10, 5), 72);
        // Short/medium prefill throttles smoothly with EMA precision and last_misses
        assert_eq!(adaptive_scan_budget(28, 6600, 0.12, 50), 0);
        assert_eq!(adaptive_scan_budget(28, 6600, 0.25, 50), 7);
        assert_eq!(adaptive_scan_budget(28, 6600, 0.40, 50), 14);
        assert_eq!(adaptive_scan_budget(28, 6600, 0.60, 50), 21);
        assert_eq!(adaptive_scan_budget(28, 6600, 0.85, 50), 28);
        assert_eq!(adaptive_scan_budget(28, 6600, 0.85, 8), 12);
    }

    #[test]
    fn prior_tracks_persisted_counts() {
        assert_eq!(prior_denominator(&[]), 200.0);
        assert_eq!(prior_denominator(&[0; 384]), 200.0);
        assert_eq!(prior_denominator(&[300; 384]), 200.0);
        assert_eq!(prior_denominator(&[600; 384]), 300.0);
        assert_eq!(prior_denominator(&[3000; 384]), 1500.0);
        assert_eq!(prior_denominator(&[1000, 9000]), 2500.0);
        assert_eq!(prior_denominator(&[100_000, 900_000]), 250_000.0);
        assert_eq!(prior_denominator(&[u32::MAX; 15360]), u32::MAX as f32 * 0.5);
    }

    #[test]
    fn bounded_scan_budget() {
        let stage_max = stage_slots() - 8;
        for (size, budget) in [(0, 0), (768, 3), (769, 10), (6144, 10), (6145, 28), (24576, 28), (24577, stage_max)] {
            assert_eq!(scan_budget_for(size, usize::MAX, 3), budget);
        }
        for limit in [0, 1, 3, 25, 80, usize::MAX] {
            let mut prev = 0;
            for rows in [0, 1, 32, 128, 129, 1024, 1025, 4096, 4097, 16384] {
                let n = scan_budget_for(6 * rows, limit, 5);
                assert!(n <= limit && n <= stage_max && n >= prev);
                prev = n;
            }
        }
        // Small stage_slots (e.g. DS41_EXPERT_STAGE_SLOTS=16 -> stage_max=8) must remain bounded & monotonic.
        for sm in [8usize, 16, 28, 72, 184] {
            let mut prev = 0;
            for rows in [0, 1, 32, 128, 129, 1024, 1025, 4096, 4097, 16384] {
                let n = scan_budget_capped(6 * rows, usize::MAX, 5, sm);
                assert!(n <= sm && n >= prev, "stage_max={sm} rows={rows} n={n} prev={prev}");
                prev = n;
            }
        }
    }
}

fn piece_bytes() -> usize {
    static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        let kb: usize = std::env::var("DS41_EXPERT_PIECE_KB").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
        let b = (kb.clamp(256, 4096) << 10) & !(ALIGN - 1);
        b.max(ALIGN)
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ExpertCopyDesc {
    src: u64,
    slot: i32,
    pad: i32,
}

extern "C" {
    fn ds41_scatter_expert_slots(
        descs: *const std::ffi::c_void,
        n: i32,
        w1: *mut std::ffi::c_void,
        s1: *mut std::ffi::c_void,
        w3: *mut std::ffi::c_void,
        s3: *mut std::ffi::c_void,
        w2: *mut std::ffi::c_void,
        s2: *mut std::ffi::c_void,
        bw: usize,
        bs: usize,
        st: *mut std::ffi::c_void,
    ) -> i32;
    fn ds41_scatter_expert_slots_s2(
        descs: *const std::ffi::c_void,
        n: i32,
        w1: *mut std::ffi::c_void,
        d1: *mut std::ffi::c_void,
        c1: *mut std::ffi::c_void,
        w3: *mut std::ffi::c_void,
        d3: *mut std::ffi::c_void,
        c3: *mut std::ffi::c_void,
        w2: *mut std::ffi::c_void,
        d2: *mut std::ffi::c_void,
        c2: *mut std::ffi::c_void,
        bw: usize,
        d1_b: usize,
        c1_b: usize,
        d2_b: usize,
        c2_b: usize,
        layout: i32,
        st: *mut std::ffi::c_void,
    ) -> i32;
    fn ds41_read_expert_piece(fd: i32, dst: *mut std::ffi::c_void, offset: u64, len: usize) -> i32;
    fn ds41_uring_open(path: *const std::ffi::c_char, stride_bytes: usize, piece_bytes: usize, sq_entries: i32) -> *mut std::ffi::c_void;
    fn ds41_uring_register_bufs(ctx: *mut std::ffi::c_void, ptrs: *const *mut std::ffi::c_void, n: i32, len: usize) -> i32;
    fn ds41_uring_submit_page(ctx: *mut std::ffi::c_void, key: u64, buf: *mut std::ffi::c_void, tag: u32, fixed_index: u32) -> i32;
    fn ds41_uring_cancel_tag(ctx: *mut std::ffi::c_void, tag: u32) -> i32;
    fn ds41_uring_flush(ctx: *mut std::ffi::c_void) -> i32;
    fn ds41_uring_poll(ctx: *mut std::ffi::c_void, out_tags: *mut u32, max_out: i32, wait_min_cqe: i32) -> i32;
    fn ds41_uring_poll_prefix(ctx: *mut std::ffi::c_void, tags: *mut u32, max_out: i32, tag: u32,
                              key: u64, buf: *const std::ffi::c_void, len: usize, early: *mut i32) -> i32;
    fn ds41_uring_close(ctx: *mut std::ffi::c_void);
    fn rs_current_stream() -> *mut std::ffi::c_void;
}

// Only the ordered, single-map reduction preserves the complete sum
// when a late page changes which pass a pair belongs to.
fn split_tail() -> usize {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| std::env::var("DS41_EXPERT_SPLIT_TAIL").ok()
        .and_then(|v| v.parse().ok()).filter(|n| (1..=16).contains(n)).unwrap_or(16))
}

fn short_split(lookups: usize, hot: usize, missing: usize, limit: usize) -> bool {
    lookups >= 6 * 1024 && hot >= 16 && (limit..16).contains(&missing)
}

#[cfg(test)]
#[test]
fn short_split_bounds() {
    for n in [0,1,2,8,15,16,17,384] {
        for floor in 1..=16 {
            assert_eq!(short_split(6144,16,n,floor), n != 0 && n < 16 && n >= floor);
            assert!(!short_split(6143,16,n,floor));
            assert!(!short_split(6144,15,n,floor));
        }
    }
}

pub(super) fn union_map() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::model::ordered_split()
        && std::env::var("DS41_EXPERT_UNION").as_deref() == Ok("1"))
}

static HOT_SAVE_SUPPRESS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Prevent offline/diagnostic tools (such as `ds41-golden`) from overwriting persisted `hot_experts.bin`.
pub fn suppress_hot_save() {
    HOT_SAVE_SUPPRESS.store(true, std::sync::atomic::Ordering::Relaxed);
}

fn hot_save_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !HOT_SAVE_SUPPRESS.load(std::sync::atomic::Ordering::Relaxed)
        && *E.get_or_init(|| !coverage::requested() && std::env::var("DS41_EXPERT_HOT_SAVE").map_or(true, |v| v != "0"))
}

/// Whether cold-expert NVMe streaming cache is enabled (`DS41_EXPERT_CACHE=1`).
pub fn enabled() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_EXPERT_CACHE").as_deref() == Ok("1"))
}

/// Whether next-layer router lookahead prefetching is enabled (`DS41_EXPERT_PREFETCH`, default 1 when cache is on).
pub fn prefetch_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_EXPERT_PREFETCH").map_or(true, |v| v != "0"))
}

/// Stage-1 prefetch (from previous layer `s3a` with next layer's `ffn_norm`).
pub fn prefetch_s1_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| prefetch_on() && std::env::var("DS41_EXPERT_PREFETCH_S1").map_or(true, |v| v != "0"))
}

/// Stage-2 refined prefetch (default 0: A/B showed extra per-layer GPU sync outweighed I/O savings).
pub fn prefetch_s2_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| prefetch_on() && std::env::var("DS41_EXPERT_PREFETCH_S2").as_deref() == Ok("1"))
}

/// Split-MoE prefill (run cached hot experts on GPU first while NVMe reads cold experts in parallel).
pub fn split_prefill_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_EXPERT_SPLIT_PREFILL").map_or(true, |v| v != "0"))
}

/// Lossless 2-bit S2 scale compression for the expert cache pool (`DS41_EXPERT_CACHE_S2`, default 1 if s2 store exists).
pub fn cache_s2_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_EXPERT_CACHE_S2").map_or(true, |v| v != "0"))
}

/// Hybrid Linux io_uring (fixed-buffer, decode/verify) + 16-thread pread-pool (prefill) backend
/// (`DS41_EXPERT_IO_URING`, default 1; set 0 for pure pread-pool).
pub fn io_uring_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_EXPERT_IO_URING").map_or(true, |v| v != "0"))
}

/// Online cross-layer co-activation transition prior `P(e_{L+1} | e_L)` fused with router prediction (`DS41_EXPERT_COACT`, default 0).
pub fn coact_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| prefetch_on() && std::env::var("DS41_EXPERT_COACT").map_or(false, |v| v == "1"))
}

fn coact_alpha() -> f32 {
    static A: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *A.get_or_init(|| std::env::var("DS41_EXPERT_COACT_ALPHA").ok().and_then(|v| v.parse().ok()).unwrap_or(0.20))
}

/// Idle-window L+2 lookahead prefetch (`DS41_EXPERT_PREFETCH_L2`, default 0).
pub fn prefetch_l2_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| prefetch_on() && std::env::var("DS41_EXPERT_PREFETCH_L2").map_or(false, |v| v == "1"))
}

/// Conditional idle-only L+2 lookahead prefetch (`DS41_EXPERT_PREFETCH_L2_IDLE`, default 0):
/// only issues high-confidence L+2 misses when L+1 has ZERO misses (never competes with L+1).
pub fn prefetch_l2_idle_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| prefetch_on() && std::env::var("DS41_EXPERT_PREFETCH_L2_IDLE").map_or(false, |v| v == "1"))
}

/// Layer-0 token-embedding direct prefetch (`DS41_EXPERT_PREFETCH_L0`, default 1):
/// prefetches Layer 0 cold experts from CPU token IDs before embed + Engram + L0 Attn run.
pub fn prefetch_l0_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| prefetch_on() && std::env::var("DS41_EXPERT_PREFETCH_L0").map_or(true, |v| v != "0"))
}

/// Scan-resistant prefill probation ring (`DS41_EXPERT_SCAN_RESIST`, default 1):
/// isolates single-touch prefill cold misses in a dedicated probation ring so they never evict hot decode experts.
pub fn scan_resist_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_EXPERT_SCAN_RESIST").map_or(true, |v| v != "0"))
}

fn probation_slots() -> usize {
    static P: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        std::env::var("DS41_EXPERT_PROBATION_SLOTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(256)
    })
}

/// Split-MoE during multi-row speculative verify (`DS41_EXPERT_SPLIT_VERIFY`, default 1; 0 keeps pure graph s3b).
pub fn split_verify_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_EXPERT_SPLIT_VERIFY").map_or(true, |v| v != "0"))
}

/// Minimum verify row count to activate Split-MoE overlap (`DS41_EXPERT_SPLIT_MIN_ROWS`, default 1).
fn split_min_rows() -> i64 {
    static N: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS41_EXPERT_SPLIT_MIN_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1))
}
/// Minimum resident hot experts to trigger Split-MoE overlap (`DS41_EXPERT_SPLIT_MIN_HOT`, default 4).
fn split_min_hot() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS41_EXPERT_SPLIT_MIN_HOT").ok().and_then(|v| v.parse().ok()).unwrap_or(4).max(1))
}
/// Minimum cold NVMe misses to trigger Split-MoE overlap (`DS41_EXPERT_SPLIT_MIN_MISS`, default 1).
fn split_min_miss() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS41_EXPERT_SPLIT_MIN_MISS").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1))
}
/// Energy-weighted & multiplicity-aware LFU touch (`DS41_EXPERT_ENERGY_LFU`, default 1):
/// weights LFU increments by batch multiplicity and squared routing energy sum(w^2) to protect Zipf hot experts.
fn energy_lfu_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_EXPERT_ENERGY_LFU").map_or(true, |v| v != "0"))
}
/// Decayed-LFU windowed eviction inside the probation ring (`DS41_EXPERT_PROB_LFU`, default 1):
/// replaces blind FIFO inside `[main_slots..slots)` so decode-hot experts admitted during prefill are not blindly evicted.
fn prob_lfu_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_EXPERT_PROB_LFU").map_or(true, |v| v != "0"))
}
/// Row-decay & squared-energy prefetch prioritization (`DS41_EXPERT_PREFETCH_ENERGY`, default 1):
/// prioritizes anchor / near-anchor high-energy experts over noisy speculative tail rows.
fn prefetch_energy_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_EXPERT_PREFETCH_ENERGY").map_or(true, |v| v != "0"))
}

/// Logical S3-FIFO tiering + Ghost queue + SpecMD reuse-distance admission (`DS41_EXPERT_S3FIFO`, default 1):
fn s3fifo_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_EXPERT_S3FIFO").map_or(true, |v| v != "0"))
}

/// AdapMoE + FATE layer-wise skew & shallow-layer eviction protection (`DS41_EXPERT_LAYER_PROT`, default 1):
fn layer_prot_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_EXPERT_LAYER_PROT").map_or(true, |v| v != "0"))
}

/// ExpertFlow adaptive confidence gating + per-layer precision EMA + NVMe queue backpressure (`DS41_EXPERT_ADAPT_PF`, default 1):
fn adapt_pf_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_EXPERT_ADAPT_PF").map_or(true, |v| v != "0"))
}

/// MoE-SpeQ early L0 + coact-L1 speculative prefetch (`DS41_EXPERT_EARLY_L0`, default 1):
pub fn early_l0_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| prefetch_l0_on() && std::env::var("DS41_EXPERT_EARLY_L0").map_or(true, |v| v != "0"))
}

/// Prefix-cache coupled hot-expert restoration (`DS41_EXPERT_PCACHE_WARM`, default 1):
pub fn pcache_warm_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| prefetch_on() && std::env::var("DS41_EXPERT_PCACHE_WARM").map_or(true, |v| v != "0"))
}

fn prefetch_min_w() -> f32 {
    static W: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("DS41_EXPERT_PREFETCH_MIN_W").ok().and_then(|v| v.parse().ok()).unwrap_or(0.06))
}

fn prefetch_rank_cap() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("DS41_EXPERT_PREFETCH_RANK_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(8).max(1))
}

fn log_on() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("DS41_EXPERT_CACHE_LOG").as_deref() == Ok("1"))
}

fn io_threads() -> usize {
    std::env::var("DS41_EXPERT_IO_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(12).clamp(1, 32)
}

/// Staging slots (host pinned pool: io_uring fixed buffers / pread staging / staged L2 capacity). Default 80.
fn stage_slots() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("DS41_EXPERT_STAGE_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(80usize).clamp(16, 192))
}

// Prewarm owns a completed batch until its scatter is enqueued. The
// next batch must fit alongside it, including with the smallest pool.
fn warm_batch(slots: usize) -> usize {
    debug_assert!(slots >= 2);
    (slots / 2).min(20)
}

/// io_uring decode/verify prefetch in-flight expert cap (DS41_EXPERT_PREFETCH_MAX_INFLIGHT, default 4, 1..=32).
fn prefetch_max_inflight() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("DS41_EXPERT_PREFETCH_MAX_INFLIGHT").ok().and_then(|v| v.parse().ok()).unwrap_or(4usize).clamp(1, 32))
}

/// Early L+1 prefetch in begin_verify_split when the current layer's pending cold misses are at most this many
/// (DS41_EXPERT_EARLY_PF_MAX, default 3, 0..=384).
fn early_pf_max() -> usize {
    static S: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("DS41_EXPERT_EARLY_PF_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(3usize).clamp(0, 384))
}

fn max_prefetch_experts(verify_rows: i64) -> usize {
    if verify_rows <= 1 {
        std::env::var("DS41_EXPERT_PREFETCH_K1").ok().and_then(|v| v.parse().ok()).unwrap_or(3)
    } else {
        std::env::var("DS41_EXPERT_PREFETCH_KV").ok().and_then(|v| v.parse().ok()).unwrap_or(8)
    }
}

fn mem_available() -> i64 {
    let s = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    s.lines()
        .find(|l| l.starts_with("MemAvailable:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(0)
        * 1024
}

#[derive(Clone, Debug)]
pub struct ExpertsMxMeta {
    pub is_s2: bool,
    pub n_layers: usize,
    pub n_experts: usize,
    pub inter: i64,
    pub dim: i64,
    pub bw: usize,
    pub bs: usize,
    pub d1: usize,
    pub c1: usize,
    pub d2: usize,
    pub c2: usize,
    pub raw1_bytes: usize,
    pub raw3_bytes: usize,
    pub raw2_bytes: usize,
    pub expert_bytes: usize,
    pub stride_bytes: usize,
}

impl ExpertsMxMeta {
    pub fn load(dir: &Path) -> Self {
        let s2_p = dir.join("experts_mx_s2.json");
        if cache_s2_on() && s2_p.exists() {
            let v: serde_json::Value = serde_json::from_reader(
                File::open(&s2_p).unwrap_or_else(|e| panic!("open {}: {e}", s2_p.display())),
            )
            .expect("parse experts_mx_s2.json");
            return Self {
                is_s2: true,
                n_layers: v["n_layers"].as_u64().unwrap() as usize,
                n_experts: v["n_experts"].as_u64().unwrap() as usize,
                inter: v["inter"].as_i64().unwrap(),
                dim: v["dim"].as_i64().unwrap(),
                bw: v["bw"].as_u64().unwrap() as usize,
                bs: 0,
                d1: v["d1"].as_u64().unwrap() as usize,
                c1: v["c1"].as_u64().unwrap() as usize,
                d2: v["d2"].as_u64().unwrap() as usize,
                c2: v["c2"].as_u64().unwrap() as usize,
                raw1_bytes: v["raw1_bytes"].as_u64().unwrap() as usize,
                raw3_bytes: v["raw3_bytes"].as_u64().unwrap() as usize,
                raw2_bytes: v["raw2_bytes"].as_u64().unwrap() as usize,
                expert_bytes: v["expert_bytes"].as_u64().unwrap() as usize,
                stride_bytes: v["stride_bytes"].as_u64().unwrap() as usize,
            };
        }
        let p = dir.join("experts_mx.json");
        let v: serde_json::Value = serde_json::from_reader(
            File::open(&p).unwrap_or_else(|e| panic!("open {}: {e} (run `spark-engine ds41-shard-experts-mx {}` first)", p.display(), dir.display())),
        )
        .expect("parse experts_mx.json");
        Self {
            is_s2: false,
            n_layers: v["n_layers"].as_u64().unwrap() as usize,
            n_experts: v["n_experts"].as_u64().unwrap() as usize,
            inter: v["inter"].as_i64().unwrap(),
            dim: v["dim"].as_i64().unwrap(),
            bw: v["bw"].as_u64().unwrap() as usize,
            bs: v["bs"].as_u64().unwrap() as usize,
            d1: 0,
            c1: 0,
            d2: 0,
            c2: 0,
            raw1_bytes: 0,
            raw3_bytes: 0,
            raw2_bytes: 0,
            expert_bytes: v["expert_bytes"].as_u64().unwrap() as usize,
            stride_bytes: v["stride_bytes"].as_u64().unwrap() as usize,
        }
    }
}

// ---- Multi-thread O_DIRECT I/O Coordinator ----

struct InFlightReq {
    key: usize,
    buf_id: usize,
    buf_ptr: usize,
    is_demand: bool,
    abandoned: bool,
    next_piece: usize,
    in_flight: usize,
    completed_pieces: usize,
}

struct IoState {
    shutdown: bool,
    failed: Option<(usize, usize, i32)>,
    reqs: HashMap<usize, InFlightReq>,
    demand_q: VecDeque<usize>,
    prefetch_q: VecDeque<usize>,
    completed: HashMap<usize, usize>, // key -> buf_id
    freed_abandoned: Vec<usize>,
    prefetch_active: usize,
    max_prefetch_active: usize,
    prefetch_full: bool,
    n_pieces: usize,
}

// A background read error must wake the owner. A panic in only the
// worker would strand the request. Drop the mutex before propagating
// the failure so shutdown can still lock the queue and join all workers.
fn checked_io(g: std::sync::MutexGuard<'_, IoState>) -> std::sync::MutexGuard<'_, IoState> {
    if let Some((key, piece, errno)) = g.failed {
        drop(g);
        panic!("O_DIRECT expert read key={key} piece={piece}: {}", std::io::Error::from_raw_os_error(errno));
    }
    g
}

struct UringCtx(*mut std::ffi::c_void);
unsafe impl Send for UringCtx {}
unsafe impl Sync for UringCtx {}
impl Drop for UringCtx {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { ds41_uring_close(self.0); }
        }
    }
}

struct UringReq {
    buf_id: usize,
    is_demand: bool,
    abandoned: bool,
}

struct UringState {
    ctx: UringCtx,
    in_flight: HashMap<usize, UringReq>,
    buf_key: Vec<Option<usize>>,
    canceling: Vec<bool>,
    canceling_count: usize,
    completed: HashMap<usize, usize>,
}

impl UringState {
    #[inline]
    fn tracks(&self, k: usize) -> bool {
        self.in_flight.contains_key(&k) || self.completed.contains_key(&k)
    }
}

#[derive(Clone, Copy)]
struct StageTag {
    key: usize,
    unclaimed: bool,
}

struct StagingPool {
    handoff: Option<super::bridge::Handoff>,
    free_bufs: VecDeque<(usize, Option<super::kern::Event>)>,
    /// Reusable CUDA events so scatter-fence recording never calls cudaEventCreate/Destroy on the decode hot path.
    free_evs: Vec<super::kern::Event>,
    /// Zero-extra-RAM host staging L2 cache: maps idle `free_bufs` entries that still hold intact expert bytes.
    buf_tag: Vec<Option<StageTag>>,
    skip_limit: usize,
    skipped: u64,
    forecast_hits: u64,
    staged_l2: HashMap<usize, usize>,
    staged_l2_hits: u64,
}

impl StagingPool {
    fn new(n_stage: usize) -> Self {
        let mut free_bufs = VecDeque::with_capacity(n_stage);
        for id in 0..n_stage {
            free_bufs.push_back((id, None));
        }
        Self {
            free_bufs,
            free_evs: Vec::with_capacity(n_stage),
            buf_tag: vec![None; n_stage],
            skip_limit: if staged_l2_on() && std::env::var("DS41_EXPERT_STAGE_KEEP").as_deref() == Ok("1") {
                n_stage / 2
            } else {
                0
            },
            skipped: 0,
            forecast_hits: 0,
            staged_l2: HashMap::with_capacity(n_stage),
            staged_l2_hits: 0,
            handoff: None,
        }
    }

    #[inline]
    fn take_event(&mut self) -> super::kern::Event {
        self.free_evs.pop().unwrap_or_else(super::kern::Event::new)
    }

    #[inline]
    fn recycle_event(&mut self, ev: super::kern::Event) {
        if self.free_evs.len() < self.buf_tag.len() * 2 {
            self.free_evs.push(ev);
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.free_bufs.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.free_bufs.is_empty()
    }

    #[inline]
    fn has_l2(&self, key: usize) -> bool {
        self.staged_l2.contains_key(&key)
    }

    #[inline]
    fn push_free(&mut self, buf_id: usize, key: Option<usize>, ev: Option<super::kern::Event>) {
        if let Some(StageTag { key: old_k, .. }) = self.buf_tag[buf_id].take() {
            if self.staged_l2.get(&old_k) == Some(&buf_id) {
                self.staged_l2.remove(&old_k);
            }
        }
        if staged_l2_on() {
            if let Some(k) = key {
                if let Some(prev_id) = self.staged_l2.insert(k, buf_id) {
                    if prev_id != buf_id && self.buf_tag[prev_id].is_some_and(|tag| tag.key == k) {
                        self.buf_tag[prev_id] = None;
                    }
                }
                self.buf_tag[buf_id] = Some(StageTag { key: k, unclaimed: false });
            }
        }
        self.free_bufs.push_back((buf_id, ev));
    }

    // A prediction which completed but was not consumed is potentially
    // the only copy. Ordinary releases already have a device copy, even
    // when their shared scatter fence is on another member of the batch.
    #[inline]
    fn push_forecast(&mut self, buf_id: usize, key: usize) {
        self.push_free(buf_id, Some(key), None);
        if let Some(tag) = &mut self.buf_tag[buf_id] {
            tag.unclaimed = true;
        }
    }

    #[inline]
    fn push_front_untagged(&mut self, buf_id: usize) {
        if let Some(StageTag { key: old_k, .. }) = self.buf_tag[buf_id].take() {
            if self.staged_l2.get(&old_k) == Some(&buf_id) {
                self.staged_l2.remove(&old_k);
            }
        }
        self.free_bufs.push_front((buf_id, None));
    }

    #[inline]
    fn pop_free_raw(&mut self) -> Option<(usize, Option<super::kern::Event>)> {
        // A FIFO batch carries its fence on the first buffer. Move
        // only a *front* buffer for which all preceding fences have
        // already been consumed. Never pass a fence, even on a hit.
        // Stop before a full turn so ordinary demand always wins.
        if let Some(h) = self.handoff.as_mut() {
            let mut left = self.free_bufs.len().saturating_sub(1);
            while let Some((id, event)) = self.free_bufs.front() {
                let Some(StageTag { key: k, .. }) = self.buf_tag[*id] else { break };
                if !h.future(k) { break; }
                if !h.retain || event.is_some() || left == 0 {
                    h.displaced += 1;
                    break;
                }
                self.free_bufs.rotate_left(1);
                h.rotated += 1;
                left -= 1;
            }
        } else if self.skip_limit != 0 {
            // Bound the search and leave a victim even if all predictions
            // are useful. Rotate only an unfenced front. A batch fence
            // stays ahead of its siblings, and explicit handoffs win.
            let bound = self.skip_limit.min(self.free_bufs.len().saturating_sub(1));
            for _ in 0..bound {
                let Some(&(id, None)) = self.free_bufs.front() else { break };
                if !self.buf_tag[id].is_some_and(|tag| tag.unclaimed) { break; }
                self.free_bufs.rotate_left(1);
                self.skipped += 1;
            }
        }
        let (id, ev) = self.free_bufs.pop_front()?;
        if let Some(StageTag { key: old_k, .. }) = self.buf_tag[id].take() {
            if self.staged_l2.get(&old_k) == Some(&id) {
                self.staged_l2.remove(&old_k);
            }
        }
        Some((id, ev))
    }

    #[inline]
    fn take_staged_l2(&mut self, key: usize) -> Option<usize> {
        if !staged_l2_on() {
            return None;
        }
        let buf_id = self.staged_l2.remove(&key)?;
        let tag = self.buf_tag[buf_id].take();
        if let Some(pos) = self.free_bufs.iter().position(|&(id, _)| id == buf_id) {
            let (_, ev) = self.free_bufs.remove(pos).unwrap();
            // If this buffer carried the batch's H2D fence event, wait so no sibling buffer loses its fence.
            if let Some(e) = ev {
                e.sync();
                self.recycle_event(e);
            }
            self.staged_l2_hits += 1;
            self.forecast_hits += u64::from(tag.is_some_and(|t| t.unclaimed));
            Some(buf_id)
        } else {
            None
        }
    }
}

struct IoCoordinator {
    file: Arc<File>,
    stride_bytes: usize,
    n_pieces: usize,
    uring: Option<UringState>,
    state: Arc<(Mutex<IoState>, Condvar, Condvar)>, // (lock, cv_work, cv_done)
    workers: Vec<std::thread::JoinHandle<()>>,
    pages: Option<pages::Pages>,
    stage_bufs: Vec<PageBuf>,
    stage_ptrs: Vec<usize>,
    pool: StagingPool,
}

impl IoCoordinator {
    fn new(path: &Path, stride_bytes: usize, n_workers: usize, pages: Option<pages::Pages>) -> Self {
        assert_eq!(stride_bytes % ALIGN, 0, "experts_mx.bin stride must be 4 KiB aligned");
        let file = Arc::new(
            OpenOptions::new()
                .read(true)
                .custom_flags(O_DIRECT)
                .open(path)
                .unwrap_or_else(|e| panic!("open O_DIRECT {}: {e}", path.display())),
        );
        let pb = piece_bytes();
        let n_pieces = stride_bytes.div_ceil(pb);
        let n_stage = stage_slots();
        let max_prefetch_active = (n_workers / 2).max(1);
        let mut uring = if io_uring_on() {
            let cpath = std::ffi::CString::new(path.to_str().expect("utf8 path")).unwrap();
            let ctx = unsafe { ds41_uring_open(cpath.as_ptr(), stride_bytes, pb, 1024) };
            if !ctx.is_null() {
                Some(UringState {
                    ctx: UringCtx(ctx),
                    in_flight: HashMap::new(),
                    buf_key: vec![None; n_stage],
                    canceling: vec![false; n_stage],
                    canceling_count: 0,
                    completed: HashMap::new(),
                })
            } else {
                None
            }
        } else {
            None
        };
        let state = Arc::new((
            Mutex::new(IoState {
                shutdown: false,
                failed: None,
                reqs: HashMap::new(),
                demand_q: VecDeque::new(),
                prefetch_q: VecDeque::new(),
                completed: HashMap::new(),
                freed_abandoned: Vec::new(),
                prefetch_active: 0,
                max_prefetch_active,
                prefetch_full: false,
                n_pieces,
            }),
            Condvar::new(),
            Condvar::new(),
        ));
        let mut stage_bufs = Vec::with_capacity(n_stage);
        let mut stage_ptrs = Vec::with_capacity(n_stage);
        if let Some(mapped) = &pages {
            stage_ptrs.extend_from_slice(&mapped.host[..n_stage]);
        }
        // A single mapping gives adjacent fixed buffers the same THP
        // coverage as interior slots. Keep the registered pointers disjoint
        // and publish them only after the last mutable borrow of the arena.
        let arena = std::env::var("DS41_EXPERT_STAGE_ARENA").as_deref() == Ok("1");
        while stage_ptrs.len() < n_stage {
            let count = if arena { n_stage - stage_ptrs.len() } else { 1 };
            let len = stride_bytes.checked_mul(count).expect("expert staging bytes");
            let mut pb = PageBuf::new(len);
            let data = pb.as_mut();
            for off in (0..len).step_by(2 << 20) {
                data[off] = 0;
            }
            let base = data.as_mut_ptr() as usize;
            stage_ptrs.extend((0..count).map(|j| base + j * stride_bytes));
            stage_bufs.push(pb);
        }
        if let Some(ur) = uring.as_mut() {
            let all = pages.as_ref().map_or(&stage_ptrs, |p| &p.host);
            let raw_ptrs: Vec<*mut std::ffi::c_void> = all.iter().map(|&p| p as *mut std::ffi::c_void).collect();
            let reg = unsafe { ds41_uring_register_bufs(ur.ctx.0, raw_ptrs.as_ptr(), raw_ptrs.len() as i32, stride_bytes) };
            eprintln!("[ds41-uring] registered {}x{:.2} MiB fixed buffers: {}", raw_ptrs.len(), stride_bytes as f64 / (1024.0 * 1024.0), if reg > 0 { "ok" } else { "fallback" });
        }
        let mut workers = Vec::new();
        workers.reserve(n_workers);
        for wid in 0..n_workers {
            let st = Arc::clone(&state);
            let f = Arc::clone(&file);
            workers.push(
                std::thread::Builder::new()
                    .name(format!("ds41-exio-{wid}"))
                    .spawn(move || Self::worker_loop(st, f, stride_bytes))
                    .expect("spawn expert I/O worker"),
            );
        }
        Self {
            file, stride_bytes, n_pieces, uring, state, workers, pages, stage_bufs, stage_ptrs,
            pool: StagingPool::new(n_stage),
        }
    }

    fn backend_label(&self) -> &'static str {
        if self.uring.is_some() { "hybrid(uring+pread)" } else { "pread-pool" }
    }

    fn retire_tags(ur: &mut UringState, pool: &mut StagingPool, tags: &[u32]) {
        for &t in tags {
            let buf_id = t as usize;
            if buf_id < ur.canceling.len() && ur.canceling[buf_id] {
                ur.canceling[buf_id] = false;
                ur.canceling_count = ur.canceling_count.saturating_sub(1);
                ur.buf_key[buf_id] = None;
                pool.push_free(buf_id, None, None);
                continue;
            }
            if let Some(k) = ur.buf_key[buf_id].take() {
                if let Some(r) = ur.in_flight.remove(&k) {
                    if r.abandoned {
                        // io_uring CQE completed the full expert read cleanly -> preserve intact bytes in host staging L2!
                        pool.push_forecast(buf_id, k);
                    } else {
                        ur.completed.insert(k, buf_id);
                    }
                } else {
                    pool.push_free(buf_id, None, None);
                }
            }
        }
    }

    // Observe the last demand of a batch without transferring ownership.
    // Earlier completions (including unrelated prefetches) must follow
    // the same retirement path. No cancellation, reuse or handoff can
    // run concurrently while CacheInner is held by this verifier.
    fn wait_up_prefix(&mut self, key: usize) -> Option<usize> {
        const PREFIX: usize = 2 * (2_949_120 + 2304 + 46_080);
        if self.pages.is_some() || self.stride_bytes < 9_000_448 { return None; }
        let ur = self.uring.as_mut()?;
        let req = ur.in_flight.get(&key)?;
        let id = req.buf_id;
        if !req.is_demand || req.abandoned || ur.canceling[id] || ur.buf_key[id] != Some(key) {
            return None;
        }
        let ptr = self.stage_ptrs[id] as *const std::ffi::c_void;
        let mut tags = [0u32; 64];
        loop {
            let mut early = 0;
            let n = unsafe {
                ds41_uring_poll_prefix(ur.ctx.0, tags.as_mut_ptr(), 64, id as u32,
                                      key as u64, ptr, PREFIX, &mut early)
            };
            if n < 0 { return None; }
            Self::retire_tags(ur, &mut self.pool, &tags[..n as usize]);
            if early != 0 {
                assert_eq!(ur.buf_key[id], Some(key));
                return Some(id);
            }
            if n == 0 || ur.buf_key[id].is_none() { return None; }
        }
    }

    fn poll_uring(&mut self, wait_min_cqe: i32) {
        let Some(ur) = self.uring.as_mut() else { return; };
        let mut tags = [0u32; 64];
        loop {
            let n = unsafe { ds41_uring_poll(ur.ctx.0, tags.as_mut_ptr(), 64, wait_min_cqe) };
            Self::retire_tags(ur, &mut self.pool, &tags[..n.max(0) as usize]);
            if n < 64 || wait_min_cqe > 0 {
                break;
            }
        }
    }

    fn worker_loop(st: Arc<(Mutex<IoState>, Condvar, Condvar)>, file: Arc<File>, stride_bytes: usize) {
        let (lk, cv_work, cv_done) = &*st;
        // No worker may continue using descriptors after queue poisoning.
        // Wake the owner before retiring, including after a blocking wait.
        let poisoned = || {
            cv_done.notify_all();
            cv_work.notify_all();
        };
        loop {
            let task = {
                let Ok(mut g) = lk.lock() else { return poisoned() };
                loop {
                    if g.shutdown {
                        return;
                    }
                    let n_pieces = g.n_pieces;
                    // 1. Strict priority: Demand queue first
                    let mut picked: Option<(usize, usize, usize, bool)> = None;
                    while let Some(&k) = g.demand_q.front() {
                        let pop_front;
                        if let Some(r) = g.reqs.get_mut(&k) {
                            if !r.abandoned && r.next_piece < n_pieces {
                                let p = r.next_piece;
                                r.next_piece += 1;
                                r.in_flight += 1;
                                pop_front = r.next_piece >= n_pieces;
                                picked = Some((k, p, r.buf_ptr, false));
                            } else {
                                pop_front = true;
                            }
                        } else {
                            pop_front = true;
                        }
                        if pop_front {
                            g.demand_q.pop_front();
                        }
                        if picked.is_some() {
                            break;
                        }
                    }
                    // 2. Prefetch queue (only when no demand piece queued AND under concurrency cap; prefill allows full throttle)
                    if picked.is_none() && (g.prefetch_full || g.prefetch_active < g.max_prefetch_active) {
                        while let Some(&k) = g.prefetch_q.front() {
                            let pop_front;
                            if let Some(r) = g.reqs.get_mut(&k) {
                                if !r.abandoned && !r.is_demand && r.next_piece < n_pieces {
                                    let p = r.next_piece;
                                    r.next_piece += 1;
                                    r.in_flight += 1;
                                    pop_front = r.next_piece >= n_pieces;
                                    picked = Some((k, p, r.buf_ptr, true));
                                } else {
                                    pop_front = true;
                                }
                            } else {
                                pop_front = true;
                            }
                            if pop_front {
                                g.prefetch_q.pop_front();
                            }
                            if picked.is_some() {
                                g.prefetch_active += 1;
                                break;
                            }
                        }
                    }
                    if let Some(t) = picked {
                        break t;
                    }
                    let Ok(guard) = cv_work.wait(g) else { return poisoned() };
                    g = guard;
                }
            };
            let (key, piece, buf_ptr, was_prefetch) = task;
            let pb = piece_bytes();
            let off = piece * pb;
            let len = pb.min(stride_bytes - off);
            let file_off = (key as u64) * (stride_bytes as u64) + (off as u64);
            use std::os::fd::AsRawFd;
            // The slot remains owned by this request until every disjoint
            // piece retires. No Rust slice aliases the other workers' DMA.
            let dst = (buf_ptr + off) as *mut std::ffi::c_void;
            let rc = unsafe { ds41_read_expert_piece(file.as_raw_fd(), dst, file_off, len) };
            let Ok(mut g) = lk.lock() else { return poisoned() };
            if rc != 0 {
                g.failed.get_or_insert((key, piece, -rc));
                g.shutdown = true;
                cv_done.notify_all();
                cv_work.notify_all();
                return;
            }
            let n_pieces = g.n_pieces;
            if was_prefetch {
                g.prefetch_active -= 1;
            }
            let mut finished_key = false;
            if let Some(r) = g.reqs.get_mut(&key) {
                r.in_flight -= 1;
                r.completed_pieces += 1;
                if r.abandoned {
                    if r.in_flight == 0 {
                        let r = g.reqs.remove(&key).unwrap();
                        g.freed_abandoned.push(r.buf_id);
                        finished_key = true;
                    }
                } else if r.completed_pieces == n_pieces {
                    let r = g.reqs.remove(&key).unwrap();
                    g.completed.insert(r.key, r.buf_id);
                    finished_key = true;
                }
            }
            if finished_key {
                cv_done.notify_all();
            }
            if !g.demand_q.is_empty() || (!g.prefetch_q.is_empty() && (g.prefetch_full || g.prefetch_active < g.max_prefetch_active)) {
                cv_work.notify_one();
            }
        }
    }

    fn reclaim_abandoned(&mut self) {
        let mut g = checked_io(self.state.0.lock().unwrap());
        for id in g.freed_abandoned.drain(..) {
            self.pool.push_free(id, None, None);
        }
    }

    fn try_alloc_buf(&mut self) -> Option<usize> {
        self.reclaim_abandoned();
        let (id, ev) = self.pool.pop_free_raw()?;
        if let Some(e) = ev {
            e.sync();
            self.pool.recycle_event(e);
        }
        Some(id)
    }

    fn submit_locked(&self, g: &mut IoState, key: usize, buf_id: usize, is_demand: bool) {
        let req = InFlightReq {
            key,
            buf_id,
            buf_ptr: self.stage_ptrs[buf_id],
            is_demand,
            abandoned: false,
            next_piece: 0,
            in_flight: 0,
            completed_pieces: 0,
        };
        g.reqs.insert(key, req);
        if is_demand {
            g.demand_q.push_back(key);
        } else {
            g.prefetch_q.push_back(key);
        }
    }

    // After settle and the first scatter, promoted keys come first.
    // Prefetch leaves eight buffers unclaimed. A fresh read cannot use
    // a slot still held for a later layer. With no slots visible, only
    // wait for one response, which can also be an existing promotion.
    fn initial_room(&self) -> usize {
        self.pool.len().max(1)
    }

    fn free_buf_count(&mut self) -> usize {
        if self.uring.is_some() {
            self.poll_uring(0);
        }
        self.reclaim_abandoned();
        self.pool.len()
    }

    // One snapshot for the entire partition. A pread worker can move a key
    // from reqs to completed between comparator calls, invalidating a sort.
    fn prioritize_staged(&self, keys: &mut [usize]) {
        if keys.len() < 2 { return; }
        let g = checked_io(self.state.0.lock().unwrap());
        let has_pread = !g.reqs.is_empty() || !g.completed.is_empty();
        let has_uring = self.uring.as_ref().is_some_and(|ur| !ur.in_flight.is_empty() || !ur.completed.is_empty());
        if has_pread || has_uring {
            staged_first(keys, |k| {
                g.reqs.contains_key(&k)
                    || g.completed.contains_key(&k)
                    || self.uring.as_ref().is_some_and(|ur| ur.tracks(k))
            });
        }
    }

    fn demand_busy(&self) -> bool {
        if self.uring.as_ref().is_some_and(|ur| ur.in_flight.values().any(|r| r.is_demand && !r.abandoned)) {
            return true;
        }
        let g = checked_io(self.state.0.lock().unwrap());
        !g.demand_q.is_empty() || g.reqs.values().any(|r| r.is_demand && !r.abandoned)
    }

    /// Submit predicted misses for a future layer (best-effort; skips if already in flight/completed or no free staging buffer).
    /// Hybrid dispatch: decode/verify (`!full_throttle`) uses low-latency fixed-buf `io_uring`; prefill (`full_throttle`)
    /// uses the 16-thread `pread-pool` to saturate all NVMe submission queues.
    fn enqueue_prefetch(&mut self, keys: &[usize], full_throttle: bool) -> usize {
        if keys.is_empty() {
            return 0;
        }
        if self.uring.is_some() {
            self.poll_uring(0);
        }
        if self.uring.is_some() && !full_throttle {
            self.reclaim_abandoned();
            let max_pf_inflight = prefetch_max_inflight();
            let cur_pf_init = self.uring.as_ref().unwrap().in_flight.values().filter(|r| !r.is_demand).count();
            if cur_pf_init >= max_pf_inflight || self.pool.len() <= 8 {
                return 0;
            }
            let cap = (max_pf_inflight - cur_pf_init).min(self.pool.len() - 8);
            let mut to_submit = Vec::with_capacity(keys.len().min(cap));
            {
                let ur = self.uring.as_ref().unwrap();
                let g = checked_io(self.state.0.lock().unwrap());
                for &k in keys {
                    if to_submit.len() >= cap {
                        break;
                    }
                    if self.pool.has_l2(k)
                        || ur.tracks(k)
                        || to_submit.contains(&k)
                        || g.reqs.contains_key(&k)
                        || g.completed.contains_key(&k)
                    {
                        continue;
                    }
                    to_submit.push(k);
                }
            }
            let mut submitted = 0usize;
            for k in to_submit {
                if self.pool.len() <= 8 {
                    break;
                }
                let (buf_id, ev) = self.pool.pop_free_raw().unwrap();
                if let Some(e) = ev {
                    e.sync();
                    self.pool.recycle_event(e);
                }
                let ptr = self.stage_ptrs[buf_id] as *mut std::ffi::c_void;
                let ur = self.uring.as_mut().unwrap();
                ur.buf_key[buf_id] = Some(k);
                ur.in_flight.insert(k, UringReq { buf_id, is_demand: false, abandoned: false });
                let fixed = self.pages.as_ref().map_or(buf_id as u32, |p| p.index(buf_id));
                unsafe { ds41_uring_submit_page(ur.ctx.0, k as u64, ptr, buf_id as u32, fixed); }
                submitted += 1;
            }
            if submitted > 0 {
                let ur = self.uring.as_ref().unwrap();
                unsafe { ds41_uring_flush(ur.ctx.0); }
            }
            return submitted;
        }
        self.enqueue_pread(keys, full_throttle, None, keys.len()).0
    }

    /// Stage 2 may refine a prediction while stage 1 is in flight *or*
    /// completed on the ring. Both backends share one reservation per key.
    /// Preserve predictions outside the refined layer, including L+2.
    fn refine_prefetch(&mut self, wanted: &[usize], scope: std::ops::Range<usize>) -> (usize, usize, usize, usize) {
        let (n, c, a, d, _) = self.enqueue_pread(wanted, false, Some(scope), wanted.len());
        (n, c, a, d)
    }

    fn enqueue_pread(
        &mut self,
        keys: &[usize],
        full_throttle: bool,
        refine: Option<std::ops::Range<usize>>,
        max_new: usize,
    ) -> (usize, usize, usize, usize, usize) {
        let mut replacements = 0;
        let mut canceled = 0usize;
        let mut abandoned = 0usize;
        let mut dropped = 0usize;
        let mut submitted = 0usize;
        let mut g = checked_io(self.state.0.lock().unwrap());
        for id in g.freed_abandoned.drain(..) {
            self.pool.push_free(id, None, None);
        }
        if let Some(scope) = refine {
            let comp_keys: Vec<usize> = g.completed.keys().copied().collect();
            for k in comp_keys {
                if scope.contains(&k) && !keys.contains(&k) {
                    if let Some(buf_id) = g.completed.remove(&k) {
                        self.pool.push_forecast(buf_id, k);
                        dropped += 1;
                    }
                }
            }
            let mut to_cancel = Vec::new();
            for (&k, r) in g.reqs.iter_mut() {
                if !r.is_demand && !r.abandoned && scope.contains(&k) && !keys.contains(&k) {
                    if r.in_flight == 0 {
                        to_cancel.push(k);
                        canceled += 1;
                    } else {
                        r.abandoned = true;
                        abandoned += 1;
                    }
                }
            }
            for k in to_cancel {
                if let Some(r) = g.reqs.remove(&k) {
                    self.pool.push_free(r.buf_id, None, None);
                }
            }
        } else {
            g.prefetch_full = full_throttle;
        }
        // Apply the quota *after* deduplication, under the same IO
        // lock. A staged key cannot consume a new-read slot. All callers
        // except window refill still pass the full list length.
        for (rank, &k) in keys.iter().enumerate() {
            if submitted == max_new { break; }
            if self.pool.has_l2(k)
                || g.reqs.contains_key(&k)
                || g.completed.contains_key(&k)
                || self.uring.as_ref().is_some_and(|ur| ur.tracks(k))
            {
                continue;
            }
            // Leave at least 8 staging buffers reserved for demand reads so prefetches never starve demand
            if self.pool.len() <= 8 {
                break;
            }
            let (buf_id, ev) = self.pool.pop_free_raw().unwrap();
            if let Some(e) = ev {
                drop(g);
                e.sync();
                self.pool.recycle_event(e);
                g = checked_io(self.state.0.lock().unwrap());
                if g.reqs.contains_key(&k) || g.completed.contains_key(&k) {
                    self.pool.push_front_untagged(buf_id);
                    continue;
                }
            }
            self.submit_locked(&mut g, k, buf_id, false);
            submitted += 1;
            replacements += usize::from(rank >= max_new);
        }
        if submitted > 0 {
            self.state.1.notify_all();
        }
        (submitted, canceled, abandoned, dropped, replacements)
    }

    /// Cancel/abandon all pending prefetches NOT in `needed` (preserving `keep_future_layer` for L+2 lookahead),
    /// promote those IN `needed` to Demand.
    /// Returns `(already_completed_hits, promoted_in_flight, canceled, abandoned, dropped_landed)`.
    fn settle_for_demand(
        &mut self,
        needed: &[usize],
        keep_future_layer: Option<(usize, usize)>, // (target_layer, n_experts)
        step: Option<(usize, usize)>, // layer and lookup count, never verify
    ) -> (Vec<(usize, usize)>, usize, usize, usize, usize) {
        super::bridge::Handoff::enter(&mut self.pool.handoff, step);
        let keep_future = |k: usize| -> bool {
            keep_future_layer.map_or(false, |(tl, ne)| k / ne == tl)
        };
        // Fast O(1) stack bitmap when all `needed` keys lie within a 384-key span (always true for single-layer misses).
        let bm_base = needed.iter().copied().min().unwrap_or(0);
        let mut need_bm = [false; 384];
        // Reserve one response per key, including any promoted reads.
        let mut ready_bm = [false; 384];
        let use_bm = !needed.is_empty() && needed.iter().all(|&k| k - bm_base < 384);
        if use_bm {
            for &k in needed {
                need_bm[k - bm_base] = true;
            }
        }
        let is_needed = |k: usize| -> bool {
            if needed.is_empty() {
                false
            } else if use_bm {
                k >= bm_base && (k - bm_base) < 384 && need_bm[k - bm_base]
            } else {
                needed.contains(&k)
            }
        };
        let mut ready = Vec::new();
        let mut promoted = 0usize;
        let mut canceled = 0usize;
        let mut abandoned = 0usize;
        let mut dropped = 0usize;
        if self.uring.is_some() {
            self.poll_uring(0);
            let ur = self.uring.as_mut().unwrap();
            let comp_keys: Vec<usize> = ur.completed.keys().copied().collect();
            for k in comp_keys {
                if is_needed(k) {
                    let buf_id = ur.completed.remove(&k).unwrap();
                    ready.push((k, buf_id));
                    if use_bm { ready_bm[k - bm_base] = true; }
                } else if !keep_future(k) {
                    let buf_id = ur.completed.remove(&k).unwrap();
                    self.pool.push_forecast(buf_id, k);
                    dropped += 1;
                }
            }
            let mut ur_cancel: Vec<usize> = Vec::new();
            for (&k, r) in ur.in_flight.iter_mut() {
                if is_needed(k) {
                    if !r.is_demand || r.abandoned {
                        r.is_demand = true;
                        r.abandoned = false;
                        promoted += 1;
                    }
                } else if !r.is_demand && !r.abandoned && !keep_future(k) {
                    ur_cancel.push(k);
                }
            }
            if !ur_cancel.is_empty() {
                let mut flushed = false;
                for k in ur_cancel {
                    if let Some(r) = ur.in_flight.remove(&k) {
                        let sent = unsafe { ds41_uring_cancel_tag(ur.ctx.0, r.buf_id as u32) };
                        ur.canceling[r.buf_id] = true;
                        ur.canceling_count += 1;
                        if sent > 0 {
                            canceled += 1;
                            flushed = true;
                        } else {
                            abandoned += 1;
                        }
                    }
                }
                if flushed {
                    unsafe { ds41_uring_flush(ur.ctx.0); }
                }
            }
        }
        let mut g = checked_io(self.state.0.lock().unwrap());
        g.prefetch_full = false;
        for id in g.freed_abandoned.drain(..) {
            self.pool.push_free(id, None, None);
        }
        // 1. Settle completed prefetches
        let comp_keys: Vec<usize> = g.completed.keys().copied().collect();
        for k in comp_keys {
            if is_needed(k) {
                let buf_id = g.completed.remove(&k).unwrap();
                ready.push((k, buf_id));
                if use_bm { ready_bm[k - bm_base] = true; }
            } else if !keep_future(k) {
                let buf_id = g.completed.remove(&k).unwrap();
                // Wrong prediction that landed: keep bytes tagged in host staging L2 (0 extra RAM, no GPU pollution!)
                self.pool.push_forecast(buf_id, k);
                dropped += 1;
            }
        }
        // 2. Settle in-flight prefetches
        let mut to_cancel = Vec::new();
        let mut to_promote = Vec::new();
        let mut outstanding = 0usize;
        for (&k, r) in g.reqs.iter_mut() {
            if is_needed(k) {
                if use_bm { ready_bm[k - bm_base] = true; }
                if !r.is_demand || r.abandoned {
                    r.is_demand = true;
                    r.abandoned = false;
                    if r.next_piece < self.n_pieces {
                        to_promote.push(k);
                    }
                    promoted += 1;
                }
            } else if !r.is_demand && !r.abandoned && !keep_future(k) {
                // No change to io_uring or the ordinary completion
                // queues. After the prefix save, keep only the named
                // pread jobs while demand retains worker priority.
                if self.pool.handoff.as_ref().is_some_and(|h| h.pending(k)) {
                    outstanding += 1;
                    continue;
                }
                if r.in_flight == 0 {
                    to_cancel.push(k);
                    canceled += 1;
                } else {
                    r.abandoned = true;
                    abandoned += 1;
                }
            }
        }
        for k in to_cancel {
            if let Some(r) = g.reqs.remove(&k) {
                self.pool.push_free(r.buf_id, None, None);
            }
        }
        for &k in &to_promote {
            g.demand_q.push_back(k);
        }
        if !to_promote.is_empty() {
            self.state.1.notify_all();
        }
        let slow_pending = if !use_bm && !needed.is_empty() && !self.pool.staged_l2.is_empty() {
            g.reqs.keys().copied().collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        drop(g);
        // Check zero-extra-RAM host staging L2 for any remaining needed keys not already ready or in flight
        if staged_l2_on() && !self.pool.staged_l2.is_empty() {
            for &k in needed {
                let is_ready = if use_bm { ready_bm[k - bm_base] } else { ready.iter().any(|&(rk, _)| rk == k) };
                if is_ready || (!use_bm && slow_pending.contains(&k)) {
                    continue;
                }
                if self.uring.as_ref().is_some_and(|ur| ur.in_flight.contains_key(&k)) {
                    continue;
                }
                if let Some(buf_id) = self.pool.take_staged_l2(k) {
                    ready.push((k, buf_id));
                    if use_bm { ready_bm[k - bm_base] = true; }
                }
            }
        }
        if let Some(h) = self.pool.handoff.as_mut() {
            if log_on() { h.sample(outstanding, needed, &ready); }
        }
        (ready, promoted, canceled, abandoned, dropped)
    }

    /// Blocking read of a batch of demanded keys (size <= available staging buffers) into staging buffers.
    fn fetch_demand_batch(&mut self, keys: &[usize], already_ready: &mut Vec<(usize, usize)>) {
        let pending = self.submit_demand_batch(keys, already_ready);
        self.wait_demand_batch(pending, already_ready);
    }

    /// Submit a batch of demanded keys asynchronously (returns the keys still in flight).
    /// Hybrid dispatch: small decode/verify batches (`new_misses < 12`) use fixed-buf `io_uring`;
    /// large prefill batches (`new_misses >= 12`) use the 16-thread `pread-pool`.
    fn submit_demand_batch(&mut self, keys: &[usize], already_ready: &mut Vec<(usize, usize)>) -> Vec<usize> {
        let mut pending = Vec::new();
        if keys.is_empty() {
            return pending;
        }
        if self.uring.is_some() {
            self.poll_uring(0);
        }
        let mut new_misses = Vec::new();
        {
            let mut g = checked_io(self.state.0.lock().unwrap());
            for id in g.freed_abandoned.drain(..) {
                self.pool.push_free(id, None, None);
            }
            let mut woke_pread = false;
            for &k in keys {
                if let Some(ur) = self.uring.as_mut() {
                    if let Some(buf_id) = ur.completed.remove(&k) {
                        already_ready.push((k, buf_id));
                        continue;
                    }
                    if let Some(r) = ur.in_flight.get_mut(&k) {
                        r.is_demand = true;
                        r.abandoned = false;
                        pending.push(k);
                        continue;
                    }
                }
                if let Some(buf_id) = g.completed.remove(&k) {
                    already_ready.push((k, buf_id));
                    continue;
                }
                if let Some(r) = g.reqs.get_mut(&k) {
                    if !r.is_demand || r.abandoned {
                        r.is_demand = true;
                        r.abandoned = false;
                        if r.next_piece < self.n_pieces {
                            g.demand_q.push_back(k);
                            woke_pread = true;
                        }
                    }
                    pending.push(k);
                    continue;
                }
                new_misses.push(k);
            }
            if woke_pread {
                self.state.1.notify_all();
            }
        }
        if new_misses.is_empty() {
            return pending;
        }
        // Check zero-extra-RAM host staging L2 before issuing NVMe reads
        if staged_l2_on() && !self.pool.staged_l2.is_empty() {
            let mut still = Vec::with_capacity(new_misses.len());
            for k in new_misses {
                if let Some(buf_id) = self.pool.take_staged_l2(k) {
                    already_ready.push((k, buf_id));
                } else {
                    still.push(k);
                }
            }
            new_misses = still;
            if new_misses.is_empty() {
                return pending;
            }
        }
        let use_uring = self.uring.is_some() && new_misses.len() < uring_max_misses();
        if use_uring {
            let mut submitted = 0usize;
            for k in new_misses {
                let buf_id = loop {
                    if let Some((id, ev)) = self.pool.pop_free_raw() {
                        if let Some(e) = ev {
                            e.sync();
                            self.pool.recycle_event(e);
                        }
                        break id;
                    }
                    self.reclaim_abandoned();
                    if !self.pool.is_empty() {
                        continue;
                    }
                    let uring_busy = { let ur = self.uring.as_ref().unwrap(); !ur.in_flight.is_empty() || ur.canceling_count > 0 };
                    if uring_busy {
                        let ur = self.uring.as_ref().unwrap();
                        unsafe { ds41_uring_flush(ur.ctx.0); }
                        self.poll_uring(1);
                    } else {
                        let mut g = checked_io(self.state.0.lock().unwrap());
                        for id in g.freed_abandoned.drain(..) {
                            self.pool.push_free(id, None, None);
                        }
                        if self.pool.is_empty() {
                            self.state.1.notify_all();
                            assert!(!g.reqs.is_empty(), "hybrid staging pool exhausted with no in-flight I/O");
                            drop(checked_io(self.state.2.wait(g).unwrap()));
                        }
                    }
                };
                let ptr = self.stage_ptrs[buf_id] as *mut std::ffi::c_void;
                let ur = self.uring.as_mut().unwrap();
                ur.buf_key[buf_id] = Some(k);
                ur.in_flight.insert(k, UringReq { buf_id, is_demand: true, abandoned: false });
                let fixed = self.pages.as_ref().map_or(buf_id as u32, |p| p.index(buf_id));
                unsafe { ds41_uring_submit_page(ur.ctx.0, k as u64, ptr, buf_id as u32, fixed); }
                pending.push(k);
                submitted += 1;
            }
            if submitted > 0 {
                let ur = self.uring.as_ref().unwrap();
                unsafe { ds41_uring_flush(ur.ctx.0); }
            }
            return pending;
        }
        let mut g = checked_io(self.state.0.lock().unwrap());
        for k in new_misses {
            let buf_id = loop {
                if let Some((id, ev)) = self.pool.pop_free_raw() {
                    if let Some(e) = ev {
                        drop(g);
                        e.sync();
                        self.pool.recycle_event(e);
                        g = checked_io(self.state.0.lock().unwrap());
                    }
                    break id;
                }
                for id in g.freed_abandoned.drain(..) {
                    self.pool.push_free(id, None, None);
                }
                if !self.pool.is_empty() {
                    continue;
                }
                if self.uring.as_ref().is_some_and(|ur| !ur.in_flight.is_empty() || ur.canceling_count > 0) {
                    drop(g);
                    {
                        let ur = self.uring.as_ref().unwrap();
                        unsafe { ds41_uring_flush(ur.ctx.0); }
                    }
                    self.poll_uring(1);
                    g = checked_io(self.state.0.lock().unwrap());
                    continue;
                }
                self.state.1.notify_all();
                assert!(!g.reqs.is_empty(), "expert_cache staging pool exhausted with no in-flight I/O");
                g = checked_io(self.state.2.wait(g).unwrap());
            };
            self.submit_locked(&mut g, k, buf_id, true);
            pending.push(k);
            self.state.1.notify_one();
        }
        if !pending.is_empty() {
            self.state.1.notify_all();
        }
        pending
    }

    fn wait_demand_batch(&mut self, mut pending: Vec<usize>, already_ready: &mut Vec<(usize, usize)>) {
        while !pending.is_empty() {
            if self.uring.is_some() {
                self.poll_uring(0);
                let ur = self.uring.as_mut().unwrap();
                let mut i = 0;
                while i < pending.len() {
                    let k = pending[i];
                    if let Some(buf_id) = ur.completed.remove(&k) {
                        already_ready.push((k, buf_id));
                        pending.swap_remove(i);
                    } else {
                        i += 1;
                    }
                }
            }
            if pending.is_empty() {
                break;
            }
            let wait_uring = self.uring.as_ref().is_some_and(|ur| pending.iter().any(|k| ur.in_flight.contains_key(k)));
            let mut g = checked_io(self.state.0.lock().unwrap());
            let mut i = 0;
            while i < pending.len() {
                let k = pending[i];
                if let Some(buf_id) = g.completed.remove(&k) {
                    already_ready.push((k, buf_id));
                    pending.swap_remove(i);
                } else {
                    i += 1;
                }
            }
            if pending.is_empty() {
                break;
            }
            if wait_uring {
                drop(g);
                self.poll_uring(1);
            } else {
                drop(checked_io(self.state.2.wait(g).unwrap()));
            }
        }
    }

    /// Streaming wait: drains all currently completed experts in `pending` into `already_ready`,
    /// blocking only until at least one complete expert finishes (eliminating head-of-line wave barriers).
    fn wait_some_demand(&mut self, pending: &mut Vec<usize>, already_ready: &mut Vec<(usize, usize)>) {
        let start_len = already_ready.len();
        while !pending.is_empty() && already_ready.len() == start_len {
            if self.uring.is_some() {
                self.poll_uring(0);
                let ur = self.uring.as_mut().unwrap();
                let mut i = 0;
                while i < pending.len() {
                    let k = pending[i];
                    if let Some(buf_id) = ur.completed.remove(&k) {
                        already_ready.push((k, buf_id));
                        pending.swap_remove(i);
                    } else {
                        i += 1;
                    }
                }
            }
            {
                let mut g = checked_io(self.state.0.lock().unwrap());
                for id in g.freed_abandoned.drain(..) {
                    self.pool.push_free(id, None, None);
                }
                let mut i = 0;
                while i < pending.len() {
                    let k = pending[i];
                    if let Some(buf_id) = g.completed.remove(&k) {
                        already_ready.push((k, buf_id));
                        pending.swap_remove(i);
                    } else {
                        i += 1;
                    }
                }
                if already_ready.len() > start_len || pending.is_empty() {
                    break;
                }
                let wait_uring = self.uring.as_ref().is_some_and(|ur| pending.iter().any(|k| ur.in_flight.contains_key(k)));
                if wait_uring {
                    drop(g);
                    self.poll_uring(1);
                } else {
                    drop(checked_io(self.state.2.wait(g).unwrap()));
                }
            }
        }
    }

    fn record_event(&mut self) -> super::kern::Event {
        let ev = self.pool.take_event();
        ev.record();
        ev
    }

    fn record_event_on(&mut self, stream: *mut std::ffi::c_void) -> super::kern::Event {
        let ev = self.pool.take_event();
        ev.record_on(stream);
        ev
    }

    fn recycle_event(&mut self, ev: super::kern::Event) {
        self.pool.recycle_event(ev);
    }

    fn release_bufs(&mut self, buf_ids: &[usize], ev: super::kern::Event) {
        let mut ev = Some(ev);
        for &id in buf_ids {
            if let Some(p) = &mut self.pages { p.release(id, None); }
            self.pool.push_free(id, None, ev.take());
        }
        if let Some(e) = ev {
            self.pool.recycle_event(e);
        }
    }

    /// Release demand/decode staging buffers while preserving their key tags in the 80-slot host staging L2 cache.
    fn release_bufs_tagged(&mut self, items: &[(usize, usize)], ev: super::kern::Event) {
        let mut ev = Some(ev);
        for &(k, id) in items {
            let tag = self.pages.as_mut().map_or(Some(k), |p| p.release(id, Some(k)));
            self.pool.push_free(id, tag, ev.take());
        }
        if let Some(e) = ev {
            self.pool.recycle_event(e);
        }
    }
}

// One disk batch can be in flight while the preceding batch is being
// scattered. The caller returns the previous batch (with its device
// fence, if any) before calling next again.
struct WarmReads<'a> {
    chunks: std::slice::Chunks<'a, usize>,
    pending: Vec<usize>,
    ready: Vec<(usize, usize)>,
    current: Vec<(usize, usize)>,
}

impl<'a> WarmReads<'a> {
    fn new(io: &mut IoCoordinator, keys: &'a [usize]) -> Self {
        let n = warm_batch(io.stage_ptrs.len());
        let mut chunks = keys.chunks(n);
        let mut ready = Vec::with_capacity(n);
        let pending = io.submit_demand_batch(chunks.next().unwrap_or(&[]), &mut ready);
        Self { chunks, pending, ready, current: Vec::with_capacity(n) }
    }

    fn next(&mut self, io: &mut IoCoordinator) -> Option<&[(usize, usize)]> {
        if self.ready.is_empty() && self.pending.is_empty() { return None; }
        std::mem::swap(&mut self.ready, &mut self.current);
        self.ready.clear();
        io.wait_demand_batch(std::mem::take(&mut self.pending), &mut self.current);
        if let Some(batch) = self.chunks.next() {
            self.pending = io.submit_demand_batch(batch, &mut self.ready);
        }
        self.current.sort_unstable_by_key(|&(k, _)| k);
        Some(&self.current)
    }
}

impl Drop for IoCoordinator {
    fn drop(&mut self) {
        self.uring = None;
        {
            // Do not abort with a second panic during owner unwinding.
            // A poisoned queue may be shut down, never used for reads.
            let mut g = self.state.0.lock().unwrap_or_else(|err| err.into_inner());
            g.shutdown = true;
            self.state.1.notify_all();
            self.state.2.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
        let _ = &self.stage_bufs;
    }
}

// ---- Lightweight Cross-Layer Co-Activation Table P(e_{L+1} | e_L) ----

const COACT_K: usize = 8;

struct CoactTable {
    n_layers: usize,
    n_experts: usize,
    /// For each `(layer, expert)` in `0..(n_layers-1)*n_experts`, top-8 `(next_expert, count)` pairs.
    entries: Vec<[(u16, u16); COACT_K]>,
    prev_layer: Option<usize>,
    prev_active: Vec<usize>,
    path: Option<PathBuf>,
}

impl CoactTable {
    fn load_or_new(dir: &Path, n_layers: usize, n_experts: usize) -> Self {
        let total = n_layers.saturating_sub(1) * n_experts;
        let path = dir.join("coact_table.bin");
        let mut entries = vec![[(0u16, 0u16); COACT_K]; total];
        if let Ok(bytes) = std::fs::read(&path) {
            if bytes.len() == total * COACT_K * 4 {
                for (i, slot) in entries.iter_mut().enumerate() {
                    let base = i * COACT_K * 4;
                    for j in 0..COACT_K {
                        let o = base + j * 4;
                        let e = u16::from_le_bytes([bytes[o], bytes[o + 1]]);
                        let c = u16::from_le_bytes([bytes[o + 2], bytes[o + 3]]);
                        slot[j] = (e, c);
                    }
                }
            }
        }
        Self { n_layers, n_experts, entries, prev_layer: None, prev_active: Vec::new(), path: Some(path) }
    }

    fn save(&self) {
        let Some(path) = &self.path else { return; };
        let tmp = path.with_extension("bin.tmp");
        let mut bytes = Vec::with_capacity(self.entries.len() * COACT_K * 4);
        for slot in &self.entries {
            for &(e, c) in slot {
                bytes.extend_from_slice(&e.to_le_bytes());
                bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        if std::fs::write(&tmp, &bytes).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }

    /// Observe `cur_active` on `layer` (only updates during decode/verify where `cur_active.len() <= 64`).
    fn observe(&mut self, layer: usize, cur_active: &[usize]) {
        if !coact_on() || cur_active.len() > 64 {
            self.prev_layer = None;
            return;
        }
        if let Some(pl) = self.prev_layer {
            if pl + 1 == layer && pl + 1 < self.n_layers && !self.prev_active.is_empty() && self.prev_active.len() <= 64 {
                let ne = self.n_experts;
                // Cap cross-product work on large verify batches so CPU cost stays < 3 us!
                let src_lim = self.prev_active.len().min(16);
                let dst_lim = cur_active.len().min(16);
                for &pe in &self.prev_active[..src_lim] {
                    let row = &mut self.entries[pl * ne + pe];
                    for &ce in &cur_active[..dst_lim] {
                        let ce16 = ce as u16;
                        let mut found = false;
                        let mut min_idx = 0usize;
                        let mut min_c = u16::MAX;
                        for (j, &(e, c)) in row.iter().enumerate() {
                            if c > 0 && e == ce16 {
                                row[j].1 = c.saturating_add(1);
                                if row[j].1 >= 4096 {
                                    for item in row.iter_mut() { item.1 >>= 1; }
                                }
                                found = true;
                                break;
                            }
                            if c < min_c {
                                min_c = c;
                                min_idx = j;
                            }
                        }
                        if !found {
                            if min_c == 0 {
                                row[min_idx] = (ce16, 1);
                            } else if row[min_idx].1 > 0 {
                                // Frequent-items SpaceSaving decrement-or-replace
                                row[min_idx].1 -= 1;
                                if row[min_idx].1 == 0 {
                                    row[min_idx] = (ce16, 1);
                                }
                            }
                        }
                    }
                }
            }
        }
        self.prev_layer = Some(layer);
        self.prev_active.clear();
        self.prev_active.extend_from_slice(cur_active);
    }

    /// Add normalized co-activation boost to `scores[e_next]` for uncached experts of `layer + 1`.
    fn boost_next(&self, layer: usize, cur_active: &[usize], scores: &mut [f32; 384], cands: &mut Vec<usize>, slot_of_key: &[i32]) {
        if !coact_on() || layer + 1 >= self.n_layers || cur_active.is_empty() || cur_active.len() > 64 {
            return;
        }
        let alpha = coact_alpha();
        if alpha <= 0.0 {
            return;
        }
        let ne = self.n_experts;
        let nbase = (layer + 1) * ne;
        let mut raw_boost = [0.0f32; 384];
        let mut max_b = 0.0f32;
        for &pe in cur_active.iter().take(24) {
            let row = &self.entries[layer * ne + pe];
            let sum_c: u32 = row.iter().map(|&(_, c)| c as u32).sum();
            if sum_c < 8 {
                continue;
            }
            let inv = 1.0 / (sum_c as f32);
            for &(e16, c) in row {
                if c >= 2 {
                    let eu = e16 as usize;
                    if eu < ne && slot_of_key[nbase + eu] < 0 {
                        let b = (c as f32) * inv;
                        raw_boost[eu] += b;
                        if raw_boost[eu] > max_b {
                            max_b = raw_boost[eu];
                        }
                    }
                }
            }
        }
        if max_b <= 0.0 {
            return;
        }
        let scale = alpha / max_b;
        for eu in 0..ne {
            if raw_boost[eu] > 0.0 {
                let add = raw_boost[eu] * scale;
                // Boost router candidates, or promote very strong co-activations (>= 0.65 * alpha) directly
                if scores[eu] > 0.0 || add >= alpha * 0.65 {
                    if scores[eu] == 0.0 {
                        cands.push(eu);
                    }
                    scores[eu] += add;
                }
            }
        }
    }
}

enum PoolStorage {
    Raw {
        w1: Tensor, s1: Tensor,
        w3: Tensor, s3: Tensor,
        w2: Tensor, s2: Tensor,
    },
    S2 {
        w1: Tensor, d1: Tensor, c1: Tensor, r1: Tensor,
        w3: Tensor, d3: Tensor, c3: Tensor, r3: Tensor,
        w2: Tensor, d2: Tensor, c2: Tensor, r2: Tensor,
    },
}

// ---- Global GPU Expert Cache ----

pub struct ExpertCacheStats {
    pub calls: u64,
    pub total_lookups: u64,
    pub cache_hits: u64,
    pub demand_misses: u64,
    pub prefetch_issued: u64,
    pub prefetch_landed_hits: u64,
    pub prefetch_promoted: u64,
    pub prefetch_canceled: u64,
    pub prefetch_abandoned: u64,
    pub prefetch_dropped: u64,
    pub io_wait_us: u64,
    short_tails: [u64; 16],
    window_replacements: u64,
    // Exclude priming. Count launch coverage, not elapsed time saved.
    installed_experts: u64,
    prefix_batches: u64,
    prefix_experts: u64,
}

// Runs on the scheduler thread on both ranks. Nesting is permitted
// during priming and the flag is always restored before a request.
thread_local! { static SYNTHETIC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
pub(super) struct Priming(bool, std::marker::PhantomData<std::rc::Rc<()>>);
pub(super) fn priming()->Priming {
    Priming(SYNTHETIC.with(|f| f.replace(true)), std::marker::PhantomData)
}
impl Drop for Priming {
    fn drop(&mut self) { SYNTHETIC.with(|f| f.set(self.0)); }
}
#[test]
fn priming_scoped() {
    assert!(!SYNTHETIC.with(|f| f.get()));
    {
        let _step=priming();
        { let _inner=priming(); }
        assert!(SYNTHETIC.with(|f| f.get()));
        assert!(!std::thread::spawn(|| SYNTHETIC.with(|f| f.get())).join().unwrap());
    }
    assert!(!SYNTHETIC.with(|f| f.get()));
}

impl CacheInner {
    fn synthetic(&self)->bool {
        self.admission.as_ref().is_some_and(|a| a.isolated()) && SYNTHETIC.with(|f| f.get())
    }

    // Reserve the same physical locations on both ranks before asking the
    // IO coordinator which subset is ready. Publish a new mapping only in
    // the corresponding existing scatter path, after taking its slot.
    fn plan_misses(&mut self, layer:usize, unique:&[usize], misses:&[usize],
                   counts:Option<&[u32;384]>, lookups:usize) {
        if let Some(p) = self.bridge_patterns.as_mut() {
            p.observe(layer, lookups, unique);
        }
        let Some(a) = self.admission.as_mut() else { return };
        let ne = self.slot_shadow[layer].len();
        a.set_synthetic(SYNTHETIC.with(|f| f.get()));
        a.observe(layer,unique,counts,lookups);
        if let Some(d) = self.deferred.as_mut().filter(|d| d.clustered()) {
            assert!(misses.is_empty());
            d.replay(a,layer,unique,self.pin_gen);
            return;
        }
        if let Some(d) = &self.deferred {
            d.prepare(a, misses, &mut self.pin_stamp, self.pin_gen);
        } else if !misses.is_empty() && self.free_slots.is_empty() {
            a.prepare_scan(&self.slot_of_key, self.key_of_slot.len());
        }
        debug_assert!(misses.windows(2).all(|v| v[0] < v[1]));
        for &k in misses {
            let slot = match self.deferred.as_mut() {
                Some(d) => d.reserve(a,k,&self.key_of_slot,&mut self.pin_stamp,self.pin_gen),
                None => a.reserve(k,&mut self.free_slots,&self.key_of_slot,
                                  &mut self.pin_stamp,self.pin_gen),
            };
            let old = self.key_of_slot[slot];
            if old >= 0 {
                let prev = old as usize;
                self.slot_of_key[prev] = -1;
                self.slot_shadow[prev/ne][prev%ne] = -1;
                self.invalidated[prev/ne].set(true);
                self.key_of_slot[slot] = -1;
                if self.slot_tier[slot]==0 {
                    self.prob_count=self.prob_count.saturating_sub(1);
                }
            }
            self.slot_tier[slot]=1;
        }
        if let Some(n) = self.deferred.as_deref().and_then(admission::Deferred::finished) {
            eprintln!("[ds41-retention] deferred placement complete, {n} demand repairs");
            self.deferred = None;
        }
    }

    // Release the temporary layout before an early GPU hit pass,
    // a real lookup, or a miss in any synthetic scan. A key can
    // survive the switch only if its actual slot is still canonical.
    fn leave_cluster(&mut self) {
        let Some(d) = self.deferred.as_mut().filter(|d| d.clustered()) else { return };
        let shadow = &mut self.slot_shadow;
        let invalidated = &self.invalidated;
        let (calls, holes) = d.reconcile(&mut self.slot_of_key, &mut self.key_of_slot, |k| {
            shadow[k / 384][k % 384] = -1;
            invalidated[k / 384].set(true);
        });
        eprintln!("[ds41-retention] startup group ended after {calls} calls, {holes} deferred reads");
        if holes == 0 { self.deferred = None; }
    }

    fn note_access(&mut self, layer: usize, ids: &[usize], scan: bool) {
        if let Some(d) = self.deferred.as_ref().filter(|d| d.clustered()) {
            if !d.covered(layer, ids, &self.slot_of_key, scan && self.synthetic()) {
                self.leave_cluster();
            }
        }
        self.stats.calls += 1;
        if self.stats.calls % 4096 == 0 && prior_scale() > 0.0 {
            self.prior_denom = prior_denominator(&self.key_hits);
            if log_on() {
                eprintln!("[ds41-excache] calls={} prior_denom={:.2}", self.stats.calls, self.prior_denom);
            }
        }
    }
}

struct CacheInner {
    bridge_patterns: Option<Box<super::bridge::Patterns>>,
    admission: Option<admission::Admission>,
    deferred: Option<Box<admission::Deferred>>,
    forecast: Option<forecast::Forecast>,
    io: IoCoordinator,
    scan_lookups: usize,
    prior_denom: f32,
    slot_of_key: Vec<i32>,
    key_of_slot: Vec<i32>,
    slot_score: Vec<f32>,
    slot_stamp: Vec<u64>,
    pin_stamp: Vec<u64>,
    /// S3-FIFO logical tier per slot: 0 = probation (small queue), 1 = main (protected)
    slot_tier: Vec<u8>,
    prob_count: usize,
    prob_cap: usize,
    /// Ghost queue & SpecMD reuse-distance trackers per global expert key
    ghost_clock: Vec<u64>,
    last_seen: Vec<u64>,
    reuse_ema: Vec<f32>,
    /// AdapMoE + FATE per-layer miss EMA & eviction protection weight
    layer_miss_ema: Vec<f32>,
    mean_miss_ema: f32,
    layer_prot: Vec<f32>,
    /// ExpertFlow per-layer online prefetch precision EMA (decode/verify)
    pf_prec_ema: Vec<f32>,
    /// Per-layer online prefill scan-prefetch precision EMA
    pf_scan_prec_ema: Vec<f32>,
    /// Last layer's prefill miss count (bounds speculative scan prefetch on short/medium chunks)
    last_scan_misses: usize,
    free_slots: Vec<i32>,
    clock: u64,
    pin_gen: u64,
    evict_cursor: usize,
    prob_cursor: usize,
    decay_lut: Vec<f32>,
    /// Ring of PageBufs holding `ExpertCopyDesc` arrays for async GPU scatter launches
    desc_ring: Vec<PageBuf>,
    desc_events: Vec<Option<super::kern::Event>>,
    desc_cur: usize,
    /// Logical membership. Victims can invalidate another layer between uploads.
    slot_shadow: Vec<Vec<i32>>,
    // Protected by the owning CacheInner mutex. Normal demand execution
    // does not read an evicted slot. Early issue needs an exact snapshot.
    invalidated: Vec<std::cell::Cell<bool>>,
    /// Cumulative hit counts per `(layer, expert)` persisted to `hot_experts.bin` for instant warm restarts
    key_hits: Vec<u32>,
    /// Online cross-layer co-activation transition table `P(e_{L+1} | e_L)`
    coact: CoactTable,
    stats: ExpertCacheStats,
}

/// Dedicated non-blocking CUDA stream for overlapping cold-expert weight scatters with Pass 1 (HOT) compute.
struct ScatterStream {
    stream: *mut std::ffi::c_void,
    start_ev: *mut std::ffi::c_void,
    done_ev: *mut std::ffi::c_void,
}
unsafe impl Send for ScatterStream {}
unsafe impl Sync for ScatterStream {}
impl ScatterStream {
    fn new() -> Self {
        let mut stream = std::ptr::null_mut();
        let mut start_ev = std::ptr::null_mut();
        let mut done_ev = std::ptr::null_mut();
        assert_eq!(unsafe { cudaStreamCreateWithFlags(&mut stream, 1) }, 0, "scatter stream create");
        assert_eq!(unsafe { cudaEventCreateWithFlags(&mut start_ev, 2) }, 0, "scatter start_ev create");
        assert_eq!(unsafe { cudaEventCreateWithFlags(&mut done_ev, 2) }, 0, "scatter done_ev create");
        Self { stream, start_ev, done_ev }
    }
    /// Order `scatter_stream` after all prior main-stream work (previous layer's MoE) BEFORE Pass 1 (HOT) launches.
    fn fork_from_main(&self) {
        unsafe {
            assert_eq!(cudaEventRecord(self.start_ev, rs_current_stream()), 0, "scatter start_ev record");
            assert_eq!(cudaStreamWaitEvent(self.stream, self.start_ev, 0), 0, "scatter stream wait start");
        }
    }
    /// Order main-stream Pass 2 (COLD) after all cold-expert scatters queued on `scatter_stream`.
    fn join_to_main(&self) {
        unsafe {
            assert_eq!(cudaEventRecord(self.done_ev, self.stream), 0, "scatter done_ev record");
            assert_eq!(cudaStreamWaitEvent(rs_current_stream(), self.done_ev, 0), 0, "main stream wait scatter");
        }
    }
}
impl Drop for ScatterStream {
    fn drop(&mut self) {
        unsafe {
            let _ = cudaEventDestroy(self.start_ev);
            let _ = cudaEventDestroy(self.done_ev);
            let _ = cudaStreamDestroy(self.stream);
        }
    }
}

pub struct ExpertCache {
    prompts: bool,
    /// Already verified and agreed by all ranks. Bind the table that
    /// actually loaded, not the pathname of an optional input.
    pub(super) retention_digest: Option<[u8; 32]>,
    pub meta: ExpertsMxMeta,
    pub slots: usize,
    pub main_slots: usize,
    pub dev: Device,
    /// Global GPU pool storage (Raw E8M0 scales or lossless 2-bit S2 scales)
    pool: PoolStorage,
    // Constant for this pool and all scatter launches, including prewarm.
    up_layout: super::kern::UpLayout,
    /// Per-layer device `slot_of_e` `[n_experts]` Int32 (fixed address for CUDA graphs!)
    slot_devs: Vec<Tensor>,
    /// Only unordered or legacy calls require a separate cold table.
    cold_dev: Tensor,
    /// Slot + address planes used only by the fused S2 arrival path.
    fill_dev: Option<Tensor>,
    inner: Mutex<CacheInner>,
    hot_path: Option<PathBuf>,
    /// Precomputed Layer-0 token_id -> (top6 expert ids, quantized u8 weights) for zero-GPU-cost L0 prefetch
    l0_table: std::sync::OnceLock<Vec<([u16; 6], [u8; 6])>>,
    /// Side CUDA stream overlapping cold-expert weight scatters with Pass 1 (HOT) GEMMs during Split-MoE prefill
    scatter_st: ScatterStream,
}

// One startup transfer. Each field is a small integer with an exact
// FP32 representation. Send all 256 digest bits as 16 single-writer
// u16 fields. A separate presence bit also covers an all-zero digest.
const PLACEMENT_COLS: usize = 20;
fn placement_row(slots: usize, flags: u32, mapped: usize, digest: Option<&[u8; 32]>) -> [f32; PLACEMENT_COLS] {
    let mut row = [0.; PLACEMENT_COLS];
    row[0] = slots as f32;
    row[1] = flags as f32;
    row[2] = mapped as f32;
    if let Some(bytes) = digest {
        row[3] = 1.;
        for (dst, pair) in row[4..].iter_mut().zip(bytes.chunks_exact(2)) {
            *dst = u16::from_le_bytes([pair[0], pair[1]]) as f32;
        }
    }
    row
}

fn agree_capacity(rows: &[f32], world: usize) -> (usize, Vec<usize>) {
    assert!(world > 0 && rows.len() == PLACEMENT_COLS * world);
    let mut budgets = Vec::with_capacity(world);
    for (rank, row) in rows.chunks_exact(PLACEMENT_COLS).enumerate() {
        assert_eq!(&row[1..3], &rows[1..3],
            "DS41 expert placement mismatch between rank 0 and rank {rank} (flags, mapped)");
        assert!(row[3..] == rows[3..PLACEMENT_COLS],
            "DS41 retention table mismatch between rank 0 and rank {rank}");
        budgets.push(row[0] as usize);
    }
    (*budgets.iter().min().unwrap(), budgets)
}

#[test]
fn placement_agrees_independently_of_local_capacity() {
    let rows = [placement_row(10240, 2047, 0, None), placement_row(9984, 2047, 0, None)].concat();
    assert_eq!(agree_capacity(&rows, 2), (9984, vec![10240, 9984]));
    for i in 0..11 {
        let mut bad = rows.clone();
        bad[PLACEMENT_COLS + 1] -= (1 << i) as f32;
        assert!(std::panic::catch_unwind(|| agree_capacity(&bad, 2)).is_err());
    }
    let bad = [placement_row(9984, 12, 2048, None), placement_row(9984, 12, 0, None)].concat();
    assert!(std::panic::catch_unwind(|| agree_capacity(&bad, 2)).is_err());
    assert!(std::panic::catch_unwind(|| agree_capacity(&rows[..PLACEMENT_COLS], 2)).is_err());
}

#[test]
fn retention_agrees_on_presence_and_all_digest_bytes() {
    let a = placement_row(10240, 15, 0, Some(&[255; 32]));
    let b = placement_row(9984, 15, 0, Some(&[255; 32]));
    assert_eq!(agree_capacity(&[a, b].concat(), 2).0, 9984);
    for i in 0..32 {
        let mut changed = [255u8; 32];
        changed[i] = 0;
        let c = placement_row(9984, 15, 0, Some(&changed));
        assert!(std::panic::catch_unwind(|| agree_capacity(&[a, c].concat(), 2)).is_err());
    }
    let no = placement_row(9984, 15, 0, None);
    let zero = placement_row(9984, 15, 0, Some(&[0; 32]));
    assert!(std::panic::catch_unwind(|| agree_capacity(&[no, zero].concat(), 2)).is_err());
}


impl ExpertCache {
    pub(super) fn begin_prompt(&self, rows: usize, last: bool) {
        if !self.prompts || SYNTHETIC.with(|f| f.get()) { return; }
        if let Some(a) = self.inner.lock().unwrap().admission.as_mut() {
            a.begin_prompt(rows, last);
            if last && (9..=64).contains(&rows) {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| eprintln!("[ds41-excache] short prompt history active"));
            }
        }
    }

    /// Opens `dir/experts_mx[_s2].bin`, auto-sizes `S` from remaining unified memory (synced to min across TP ranks),
    /// allocates the global GPU cache pool, and pre-warms `S` experts at full NVMe bandwidth.
    pub fn open(dir: &Path, rank: usize, world: usize, dev: Device) -> Self {
        let t0 = Instant::now();
        // Native non-service callers also use this entry point.
        super::binding::verify_experts(dir, rank, world, cache_s2_on()).expect("DS41 expert input layout");
        let meta = ExpertsMxMeta::load(dir);
        let bin_path = dir.join(if meta.is_s2 { "experts_mx_s2.bin" } else { "experts_mx.bin" });
        let total_experts = meta.n_layers * meta.n_experts;

        // Determine target slot count from remaining memory after resident weights + DSpark + Vision + C12
        let my_slots = if let Ok(v) = std::env::var("DS41_EXPERT_CACHE_SLOTS") {
            v.parse::<usize>().expect("DS41_EXPERT_CACHE_SLOTS").min(total_experts)
        } else if let Ok(v) = std::env::var("DS41_EXPERT_CACHE_GB") {
            let gb: f64 = v.parse().expect("DS41_EXPERT_CACHE_GB");
            ((gb * (1u64 << 30) as f64) as usize / meta.expert_bytes).min(total_experts)
        } else {
            let avail = mem_available();
            let kv_tokens: i64 = std::env::var("DS41_KV_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(1_100_000);
            // DS4.1 compressed KV: 235520 B per 256 tokens (packed FP4 288+80B, ~0.94 GiB/1.1M) vs 819200 B (BF16, ~3.28 GiB/1.1M)
            let per_256: i64 = if super::model::kv_packed_env() { 235_520 } else { 819_200 };
            let kv_bytes = ((kv_tokens + 255) / 256) * per_256 + (640 << 20);
            let margin_gb: f64 = std::env::var("DS41_MEM_MARGIN_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(5.0);
            // Headroom for warm-up eager workspace + deferred graphs + host anon + staging pool + allocator margin
            let headroom_gb: f64 = std::env::var("DS41_EXPERT_CACHE_HEADROOM_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(9.0);
            let raw_reserve = (meta.raw1_bytes + meta.raw3_bytes + meta.raw2_bytes) as i64;
            let reserve = kv_bytes + raw_reserve + ((margin_gb + headroom_gb) * (1u64 << 30) as f64) as i64;
            let budget = (avail - reserve).max(meta.n_experts as i64 * meta.expert_bytes as i64);
            (budget as usize / meta.expert_bytes).min(total_experts)
        };

        let avail_gib = mem_available() as f64 / (1u64 << 30) as f64;
        // Two-pass routing has to combine in original top-k order. Keep
        // the historical cache for users selecting the old accumulation.
        let mode = std::env::var("DS41_EXPERT_HEAT").ok();
        let spread = mode.as_deref() == Some("3");
        let sweep = (spread || mode.as_deref() == Some("2")) && super::model::ced_on();
        let warm_keep = sweep && spread && meta.n_experts == 384 && meta.n_layers == 40
            && std::env::var("DS41_EXPERT_WARM_KEEP").as_deref() == Ok("1");
        let slack = sweep && spread && meta.n_experts == 384 && meta.n_layers == 40
            && std::env::var("DS41_EXPERT_SLACK").as_deref() == Ok("1");
        let scan_history = slack && std::env::var("DS41_EXPERT_SCAN_HISTORY").as_deref() == Ok("1");
        let scan_cost = scan_history && std::env::var("DS41_EXPERT_SCAN_COST").as_deref() == Ok("1");
        let scan_request = std::env::var("DS41_EXPERT_SCAN_ORDER");
        let request_order = scan_cost
            && matches!(scan_request.as_deref(), Ok("1" | "2"))
            && std::env::var("DS41_EXPERT_PAGES").map_or(true, |v| v == "0");
        let request_episodes = std::env::var("DS41_EXPERT_EPISODES");
        let episodes = sweep && spread && meta.n_experts == 384 && meta.n_layers == 40
            && matches!(request_episodes.as_deref(), Ok("1" | "2"));
        let heat = matches!(mode.as_deref(), Some("1" | "2" | "3"))
            && std::env::var("DS41_EXPERT_ORDERED").map_or(true,|v| v != "0")
            && world == 2 && meta.n_experts <= 384;
        let prewarm = std::env::var("DS41_EXPERT_PREWARM").map_or(true, |v| v != "0");
        // Mode 2 accepts a modest range of explicitly budgeted device slots.
        // It never raises either rank's capacity. Exchange the bit before
        // taking the minimum so both ranks choose the same victim queues.
        let range_order = request_order && scan_request.as_deref() == Ok("2");
        // Logical partition only. A local mapper may fall back to a copy.
        let mapped = if heat && sweep && spread {
            std::env::var("DS41_EXPERT_PAGES").ok()
                .and_then(|n| n.parse::<usize>().ok()).unwrap_or(0).min(total_experts)
        } else {
            0
        };
        // Use the existing startup exchange. The single writer per rank
        // and the small integer fields are exact in FP32. Local memory
        // budgets can differ. Logical placement must agree across ranks,
        // including probes without an HTTP control connection.
        let prompts = heat && episodes && mapped == 0 && request_episodes.as_deref() == Ok("2");
        let mut retention = if heat && episodes && mapped == 0 { retention::open() } else { None };
        let (slots, rank_slots) = if world > 1 {
            let config = [
                prewarm, heat, heat && sweep, heat && spread, heat && slack,
                heat && episodes, heat && scan_history, heat && scan_cost,
                heat && request_order, heat && warm_keep, heat && range_order, prompts,
            ];
            let signature = config.iter().enumerate().fold(0u32, |s, (i, &on)| s | (u32::from(on) << i));
            let mut rows = vec![0f32; world * PLACEMENT_COLS];
            let row = placement_row(my_slots, signature, mapped, retention.as_ref().map(|v| &v.digest));
            rows[rank * PLACEMENT_COLS..(rank + 1) * PLACEMENT_COLS].copy_from_slice(&row);
            let t = Tensor::from_slice(&rows).to_device(dev);
            crate::tp::allreduce(&t);
            let v: Vec<f32> = Vec::<f32>::try_from(t.to_device(Device::Cpu).view(-1)).unwrap();
            agree_capacity(&v, world)
        } else {
            (my_slots, vec![my_slots])
        };
        let retention_digest = retention.as_ref().map(|t| t.digest);
        let defer = retention.as_mut().and_then(|t| t.defer.take());
        let placement = retention.as_mut().and_then(|t| t.placement.take());
        if retention.as_ref().is_some_and(|v| v.priming.is_some()) {
            eprintln!("[ds41-retention] rank{rank}: agreed synthetic priming hints");
        }
        if retention.is_some() {
            eprintln!("[ds41-retention] rank{rank}: agreed expert replacement costs");
        }
        let scan_order = request_order
            && (slots == 9984 || range_order && (9984..=10240).contains(&slots));
        assert!(slots >= meta.n_experts, "expert cache slots {slots} < one layer ({})", meta.n_experts);

        let pages = pages::Pages::open(&meta, slots, stage_slots(), world);
        let resident = pages.as_ref().map_or(slots, |p| p.hot.max(1));
        let map_words = if pages.is_some() { 2 * meta.n_experts } else { meta.n_experts };
        let io = IoCoordinator::new(&bin_path, meta.stride_bytes, io_threads(), pages);
        let pool_gib = (slots * meta.expert_bytes) as f64 / (1u64 << 30) as f64;
        eprintln!(
            "[ds41-excache] rank{rank}/{world}: allocating {slots}/{total_experts} slots ({:.1}% of routed experts, {:.2} GiB, {:.2} MiB/expert, avail={avail_gib:.2} GiB, ranks={rank_slots:?}, fmt={}, io={}, prefetch={}, coact={}, l2={}, l0={}, scan_resist={})",
            100.0 * slots as f64 / total_experts as f64,
            pool_gib,
            meta.expert_bytes as f64 / (1u64 << 20) as f64,
            if meta.is_s2 { "S2" } else { "raw" },
            io.backend_label(),
            if prefetch_on() { "on" } else { "off" },
            if coact_on() { "on" } else { "off" },
            if prefetch_l2_on() { "on" } else if prefetch_l2_idle_on() { "idle" } else { "off" },
            if prefetch_l0_on() { "on" } else { "off" },
            if scan_resist_on() { "on" } else { "off" },
        );

        let s64 = resident as i64;
        let opts = (Kind::Uint8, dev);
        let pool = if meta.is_s2 {
            let raw_bytes = std::fs::read(dir.join("experts_mx_s2_raw.bin")).expect("read experts_mx_s2_raw.bin");
            assert_eq!(raw_bytes.len(), meta.raw1_bytes + meta.raw3_bytes + meta.raw2_bytes, "experts_mx_s2_raw.bin size mismatch");
            let upload_raw = |slice: &[u8]| -> Tensor {
                if slice.is_empty() {
                    Tensor::zeros([16], opts)
                } else {
                    Tensor::from_slice(slice).to_device(dev).contiguous()
                }
            };
            let o1 = meta.raw1_bytes;
            let o3 = o1 + meta.raw3_bytes;
            PoolStorage::S2 {
                w1: Tensor::empty([s64, meta.bw as i64], opts),
                d1: Tensor::empty([s64, meta.d1 as i64], opts),
                c1: Tensor::empty([s64, meta.c1 as i64], opts),
                r1: upload_raw(&raw_bytes[..o1]),
                w3: Tensor::empty([s64, meta.bw as i64], opts),
                d3: Tensor::empty([s64, meta.d1 as i64], opts),
                c3: Tensor::empty([s64, meta.c1 as i64], opts),
                r3: upload_raw(&raw_bytes[o1..o3]),
                w2: Tensor::empty([s64, meta.bw as i64], opts),
                d2: Tensor::empty([s64, meta.d2 as i64], opts),
                c2: Tensor::empty([s64, meta.c2 as i64], opts),
                r2: upload_raw(&raw_bytes[o3..]),
            }
        } else {
            PoolStorage::Raw {
                w1: Tensor::empty([s64, meta.bw as i64], opts),
                s1: Tensor::empty([s64, meta.bs as i64], opts),
                w3: Tensor::empty([s64, meta.bw as i64], opts),
                s3: Tensor::empty([s64, meta.bs as i64], opts),
                w2: Tensor::empty([s64, meta.bw as i64], opts),
                s2: Tensor::empty([s64, meta.bs as i64], opts),
            }
        };

        let mut slot_devs = Vec::with_capacity(meta.n_layers);
        let mut slot_shadow = Vec::with_capacity(meta.n_layers);
        for _ in 0..meta.n_layers {
            slot_devs.push(Tensor::full([map_words as i64], -1i64, (Kind::Int, dev)));
            slot_shadow.push(vec![-1i32; meta.n_experts]);
        }

        let cold_dev = Tensor::full([map_words as i64], -1i64, (Kind::Int, dev));

        let coact = CoactTable::load_or_new(dir, meta.n_layers, meta.n_experts);
        let mut decay_lut = Vec::with_capacity(DECAY_LUT_LEN);
        let mut d = 1.0f32;
        for _ in 0..DECAY_LUT_LEN {
            decay_lut.push(d);
            d *= DECAY_BASE;
        }
        let desc_ring = (0..64).map(|_| PageBuf::new(4096)).collect();
        let desc_events = (0..64).map(|_| None).collect();
        let free_slots: Vec<i32> = (0..slots as i32).rev().collect();

        if heat { eprintln!("[ds41-excache] rank{rank}: deterministic demand admission, {slots} slots, sweep={sweep}, spread={spread}, slack={slack}, episodes={episodes}, history={scan_history}, scan_cost={scan_cost}, order={scan_order}, warm_keep={warm_keep}"); }
        let inner = CacheInner {
            bridge_patterns: super::bridge::Patterns::open(world,meta.n_layers,meta.n_experts),
            forecast: if coact_on() { None } else { forecast::Forecast::open(meta.n_layers,meta.n_experts) },
            deferred: None,
            admission: heat.then(|| {
                let a = admission::Admission::new(meta.n_layers,meta.n_experts).with_sweeps(sweep);
                if !spread { return a; }
                let a = a.spread(slots,mapped).with_warm_keep(warm_keep).with_slack(slack).with_scan_history(scan_history)
                    .with_scan_cost(scan_cost).with_scan_order(scan_order).with_episodes(episodes)
                    .with_prompt_history(prompts);
                match retention {
                    Some(t) => a.with_retention(Some(t.costs)).with_priming(t.priming),
                    None => a,
                }
            }),
            io,
            slot_of_key: vec![-1; total_experts],
            key_of_slot: vec![-1; slots],
            slot_score: vec![0.0; slots],
            slot_stamp: vec![0; slots],
            pin_stamp: vec![0; slots],
            slot_tier: vec![1u8; slots],
            prob_count: 0,
            prob_cap: match std::env::var("DS41_EXPERT_PROBATION_SLOTS").ok().and_then(|v| v.parse::<usize>().ok()) {
                Some(v) => v.min((slots / 2).max(32)),
                None => probation_slots().min(192).min((slots / 8).max(32)),
            },
            ghost_clock: vec![0u64; total_experts],
            last_seen: vec![0u64; total_experts],
            reuse_ema: vec![0.0f32; total_experts],
            layer_miss_ema: vec![0.04f32; meta.n_layers],
            mean_miss_ema: 0.04f32,
            layer_prot: (0..meta.n_layers).map(|l| match l { 0 => 1.45, 1 => 1.25, 2 => 1.12, _ => 1.0 }).collect(),
            pf_prec_ema: vec![0.45f32; meta.n_layers],
            pf_scan_prec_ema: vec![0.80f32; meta.n_layers],
            last_scan_misses: 0,
            free_slots,
            clock: 1,
            pin_gen: 1,
            evict_cursor: 0,
            prob_cursor: if scan_resist_on() { slots.saturating_sub(probation_slots()).max(slots / 2) } else { 0 },
            decay_lut,
            desc_ring,
            desc_events,
            desc_cur: 0,
            slot_shadow,
            invalidated: vec![std::cell::Cell::new(true); meta.n_layers],
            scan_lookups: 0,
            prior_denom: 1500.0,
            key_hits: vec![0u32; total_experts],
            coact,
            stats: ExpertCacheStats {
                calls: 0,
                total_lookups: 0,
                cache_hits: 0,
                demand_misses: 0,
                prefetch_issued: 0,
                window_replacements: 0,
                installed_experts: 0,
                prefix_batches: 0,
                prefix_experts: 0,
                prefetch_landed_hits: 0,
                prefetch_promoted: 0,
                prefetch_canceled: 0,
                prefetch_abandoned: 0,
                prefetch_dropped: 0,
                io_wait_us: 0,
                short_tails: [0; 16],
            },
        };

        let main_slots = if scan_resist_on() {
            slots.saturating_sub(probation_slots()).max(slots / 2)
        } else {
            slots
        };
        let hot_path = Some(dir.join("hot_experts.bin"));
        let natural = world == 2 && meta.n_experts == 384 && meta.bw == 720 * 4096
            && matches!(&pool, PoolStorage::S2 { .. }) && inner.io.pages.is_none()
            && std::env::var("DS41_EXPERT_PAGES").map_or(true, |v| v == "0")
            && super::kern::natural_up_enabled();
        let install_shape = natural && map_words == 384 && meta.is_s2
            && (meta.dim, meta.inter, meta.n_experts) == (5120, 1152, 384)
            && (meta.bw, meta.d1, meta.c1, meta.d2, meta.c2) == (2949120, 2304, 46080, 10240, 46080)
            && meta.expert_bytes == 9_000_448 && meta.stride_bytes >= meta.expert_bytes
            && slots < 1 << 20;
        let compact = install_shape && super::kern::down_s1_enabled();
        if compact { eprintln!("[ds41-mx] S1 W2 in-place slot format"); }
        let fill_dev = (install_shape && std::env::var("DS41_EXPERT_VERIFY_FILL").as_deref() == Ok("1"))
            .then(|| Tensor::empty([3 * 384], (Kind::Int, dev)));
        if natural { eprintln!("[ds41-mx] natural K scatter W1 and W3"); }
        let cache = Self {
            retention_digest,
            up_layout: super::kern::UpLayout::for_pool(natural).down_s1(compact),
            meta,
            slots,
            main_slots,
            dev,
            pool,
            slot_devs,
            cold_dev,
            fill_dev,
            prompts,
            inner: Mutex::new(inner),
            hot_path,
            l0_table: std::sync::OnceLock::new(),
            scatter_st: ScatterStream::new(),
        };

        // Pre-warm cache at full pipelined O_DIRECT NVMe speed (~7-8s): uses persisted hot-expert list if both ranks agree!
        if prewarm {
            let (from_hot, loaded) = cache.prewarm_pipelined(rank, world, defer, placement);
            eprintln!(
                "[ds41-excache] rank{rank}: pre-warmed {loaded} slots ({}) in {:.1}s ({:.2} GiB/s)",
                if from_hot { "hot-list" } else { "balanced" },
                t0.elapsed().as_secs_f64(),
                pool_gib * loaded as f64 / slots as f64 / t0.elapsed().as_secs_f64().max(1e-3)
            );
        }
        cache
    }

    fn load_hot_hits(&self, total: usize) -> Option<(Vec<u32>, u32)> {
        let path = self.hot_path.as_ref()?;
        let bytes = std::fs::read(path).ok()?;
        if bytes.len() != total * 4 {
            return None;
        }
        let mut hits = vec![0u32; total];
        let mut csum = 0u32;
        for (i, ch) in bytes.chunks_exact(4).enumerate() {
            let v = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            hits[i] = v;
            csum = csum.wrapping_mul(16777619).wrapping_add(v ^ (i as u32));
        }
        if hits.iter().all(|&v| v == 0) {
            return None;
        }
        Some((hits, csum))
    }

    fn save_hot_hits_locked(&self, hits: &[u32]) {
        if !hot_save_on() { return; }
        let Some(path) = self.hot_path.as_ref() else { return };
        let tmp = path.with_extension("bin.tmp");
        let mut bytes = Vec::with_capacity(hits.len() * 4);
        for &v in hits {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        if std::fs::write(&tmp, &bytes).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }

    /// Double-buffer up to 20 experts per batch. Keep the next disk reads in flight
    /// while GPU scatters completed batches in parallel. Uses persisted `hot_experts.bin` when all ranks agree on its
    /// checksum; keys are sorted in ascending disk offset order for pure sequential ~11.5 GiB/s NVMe reads.
    fn prewarm_pipelined(
        &self, rank: usize, world: usize, defer: Option<(usize, Box<[u64]>)>,
        placement: Option<(usize, Box<[u16]>)>,
    ) -> (bool, usize) {
        let total = self.meta.n_layers * self.meta.n_experts;
        let local_hot = self.load_hot_hits(total);
        // Agree across TP ranks so both ranks load the exact same hot expert set
        let mut requested = coverage::requested();
        let use_hot = if world > 1 {
            let ok = f32::from(local_hot.is_some());
            let cs = local_hot.as_ref().map_or(0u32, |(_, c)| *c);
            let t = Tensor::zeros([world as i64, 4], (Kind::Float, self.dev));
            let _ = t.get(rank as i64).get(0).fill_(ok as f64);
            let _ = t.get(rank as i64).get(1).fill_((cs & 0xFFFF) as f64);
            let _ = t.get(rank as i64).get(2).fill_(((cs >> 16) & 0xFFFF) as f64);
            let _ = t.get(rank as i64).get(3).fill_(f64::from(u8::from(requested)));
            crate::tp::allreduce(&t);
            let v: Vec<f32> = Vec::<f32>::try_from(t.to_device(Device::Cpu).view(-1)).unwrap();
            let all_ok = (0..world).all(|r| v[r * 4] > 0.5);
            let same_cs = (1..world).all(|r| v[r * 4 + 1] == v[1] && v[r * 4 + 2] == v[2]);
            requested = (0..world).any(|r| v[r * 4 + 3] > 0.5);
            if requested { suppress_hot_save(); }
            all_ok && same_cs
        } else {
            local_hot.is_some()
        };

        let (mut keys, init_scores): (Vec<usize>, Option<Vec<u32>>) = if use_hot {
            let (mut hits, _) = local_hot.unwrap();
            if world == 2 && requested {
                let allowed = self.meta.n_layers == 40 && self.meta.n_experts == 384
                    && self.inner.lock().unwrap().admission.is_some();
                let applied = coverage::apply(&mut hits, allowed, self.dev);
                eprintln!("[ds41-excache] rank{rank}: read-only request coverage applied={applied}");
            }
            let mut order: Vec<usize> = (0..total).collect();
            if let Some(policy) = &self.inner.lock().unwrap().admission {
                policy.order_warm(&mut order, &hits);
            } else {
                order.sort_unstable_by(|&a, &b| hits[b].cmp(&hits[a]).then_with(|| a.cmp(&b)));
            }
            order.truncate(self.slots);
            // Sort selected hot keys by ascending disk offset for peak sequential NVMe throughput!
            order.sort_unstable();
            (order, Some(hits))
        } else {
            let per_layer = self.slots / self.meta.n_layers;
            let rem = self.slots % self.meta.n_layers;
            let mut ks = Vec::with_capacity(self.slots);
            for l in 0..self.meta.n_layers {
                let n = (per_layer + usize::from(l < rem)).min(self.meta.n_experts);
                for e in 0..n {
                    ks.push(l * self.meta.n_experts + e);
                }
            }
            (ks, None)
        };
        keys.truncate(self.slots);

        let mut g = self.inner.lock().unwrap();
        if let Some(ref hits) = init_scores {
            if let Some(ref mut a) = g.admission { a.seed(hits); }
            if let Some(f) = &mut g.forecast { f.seed(hits); }
            g.key_hits.copy_from_slice(hits);
            g.prior_denom = prior_denominator(hits);
        }
        if let Some((capacity, physical)) = placement.filter(|_| use_hot) {
            g.deferred = admission::Deferred::cluster(&mut keys, &mut g.free_slots, capacity, physical);
            eprintln!("[ds41-retention] rank{rank}: startup group active={}", g.deferred.is_some());
        } else if use_hot && defer.is_some() {
            g.deferred = admission::Deferred::start(&mut keys, &mut g.free_slots, defer);
            eprintln!("[ds41-retention] rank{rank}: deferred {} cold reads of {}", self.slots - keys.len(), self.slots);
        }
        // Return a staging record only after recording its last device
        // use. Reuse the host lists and stream chunks in disk order.
        let mut batches = WarmReads::new(&mut g.io, &keys);
        let mut copies = Vec::with_capacity(batches.current.capacity());
        let mut bufs = Vec::with_capacity(batches.current.capacity());
        while let Some(current) = batches.next(&mut g.io) {
            copies.clear();
            bufs.clear();
            for &(k, buf_id) in current {
                let slot = match &g.deferred {
                    Some(p) => p.slot(k),
                    None => g.free_slots.pop().expect("prewarm free slot") as usize,
                };
                g.slot_of_key[k] = slot as i32;
                g.key_of_slot[slot] = k as i32;
                g.slot_score[slot] = init_scores.as_ref().map_or(1.0, |h| 1.0 + (h[k] as f32).ln_1p());
                g.slot_stamp[slot] = g.clock;
                let l = k / self.meta.n_experts;
                let e = k % self.meta.n_experts;
                g.slot_shadow[l][e] = slot as i32;
                copies.push((buf_id, slot as i32));
                bufs.push(buf_id);
            }
            self.scatter_batch_locked(&mut g, &copies);
            let ev = g.io.record_event();
            g.io.release_bufs(&bufs, ev);
        }
        // Tag the lowest-scoring `prob_cap` pre-warmed slots as S3-FIFO probation (`tier = 0`)
        // so initial cold decode misses never evict top hot-list MAIN experts!
        if g.admission.is_none() && s3fifo_on() && g.prob_cap > 0 {
            let mut order: Vec<usize> = (0..self.slots).filter(|&s| g.key_of_slot[s] >= 0).collect();
            order.sort_unstable_by(|&a, &b| g.slot_score[a].total_cmp(&g.slot_score[b]).then_with(|| a.cmp(&b)));
            for s in order.into_iter().take(g.prob_cap) {
                g.slot_tier[s] = 0;
                g.prob_count += 1;
            }
        }
        // Upload initial slot_of_e tables for every layer
        for l in 0..self.meta.n_layers {
            self.upload_layer_slots_locked(&g, l);
        }
        crate::rtorch::Cuda::synchronize(0);
        (use_hot, keys.len())
    }

    pub fn pool_ptrs(&self) -> super::kern::CachePoolPtrs {
        match &self.pool {
            PoolStorage::Raw { w1, s1, w3, s3, w2, s2 } => super::kern::CachePoolPtrs::Raw([
                w1.data_ptr(), s1.data_ptr(), w3.data_ptr(), s3.data_ptr(), w2.data_ptr(), s2.data_ptr(),
            ]),
            PoolStorage::S2 { w1, d1, c1, r1, w3, d3, c3, r3, w2, d2, c2, r2 } => super::kern::CachePoolPtrs::S2 {
                layout: self.up_layout,
                w1: w1.data_ptr(), d1: d1.data_ptr(), c1: c1.data_ptr(), r1: r1.data_ptr(),
                w3: w3.data_ptr(), d3: d3.data_ptr(), c3: c3.data_ptr(), r3: r3.data_ptr(),
                w2: w2.data_ptr(), d2: d2.data_ptr(), c2: c2.data_ptr(), r2: r2.data_ptr(),
            },
        }
    }

    pub fn slot_dev(&self, layer: usize) -> &Tensor {
        &self.slot_devs[layer]
    }

    fn scatter_batch_locked(&self, g: &mut CacheInner, copies: &[(usize, i32)]) {
        self.scatter_batch_locked_on(g, copies, unsafe { rs_current_stream() });
    }

    fn scatter_batch_locked_on(&self, g: &mut CacheInner, copies: &[(usize, i32)], stream: *mut std::ffi::c_void) {
        if copies.is_empty() {
            return;
        }
        // The staging read is complete. Exchange ownership only now.
        // Reuse of the evicted page is behind the caller's FIFO batch
        // event, covering prior main-stream users also on a forked stream.
        let mut ordinary = Vec::new();
        let copies = if let Some(pages) = &mut g.io.pages {
            for &(id, slot) in copies {
                assert!(slot >= 0);
                if !pages.install(&mut g.io.stage_ptrs, id, slot as usize) {
                    ordinary.push((id, slot));
                }
            }
            if ordinary.is_empty() { return; }
            &ordinary[..]
        } else { copies };
        let di = g.desc_cur;
        g.desc_cur = (g.desc_cur + 1) % g.desc_ring.len();
        if let Some(ev) = g.desc_events[di].take() {
            ev.sync();
            g.io.recycle_event(ev);
        }
        let desc_buf = g.desc_ring[di].as_mut();
        let descs = unsafe { std::slice::from_raw_parts_mut(desc_buf.as_mut_ptr() as *mut ExpertCopyDesc, copies.len()) };
        for (i, &(buf_id, slot)) in copies.iter().enumerate() {
            descs[i] = ExpertCopyDesc { src: g.io.stage_ptrs[buf_id] as u64, slot, pad: 0 };
        }
        let rc = unsafe {
            match &self.pool {
                PoolStorage::Raw { w1, s1, w3, s3, w2, s2 } => ds41_scatter_expert_slots(
                    descs.as_ptr().cast(),
                    copies.len() as i32,
                    w1.data_ptr(), s1.data_ptr(), w3.data_ptr(), s3.data_ptr(), w2.data_ptr(), s2.data_ptr(),
                    self.meta.bw, self.meta.bs, stream,
                ),
                PoolStorage::S2 { w1, d1, c1, w3, d3, c3, w2, d2, c2, .. } => ds41_scatter_expert_slots_s2(
                    descs.as_ptr().cast(),
                    copies.len() as i32,
                    w1.data_ptr(), d1.data_ptr(), c1.data_ptr(),
                    w3.data_ptr(), d3.data_ptr(), c3.data_ptr(),
                    w2.data_ptr(), d2.data_ptr(), c2.data_ptr(),
                    self.meta.bw, self.meta.d1, self.meta.c1, self.meta.d2, self.meta.c2, self.up_layout as i32, stream,
                ),
            }
        };
        assert_eq!(rc, 0, "ds41_scatter_expert_slots");
        let ev = g.io.record_event_on(stream);
        g.desc_events[di] = Some(ev);
    }

    // Both phases and both uploads use the main stream. Stage CPU
    // snapshots behind their own copy completion events. A prefill
    // may run ahead of previous H2D work on the device.
    fn upload_slots(&self, g: &CacheInner, dst: &Tensor, slots: &[i32]) {
        if let Some(p) = &g.io.pages {
            return p.upload(dst, slots);
        }
        super::kern::upload_into(dst, slots);
    }

    fn upload_layer_slots_locked(&self, g: &CacheInner, layer: usize) {
        self.upload_slots(g, &self.slot_devs[layer], &g.slot_shadow[layer]);
        g.invalidated[layer].set(false);
    }

    pub(super) fn may_issue_hot(&self, rows: i64) -> bool {
        split_verify_on() && rows >= split_min_rows() && union_map()
            && self.inner.lock().unwrap().io.pages.is_none()
    }

    // Called between shared expert replay and the host wait. No eviction
    // runs concurrently. All earlier slot writes are stream ordered.
    pub(super) fn prepare_hot(&self, layer: usize) {
        let mut g = self.inner.lock().unwrap();
        g.leave_cluster();
        if g.invalidated[layer].get() {
            self.upload_layer_slots_locked(&g, layer);
        }
    }

    fn alloc_or_evict_slot(g: &mut CacheInner, main_slots: usize, n_experts: usize) -> usize {
        if let Some(s) = g.free_slots.pop() {
            return s as usize;
        }
        let clock = g.clock;
        let pin = g.pin_gen;
        let mut best_slot = usize::MAX;
        let mut best_score = f32::MAX;
        let mut best_stamp = u64::MAX;
        let mut scanned = 0usize;
        let mut idx = g.evict_cursor % main_slots;
        let mut steps = 0usize;
        while scanned < EVICT_WINDOW && steps < main_slots {
            if g.pin_stamp[idx] != pin {
                let age = clock.saturating_sub(g.slot_stamp[idx]).min((DECAY_LUT_LEN - 1) as u64) as usize;
                let eff = g.slot_score[idx] * g.decay_lut[age];
                if eff < best_score || (eff == best_score && g.slot_stamp[idx] < best_stamp) {
                    best_score = eff;
                    best_stamp = g.slot_stamp[idx];
                    best_slot = idx;
                }
                scanned += 1;
            }
            idx += 1;
            if idx >= main_slots {
                idx = 0;
            }
            steps += 1;
        }
        g.evict_cursor = idx;
        assert!(best_slot < main_slots, "all {main_slots} main expert cache slots are pinned");
        let old_key = g.key_of_slot[best_slot];
        if old_key >= 0 {
            let ok = old_key as usize;
            g.slot_of_key[ok] = -1;
            g.slot_shadow[ok / n_experts][ok % n_experts] = -1;
            g.invalidated[ok / n_experts].set(true);
        }
        best_slot
    }

    /// Scan-resistant probation allocator for prefill cold misses: cycles strictly inside `[main_slots .. slots)`
    /// via FIFO round-robin so single-touch prefill scans never evict hot decode experts from `[0 .. main_slots)`.
    /// Safely falls back to `alloc_or_evict_slot` only if every probation slot is pinned in the current layer.
    fn alloc_or_evict_probation(g: &mut CacheInner, main_slots: usize, slots: usize, n_experts: usize) -> usize {
        if main_slots >= slots {
            return Self::alloc_or_evict_slot(g, slots, n_experts);
        }
        if let Some(s) = g.free_slots.pop() {
            return s as usize;
        }
        let prob_len = slots - main_slots;
        let pin = g.pin_gen;
        let mut idx = if g.prob_cursor >= main_slots && g.prob_cursor < slots {
            g.prob_cursor
        } else {
            main_slots
        };
        let mut chosen = usize::MAX;
        if prob_lfu_on() {
            let clock = g.clock;
            let win = 16usize.min(prob_len);
            let mut scanned = 0usize;
            let mut best_score = f32::MAX;
            let mut best_stamp = u64::MAX;
            for _ in 0..prob_len {
                if g.pin_stamp[idx] != pin {
                    let age = clock.saturating_sub(g.slot_stamp[idx]).min((DECAY_LUT_LEN - 1) as u64) as usize;
                    let eff = g.slot_score[idx] * g.decay_lut[age];
                    if eff < best_score || (eff == best_score && g.slot_stamp[idx] < best_stamp) {
                        best_score = eff;
                        best_stamp = g.slot_stamp[idx];
                        chosen = idx;
                    }
                    scanned += 1;
                    if scanned >= win {
                        idx += 1;
                        if idx >= slots { idx = main_slots; }
                        break;
                    }
                }
                idx += 1;
                if idx >= slots { idx = main_slots; }
            }
        } else {
            for _ in 0..prob_len {
                if g.pin_stamp[idx] != pin {
                    chosen = idx;
                    idx += 1;
                    if idx >= slots {
                        idx = main_slots;
                    }
                    break;
                }
                idx += 1;
                if idx >= slots {
                    idx = main_slots;
                }
            }
        }
        g.prob_cursor = idx;
        if chosen >= slots {
            return Self::alloc_or_evict_slot(g, main_slots, n_experts);
        }
        let old_key = g.key_of_slot[chosen];
        if old_key >= 0 {
            let ok = old_key as usize;
            g.slot_of_key[ok] = -1;
            g.slot_shadow[ok / n_experts][ok % n_experts] = -1;
            g.invalidated[ok / n_experts].set(true);
        }
        chosen
    }

    /// Evict the weakest unpinned slot belonging to `target_tier` (0=PROB, 1=MAIN), applying AdapMoE+FATE
    /// per-layer protection weights and recording the evicted key in the Ghost queue.
    fn evict_from_tier(g: &mut CacheInner, target_tier: u8, slots: usize, ne: usize) -> Option<usize> {
        let clock = g.clock;
        let pin = g.pin_gen;
        let lprot = layer_prot_on();
        let prior = if target_tier == 0 { 0.0 } else { prior_scale() };
        let win = if target_tier == 0 { 24usize } else { EVICT_WINDOW };
        let mut idx = if target_tier == 0 { g.prob_cursor % slots } else { g.evict_cursor % slots };
        let mut best_slot = usize::MAX;
        let mut best_score = f32::MAX;
        let mut best_stamp = u64::MAX;
        let mut scanned = 0usize;
        for _ in 0..slots {
            if g.slot_tier[idx] == target_tier && g.pin_stamp[idx] != pin {
                let age = clock.saturating_sub(g.slot_stamp[idx]).min((DECAY_LUT_LEN - 1) as u64) as usize;
                let ok = g.key_of_slot[idx];
                let lm = if lprot && ok >= 0 { g.layer_prot[(ok as usize) / ne] } else { 1.0 };
                let mut eff = g.slot_score[idx] * g.decay_lut[age] * lm;
                if ok >= 0 && prior > 0.0 {
                    // Preserve a bounded popularity prior across a long cold scan.
                    eff += prior * (g.key_hits[ok as usize] as f32 / g.prior_denom).min(2.0);
                }
                if eff < best_score || (eff == best_score && g.slot_stamp[idx] < best_stamp) {
                    best_score = eff;
                    best_stamp = g.slot_stamp[idx];
                    best_slot = idx;
                }
                scanned += 1;
                if scanned >= win {
                    idx += 1;
                    if idx >= slots { idx = 0; }
                    break;
                }
            }
            idx += 1;
            if idx >= slots { idx = 0; }
        }
        if target_tier == 0 { g.prob_cursor = idx; } else { g.evict_cursor = idx; }
        if best_slot >= slots {
            return None;
        }
        let old_key = g.key_of_slot[best_slot];
        if old_key >= 0 {
            let ok = old_key as usize;
            g.ghost_clock[ok] = clock;
            g.slot_of_key[ok] = -1;
            g.slot_shadow[ok / ne][ok % ne] = -1;
            g.invalidated[ok / ne].set(true);
            if g.slot_tier[best_slot] == 0 {
                g.prob_count = g.prob_count.saturating_sub(1);
            }
        }
        Some(best_slot)
    }

    /// Unified S3-FIFO + Ghost + Layer-Protected slot allocator (zero-copy logical tiering!).
    /// Returns `(slot, initial_score)`.
    fn alloc_slot_s3(
        g: &mut CacheInner,
        key: usize,
        hit_cnt: u32,
        is_prefill: bool,
        main_slots: usize,
        slots: usize,
        ne: usize,
    ) -> (usize, f32) {
        if let Some(ref mut a) = g.admission { return (a.consume(key),1.0); }
        if !s3fifo_on() {
            let slot = if is_prefill {
                Self::alloc_or_evict_probation(g, main_slots, slots, ne)
            } else {
                Self::alloc_or_evict_slot(g, main_slots, ne)
            };
            return (slot, 1.0);
        }
        let layer = key / ne;
        let ghost_hit = g.ghost_clock[key] > 0 && g.clock.saturating_sub(g.ghost_clock[key]) <= 6000;
        let admit_main = !is_prefill && (ghost_hit || hit_cnt >= 2 || (layer_prot_on() && layer <= 2));
        if let Some(s) = g.free_slots.pop() {
            let su = s as usize;
            if admit_main {
                g.slot_tier[su] = 1;
                return (su, if ghost_hit { 1.8 } else if hit_cnt >= 2 { 1.5 } else { 1.2 });
            } else {
                g.slot_tier[su] = 0;
                g.prob_count += 1;
                return (su, 1.0);
            }
        }
        if admit_main {
            let slot = if g.prob_count > g.prob_cap {
                Self::evict_from_tier(g, 0, slots, ne).or_else(|| Self::evict_from_tier(g, 1, slots, ne))
            } else {
                Self::evict_from_tier(g, 1, slots, ne).or_else(|| Self::evict_from_tier(g, 0, slots, ne))
            }.expect("all expert cache slots are pinned");
            g.slot_tier[slot] = 1;
            let init_s = if ghost_hit { 1.8 } else if hit_cnt >= 2 { 1.5 } else { 1.2 };
            (slot, init_s)
        } else {
            let slot = if g.prob_count >= g.prob_cap {
                Self::evict_from_tier(g, 0, slots, ne).or_else(|| Self::evict_from_tier(g, 1, slots, ne))
            } else {
                Self::evict_from_tier(g, 1, slots, ne).or_else(|| Self::evict_from_tier(g, 0, slots, ne))
            }.expect("all expert cache slots are pinned");
            g.slot_tier[slot] = 0;
            g.prob_count += 1;
            (slot, 1.0)
        }
    }

    fn update_layer_stats_locked(g: &mut CacheInner, layer: usize, uniq_len: usize, miss_len: usize, pf_good: usize, pf_bad: usize) {
        if layer_prot_on() && uniq_len > 0 {
            let mr = miss_len as f32 / uniq_len as f32;
            let old = g.layer_miss_ema[layer];
            let nw = 0.98 * old + 0.02 * mr;
            g.layer_miss_ema[layer] = nw;
            g.mean_miss_ema = (g.mean_miss_ema + (nw - old) / g.layer_miss_ema.len() as f32).max(0.005);
            let base = match layer { 0 => 1.45, 1 => 1.25, 2 => 1.12, _ => 1.0 };
            g.layer_prot[layer] = base * (nw / g.mean_miss_ema).clamp(0.85, 1.40);
        }
        if adapt_pf_on() && (pf_good + pf_bad) > 0 {
            let prec = pf_good as f32 / (pf_good + pf_bad) as f32;
            g.pf_prec_ema[layer] = 0.92 * g.pf_prec_ema[layer] + 0.08 * prec;
        }
    }

    /// Snapshot top-`max_k` highest-score resident global expert keys for `pcache` session hot-set persistence.
    pub fn snapshot_hot_keys(&self, max_k: usize) -> Vec<u32> {
        if !pcache_warm_on() || max_k == 0 {
            return Vec::new();
        }
        let g = self.inner.lock().unwrap();
        let clock = g.clock;
        let mut scored: Vec<(u32, f32)> = Vec::with_capacity(256);
        for s in 0..self.slots {
            let k = g.key_of_slot[s];
            if k < 0 { continue; }
            let age = clock.saturating_sub(g.slot_stamp[s]);
            if age > 2000 { continue; }
            let eff = g.slot_score[s] * g.decay_lut[(age as usize).min(DECAY_LUT_LEN - 1)];
            scored.push((k as u32, eff));
        }
        scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(max_k);
        scored.into_iter().map(|(k, _)| k).collect()
    }

    /// Asynchronously prefetch uncached global expert keys (e.g. restored from `pcache` hot-expert metadata).
    pub fn prefetch_keys_async(&self, keys: &[usize], max_k: usize) {
        if !pcache_warm_on() || keys.is_empty() || max_k == 0 {
            return;
        }
        let total = self.meta.n_layers * self.meta.n_experts;
        let mut g = self.inner.lock().unwrap();
        if adapt_pf_on() && g.io.demand_busy() {
            return;
        }
        let mut to_fetch = Vec::with_capacity(max_k);
        for &k in keys {
            if k < total && g.slot_of_key[k] < 0 && !to_fetch.contains(&k) {
                to_fetch.push(k);
                if to_fetch.len() >= max_k {
                    break;
                }
            }
        }
        if !to_fetch.is_empty() {
            let n = g.io.enqueue_prefetch(&to_fetch, false);
            g.stats.prefetch_issued += n as u64;
        }
    }

    /// Install the precomputed Layer-0 token_id -> (top6 experts, u8 quantized weights) table.
    pub fn set_l0_table(&self, table: Vec<([u16; 6], [u8; 6])>) {
        let _ = self.l0_table.set(table);
    }

    /// Zero-GPU-overhead Layer-0 prefetch driven directly by input token IDs before embed + Engram + L0 Attn run.
    pub fn prefetch_layer0_tokens(&self, toks: &[i64]) {
        if !prefetch_l0_on() || toks.is_empty() {
            return;
        }
        let Some(tab) = self.l0_table.get() else {
            return;
        };
        let ne = self.meta.n_experts;
        let rows = toks.len() as i64;
        let max_k = max_prefetch_experts(rows);
        if max_k == 0 {
            return;
        }
        let min_w = prefetch_min_w();
        let mut scores = [0.0f32; 384];
        let mut cands: Vec<usize> = Vec::with_capacity(32);
        let mut g = self.inner.lock().unwrap();
        if adapt_pf_on() && g.io.demand_busy() {
            return;
        }
        let mut l0_top: Vec<usize> = Vec::with_capacity(8);
        for &tid in toks {
            if tid < 0 || (tid as usize) >= tab.len() {
                continue;
            }
            let (es, ws) = tab[tid as usize];
            for j in 0..6 {
                let eu = es[j] as usize;
                if eu >= ne {
                    continue;
                }
                if j < 2 && l0_top.len() < 8 && !l0_top.contains(&eu) {
                    l0_top.push(eu);
                }
                if g.slot_of_key[eu] >= 0 {
                    continue;
                }
                let w = ws[j] as f32 / 255.0;
                if scores[eu] == 0.0 {
                    cands.push(eu);
                }
                scores[eu] += w;
            }
        }
        cands.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
        let mut keys = Vec::with_capacity(max_k);
        for eu in cands {
            if scores[eu] < min_w {
                break;
            }
            keys.push(eu); // layer 0 -> key == expert id
            if keys.len() >= max_k {
                break;
            }
        }
        if early_l0_on() && keys.len() < max_k && self.meta.n_layers > 1 && !l0_top.is_empty() {
            let mut l1_scores = [0.0f32; 384];
            let mut l1_cands: Vec<usize> = Vec::with_capacity(16);
            g.coact.boost_next(0, &l0_top, &mut l1_scores, &mut l1_cands, &g.slot_of_key);
            l1_cands.sort_unstable_by(|&a, &b| l1_scores[b].total_cmp(&l1_scores[a]).then_with(|| a.cmp(&b)));
            let spare = (max_k - keys.len()).min(2);
            for eu in l1_cands.into_iter().take(spare) {
                if l1_scores[eu] >= 0.14 {
                    keys.push(ne + eu);
                }
            }
        }
        if !keys.is_empty() {
            let n = g.io.enqueue_prefetch(&keys, false);
            g.stats.prefetch_issued += n as u64;
        }
    }

    /// Issue low-priority background prefetch for predicted experts of `next_layer` (typically `layer + 1`).
    /// `experts` should be ordered by priority (most likely first); already-cached experts are skipped.
    pub fn prefetch_layer_experts(&self, next_layer: usize, experts: &[i64], max_k: usize) {
        if !prefetch_on() || next_layer >= self.meta.n_layers || experts.is_empty() || max_k == 0 {
            return;
        }
        let base = next_layer * self.meta.n_experts;
        let mut g = self.inner.lock().unwrap();
        let mut keys = Vec::with_capacity(max_k);
        for &e in experts {
            if e < 0 || e as usize >= self.meta.n_experts {
                continue;
            }
            let k = base + e as usize;
            if g.slot_of_key[k] < 0 && !keys.contains(&k) {
                keys.push(k);
                if keys.len() >= max_k {
                    break;
                }
            }
        }
        if !keys.is_empty() {
            let n = g.io.enqueue_prefetch(&keys, false);
            g.stats.prefetch_issued += n as u64;
        }
    }

    pub(super) fn begin_window(&self, layer: usize, packet: &mut super::window_scan::Packet, n: usize)
        -> (Option<(&Tensor, SplitPrefill)>, Option<&Tensor>) {
        // Packet::decode enumerates each bit in increasing expert order.
        debug_assert!(self.meta.n_experts == 384 && split_prefill_on());
        let replay = matches!(self.pool, PoolStorage::S2 { .. }) && !crate::tp::graph::capturing();
        self.begin_layer_unique(layer, std::mem::take(&mut packet.present), n, replay)
    }

    // Bridge reads use the same deduplication and event ownership as
    // regular prefetch. On intervening demands, settled predictions go
    // back to the FIFO with their tags and unfinished reads may be lost.
    pub(super) fn prefetch_bridge(&self, forecast: &super::bridge::Forecast, limit: usize) {
        if !staged_l2_on() { return; }
        let mut g = self.inner.lock().unwrap();
        let vote = g.bridge_patterns.as_mut().and_then(|p| p.start(forecast));
        if let Some(mask) = vote.as_ref().filter(|_| log_on()) {
            eprintln!("[ds41-bridge] distance ranking matched={}", mask.iter().any(|&v| v != 0));
        }
        let keys = forecast.ranked_keys(&g.slot_of_key, limit, g.io.pool.len(), vote.as_ref(), |k| g.io.pool.has_l2(k));
        if keys.is_empty() { return; }
        let n = g.io.enqueue_prefetch(&keys, true);
        if n > 0 && super::bridge::carry() != 0 {
            g.io.pool.handoff = super::bridge::Handoff::with_depth(&keys, forecast.depth());
        }
        if log_on() {
            eprintln!("[ds41-bridge] source_rows={} requested={} queued={} free={} carry={} depth={}",
                      forecast.rows, keys.len(), n, g.io.pool.len(), super::bridge::carry(), forecast.depth());
        }
        g.stats.prefetch_issued += n as u64;
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| eprintln!("[ds41-bridge] rows={} requests={} submitted={n}", forecast.rows, keys.len()));
    }

    pub(super) fn prefetch_window(&self, layer: usize, limit: usize, packet: Option<&super::window_scan::Packet>) {
        let Some((packet, (cap, threshold))) = packet.and_then(|p| Some((p, super::window_scan::config()?))) else {
            self.prefetch_layer_missing(layer, limit);
            return;
        };
        if packet.issued || !prefetch_on() || !scan_pf() || layer >= self.meta.n_layers || limit == 0 { return; }
        let mut g = self.inner.lock().unwrap();
        Self::window_locked(&mut g, layer, cap.min(limit), packet, threshold);
    }

    fn window_locked(g: &mut CacheInner, layer: usize, budget: usize,
                     packet: &super::window_scan::Packet, threshold: u16) -> usize {
        let cap = budget.min(stage_slots().saturating_sub(8));
        let n = if super::window_scan::refill() {
            let keys = packet.cold(&g.slot_of_key, layer, 384, threshold);
            if keys.is_empty() || cap == 0 { return 0; }
            if g.io.uring.is_some() { g.io.poll_uring(0); }
            let (n, _, _, _, replacements) = g.io.enqueue_pread(&keys, true, None, cap);
            g.stats.window_replacements += replacements as u64;
            n
        } else {
            let keys = packet.cold(&g.slot_of_key, layer, cap, threshold);
            g.io.enqueue_prefetch(&keys, true)
        };
        g.stats.prefetch_issued += n as u64;
        n
    }

    /// Prefill helper: prefetch all currently uncached experts of `next_layer` (bounded by `max_k`) while current layer computes.
    pub fn prefetch_layer_missing(&self, next_layer: usize, max_k: usize) {
        if !prefetch_on() || next_layer >= self.meta.n_layers || max_k == 0 {
            return;
        }
        let base = next_layer * self.meta.n_experts;
        let mut g = self.inner.lock().unwrap();
        let ranked = scan_pf() && split_prefill_on();
        let mut budget = if ranked { scan_budget(g.scan_lookups, max_k) } else { max_k };
        if ranked && adapt_pf_on() {
            budget = adaptive_scan_budget(budget, g.scan_lookups, g.pf_scan_prec_ema[next_layer], g.last_scan_misses);
        }
        if budget == 0 { return; }
        let mut keys = Vec::with_capacity(max_k.min(self.meta.n_experts));
        for e in 0..self.meta.n_experts {
            let k = base + e;
            if g.slot_of_key[k] < 0 {
                keys.push(k);
                if !ranked && keys.len() >= budget { break; }
            }
        }
        if ranked {
            // A disk-order scan is nearly blind on the decoder replay and on short
            // prompts. The warm-start histogram predicts which cold experts are used.
            keys.sort_unstable_by_key(|&k| (std::cmp::Reverse(g.key_hits[k]), k));
            keys.truncate(budget);
        }
        if !keys.is_empty() {
            let n = g.io.enqueue_prefetch(&keys, true);
            g.stats.prefetch_issued += n as u64;
        }
    }

    fn select_next_locked(&self, g: &mut CacheInner, nl: usize, pred: &[i64],
                          ranking: super::ahead::Ranking<'_>, rows: i64, layer: usize, active: &[usize]) -> Vec<usize> {
        use super::ahead::{self, Ranking};
        match ranking {
            Ranking::Weights(ws) => self.select_prefetch_keys_locked(g, nl, pred, Some(ws), rows, None, 0.0,
                                                                       Some((layer, active))),
            Ranking::Margins(values) if nl == layer + 1 && self.meta.n_experts == 384 => {
                ahead::gap().map_or_else(Vec::new, |minimum| {
                    ahead::select(&g.slot_of_key, nl, pred, values, rows, max_prefetch_experts(rows), prefetch_rank_cap(), minimum)
                })
            }
            Ranking::Margins(_) => Vec::new(),
        }
    }

    fn select_prefetch_keys_locked(
        &self,
        g: &mut CacheInner,
        nl: usize,
        pred: &[i64],
        wts: Option<&[f32]>,
        rows: i64,
        lim_override: Option<usize>,
        min_w_floor: f32,
        cur_layer_active: Option<(usize, &[usize])>,
    ) -> Vec<usize> {
        let ne = self.meta.n_experts;
        if nl >= self.meta.n_layers || pred.is_empty() {
            return Vec::new();
        }
        let nbase = nl * ne;
        let mut lim = lim_override.unwrap_or_else(|| max_prefetch_experts(rows));
        if lim == 0 {
            return Vec::new();
        }
        let r = (rows as usize).max(1);
        let k_per_row = (pred.len() / r).max(1);
        let rcap = prefetch_rank_cap().min(k_per_row);
        let mut min_w = prefetch_min_w().max(min_w_floor);
        if adapt_pf_on() {
            let prec = g.pf_prec_ema[nl];
            if prec < 0.22 {
                lim = lim.min(1);
                min_w = (min_w * 1.45).max(0.18);
            } else if prec < 0.35 {
                lim = lim.min(2);
                min_w = (min_w * 1.18).max(0.14);
            } else if prec > 0.58 {
                min_w = (min_w * 0.90).max(0.08);
            }
            if let Some(ws) = wts {
                let top1_w = ws.iter().take(k_per_row).copied().fold(0.0f32, f32::max);
                if top1_w > 0.0 && top1_w < 0.14 {
                    lim = (lim / 2).max(1);
                }
            }
        }
        // Only train on the real immediate successor. Refinement,
        // fallback and look-ahead by two keep their existing selectors.
        if let (Some(f), Some(ws), Some((cl, _))) = (&mut g.forecast, wts, cur_layer_active) {
            if cl + 1 == nl {
                if let Some(keys) = f.select(nl, &g.slot_of_key, pred, ws, r, lim, rcap, min_w) {
                    return keys;
                }
            }
        }
        let mut scores = [0.0f32; 384];
        let mut cands: Vec<usize> = Vec::with_capacity(32);
        let pf_e = prefetch_energy_on();
        for rr in 0..r {
            let row_w = if !pf_e || r <= 1 {
                1.0f32
            } else {
                match rr { 0 => 1.0, 1 => 0.85, 2 => 0.65, _ => 0.50 }
            };
            for kk in 0..rcap {
                let idx = rr * k_per_row + kk;
                let e = pred[idx];
                if e < 0 || e as usize >= ne {
                    continue;
                }
                let eu = e as usize;
                let k = nbase + eu;
                if g.slot_of_key[k] >= 0 {
                    continue;
                }
                let w = match wts {
                    Some(ws) if idx < ws.len() => ws[idx],
                    _ => 1.0 / (kk as f32 + 1.0),
                };
                if w < min_w {
                    continue;
                }
                if scores[eu] == 0.0 {
                    cands.push(eu);
                }
                scores[eu] += if pf_e { w * w * row_w } else { w };
            }
        }
        if let Some((cl, active)) = cur_layer_active {
            if cl + 1 == nl {
                g.coact.boost_next(cl, active, &mut scores, &mut cands, &g.slot_of_key);
            }
        }
        cands.sort_unstable_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        cands.truncate(lim);
        cands.into_iter().map(|eu| nbase + eu).collect()
    }

    /// Stage-2 refined prefetch called during `s1` -> `run_mid` overlap using true post-MoE + post-Engram residual.
    pub fn refine_prefetch(&self, layer: usize, pred: &[i64], wts: &[f32], rows: i64) {
        if !prefetch_s2_on() || layer >= self.meta.n_layers || pred.is_empty() {
            return;
        }
        let mut g = self.inner.lock().unwrap();
        let wanted = self.select_prefetch_keys_locked(&mut g, layer, pred, Some(wts), rows, None, 0.0, None);
        let base = layer * self.meta.n_experts;
        let (submitted, canceled, abandoned, dropped) =
            g.io.refine_prefetch(&wanted, base..base + self.meta.n_experts);
        g.stats.prefetch_issued += submitted as u64;
        g.stats.prefetch_canceled += canceled as u64;
        g.stats.prefetch_abandoned += abandoned as u64;
        g.stats.prefetch_dropped += dropped as u64;
    }

    /// Ensures every expert in `active_experts` (slice of expert IDs in `0..384` for `layer`) is resident in the GPU
    /// cache pool, settles any pending prefetches, uploads `slot_devs[layer]` if changed, and returns `&self.slot_devs[layer]`.
    /// Optional `next_pred` issues L+1 predicted reads (fused with CoactTable), and optional `next2_pred` fills idle
    /// NVMe slots with high-confidence L+2 predictions when L+1 has spare headroom!
    pub fn ensure_layer(
        &self,
        layer: usize,
        active_experts: &[i64],
        active_wts: Option<&[f32]>,
        next_pred: Option<(usize, &[i64], super::ahead::Ranking<'_>, i64)>,
        next2_pred: Option<(usize, &[i64], Option<&[f32]>, i64)>,
    ) -> &Tensor {
        let t0 = Instant::now();
        let ne = self.meta.n_experts;
        let base = layer * ne;
        // Deduplicate active experts in deterministic ascending order (identical across TP ranks!)
        let mut hit_cnt = [0u32; 384];
        let mut hit_e2 = [0.0f32; 384];
        let mut uniq = Vec::with_capacity(active_experts.len().min(ne));
        for (idx_i, &e) in active_experts.iter().enumerate() {
            if e < 0 { continue; }
            let eu = e as usize;
            if eu < ne {
                if hit_cnt[eu] == 0 {
                    uniq.push(eu);
                }
                hit_cnt[eu] += 1;
                if let Some(ws) = active_wts {
                    if idx_i < ws.len() {
                        let w = ws[idx_i];
                        hit_e2[eu] += w * w;
                    }
                }
            }
        }
        uniq.sort_unstable();

        let el_on = energy_lfu_on();
        let mut g = self.inner.lock().unwrap();
        let teach = !g.synthetic();
        if teach {
            g.coact.observe(layer, &uniq);
            if let Some(f) = &mut g.forecast { f.observe(layer, &hit_cnt); }
        }
        g.clock += 1;
        g.pin_gen += 1;
        let clock = g.clock;
        let pin = g.pin_gen;
        g.note_access(layer, &uniq, false);
        g.stats.total_lookups += uniq.len() as u64;

        let mut misses = Vec::new();
        for &e in &uniq {
            let k = base + e;
            let inc_hits = if el_on { hit_cnt[e] } else { 1 };
            if teach { g.key_hits[k] = g.key_hits[k].saturating_add(inc_hits); }
            let s = g.slot_of_key[k];
            if g.admission.is_some() {
                if s >= 0 {
                    g.pin_stamp[s as usize] = pin;
                    g.stats.cache_hits += 1;
                } else {
                    misses.push(k);
                }
                continue;
            }
            let prev_seen = g.last_seen[k];
            let mut periodic_bonus = 0.0f32;
            if s3fifo_on() && prev_seen > 0 && clock > prev_seen {
                let dt = (clock - prev_seen) as f32;
                let ema = if g.reuse_ema[k] == 0.0 { dt } else { 0.7 * g.reuse_ema[k] + 0.3 * dt };
                g.reuse_ema[k] = ema;
                if ema <= 600.0 { periodic_bonus = 0.5; }
            }
            g.last_seen[k] = clock;
            if s >= 0 {
                let su = s as usize;
                let age = clock.saturating_sub(g.slot_stamp[su]).min((DECAY_LUT_LEN - 1) as u64) as usize;
                let mut promo_bonus = 0.0f32;
                if s3fifo_on() && g.slot_tier[su] == 0 {
                    g.slot_tier[su] = 1;
                    g.prob_count = g.prob_count.saturating_sub(1);
                    promo_bonus = 1.5;
                }
                let boost = if el_on { 0.5 + 0.5 * (hit_cnt[e] as f32) + 4.0 * hit_e2[e] } else { 1.0 };
                g.slot_score[su] = g.slot_score[su] * g.decay_lut[age] + boost + promo_bonus + periodic_bonus;
                g.slot_stamp[su] = clock;
                g.pin_stamp[su] = pin;
                g.stats.cache_hits += 1;
            } else {
                misses.push(k);
            }
        }

        // Settle in-flight prefetches for this layer (preserve L+1 prefetches if L+2 lookahead is enabled!)
        let keep_future = ((prefetch_l2_on() || prefetch_l2_idle_on()) && layer + 1 < self.meta.n_layers).then_some((layer + 1, ne));
        g.plan_misses(layer,&uniq,&misses,Some(&hit_cnt),active_experts.len());
        let (mut ready, promoted, canceled, abandoned, dropped) = g.io.settle_for_demand(&misses, keep_future, Some((layer, active_experts.len())));
        g.stats.prefetch_landed_hits += ready.len() as u64;
        g.stats.prefetch_promoted += promoted as u64;
        g.stats.prefetch_canceled += canceled as u64;
        g.stats.prefetch_abandoned += abandoned as u64;
        g.stats.prefetch_dropped += dropped as u64;
        g.stats.demand_misses += misses.len() as u64;
        Self::update_layer_stats_locked(&mut g, layer, uniq.len(), misses.len(), ready.len() + promoted, abandoned + dropped);

        let mut dirty = false;
        if !misses.is_empty() {
            // Helper closure to scatter-copy all currently ready staged experts into GPU slots and recycle their buffers
            let flush_ready = |g: &mut CacheInner, ready: &mut Vec<(usize, usize)>, dirty: &mut bool| {
                if ready.is_empty() {
                    return;
                }
                // Deterministic slot assignment in ascending key order so TP ranks stay 100% lockstep!
                ready.sort_unstable_by_key(|&(k, _)| k);
                let mut copies = Vec::with_capacity(ready.len());
                let mut bufs = Vec::with_capacity(ready.len());
                for (k, buf_id) in ready.drain(..) {
                    let hc = hit_cnt[k - base];
                    let (slot, init_s) = Self::alloc_slot_s3(g, k, hc, false, self.main_slots, self.slots, ne);
                    g.slot_of_key[k] = slot as i32;
                    g.key_of_slot[slot] = k as i32;
                    g.slot_score[slot] = init_s;
                    g.slot_stamp[slot] = clock;
                    g.pin_stamp[slot] = pin;
                    g.slot_shadow[layer][k - base] = slot as i32;
                    copies.push((buf_id, slot as i32));
                    bufs.push((k, buf_id));
                    *dirty = true;
                }
                self.scatter_batch_locked(g, &copies);
                let ev = g.io.record_event();
                g.io.release_bufs_tagged(&bufs, ev);
            };
            // Collect keys still needing I/O BEFORE flushing `ready` (since `ready` already landed from prefetch).
            // Put promoted in-flight keys first so they finish soonest and release their staging buffers immediately!
            let mut remaining: Vec<usize> = misses.iter().copied().filter(|k| !ready.iter().any(|(rk, _)| rk == k)).collect();
            g.io.prioritize_staged(&mut remaining);
            // Flush prefetch hits immediately so their staging buffers return to `free_bufs` before demand submission!
            flush_ready(&mut g, &mut ready, &mut dirty);
            // Pre-allocate slots in ascending key order (100% deterministic TP lockstep), then stream completions per expert!
            if !remaining.is_empty() {
                let mut alloc_keys = remaining.clone();
                alloc_keys.sort_unstable();
                let mut slot_map = [-1i32; 384];
                for k in alloc_keys {
                    let e = k - base;
                    let hc = hit_cnt[e];
                    let (slot, init_s) = Self::alloc_slot_s3(&mut g, k, hc, false, self.main_slots, self.slots, ne);
                    g.slot_of_key[k] = slot as i32;
                    g.key_of_slot[slot] = k as i32;
                    g.slot_score[slot] = init_s;
                    g.slot_stamp[slot] = clock;
                    g.pin_stamp[slot] = pin;
                    g.slot_shadow[layer][e] = slot as i32;
                    slot_map[e] = slot as i32;
                    dirty = true;
                }
                let max_inflight = prefill_batch();
                let mut in_flight: Vec<usize> = Vec::with_capacity(max_inflight);
                while !remaining.is_empty() || !in_flight.is_empty() || !ready.is_empty() {
                    if !remaining.is_empty() && in_flight.len() < max_inflight {
                        let avail = g.io.free_buf_count();
                        let room = (max_inflight - in_flight.len()).min(if in_flight.is_empty() && ready.is_empty() { avail.max(1) } else { avail });
                        if room > 0 {
                            let take = remaining.len().min(room);
                            let batch: Vec<usize> = remaining.drain(..take).collect();
                            let more = g.io.submit_demand_batch(&batch, &mut ready);
                            in_flight.extend(more);
                        }
                    }
                    let need_flush = !ready.is_empty()
                        && (in_flight.is_empty() || ready.len() >= 8 || g.io.free_buf_count() <= 8);
                    if need_flush {
                        let mut copies = Vec::with_capacity(ready.len());
                        let mut bufs = Vec::with_capacity(ready.len());
                        for (k, buf_id) in ready.drain(..) {
                            copies.push((buf_id, slot_map[k - base]));
                            bufs.push((k, buf_id));
                        }
                        self.scatter_batch_locked(&mut g, &copies);
                        let ev = g.io.record_event();
                        g.io.release_bufs_tagged(&bufs, ev);
                        if !remaining.is_empty() && in_flight.len() < max_inflight {
                            continue;
                        }
                    }
                    if !in_flight.is_empty() {
                        g.io.wait_some_demand(&mut in_flight, &mut ready);
                    }
                }
            }
        }

        // Upload layer's updated slot_of_e table (1.5 KiB) when any slot changed
        if dirty {
            self.upload_layer_slots_locked(&g, layer);
        }

        // Issue L+1 predicted misses (fused with CoactTable), and if L+1 leaves spare NVMe slots,
        // fill remaining slots with high-confidence L+2 lookahead predictions!
        let mut pkeys: Vec<usize> = Vec::new();
        if let Some((nl, pred, wts, rows)) = next_pred {
            if prefetch_s1_on() && nl < self.meta.n_layers && !pred.is_empty() {
                pkeys = self.select_next_locked(&mut g, nl, pred, wts, rows, layer, &uniq);
            }
            let lim = max_prefetch_experts(rows);
            if prefetch_l2_on() && pkeys.len() < lim {
                if let Some((nl2, pred2, wts2, rows2)) = next2_pred {
                    if nl2 < self.meta.n_layers && !pred2.is_empty() {
                        let spare = lim - pkeys.len();
                        let p2 = self.select_prefetch_keys_locked(&mut g, nl2, pred2, wts2, rows2, Some(spare), 0.12, None);
                        pkeys.extend(p2);
                    }
                }
            } else if prefetch_l2_idle_on() && pkeys.is_empty() {
                if let Some((nl2, pred2, wts2, rows2)) = next2_pred {
                    if nl2 < self.meta.n_layers && !pred2.is_empty() {
                        let p2 = self.select_prefetch_keys_locked(&mut g, nl2, pred2, wts2, rows2, Some(2.min(lim)), 0.22, None);
                        pkeys.extend(p2);
                    }
                }
            }
        }
        if !pkeys.is_empty() && !(adapt_pf_on() && g.io.demand_busy()) {
            let n = g.io.enqueue_prefetch(&pkeys, false);
            g.stats.prefetch_issued += n as u64;
        }

        g.stats.io_wait_us += t0.elapsed().as_micros() as u64;
        if g.stats.calls % 16000 == 0 {
            self.save_hot_hits_locked(&g.key_hits);
            if hot_save_on() { g.coact.save(); }
        }
        if log_on() && g.stats.calls % 4000 == 0 {
            let s = &g.stats;
            let hr = 100.0 * s.cache_hits as f64 / s.total_lookups.max(1) as f64;
            eprintln!(
                "[ds41-excache] calls={} lookups={} hit={:.2}% miss={} l2={} pf(iss={},land={},prom={},canc={},abnd={},drop={}) wait={:.1}ms",
                s.calls, s.total_lookups, hr, s.demand_misses, g.io.pool.staged_l2_hits,
                s.prefetch_issued, s.prefetch_landed_hits, s.prefetch_promoted, s.prefetch_canceled, s.prefetch_abandoned, s.prefetch_dropped,
                s.io_wait_us as f64 / 1e3
            );
        }
        &self.slot_devs[layer]
    }

    /// Split-MoE prefill phase 1: pins all currently-cached hot experts (+ any already-landed prefetches),
    /// uploads `slot_hot` (`-1` for cold experts), kicks off NVMe demand reads for cold experts asynchronously,
    /// and returns `(Some((slot_hot, state)), None)` so GPU can immediately run hot experts in parallel with SSD I/O!
    /// Falls back to `(None, Some(slot_all))` when split is disabled or hot/cold counts are too small.
    pub fn begin_layer_split(&self, layer: usize, active_experts: &[i64]) -> (Option<(&Tensor, SplitPrefill)>, Option<&Tensor>) {
        if !split_prefill_on() {
            return (None, Some(self.ensure_layer(layer, active_experts, None, None, None)));
        }
        let ne = self.meta.n_experts;
        let mut seen = [false; 384];
        let mut uniq = Vec::with_capacity(active_experts.len().min(ne));
        for &e in active_experts {
            let eu = e as usize;
            if eu < ne && !seen[eu] {
                seen[eu] = true;
                uniq.push(eu);
            }
        }
        uniq.sort_unstable();

        self.begin_layer_unique(layer, uniq, active_experts.len(), false)
    }

    pub fn begin_layer_packet(&self, layer: usize, top: &Tensor, bits: Option<&Tensor>) -> (Option<(&Tensor, SplitPrefill)>, Option<&Tensor>) {
        if let Some(bits) = bits.filter(|_| split_prefill_on() && self.meta.n_experts == 384) {
            return self.begin_layer_unique(layer, super::kern::presence_ids(bits), top.numel(), false);
        }
        self.begin_layer_split(layer, &Vec::<i64>::try_from(top).unwrap())
    }

    fn begin_layer_unique(&self, layer: usize, uniq: Vec<usize>, lookups: usize, replay: bool) -> (Option<(&Tensor, SplitPrefill)>, Option<&Tensor>) {
        let t0 = Instant::now();
        let ne = self.meta.n_experts;
        let base = layer * ne;
        let scan_resist = scan_resist_on();
        let mut g = self.inner.lock().unwrap();
        if let Some(f) = &mut g.forecast { f.reset(); }
        g.scan_lookups = lookups;
        if !scan_resist {
            g.clock += 1;
        }
        g.pin_gen += 1;
        let clock = g.clock;
        let pin = g.pin_gen;
        g.note_access(layer, &uniq, true);
        g.stats.total_lookups += uniq.len() as u64;

        let mut hot_count = 0usize;
        let mut misses = Vec::new();
        for &e in &uniq {
            let k = base + e;
            if !scan_resist && !g.synthetic() {
                g.key_hits[k] = g.key_hits[k].saturating_add(1);
            }
            let s = g.slot_of_key[k];
            if s >= 0 {
                let su = s as usize;
                if !scan_resist {
                    let age = clock.saturating_sub(g.slot_stamp[su]).min((DECAY_LUT_LEN - 1) as u64) as usize;
                    g.slot_score[su] = g.slot_score[su] * g.decay_lut[age] + 1.0;
                    g.slot_stamp[su] = clock;
                }
                g.pin_stamp[su] = pin;
                g.stats.cache_hits += 1;
                hot_count += 1;
            } else {
                misses.push(k);
            }
        }

        g.plan_misses(layer,&uniq,&misses,None,lookups);
        let (mut ready, promoted, canceled, abandoned, dropped) = g.io.settle_for_demand(&misses, None, Some((layer, lookups)));
        g.stats.prefetch_landed_hits += ready.len() as u64;
        g.stats.prefetch_promoted += promoted as u64;
        g.stats.prefetch_canceled += canceled as u64;
        g.stats.prefetch_abandoned += abandoned as u64;
        g.stats.prefetch_dropped += dropped as u64;
        g.stats.demand_misses += misses.len() as u64;
        g.last_scan_misses = misses.len();
        if adapt_pf_on() {
            let pf_good = ready.len() + promoted;
            let pf_bad = canceled + abandoned + dropped;
            if pf_good + pf_bad > 0 {
                let prec = pf_good as f32 / (pf_good + pf_bad) as f32;
                g.pf_scan_prec_ema[layer] = 0.85 * g.pf_scan_prec_ema[layer] + 0.15 * prec;
            }
        }

        let mut remaining: Vec<usize> = misses.iter().copied().filter(|k| !ready.iter().any(|(rk, _)| rk == k)).collect();
        g.io.prioritize_staged(&mut remaining);

        let mut dirty = false;
        if !ready.is_empty() {
            ready.sort_unstable_by_key(|&(k, _)| k);
            let mut copies = Vec::with_capacity(ready.len());
            let mut bufs = Vec::with_capacity(ready.len());
            for (k, buf_id) in ready.drain(..) {
                let (slot, init_s) = Self::alloc_slot_s3(&mut g, k, 1, true, self.main_slots, self.slots, ne);
                g.slot_of_key[k] = slot as i32;
                g.key_of_slot[slot] = k as i32;
                g.slot_score[slot] = init_s;
                g.slot_stamp[slot] = clock;
                g.pin_stamp[slot] = pin;
                g.slot_shadow[layer][k - base] = slot as i32;
                copies.push((buf_id, slot as i32));
                bufs.push(buf_id);
                hot_count += 1;
                dirty = true;
            }
            self.scatter_batch_locked(&mut g, &copies);
            let ev = g.io.record_event();
            g.io.release_bufs(&bufs, ev);
        }

        // If no split is worthwhile, finish synchronously with per-expert streaming completion
        let pf_batch = prefill_batch();
        let short = ne == 384 && super::model::ordered_split() && short_split(lookups, hot_count, remaining.len(), split_tail());
        if log_on() && short_split(lookups, hot_count, remaining.len(), 1) {
            g.stats.short_tails[if short { 0 } else { remaining.len() }] += 1;
        }
        let tail = replay && ne == 384 && super::model::ordered_split()
            && g.admission.is_some() && g.io.pages.is_none()
            && super::window_scan::split_threshold().is_some_and(|min|
                super::window_scan::split_tail(layer, lookups, hot_count, remaining.len(), min));
        if tail {
            static NOTE: std::sync::Once = std::sync::Once::new();
            NOTE.call_once(|| eprintln!(
                "[ds41-window] split replay tail layer={layer} hot={hot_count} pending={}",
                remaining.len()
            ));
        }
        if !tail && !short && (hot_count < 16 || remaining.len() < 16) {
            if !remaining.is_empty() {
                let mut alloc_keys = remaining.clone();
                alloc_keys.sort_unstable();
                let mut slot_map = [-1i32; 384];
                for k in alloc_keys {
                    let e = k - base;
                    let (slot, init_s) = Self::alloc_slot_s3(&mut g, k, 1, true, self.main_slots, self.slots, ne);
                    g.slot_of_key[k] = slot as i32;
                    g.key_of_slot[slot] = k as i32;
                    g.slot_score[slot] = init_s;
                    g.slot_stamp[slot] = clock;
                    g.pin_stamp[slot] = pin;
                    g.slot_shadow[layer][e] = slot as i32;
                    slot_map[e] = slot as i32;
                    dirty = true;
                }
                let mut in_flight: Vec<usize> = Vec::with_capacity(pf_batch);
                while !remaining.is_empty() || !in_flight.is_empty() || !ready.is_empty() {
                    if !remaining.is_empty() && in_flight.len() < pf_batch {
                        let avail = g.io.free_buf_count();
                        let room = (pf_batch - in_flight.len()).min(if in_flight.is_empty() && ready.is_empty() { avail.max(1) } else { avail });
                        if room > 0 {
                            let take = remaining.len().min(room);
                            let batch: Vec<usize> = remaining.drain(..take).collect();
                            let more = g.io.submit_demand_batch(&batch, &mut ready);
                            in_flight.extend(more);
                        }
                    }
                    let need_flush = !ready.is_empty()
                        && (in_flight.is_empty() || ready.len() >= 8 || g.io.free_buf_count() <= 8);
                    if need_flush {
                        let mut copies = Vec::with_capacity(ready.len());
                        let mut bufs = Vec::with_capacity(ready.len());
                        for (k, buf_id) in ready.drain(..) {
                            copies.push((buf_id, slot_map[k - base]));
                            bufs.push(buf_id);
                        }
                        self.scatter_batch_locked(&mut g, &copies);
                        let ev = g.io.record_event();
                        g.io.release_bufs(&bufs, ev);
                        if !remaining.is_empty() && in_flight.len() < pf_batch {
                            continue;
                        }
                    }
                    if !in_flight.is_empty() {
                        g.io.wait_some_demand(&mut in_flight, &mut ready);
                    }
                }
            }
            if dirty {
                self.upload_layer_slots_locked(&g, layer);
            }
            g.stats.io_wait_us += t0.elapsed().as_micros() as u64;
            return (None, Some(&self.slot_devs[layer]));
        }

        // Upload `slot_hot` (`aux[0]`): hot + landed experts have slot >= 0, remaining cold experts have -1!
        self.upload_layer_slots_locked(&g, layer);
        if async_scatter_on() {
            // Order `scatter_stream` after all prior main-stream work (previous layer's MoE) BEFORE Pass 1 (HOT) launches.
            self.scatter_st.fork_from_main();
        }
        let take = remaining.len().min(pf_batch).min(g.io.free_buf_count().max(1));
        let batch: Vec<usize> = remaining.drain(..take).collect();
        let cur_pending = g.io.submit_demand_batch(&batch, &mut ready);
        (
            Some((
                &self.slot_devs[layer],
                SplitPrefill { layer, remaining, cur_pending, ready, clock, pin, t0 },
            )),
            None,
        )
    }

    /// Split-MoE prefill phase 2: completes all cold expert NVMe reads while Pass 1 runs on GPU,
    /// scatters them into unpinned cache slots on the async `scatter_stream` (overlapped with Pass 1 HOT GEMMs!),
    /// then orders the full table update on the main stream. Ordered
    /// append can consume it directly. Legacy calls use a separate map.
    pub fn finish_layer_split(&self, sp: SplitPrefill, next_layer: usize, prefetch_next: usize) -> &Tensor {
        self.finish_split(sp, next_layer, prefetch_next, None, None)
    }

    pub(super) fn wave_size(&self, sp: &SplitPrefill, rows: i64, width: i64, topk: i64) -> Option<usize> {
        static TARGET: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let target = (*TARGET.get_or_init(|| std::env::var("DS41_EXPERT_WAVES").ok()
            .and_then(|v| v.parse().ok()).filter(|n| (4..=64).contains(n))))?;
        let pending = sp.remaining.len() + sp.cur_pending.len() + sp.ready.len();
        (rows == 128 && topk == 6 && (20..39).contains(&sp.layer)
            && self.meta.n_experts == 384 && self.cold_dev.numel() == 384 && matches!(width, 768 | 1152)
            && matches!(self.pool, PoolStorage::S2 { .. }) && !crate::tp::graph::capturing()
            && pending >= target + target.div_ceil(2)).then_some(target)
    }

    pub(super) fn finish_window_split(&self, sp: SplitPrefill, next_layer: usize, limit: usize,
                                      packet: Option<&mut super::window_scan::Packet>,
                                      waves: Option<(usize, &mut dyn FnMut(&Tensor))>) -> &Tensor {
        let plan = packet.and_then(|p| {
            let (cap, gap) = super::window_scan::config()?;
            let depth = super::window_scan::early_limit();
            (depth != 0 && limit != 0 && prefetch_on() && scan_pf() && next_layer < self.meta.n_layers)
                .then_some((p, cap.min(limit), gap, depth))
        });
        self.finish_split(sp, next_layer, 0, plan, waves)
    }

    fn finish_split(&self, mut sp: SplitPrefill, next_layer: usize, prefetch_next: usize,
                    mut plan: Option<(&mut super::window_scan::Packet, usize, u16, usize)>,
                    sink: Option<(usize, &mut dyn FnMut(&Tensor))>) -> &Tensor {
        let ne = self.meta.n_experts;
        let layer = sp.layer;
        let base = layer * ne;
        let use_async = async_scatter_on();
        let scatter_st = if use_async { self.scatter_st.stream } else { unsafe { rs_current_stream() } };
        let mut any_scattered = false;
        let mut g = self.inner.lock().unwrap();
        // Pre-allocate cache slots for every cold expert in exact ascending key order so TP ranks stay
        // 100% deterministic lockstep while NVMe completions scatter and recycle buffers per expert!
        let mut all_cold = Vec::with_capacity(sp.ready.len() + sp.cur_pending.len() + sp.remaining.len());
        for &(k, _) in &sp.ready { all_cold.push(k); }
        all_cold.extend_from_slice(&sp.cur_pending);
        all_cold.extend_from_slice(&sp.remaining);
        all_cold.sort_unstable();
        all_cold.dedup();
        let mut waves = sink.map(|(size, submit)| (WaveSlots::new(size, all_cold.len()), submit));
        let mut slot_map = [-1i32; 384];
        for k in all_cold {
            let e = k - base;
            let (slot, init_s) = Self::alloc_slot_s3(&mut g, k, 1, true, self.main_slots, self.slots, ne);
            g.slot_of_key[k] = slot as i32;
            g.key_of_slot[slot] = k as i32;
            g.slot_score[slot] = init_s;
            g.slot_stamp[slot] = sp.clock;
            g.pin_stamp[slot] = sp.pin;
            g.slot_shadow[layer][e] = slot as i32;
            slot_map[e] = slot as i32;
        }
        let max_inflight = prefill_batch();
        let mut in_flight = sp.cur_pending;
        while !sp.ready.is_empty() || !in_flight.is_empty() || !sp.remaining.is_empty() {
            if !sp.remaining.is_empty() && in_flight.len() < max_inflight {
                let avail = g.io.free_buf_count();
                let room = (max_inflight - in_flight.len()).min(if in_flight.is_empty() && sp.ready.is_empty() { avail.max(1) } else { avail });
                if room > 0 {
                    let take = sp.remaining.len().min(room);
                    let batch: Vec<usize> = sp.remaining.drain(..take).collect();
                    let more = g.io.submit_demand_batch(&batch, &mut sp.ready);
                    in_flight.extend(more);
                }
            }
            // At this point every victim has been chosen and every
            // remaining demand is already queued. Only pread workers with
            // no queued demand can start filling these speculative slots.
            if plan.as_ref().is_some_and(|(_, cap, _, depth)| {
                super::window_scan::eligible(next_layer, sp.remaining.len(), in_flight.len(), *depth)
                    && g.io.pool.len() >= 8 + cap
            }) {
                let (packet, cap, gap, _) = plan.take().unwrap();
                let submitted = Self::window_locked(&mut g, next_layer, cap, packet, gap);
                packet.issued = true;
                if submitted > 0 {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| eprintln!("[ds41-window] early submit={submitted} current_pending={}", in_flight.len()));
                }
            }
            let need_flush = !sp.ready.is_empty()
                && (in_flight.is_empty() || sp.ready.len() >= 8 || g.io.free_buf_count() <= 8);
            if need_flush {
                let mut copies = Vec::with_capacity(sp.ready.len());
                let mut bufs = Vec::with_capacity(sp.ready.len());
                for (k, buf_id) in sp.ready.drain(..) {
                    if let Some((w, _)) = &mut waves { w.add(k - base, slot_map[k - base]); }
                    copies.push((buf_id, slot_map[k - base]));
                    bufs.push(buf_id);
                }
                self.scatter_batch_locked_on(&mut g, &copies, scatter_st);
                let ev = g.io.record_event_on(scatter_st);
                g.io.release_bufs(&bufs, ev);
                any_scattered = true;
                if let Some((w, submit)) = &mut waves {
                    if w.ready() {
                        // Bind only slots that have crossed a scatter fence.
                        // The snapshot and both GEMMs run on the main stream;
                        // subsequent scatter writes use other, pinned slots.
                        if use_async { self.scatter_st.join_to_main(); }
                        self.upload_slots(&g, &self.cold_dev, &w.map);
                        submit(&self.cold_dev);
                        w.advance();
                        any_scattered = false;
                    }
                }
                if !sp.remaining.is_empty() && in_flight.len() < max_inflight {
                    continue;
                }
            }
            if !in_flight.is_empty() {
                g.io.wait_some_demand(&mut in_flight, &mut sp.ready);
            }
        }
        if let Some((w, _)) = &waves {
            w.finish();
            if w.issued > 1 {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| eprintln!("[ds41-wave] layer={layer} target={} batches={}", w.target, w.issued));
            }
        }
        if use_async && any_scattered {
            self.scatter_st.join_to_main();
        }
        if !union_map() { self.upload_slots(&g, &self.cold_dev, &slot_map[..ne]); }
        self.upload_layer_slots_locked(&g, layer);
        g.stats.io_wait_us += sp.t0.elapsed().as_micros() as u64;
        if g.stats.calls % 16000 == 0 {
            self.save_hot_hits_locked(&g.key_hits);
            if hot_save_on() { g.coact.save(); }
        }
        if log_on() && g.stats.calls % 4000 == 0 {
            let s = &g.stats;
            let hr = 100.0 * s.cache_hits as f64 / s.total_lookups.max(1) as f64;
            eprintln!(
                "[ds41-excache] calls={} lookups={} hit={:.2}% miss={} l2={} pf(iss={},land={},prom={},canc={},abnd={},drop={}) wait={:.1}ms",
                s.calls, s.total_lookups, hr, s.demand_misses, g.io.pool.staged_l2_hits,
                s.prefetch_issued, s.prefetch_landed_hits, s.prefetch_promoted, s.prefetch_canceled, s.prefetch_abandoned, s.prefetch_dropped,
                s.io_wait_us as f64 / 1e3
            );
        }
        drop(g);
        if prefetch_next > 0 {
            self.prefetch_layer_missing(next_layer, prefetch_next);
        }
        if union_map() { &self.slot_devs[layer] } else { &self.cold_dev }
    }

    /// Multi-row Verify Split-MoE phase 1: if `rows >= 4` and at least 2 cold experts need NVMe I/O (with >= 8 hot experts),
    /// returns `Some((slot_hot, sp))` so GPU computes hot experts while NVMe reads cold experts in parallel.
    /// Otherwise completes synchronously (fast path when 0-1 misses) and returns `None` (caller runs captured `s3b` graph!).
    pub fn begin_verify_split(
        &self,
        layer: usize,
        active_experts: &[i64],
        active_wts: Option<&[f32]>,
        rows: i64,
        next_pred: Option<(usize, &[i64], super::ahead::Ranking<'_>, i64)>,
        next2_pred: Option<(usize, &[i64], Option<&[f32]>, i64)>,
        early: bool,
    ) -> (Option<(&Tensor, SplitVerify)>, bool) {
        if !split_verify_on() || rows < split_min_rows() {
            let _ = self.ensure_layer(layer, active_experts, active_wts, next_pred, next2_pred);
            debug_assert!(!early);
            return (None, false);
        }
        let t0 = Instant::now();
        let ne = self.meta.n_experts;
        let base = layer * ne;
        let mut hit_cnt = [0u32; 384];
        let mut hit_e2 = [0.0f32; 384];
        let mut uniq = Vec::with_capacity(active_experts.len().min(ne));
        for (idx_i, &e) in active_experts.iter().enumerate() {
            if e < 0 { continue; }
            let eu = e as usize;
            if eu < ne {
                if hit_cnt[eu] == 0 {
                    uniq.push(eu);
                }
                hit_cnt[eu] += 1;
                if let Some(ws) = active_wts {
                    if idx_i < ws.len() {
                        let w = ws[idx_i];
                        hit_e2[eu] += w * w;
                    }
                }
            }
        }
        uniq.sort_unstable();

        let el_on = energy_lfu_on();
        let mut g = self.inner.lock().unwrap();
        let teach = !g.synthetic();
        if teach {
            g.coact.observe(layer, &uniq);
            if let Some(f) = &mut g.forecast { f.observe(layer, &hit_cnt); }
        }
        g.clock += 1;
        g.pin_gen += 1;
        let clock = g.clock;
        let pin = g.pin_gen;
        g.note_access(layer, &uniq, false);
        g.stats.total_lookups += uniq.len() as u64;

        let mut hot_count = 0usize;
        let mut misses = Vec::new();
        for &e in &uniq {
            let k = base + e;
            let inc_hits = if el_on { hit_cnt[e] } else { 1 };
            if teach { g.key_hits[k] = g.key_hits[k].saturating_add(inc_hits); }
            let s = g.slot_of_key[k];
            if g.admission.is_some() {
                if s >= 0 {
                    g.pin_stamp[s as usize] = pin;
                    g.stats.cache_hits += 1;
                    hot_count += 1;
                } else {
                    misses.push(k);
                }
                continue;
            }
            let prev_seen = g.last_seen[k];
            let mut periodic_bonus = 0.0f32;
            if s3fifo_on() && prev_seen > 0 && clock > prev_seen {
                let dt = (clock - prev_seen) as f32;
                let ema = if g.reuse_ema[k] == 0.0 { dt } else { 0.7 * g.reuse_ema[k] + 0.3 * dt };
                g.reuse_ema[k] = ema;
                if ema <= 600.0 { periodic_bonus = 0.5; }
            }
            g.last_seen[k] = clock;
            if s >= 0 {
                let su = s as usize;
                let age = clock.saturating_sub(g.slot_stamp[su]).min((DECAY_LUT_LEN - 1) as u64) as usize;
                let mut promo_bonus = 0.0f32;
                if s3fifo_on() && g.slot_tier[su] == 0 {
                    g.slot_tier[su] = 1;
                    g.prob_count = g.prob_count.saturating_sub(1);
                    promo_bonus = 1.5;
                }
                let boost = if el_on { 0.5 + 0.5 * (hit_cnt[e] as f32) + 4.0 * hit_e2[e] } else { 1.0 };
                g.slot_score[su] = g.slot_score[su] * g.decay_lut[age] + boost + promo_bonus + periodic_bonus;
                g.slot_stamp[su] = clock;
                g.pin_stamp[su] = pin;
                g.stats.cache_hits += 1;
                hot_count += 1;
            } else {
                misses.push(k);
            }
        }

        let keep_future = ((prefetch_l2_on() || prefetch_l2_idle_on()) && layer + 1 < self.meta.n_layers).then_some((layer + 1, ne));
        g.plan_misses(layer,&uniq,&misses,Some(&hit_cnt),active_experts.len());
        let (mut ready, promoted, canceled, abandoned, dropped) = g.io.settle_for_demand(&misses, keep_future, None);
        g.stats.prefetch_landed_hits += ready.len() as u64;
        g.stats.prefetch_promoted += promoted as u64;
        g.stats.prefetch_canceled += canceled as u64;
        g.stats.prefetch_abandoned += abandoned as u64;
        g.stats.prefetch_dropped += dropped as u64;
        g.stats.demand_misses += misses.len() as u64;
        Self::update_layer_stats_locked(&mut g, layer, uniq.len(), misses.len(), ready.len() + promoted, abandoned + dropped);

        let mut remaining: Vec<usize> = misses.iter().copied().filter(|k| !ready.iter().any(|(rk, _)| rk == k)).collect();
        g.io.prioritize_staged(&mut remaining);

        let mut dirty = false;
        if !ready.is_empty() {
            ready.sort_unstable_by_key(|&(k, _)| k);
            let mut copies = Vec::with_capacity(ready.len());
            let mut bufs = Vec::with_capacity(ready.len());
            for (k, buf_id) in ready.drain(..) {
                let hc = hit_cnt[k - base];
                let (slot, init_s) = Self::alloc_slot_s3(&mut g, k, hc, false, self.main_slots, self.slots, ne);
                g.slot_of_key[k] = slot as i32;
                g.key_of_slot[slot] = k as i32;
                g.slot_score[slot] = init_s;
                g.slot_stamp[slot] = clock;
                g.pin_stamp[slot] = pin;
                g.slot_shadow[layer][k - base] = slot as i32;
                copies.push((buf_id, slot as i32));
                bufs.push((k, buf_id));
                hot_count += 1;
                dirty = true;
            }
            self.scatter_batch_locked(&mut g, &copies);
            let ev = g.io.record_event();
            g.io.release_bufs_tagged(&bufs, ev);
        }

        // Fast path: 0-1 cold misses -> finish synchronously so caller runs zero-overhead captured graph s3b!
        if hot_count < split_min_hot() || remaining.len() < split_min_miss() {
            if !remaining.is_empty() {
                // Even with no hot expert this can be a large verify.
                // Reserve in the original sorted order, independent of
                // promotions and available IO buffers on each rank.
                // The device map is uploaded only after every scatter.
                for &k in &misses {
                    if g.slot_of_key[k] >= 0 { continue; }
                    let hc = hit_cnt[k - base];
                    let (slot, init_s) = Self::alloc_slot_s3(&mut g, k, hc, false, self.main_slots, self.slots, ne);
                    g.slot_of_key[k] = slot as i32;
                    g.key_of_slot[slot] = k as i32;
                    g.slot_score[slot] = init_s;
                    g.slot_stamp[slot] = clock;
                    g.pin_stamp[slot] = pin;
                    g.slot_shadow[layer][k - base] = slot as i32;
                }
                // No new lookahead until all batches have been returned.
                let room = g.io.initial_room().min(remaining.len());
                let mut copies = Vec::with_capacity(room);
                let mut bufs = Vec::with_capacity(room);
                for batch in remaining.chunks(room) {
                    g.io.fetch_demand_batch(batch, &mut ready);
                    ready.sort_unstable_by_key(|&(k, _)| k);
                    copies.clear();
                    bufs.clear();
                    for (k, buf_id) in ready.drain(..) {
                        let slot = g.slot_of_key[k];
                        debug_assert!(slot >= 0);
                        copies.push((buf_id, slot));
                        bufs.push((k, buf_id));
                    }
                    self.scatter_batch_locked(&mut g, &copies);
                    let ev = g.io.record_event();
                    g.io.release_bufs_tagged(&bufs, ev);
                }
                dirty = true;
            }
            if dirty {
                self.upload_layer_slots_locked(&g, layer);
            }
            let mut pkeys = Vec::new();
            if let Some((nl, pred, wts, rows)) = next_pred {
                if prefetch_s1_on() && nl < self.meta.n_layers && !pred.is_empty() {
                    pkeys = self.select_next_locked(&mut g, nl, pred, wts, rows, layer, &uniq);
                }
                let lim = max_prefetch_experts(rows);
                if prefetch_l2_on() && pkeys.len() < lim {
                    if let Some((nl2, pred2, wts2, rows2)) = next2_pred {
                        if nl2 < self.meta.n_layers && !pred2.is_empty() {
                            let spare = lim - pkeys.len();
                            pkeys.extend(self.select_prefetch_keys_locked(&mut g, nl2, pred2, wts2, rows2, Some(spare), 0.12, None));
                        }
                    }
                } else if prefetch_l2_idle_on() && pkeys.is_empty() {
                    if let Some((nl2, pred2, wts2, rows2)) = next2_pred {
                        if nl2 < self.meta.n_layers && !pred2.is_empty() {
                            pkeys.extend(self.select_prefetch_keys_locked(&mut g, nl2, pred2, wts2, rows2, Some(2.min(lim)), 0.22, None));
                        }
                    }
                }
            }
            if !pkeys.is_empty() && !(adapt_pf_on() && g.io.demand_busy()) {
                let n = g.io.enqueue_prefetch(&pkeys, false);
                g.stats.prefetch_issued += n as u64;
            }
            g.stats.io_wait_us += t0.elapsed().as_micros() as u64;
            if g.stats.calls % 16000 == 0 {
                self.save_hot_hits_locked(&g.key_hits);
                if hot_save_on() { g.coact.save(); }
            }
            if log_on() && g.stats.calls % 4000 == 0 {
                let s = &g.stats;
                let hr = 100.0 * s.cache_hits as f64 / s.total_lookups.max(1) as f64;
                eprintln!(
                    "[ds41-excache] calls={} lookups={} hit={:.2}% miss={} l2={} pf(iss={},land={},prom={},canc={},abnd={},drop={}) wait={:.1}ms",
                    s.calls, s.total_lookups, hr, s.demand_misses, g.io.pool.staged_l2_hits,
                    s.prefetch_issued, s.prefetch_landed_hits, s.prefetch_promoted, s.prefetch_canceled, s.prefetch_abandoned, s.prefetch_dropped,
                    s.io_wait_us as f64 / 1e3
                );
            }
            // Every miss must be appended, even when it was already
            // staged by the predictor and required no NVMe wait.
            return (None, !misses.is_empty());
        }

        // If the original snapshot already ran, newly staged hits
        // belong to the final full map. No intermediate upload needed.
        if !early { self.upload_layer_slots_locked(&g, layer); }
        let take = remaining.len().min(20).min(g.io.initial_room());
        let batch: Vec<usize> = remaining.drain(..take).collect();
        let cur_pending = g.io.submit_demand_batch(&batch, &mut ready);
        let mut pf_issued = false;
        if early_pf_on() && remaining.is_empty() && cur_pending.len() <= early_pf_max() {
            if let Some((nl, pred, wts, rows)) = next_pred {
                if nl < self.meta.n_layers && !pred.is_empty() {
                    let pkeys = self.select_next_locked(&mut g, nl, pred, wts, rows, layer, &uniq);
                    if !pkeys.is_empty() {
                        let n = g.io.enqueue_prefetch(&pkeys, false);
                        g.stats.prefetch_issued += n as u64;
                        pf_issued = true;
                    }
                }
            }
        }
        (Some((
            &self.slot_devs[layer],
            SplitVerify { layer, uniq, hit_cnt, remaining, cur_pending, ready, clock, pin, t0, pf_issued },
        )), true)
    }

    // Separate the decision to overlap small arrivals from the decision
    // to install the slot while consuming its weights. Even a single
    // arrival can avoid the scatter read with an inline install.
    pub(super) fn verify_wave_size(&self, sv: &SplitVerify, rows: i64) -> Option<VerifyWave> {
        static TARGET: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let target = *TARGET.get_or_init(|| std::env::var("DS41_EXPERT_VERIFY_WAVES").ok()
            .and_then(|v| v.parse().ok()).filter(|n| (1..=8).contains(n)));
        if target.is_none() && self.fill_dev.is_none() { return None; }
        let pending = sv.remaining.len() + sv.cur_pending.len() + sv.ready.len();
        let hot = sv.uniq.len().saturating_sub(pending);
        let split = target.filter(|&t| pending >= t + t.div_ceil(2) && hot < 16 * pending);
        let install = self.fill_dev.is_some() && pending > 0 && super::kern::fill_capable(rows)
            && sv.uniq.iter().all(|&e| (1..=8).contains(&sv.hit_cnt[e]));
        ((install || split.is_some()) && self.meta.n_experts == 384 && self.cold_dev.numel() == 384
            && matches!(self.pool, PoolStorage::S2 { .. }) && !crate::tp::graph::capturing()
            && super::kern::verify_wave_shape(rows))
            .then_some(VerifyWave { target: split.unwrap_or(8), install })
    }

    pub(super) fn finish_verify_split(
        &self,
        mut sv: SplitVerify,
        next_pred: Option<(usize, &[i64], super::ahead::Ranking<'_>, i64)>,
        next2_pred: Option<(usize, &[i64], Option<&[f32]>, i64)>,
        sink: Option<(VerifyWave, &mut dyn FnMut(&Tensor, super::kern::WaveStep))>,
    ) -> &Tensor {
        let ne = self.meta.n_experts;
        let layer = sv.layer;
        let base = layer * ne;
        let mut g = self.inner.lock().unwrap();
        let mut all_cold = Vec::with_capacity(sv.ready.len() + sv.cur_pending.len() + sv.remaining.len());
        for &(k, _) in &sv.ready { all_cold.push(k); }
        all_cold.extend_from_slice(&sv.cur_pending);
        all_cold.extend_from_slice(&sv.remaining);
        all_cold.sort_unstable();
        all_cold.dedup();
        use super::kern::WaveStep;
        let install = sink.as_ref().is_some_and(|(plan, _)| plan.install);
        static PREFIX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let overlap = install && *PREFIX.get_or_init(||
            std::env::var("DS41_EXPERT_VERIFY_PREFIX").as_deref() == Ok("1"));
        let mut started = None;
        let mut waves = sink.map(|(plan, submit)| (WaveSlots::new(plan.target, all_cold.len()), submit));
        let mut slot_map = [-1i32; 384];
        for k in all_cold {
            let e = k - base;
            let (slot, init_s) = Self::alloc_slot_s3(&mut g, k, sv.hit_cnt[e], false, self.main_slots, self.slots, ne);
            g.slot_of_key[k] = slot as i32;
            g.key_of_slot[slot] = k as i32;
            g.slot_score[slot] = init_s;
            g.slot_stamp[slot] = sv.clock;
            g.pin_stamp[slot] = sv.pin;
            g.slot_shadow[layer][e] = slot as i32;
            slot_map[e] = slot as i32;
        }
        let max_inflight = prefill_batch();
        let mut in_flight = sv.cur_pending;
        while !sv.ready.is_empty() || !in_flight.is_empty() || !sv.remaining.is_empty() {
            if !sv.remaining.is_empty() && in_flight.len() < max_inflight {
                let avail = g.io.free_buf_count();
                let room = (max_inflight - in_flight.len()).min(if in_flight.is_empty() && sv.ready.is_empty() { avail.max(1) } else { avail });
                if room > 0 {
                    let take = sv.remaining.len().min(room);
                    let batch: Vec<usize> = sv.remaining.drain(..take).collect();
                    let more = g.io.submit_demand_batch(&batch, &mut sv.ready);
                    in_flight.extend(more);
                }
            }
            let need_flush = !sv.ready.is_empty()
                && (in_flight.is_empty() || sv.ready.len() >= waves.as_ref().map_or(8, |(w, _)| w.target) || g.io.free_buf_count() <= 8);
            if need_flush {
                if install {
                    let dev = self.fill_dev.as_ref().unwrap();
                    let (w, submit) = waves.as_mut().unwrap();
                    // The page remains pinned through the last consumer,
                    // including W2 issued after a partial read.
                    if log_on() && !SYNTHETIC.with(|f| f.get()) {
                        g.stats.installed_experts += sv.ready.len() as u64;
                        if started.is_some() {
                            g.stats.prefix_batches += 1;
                            g.stats.prefix_experts += sv.ready.len() as u64;
                        }
                    }
                    if let Some((count, last)) = started.take() {
                        assert_eq!(sv.ready.len(), count);
                        assert_eq!(sv.ready.last(), Some(&last));
                        submit(dev, WaveStep::Down);
                        static ONCE: std::sync::Once = std::sync::Once::new();
                        ONCE.call_once(|| eprintln!("[ds41-verify-prefix] S2 up issued before W2 ready"));
                    } else {
                        upload_install(dev, w, sv.ready.iter().copied(), base, &slot_map, &sv.hit_cnt, &g.io.stage_ptrs);
                        submit(dev, WaveStep::Both);
                    }
                    assert_eq!(w.queued, sv.ready.len());
                    w.advance_batch();
                    let ev = g.io.record_event();
                    g.io.release_bufs_tagged(&sv.ready, ev);
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| eprintln!("[ds41-verify-fill] fused S2 projection + slot install"));
                } else {
                    let mut copies = Vec::with_capacity(sv.ready.len());
                    for &(k, buf_id) in &sv.ready {
                        if let Some((w, _)) = &mut waves { w.add(k - base, slot_map[k - base]); }
                        copies.push((buf_id, slot_map[k - base]));
                    }
                    self.scatter_batch_locked(&mut g, &copies);
                    let ev = g.io.record_event();
                    g.io.release_bufs_tagged(&sv.ready, ev);
                    // Main stream: scatter from the IO page, then consume the
                    // pinned slot. Only the scatter needs to retain the page.
                    if let Some((w, submit)) = &mut waves {
                        if w.ready() {
                            self.upload_slots(&g, &self.cold_dev, &w.map);
                            submit(&self.cold_dev, WaveStep::Both);
                            w.advance();
                        }
                    }
                }
                sv.ready.clear();
                if !sv.remaining.is_empty() && in_flight.len() < max_inflight {
                    continue;
                }
            }
            if !in_flight.is_empty() {
                // With just one outstanding read the batch membership is
                // final. Submit W1/W3 only after every byte of both S2
                // matrices is ready. Do not fabricate a completion for W2.
                if overlap && in_flight.len() == 1 && sv.remaining.is_empty() {
                    let key = in_flight[0];
                    if let Some(id) = g.io.wait_up_prefix(key) {
                        assert!(started.is_none());
                        let dev = self.fill_dev.as_ref().unwrap();
                        let last = (key, id);
                        let batch = sv.ready.iter().copied().chain(std::iter::once(last));
                        let (w, submit) = waves.as_mut().unwrap();
                        upload_install(dev, w, batch, base, &slot_map, &sv.hit_cnt, &g.io.stage_ptrs);
                        submit(dev, WaveStep::Up);
                        started = Some((sv.ready.len() + 1, last));
                    }
                }
                g.io.wait_some_demand(&mut in_flight, &mut sv.ready);
                assert!(started.is_none() || in_flight.is_empty());
            }
        }
        assert!(started.is_none());
        if let Some((w, _)) = &waves {
            w.finish();
            if w.issued > 1 {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| eprintln!("[ds41-verify-wave] target={} batches={}", w.target, w.issued));
            }
        } else if !union_map() {
            self.upload_slots(&g, &self.cold_dev, &slot_map[..ne]);
        }
        self.upload_layer_slots_locked(&g, layer);
        let mut pkeys = Vec::new();
        if !sv.pf_issued {
            if let Some((nl, pred, wts, rows)) = next_pred {
                if prefetch_s1_on() && nl < self.meta.n_layers && !pred.is_empty() {
                    pkeys = self.select_next_locked(&mut g, nl, pred, wts, rows, layer, &sv.uniq);
                }
                let lim = max_prefetch_experts(rows);
                if prefetch_l2_on() && pkeys.len() < lim {
                    if let Some((nl2, pred2, wts2, rows2)) = next2_pred {
                        if nl2 < self.meta.n_layers && !pred2.is_empty() {
                            let spare = lim - pkeys.len();
                            pkeys.extend(self.select_prefetch_keys_locked(&mut g, nl2, pred2, wts2, rows2, Some(spare), 0.12, None));
                        }
                    }
                } else if prefetch_l2_idle_on() && pkeys.is_empty() {
                    if let Some((nl2, pred2, wts2, rows2)) = next2_pred {
                        if nl2 < self.meta.n_layers && !pred2.is_empty() {
                            pkeys.extend(self.select_prefetch_keys_locked(&mut g, nl2, pred2, wts2, rows2, Some(2.min(lim)), 0.22, None));
                        }
                    }
                }
            }
        }
        if !pkeys.is_empty() && !(adapt_pf_on() && g.io.demand_busy()) {
            let n = g.io.enqueue_prefetch(&pkeys, false);
            g.stats.prefetch_issued += n as u64;
        }
        g.stats.io_wait_us += sv.t0.elapsed().as_micros() as u64;
        if g.stats.calls % 16000 == 0 {
            self.save_hot_hits_locked(&g.key_hits);
            if hot_save_on() { g.coact.save(); }
        }
        if log_on() && g.stats.calls % 4000 == 0 {
            let s = &g.stats;
            let hr = 100.0 * s.cache_hits as f64 / s.total_lookups.max(1) as f64;
            eprintln!(
                "[ds41-excache] calls={} lookups={} hit={:.2}% miss={} l2={} pf(iss={},land={},prom={},canc={},abnd={},drop={}) wait={:.1}ms",
                s.calls, s.total_lookups, hr, s.demand_misses, g.io.pool.staged_l2_hits,
                s.prefetch_issued, s.prefetch_landed_hits, s.prefetch_promoted, s.prefetch_canceled, s.prefetch_abandoned, s.prefetch_dropped,
                s.io_wait_us as f64 / 1e3
            );
        }
        if union_map() { &self.slot_devs[layer] } else { &self.cold_dev }
    }

    pub fn print_stats(&self, tag: &str) {
        let g = self.inner.lock().unwrap();
        let s = &g.stats;
        let hr = 100.0 * s.cache_hits as f64 / s.total_lookups.max(1) as f64;
        eprintln!(
            "[ds41-excache:{tag}] calls={} lookups={} hit={:.2}% miss={} pf(iss={},land={},prom={},canc={},abnd={},drop={}) wait={:.1}ms",
            s.calls, s.total_lookups, hr, s.demand_misses,
            s.prefetch_issued, s.prefetch_landed_hits, s.prefetch_promoted, s.prefetch_canceled, s.prefetch_abandoned, s.prefetch_dropped,
            s.io_wait_us as f64 / 1e3
        );
    }
}

pub struct SplitPrefill {
    layer: usize,
    remaining: Vec<usize>,
    cur_pending: Vec<usize>,
    ready: Vec<(usize, usize)>,
    clock: u64,
    pin: u64,
    t0: Instant,
}

#[derive(Clone, Copy)]
pub(super) struct VerifyWave {
    target: usize,
    install: bool,
}

// The split verifier makes host route counts from the same snapshot
// used by the CUDA hot pass. No synthetic, inactive or duplicated
// arrival may publish a cache slot.
fn upload_install(
    dev: &Tensor, wave: &mut WaveSlots, batch: impl Iterator<Item = (usize, usize)>,
    base: usize, slots: &[i32; 384], hits: &[u32; 384], ptrs: &[usize],
) {
    let mut map = [-1; 1152];
    for (k, id) in batch {
        let e = k - base;
        assert!((1..=8).contains(&hits[e]));
        wave.add(e, slots[e]);
        stage_install(&mut map, e, slots[e], ptrs[id]);
    }
    super::kern::upload_into(dev, &map);
}

fn stage_install(map: &mut [i32; 1152], e: usize, slot: i32, page: usize) {
    assert!(e < 384 && map[e] == -1 && (0..1 << 20).contains(&slot));
    assert!(page != 0 && page < 1usize << 62 && page & 15 == 0);
    map[e] = slot;
    map[384 + e] = page as i32;
    map[768 + e] = (page >> 32) as i32;
}

#[cfg(test)]
mod install_tests {
    use super::stage_install;

    #[test]
    fn separate_slot_and_address_planes() {
        let mut m = [-1; 1152];
        for e in [0, 1, 189, 383] {
            let p = 0x3fff_abcd_ffff_fff0 - e * 16;
            stage_install(&mut m, e, 768 + e as i32, p);
            assert_eq!(m[e], 768 + e as i32);
            assert_eq!((m[384 + e] as u32 as usize) | ((m[768 + e] as usize) << 32), p);
        }
        assert_eq!(m.iter().take(384).filter(|&&s| s >= 0).count(), 4);
    }

    #[test]
    #[should_panic]
    fn duplicate_install_rejected() {
        let mut m = [-1; 1152];
        stage_install(&mut m, 12, 4, 0x40000);
        stage_install(&mut m, 12, 5, 0x60000);
    }
}

pub struct SplitVerify {
    layer: usize,
    uniq: Vec<usize>,
    hit_cnt: [u32; 384],
    remaining: Vec<usize>,
    cur_pending: Vec<usize>,
    ready: Vec<(usize, usize)>,
    clock: u64,
    pin: u64,
    t0: Instant,
    pf_issued: bool,
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        if let Ok(g) = self.inner.lock() {
            if g.stats.calls > 0 {
                if log_on() && !std::thread::panicking() {
                    use sha2::{Digest, Sha256};
                    if let Some(p) = &g.io.pages { p.audit(&g.io.stage_ptrs); }
                    let mut sha = Sha256::new();
                    for (slot, &key) in g.key_of_slot.iter().enumerate() {
                        sha.update(key.to_le_bytes());
                        if key >= 0 { assert_eq!(g.slot_of_key[key as usize], slot as i32); }
                    }
                    for (k, &slot) in g.slot_of_key.iter().enumerate() {
                        if slot >= 0 { assert_eq!(g.key_of_slot[slot as usize], k as i32); }
                        let ne = self.meta.n_experts;
                        assert_eq!(g.slot_shadow[k / ne][k % ne], slot);
                    }
                    let stats = &g.stats;
                    if self.fill_dev.is_some() {
                        eprintln!("[ds41-excache:fill] installed={} prefix_batches={} prefix_experts={}",
                                  stats.installed_experts, stats.prefix_batches, stats.prefix_experts);
                    }
                    if super::window_scan::refill() {
                        eprintln!("[ds41-window] replacement_reads={}", stats.window_replacements);
                    }
                    let pool = &g.io.pool;
                    eprintln!("[ds41-staging] bound={} rotations={} hits={} forecast_hits={}",
                              pool.skip_limit, pool.skipped, pool.staged_l2_hits, pool.forecast_hits);
                    eprintln!("[ds41-excache:tails] split={} held_by_count={:?}",stats.short_tails[0],&stats.short_tails[1..]);
                    eprintln!("[ds41-excache:end] calls={} lookups={} misses={} wait_us={} map={:x}",
                              stats.calls, stats.total_lookups, stats.demand_misses, stats.io_wait_us, sha.finalize());
                }
                self.save_hot_hits_locked(&g.key_hits);
                if hot_save_on() { g.coact.save(); }
            }
        }
    }
}

/// ds41-kernel-test DS41_KT_ONLY=pages. The kernel copies complete S2
/// records through the same direct dispatch words as the MMA kernels.
/// Retire all slots, submit a second batch before reading the results,
/// and compare with independent O_DIRECT rereads. This catches stale
/// tags, a wrong io_uring registered index, or early buffer recycling.
pub(super) fn page_test(dir: &Path) {
    let tp = crate::tp::init_from_env();
    assert_eq!(tp.world, 2);
    let _guard = crate::rtorch::no_grad_guard();
    let dev = Device::Cuda(0);
    let m = ExpertsMxMeta::load(dir);
    let n = stage_slots();
    assert_eq!(n, 16, "run with DS41_EXPERT_STAGE_SLOTS=16");
    let pages = pages::Pages::open(&m, n, n, tp.world).expect("DS41_EXPERT_PAGES=16, S2 1214");
    assert_eq!(pages.hot, 0);
    let mut io = IoCoordinator::new(
        &dir.join("experts_mx_s2.bin"),
        m.stride_bytes,
        io_threads(),
        Some(pages),
    );
    let map = Tensor::empty([768], (Kind::Int, dev));
    let output = Tensor::empty([n as i64, m.expert_bytes as i64], (Kind::Uint8, dev));
    let mut check = PageBuf::new(m.stride_bytes);
    let mut got = super::kern::HostBuf::new(m.expert_bytes);
    let mut slots = [-1i32; 384];
    let mut keys = vec![0; n];
    let mut verified = 0;
    extern "C" {
        fn ds41_test_expert_pages(
            slots: *const i32,
            out: *mut std::ffi::c_void,
            n: i32,
            bytes: usize,
            stream: *mut std::ffi::c_void,
        ) -> i32;
    }
    let mut compare = |file: &File, keys: &[usize]| {
        for (i, &k) in keys.iter().enumerate() {
            let src = unsafe { output.data_ptr().cast::<u8>().add(i * m.expert_bytes) };
            super::kern::d2h(got.as_mut(), src.cast());
            let ev = super::kern::Event::new();
            ev.record();
            file.read_exact_at(check.as_mut(), (k * m.stride_bytes) as u64)
                .expect("independent expert read");
            ev.sync();
            assert!(
                got.as_mut() == &check.as_mut()[..m.expert_bytes],
                "incorrect expert {k} at {i}"
            );
            verified += 1;
        }
    };
    for turn in 0..10 {
        // Small eager reads use the fixed ring, a batch of 16 also exercises
        // the worker pool. Enqueue all buffer IDs again before comparison.
        let mut read = Vec::new();
        for a in (0..n).step_by(if turn % 2 == 0 { 4 } else { n }) {
            let cnt = if turn % 2 == 0 { 4 } else { n };
            let demand = (a..a + cnt)
                .map(|i| ((turn * 47 + i) * 197 + 3) % (m.n_layers * m.n_experts))
                .collect::<Vec<_>>();
            io.fetch_demand_batch(&demand, &mut read);
        }
        assert_eq!(read.len(), n);
        if turn > 0 {
            compare(&io.file, &keys)
        }
        for (j, &(k, id)) in read.iter().enumerate() {
            let slot = (j * 5 + turn * 3) % n;
            assert!(io.pages.as_mut().unwrap().install(&mut io.stage_ptrs, id, slot));
            keys[j] = k;
            slots[j] = slot as i32;
        }
        let ev = io.record_event();
        io.release_bufs_tagged(&read, ev);
        let p = io.pages.as_ref().unwrap();
        p.audit(&io.stage_ptrs);
        assert!(io.pool.staged_l2.is_empty());
        p.upload(&map, &slots);
        assert_eq!(
            unsafe {
                ds41_test_expert_pages(
                    map.data_ptr().cast(),
                    output.data_ptr(),
                    n as i32,
                    m.expert_bytes,
                    rs_current_stream(),
                )
            },
            0
        );
    }
    compare(&io.file, &keys);
    assert_eq!(verified, n * 10);
    eprintln!(
        "[expert-pages] rank{} registered IO and GPU {} records {} bytes OK",
        tp.rank,
        verified,
        verified * m.expert_bytes
    );
}

// Track only explicit cold keys. Their main-cache slots are reserved in
// logical order before I/O completions can affect when the GEMMs run.
struct WaveSlots {
    target: usize,
    remaining: usize,
    queued: usize,
    issued: usize,
    seen: [u64; 6],
    map: [i32; 384],
}

impl WaveSlots {
    fn new(target: usize, total: usize) -> Self {
        assert!((1..=64).contains(&target) && (1..=384).contains(&total));
        Self { target, remaining: total, queued: 0, issued: 0, seen: [0; 6], map: [-1; 384] }
    }

    fn add(&mut self, expert: usize, slot: i32) {
        let word = &mut self.seen[expert >> 6];
        let mask = 1u64 << (expert & 63);
        assert!(slot >= 0 && *word & mask == 0 && self.remaining > 0, "invalid expert wave");
        *word |= mask;
        self.map[expert] = slot;
        self.queued += 1;
        self.remaining -= 1;
    }

    fn ready(&self) -> bool {
        self.queued != 0 && (self.remaining == 0
            || (self.queued >= self.target && self.remaining >= self.target.div_ceil(2)))
    }

    fn advance(&mut self) {
        assert!(self.ready());
        self.advance_batch();
    }

    fn advance_batch(&mut self) {
        assert!(self.queued > 0);
        self.map.fill(-1);
        self.queued = 0;
        self.issued += 1;
    }

    fn finish(&self) {
        assert_eq!((self.remaining, self.queued), (0, 0), "incomplete expert wave");
    }
}

#[cfg(test)]
mod wave_tests {
    use super::WaveSlots;

    #[test]
    fn completion_partition() {
        for total in [1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 63, 64, 65, 127, 128, 383, 384] {
            for target in [1, 2, 3, 4, 7, 8, 12, 16, 32, 64] {
                for stride in [1, 5, 127, 383] {
                    let mut w = WaveSlots::new(target, total);
                    let mut out = [-1i32; 384];
                    let mut expected = out;
                    for j in 0..total {
                        let e = (j * stride + 191) % 384;
                        expected[e] = j as i32;
                        w.add(e, j as i32);
                        if (j + 1 == total || (j + 1) % target.min(8) == 0) && w.ready() {
                            for (k, s) in w.map.iter().enumerate().filter(|(_, s)| **s >= 0) {
                                assert_eq!(out[k], -1);
                                out[k] = *s;
                            }
                            w.advance();
                        }
                    }
                    w.finish();
                    assert_eq!(out, expected);
                    assert!(w.issued <= total.div_ceil(target));
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "invalid expert wave")]
    fn duplicate_after_submit() {
        let mut w = WaveSlots::new(4, 8);
        for e in 0..4 { w.add(e, e as i32); }
        w.advance();
        w.add(0, 0);
    }

    #[test]
    #[should_panic(expected = "invalid expert wave")]
    fn not_reserved() { WaveSlots::new(4, 2).add(5, -1); }

    #[test]
    #[should_panic(expected = "incomplete expert wave")]
    fn unfinished() { WaveSlots::new(4, 2).finish(); }
}
