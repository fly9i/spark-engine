# spark-engine v0.4.5

Pure-Rust + CUDA 13.5 single-binary release for NVIDIA DGX Spark (GB10, `sm_121` / `sm_121a`) with zero PyTorch / LibTorch / Python runtime dependencies.

## Highlights

### 1. Adaptive Sustained Verbatim Fast-Path & Wide-Copy Verification (#28)
- Added rank-0 `HistoryIndex::wide_cap: u16` (`+2 B` state, zero new env switches, reset cleanly on `clear()` / `retain_prefix()` / `stale` / `tick_non_fastpath()` / `T > 0`) in `engine-rs/src/ds41/lookup.rs` and `engine-rs/src/ds41/serve.rs`.
- **Default `DS41_BATCH_INVARIANT=1` (100% L0 bit-exact)**: after 2+ consecutive 100%-accepted solo greedy verbatim fast-path rounds (`sent >= 12`), elevates posterior fast-path confidence so `build_trees_ex` fills the full pre-warmed **32-row CUDA Graph** (`d = 31`, `inv_over_calls == 0`, zero extra graph captures) instead of trimming at 20 rows — delivering **`+17.5%` on `pure_copy`** (`199.7 → 234.6 tok/s`, `62 → 45` rounds) and **`+18.2%` on `edit_copy`** (`200.2 → 236.7 tok/s`, `62 → 45` rounds) with **0-ULP SHA-256 parity** and zero false triggers on standard prose/code/structured/`T > 0` traffic.
- **Optional `DS41_BATCH_INVARIANT=0` (TP3 solo greedy wide-copy)**: unlocks adaptive ramps (`63 → 127 → 255 → 511`, clamped to `window - 1 = 127`) through eager prefill-backed `Model::forward` verification (up to **2.58×** on verbatim copies, **2.08×** on `edit_copy`, bit-identical greedy SHA).

### 2. Cooler Default RDMA Proxy Pinning: Same-L3 Cortex-A725 Cores `14,13,12` (#29)
- Updated default `SPARK_RDMA_ARN_CPUS` (legacy `GLM53_RDMA_ARN_CPUS`) in `engine-rs/shim/rdma_arn.cu` from `"19,18,17"` (Cluster-1 Cortex-X925 big cores) to **`"14,13,12"`** (Cluster-1 Cortex-A725 little cores), applying automatically to both **TP2** (`CPU 14`) and **TP3** (`CPU 14, 13`).
- A 5-arm symmetric benchmark on 3× DGX Spark (GB10, TP3) confirmed that keeping peer RDMA doorbell proxies in the **same L3 cluster** (`L3=1`) preserves decode latency (`49.79 vs 49.83 ms/rd` overall; `prose-5` `39.29 vs 39.24 ms/rd`) while dropping Cluster-1 X925 thermal zones by **5–9°C** (`86.9 → 77.4°C` on rank1, `79.3 → 73.3°C` on rank2). Splitting across L3 clusters (`19,9` or `10,0`) incurs `~1.38 ms/rd` (`−3.4%`) cross-cluster coherence overhead on shared `g_host` slots, so same-L3 A725 pinning is the optimal default.
- Updated `docs/ds41.md` and `docs/ds41.zh-CN.md` to document the new default (override with `SPARK_RDMA_ARN_CPUS="19,18,17"` to restore X925 pinning).

## Verification
- `cargo build --release`: **0 warnings**; `cargo test --release`: **80/80** unit tests passed (`1.56s`).
- Verified live on 3× NVIDIA DGX Spark (GB10, TP3, CUDA 13.5, default `DS41_BATCH_INVARIANT=1`):
  - **5/5 L0 bit-exact greedy SHA-256 parity** (`prose`, `structured`, `code`, `pure_copy`, `edit_copy`), `0` batch-invariance warnings.
  - `ds41_aging_guard.py --perf-check` **ALL PASS** (`prose +0.62%`, `structured -0.49%`, `code -0.31%`, `plan_host = 0.004 ms/rd`, `plan_verify_trees` **0.00%** main-thread CPU share).
