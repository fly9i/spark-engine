# spark-engine v0.4.2

Pure-Rust + CUDA 13.5 single-binary release for NVIDIA DGX Spark (GB10, `sm_121` / `sm_121a`) with zero PyTorch / LibTorch / Python runtime dependencies.

## Highlights

### 1. Stateless Physics-Based Speculative Decoding Cost Solver (Zero History Drift)
- **Replaced history-drifting online ridge regression (`DS41_SPEC_COST_ONLINE=0`) with stateless submodular physical cost solvers (`PhysCost::Depth` for TP3, `PhysCost::Coupon` for TP2)** and exact global Exchange-Argument `argmax_R` (`engine-rs/src/ds41/tree.rs`, `serve.rs`, `profile.rs`).
- Guarantees 100% reproducible decode throughput regardless of request order or prior traffic bursts, eliminating run-to-run drift while keeping full peak speeds across every concurrency and domain:
  - **TP3 (3× DGX Spark, CUDA 13.5)**: `prose c1` **`83.5 tok/s`** (`prose-5 avg 65.1 tok/s`, `39.4 ms/rd`), `code c1` **`124.3 tok/s`**, `structured c1` **`155.6–157.8 tok/s`**, `prose c4` **`110.5 tok/s`**, `code c4` **`235.4 tok/s`**, `structured c4` **`312.7 tok/s`**, `code c8` **`253.8 tok/s`**, `structured c8` **`352.0 tok/s`**.

### 2. Distributed 4-Way Compact Engram RAM Cache + Zero-RPC Hot-Decode Path (TP3)
- **Cluster-wide distributed 4-way compact Engram cache (`engine-rs/src/ds41/engram_dist.rs`, `serve.rs`)**: shrinks TP3 KV pool from `3.0M` to `2.0M` (still full 1M single-request context) with `>= 7.2 GiB` free-RAM floor per node, allocating ~2.0–3.0 GiB/node (~24M–35M cluster rows) across the 3 nodes over direct QSFP/RoCE links.
- **Zero-RPC short-decode path**: 64 MiB per-node hot-decode replica + `mincore()` local residency bypass completely eliminates TCP RPC round-trip latency on hot decode steps.
- Fixed `pool.vmm_bytes()` double-counting in `engram_dist` RAM budget (`serve.rs`) so 128K prefill peak `MemAvailable` remains strictly `>= 7.2 GiB` (`8.12 GiB` live peak, `8.27–9.20 GiB` post-128K across all 3 nodes).

### 3. 9.6× Faster 4K Multimodal ViT & 20-Core ARMv9 NEON Image Prep
- **F32-accumulated BF16 ViT Attention (`shim/vit_attn.cu`, `src/ds41/vision.rs`)**: 4K ViT encode accelerated **`9.6×`** (`3,565 ms → 371 ms`) with remote async vision offload and 20-core ARMv9 NEON + `rayon` Catmull-Rom image resize (`src/ds41/http/mm.rs`, bit-exact against `image` crate).

### 4. Prefill Breakthroughs (TP2 `6,233 tok/s`, TP3 `10,600+ tok/s` + 128K Cliff Fix)
- **TP2 Async `ScatterStream` + Branchless Streaming S2 Scatter + Post-Cold Prefetch** (`shim/ds41_mx.cu`, `src/ds41/expert_cache.rs`, `model.rs`, `kern.rs`):
  - Rewrote `scatter_expert_slots_s2_kernel` with branchless per-tensor 2×-unrolled `__ldcs`/`__stcs` streaming copies (zero L2 write-allocate pollution, 100% L0 bit-exact).
  - Added dedicated non-blocking `ScatterStream` (`DS41_EXPERT_ASYNC_SCATTER=1`) to overlap cold-expert weight scatters with `Pass 1 (HOT)` GPU GEMMs in a true 3-way pipeline (`NVMe read ‖ ScatterStream copy ‖ Pass 1 HOT GEMM`), and moved `prefetch_layer_missing(next_layer)` after `Pass 2 (COLD)` launch to eliminate host-sync bubbles.
  - **TP2 E2E Prefill (2× DGX Spark, L0 3/3 bit-exact)**: **64K `6,038 → 6,233 tok/s`** (`-296 ms`, engine `6,133 tok/s`), **32K `5,903 tok/s`**, **8K `3,461 tok/s`**, with zero hot-expert slot reduction.
- **TP3 128K Prefill Cliff Fix + SWZ1 `R=32` mHC + Shared `DS41_MOE_SWIZZLE=8`** (`shim/ds41_hc.cu`, `shim/ds41_ops.cu`, `src/ds41/profile.rs`):
  - **TP3 E2E Prefill (3× DGX Spark, L0 3/3 bit-exact)**: **32K `10,707 tok/s`**, **64K `10,684 tok/s`**, **128K `10,612 tok/s`**.
- **Lossless Decode Micro-Kernels & Minimal Example Configs**:
  - `O(1)` lookup ring, parallel prefetched Engram slab, affinity queue admission, key-split `t<=32`, chunked MXFP4 `mm_bf16_q` for `m>32`, and fused `mtp_seed_batch`.
  - Minimized `ds41-tp2.env.example` / `ds41-tp3.env.example` to deployment essentials only (`SPARK_TP_WORLD`, `DS41_HTTP_PORT`); all topology-specific performance defaults live directly in `engine-rs/src/ds41/profile.rs`.

## Verification
- `cargo test --release` passes **61/61** unit tests (including `phys_cost_submodular_global_exact_argmax_and_ctx_monotonicity`, `vit_attn_f32x_matches_fp32_sdpa`, `fast_neon_catmullrom_matches_image_crate_bit_exact`, `mincore_local_residency_and_hot_decode_slab_exact`, and `parallel_prefetched_slab_probe_beats_serial_bitwise_exact`).
- Verified live on 3× and 2× NVIDIA DGX Spark (CUDA 13.5, `DeepSeek-V4.1-Flash-1214`) with **100% L0 3/3 bit-exact greedy parity** on both TP3 and TP2.
