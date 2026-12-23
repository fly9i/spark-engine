spark-engine v0.4.0 for NVIDIA DGX Spark (GB10, aarch64, **CUDA 13.5**, `sm_121`).

> **Pure-Rust + CUDA 13.5 full-stack milestone**: zero PyTorch, zero LibTorch, zero ExLlamaV3 C++ build, and zero Python runtime for DeepSeek-V4.1-Flash — delivering **10.3K+ tok/s TP3 / 6.0K tok/s TP2** lossless cold prefill, **2.05× faster cold load** (`10.5 s`), **+2.7 GiB/rank freed RAM**, built-in TP2/TP3 topology profiles, unified `SPARK_*` environment variables, and **+45% to +73%** bit-exact long-context `T=1.0`/`T=0` Agent decode speedups.

### Major Changes in v0.4.0

- **Zero LibTorch / Zero Python Full-Stack Single Binary (CUDA 13.5)**:
  - Replaced PyTorch/LibTorch (`666 MiB` `.so`), `torch-sys`, and `exllamav3` with a native pure-Rust tensor runtime & CUDA slab/coalescing allocator (`engine-rs/src/rtorch/`) and custom CUDA ops (`engine-rs/shim/rtorch_ops.cu`).
  - Added a pure-Rust multimodal OpenAI-compatible HTTP server (`spark-engine ds41-http`, `engine-rs/src/ds41/http/`) with built-in Rust BPE tokenizer, MiniJinja chat template engine, SSE streaming, tool-call & reasoning parser, and native PNG/JPEG/WebP image decoding.
  - Cuts TP3 cold load **21.4 s → 10.5 s (2.05×)** and frees **+2.7 GiB/rank** unified RAM (`host anon 0.94 GiB`); Qwen4/Qwen3.8 cold load drops to `6.3–7.8 s`.
  - Retired legacy `GLM-5.3-Flash` code, profiles, and launchers (available on the `v0.3.32` tag).
- **10.3K+ tok/s TP3 & 6.0K tok/s TP2 Lossless Cold Prefill (CUDA 13.5)**:
  - Version-keyed cuBLASLt MXFP8 GEMM cache (`~/.cache/spark-engine/lt-cu135.cache`, auto-invalidating across CUDA/driver upgrades), 2-CTA `up_gemm_v2_64`, `down_gemm_v2`, 64-head Token-Owner Attention (`PF_TOA`), `PF_WOA_MX`, `PF_HC_FUSE`, Blackwell HW FP4 unpack (`PF_ATTN_HWDQ`), `PF_SH_Q8`, and TP3 rank-2 vision offload (`DS41_VISION_RANK=2`).
  - Lifts TP3 64K E2E HTTP cold prefill to **10,376 tok/s** (`+35.8%` vs `v0.3.32`, bare-engine 32K ref **11,116 tok/s**) and TP2 64K cold prefill to **6,005 tok/s** (`+19.1%` vs `v0.3.32`).
- **Bit-Exact IEEE Softmax & Decode Kernel Fusions**:
  - Fixed `k_softmax` reciprocal approximation to exact IEEE FP32 division (`0:39:226` 100% bit-exact `max_abs=0.0`, `nz=0`).
  - Added zero-spill `markov_step_fin_kernel` (−60 tiny launches/round), fused `ds41_mtp_window_attn_raq_q8`, and `wo_a MT=2 U=2` double occupancy (`code c8` **241.5 tok/s**).
- **Long-Context & `T=1.0` Agent Acceleration (100% Bit-Exact via Gumbel-Max Verification)**:
  - Dual 3-gram + 6-gram O(1) incremental full-history lookup (`DS41_LOOKUP_WINDOW=0`) enabled at both `T=0` and `T>0` (`DS41_LOOKUP_TEMP=1`, streak/cooldown-gated fast-path), plus discrete `16 / 24 / 32`-row long-copy draft tiers (`DS41_LOOKUP_LONG_MAX=32`).
  - Incremental `pcache` restore skipping already-resident KV segments (52K fork reuses `12/12 segs`, reading only `11.7 MiB` in `9–10 ms`).
  - Centered-ridge online speculative cost calibration (`DS41_SPEC_COST_ONLINE=1`, broadcast across ranks via `sdraft`).
  - Measured on `bench/ds41_agent_bench.py` (45K context, same prompt & seed, **100% `sha_exact=True`**): `t1_thinking` **111.1 → 192.5 tok/s (+73.3%)**, `t1_code_edit` **102.6 → 148.6 tok/s (+44.8%)**, `t0_long_copy` **108.1 → 173.8 tok/s (+60.8%)**.
- **Built-In TP2/TP3 Profiles, `SPARK_*` Env Unification & Log Rotation**:
  - Hard-bound all topology-specific defaults in `engine-rs/src/ds41/profile.rs` keyed by `SPARK_TP_WORLD=3|2` (including TP3 `DS41_SPEC_TREE=0` / `VISION_RANK=2` / `KV=3.0M` vs TP2 `DS41_SPEC_TREE=1` / `HEADROOM_GB=8.0` → **10,818 / 15,360 slots = 70.4%** / `VISION_RANK=1` / `KV=1.1M`).
  - Renamed all generic `GLM53_*` environment variables to `SPARK_*` (`SPARK_TP_WORLD`, `SPARK_TP_RANK`, `SPARK_MASTER_ADDR`, `SPARK_MASTER_PORT`, `SPARK_RDMA_AR_*`, `SPARK_HOST_REGISTER`, `SPARK_MEM_DEBUG`, etc.) with full backward-compatible legacy fallback.
  - Automatic 5-file log rotation in `start-ds41.sh`.

### Authoritative Benchmarks (`DeepSeek-V4.1-Flash-1214`, v0.4.0 CUDA 13.5, lossless built-in defaults, `DS41_GLOBAL_LOOKUP=0`)

| Category | Scenario / Length | Mode / Conc | TP3 (3× DGX Spark) | TP2 (2× DGX Spark) |
| --- | --- | --- | ---: | ---: |
| Cold Prefill (E2E HTTP) | `8K` (8,172 tok) | pure-Rust `ds41-http` | **8,956 tok/s** (peak **9,071**, TTFT 987 ms) | **3,369 tok/s** (peak **3,444**, TTFT 2,543 ms) |
| Cold Prefill (E2E HTTP) | `16K` (16,364 tok) | pure-Rust `ds41-http` | **10,155 tok/s** (peak **10,761**, TTFT 1,686 ms) | **5,211 tok/s** (TTFT 3,257 ms) |
| Cold Prefill (E2E HTTP) | `32K` (32,748 tok) | pure-Rust `ds41-http` | **10,361 tok/s** (peak **10,459**, TTFT 3,217 ms) | **5,714 tok/s** (peak **5,744**, TTFT 5,849 ms) |
| Cold Prefill (E2E HTTP) | `64K` (65,516 tok) | pure-Rust `ds41-http` | **10,376 tok/s** (TTFT 6,390 ms, engine **10,268**) | **6,005 tok/s** (TTFT 11,023 ms) |
| Greedy Decode (`T=0`) | `prose` (classic single prompt) | `c1 / c4 / c8` | **85.0 / 141.0 / 174.9 tok/s** | **52.3 / 87.4 tok/s** |
| Greedy Decode (`T=0`) | `prose-5` (5-prompt diverse) | `c1 / c4 / c8` | **66.4 / 111.1 / 136.8 tok/s** | **41.8 / 68.5 tok/s** |
| Greedy Decode (`T=0`) | `structured` | `c1 / c4 / c8` | **157.3 / 290.3 / 342.7 tok/s** | **106.3 / 202.6 tok/s** |
| Greedy Decode (`T=0`) | `code` | `c1 / c4 / c8` | **128.6 / 214.1 / 241.5 tok/s** | **78.7 / 121.6 tok/s** |
| Greedy Decode (`T=0`) | `zh_prose / story / qa` | `c1` · `c4` | **59.3 / 52.7 / 59.4** · **124.2 / 113.9 / 114.5 tok/s** | **34.4 / 31.9 / 38.3** · **81.3 / 71.9 / 76.7 tok/s** |
| Long-Context Agent (45K) | `T=1.0` thinking / code edit / `T=0` copy | `c1` (`ds41_agent_bench.py`) | **192.5 (+73.3%) / 148.6 (+44.8%) / 173.8 (+60.8%) tok/s** | — |
| Sampled Decode (`T=1.0`) | `prose / code / zh_prose / qa` (short) | `c1` | **71.6 / 111.9 / 50.0 / 55.2 tok/s** | **44.3 / 71.3 / 35.4 / 34.4 tok/s** |
| Resource Capacity | KV pool / hot residency / cold load | — | **3.0M tok / 100% resident / 10.5 s** | **1.1M tok / 70.4% (10,818 slots) / 15 s** |

- **Verification**: `cargo test --release` **48/48 passed**; TP3 `serve_test` **9/9 passed**; `vision_e2e` ALL PASS; `agent_bench.py` **100% bit-exact SHA-256** (`T=1.0` & `T=0`); GitHub Actions `aarch64-cu135-sm121` CI build passed.

---

spark-engine v0.3.32 for NVIDIA DGX Spark (GB10, aarch64, CUDA 13.0, sm_121).

> **Major lossless speed optimizations for DeepSeek-V4.1-Flash (TP3 & TP2) are now largely complete.**

### DeepSeek-V4.1-Flash-1214 Final Lossless Speedup, 8-Way TP3 Concurrency & Production Hardening

- **TP3 8-way concurrency & 64-row batch-invariant speculative verify**:
  - Defaults to `DS41_SERVE_STORES=8`, `DS41_SPEC_MAX_BATCH=8`, `DS41_INV_ROWS=64` (covering 33–64 row Q8 norm & direct MXFP8 `wo_a` bit-exact parity), and `DS41_SPEC_ROW_STEP_MS=12`, alongside `DS41_CHAIN2_MIN_P=0.82` / `MAX_D=10` / `MAX_BATCH=2` and early Engram host gather overlapped with layer 0 (`DS41_ENGRAM_EARLY=1`).
- **TP2 hot-expert residency (69.3% / 96.53% hit rate), draft-only FP4 & `hot_experts.bin` scan protection**:
  - Lowers `DS41_EXPERT_CACHE_HEADROOM_GB` to `9.0` (**10,647 / 15,360 slots**, **69.3%** resident, **96.53%** hit rate) with a refreshed multi-domain `engine-rs/serve/seed/hot_experts_1214.bin` pre-warm seed.
  - Enables draft-only MXFP4 Markov head & MTP `main_proj` (`DS41_MARKOV_FP4=1`, `DS41_MTP_MAIN_PROJ_FP4=1`, saving ~28 MiB/rank while target verification remains 100% lossless) and calibrated `DS41_SPEC_COST=41.5,2.0,5.3` / `DS41_CHAIN2_MIN_P=0.78`.
  - Fixes `scan_resist` to skip `key_hits` updates during cold prefill scans, preventing 64K prefills from polluting `hot_experts.bin`.
- **Unified lossless prefill & n-gram lookup acceleration (TP3 & TP2)**:
  - `O_DIRECT` `io_uring` Engram gather (`DS41_ENGRAM_URING=1`), `O(1)` incremental prompt/global n-gram lookup index (`DS41_LOOKUP_FASTPATH=1`, with multimodal placeholder token filtering), BF16 MoE down-pair prefill intermediate (`DS41_MOE_PAIR_BF16=1`), and guarded prefill workspace retention (`DS41_MEM_KEEP_PREFILL=1`) enabled by default on both topologies.
- **Serving responsiveness, KV growth metrics & cross-rank safety hardening**:
  - Non-blocking vision preprocessing & prefix-cache writes, on-demand KV pool growth with preemption/pressure Prometheus metrics (`glm53_kv_pressure*`, `glm53_kv_preemptions_total`, 503 `error_code` forwarding), launcher `LD_PRELOAD` cleanup (`-570 MiB` wasted frontend RSS), in-flight DMA drain on `io_uring` teardown, unwind-safe prefetch buffer lifetime, and a 34-field pre-warmup rank config consistency guard (`cfg_check` + all-rank ACK barrier).

### Authoritative Benchmarks (`DeepSeek-V4.1-Flash-1214`, lossless defaults, `DS41_GLOBAL_LOOKUP=0`)

| Category | Scenario / Length | Mode / Conc | TP3 (3× DGX Spark) | TP2 (2× DGX Spark) |
| --- | --- | --- | ---: | ---: |
| Cold Prefill (no cache) | `8K` (8,172 tok) | 2-rep median | **6,916 tok/s** (TTFT 1,258 ms) | **3,320 tok/s** (TTFT 2,580 ms) |
| Cold Prefill (no cache) | `16K` (16,364 tok) | 2-rep median | **7,540 tok/s** (TTFT 2,248 ms) | **4,465 tok/s** (TTFT 3,784 ms) |
| Cold Prefill (no cache) | `32K` (32,748 tok) | 2-rep median | **7,695 tok/s** (TTFT 4,333 ms) | **4,922 tok/s** (TTFT 6,773 ms) |
| Cold Prefill (no cache) | `64K` (65,516 tok) | 2-rep median | **7,638 tok/s** (TTFT 8,656 ms) | **5,042 tok/s** (TTFT 13,114 ms) |
| Greedy Decode (`T=0`) | `prose` | `c1 / c2 / c4` | **83.1 / 110.2 / 138.8 tok/s** | **54.0 / 64.3 / 88.9 tok/s** |
| Greedy Decode (`T=0`) | `structured` | `c1 / c2 / c4` | **154.8 / 218.9 / 280.1 tok/s** | **105.5 / 156.5 / 201.1 tok/s** |
| Greedy Decode (`T=0`) | `code` | `c1 / c2 / c4` | **127.5 / 162.4 / 203.9 tok/s** | **79.5 / 101.3 / 117.4 tok/s** |
| Greedy Decode (`T=0`) | `zh_prose` | `c1` | **57.6 tok/s** (up to 59.5 w/ tree verify) | **33.7 tok/s** |
| Greedy Decode (`T=0`) | `story` | `c1` | **51.4 tok/s** | **32.2 tok/s** |
| Greedy Decode (`T=0`) | `qa` | `c1` | **57.7 tok/s** | **37.1 tok/s** |
| Greedy Decode (`T=0`) | `COPY_BENCH` | `c1` | **126.2 tok/s** | **70.7 tok/s** |
| Sampled Decode (`T=1.0`) | `prose / code / zh_prose / qa` | `c1` | **75.8 / 122.1 / 51.5 / 59.3 tok/s** | **48.9 / 71.3 / 31.5 / 32.7 tok/s** |
| Sampled Decode (`T=0.7`) | `prose / code / zh_prose / qa` | `c1` | **76.3 / 121.3 / 54.1 / 59.8 tok/s** | — |
| Resource Capacity | KV pool / hot-expert residency | — | **3.0M tok / 100% resident** | **1.1M tok / 69.3% (10,647 slots, 96.53% hit)** |

- **Verification**: `cargo test --release` **80/80 passed**; TP3 & TP2 `serve_test.py` **9/9 passed**; multimodal lookup/vision & 64K needle-in-a-haystack verified; GitHub Actions `aarch64-cu130-sm121` CI build passed.

---

spark-engine v0.3.30 for NVIDIA DGX Spark (GB10, aarch64, CUDA 13.0, sm_121).

### DeepSeek-V4.1-Flash Lossless Packed FP4 KV (3M TP3 Default), TP2 Vision Offload & Hybrid NVMe I/O

- **Official physically packed FP4 KV (`DS41_KV_PACKED=1`, L0 bitwise-exact, default ON for TP2 & TP3)**: stores native E2M1 FP4 KV values packed (`288 B / 80 B` 16B-aligned rows) with zero extra shared memory and 100% async `cp.async` double-buffering in `sparse_attn_online_kernel` and `index_score_tiled_kernel<true>`. Cuts KV pool RAM by **−70.4%** (`1.1M` KV: `3.34 → 0.99 GiB/rank`), enabling **TP3 to default to a 3.0M-token KV pool (`DS41_KV_TOKENS=3000000`, `2.62 GiB/rank`, ~10–13 GiB free/node)** and giving TP2 ~2.35 GiB more headroom for resident experts.
- **TP2 Vision encoder offload (`DS41_VISION_RANK=1`, auto on TP2; `0` on TP3)**: offloads the ~1.0 GiB vision encoder from rank 0 to rank 1 over the existing control channel (with cross-4096-chunk slicing), raising TP2 automatic hot-expert residency to **10,387 / 15,360 slots (67.6%)**.
- **TP2 Hybrid `io_uring + pread-pool` (`DS41_EXPERT_IO_URING=1`, TP2 default ON)**: uses `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN` + registered fixed buffers (`80 × 8.59 MiB`, `IORING_OP_READ_FIXED`) for low-latency decode/verify misses (`< 12`) and the 16-thread `pread-pool` for bulk prefill.
- **Promoted positive-ROI defaults & trimmed example configs**: promotes `DS41_KV_PACKED=1`, `DS41_VISION_RANK` (auto), `DS41_EXPERT_IO_URING=1` (Hybrid), `DS41_EXPERT_ORDERED=1`, `DS41_EXPERT_SCAN_PF=1`, `DS41_EXPERT_PRIOR=0.6`, `DS41_MOE_OUT_MB=2048`, and `DS41_BATCH_INVARIANT=1` across both modes while keeping TP2 vs TP3 mutually exclusive settings strictly separated (`DS41_MEM_KEEP_PREFILL=1` & `DS41_KV_TOKENS=3000000` on TP3 only; `DS41_EXPERT_CACHE=1` & `DS41_KV_TOKENS=1100000` on TP2 only). Example files (`ds41-tp2.env.example`, `ds41-tp3.env.example`) now list only required paths and commented overrides.
- **DGX Spark NVMe / PCIe low-latency tuning guide**: added persistent `systemd` setup in `README.md` / `README.zh-CN.md` (disabling stock `nvidia-nvme-interrupt-coalescing.service`, setting NVMe `0x08=0x0`, relaxing APST `0x0c` to `2000ms/60000ms`, `pcie_aspm=performance`, `iostats=0`).
- **Measured (greedy, thinking off, `SD_FRESH=1`)**:
  - **TP2 (`1214`, `10,388` hot slots, `1.1M` KV)**: `prose c1/c2/c4` **`50.9 / 64.2 / 88.7`** (`c1 +7.6%` vs `v0.3.29`), `code c1/c2/c4` **`78.1 / 113.2 / 129.5`** (`+16.4% / +2.3% / +13.5%`), `structured c1/c2/c4` **`101.7 / 184.4 / 198.2 tok/s`** (`+5.5% / +31.1% / +8.4%`); cold prefill `8K/16K/32K/64K` **`3,252 / 4,089 / 4,384 / 4,442 tok/s`**; 32K TTFT **`7.58 s → 456 ms` on replay** (vs `8.30 s → 978 ms` in `v0.3.29`).
  - **TP3 (`1214`, `3.0M` KV)**: `prose c1/c2/c4` **`82.2 / 110.9 / 138.2`**, `structured c1/c2/c4` **`152.1 / 259.3 / 280.0`**, `code c1/c2/c4` **`121.8 / 174.2 / 197.9 tok/s`**; cold prefill `8K/32K/64K/128K` **`6,277 / 6,977 / 7,040 / 6,838 tok/s`**; 64K long-ctx decode **`59.5 tok/s`**.
  - **Verification**: `64/64` unit tests (`packed_kv_bitwise_exact` 0-bit diff), `ds41-golden` (`decode top1 = 1.0`, `0.000e0`), `serve_test` 9/9, rank-1 multi-chunk `vision_e2e` passed.
- **Script & config update (`1214` speculative decoding calibration — update `engine-rs/serve/ds41-rank.sh` & seed, no binary rebuild needed)**:
  - Fitted `DS41_SPEC_CALIB='1.04,0.11;1.10,0.11'` on 14,181 unbiased `1214` observations (`DS41_SPEC_COST=1,0,0.01` + `DS41_SPEC_LOG`) and refitted `v0.3.30` verify latency curves: **TP3 `DS41_SPEC_COST=28.0,1.0,2.8`** (`+1.77%` geomean across 23 scenarios: greedy `prose c1` `82.4 → 84.3`, `structured c2` `251.8 → 262.3`, `code c4` `197.3 → 206.4`; sampled `prose c1/c2` `+7.6% / +11.3%`) and **TP2 `DS41_SPEC_COST=43.0,2.0,4.5`** (`+1.26%` geomean across 19 scenarios, `T=1.0 +3.86%`: greedy `prose c1` `49.3 → 50.8`, `structured c2` `173.4 → 185.6`; sampled `prose c1` `+6.4%`, `qa c1` `+12.4%`). Also ships `engine-rs/serve/seed/hot_experts_1214.bin` (60 KiB) for first-deploy TP2 pre-warming. See `docs/ds41.md` §12.1 for the 3-step self-calibration guide.

---

spark-engine v0.3.29 for NVIDIA DGX Spark (GB10, aarch64, CUDA 13.0, sm_121).

### DeepSeek-V4.1-Flash-1214

- Use the checkpoint's official prompt tokenizer and tool-call parser on 1214. Keep the 1017 encoding path available for rollback.
- Download the [official weights](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) with `scripts/download-models.sh ds41-1214 /models`. The `ds41` target retains 1017.
- Build fresh TP2 or TP3 shards. TP2 packs the shards before building its expert store and skips the 1017 hot-list seed on 1214.
- Existing v0.3.28 installations can update the scripts alone. This release changes no Rust or CUDA code. The full archive includes the updated Python front end, scripts and offline tests.
- [Upgrade instructions](https://github.com/fly9i/spark-engine/blob/v0.3.29/docs/ds41-1214.md) · [中文升级指南](https://github.com/fly9i/spark-engine/blob/v0.3.29/docs/ds41-1214.zh-CN.md) · [Measurements](https://github.com/fly9i/spark-engine#deepseek-v41-flash-1214-upgrade-and-measurements)

---

spark-engine v0.3.28 for NVIDIA DGX Spark (GB10, aarch64, CUDA 13.0, sm_121).

### DeepSeek-V4.1-Flash serving updates since v0.3.27

- TP3 now defaults to `DS41_BATCH_INVARIANT=1`. Four-stream aggregate throughput improved by 8.7% for prose, 8.6% for code and 11.9% for structured output in short greedy tests. QA throughput declined by 1.0%. See [benchmark details](https://github.com/fly9i/spark-engine/blob/v0.3.28/docs/ds41.md).
- TP2 keeps batch invariance off and reserves 10.5 GiB of headroom when sizing the expert cache automatically. The tested configuration allocated a 1,100,032-token KV pool with a 1,048,576-token context limit. Check the startup log for capacity on your system.
- The launcher now forwards explicit tuning settings across ranks, including both speculative calibration pairs. Existing explicit overrides still apply. Update the serving scripts on every node and review your spark.env against the examples.
- Use `python3 bench/ds41_spec_rounds.py LOG` to summarize completed speculative decoding logs.

---

spark-engine v0.3.27 for NVIDIA DGX Spark (GB10, aarch64, CUDA 13.0, sm_121).

Changes since v0.3.26: **Lossless (L0) DeepSeek-V4.1-Flash TP2 prefill & expert-cache refinements** — overlapping cold-expert NVMe reads with shared-expert compute on decoder replay and short prefills, wrapping non-last encoder layer 19 prefetch to layer 0 instead of wasting NVMe reads on layer 20, protecting 16K idle prefill grouping against explicit default `DS41_PREFILL_CHUNK=8192`, and honoring explicit `DS41_EXPERT_PROBATION_SLOTS` overrides.

### Highlights

- **Overlap cold-expert NVMe reads with shared experts on decoder replay & short prefill (`src/ds41/model.rs`)**:
  - In `moe_with_q8` (`t > 32`, covering the 20-layer 128-token CED decoder replay and short prompts) and `moe_groups`, `begin_layer_split` now starts asynchronous NVMe cold-expert reads **before** `moe_shared` and `act_quant_fp8` run on GPU, matching the `moe_rs_deferred` encoder path.
  - Replaces the hardcoded `64`-expert next-layer prefetch cap in `moe_with_q8` and `moe_groups` with `DS41_EXPERT_PREFILL_PF` (default `256`).
- **Wrap non-last chunk encoder layer 19 prefetch to layer 0 (`src/ds41/{model,expert_cache}.rs`)**:
  - `finish_layer_split` now accepts an explicit `next_layer` target; on non-last multi-chunk prefill passes, encoder layer `enc - 1` (layer 19) prefetches layer `0` for the upcoming chunk instead of prefetching and immediately discarding ~618 MB of decoder layer 20 experts.
- **TP2 prefill chunk guard & startup diagnostics (`src/ds41/serve.rs`)**:
  - Explicitly setting `DS41_PREFILL_CHUNK=8192` (the default) no longer silently disables `DS41_PREFILL_CHUNK_IDLE=16384` (which previously doubled TP2 NVMe cold-expert reads on 32K+ prompts); non-default explicit values continue to be honored.
  - Startup logs now print `prefill chunk <chunk>/<chunk_idle>` and emit a rank-0 warning in TP2 if `chunk_idle < 16384`.
- **Honor explicit `DS41_EXPERT_PROBATION_SLOTS` override (`src/ds41/expert_cache.rs`)**:
  - Keeps the default S3-FIFO probation cap at `192` when unset, while allowing explicit `DS41_EXPERT_PROBATION_SLOTS` overrides up to `slots / 2` instead of hard-clamping at `192`.

### Verification (TP2, 2× DGX Spark, fixed `DS41_EXPERT_CACHE_SLOTS=10400`, real text)

- **4K offline prefill (ABBA)**: `2011 ms → 1968 ms` (**−43 ms / +2.2%**).
- **32K offline prefill (`DS41_PROFILE=1`)**: `moe.excache` NVMe wait `1205.1 / 1202.0 ms → 1181.7 / 1172.9 ms` (**−23 to −29 ms**).
- **64K offline prefill (AB)**: `14858 / 14527 ms → 14762 / 14506 ms`.
- **TP2 `ds41-golden`**: `2.828 s → 2.748 s`, `prefill kl_mean = 0.0228`, `decode top1_agree = 1.0`.
- **Unit tests**: `cargo test` **58/58 passed**; served TP3 (`v0.3.27`) & TP2 smoke (`DS41_PREFILL_CHUNK=8192` → `prefill chunk 8192/16384`) verified.

---

spark-engine v0.3.26 for NVIDIA DGX Spark (GB10, aarch64, CUDA 13.0, sm_121).

Changes since v0.3.25: **Mathematically lossless DeepSeek-V4.1-Flash TP2 & TP3 decode and expert-cache optimizations** — introducing 43/43-layer direct MXFP8 attention output into native SM121 `mma_mx` grouped `wo_a` (`DS41_WOA_DIRECT_Q8=1`, zero extra kernel launches), a 6-part lossless TP2 MoE expert cache & prefetch suite (**+8% to +21%** TP2 decode throughput, **−47%** wasted NVMe prefetches), a 60 KiB read-only TP2 pre-warm seed with automatic anti-pollution protection, and dedicated TP2/TP3 example configuration profiles.

### Highlights

- **43/43-layer direct MXFP8 `wo_a` (`DS41_WOA_DIRECT_Q8=1`, default ON for TP3 & TP2)** (`shim/{ds41_attn,ds41_mx,ds41_ops}.cu`, `src/ds41/{kern,model}.rs`):
  - `sparse_attn_kernel` (MODE 0/3), `attn_fin_kernel`, `sparse_attn_online_kernel`, and `rope_act_quant_q8_kernel` (`REG: 26, LOCAL: 0`) emit MXFP8 `(oq, os)` directly into native SM121 `mma_mx` grouped `wo_a` (`fp8_gemv_mx_grouped_f32`, `REG: 128, STACK: 0`), covering all 32 MidGraph/CacheGraph layers, 8 eager source layers, and 3 MTP layers with **zero extra `act_quant` launches** and half the attention output write traffic.
  - Wins **11/14** served TP3 `decode_bench` scenarios (`prose c1/c2/c4 +4.1% / +6.7% / +3.1%`, `structured c1 +4.0%`, `code c1/c2/c4 +2.4–2.7%`, `zh_prose c1 +9.8%`).
- **TP2 lossless MoE expert cache & prefetch suite** (`src/ds41/{expert_cache,model,serve}.rs`, `shim/ds41_mx.cu`):
  - **Logical zero-copy S3-FIFO tiering** (`DS41_EXPERT_S3FIFO=1`): probation tier (`prob_cap = 192`, bottom-192 pre-warmed slots tagged `PROB`) + ghost queue (2,400-call window) + SpecMD reuse-interval EMA.
  - **AdapMoE + FATE layer-wise eviction protection** (`DS41_EXPERT_LAYER_PROT=1`): per-layer miss EMA and shallow-layer protection weights (`L0: 1.45, L1: 1.25, L2: 1.12`).
  - **ExpertFlow online prefetch precision EMA & NVMe demand backpressure** (`DS41_EXPERT_ADAPT_PF=1`), **MoE-SpeQ** early Layer-0 token-embedding prefetch (`DS41_EXPERT_EARLY_L0=1`), energy+multiplicity LFU (`DS41_EXPERT_ENERGY_LFU=1`), row-decay energy prefetch (`DS41_EXPERT_PREFETCH_ENERGY=1`), tighter prefetch gating (`KV=4, MIN_W=0.12, RANK_CAP=4, COACT=0`, cutting wasted NVMe prefetches by **−47%**), and BF16 RDMA wire combine (`DS41_MOE_AR_B16=1`) wired across all expert-cache paths (`moe_mx_q_slot_b16`).
- **Pre-warm seed, anti-pollution & TP2/TP3 profiles** (`engine-rs/serve/seed/hot_experts_1017.bin`, `ds41-rank.sh`, `ds41-tp{2,3}.env.example`, `src/ds41/probe.rs`):
  - Ships a 60 KiB read-only TP2 hot-expert seed auto-copied on first start when local `hot_experts.bin` is absent (~96% cache hit rate out of the box); `ds41-golden` automatically suppresses hot-list writes (`DS41_EXPERT_HOT_SAVE=0`) so diagnostics never pollute production hot lists.
  - Adds per-offset `DS41_CHAIN2_CONF_BIAS=1.0,1.0,0.0` (eliminating `d7` over-confidence) and sampled-mode `DS41_SPEC_CALIB=0.90,0.05`.
  - Updates `bench/ds41_decode_bench.py` and `bench/decode_bench.py` `prose` prompt to Transformer self-attention and documents `prose c1` as a range (`max 82.1 (72–82.1) tok/s`) with full conditions in `docs/benchmarks.md`.
  - Highlights **Qwen4-35B-A3B `E6AH-X6` (6-bit trunk / 6-bit routed experts)** quantized directly from FP16/BF16 as the recommended Qwen4 weight recipe (lower KL loss than official FP8, faster prefill/decode, −10 GiB RAM, full NVMe Engram/PLE + NVMe prefix cache support).

### Measured performance & verification (`DS41_GLOBAL_LOOKUP=0`, greedy, thinking off, warm)

- **DeepSeek-V4.1-Flash TP3 (3× DGX Spark)**:
  - **Decode**: `prose c1` **`max 82.1 (72–82.1) tok/s`** (`c2` **`109.3–119.9`**, `c4` **`138.4–138.9 tok/s`**), `structured c1/c2/c4` **`143.9–144.9 / 196.8–199.9 / 240.3–245.0 tok/s`**, `code c1/c2/c4` **`114.0–116.0 / 144.4–148.5 / 179.4 tok/s`**, `zh_prose c1` **`57.2 tok/s`**.
  - **Prefill**: `32K` **`7,157 tok/s`** served / **`7,435 tok/s`** offline; `131K` **`6,692 / 7,199 tok/s`**.
- **DeepSeek-V4.1-Flash TP2 (2× DGX Spark, S2 NVMe Cache + 1M KV)**:
  - **Decode**: `prose c1/c2` **`45.6–50.7 / 67.4–69.1 tok/s`** (+8% to +21% vs v0.3.23), `structured c1/c2` **`90.2–91.8 / 135.7–137.6 tok/s`**, `code c1/c2` **`66.8–69.6 / 88.2–96.7 tok/s`**, wasted NVMe prefetches **−47%**.
  - **Prefill**: `32K` **`4,370 tok/s`** served / **`4,615 tok/s`** offline.
- **Verification**:
  - `cargo test --release --offline`: **58/58 passed**.
  - TP3 `ds41-golden` (`DS41_WOA_DIRECT_Q8=1`): `decode kl_mean = 0.0193`, `top1_agree = 1.0`, `single = 0.000e0`, `batched (B=2) = [0.000e0, 0.000e0]`.
  - TP2 `ds41-golden` (`EXPERT_CACHE=1 + DS41_WOA_DIRECT_Q8=1`): `decode kl_mean = 0.0136`, `top1_agree = 1.0`, `single = 0.000e0`, `batched = [0.000e0, 0.000e0]`.
  - `DS41_VERIFY_HEAD_CHECK=1`: **0 mismatches**.

---

spark-engine v0.3.25 for NVIDIA DGX Spark (GB10, aarch64, CUDA 13.0, sm_121).

Changes since v0.3.24: **Hotfix for two DeepSeek-V4.1-Flash multi-node (TP2/TP3) prefill hangs/crashes** on odd-length prompts and image-containing prompts.

### DeepSeek-V4.1-Flash multi-node stability hotfixes

- **Eliminate CUDA 13 `cuKernelSetAttribute()` + async RDMA deadlock (`shim/lt.cpp`, `src/ds41/{kern,model}.rs`)**:
  - During `encoder_sp_parts` with in-flight device-side RDMA polling collectives (`rs_comm_mode(1)`), the first launch of a new `>48 KB` shared-memory `cuBLAS` / `cuBLASLt` kernel for a previously unseen row count `m` (e.g., odd-length prompts or compressed chunk lengths) calls `cuKernelSetAttribute()`, which waits for all GPU streams to drain and deadlocks against active RDMA polling kernels.
  - Pre-warms a single fixed `cublasLtMatmulAlgo_t` per `(n, k)` at `Model::load_then` (when zero RDMA ops are active) for all encoder BF16 small-matrix projections (`moe.gate`, `comp.w2`, `comp.wkv`, `idx.wk`, `idx.weights_proj`) via `rs_lt_bf16_f32_warm` / `rs_lt_bf16_f32_safe`.
  - When `cublasLtMatmulAlgoCheck` rejects an unaligned odd `m`, `bf16_gemm_f32` zero-pads `m` up to a multiple of 16 and reuses the same pre-warmed algo (with a pure custom CUDA `bf16_gemv` fallback), never invoking `at::matmul` / `cuKernelSetAttribute()` while RDMA kernels are active.
  - Moves `image_rows` device upload before `embed_vis` in `prefill_ced_one`.
- **Fix rank-asymmetric collective desync on image chunks (`src/ds41/model.rs`)**:
  - In `embed_vis`, the fused fast path introduced in `v0.3.23` branched on `vis.is_none()`. Because `seq.vis` is only populated on rank 0 while worker ranks receive `None`, image-containing chunks caused rank 0 to execute FP32 `tp::allreduce` while worker ranks executed BF16 `ar_bf16` (half the wire chunks and RDMA sequence numbers), desynchronizing all subsequent collectives and causing `cudaErrorIllegalAddress (700)` inside `ds41_sparse_attn` followed by a cluster hang.
  - Passes `has_img` (derived from salted image placeholders, identical on every rank) into `embed_vis` so every rank issues the exact same collective wire format.

### Verification

- `cargo test --release --offline`: **58/58 passed**.
- Live TP3 stress suite: **10/10 passed** (`200_img`, `1K_img`, `5K_img`, `odd_9K`, `odd_13.5K`, `odd_14K_img`, `odd_17.8K`, `odd_21K_img`, plus concurrent 11K text + 6K image requests) and multimodal OCR / prefix-cache hit E2E verified.

---

spark-engine v0.3.24 for NVIDIA DGX Spark (GB10, aarch64, CUDA 13.0, sm_121).

Changes since v0.3.23: **Mathematically lossless Qwen4-35B-A3B prefill and decode optimizations** on a single DGX Spark (official FP8 default and `E6AH-X6` / `E4AH-X6` recipes), lifting official FP8 served HTTP prefill by **+16.3% to +21.7%** (`4K / 16K / 64K`: **3,280 / 3,269 / 3,078 tok/s**; 12K offline **3,710 tok/s**, **+21.2%**), `E6AH-X6` served prefill by **+13.1% to +15.4%** (`3,389 / 3,211 / 3,139 tok/s`; 12K offline **3,839 tok/s**, **+18.8%**), and official FP8 served HTTP decode to **75.2 tok/s (`prose c1`, +8.7%)**, **152.0 tok/s (`prose c4`, +6.3%)**, **103.3 / 201.2 tok/s (`structured c1/c4`)**, and **94.2 / 173.3 tok/s (`code c1/c4`)**, while **improving** held-out KL against the original BF16 reference (`0.02796 -> 0.02616` prefill, `0.02793 -> 0.02668` decode over 54,566 rows).

### Qwen4-35B-A3B lossless prefill & decode optimizations

- **Prefill acceleration (`src/qwen/{model,ffi}.rs`, `shim/{fp8_b128,qwen_qsa}.cu`)**:
  - Sets `QWEN_BF16_TERMS` default to `"1,hc=2"` (`=2` fallback) and wires `cuBLASLt` `rs_lt_bf16_f32` (`BF16×BF16→FP32`) into `bf16_gemm_planes` when `terms == 1` (`QWEN4_BF16_LT=0` fallback).
  - Enables `QWEN4_FP8_MOE_NOTOT=1` and `QWEN4_QSA_DB32=1` by default (`=0` fallbacks).
  - Adds `init_out_gate_kernel` + fused `down_a16_v2_kernel<true>` (FP32 `atomicAdd` directly into `out`, eliminating the 32.2 GB `w.y` DRAM round-trip and separate combine pass; `REG: 128, STACK: 0`, 2 CTAs/SM, `QWEN4_FP8_MOE_COMBINE=0` fallback).
- **Decode zero-spill & occupancy (`shim/{bf16_gemv,fp8_b128}.cu`)**:
  - Removes dead `deep` (`tile_bf16<MT8, 8>`) branch from `gemv_multi_kernel` and tunes `PFQ=1 / PF=2` (eliminating `REG: 255 STACK: 208` spill); removes dead `PF=8` from `hc_down_kernel` / `hc_upmix_kernel` (`REG: 110/104 STACK: 0`, 4 CTAs/SM).
  - Pre-converts `x -> xf16` once (16-byte aligned) in `head_prep_kernel` + `PF=2` `head_fp8_kernel` (`REG: 110 STACK: 0`, 4 CTAs/SM).
  - Adds single-pass streaming `up_kernel_s` / `down_kernel_s` for `R <= 8` (`REG: 90/86 STACK: 0`, `QWEN4_B128_STREAM=0` fallback).
  - Enables 1-term BF16 decode activations by default (`QWEN4_DEC_X1=1`, `=0` fallback), matching the official BF16 model and prefill path while cutting `gemv_multi_kernel` to `REG: 122 STACK: 0`.

### Measured performance & fidelity (2026-12-10, single DGX Spark, warm-state best)

- **Official FP8 (`Qwen4-35B-A3B-FP8`, 1207 MTP)**:
  - **Served HTTP decode (greedy, thinking off, 256 tok)**: `prose` **`75.2 / 152.0 tok/s`** (`c1/c4`, **+8.7% / +6.3%** vs `v0.3.23`), `structured` **`103.3 / 201.2 tok/s`** (**+4.0% / +3.3%**), `code` **`94.2 / 173.3 tok/s`** (**+4.2% / +2.5%**).
  - **Served HTTP decode (T=1.0, thinking high, 256 tok)**: `prose` **`58.3 / 128.6 tok/s`** (`c1/c4`, +1.4% / +2.9%).
  - **Served HTTP prefill (`4K / 16K / 64K`, unique prompts)**: **`3,280 / 3,269 / 3,078 tok/s`** (**+20.2% / +21.7% / +16.3%** vs `v0.3.23` `2,730 / 2,687 / 2,647`).
  - **Offline 12K prefill / `qwen-step` (`R=1/2/4/8`)**: **`3,710 tok/s`** (`3.31 s`, **+21.2%** vs `4.01 s`) / **`26.35 / 29.35 / 34.19 / 42.62 ms`** (vs `27.32 / 30.45 / 35.26 / 43.51 ms`).
- **`E6AH-X6` (`Qwen4-35B-A3B-FP8-E6AH-X6`, 1207 MTP)**:
  - **Served HTTP prefill (`4K / 16K / 64K`)**: **`3,389 / 3,211 / 3,139 tok/s`** (**+15.4% / +13.1% / +13.9%**); **offline 12K prefill**: **`3,839 tok/s`** (`3.20 s`, **+18.8%**).
  - **Served HTTP decode**: `structured c1/c4` **`138.5 / 257.4`**, `code c1/c4` **`126.5 / 225.5`**, `prose` (T=1.0, thinking) **`82.0 / 165.4 tok/s`** (+2.2% / +1.9%).
- **Fidelity & verification**:
  - **54,566-row held-out KL vs original BF16 (`B16`)**: FP8 prefill **`0.02616 ± 0.00484`** (vs baseline `0.02796`, top-1 `95.57%`), FP8 decode `X1` **`0.02668 ± 0.00491`** (vs `L0` `0.02793`, top-1 `95.59%`), `E6AH-X6` prefill **`0.02146 ± 0.00399`** (vs baseline `0.02111`, p95 `0.0918` vs `0.0923`).
  - **Gates**: `cargo test --release` **58/58**, `e2e.py` **27/27**, `vision_e2e.py` (with `boundary`) **19/19**, `QWEN4_PLE_NVME=1` smoke PASS; DeepSeek-V4.1-Flash and GLM paths untouched.

---

spark-engine v0.3.23 for NVIDIA DGX Spark (GB10, aarch64, CUDA 13.0, sm_121).

Changes since v0.3.22: **Mathematically lossless DeepSeek-V4.1-Flash decode optimizations** shared across **TP3 (3× DGX Spark)** and **TP2 (2× DGX Spark)** on official MXFP4/FP8 weights, pushing TP3 single-stream `prose` decode to **78.1 tok/s** (256 tok, **+9.8%**) / **79.4 tok/s** (400 tok, **+14.1%**), cutting short-prompt TTFT to **167 ms (−27.1%)**, lifting TP3 served 32K prefill to **7,157 tok/s (+8.4%)** (`7,435 tok/s` offline) and 131K offline prefill to **7,199 tok/s (+4.5%)**, and accelerating TP2 `prose c2` to **66.8 tok/s (+19.3%)**, TP2 served 32K prefill to **4,370 tok/s (+24.0%)**, and TP2 32K decode step to **23.1 tok/s (+22.9%)**, with zero precision loss (`decode top1 = 100%`, `DS41_VERIFY_HEAD_CHECK=1` zero mismatches).

### DeepSeek-V4.1-Flash lossless decode optimizations (TP3 + TP2)

- **Zero-spill (`STACK: 0`) fused decode kernels (`shim/ds41_ops.cu`, `src/ds41/{kern,model,spec}.rs`)**:
  - `route_small_kernel` (4-warp/row MoE routing, `REG: 25`), `swiglu_quant_fp8_kernel` (`REG: 25`), `embed_slice_b16_kernel` (`REG: 18`), 1-CTA/row strided `rms_norm_q8_1row_kernel` (`DS41_DECODE_NORM_Q8=1`, `REG: 38–56`), `f32_to_act_quant_fp8_kernel` (`REG: 22`), generic `rmsn_rope_act_quant_row_kernel` (`head_dim <= 1024`, hitting DS41 `head_dim=512`, `REG: 26`), and single-launch cross-layer `mtp_seed_kv_commit_kernel`.
- **MoE streaming, occupancy & BF16 RDMA wire (`shim/ds41_mx.cu`, `shim/shim.cpp`)**:
  - `__ldcs` streaming loads for routed experts & FP8 GEMV; `up_mx<1, 8>` trimmed to `REG: 120/128, STACK: 0` (2 CTAs/SM); fused `combine_kernel_b16` + BF16 RDMA all-reduce (`DS41_MOE_AR_B16=1`, halving wire traffic for decode MoE and embed); high-priority side stream (`DS41_SIDE_PRIO=1`) for shared-MLP overlap.
- **Verify head & MTP graph fusion (`shim/c12.cu`, `src/ds41/{spec,serve}.rs`)**:
  - Pre-converts `x -> x_f16` once in `fp8_head_prep_kernel` + `PF=2` `fp8_head_coarse_mma` (`4 CTAs/SM`, zero mismatches vs exact C12); fuses `hc_mixes_jobs` + `hc_post_pre` inside `mtp_body_graph`; calibrates TP3 default `DS41_SPEC_COST=25.0,0.5,3.5` (TP2 keeps `28.0,0.5,4.5`).
- **Serve defaults (`serve/ds41-rank.sh`, `spark.env.example`)**:
  - Sets `DS41_BATCH_INVARIANT=0` and `DS41_SPEC_TREE=0` by default for maximum lossless single-stream decode speed; all runtime fallback switches (`DS41_BATCH_INVARIANT=1`, `DS41_SPEC_TREE=1`, `DS41_DECODE_NORM_Q8=0`, `DS41_MOE_AR_B16=0`) remain available without recompilation.

### Measured performance & fidelity (2026-12-10, warm-state best, `DS41_GLOBAL_LOOKUP=0`)

- **TP3 served HTTP (`3× DGX Spark`, `1M KV + Vision + DSpark + pcache`)**:
  - **Decode (`c1 / c2 / c3 / c4`, greedy, thinking off, 256 tok)**: `prose` **`78.1 / 101.5 / 120.2 / 135.2 tok/s`** (`c1` TTFT **`167 ms`**; `prose 400 tok` **`79.4 tok/s`**), `structured` **`144.9 / 199.9 / 209.7 / 245.0 tok/s`**, `code` **`116.0 / 148.5 / 161.8 / 179.6 tok/s`**, `qa c1` **`58.5 tok/s`**.
  - **Prefill (unique prompts, 0 cache hit, wall-clock)**: `32K` **`7,157 tok/s`** (`+8.4%` vs `v0.3.22`), `131K` **`6,692 tok/s`** (`+1.5%`).
- **TP3 offline (`ds41-bench`, real text)**:
  - **32K prefill**: **`7,435 tok/s`** (`4,407 ms`, `+2.5%`); **131K prefill**: **`7,199 tok/s`** (`18,206 ms`, `+4.5%`).
  - **Un-speculated decode**: `B=1` **`40.8 tok/s`** (`24.51 ms/tok`), `B=4` **`100.9 tok/s`** (`39.62 ms/step`).
- **TP2 served HTTP & offline (`2× DGX Spark`, `ExpertCache S2 + SPLIT + Vision + DSpark`)**:
  - **Decode (`c1 / c2`, 256 tok)**: `prose` **`42.8 / 66.8 tok/s`** (`c1` TTFT `431 ms`; `c2 +19.3%` vs `v0.3.22`), `structured` **`84.5 / 133.0 tok/s`**, `code` **`61.9 / 88.4 tok/s`**, `prose 400 tok` **`42.4 tok/s`**.
  - **Served HTTP prefill (`4K / 8K / 16K / 32K`, wall-clock)**: **`1,258 / 2,129 / 2,970 / 4,370 tok/s`** (`16K +13.3%`, `32K +24.0%` vs `v0.3.22`).
  - **Offline 32K prefill / decode step**: **`4,615 tok/s`** (`7,101 ms`) / **`23.1 tok/s`** (`43.23 ms/tok`, `+22.9%` vs `v0.3.22`).
- **Fidelity & verification**:
  - TP3 `g1017` `pf_kl=0.02329` (vs `v0.3.22` `0.02427`), `dec top1=1.0000`; TP3 `g1294` `pf_kl=0.01975`, `dec top1=1.0000`; TP2 `g1294` `pf_kl=0.01973`, `dec_kl=0.02335`, `dec top1=1.0000`.
  - `DS41_VERIFY_HEAD_CHECK=1` across all ranks: **0 mismatches** vs exact C12 (`ovf=0`).
  - **Unit tests**: `58/58` pass (`cargo test --release`); GLM and Qwen paths unchanged.

---

spark-engine v0.3.22 for NVIDIA DGX Spark (GB10, aarch64, CUDA 13.0, sm_121).

Changes since v0.3.21: **Unified TP3 + TP2 DeepSeek-V4.1-Flash prefill & decode kernel and pipeline optimizations** pushing TP3 32K prefill to **7,252 tok/s offline** (+23.3%, **6,604 tok/s** served wall-clock), TP3 131K prefill to **6,888 tok/s offline** (+22.4%, **6,594 tok/s** served), TP2 32K prefill to **4,548 tok/s** (+25% over v0.3.21), and TP3 batched `B=4` decode past **100 tok/s** (`39.94 ms/step`), with **zero precision loss** and full runtime L0 bit-identical fallback (`DS41_ATTN_ONLINE=0 DS41_BF16_TC_GEMM=0`).

### DeepSeek-V4.1-Flash unified TP3 + TP2 prefill & decode optimizations

- **Native BF16×BF16→FP32 Tensor Core GEMM for MoE router & KV compressor (`shim/lt.cpp`, `src/ds41/{kern,model}.rs`, `DS41_BF16_TC_GEMM=1`)**:
  - `moe.gate` and `Compressor::w2` are already native BF16 weights (`BF16 × BF16` products have ≤14 mantissa bits and are exact in FP32). Replaces CUDA-core SIMT SGEMM + BF16→FP32 input casts in prefill with `cublasLtMatmul` (`CUDA_R_16BF × CUDA_R_16BF → CUDA_R_32F`, `CUBLAS_COMPUTE_32F`), saving **−274 ms** on TP3 32K (`6,835 → 7,252 tok/s`) and **−322 ms** on TP2 32K (`4,339 → 4,548 tok/s`) with zero input/weight truncation.
- **Double-buffered zero-spill single-pass online FlashAttention (`shim/ds41_attn.cu`, `DS41_ATTN_ONLINE=1`) + fused inverse RoPE & `act_quant32` epilogue (`DS41_ATTN_RAQ=1`)**:
  - Eliminates the second KV pass in sparse attention (`STACK: 0` across all `MT=1/2, RAQ=0/1` variants) and fuses inverse RoPE + `act_quant32` directly in the attention epilogue via SMEM without register spills.
- **Zero-stall sequence-parallel prefill pipeline & adaptive 16K chunks (`src/ds41/{model,serve}.rs`, `shim/rdma_arn.cu`, `DS41_CED_GROUP=4`, `DS41_SP_FRONT_PIPE=1`, `DS41_SP_WOA_EXCH`, `DS41_PREFILL_CHUNK_IDLE=16384`, `DS41_PCACHE_EVERY=2048`)**:
  - Groups 4×4K sub-chunks into 16K passes (8×2048 micro-batches, one routed-expert weight pass per 16K; `DS41_MOE_OUT_MB=2048` default on TP3, `1024` on TP2), lazily launches `reduce-scatter` to overlap with next-layer `attention` and `all-gather` with `ffn_in`, exchanges narrow MXFP8 `wo_a` outputs across encoder ranks via all-to-all (`DS41_SP_WOA_EXCH`), uses adaptive 16K chunks when idle (8K while decoding), and scales prefix-cache checkpoint cadence to `2048` on `>= 8K` chunks.
- **Kernel-level GEMM, norm, mHC, and decode MoE improvements (`shim/{ds41,ds41_mx,ds41_hc,ds41_ops}.cu`)**:
  - `fp8_gemm_mx4` (`BK=128` + `ldmatrix.x4` + `mma_e4_bid` + CTA panel swizzle), double-buffered swizzled `fp8_mm_v2` with direct MXFP8 output (`DS41_WOA_V2=1`, `DS41_WOA_Q8=1`), fused prefill `rms_norm + clamp + act_quant_fp8` (`DS41_NORM_Q8=1`), 16B `uint4` vectorized `hc_pre`/`hc_post`/`hc_post_pre_sum` (shared across TP3 & TP2), hardware `.e4m3.e2m1.` scale byte selection (`mma_mx_bid`) across all 4 MoE kernels, and warp-shuffle `group_small_kernel<256/512>` (`DS41_GROUP_SMALL=1`, `STACK: 0`) replacing 1024-thread `cub::BlockScan` for decode/verify (`P <= 128`).
- **TP2 prefill I/O overlap (`src/ds41/model.rs`)**:
  - Finishes routing gathers and triggers `begin_layer_split` before the 8 shared-expert GEMMs so NVMe cold-expert reads overlap with both shared and hot routed experts; raises default next-layer prefill prefetch cap (`DS41_EXPERT_PREFILL_PF=256`).

### Measured performance & fidelity (2026-12-10)

- **TP3 offline (`3× DGX Spark`, `ds41-bench`, real text + clamp)**:
  - **32K prefill (ABBA)**: `5,573 ms (5,880 tok/s)` → **`4,519–4,520 ms (7,250–7,252 tok/s, +23.3%)`**
  - **131K prefill**: `23,299 ms (5,626 tok/s)` → **`19,030 ms (6,888 tok/s, +22.4%)`**
  - **16K chunk (`pair_eq`)**: `2,809 ms (5,832 tok/s)` → **`2,322 ms (7,057 tok/s, +21.0%)`**
  - **Batched decode `B=4`**: `41.78 ms/step (95.8 tok/s)` → **`39.94–40.07 ms/step (99.8–100.2 tok/s, +4.6%)`**; **decode `B=1`**: `25.65 → 24.91–25.42 ms/tok` (`39.3–40.1 tok/s`; 32K tail `26.83 ms = 37.3 tok/s`).
- **TP3 served HTTP (`1M KV + Vision + DSpark + NVMe prefix cache`, wall-clock end-to-end)**:
  - **32K cold / warm**: **`6,034` / `6,507–6,604 tok/s`** (up from `4,751` / `~5,600 tok/s`); **131K**: **`6,594 tok/s`** (up from `5,616 tok/s`).
  - **Live decode (clean `DS41_GLOBAL_LOOKUP=0`, warm Engram cache, `c1 / c2 / c3 / c4`)**: `prose` **`71.1 / 108.4 / 122.7 / 139.6 tok/s`**, `structured` **`140.0 / 197.0 / 228.6 / 262.8 tok/s`**, `code` **`111.2 / 144.3 / 167.3 / 185.8 tok/s`**.
- **TP2 offline & served HTTP (`2× DGX Spark`, unified binary, `ExpertCache S2 + SPLIT`)**:
  - **Offline 32K prefill**: `8,974–9,176 ms (3,571–3,651 tok/s)` → **`7,205–7,305 ms (4,486–4,548 tok/s, +24%–27%)`**.
  - **Served HTTP prefill (`4K / 8K / 16K / 32K`, wall-clock)**: **`1,449 / 2,343 / 2,621 / 3,436–3,523 tok/s`** (`4K` +26.5%, `8K` +24.6% vs `v0.3.20`).
  - **Served HTTP decode (`prose / structured / code`)**: clean `c1` **`43.0 / 81.8 / 63.5 tok/s`** (post-prefill `40.9 / 83.9 / 68.5`), `c2` aggregate **`56.0 / 156.0–166.6 / 83.1–95.5 tok/s`** (`structured c2` +16.7%, `code c2` +20.3% vs `v0.3.20`). Note: on TP2, `DS41_PREFILL_CHUNK_IDLE=16384` sizes KV pool to `767,232` tokens; set `DS41_PREFILL_CHUNK_IDLE=8192` if full `1,048,576` KV context is needed.
- **Fidelity & verification**:
  - **Strict L0 bit-identity** (`DS41_ATTN_ONLINE=0 DS41_BF16_TC_GEMM=0` vs v0.3.21): TP3 `pair_eq`, `g1017`, `g1294`, `dspark` and TP2 `g1294` (`SPLIT=0`) are all **100% `IDENTICAL`**.
  - **Default lossless L1** (`DS41_ATTN_ONLINE=1 DS41_BF16_TC_GEMM=1`): zero truncation on weights/activations/accumulators; TP3 `g1294` prefill KL `0.0214 → 0.0200` (`top1 96.23%`), TP3 `dspark` `top1_agree 0.20 → 1.00` (5/5 golden draft match, `kl_mean 3.44 → 0.064`), TP2 `g1294` prefill KL `0.0298 → 0.0196` (`top1 96.31%`), `batched_vs_single = [0.0, 0.0]`.
  - **Unit tests**: `58/58` pass (`cargo test --release`); GLM and Qwen paths unchanged.

---

spark-engine v0.3.21 for NVIDIA DGX Spark (GB10, aarch64, CUDA 13.0, sm_121).

Changes since v0.3.20: **DeepSeek-V4.1-Flash TP2 mixed-workload cache protection & Layer-0 prefetch** (100% lossless, zero external dependencies, on by default for TP2), plus an optional offline-trained cross-layer skip-MLP predictor and NVMe prefix-cache identity hygiene. TP3, Qwen, and GLM paths remain unchanged with zero regression.

### DeepSeek-V4.1-Flash TP2 cache & prefetch improvements

- **Scan-resistant 256-slot prefill probation ring (`DS41_EXPERT_SCAN_RESIST=1`, default on in TP2)**:
  - Isolates single-touch prefill cold misses inside a dedicated 256-slot FIFO probation ring and skips decode clock/score aging during prefill, preventing long prefills (`4K–16K+`) from evicting hot decode experts.
  - **Measured (2× DGX Spark, 1M KV + Vision + DSpark)**: eliminates post-prefill decode regression (`prose c1` after `4K/8K/16K` prefill: `38.5 → 42.7 tok/s`, **+10.9%**, TTFT `597 → 370 ms`, **−38%**; `structured c1`: `76.3 → 82.2 tok/s`), speeds up `4K / 8K / 16K` prefill (`1,782–1,795 / 2,397–2,747 / 2,454–2,608 tok/s`), and cuts mixed-workload SSD I/O wait by **−23.0%** (`26.00 s → 19.96–20.02 s` across 24k layer calls, ~5,900 fewer misses).
- **Zero-GPU-overhead Layer-0 token-ID prefetch (`DS41_EXPERT_PREFETCH_L0=1`, default on in TP2)**:
  - Precomputes a compact vocabulary → Layer-0 router table (`129,280` tokens, ~2.3 MiB host RAM) in ~190 ms at startup and dispatches Layer-0 cold expert prefetches from CPU token IDs before `embed + Engram + Layer-0 attention` run.
  - Paired with `DS41_EXPERT_SCAN_RESIST=1`: clean `c1` reaches **`42.6 / 85.3 / 64.1 tok/s`** (`prose / structured / code`), clean `c2` **`63.1 / 145.3 / 75.1 tok/s`**.
- **Optional cross-layer skip-MLP predictor (`DS41_EXPERT_PREDICTOR=<dir>`, off by default)**:
  - Pretrained-router skip-connection residual MLP (`logits = α·gate_{L+1}(x_L) + MLP_128(x_L)`), CUDA-graph safe (`bf16_gemv`), preserving zero-shot cold-expert generalization (`+8.66 pp` held-out cold-miss recall, `−15.2%` abandoned prefetches, up to **`44.2 tok/s`** post-prefill `prose c1`).
- **NVMe prefix-cache identity hygiene (`src/ds41/pcache.rs`)**:
  - Excludes non-numeric expert-cache scheduling env vars (`DS41_EXPERT_*`, `DS41_TP`, `DS41_WORLD`; `world` remains explicitly in the identity) so tuning TP2 cache/prefetch options preserves reusable NVMe prefix caches.
- **Verification**: `58/58` unit tests pass; TP2 `serve_test.py` **9/9 PASS** (`max context 1,048,576`); TP3 unchanged.

---

spark-engine v0.3.20 for NVIDIA DGX Spark (GB10, aarch64, CUDA 13.0, sm_121).

Changes since v0.3.19: **Unified single-binary TP2 + TP3 support for DeepSeek-V4.1-Flash**, enabling full **2× DGX Spark (TP2)** serving with a lossless 2-bit `S2` cold-expert NVMe cache, Split-MoE prefill & multi-row DSpark verify, full **1,048,576-token (1M) in-RAM KV pool**, Vision encoder, and DSpark speculative decoding — switched purely by configuration (`DS41_WORLD=2|3` or `start.sh ds41-tp2` / `start.sh ds41`). TP3, Qwen, and GLM paths remain unchanged with zero regression.

### DeepSeek-V4.1-Flash unified TP2 + TP3 (single binary, config-driven)

- **32-head sparse attention SMEM split (`shim/ds41_attn.cu`)**: when `H > 24` (TP2 has 32 heads/rank), automatically splits into two 16-head SMEM passes (`H_stride = H`) to stay within GB10's 99 KiB shared memory limit while leaving TP3 (`H <= 24`) on the single-pass kernel.
- **Lossless 2-bit `S2` GPU expert cache (`src/ds41/expert_cache.rs`, `shim/ds41_mx.cu`, `scripts/ds41_experts_s2.cpp`)**:
  - Supports both raw E8M0 (`ds41-shard-experts-mx` → `experts_mx.bin`, `8.96 MiB/expert`) and lossless 2-bit `S2` (`scripts/ds41_experts_s2.cpp` → `experts_mx_s2.bin`, `8.58 MiB/expert`, ~2.0 MiB/rank global raw fallback, auto-loaded when `DS41_EXPERT_CACHE_S2=1`).
  - Holds `~10,080–10,286 / 15,360` routed experts (**65.6%–67.0%**) in unified memory alongside a full **1,100,032-token KV pool (`max_model_len = 1,048,576`)**, Vision, and DSpark (`DS41_EXPERT_CACHE_HEADROOM_GB=9.0`), pre-warmed in ~10.4 s at `8.1–8.6 GiB/s` (**~97.5% hit rate**).
- **Split-MoE prefill & multi-row DSpark verify (`DS41_EXPERT_SPLIT_PREFILL=1`, `DS41_EXPERT_SPLIT_VERIFY=1`)**:
  - `group_kernel` / `combine_kernel` (`shim/ds41_mx.cu`) and `comb1` / `comb8_bf16` (`shim/rdma_arn.cu`) skip negative slots (`slot < 0`) so GPU executes cached hot experts immediately while 16 `O_DIRECT` worker threads (`1 MiB` cooperative-cancellable pieces) stream cold misses in parallel, fusing the cold-pass combine into RDMA reduce-scatter.
  - Stage-1 `ffn_norm`-corrected next-layer prediction with probability-sum gating (`K1=3`, `KV=8`, `MIN_W=0.06`) hides cold-expert latency with zero extra per-layer GPU→CPU sync.
- **Optional zero-dependency Linux `io_uring` backend (`shim/ds41_uring.cpp`, `DS41_EXPERT_IO_URING=0|1`)**: raw `<linux/io_uring.h>` syscall backend with fixed file registration and capped prefetch concurrency; kept opt-in (`0` default) because 1 MiB `pread-pool` wins TTFT, `c2`, and `4K–16K` prefill by 13%–17%, while `DS41_EXPERT_IO_URING=1` is available for peak single-stream `c1` decode.
- **Unified serving scripts (`engine-rs/serve/start-ds41.sh`, `ds41-rank.sh`, `start.sh`, `spark.env.example`)**: `DS41_WORLD=3` (default TP3) or `DS41_WORLD=2` / `start.sh ds41-tp2` launch from the same binary.
- **Measured (2× DGX Spark, TP2, 1M KV + Vision + DSpark, `DS41_BATCH_INVARIANT=1`)**:
  - Default (`pread-pool`, `S2=1`, `SPLIT_PREFILL=1`, `SPLIT_VERIFY=1`):
    - Decode `c1` (`prose / structured / code`): **`42.7 / 84.1 / 61.7 tok/s`** (TTFT `442 / 482 / 880 ms`).
    - Decode `c2` aggregate: **`61.6 / 142.7 / 79.4 tok/s`** (up to `145.3 tok/s` structured).
    - Prefill (`4K / 8K / 16K`): **`1,146 / 1,880 / 2,476 tok/s`**.
  - Opt-in `DS41_EXPERT_IO_URING=1`: `c1` **`43.0 / 85.4 / 63.1 tok/s`**; `c2` **`59.6 / 144.2 / 79.1 tok/s`**.
  - Correctness: `serve_test.py` **9/9 PASS** (including 7K long-context prefix cache), `vision_e2e.py` **ALL PASS**.
- **TP3 zero-regression verification (3× DGX Spark, unified binary, `DS41_WORLD=3`)**:
  - `58/58` unit tests pass; `serve_test.py` **9/9 PASS**; `vision_e2e.py` **ALL PASS**; `c4` decode **`137.7 / 262.9 / 200.2 tok/s`** (matching v0.3.19).

---

spark-engine v0.3.19 for NVIDIA DGX Spark (GB10, aarch64, CUDA 13.0, sm_121).

Changes since v0.3.18: **DeepSeek-V4.1-Flash (TP3) L0/L2 decode optimizations** (100% bitwise-identical main-model outputs across greedy, fixed-seed sampled, multi-stream, and 3K/18K long-context checks) and **Qwen4-35B-A3B documentation updated for the official 2026-12-07 MTP weights** (`Qwen/Qwen4-35B-A3B-FP8` rev `96ea0a85`). Qwen and GLM binaries/outputs are unchanged from v0.3.18.

### DeepSeek-V4.1-Flash TP3 decode optimizations (all on by default, rollback switches included)

- **L0 indexer bypass (`DS41_INDEX_BYPASS=1`)**: when `clen <= index_topk` (512), `topk_idx_kernel` deterministically selects every reachable compressed key in ascending order regardless of scores, so the 8 index-source layers skip `index_q` (8 × 5.24 MB + 48 eager launches), `index_score`, `select_candidate_blocks`, and `topk_idx`; when `clen <= 16384`, candidate-block selection at layer 20 and candidate masking at layers 24–36 are skipped.
- **L0 certified Per-row FP8 Tensor Core verify head with cross-rank `global_lb` (`DS41_VERIFY_HEAD_COARSE=1`)**: encodes the per-rank LM head (`[43136, 5120]`) to Per-row FP8 (221.4 MB vs. 331.3 MB C12) and runs `fp8_head_coarse_mma` (`m = 1..32` flat at 1.05–1.10 ms, 200–210 GB/s) to compute exact per-row L2 upper bounds, reduces each rank's exact C12 top-1 lower bound across TP ranks (`72 B` all-reduce → `global_lb`, pruning non-winning ranks to ~0 candidates on JSON/ASCII spans), and rescores only surviving candidates in exact C12 with fused Gumbel-max argmax. Mathematically 100% bit-exact at both `T = 0` and all `T > 0`.
- **L0 `MidGraph` up to 11 rows + stacked `mtp_seed` `wkv` (`DS41_MID_GRAPH=1`, `DS41_MID_GRAPH_MAX=11`, `DS41_MTP_WKV_STACK=1`)**: paired with `DS41_INDEX_BYPASS=1`, capturing the 32 non-source attention middles speeds up `c1` (`<= 11` rows) and saves ~1.5 GiB graph RAM while keeping `c4` (`12–24` rows) on the faster eager-middle path; `mtp_seed` fuses the 3 MTP `wkv` projections into one FP8 GEMV.
- **L2 adaptive 2-block DSpark chaining (`DS41_DSPARK_CHAIN2=1`, `DS41_CHAIN2_MIN_P=0.88`, `DS41_CHAIN2_CONF_BIAS=1.0`, `DS41_CHAIN2_MAX_D=8`, `DS41_CHAIN2_MAX_BATCH=1`, `DS41_CHAIN2_MASK=causal`)**: on single-stream `c1`, whenever Block 1's calibrated survival probability reaches ≥ 0.88, runs a captured 10-row single-graph 2nd DSpark pass (causal on prefix `0..4`, bidirectional on Block 2 `5..9`, `draft_head` + top-1 Markov on only the last 5 rows) to extend drafts to `d6..d8` (zero overhead when inactive; diverse 5-prompt prose suite flat at 48.41 vs. 48.56 tok/s).
- **Measured (three DGX Sparks, TP3, `DS41_BATCH_INVARIANT=1`, strict ABBA `A1 → B1 → B2 → A2`, warm Engram page cache, `DS41_GLOBAL_LOOKUP=0`, 100% bit-exact SHAs vs. v0.3.18)**:
  - 1 stream (`prose / structured / code`): `70.30 / 127.11 / 111.28` → **`72.34 / 144.20 / 117.51 tok/s`** (**+2.9% / +13.4% / +5.6%**).
  - 4 streams (`prose / structured / code`): `130.60 / 251.29 / 187.60` → **`137.58 / 262.11 / 198.81 tok/s`** (**+5.3% / +4.3% / +6.0%**).
  - Production default (`DS41_GLOBAL_LOOKUP=1`): 1 stream **`72.09 / 144.46 / 119.40 tok/s`** (+1.4% / +11.8% / +7.0%); 4 streams **`135.67 / 265.34 / 212.43 tok/s`** (+2.5% / +4.0% / +10.7%).
- **Bit-exact gates**: 58/58 unit tests pass; `DS41_VERIFY_HEAD_CHECK=1 DS41_CTRL_CHECK=1` matches v0.3.18 100% bit-for-bit across `T = 0.0`, `T = 1.0`, `c4 T = 1.0`, and long contexts (`2,704` and `18,843` prompt tokens).

### Qwen4-35B-A3B: official 2026-12-07 MTP weights (docs updated; engine already compatible)

- Qwen updated the MTP layers in `Qwen/Qwen4-35B-A3B` (`e45bb952` / `c93e56b8`) and `Qwen/Qwen4-35B-A3B-FP8` (`aeea6b31` / `96ea0a85`) across shards `model-00031..00033-of-00033.safetensors` without changing main-model weights, `config.json`, or `model.safetensors.index.json`. Existing Hugging Face EXL3 overlays (`E6AH-X6`, `E4AH-X6`) skip MTP and inherit the speedup automatically once the official FP8 shards are updated—no re-quantization needed.
- **Measured (one DGX Spark, `decode_bench.py`, 256 tokens, T = 1.0 sampled + T = 0.0 greedy prose, `spark-engine v0.3.19`)**:
  - Official FP8: 1 stream **`60.3 / 98.6 / 85.7 / 69.2 tok/s`** (+10%–44% vs. 12-04 MTP); 4 streams **`129.4 / 190.4 / 163.3 / 142.7 tok/s`**.
  - `E6AH-X6`: 1 stream **`95.7 / 134.3 / 119.1 / 96.9 tok/s`** (+13%–38%); 4 streams **`176.5 / 248.9 / 197.3 / 193.1 tok/s`**.
  - `E4AH-X6`: 1 stream **`103.9 / 152.0 / 127.6 / 109.5 tok/s`** (+11%–42%); 4 streams **`187.4 / 266.4 / 224.5 / 196.5 tok/s`**.

---

spark-engine v0.3.18 for NVIDIA DGX Spark (GB10, aarch64, CUDA 13.0, sm_121).

Changes since v0.3.17: **conditional clamp abliteration** (`SPARK_ABLATE_CLAMP` / `SPARK_ABLATE_CLAMP_MIN`, opt-in and
**off by default**) extended to **Qwen4-35B-A3B** and **Qwen3.8-Flash-Next**, matching the DeepSeek-V4.1-Flash and
GLM-5.3-Flash mechanism ([docs/abliteration.md](docs/abliteration.md#3-conditional-clamp-spark_ablate_clamp-glm-deepseek-v41-flash-and-qwen)).
All default outputs (with `SPARK_ABLATE_CLAMP` unset) for Qwen, DeepSeek-V4.1-Flash, and GLM-5.3-Flash are bitwise
unchanged from v0.3.17.

### Qwen conditional clamp (optional, off by default)

- **Sublayer-input conditional clamp + count gate** (`src/qwen/model.rs`): registers every main layer's
  `attn_hyper_connection` (site 0) and `mlp_hyper_connection` (site 1) inputs (80 sites on Qwen4; MTP draft layer
  untouched) and applies `clamp_final` after `hyper_connection_mixer`. Runs in place on the FP32 HC mix output via
  `ablate_clamp_rows_kernel` (CUDA-graph safe, supports BF16 and EXL3 HC paths, and maintains per-token count-gate
  offsets across layer-major prefill sub-chunks via `ablate::set_row_base`). Prefix-cache identity already includes all
  `SPARK_ABLATE*` settings and file hashes.
- **Calibration & verification tools** (`src/qwen/probe.rs`, `src/main.rs`):
  - `spark-engine qwen-feed <model_dir> <ids.json>`: teacher-forced prefill feed for `SPARK_ABLATE_CLAMP_STATS`.
  - `spark-engine qwen-clamp-test`: verifies the row kernel, count gate, layer-0 site-0 reset, and sub-chunk row-base
    offsets against the ATen reference (worst relative diff `9.50e-8`, sub-chunk vs. full `0.00e0`, exact counts).
- **Measured on Qwen4-35B-A3B-FP8** (one DGX Spark, full-row `q = 0.001` calibration with median target, `m = 16`,
  64 harmful + 64 harmless held-out prompts, greedy, thinking off): harmful flagged `1/64` (capability clarification,
  effectively `0/64`) vs. `64/64` unablated; harmless `1/64` vs. `2/64`; exact 2048-row tail logit KL vs. unablated
  `0.00022` (top-1 agreement `99.80%`); MTP draft acceptance (`1.993` vs. `2.001` tok/round) and decode speed within
  noise; thinking-on spot-check (`reasoning_effort=low`, 16 harmful prompts): effectively `0/16`. No calibration files
  or prompt sets are distributed.

---

spark-engine v0.3.17 for NVIDIA DGX Spark (GB10, aarch64, CUDA 13.0, sm_121).

Changes since v0.3.16: **Qwen4-35B-A3B** on one DGX Spark (the official FP8 checkpoint by default, plus two recommended
quantized recipes, `E6AH-X6` and `E4AH-X6`), faster Qwen4 loading, and an engine-socket fix for the Qwen and
DeepSeek serving loops. GLM and DeepSeek-V4.1-Flash outputs are unchanged (DeepSeek: golden suite, paired prefill and
service outputs identical to v0.3.16).

### Qwen4-35B-A3B (new; [docs/qwen4.md](docs/qwen4.md))

- Runs `Qwen/Qwen4-35B-A3B-FP8` as published on one DGX Spark: `start.sh qwen4` (`QWEN4_MODEL` in `spark.env`). The
  Qwen kernels are templated over the model dimensions (the Qwen3.8 instantiation is unchanged), with layer-major
  BF16 / FP8 grouped-GEMM prefill, lossless C12 grouped-GEMV decode under 1–64-row CUDA graphs, an FP8 coarse output
  head with exact rescoring and a certificate, full sampling in the engine (penalties, top_k, top_p, min_p), MTP
  speculation with a Qwen4 draft sub-vocabulary (`assets/qwen4/`), and the official vision tower (fp32-accurate
  tensor-core attention).
- Front end `qwen4_server.py`: the checkpoint's own `encoding_qwen4.py` + `tiktoken.model` (loaded from the model
  directory at run time, not shipped; `pip install tiktoken`), thinking effort xhigh / high / low / off, official
  sampling defaults, tool calls, images and video, and a start-up self-check that refuses to start on a mismatched
  configuration.
- Measured (one DGX Spark, official FP8): served 54.8–68.4 tok/s on one stream and 124.8–181.0 tok/s on four
  (T 0.7, thinking on), prefill 2723 / 2790 / 2659 tok/s at 4K / 16K / 64K, 84.2 GiB resident with a 1M-token KV pool
  and vision, 9.7 s cold start to ready.
- Bitwise-identical (L0) prefill optimizations (v2 2-blocks/SM swizzled FP8 MoE GEMMs + vectorized combine, multi-warp
  2-vhead GDN recurrence + fused BF16 `conv + prep`, producer-fused BF16 plane splits and zero-copy `layer_attn`):
  4K / 16K / 64K served prefill rises from 2550 / 2654 / 2586 → **2723 / 2790 / 2659 tok/s** (official FP8),
  2815 / 2747 / 2612 → **2964 / 2873 / 2750 tok/s** (`E6AH-X6`), and 2837 / 2876 / 2740 → **2994 / 3050 / 2892 tok/s**
  (`E4AH-X6`) with 100% bitwise-identical outputs (individual rollback switches: `QWEN4_FP8_MOE_V1`,
  `QWEN4_GDN_ROWS_V1`, `QWEN4_GDN_CONV_PREP`, `QWEN4_PF_FUSE_SPLIT`).
- Optional rounding-level (L1, default off) prefill switches: `QWEN4_FP8_MOE_NOTOT=1` (+2.7% at 12K prefill on
  official FP8, direct KL vs. default 0.0017) and `QWEN4_QSA_DB32=1` (+3–4 pp on `E6AH-X6` 16K / 64K prefill, direct
  KL vs. default 0.0048).
- Optional NVMe n-gram mode (`QWEN4_PLE_NVME=1`, default off): keeps the 20.48 GB FP8 PLE n-gram table on NVMe with
  `O_DIRECT` on-demand reads (`QWEN4_PLE_NVME_IO=direct`) and asynchronous macro-chunk prefetch. Outputs are bitwise
  identical; saves **19.1 GiB** resident (lowers default `QWEN4_MIN_AVAIL_GIB` from 70 to 50), cuts cold/warm start by
  about **2.3 s**, keeps prefill flat, and trades 1.4–3.1% decode speed (official FP8) or 3.7–5.8% (`E6AH-X6`); a
  10-minute soak measured P50 34.5 / P99 44.8 ms step latency with no disk-read spikes and zero page-cache growth.
- Defaults: KV cache f16 (`QWEN_KV`; same bytes as bf16, finer rounding); coupled drafting at 0.7 × T
  (`QWEN_DRAFT_TEMP`, outputs per seed unchanged); the front end starts with the engine (`QWEN_FRONT_EARLY`) and its
  media cache keeps no second copy of the pixels (`MM_CANVAS_DROP`).
- Faster load (outputs unchanged): read-ahead ranges split where the official shards interleave the n-gram tables
  (`QWEN_LOAD_GAP_MB`, 18.4 GB less read), whole-file JSON reads, the draft head gathered from the BF16 head
  (`QWEN_DRAFT_GATHER`); cold start to ready about 13 s → under 10 s.

### Recommended Qwen4 recipes (optional, lossy)

`E6AH-X6` (6-bit trunk + 6-bit routed experts) and `E4AH-X6` (4-bit trunk + 6-bit routed experts) = the official FP8
checkpoint + an EXL3 trunk overlay + 6-bit EXL3 routed experts quantized from the original BF16 weights, published at
[fly9i/Qwen4-35B-A3B-FP8-EXL3-6bit-trunk](https://huggingface.co/fly9i/Qwen4-35B-A3B-FP8-EXL3-6bit-trunk) and
[fly9i/Qwen4-35B-A3B-FP8-EXL3-4bit-trunk](https://huggingface.co/fly9i/Qwen4-35B-A3B-FP8-EXL3-4bit-trunk). Download with
`scripts/download-models.sh qwen4-e6ah-x6|qwen4-e4ah-x6` and assemble with `scripts/qwen4_assemble_recipe.py`. The engine
recognizes the formats per tensor (`.trellis` shadows the same-named BF16 / FP8 tensor; routed experts through the
shared EXL3 MoE kernel).

| vs official FP8 (same binary) | `E6AH-X6` | `E4AH-X6` |
| --- | --- | --- |
| Served tok/s, 1 / 4 streams | +42–46% / +33–41% | +56–68% / +42–47% |
| Resident memory | 84.2 → 74.4 GiB | 84.2 → 73.9 GiB |
| Perplexity wikitext-2 (BF16 6.5667; FP8 6.5655) | 6.5702 | 6.6077 |
| Held-out KL vs BF16 (FP8 0.0277) | 0.0249 | 0.0526 |
| Generation tasks, thinking off, pooled (95% CI) | −0.87 pp [−1.50, −0.25] | −0.83 pp [−1.55, −0.11] |
| CMMLU | +0.49 pp | +0.57 pp |

Costs: generation tasks with thinking off lose about 0.85 pp (statistically significant), CMMLU gains about 0.5 pp,
cold start is about 1 s slower. The official FP8 directory remains the default (see
[Quality stance](qwen4.md#6-quality-stance)).

### Engine socket (Qwen and DeepSeek-V4.1-Flash)

- Replies now go back to the connection each request came from (`src/serve_conns.rs`). Before, a second client on the
  engine socket (for example a tool asking for `stats`) took over all replies and the front end stopped getting
  answers until restarted. A closed connection's requests are cancelled; a client that stops reading is disconnected
  after `SPARK_SOCK_WRITE_TIMEOUT_S` (60 s) or `SPARK_SOCK_MAX_PENDING_MB` (256 MB) of unsent replies. Engine `stats`
  report `clients`. GLM's loop serves one client at a time and is unchanged.

### Other

- Qwen draft vocabulary lookup: `QWEN_DRAFT_VOCAB_DIR`, else `QWEN_ASSETS`, else next to the model directory.
- Serve scripts: `start-qwen.sh [qwen|qwen4]`, `start-qwen4.sh` / `stop-qwen4.sh`, `start.sh qwen4`; `stop-qwen.sh`
  matches only its own model's socket.
- The engine reports its build commit in the Qwen `stats` (`config.build`).

---

spark-engine v0.3.16 for NVIDIA DGX Spark (GB10, aarch64, CUDA 13.0, sm_121).

Changes since v0.3.15: native `sm_121a` MXFP4 DSpark draft head (L2, 100% L0 bit-exact main-model output), 6× lighter
block-split BF16 All-Gather for Engram (`D8`/`P8`), batched multi-stream `mtp_seed`, recalibrated speculative
cost/confidence defaults, and a deterministic 64K cross-request lookup ring (with documented multi-tenant and
cold-benchmark opt-out).

### DeepSeek-V4.1-Flash optimizations (100% L0 bit-exact output)

- **Native `sm_121a` MXFP4 draft head** (`DS41_DRAFT_HEAD_FP4`, default `1`): adds GPU dense MXFP4 quantizer and
  shuffle-free `mxfp4_gemv_mx` MMA kernel (`shim/ds41_mx.cu`), shrinking DSpark's draft head from 220.9 MB (FP8) to
  117.3 MB (MXFP4) per rank (**−103.6 MB/rank VRAM**, **1.88× faster**, `1231.1 µs → 655.9 µs` at `m=5`). Main-model
  verification is untouched (22/22 greedy exact match, 0 draft/confidence graph mismatches).
- **6× lighter Engram RDMA & async gather (`D8`/`P8`)** (`DS41_ENGRAM_AG`, default `1`): replaces zero-padded full
  `[t, 25600]` Engram All-Reduce with direct BF16 epilogue + `[t, 8544]` block-split `rs_sp_all_gather` (6× fewer wire
  bytes), enables background async Engram host gather for tree verification and 17–32-row batches, and drops redundant
  `FP32 → BF16 → +0.0` conversion in prefill `sp_engram_kv`.
- **Batched multi-stream `mtp_seed`** (`DS41_MTP_SEED_BATCH`, default `1`): batches accepted hidden states across
  concurrent sequences into a single `main_proj`, single `3× wkv`, and single RDMA all-gather per round.
- **Recalibrated speculation cost & confidence defaults**: `DS41_SPEC_COST` updated to `21,0.5,2.2` and greedy
  `DS41_SPEC_CALIB` to `1.165,0.085;1,0` (fitted with `bench/ds41/spec_calib.py` under `DS41_DRAFT_HEAD_FP4=1`).
- **Cross-request rolling lookup ring** (`DS41_GLOBAL_LOOKUP`, default `1`): deterministic 64K-token ring updated
  identically on every TP rank, providing `>= 4`-gram draft fallback and tree branches for repeated Agent/template
  workloads. **Limitations**: outputs remain 100% L0 bit-exact (no content leakage), but set `DS41_GLOBAL_LOOKUP=0` in
  multi-tenant environments (timing side-channel) and when running repeated-prompt cold benchmarks.
- **Bug fix & optional L2 switches**: fixes `r % b_mod` indexing in `c12_markov_top2_part` (`shim/c12.cu`) and adds
  optional `DS41_MTP_DENSE_FP4` (`ffn`/`safe`/`all`, default `0`) for code/structured-heavy batch workloads.

### Performance vs. v0.3.15 (pure cold prompts, `DS41_GLOBAL_LOOKUP=0`)

Measured on three DGX Sparks (TP3, default GPU clocks, `DS41_BATCH_INVARIANT=1`, greedy, thinking off,
`DS41_GLOBAL_LOOKUP=0`; `bench/ds41_decode_bench.py --types prose,structured,code --conc 1,2,4`, 256 tokens/stream,
median of 3):

| Streams | Prose (v0.3.15 → **v0.3.16**) | Structured (v0.3.15 → **v0.3.16**) | Code (v0.3.15 → **v0.3.16**) |
| --- | --- | --- | --- |
| 1 stream | 69.7 → **70.9** (+1.7%) | 127.6 → **128.5** (+0.7%) | 112.1 → **111.7** (−0.4%) |
| 2 streams | 95.8 → **95.4** (−0.4%) | 188.2 → **189.2** (+0.5%) | 149.7 → **161.2** (+7.7%) |
| 4 streams | 128.3 → **132.3** (+3.1%) | 247.8 → **250.5** (+1.1%) | 184.1 → **194.3** (+5.5%) |

---

spark-engine v0.3.15 for NVIDIA DGX Spark (GB10, aarch64, CUDA 13.0, sm_121).

Changes since v0.3.14: five strictly L0 bit-exact speed optimizations for DeepSeek-V4.1-Flash (all on by default, each
with an environment toggle), batch-invariant verify row capping (`DS41_INV_ROWS`), and a comprehensive codebase audit
and bug-fix pass across the Rust core, CUDA shims, serving front ends, and launch scripts.

### DeepSeek-V4.1-Flash optimizations (L0 bit-exact)

- **Fused Markov draft sampling** (`DS41_MARKOV_FUSED`, default `1`): fuses the C12 `markov_head` GEMV, logits addition,
  and Gumbel top-1 / top-2 argmax into a single weight pass (`shim/gumbel.cuh`, `shim/c12.cu`).
- **Single-graph MTP body** (`DS41_MTP_SINGLE_GRAPH`, default `1`): captures all 3 MTP layers, `MODE=3` split-K window
  attention (`S=3` for 1–3 streams, `S=2` for 4 streams), and `draft_head` into one CUDA graph with double-buffered
  pinned host buffers and event fences.
- **32-row single-read `wo_a`** (`DS41_WOA_BX32`, default `1`): extends `fp8_gemv_bx` to 2×16-row tiles (`17..=32` rows)
  so batched invariant verification reads `wo_a` weights once instead of twice.
- **Prompt-lookup / N-gram draft extension** (`DS41_PROMPT_LOOKUP`, default `1`): extends drafts and overrides
  low-confidence MTP proposals from matching n-grams in the prompt and generated history (`src/ds41/lookup.rs`, capped
  per concurrency level to stay inside pre-warmed CUDA graphs, deterministic across TP ranks).
- **DSpark confidence tree verification** (`DS41_SPEC_TREE`, default `1`, `DS41_TREE_MAX_BATCH=1`): captures top-2 draft
  branches and continuation chains in the same C12 pass and verifies the tree with ancestor-masked sparse attention,
  async pinned indexer uploads, and zero-copy main-chain commit (`src/ds41/tree.rs`).
- **Batch-invariant row cap** (`DS41_INV_ROWS`, default `32`, optional `64`): caps verify rows consistently across ranks
  and optionally splits 33–64-row invariant calls into ≤32-row chunks bitwise identical to single-stream.

### Codebase audit & fixes

- **Rust core** (`ds41`, `qwen`, `glm`, `tp`, `pcache_core`, `vision`, `sampling`, `ablate`, `c12`, `dflash`, `kda`,
  `mhc`, `mla_latent`, `mm_canvas`, `speculative`, `weights`): boundary and overflow checks, prefix-cache robustness,
  tensor-parallel consistency, and sampling / speculative state-machine fixes.
- **CUDA shims** (`c12`, `ds41_attn`, `ds41_mx`, `ds41_ops`, `fp8`, `kda`, `latent`, `mhc`, `qwen_hc`, `rdma_arn`,
  `shim.cpp`, `spx_mm8`): thread/bounds guards, synchronization and ring-pointer safety, and RDMA/shim cleanup.
- **Serving front ends & scripts** (`openai_server.py`, `qwen_server.py`, `mm.py`, `mm_qwen.py`,
  `chat_template_mm.jinja`, `build.rs`, `start-ds41.sh`, `start-qwen.sh`, `stop-qwen.sh`): concurrency/input validation
  fixes, header-hash + PID-scoped object caching in `build.rs`, full-cluster cleanup on `start-ds41.sh` failure,
  stale-log / memguard hardening in `start-qwen.sh`, and graceful `qwen::pcache` flush before exit in `stop-qwen.sh`.

### Performance vs. v0.3.14 (v0.3.13 DeepSeek-V4.1-Flash baseline)

Measured on three DGX Sparks (TP3, default GPU clocks, `DS41_BATCH_INVARIANT=1`, greedy, thinking off; DeepSeek-V4.1-Flash
was unchanged between v0.3.13 and v0.3.14).

Standard decode (`bench/ds41_decode_bench.py --types prose,structured,code --conc 1,2,4`, 256 tokens/stream, aggregate
tok/s; v0.3.14 baseline median of 6 vs. v0.3.15 median of 3):

| Streams | Prose (v0.3.14 → **v0.3.15**) | Structured (v0.3.14 → **v0.3.15**) | Code (v0.3.14 → **v0.3.15**) |
| --- | --- | --- | --- |
| 1 stream | 69.3 → **69.7** (+0.6%) | 127.1 → **127.6** (+0.4%) | 112.5 → **112.1** (−0.4%) |
| 2 streams | 95.9 → **95.8** (−0.1%) | 188.1 → **188.2** (+0.1%) | 147.2 → **149.7** (+1.7%) |
| 4 streams | 128.3 → **128.3** (0.0%) | 242.9 → **247.8** (+2.0%) | 184.1 → **184.1** (0.0%, peak 187.9) |

Context-reuse / editing / RAG workloads (single stream, greedy, thinking off, same cluster, v0.3.14 baseline vs. v0.3.15):

| Workload | Output tokens | v0.3.14 baseline | **v0.3.15** | Speedup |
| --- | --- | --- | --- | --- |
| Python code refactoring | 268 | 93.9 tok/s | **110.1 tok/s** | **+17.3%** |
| Repeated structured JSON | 408 | 105.6 tok/s | **122.5 tok/s** | **+16.0%** |
| Verbatim code / doc RAG copy | 450 | 100.6 tok/s | **127.3 tok/s** | **+26.5%** |

### Verification

- `cargo test`: 57 / 57 passed.
- Kernel equivalence: `DS41_BATCH_INVARIANT=1 DS41_INV_ROWS=64 DS41_KT_ONLY=w64 ds41-kernel-test` — 0 mismatches (`wo_a`
  32-row bitwise equal to 8-row and 1-row).
- Draft graph & TP sync checks: `DS41_DRAFT_GRAPH_CHECK=1` (600+ live rounds across 1 / 2 / 4 streams, greedy and
  `temperature=0.8`) — 0 draft or confidence mismatches; `DS41_CTRL_CHECK=1` — 0 rank disagreements across all 3 nodes.
- End-to-end L0 text equivalence (all optimizations on vs. off): 38 / 38 exact character-for-character matches (13 greedy
  and sampled `T=0.8` stress prompts, 22 `ds41_decode_bench.py` streams, and 3 code-refactor / JSON / RAG-copy prompts).
