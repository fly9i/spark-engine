![spark-engine](docs/assets/banner-tp3.png)

# spark-engine

[中文](README.zh-CN.md)

A from-scratch inference engine for **NVIDIA DGX Spark (GB10, aarch64, CUDA 13 / sm_121)** that serves three large MoE
models through one OpenAI-compatible API, with speculative decoding and 1M-token context:

- **GLM-5.3-Flash** (EXL3 4-bit) across **two or three DGX Sparks** (tensor parallel over the ConnectX-7 RoCE links),
  with the DFlash2 drafter;
- **DeepSeek-V4.1-Flash** (the official MXFP4/FP8 checkpoints, `-1017` and `-1214`) across **two or three DGX Sparks** (TP3 all-in-RAM,
  or TP2 with lossless 2-bit `S2` cold-expert NVMe caching and 1M in-RAM KV), with DSpark speculative decoding, Engram
  tables streamed from NVMe and image input;
- **Qwen3.8-Flash-Next** (EXL3 4-bit) on **one DGX Spark**, with native MTP drafting, image/video input and the full
  hybrid stack;
- **Qwen4-35B-A3B** (**recommended: `E6AH-X6` 6-bit trunk / 6-bit routed experts** quantized directly from original FP16/BF16 — smaller KL loss than official FP8 and faster; official FP8 and `E4AH-X6` also supported) on **one DGX Spark**, with MTP drafting, **NVMe Engram/PLE streaming (`QWEN4_PLE_NVME=1`)**, **NVMe prefix cache (`QWEN_PCACHE=1`)**, image/video input and the official prompt encoding ([docs/qwen4.md](docs/qwen4.md)).

Everything that matters for performance is the project's own code — the EXL3 GEMM/MoE kernels, the GDN/KDA linear-attention
and sparse-attention kernels, the speculative-decoding state machine, the RDMA all-reduce, FP8 KV, the NVMe prefix cache
and the serving front end. It links only PyTorch's libtorch (tensor plumbing, cuBLAS, NCCL) and the EXL3 dequant kernels.
One binary runs every model; `start.sh glm|glm3|ds41|ds41-tp2|ds41-tp3|qwen|qwen4` picks one.

## DeepSeek-V4.1-Flash-1214 upgrade and measurements

[Upgrade guide](docs/ds41-1214.md) · [Official weights on Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [Optional TP3 clamp settings](docs/abliteration.md#deepseek-v41-flash-1214-tp3)

Existing 1017 deployments can keep the engine executable. **Update the Python front end and launch scripts, then build fresh shards from 1214.** TP3 and TP2 can share the original checkpoint but need separate shards. TP2 also needs the MX expert store and uses S2 compression by default. Prepare only the topology you run.

### Update scripts only

Source installations on main can run `git pull --ff-only origin main`. For a v0.3.28 or v0.3.29 tarball installation, run this on each host to update the front end and related scripts for the 256K max-effort budget without downloading the full release. Save custom edits first. The updater verifies files, backs up the old scripts and keeps `spark.env` and the engine executable.

```bash
(
  set -e
  cd /opt/spark-engine
  updater=$(mktemp)
  curl -fsSL https://raw.githubusercontent.com/fly9i/spark-engine/1561eb91cee53f87afd6afa5b3edcbea8946adb5/scripts/update-ds41-1214.sh -o "$updater"
  echo "9a578ef433b83e38c31a0de10f832836a206a5c0f8ed69fa13bc4de6aa37eb0b  $updater" | sha256sum -c -
  bash "$updater" .
)
```

The script update leaves the active model unchanged. Restart an existing 1214 server to raise the default `max` output budget from 128K in the v0.3.29 archive to 256K. Existing 1214 shards can be reused.

For a first upgrade to 1214, run `PATH="$PWD/.venv/bin:$PATH" bash scripts/download-models.sh ds41-1214 /models` and follow the [sharding, startup, verification and rollback steps](docs/ds41-1214.md). The `ds41` download target still selects 1017.

### 1214 decode throughput

2026-12-14 on DGX Sparks with direct 200 Gb/s RoCE links. Rates are in tokens/s. Multi-stream columns show aggregate throughput. TP2 reports the median of three consecutive runs. TP3 reports one run.

| Mode | Workload | 1 stream | 2 streams | 4 streams |
|---|---|---:|---:|---:|
| TP2 | Prose | 47.3 | 63.5 | 85.3 |
| TP3 | Prose | 82.5 | 109.9 | 138.2 |
| TP2 | Structured counting | 96.4 | 140.7 | 182.8 |
| TP3 | Structured counting | 154.0 | 206.3 | 281.1 |
| TP2 | Code | 67.1 | 110.7 | 114.1 |
| TP3 | Code | 122.7 | 159.5 | 201.1 |

Both topologies used the same local build and the `bench/ds41_decode_bench.py` timing method, a 32-token warmup per run, up to 256 tokens per stream, greedy decoding, thinking off and `DS41_GLOBAL_LOOKUP=0`. TP2 used the NVMe S2 expert cache without the 1017 hot-list seed. Single-stream TP2 prose measured 39.5, 50.2 and 47.3 tokens/s in sequence. The older 400-token results below use a different protocol.

**Time to first token.** Two different 32,744-token requests had zero prefix-cache hits. Replaying the first input hit 32,743 tokens on each topology.

| Mode | First input | Second input | Replay of first input |
|---|---:|---:|---:|
| TP2 | 8.33 s | 8.30 s | 978 ms |
| TP3 | 4.96 s | 4.65 s | 233 ms |

**DeepSeek-V4.1 serving update**. TP3 enables batch invariance and TP2 reserves more memory during expert cache sizing. See [measurements, configuration and round statistics](docs/ds41.md).

## At a glance

**How decode is measured** (DeepSeek 2026-10-30, v0.3.9; Qwen 2026-10-29, v0.3.8; the method commonly used for DGX Spark):
`bench/decode_bench.py` against the running server, two prompts — *prose* (a step-by-step explanation of how a hash map
works) and *structured* (count from 1 to 200) — 400 output tokens per request, 1 to 4 concurrent requests (each
concurrent request has a `Request ID: decode-<i>` line before the prompt), median of 5 runs. Every row says its
sampling: **greedy, thinking off** (temperature 0) or **T 1, thinking on** (temperature 1, reasoning tokens counted).
Aggregate = all decode tokens / the window from the first token of the earliest request to the last token of the
latest. GLM's rows are older (2026-10-08, v0.1.1, greedy, thinking off, a `(stream i/n)` suffix instead of the
`Request ID` line). Prefill, TTFT and startup: DeepSeek prefill 2026-10-30, Qwen prefill 2026-10-29, startup 2026-10-28.
More: [docs/benchmarks.md](docs/benchmarks.md), [docs/ds41.md](docs/ds41.md#7-performance). DeepSeek and Qwen were measured
on the updated system of [Test system and GPU clock](#test-system-and-gpu-clock) at default GPU clocks (sustained runs,
clock sampled every second, no throttling recorded); GLM's column is older (DGX OS 7.5.0, GPU clock locked at 2,200 MHz).

| | **GLM-5.3-Flash** | **DeepSeek-V4.1-Flash** | **Qwen3.8-Flash-Next** |
| --- | --- | --- | --- |
| Hardware | 2× DGX Spark (TP2, RoCE); 3× also supported | 3× DGX Spark (TP3, RoCE mesh); 2× (TP2) also supported | 1× DGX Spark |
| Architecture | 45 layers: KDA linear-attn + MLA/DSA sparse-attn, 288-expert MoE | 40 layers (20 encoder + 20 decoder): compressed sparse attention with a hierarchical indexer, 384-expert top-6 MoE, Engram n-gram tables, mHC | 48 layers: gated-DeltaNet + QSA sparse-attn, 512-expert top-10 MoE, per-layer n-gram |
| **Decode — prose, greedy, thinking off** (1/2/3/4 streams) | 52.9 / 66.5 / 73.3 / 82.9 tok/s | **max 82.1 (72–82.1) / 109.3–119.9 / 120.2 / 138.4–138.9 tok/s** (`v0.3.26`, TP3; [details](docs/benchmarks.md#v0326-benchmark-conditions--results)) | 68.4 / 98.0 / 122.4 / 139.2 tok/s |
| **Decode — structured, greedy, thinking off** (1/2/3/4 streams) | 92.5 / 119.1 / 158.0 / 168.0 tok/s | **143.9–144.9 / 196.8–199.9 / 209.7 / 240.3–245.0 tok/s** (`v0.3.26`, TP3) | 157.8 / 230.7 / 280.1 / 310.3 tok/s |
| **Decode — prose, T 1, thinking on** (1/2/3/4 streams) | not measured | 57.2 / 82.2 / 95.0 / 105.5 tok/s | 51.2 / 74.3 / 90.9 / 103.8 tok/s |
| **Decode — structured, T 1, thinking on** (1/2/3/4 streams) | not measured | 109.2 / 153.3 / 153.5 / 180.9 tok/s | 122.7 / 78.1 / 100.9 / 108.0 tok/s |
| **Prefill** | ~1,560 tok/s (10K–55K prompts) | **v0.3.26**: up to **7,435 tok/s** offline / **7,157 tok/s** served (32K) and **7,199 / 6,692 tok/s** (131K) on TP3; **4,615 / 4,370 tok/s** (32K) on TP2; 1M-token context supported | ~2,000 tok/s (13K–77K prompts) |
| **TTFT** (short prompt) | ~370 ms | **~167 ms** (`v0.3.23`, TP3); 185 ms for a 7K prompt restored from the NVMe prefix cache | ~140 ms |
| **Startup** (load → serving) | ~33 s | ~16 s (cold start, shards read from NVMe) | ~19 s (cold start) |
| Speculative decoding | DFlash2 drafter, tree/chain verify | DSpark (the checkpoint's draft stages), drafts per sequence from a cost model | native MTP + prompt-lookup |

"Prose" = a long explanation (lower draft acceptance); "structured" = counting 1–200 (high acceptance). Decode speed depends on the text
because of speculation.

### DeepSeek-V4.1-Flash Packed FP4 KV (3M TP3), TP2 Vision Offload & Hybrid NVMe I/O on v0.3.30 (2026-12-17)

`v0.3.30` ships **mathematically lossless** memory and NVMe I/O optimizations for **DeepSeek-V4.1-Flash** across **TP2 (2× DGX Spark)** and **TP3 (3× DGX Spark)** (64/64 unit tests including strict bitwise `packed_kv_bitwise_exact`, `ds41-golden` `decode top1 = 100%` & `0.000e0` single/batched parity, `serve_test` 9/9, multi-chunk `vision_e2e` on rank 1):

- **Official physically packed FP4 KV (`DS41_KV_PACKED=1`, L0 bit-exact, default ON for TP2 & TP3)**: stores the model's native E2M1 FP4 KV values physically packed (4-bit nibbles + per-32 E8M0 scale, 16B-aligned `288 B / 80 B` per row) with zero extra shared memory and 100% asynchronous `cp.async` double-buffering inside `sparse_attn_online_kernel` and `index_score_tiled_kernel<true>`. Cuts KV pool RAM by **−70.4%** (`1.1M` KV: `3.34 GiB → 0.99 GiB/rank`), allowing **TP3 to default to a 3.0M-token KV pool (`DS41_KV_TOKENS=3000000`, `2.62 GiB/rank`, ~10–13 GiB free per node)** and giving TP2 ~2.35 GiB extra RAM for resident experts.
- **TP2 Vision encoder offload (`DS41_VISION_RANK=1`, auto on TP2; `0` on TP3)**: offloads the ~1.0 GiB vision encoder from rank 0 to rank 1 over the existing control channel (with cross-4096-chunk slicing), reclaiming ~1 GiB on rank 0 so TP2 automatic sizing reaches **10,387 / 15,360 resident routed experts (67.6%)**.
- **TP2 Hybrid `io_uring + pread-pool` (`DS41_EXPERT_IO_URING=1`, TP2 default ON)**: combines `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN` + registered fixed staging buffers (`IORING_OP_READ_FIXED`, 80×8.59 MiB) for low-latency small decode/verify misses (`< 12`) with the 16-thread `pread-pool` for high-throughput bulk prefill.
- **Promoted positive-ROI defaults & trimmed example configs**: promotes `DS41_KV_PACKED=1`, `DS41_VISION_RANK` (auto), `DS41_EXPERT_IO_URING=1` (Hybrid), `DS41_EXPERT_ORDERED=1`, `DS41_EXPERT_SCAN_PF=1`, `DS41_EXPERT_PRIOR=0.6`, `DS41_MOE_OUT_MB=2048`, and `DS41_BATCH_INVARIANT=1` across both modes while preserving strict TP2 vs TP3 separation (`DS41_MEM_KEEP_PREFILL=1` & `DS41_KV_TOKENS=3000000` on TP3 only; `DS41_EXPERT_CACHE=1` & `DS41_KV_TOKENS=1100000` on TP2 only). Example profiles (`engine-rs/serve/ds41-tp2.env.example` and `ds41-tp3.env.example`) now contain only model paths and optional overrides.

| DeepSeek-V4.1-Flash-1214 (**v0.3.30**, greedy, thinking off, `SD_FRESH=1`) | TP3 (`1214`, 3.0M KV) | TP2 (`1214`, 67.6% hot cache + 1.1M KV) |
| --- | ---: | ---: |
| Served HTTP decode `prose c1 / c2 / c4` | **82.2 / 110.9 / 138.2 tok/s** | **50.9 / 64.2 / 88.7 tok/s** (`c1 +7.6%` vs `v0.3.29`) |
| Served HTTP decode `code c1 / c2 / c4` | **121.8 / 174.2 / 197.9 tok/s** | **78.1 / 113.2 / 129.5 tok/s** (`c1 +16.4%`, `c4 +13.5%`) |
| Served HTTP decode `structured c1 / c2 / c4` | **152.1 / 259.3 / 280.0 tok/s** | **101.7 / 184.4 / 198.2 tok/s** (`c2 +31.1%`, `c4 +8.4%`) |
| Cold prefill (`8K / 32K / 64K / 128K`; TP2 `8K / 16K / 32K / 64K`) | **6,277 / 6,977 / 7,040 / 6,838 tok/s** | **3,252 / 4,089 / 4,384 / 4,442 tok/s** |
| 32K TTFT (cold → pcache replay) / 64K decode | 32K **4.78 s** · 64K decode **59.5 tok/s** | 32K **7.58 s → 456 ms** (`v0.3.29`: `8.30 s → 978 ms`) |

### DeepSeek-V4.1-Flash Lossless TP2 & TP3 Optimization on v0.3.26 (2026-12-11)

`v0.3.26` delivers **mathematically lossless** decode and cache/prefetch optimizations for **DeepSeek-V4.1-Flash** across both **TP2 (2× DGX Spark)** and **TP3 (3× DGX Spark)** (58/58 unit tests, TP3 & TP2 `ds41-golden` `decode top1 = 100%` and `0.000e0` single/batched parity, `DS41_VERIFY_HEAD_CHECK=1` 0 mismatches):

- **43/43-layer direct MXFP8 `wo_a` (`DS41_WOA_DIRECT_Q8=1`, default ON for TP3 & TP2)**: `sparse_attn_kernel` / `attn_fin_kernel` and `rope_act_quant_q8_kernel` emit MXFP8 `(oq, os)` directly into native SM121 `mma_mx` grouped `wo_a` (`fp8_gemv_mx_grouped_f32`, `REG: 128, STACK: 0`), halving attention output write traffic with **zero** extra `act_quant` launches — winning **11/14** served TP3 scenarios (`prose c1/c2/c4` `+4.1% / +6.7% / +3.1%`, `structured c1` `+4.0%`, `code c1/c2/c4` `+2.4–2.7%`, `zh_prose c1` `+9.8%`).
- **TP2 SOTA lossless MoE expert cache & prefetch suite**: logical zero-copy **S3-FIFO** tiering (probation=192 + ghost queue + SpecMD reuse-interval EMA), **AdapMoE + FATE** shallow-layer eviction protection, **ExpertFlow** online per-layer prefetch precision EMA & NVMe demand backpressure, **MoE-SpeQ** early Layer-0 token-embedding prefetch before MTP drafting, energy+multiplicity LFU & row-decay prefetch, tighter prefetch gating (`KV=4, MIN_W=0.12, RANK_CAP=4, COACT=0`, cutting wasted NVMe prefetches by **−47%**), and BF16 RDMA wire combine (`DS41_MOE_AR_B16=1`) across all expert-cache paths.
- **First-deploy hot-list seed & TP2/TP3 profile separation**: ships a 60 KiB read-only pre-warm seed (`engine-rs/serve/seed/hot_experts_1017.bin`) auto-copied on first TP2 startup when missing (starting at ~96% cache hit rate immediately), suppresses hot-list writes automatically in `ds41-golden` (`DS41_EXPERT_HOT_SAVE=0`), adds per-offset `DS41_CHAIN2_CONF_BIAS=1.0,1.0,0.0` + sampled `DS41_SPEC_CALIB=0.90,0.05`, and provides standalone `engine-rs/serve/ds41-tp3.env.example` & `ds41-tp2.env.example`.

| DeepSeek-V4.1-Flash (**v0.3.26**, warm, `GLOBAL_LOOKUP=0`, greedy, thinking off) | TP3 (3× DGX Spark) | TP2 (2× DGX Spark, S2 NVMe Cache + 1M KV) |
| --- | ---: | ---: |
| Served HTTP decode `prose c1` (see [docs/benchmarks.md](docs/benchmarks.md#v0326-benchmark-conditions--results)) | **max 82.1 (72–82.1) tok/s** | **45.6–50.7 tok/s** (+8% to +21% vs v0.3.23) |
| Served HTTP decode `prose c2 / c4` | **109.3–119.9 / 138.4–138.9 tok/s** | **67.4–69.1 tok/s** (`c2`) |
| Served HTTP decode `structured c1 / c2 / c4` | **143.9–144.9 / 196.8–199.9 / 240.3–245.0 tok/s** | **90.2–91.8 / 135.7–137.6 tok/s** (`c1 / c2`) |
| Served HTTP decode `code c1 / c2 / c4` | **114.0–116.0 / 144.4–148.5 / 179.4 tok/s** | **66.8–69.6 / 88.2–96.7 tok/s** (`c1 / c2`) |
| Prefill (`32K` served / offline; `131K` TP3) | **7,157 / 7,435 tok/s** (32K) · **6,692 / 7,199** (131K) | **4,370 / 4,615 tok/s** (32K) |

### Qwen4-35B-A3B on v0.3.17–v0.3.26 (updated for official 1207 MTP weights & v0.3.24 optimizations)

> **Recommended weights for Qwen4-35B-A3B**: **`E6AH-X6` (6-bit trunk / 6-bit routed experts)** — quantized directly from the original **FP16/BF16** weights (not from FP8). Compared with the official FP8 checkpoint, `E6AH-X6` achieves **smaller quantization loss against the original BF16 reference** (`held-out KL 0.0215–0.0249` vs FP8 `0.0262–0.0277`), **faster decode & prefill** (`prose c1/c4 96.9 / 193.1 tok/s`, `structured 138.5 / 257.4`, `code 126.5 / 225.5`, `4K/16K/64K` served prefill `3,389 / 3,211 / 3,139 tok/s`, offline 12K `3,839 tok/s`), and **−10 GiB lower RAM** (`74.4 GiB`, or **`55.3 GiB`** with NVMe Engram/PLE), while supporting both **NVMe Engram/PLE streaming (`QWEN4_PLE_NVME=1`)** and **NVMe Prefix Cache (`QWEN_PCACHE=1`, 19K-token restore TTFT `7.5 s → 0.22 s`)**.

**Qwen4-35B-A3B** on one DGX Spark runs either the official FP8 checkpoint or the quantized EXL3 recipes **`E6AH-X6`** (**recommended**: 6-bit trunk + 6-bit routed experts) and **`E4AH-X6`** (4-bit trunk + 6-bit routed experts), assembled from the official checkpoint plus overlay files on Hugging Face. On 2026-12-07 Qwen updated the
official MTP weights (`Qwen/Qwen4-35B-A3B-FP8` rev `96ea0a85`, shards 31–33; main weights unchanged); existing EXL3
overlays skip MTP and inherit the speedup automatically once the official FP8 base is updated. Same binary, one DGX
Spark (full tables, pre-1207 baseline, method and costs: [docs/qwen4.md](docs/qwen4.md)):

| | official FP8 (default) | `E6AH-X6` | `E4AH-X6` |
| --- | ---: | ---: | ---: |
| Served tok/s, 1 stream (1207 MTP): prose / structured / code / greedy | **60.3 / 98.6 / 85.7 / 69.2** | **95.7 / 134.3 / 119.1 / 96.9** | **103.9 / 152.0 / 127.6 / 109.5** |
| Served tok/s, 4 streams (1207 MTP): prose / structured / code / greedy | **129.4 / 190.4 / 163.3 / 142.7** | **176.5 / 248.9 / 197.3 / 193.1** | **187.4 / 266.4 / 224.5 / 196.5** |
| Served tok/s, 1 stream (earlier 12-04 MTP) | 54.8 / 68.4 / 61.3 / 58.9 | 78.8 / 97.4 / 87.4 / 86.1 | 91.3 / 106.8 / 97.6 / 99.1 |
| Prefill tok/s at 4K / 16K / 64K (`v0.3.24`) | **3280 / 3269 / 3078** | **3389 / 3211 / 3139** | 2994 / 3050 / 2892 |
| Resident memory (1M-token KV, vision on) | 84.2 GiB | 74.4 GiB | 73.9 GiB |
| Perplexity wikitext-2 / Chinese Wikipedia (original BF16: 6.5667 / 12.9297) | 6.5655 / 12.968 | 6.5702 / 12.986 | 6.6077 / 13.077 |
| Held-out KL vs original BF16 | 0.0277 | 0.0249 | 0.0526 |
| Pooled task difference vs FP8, generation tasks with thinking off (95% CI) | — | −0.87 pp [−1.50, −0.25] | −0.83 pp [−1.55, −0.11] |

1207 MTP served tok/s: `decode_bench.py`, 256 tokens, sampled at T = 1.0 (thinking on) plus greedy prose (T = 0.0);
earlier 12-04 numbers were sampled at T = 0.7 with thinking on. Setting `QWEN4_PLE_NVME=1` keeps the
20.48 GB FP8 n-gram table on NVMe via `O_DIRECT` (bitwise identical outputs, −19.1 GiB resident, −2.3 s start, no
prefill regression, −1.4–3.1% decode on official FP8). Because 128 GB unified memory fits the official FP8 weights, the
default path puts fidelity first (bitwise-exact L0 optimizations on by default, rounding-order L1 tweaks opt-in with KL,
and lossy recipes opt-in with published costs; see [Quality stance](docs/qwen4.md#6-quality-stance)).

### Qwen4-35B-A3B Lossless Prefill & Decode Optimization on v0.3.24 (2026-12-10)

`v0.3.24` brings **mathematically lossless** prefill and decode acceleration to **Qwen4-35B-A3B** (official FP8 default and `E6AH-X6` / `E4AH-X6` recipes) on a single DGX Spark — verified on the 54,566-row held-out set against the original BF16 reference (`KL(B16 || FP8)` improves from `0.02796 -> 0.02616` prefill and `0.02793 -> 0.02668` decode, top-1 `95.59%`, `e2e.py` 27/27, `vision_e2e.py` 19/19):

- **Prefill acceleration**: `QWEN_BF16_TERMS` defaults to `1,hc=2` (`=2` fallback) with `cuBLASLt` `BF16×BF16→FP32` wired into `bf16_gemm_planes` (`QWEN4_BF16_LT=0` fallback); `QWEN4_FP8_MOE_NOTOT=1` and `QWEN4_QSA_DB32=1` enabled by default (`=0` fallbacks); fused `down_a16_v2_kernel<true>` + `init_out_gate_kernel` (`REG: 128, STACK: 0`, 2 CTAs/SM, eliminating 32.2 GB `w.y` round-trip, `QWEN4_FP8_MOE_COMBINE=0` fallback).
- **Decode zero-spill & occupancy**: removed dead `deep` path in `gemv_multi_kernel` (`REG: 255 STACK: 208 -> REG: 122 STACK: 0`), trimmed `hc_down`/`hc_upmix` (`REG: 110/104 STACK: 0`), 16B-aligned `x -> xf16` pre-conversion in `head_prep_kernel` + `PF=2` `head_fp8_kernel` (`REG: 110 STACK: 0`), single-pass streaming `up_kernel_s`/`down_kernel_s` for `R <= 8` (`REG: 90/86 STACK: 0`, `QWEN4_B128_STREAM=0` fallback), and 1-term BF16 decode activations matching the official BF16 model (`QWEN4_DEC_X1=1`, `=0` fallback).

Warm-state fastest results (single DGX Spark, live HTTP served, greedy thinking off for decode; unique prompts for prefill):

| Qwen4-35B-A3B (`v0.3.23` → **v0.3.24**) | `v0.3.23` | **v0.3.24** | Change |
| --- | ---: | ---: | ---: |
| Official FP8 served HTTP decode `prose` (`c1 / c4`) | 69.2 / 143.0 tok/s | **75.2 / 152.0 tok/s** | **+8.7% / +6.3%** |
| Official FP8 served HTTP decode `structured` (`c1 / c4`) | 99.3 / 194.8 tok/s | **103.3 / 201.2 tok/s** | **+4.0% / +3.3%** |
| Official FP8 served HTTP decode `code` (`c1 / c4`) | 90.4 / 169.1 tok/s | **94.2 / 173.3 tok/s** | **+4.2% / +2.5%** |
| Official FP8 served HTTP prefill (`4K / 16K / 64K`) | 2,730 / 2,687 / 2,647 tok/s | **3,280 / 3,269 / 3,078 tok/s** | **+20.2% / +21.7% / +16.3%** |
| Official FP8 offline 12K prefill | 3,061 tok/s (4.01 s) | **3,710 tok/s (3.31 s)** | **+21.2%** |
| `E6AH-X6` served HTTP prefill (`4K / 16K / 64K`) | 2,936 / 2,839 / 2,755 tok/s | **3,389 / 3,211 / 3,139 tok/s** | **+15.4% / +13.1% / +13.9%** |
| `E6AH-X6` offline 12K prefill | 3,232 tok/s (3.80 s) | **3,839 tok/s (3.20 s)** | **+18.8%** |

### DeepSeek-V4.1-Flash Lossless Decode Optimization on v0.3.23 (2026-12-10)

`v0.3.23` focuses on **mathematically lossless** decode acceleration shared across **TP3 (3× DGX Spark)** and **TP2 (2× DGX Spark)** on official MXFP4/FP8 weights (zero KL degradation, `decode top1 = 100%`, `DS41_VERIFY_HEAD_CHECK=1` zero mismatches):

- **Fused zero-spill (`STACK: 0`) decode kernels**: 4-warp `route_small_kernel`, fused `swiglu_quant_fp8_kernel`, `embed_slice_b16_kernel`, 1-CTA/row strided `rms_norm_q8_1row_kernel` (`DS41_DECODE_NORM_Q8=1`), `f32_to_act_quant_fp8_kernel`, generic `rmsn_rope_act_quant_row_kernel` (`head_dim <= 1024`, hitting DS41 `head_dim=512`), and single-launch `mtp_seed_kv_commit_kernel`.
- **MoE & RDMA**: `__ldcs` streaming loads for routed experts & FP8 GEMV, `up_mx<1, 8>` trimmed to `REG: 120/128, STACK: 0` (2 CTAs/SM), fused `combine_kernel_b16` + BF16 RDMA all-reduce (`DS41_MOE_AR_B16=1`, halving wire bytes), and high-priority side stream for shared-MLP overlap (`DS41_SIDE_PRIO=1`).
- **Verify head & MTP graph**: pre-convert `x -> x_f16` once in `fp8_head_prep_kernel` + `PF=2` `fp8_head_coarse_mma` (`4 CTAs/SM`, zero mismatches vs exact C12), fused `hc_mixes_jobs` + `hc_post_pre` inside `mtp_body_graph`, calibrated `DS41_SPEC_COST=25.0,0.5,3.5`, and lossless serve defaults (`DS41_BATCH_INVARIANT=0`, `DS41_SPEC_TREE=0`).

Warm-state fastest results (`DS41_GLOBAL_LOOKUP=0`, greedy, thinking off, unique prompts for prefill):

| DeepSeek-V4.1-Flash (`v0.3.22` → **v0.3.23**) | `v0.3.22` | **v0.3.23** | Change |
| --- | ---: | ---: | ---: |
| TP3 served HTTP decode `c1` prose (`256 / 400 tok`) | 71.1 / 69.6 tok/s | **78.1 / 79.4 tok/s** | **+9.8% / +14.1%** |
| TP3 served HTTP short-prompt TTFT (`prose c1`) | ~229 ms | **167 ms** | **−27.1%** |
| TP3 served HTTP decode `c1` (`structured / code / qa`) | 140.0 / 111.2 / ~53 | **144.9 / 116.0 / 58.5 tok/s** | **+3.5% / +4.3% / +10%** |
| TP3 served HTTP decode (`c1 / c2 / c3 / c4`, prose) | 71.1 / 108.4 / 122.7 / 139.6 | **78.1 / 101.5 / 120.2 / 135.2 tok/s** | `c1 +9.8%` |
| TP3 served HTTP decode (`c1 / c2 / c3 / c4`, structured) | 140.0 / 197.0 / 228.6 / 262.8 | **144.9 / 199.9 / 209.7 / 245.0 tok/s** | `code`: 116.0 / 148.5 / 161.8 / 179.6 |
| TP3 served HTTP prefill (`32K / 131K`, wall-clock) | 6,604 / 6,594 tok/s | **7,157 / 6,692 tok/s** | **+8.4% / +1.5%** |
| TP3 offline prefill (`32K / 131K`, real text) | 7,252 / 6,888 tok/s | **7,435 / 7,199 tok/s** | **+2.5% / +4.5%** |
| TP3 offline decode (`B=1` / `B=4`) | 39.3–40.1 / 100.2 tok/s | **40.8 / 100.9 tok/s** | `24.51 / 39.62 ms` |
| TP2 served HTTP decode `c1 / c2` (`prose`) | 43.0 / 56.0 tok/s | **42.8 / 66.8 tok/s** | **`c2 +19.3%`** |
| TP2 served HTTP decode `c1 / c2` (`structured / code`) | `c1` 81.8 / 63.5 | **`c1` 84.5 / 61.9 · `c2` 133.0 / 88.4 tok/s** | `c1 struct +3.3%` |
| TP2 served HTTP prefill (`16K / 32K`, wall-clock) | 2,621 / 3,523 tok/s | **2,970 / 4,370 tok/s** | **+13.3% / +24.0%** |
| TP2 offline 32K prefill / 32K decode step | 4,548 / 18.8 tok/s | **4,615 / 23.1 tok/s** | **+1.5% / +22.9%** |

### DeepSeek-V4.1-Flash Unified TP3 + TP2 Prefill & Decode on v0.3.22 (2026-12-10)

`v0.3.22` brings unified prefill and decode optimizations shared across **TP3 (3× DGX Spark)** and **TP2 (2× DGX Spark)** — native BF16×BF16→FP32 Tensor Core GEMM for the MoE router & KV compressor (`DS41_BF16_TC_GEMM=1`), double-buffered zero-spill single-pass online FlashAttention (`DS41_ATTN_ONLINE=1`) with fused inverse-RoPE + `act_quant32`, 16K grouped sequence-parallel prefill with lazy `reduce-scatter` / front-attention overlap (`DS41_CED_GROUP=4`, `DS41_SP_FRONT_PIPE=1`, `DS41_SP_WOA_EXCH`), `fp8_gemm_mx4`, hardware `mma_mx_bid`, warp-shuffle small-batch MoE grouping (`DS41_GROUP_SMALL=1`), and TP2 early NVMe split-prefetch overlap — with **zero precision loss** and exact L0 bit-identical fallback (`DS41_ATTN_ONLINE=0 DS41_BF16_TC_GEMM=0`):

| DeepSeek-V4.1-Flash (v0.3.21 → **v0.3.22**) | Baseline (`v0.3.21`) | **v0.3.22** | Gain |
| --- | ---: | ---: | ---: |
| TP3 offline 32K prefill (real text, ABBA) | 5,880 tok/s (`5,573 ms`) | **7,252 tok/s** (`4,519 ms`) | **+23.3%** |
| TP3 offline 131K prefill | 5,626 tok/s (`23,299 ms`) | **6,888 tok/s** (`19,030 ms`) | **+22.4%** |
| TP3 served HTTP 32K / 131K prefill (wall-clock, 1M KV + pcache) | ~5,600 / 5,616 tok/s | **6,604 / 6,594 tok/s** | **+17.4–17.9%** |
| TP3 batched decode `B=4` (offline) | 95.8 tok/s (`41.78 ms/step`) | **100.2 tok/s** (`39.94 ms/step`) | **+4.6%** |
| TP3 served HTTP decode (`c1 / c2 / c3 / c4`, `GLOBAL_LOOKUP=0`, prose) | 67.4 / 92.8 / 109.3 / 124.7 (v0.3.15) | **71.1 / 108.4 / 122.7 / 139.6 tok/s** | **+5.5% to +16.8%** |
| TP3 served HTTP decode (`c1 / c2 / c3 / c4`, `GLOBAL_LOOKUP=0`, structured) | 126.6 / 181.9 / 194.8 / 226.0 (v0.3.15) | **140.0 / 197.0 / 228.6 / 262.8 tok/s** | `code`: 111.2 / 144.3 / 167.3 / 185.8 |
| TP2 offline 32K prefill (`ExpertCache S2 + SPLIT`) | 3,571–3,651 tok/s | **4,486–4,548 tok/s** | **+24–27%** |
| TP2 served HTTP prefill (`4K / 8K / 16K / 32K`, wall-clock) | 1,146 / 1,880 / 2,476 / — (v0.3.20) | **1,449 / 2,343 / 2,621 / 3,523 tok/s** | **+25–26% (4K–8K)** |
| TP2 served HTTP decode `c1` / `c2` (prose / structured / code) | `c1` 42.7/84.1/61.7 · `c2` 61.6/142.7/79.4 | **`c1` 43.0/81.8/63.5 · `c2` 56.0/166.6/95.5 tok/s** | **+16.7% struct / +20.3% code `c2`** |

### DeepSeek-V4.1-Flash TP2 (2× DGX Spark) on v0.3.20 (2026-12-09)

The same single `spark-engine` binary now serves **DeepSeek-V4.1-Flash** on either **three DGX Sparks (TP3, default)** or **two DGX Sparks (TP2)** via `DS41_WORLD=2` / `start.sh ds41-tp2` ([docs/ds41.md](docs/ds41.md#9-two-spark-tp2-mode-cold-expert-nvme-s2-cache)). TP3 stays 100% unchanged and zero-regression (`137.7 / 262.9 / 200.2 tok/s` c4, 9/9 `serve_test` + Vision PASS).

In TP2 mode, the 32-head sparse attention kernel automatically splits into two 16-head SMEM passes (`H > 24`), a lossless 2-bit `S2` GPU expert cache (`DS41_EXPERT_CACHE_S2=1`) keeps **~66.8% of routed experts** (`~10,260 / 15,360` slots, **~97.5% hit rate**) hot in unified memory while preserving the full **1,048,576-token (1M) in-RAM KV pool**, Vision encoder, and DSpark speculative decoding, and cold misses stream over 16-thread 1 MiB `O_DIRECT` `pread` workers with Split-MoE prefill (`DS41_EXPERT_SPLIT_PREFILL=1`) and multi-row Split-MoE verify (`DS41_EXPERT_SPLIT_VERIFY=1`):

| TP2 (2× DGX Spark, 1M KV + Vision + DSpark, v0.3.20) | Prose | Structured | Code |
| --- | ---: | ---: | ---: |
| 1 stream (`c1`, `pread-pool` default, TTFT 442 / 482 / 880 ms) | **42.7 tok/s** | **84.1 tok/s** | **61.7 tok/s** |
| 2 streams (`c2`, aggregate) | **61.6 tok/s** | **142.7 tok/s** | **79.4 tok/s** |
| 1 stream (`DS41_EXPERT_IO_URING=1` opt-in) | **43.0 tok/s** | **85.4 tok/s** | **63.1 tok/s** |
| Prefill (`4K / 8K / 16K`, `pread-pool` default) | **1,146 tok/s** (4K) | **1,880 tok/s** (8K) | **2,476 tok/s** (16K) |

### DeepSeek-V4.1-Flash on v0.3.19 (2026-12-08)

Strict ABBA (`A1 → B1 → B2 → A2`, warm Engram page cache, `DS41_BATCH_INVARIANT=1`, greedy, thinking off, `DS41_GLOBAL_LOOKUP=0` for clean cold-prompt measurement) on three DGX Sparks (TP3) comparing v0.3.18 → **v0.3.19** (256 tokens per stream, 100% bitwise-identical outputs across `T = 0`, `T = 1.0`, `c4`, and 3K/18K long contexts):

| Decode, aggregate tok/s (v0.3.18 → **v0.3.19**) | Prose | Structured | Code |
| --- | --- | --- | --- |
| 1 stream (`DS41_GLOBAL_LOOKUP=0`) | 70.3 → **72.3** (+2.9%) | 127.1 → **144.2** (+13.4%) | 111.3 → **117.5** (+5.6%) |
| 4 streams (`DS41_GLOBAL_LOOKUP=0`) | 130.6 → **137.6** (+5.3%) | 251.3 → **262.1** (+4.3%) | 187.6 → **198.8** (+6.0%) |
| 1 stream (default `DS41_GLOBAL_LOOKUP=1`) | 71.1 → **72.1** (+1.4%) | 129.2 → **144.5** (+11.8%) | 111.6 → **119.4** (+7.0%) |
| 4 streams (default `DS41_GLOBAL_LOOKUP=1`) | 132.4 → **135.7** (+2.5%) | 255.2 → **265.3** (+4.0%) | 191.9 → **212.4** (+10.7%) |

New defaults in v0.3.19 (all L0/L2, main-model outputs 100% bit-exact): short-context indexer bypass (`DS41_INDEX_BYPASS=1`), certified Per-row FP8 Tensor Core verify head with cross-rank `global_lb` (`DS41_VERIFY_HEAD_COARSE=1`, 221 MB vs. 331 MB C12, `m=1..32` ~1.08 ms), `MidGraph` for `<= 11` rows (`DS41_MID_GRAPH=1`, `DS41_MID_GRAPH_MAX=11`) + stacked `mtp_seed` `wkv` (`DS41_MTP_WKV_STACK=1`), and adaptive 2-block DSpark chaining on confident `c1` spans (`DS41_DSPARK_CHAIN2=1`, `MIN_P=0.88`, `MAX_D=8`, causal prefix mask).

### DeepSeek-V4.1-Flash on v0.3.16 (2026-11-28)

Release measurement of v0.3.16 on three DGX Sparks (TP3, default GPU clocks, `DS41_BATCH_INVARIANT=1`, greedy, thinking
off, `DS41_GLOBAL_LOOKUP=0` for clean cold-prompt measurement) compared against v0.3.15
(`bench/ds41_decode_bench.py --types prose,structured,code --conc 1,2,4`, 256 tokens per stream, median of 3):

| Decode, aggregate tok/s (v0.3.15 → **v0.3.16**) | Prose | Structured | Code |
| --- | --- | --- | --- |
| 1 stream | 69.7 → **70.9** (+1.7%) | 127.6 → **128.5** (+0.7%) | 112.1 → **111.7** (−0.4%) |
| 2 streams | 95.8 → **95.4** (−0.4%) | 188.2 → **189.2** (+0.5%) | 149.7 → **161.2** (+7.7%) |
| 4 streams | 128.3 → **132.3** (+3.1%) | 247.8 → **250.5** (+1.1%) | 184.1 → **194.3** (+5.5%) |

New defaults in v0.3.16 (100% L0 bit-exact main-model outputs across all 22/22 greedy checks): native `sm_121a` MXFP4
DSpark draft head (`DS41_DRAFT_HEAD_FP4=1`, 117.3 MB vs. 220.9 MB FP8, 1.88× faster draft head, −103.6 MB/rank VRAM),
6× lighter block-split BF16 All-Gather for Engram (`DS41_ENGRAM_AG=1`) plus async Engram host gather for tree and
17–32-row batched verification, batched multi-stream `mtp_seed` (`DS41_MTP_SEED_BATCH=1`), recalibrated speculation
cost/confidence defaults (`DS41_SPEC_COST=21,0.5,2.2`, `DS41_SPEC_CALIB=1.165,0.085;1,0`), and a deterministic 64K-token
cross-request lookup ring (`DS41_GLOBAL_LOOKUP=1`).

> **Limitations of `DS41_GLOBAL_LOOKUP=1` (on by default for single-user / small-team Spark clusters)**: outputs remain
> 100% L0 bit-exact (main model verifies every draft), so content never leaks across requests. However, (1) in
> multi-tenant serving, cross-request n-gram hits create a timing side-channel — set `DS41_GLOBAL_LOOKUP=0` for
> multi-tenant isolation; (2) when running repeated-prompt cold benchmarks, set `DS41_GLOBAL_LOOKUP=0` so cross-run
> memorization does not inflate numbers (all release benchmark tables above use `DS41_GLOBAL_LOOKUP=0`).

Details: [docs/release-notes.md](docs/release-notes.md), [docs/ds41.md](docs/ds41.md#5-settings).

### DeepSeek-V4.1-Flash on v0.3.15 (2026-11-28)

Release measurement of v0.3.15 on three DGX Sparks (TP3, default GPU clocks, `DS41_BATCH_INVARIANT=1`, greedy, thinking
off) compared against the v0.3.13 / v0.3.14 baseline (`bench/ds41_decode_bench.py --types prose,structured,code --conc 1,2,4`,
256 tokens per stream, median of 3 vs. v0.3.14 median of 6):

| Decode, aggregate tok/s (v0.3.14 → **v0.3.15**) | Prose | Structured | Code |
| --- | --- | --- | --- |
| 1 stream | 69.3 → **69.7** (+0.6%) | 127.1 → **127.6** (+0.4%) | 112.5 → **112.1** (−0.4%) |
| 2 streams | 95.9 → **95.8** (−0.1%) | 188.1 → **188.2** (+0.1%) | 147.2 → **149.7** (+1.7%) |
| 4 streams | 128.3 → **128.3** (0.0%) | 242.9 → **247.8** (+2.0%) | 184.1 → **184.1** (0.0%) |

On single-stream context-reuse workloads (greedy, same cluster, v0.3.14 → **v0.3.15**): Python code refactoring
93.9 → **110.1 tok/s** (+17.3%), repeated structured JSON 105.6 → **122.5 tok/s** (+16.0%), verbatim code/doc RAG copy
100.6 → **127.3 tok/s** (+26.5%). All five optimizations (fused Markov sampling, single-graph MTP body, 32-row
single-read `wo_a`, prompt-lookup draft extension, and DSpark confidence tree verification) are L0 bit-exact and on by
default. Details: [docs/release-notes.md](docs/release-notes.md), [docs/ds41.md](docs/ds41.md#5-settings).

### DeepSeek-V4.1-Flash on v0.3.13 (2026-11-11)

Release measurement of v0.3.13 on 2026-11-11: three DGX Sparks (TP3, the [test system](#test-system-and-gpu-clock) below,
default GPU clocks), DeepSeek-V4.1-Flash-1017, default settings plus the optional conditional clamp (`DS41_ABLATE_CLAMP`)
as in the other DeepSeek measurements of this README, greedy, thinking off. The same build with `DS41_BATCH_INVARIANT`
off and on (on is the default from v0.3.13: with several streams every request gets exactly its single-stream output).
Decode: `bench/ds41_decode_bench.py --types prose,structured,code --conc 1,2,4` (256 tokens per stream, 32-token warm-up,
streamed; aggregate = all streams' tokens over the window from the first token of the earliest stream to the last token
of the latest); four service starts in the order off, on, on, off, 3 runs each, **median of n = 6 per cell** — a
different script, prompt set and sample count from the median-of-5 table above, so compare like with like.

| Decode, aggregate tok/s (off / **on**) | Prose | Structured | Code |
| --- | --- | --- | --- |
| 1 stream | 69.3 / **69.3** | 126.3 / **127.1** | 111.6 / **112.5** |
| 2 streams | 99.0 / **95.9** | 179.8 / **188.1** | 148.4 / **147.2** |
| 4 streams | 126.2 / **128.3** | 220.6 / **242.9** | 169.1 / **184.1** |

Beyond the run-to-run spread (up to about 4% between the two "off" starts): with the switch on, 4 streams structured
+10.1% and code +8.9%, 2 streams structured +4.6%, 2 streams prose −3.1%; the other cells are within it. Prefill
(`bench/ds41_prefill_bench.py 5 8k,32k`, streamed, rate = prompt tokens / TTFT, each sample a unique prefix, median of 5,
warm, starts alternated) is the same with the switch on or off and as v0.3.12: 8K 5,404–5,477 tok/s, 32K 5,519–5,603
tok/s. `DS41_BATCH_INVARIANT=0` in `spark.env` turns the switch off. Details: [docs/release-notes.md](docs/release-notes.md),
[docs/ds41.md](docs/ds41.md#5-settings).

v0.3.12 (2026-11-10, same setup, one run per cell with `--max-tokens 400`, so not directly comparable): decode 1 / 2 / 4
streams prose 69.3 / 97.7 / 129.4, structured 127.1 / 180.0 / 219.4, code 112.3 / 150.4 / 176.5 tok/s; prefill 8K cold
5,400 / warm 5,432, 32K cold 5,677 / warm 5,505 tok/s.

### Quantization & runtime precision

| Component | GLM-5.3-Flash | DeepSeek-V4.1-Flash | Qwen3.8-Flash-Next |
| --- | --- | --- | --- |
| Routed experts (weights) | EXL3 **4 bpw**, mcg codebook | official **MXFP4** (E2M1 + E8M0 / 32) | EXL3 **4.05 bpw** (head 6, MTP 4), mul1 codebook; experts and dense layers at K = 2..6 also load, experts also at K = 2.5 (self-calibrated revisions) |
| Dense weights — prefill | source precision (FP16), cuBLAS | official FP8 (32×32 block scales) / BF16, block-scaled tensor-core MMA | source precision |
| Dense weights — decode | **Q8** (int8 + FP32 scale / 128, ~0.67% RMS; lossless 12-bit C12 optional) | official FP8 / BF16, block-scaled GEMV | FP16 (int8 copies optional) |
| Attention compute | MLA/DSA in FP32/TF32; DSA indexer sparse | sparse attention, FP32 accumulate; FP4 indexer, official KV formats | QSA FP32 accumulate; learned sparse selection |
| **KV cache** | **FP8** (e4m3) | official: FP8 window, FP4 compressed global KV | **FP8** (e4m3) |
| Output head | FP16 | BF16 (FP8 copy for drafting only) | 6 bpw |

Precision classes used throughout: **L0** bitwise-identical, **L1** rounding-level (not worse than FP32 ref), **L2**
drafter-only, **L3** lossy by design. The lossy choices (L3) are the FP8 KV cache and GLM's Q8 dense-decode weights;
both are measured equivalent to the reference. Routed experts keep the checkpoint's EXL3 quantization. DeepSeek runs the
official checkpoint's own formats: prefill KL against the official reference 0.0236 vs. a noise floor of 0.0224.

### Context length & concurrency

| | GLM-5.3-Flash | DeepSeek-V4.1-Flash | Qwen3.8-Flash-Next |
| --- | --- | --- | --- |
| Max context (KV budget) | **1,048,576 tokens** | **1,048,576 tokens** | **1,048,576 tokens** |
| KV-cache memory at that budget | ~7.05 GiB / node (11 MLA layers, 7,216 B/token) | ~3.3 GiB / node (1.1 M-token pool) | ~14.0 GiB (12 sparse-attn + MTP, 14,364 B/token) |
| Concurrent sequences (default) | 4 | 4 | 8 |
| Batched speculative verify | yes (sequences share one forward) | yes (up to 4 sequences, then plain batched decode) | yes (up to 8) |
| Prefix reuse | in-memory stores + NVMe persistent cache (`GLM53_PCACHE`) | in-memory stores + NVMe cache (`DS41_PCACHE`, checkpoints every 512 tokens) | multi-turn prompt checkpoints + NVMe cache (`QWEN_PCACHE`) |
| Long context > 262K | — | — | YaRN scaling |

GLM and Qwen are hybrid: most layers are linear/gated attention whose state is fixed-size (does not grow with context),
so a 1M-token window costs only 7–14 GiB of KV. DeepSeek compresses its global KV (one shared KV head, FP4) and keeps
only a 128-token window per layer in FP8. The rest of GB10's 128 GB unified memory holds the weights.

## What this project is

- **Written for GB10 specifically.** Kernels target sm_121's shared-memory and occupancy limits; decode weights are
  tiled so each warp load is one contiguous 512 B (near the ~230–250 GB/s streaming ceiling); CUDA graphs capture every
  decode shape; memory is sized against `MemAvailable` on the shared CPU/GPU address space.
- **Two- and three-node tensor parallelism over RoCE** with the engine's own RDMA all-reduce (fixed summation order,
  bitwise identical to NCCL on two nodes, 12–50 µs), fused into the hyper-connection update that consumes it; on three
  nodes an N-way RDMA all-reduce / reduce-scatter / all-gather over a direct-cabled mesh, links paired by subnet.
- **One code base, one binary, configuration per model**: PDL launches, top-k selection, mHC, the KV pool (CUDA VMM,
  grows in place), the multimodal canvas and the NVMe prefix-cache core are shared by all three models.
- **Deterministic, graph-captured speculative decoding** with exact greedy semantics: KDA state-correction replay, MLA
  shared base states, DSA per-row selection, confidence-truncated draft trees, and prompt-lookup ("copy") drafts.
- **Self-contained MoE**: one templated EXL3 MoE kernel shared by both models (fused persistent decode; grouped
  tensor-core GEMM prefill); no external MoE library.
- **Full multimodal and long-context serving**: image/video through the model's own vision tower, 1M-token KV pool in
  16K granules with LRU, grow-in-place KV ranges, and a persistent NVMe prefix cache.
- **One OpenAI-compatible binary** for both models, with Prometheus metrics and a memory guard for GB10's unified memory.

## Features

**Both models**
- OpenAI-compatible HTTP API: `/v1/chat/completions` (streaming, usage, stop strings, tool calls, reasoning content
  split from the answer), `/v1/completions`, `/v1/models`, `/tokenize`, `/detokenize`, `/health`, and Prometheus
  `/metrics` with vLLM-compatible metric names.
- Concurrent sequences with batched speculative verification (several sequences share one forward), CUDA graphs for
  every decode shape, KV cache in FP8 with a pool sized from free memory.
- Image and video input (OpenAI `image_url`, `video_url`, data URLs, base64, HTTP(S)), encoded by the model's own
  vision tower inside the engine.
- Long context: 1M-token KV budget; prefix reuse across requests.
- Built for GB10's unified memory: weights, KV and scratch are sized against `MemAvailable`, and the launch scripts
  include a memory guard.

**GLM-5.3-Flash (two or three nodes)**
- Tensor parallelism over two DGX Sparks: NCCL over RoCE plus the engine's own RDMA all-reduce for small messages
  (fixed summation order, bitwise identical to NCCL, 12–50 µs per call). Three nodes (`start.sh glm3`): KDA 22/21/21
  heads, routed experts 6/5/5 Hadamard blocks each, sequence-parallel prefill, N-way RDMA (see docs/deploy.md for its
  validation status with the public checkpoint).
- EXL3 4 bpw routed experts (288 per rank) through the engine's MoE kernels: one fused persistent kernel for decode
  (gate/up, SwiGLU, down) and grouped tensor-core GEMMs for prefill, with programmatic dependent launches.
- Dense decode weights as Q8 (int8 + FP32 scale per 128, tiled for 512-byte loads); a lossless 12-bit coding (C12) is
  available; prefill runs dense weights at source precision.
- DFlash2 drafter with tree/chain verification, KDA (linear attention) state correction replay, MLA shared base states,
  DSA sparse-attention selection and confidence-based truncation; copy (prompt-lookup) drafts.
- Persistent prefix cache on NVMe (`GLM53_PCACHE`); fork checkpoints where a prompt branches off a cached sequence.
- Optional abliteration, off by default ([docs/abliteration.md](docs/abliteration.md)): o_proj transplant (`GLM53_ABLIT`), direction ablation (`SPARK_ABLATE`) and conditional clamp (`SPARK_ABLATE_CLAMP`, also for DeepSeek).

**DeepSeek-V4.1-Flash (three nodes)** — recipe: [docs/ds41.md](docs/ds41.md)
- The official checkpoint unchanged (MXFP4 experts, FP8 block-scaled weights), split over three DGX Sparks: attention
  by head groups, experts and the shared expert by the intermediate dimension (exactly balanced), vocabulary by rows.
- Native block-scaled tensor-core MMA (sm_121a) for the MXFP4 MoE and FP8 GEMMs; multi-row GEMVs whose cost barely grows
  with the rows, so batched decode and speculative verification are nearly free.
- CED prefill (decoder runs only the last window), prefill communication overlapped with compute; Engram rows read
  from NVMe with O_DIRECT, prefetched one chunk ahead.
- DSpark speculative decoding with per-sequence draft counts from a cost model; NVMe prefix cache with checkpoints
  every 512 tokens; image input; the official prompt encoding, tool calls and thinking budgets.

**Qwen3.8-Flash-Next (one node)**
- The full hybrid architecture: gated DeltaNet linear attention, sparse attention with an indexer, a 512-expert top-10
  MoE, 4-stream hyper-connections and per-layer n-gram embeddings (memory-mapped from NVMe).
- All EXL3 products (mul1 codebook) on the engine's own kernels; no exllamav3 runtime.
- Native MTP drafts with a 4-bit sub-vocabulary draft head and prompt-lookup drafts, verified in batches of up to 8
  sequences.
- 1M context (YaRN above 262,144 tokens) with a granular KV pool; multi-turn prompt checkpoints at the last message
  boundary (follow-up TTFT about 0.3 s on a 16K conversation); `max_tokens` reserved on demand instead of up front.
- Reasoning effort levels (`reasoning_effort`: none / low / medium / high).

**Qwen4-35B-A3B (one node)** — recipe: [docs/qwen4.md](docs/qwen4.md)
- The official FP8 checkpoint as published (FP8 128×128 block-scaled routed experts, BF16 trunk), on the shared Qwen
  kernels templated over the model dimensions: layer-major prefill with BF16 / FP8 grouped GEMMs, lossless C12 grouped
  GEMV decode with CUDA graphs for 1–64 rows, an FP8 coarse output head with exact rescoring and a certificate.
- Optional lossy recipes: EXL3 trunk overlays (6 or 4 bit, fused hyper-connection kernels) and 6-bit EXL3 routed
  experts through the shared EXL3 MoE kernel; formats are recognized per tensor.
- Full sampling (penalties, top_k, top_p, min_p) executed in the engine, MTP speculation with a Qwen4 draft
  sub-vocabulary, the official vision tower with fp32-accurate tensor-core attention, f16 KV cache, official
  `encoding_qwen4.py` prompt encoding, thinking effort xhigh / high / low / off, tool calls, a start-up self-check.

## Quick start (release binary)

Requirements: DGX Spark (GB10) with DGX OS / Ubuntu 24.04, NVIDIA driver with CUDA 13 support, Python 3.12.
GLM-5.3-Flash needs two (or three) DGX Sparks connected by their ConnectX-7 ports, DeepSeek-V4.1-Flash three. Full
instructions: [docs/deploy.md](docs/deploy.md), [docs/ds41.md](docs/ds41.md).

```bash
# 1. the release (same path on every node for GLM / DeepSeek)
sudo mkdir -p /opt/spark-engine && cd /opt/spark-engine
curl -L https://github.com/fly9i/spark-engine/releases/latest/download/spark-engine-linux-aarch64-cu130-sm121.tar.gz | sudo tar xz --strip-components=1

# 2. Python environment: PyTorch 2.13 (CUDA 13.0) for the engine, plus the front end's packages
python3.12 -m venv .venv
.venv/bin/pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install jinja2 tokenizers numpy pillow av tiktoken "huggingface_hub[cli]"

# 3. models (read their licenses first)
PATH=$PWD/.venv/bin:$PATH scripts/download-models.sh qwen /models     # and/or: glm, ds41, qwen4

# 4. settings, then start
cp spark.env.example spark.env && $EDITOR spark.env
engine-rs/serve/start.sh qwen            # or: qwen4 / glm / glm3 / ds41 (run on the first node; ds41 needs the shard step of docs/ds41.md)

curl http://localhost:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":200}'
```

The release asset names carry the version, for example `spark-engine-v0.1.0-linux-aarch64-cu130-sm121.tar.gz`; pick it from
the [releases page](https://github.com/fly9i/spark-engine/releases).

## Build from source

See [docs/build.md](docs/build.md). In short: CUDA 13.0 toolkit, Rust, a Python 3.12 environment with PyTorch 2.13
(cu130), then

```bash
scripts/fetch-deps.sh                                   # pinned third-party sources (torch-sys, NCCL header)
PYTHON=.venv/bin/python scripts/build-exllamav3.sh      # EXL3 GEMM library from exllamav3 v1.4.9 (MIT)
export LIBTORCH=$(.venv/bin/python -c 'import torch, os; print(os.path.dirname(torch.__file__))')
cd engine-rs && cargo build --release                   # -> engine-rs/target/release/spark-engine
```

GitHub Actions builds on an arm64 runner for version tags (and manual runs) and publishes the release archives.

## Test system and GPU clock

The three DGX Sparks (GB10) used for the numbers in this repository, after the system and firmware update of
2026-10-29 (all three identical):

| Component | Version |
| --- | --- |
| DGX OS (`dgx-release`) | 7.6.0 |
| Kernel | 7.0.0-1019-nvidia |
| NVIDIA driver | 580.178.04 |
| CUDA toolkit | 13.0.3 |
| Embedded controller firmware | 0x03000d07 |
| UEFI firmware | 0x02009e0f / 0x00000519 |
| BIOS | 5.36_0ACUM028 |
| GPU VBIOS | 9A.0B.34.00.00 |
| ConnectX-7 firmware | 28.50.1002 |
| NVMe (Samsung MZALC4T0HBL1, stock 4 TB) firmware | NXHB202Q |

Host settings: `vm.compaction_proactiveness = 0`, `vm.watermark_boost_factor = 0`, no swap, deep CPU idle states
disabled (WFI kept). Until 2026-10-29 the nodes ran DGX OS 7.5.0 (kernel 6.17, driver 580.173.02, older EC / UEFI /
ConnectX-7 firmware) and a leftover service locked the GPU clock at 2,200 MHz; the earlier numbers in this repository
were measured that way. In sustained runs of `bench/decode_bench.py` on the updated system (about 11 minutes per
setting, clock sampled every second, no throttling recorded in either) default clocks and the 2,200 MHz lock were within
±5% of each other, greedy 1–2% faster at default clocks.

DeepSeek-V4.1-Flash-1017 (TP3) on the updated system, default clocks and with the clock locked at 2,200 MHz
(`nvidia-smi -lgc 2200`). Same build and settings for both (default settings plus the optional conditional clamp,
`DS41_ABLATE_CLAMP`), same scripts as [docs/ds41.md](docs/ds41.md#7-performance): `bench/ds41_decode_bench.py`
(greedy, thinking off, 256 tokens per stream, aggregate tok/s, median of 3) and `bench/ds41_prefill_bench.py`
(5 samples per size of the same text, median).

| Decode, tok/s | Prose | Structured | Code |
| --- | --- | --- | --- |
| 1 stream, default clocks | **72.3** | **132.1** | **117.6** |
| 1 stream, 2,200 MHz | 70.7 | 129.1 | 112.4 |
| 2 streams, default clocks | **102.2** | **179.5** | **152.3** |
| 2 streams, 2,200 MHz | 102.0 | 175.5 | 150.3 |
| 4 streams, default clocks | **130.0** | **220.0** | **175.4** |
| 4 streams, 2,200 MHz | 122.4 | 214.5 | 171.7 |

| Prefill | 4K | 8K | 16K | 32K | 64K |
| --- | --- | --- | --- | --- | --- |
| Default clocks, tok/s | **4,749** | **5,467** | **5,565** | **5,622** | **5,623** |
| 2,200 MHz, tok/s | 4,602 | 5,258 | 5,385 | 5,425 | 5,425 |
| TTFT, default clocks | 0.94 s | 1.58 s | 3.02 s | 5.91 s | 11.73 s |

Under load the GPUs ran at 2,430–2,530 MHz (median per node) with default clocks, up to 84–89 °C; locked, at
2,184–2,190 MHz, up to 75–84 °C. The 12% higher clock gives 2–4% more decode (decode is bound by memory bandwidth) and
about 3.5% more prefill. The update itself mattered more: at 2,200 MHz, single-stream decode went from 66.4 / 119.3 /
105.2 tok/s on the old system (measured without the clamp, which changes decode speed by less than 1%) to
70.7 / 129.1 / 112.4. If the nodes run hot under sustained load, a cap such as
`nvidia-smi -lgc 300,2400` trades a little speed for temperature; `nvidia-smi -rgc` restores the default.

### Recommended DGX Spark NVMe & PCIe low-latency tuning

Stock DGX OS ships with `nvidia-nvme-interrupt-coalescing.service` enabled (NVMe feature `0x08 = 0x107`, batching up to 8 completions / ~100 µs) and aggressive NVMe APST (`0x0c`: entering PS3 after just **100 ms** idle and PS4 after **2,000 ms**). Workloads that issue low-queue-depth `O_DIRECT` reads — **DeepSeek-V4.1-Flash TP2 cold-expert streaming**, **Engram n-gram prefill**, **Qwen4 `QWEN4_PLE_NVME=1`**, and **NVMe prefix cache** — pay unnecessary tail latency on every burst and after short idle gaps.

**1. Check current NVMe & PCIe settings (run on every node):**

```bash
sudo nvme get-feature /dev/nvme0 -f 0x08          # stock: 0x00000107 -> recommended: 0x00000000
sudo nvme get-feature /dev/nvme0 -f 0x0c -H       # stock: 100ms->PS3 / 2000ms->PS4 -> recommended: 2000ms / 60000ms
cat /sys/module/pcie_aspm/parameters/policy       # recommended: [performance]
cat /sys/block/nvme0n1/queue/iostats              # recommended: 0
```

**2. Apply persistently via `systemd` (run on every node):**

```bash
sudo tee /usr/local/sbin/spark-nvme-tuning.sh > /dev/null <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
# Disable PCIe ASPM power-saving & runtime PM on NVMe controller
echo performance > /sys/module/pcie_aspm/parameters/policy 2>/dev/null || true
for p in /sys/class/nvme/nvme*/device/power/control; do
  [ -w "$p" ] && echo on > "$p" || true
done
for q in /sys/block/nvme*/queue/iostats; do
  [ -w "$q" ] && echo 0 > "$q" || true
done
# Disable NVMe Interrupt Coalescing (feature 0x08 = 0x0)
nvme set-feature /dev/nvme0 -f 0x08 -v 0x0
# Relax NVMe APST: 2000 ms -> PS3 (ITPS=3), 60000 ms -> PS4 (ITPS=4)
python3 -c '
import struct, subprocess
buf = bytearray(256)
struct.pack_into("<Q", buf, 0,  (2000  << 8) | (3 << 3))
struct.pack_into("<Q", buf, 8,  (2000  << 8) | (3 << 3))
struct.pack_into("<Q", buf, 16, (2000  << 8) | (3 << 3))
struct.pack_into("<Q", buf, 24, (60000 << 8) | (4 << 3))
subprocess.run(["nvme", "set-feature", "/dev/nvme0", "-f", "0x0c", "-v", "0x1", "-l", "256"], input=bytes(buf), check=True)
'
EOF
sudo chmod +x /usr/local/sbin/spark-nvme-tuning.sh

sudo tee /etc/systemd/system/spark-nvme-tuning.service > /dev/null <<'EOF'
[Unit]
Description=Low-latency NVMe & PCIe tuning for spark-engine
After=multi-user.target

[Service]
Type=oneshot
ExecStart=/usr/local/sbin/spark-nvme-tuning.sh
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF

# Disable stock NVIDIA interrupt-coalescing unit so it does not overwrite 0x08 on reboot
sudo systemctl disable --now nvidia-nvme-interrupt-coalescing.service 2>/dev/null || true
sudo systemctl mask nvidia-nvme-interrupt-coalescing.service 2>/dev/null || true
sudo systemctl daemon-reload
sudo systemctl enable --now spark-nvme-tuning.service
```

> **Measured impact**: On 2× DGX Spark TP2 (`DeepSeek-V4.1-Flash-1017`), applying this tuning alone improved 8K cold prefill by `+5.0%` (`2,992 → 3,142 tok/s`), 32K prefill by `+3.0%` (`4,207 → 4,332 tok/s`), `structured c1` decode by `+4.2%`, and `prose c2` decode by `+5.8%`, while also cutting TP3 `code c1` TTFT (`271 → 216 ms`) and eliminating 100 ms APST wake-up jitter between consecutive requests.

## Measured by other users

An independent deployment of DeepSeek-V4.1-Flash-1017 on 3× DGX Spark (TP3), measured by its operator on 2026-10-29
with the public release and default engine settings, using the same scripts as [docs/ds41.md](docs/ds41.md#7-performance)
(`bench/ds41_decode_bench.py`: greedy, thinking off, 256 tokens per stream, median of 3; `bench/ds41_prefill_bench.py`).
Our numbers after the 2026-10-29 system update ([Test system and GPU clock](#test-system-and-gpu-clock), default clocks) are in parentheses.

| Streams | Prose | Structured | Code |
| --- | --- | --- | --- |
| 1 | 70.6 (72.3) | 127.9 (132.1) | 113.7 (117.6) |
| 2 | 97.5 (102.2) | 176.0 (179.5) | 142.0 (152.3) |
| 4 | 129.8 (130.0) | 222.3 (220.0) | 173.8 (175.4) |

| Prompt | 4K | 8K | 16K | 32K | 64K |
| --- | --- | --- | --- | --- | --- |
| Prefill, tok/s | 4,659 (4,749) | 5,445 (5,467) | 5,583 (5,565) | 5,666 (5,622) | 5,681 (5,623) |

64K TTFT 11.6 s (ours 11.7 s). Their first measurement on the same machines was much lower (prefill 2,648–3,810
tok/s, context 687,872); it reached these numbers after working through the [FAQ](#faq) below. Before our own update
their numbers were 4–8% above ours, which came from our nodes' older system and locked GPU clock (see the section
above). Results from your own deployment are welcome as an issue.

## FAQ

**The maximum context is below 1,048,576 tokens and changes from restart to restart.**
The KV pool takes what the *tightest* node has left right after loading, so it shows how much memory one node had free
at that moment, not a limit of the engine. Find the node in the rank logs:
`grep -hE 'ds41-mem\].*margin|KV pool' /tmp/spark-ds41-rank*.log` — the smallest number in `ranks [a, b, c] granules`
is the limiting rank, and its `MemAvailable` line shows what it had (about 16 GiB on our rank 0, which still fits
2.2 M tokens). With the engine stopped every node should show more than 100 GiB `MemAvailable`; look for other inference
stacks or containers, dashboards and exporters, files in `/dev/shm`, huge pages and stuck (D-state) processes. Free
them, `echo 3 > /proc/sys/vm/drop_caches` on all nodes and start again. Lowering `DS41_MEM_MARGIN_GB`, turning off the
draft model or changing the start order is not needed.

**Should the front end be started after the engine is ready, so that it does not take memory from the KV pool?**
No. The vision encoder is loaded by the rank 0 engine before the KV pool is sized and is already counted; the front end
(`ds41_server.py`) does not load torch or touch the GPU and uses about 0.7 GB of host memory. Starting both together, as
`start.sh` does, saves about 4 s.

**Prefill (or multi-stream decode) is far below the reference numbers.**
DeepSeek runs its tensor-parallel traffic over the engine's own RDMA links; prefill moves the most data, so a missing
link shows there first. Check, in this order:
1. Links: `grep '\[rdma_arn\]' /tmp/spark-ds41-rank*.log` must list **two** links for every pair of nodes (both PCIe
   functions of each cable); `no RoCE subnet shared` means an address is missing. Then `ibv_devinfo` (ports
   `PORT_ACTIVE`), `ib_write_bw` per pair, and the per-device counters
   (`/sys/class/infiniband/*/ports/1/counters/port_xmit_data`) rising on every device during a prefill.
2. Version and start path: the same binary on all nodes (`sha256sum`), the latest release, started with
   `start.sh ds41` (it sets `DS41_MOE_OUT_MB`, `GLM53_RDMA_ARN_ROWS_PIPE` and `GLM53_COMM_STREAM_PRIO`).
3. Host settings on every node ([docs/deploy.md](docs/deploy.md) §1): `vm.compaction_proactiveness = 0`,
   `vm.watermark_boost_factor = 0`, no swap. One node without them caused random +0.4–1.5 s prefill spikes for us,
   and since all ranks run in lockstep one stalled node slows all of them.
4. Checkpoint and shards on the local NVMe (the Engram rows are read from it during prefill).

**Startup takes longer than about 16 s.**
The ~16 s is engine load (~10 s) plus warm-up (~4 s), on the stock 4 TB NVMe of the DGX Spark (we use the same drive,
reading the shards at about 11.7 GB/s with O_DIRECT); stopping the old model, `drop_caches` and wrappers are not
included. `grep -hE 'loaded in|waited .* for reads|warm-up in' /tmp/spark-ds41-rank*.log` shows where the time goes. If
the read wait dominates, check `current_link_speed` of the drive (`/sys/class/nvme/nvme0/device/`, 32 GT/s expected),
its temperature (`nvme smart-log`) and a direct read (`dd if=<shard> of=/dev/null bs=64M iflag=direct`). Keep
`DS41_LOAD_PREFETCH`, `DS41_DIRECT_LOAD` and `DS41_WARM_DEFER` at their defaults. If loading is fast but the start is
slow, the script was waiting for every node to reach 100 GiB `MemAvailable` after the previous model, or for a slow node.

**My decode numbers differ from the README by a few percent.**
Check the method first: the README table uses `bench/decode_bench.py` (400 tokens, median of 5), the DeepSeek page uses
`bench/ds41_decode_bench.py` (256 tokens, median of 3); both report the aggregate over the wall window, while summing
per-stream rates gives 3–10% more at 2–4 streams. Speculative decoding depends on the text, so 2–4 stream numbers move
by about 5% between runs. On the machine side: no locked GPU clocks (`nvidia-smi -q -d CLOCK`; `nvidia-smi -rgc`
resets them), no services pinning CUDA threads to the A725 cores, same OS / kernel / firmware on all nodes, and cooling
(our GB10s run at 2.4–2.5 GHz under load), and the DGX OS / firmware version (see [Test system and GPU clock](#test-system-and-gpu-clock)).

**A node hangs or reboots.**
GB10 shares one memory between CPU and GPU and has no swap by default; a node that runs out of memory can stop
responding. Keep other workloads off the nodes. A kernel oops / panic (for example a paging-request fault with no
out-of-memory or Xid message) comes from the kernel or firmware, not from a user-space process: align DGX OS and
firmware across the nodes and enable kdump to capture a trace. Processes stuck in D state on the ConnectX-7 (for
example `mstflint` after a cable or module was re-plugged) only clear with a reboot; check the links afterwards.

## Documentation

| Document | Contents |
| --- | --- |
| [docs/deploy.md](docs/deploy.md) | Hardware, installation, model download, two- and three-node setup, start / stop, troubleshooting |
| [docs/ds41.md](docs/ds41.md) | DeepSeek-V4.1-Flash-1017 on three nodes: network, weights, sharding, settings, API notes, performance |
| [docs/qwen4.md](docs/qwen4.md) | Qwen4-35B-A3B on one node: download, the `E6AH-X6` / `E4AH-X6` recipes and how to assemble them, start, API, switches, measurements, limitations |
| [docs/build.md](docs/build.md) | Building from source, dependencies, CI |
| [docs/features.md](docs/features.md) | How the engine works: GLM, DeepSeek and Qwen paths, kernels, speculative decoding, memory |
| [docs/configuration.md](docs/configuration.md) | `spark.env`, profiles, the most useful engine and front-end switches |
| [docs/benchmarks.md](docs/benchmarks.md) | How to measure speed, reference numbers |
| [docs/abliteration.md](docs/abliteration.md) | Optional refusal-removal (all mechanisms): what it is, how to enable, risks |

## Models and licenses

This repository contains code only. Models are downloaded separately and keep their own licenses:

| Model | Source | License |
| --- | --- | --- |
| GLM-5.3-Flash EXL3 4 bpw | [brandonmusic/GLM-5.3-Flash-tr3-4bpw](https://huggingface.co/brandonmusic/GLM-5.3-Flash-tr3-4bpw) | see the model card |
| GLM-5.3-Flash SPX1 V1.1 (this project's own quantization) | [fly9i/GLM-5.3-Flash-SPX1-V1.1](https://huggingface.co/fly9i/GLM-5.3-Flash-SPX1-V1.1) | see the model card |
| DFlash2 drafter for GLM | [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) | **CC BY-NC-ND 4.0 (non-commercial)** |
| DeepSeek-V4.1-Flash-1017 | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (`1bae0e10`) | MIT (see the model card) |
| Qwen3.8-Flash-Next EXL3 | [turboderp/Qwen3.8-Flash-Next-exl3](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3) (`4.05bpw_h6_ng6`) | Qwen license (see the model card) |
| Qwen4-35B-A3B FP8 | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | Apache-2.0 |
| Qwen4-35B-A3B recipes `E6AH-X6`, `E4AH-X6` (this project's own quantization, overlays on the FP8 checkpoint) | [fly9i/Qwen4-35B-A3B-FP8-EXL3-6bit-trunk](https://huggingface.co/fly9i/Qwen4-35B-A3B-FP8-EXL3-6bit-trunk), [fly9i/Qwen4-35B-A3B-FP8-EXL3-4bit-trunk](https://huggingface.co/fly9i/Qwen4-35B-A3B-FP8-EXL3-4bit-trunk) | Apache-2.0 |

**GLM-5.3-Flash SPX1 V1.1** ([fly9i/GLM-5.3-Flash-SPX1-V1.1](https://huggingface.co/fly9i/GLM-5.3-Flash-SPX1-V1.1), 156 GB) is the project's own quantization of
GLM-5.3-Flash for this engine: routed experts in EXL3 trellis codes with a per-expert bit width (3–6, 4.0 bpw on
average), the other linear layers in the 6-bit SPX1 format (INT6 + Hadamard rotation, GPTQ). Eval KL vs. the official
FP8 model 0.0171 (the uniform 4 bpw EXL3 checkpoint: 0.0231). Point `GLM_MODEL` at it; the engine detects the SPX1
tensors (`*.spx_q`) and loads them in place of the originals. (The GLM TP3 numbers in [docs/deploy.md](docs/deploy.md)
were measured with a later, unpublished V1.2 revision of it.) The DFlash2 drafter is downloaded separately as for the EXL3 checkpoint.

Third-party software used at build or run time is listed in [THIRD_PARTY.md](THIRD_PARTY.md).

## License

[MIT](LICENSE).
