![spark-engine](docs/assets/banner-tp3.png)

# spark-engine

[中文](README.zh-CN.md)

A pure-Rust + **CUDA 13.5** (`sm_121`) inference engine for **NVIDIA DGX Spark (GB10, aarch64)** — **zero PyTorch, zero LibTorch, zero ExLlamaV3 C++ build, and zero Python runtime for DeepSeek-V4.1-Flash** — serving three large MoE models from a single unified binary with speculative decoding and 1M-token context:

- **DeepSeek-V4.1-Flash-1214** (official MXFP4/FP8 checkpoint) across **three DGX Sparks (TP3: 100% experts in RAM, 3.0M KV, 8-way concurrency, 10.3K+ tok/s cold prefill)** or **two DGX Sparks (TP2: lossless `S2` NVMe expert cache with 70.4% / 10,818 hot slots, 1.1M KV, 6.0K tok/s 64K prefill)**, with built-in pure-Rust multimodal HTTP server (`ds41-http`), DSpark speculative decoding, full-history `O(1)` prompt lookup at **`T=1.0` & `T=0`**, `io_uring` NVMe Engram streaming, and incremental NVMe prefix cache;
- **Qwen4-35B-A3B** (recommended **`E6AH-X6`** 6-bit trunk / 6-bit routed experts quantized directly from BF16, plus official FP8 and `E4AH-X6`) on **one DGX Spark**, with MTP drafting, NVMe Engram/PLE streaming (`QWEN4_PLE_NVME=1`), NVMe prefix cache (`QWEN_PCACHE=1`), and image/video input ([docs/qwen4.md](docs/qwen4.md));
- **Qwen3.8-Flash-Next** (EXL3 4-bit) on **one DGX Spark**, with native MTP drafting, image/video input, and the full hybrid stack. *(GLM-5.3-Flash was retired in v0.4.0; see v0.3.32 tag for legacy GLM support.)*

Everything on the hot path is the project's own code — custom Rust tensor & CUDA slab/coalescing allocator (`src/rtorch/`), MXFP4/FP8/EXL3 GEMM & MoE kernels, GDN linear-attention and sparse-attention kernels, physically packed FP4 KV, built-in TP2/TP3 topology profiles (`src/ds41/profile.rs`), N-way RDMA all-reduce, incremental NVMe prefix cache, and the pure-Rust OpenAI-compatible front end (`ds41-http`). One binary runs every model; `start.sh ds41|ds41-tp2|ds41-tp3|qwen4|qwen` selects one.

---

## DeepSeek-V4.1-Flash-1214 Benchmarks (v0.4.0 — Pure Rust + CUDA 13.5)

> All numbers below are measured live end-to-end over HTTP on **DeepSeek-V4.1-Flash-1214** with **100% lossless built-in defaults** (`src/ds41/profile.rs`, default GB10 GPU clocks, zero clock locking, `deferred warm-up` complete). Cold prefill runs with zero prefix-cache hits; `prose` classic (`--prose-prompts 1`) and 5-prompt diverse `prose-5` (`--prose-prompts 5`, default) are reported separately.

[Deployment & TP2/TP3 guide](docs/ds41.md) · [1214 upgrade guide](docs/ds41-1214.md) · [Release notes & history](docs/release-notes.md) · [Official weights (HF)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)

| Category | Scenario / Length | Mode / Conc | TP3 (3× DGX Spark, CUDA 13.5) | TP2 (2× DGX Spark, CUDA 13.5) |
| --- | --- | --- | ---: | ---: |
| **Cold Prefill (E2E HTTP)** | `8K` (8,172 tok) | pure-Rust `ds41-http` | **8,956 tok/s** (peak **9,071**, TTFT 987 ms, engine 8,297) | **3,369 tok/s** (peak **3,444**, TTFT 2,543 ms) |
| **Cold Prefill (E2E HTTP)** | `16K` (16,364 tok) | pure-Rust `ds41-http` | **10,155 tok/s** (peak **10,761**, TTFT 1,686 ms, engine 9,723) | **5,211 tok/s** (TTFT 3,257 ms, +8.5% vs cu130) |
| **Cold Prefill (E2E HTTP)** | `32K` (32,748 tok) | pure-Rust `ds41-http` | **10,361 tok/s** (peak **10,459**, TTFT 3,217 ms, engine 10,180) | **5,714 tok/s** (peak **5,744**, TTFT 5,849 ms) |
| **Cold Prefill (E2E HTTP)** | `64K` (65,516 tok) | pure-Rust `ds41-http` | **10,376 tok/s** (TTFT 6,390 ms, engine **10,268**, **+35.8%** vs v0.3.32) | **6,005 tok/s** (TTFT 11,023 ms, **+19.1%** vs v0.3.32) |
| **Bare Engine Prefill (ref)** | `32K` (32,768 tok) | `ds41-bench` | **11,116 tok/s** (range `10,555–11,116`) | — |
| **Greedy Decode (`T=0`)** | `prose` (classic single prompt) | `c1 / c4 / c8` | **85.0 / 141.0 / 174.9 tok/s** (`39.81–40.60 ms/rd`) | **52.3 / 87.4 tok/s** (`65.96 ms/rd`, TTFT 401 ms) |
| **Greedy Decode (`T=0`)** | `prose-5` (5-prompt diverse avg) | `c1 / c4 / c8` | **66.4 / 111.1 / 136.8 tok/s** (`38.46 ms/rd`, max 73.4) | **41.8 / 68.5 tok/s** (`61.43 ms/rd`) |
| **Greedy Decode (`T=0`)** | `structured` | `c1 / c4 / c8` | **157.3 / 290.3 / 342.7 tok/s** (`52.39 ms/rd`) | **106.3 / 202.6 tok/s** (`77.68 ms/rd`) |
| **Greedy Decode (`T=0`)** | `code` | `c1 / c4 / c8` | **128.6 / 214.1 / 241.5 tok/s** (`53.34 ms/rd`) | **78.7 / 121.6 tok/s** (`85.30 ms/rd`) |
| **Greedy Decode (`T=0`)** | `zh_prose / story / qa` | `c1` · `c4` | **59.3 / 52.7 / 59.4** · **124.2 / 113.9 / 114.5 tok/s** | **34.4 / 31.9 / 38.3** · **81.3 / 71.9 / 76.7 tok/s** |
| **Long-Context Agent (45K)** | **`T=1.0` thinking / `T=1.0` code edit / `T=0` copy** | `c1` (`ds41_agent_bench.py`) | **192.5 (+73.3%) / 148.6 (+44.8%) / 173.8 (+60.8%) tok/s** (100% bit-exact SHA; 52K `pcache` fork reuses `12/12 segs`, 11.7 MiB read) | **70.7 tok/s** (short `COPY_BENCH`) |
| **Sampled Decode (`T=1.0`)** | `prose / code / zh_prose / qa` (short) | `c1` | **71.6 / 111.9 / 50.0 / 55.2 tok/s** | **44.3 / 71.3 / 35.4 / 34.4 tok/s** |
| **Resource Capacity** | KV pool / hot residency / cold load | — | **3.0M tok / 100% resident / 10.5s load (2.05×)** · `+2.7 GiB/rank` free RAM | **1.1M tok / 70.4% (10,818 slots) / 15s load** · `deferred warm-up 7.2s` |

### Highlights in v0.4.0

- **Zero LibTorch / Zero Python single-binary full stack (CUDA 13.5)**: completely replaced PyTorch/LibTorch (666 MiB `.so`), `exllamav3`, and the Python DS41 server with a custom pure-Rust tensor & CUDA slab/coalescing allocator (`src/rtorch/`), native CUDA ops (`shim/rtorch_ops.cu`), and a pure-Rust multimodal OpenAI HTTP server (`spark-engine ds41-http`). Cuts TP3 cold load **21.4s → 10.5s (2.05×)** and frees **+2.7 GiB/rank** unified memory.
- **10.3K+ tok/s TP3 & 6.0K tok/s TP2 cold prefill**: cuBLASLt MXFP8 GEMM (version-keyed cache), 2-CTA `up_gemm_v2_64`, `down_gemm_v2`, 64-head Token-Owner Attention (`PF_TOA`), `PF_WOA_MX`, `PF_HC_FUSE`, Blackwell HW FP4 unpack (`PF_ATTN_HWDQ`), `PF_SH_Q8`, and TP3 rank-2 vision offload.
- **Bit-exact IEEE softmax & decode kernel fusions**: exact IEEE division in `k_softmax` (`0:39:226` 100% bit-exact `max_abs=0.0`), zero-spill `markov_step_fin_kernel` (−60 tiny launches/rd), fused `ds41_mtp_window_attn_raq_q8`, and `wo_a MT=2 U=2` double occupancy (`code c8 241.5 tok/s`).
- **Long-context & `T=1.0` Agent acceleration (100% bit-exact via Gumbel-max verification)**: O(1) incremental dual 3-gram + 6-gram full-history lookup (`DS41_LOOKUP_WINDOW=0`), `T>0` prompt lookup & streak/cooldown-gated fast-path, discrete 16/24/32-row long-copy draft tiers, incremental `pcache` restore skipping already-resident KV segments (`12/12 segs` reused at 52K), and centered-ridge online cost calibration (`DS41_SPEC_COST_ONLINE=1`, broadcast via `sdraft`).
- **Built-in TP2/TP3 profiles & `SPARK_*` unification**: all topology-specific defaults are hard-bound in `engine-rs/src/ds41/profile.rs` (`SPARK_TP_WORLD=3|2`, including TP3 `DS41_SPEC_TREE=0` vs TP2 `DS41_SPEC_TREE=1`, TP2 `HEADROOM_GB=8.0` → 10,818 slots); all generic `GLM53_*` env vars renamed to `SPARK_*` with full legacy fallback; automatic 5-file log rotation in `start-ds41.sh` (`48/48` unit tests passing).

> **Note on `DS41_GLOBAL_LOOKUP`**: cross-request n-gram lookup is enabled by default for single-user / small-team Spark clusters (outputs remain 100% bit-exact because the main model verifies every draft). Set `DS41_GLOBAL_LOOKUP=0` for strict multi-tenant timing isolation or clean cold-prompt benchmarks (used for the table above).

---

## All Models at a Glance

| | **DeepSeek-V4.1-Flash-1214** | **Qwen4-35B-A3B (`E6AH-X6` / FP8)** | **Qwen3.8-Flash-Next** |
| --- | --- | --- | --- |
| Hardware | 3× DGX Spark (TP3) or 2× (TP2) | 1× DGX Spark | 1× DGX Spark |
| Architecture | 40L (20 enc + 20 dec): compressed sparse attn + hierarchical indexer, 384-expert top-6 MoE, Engram n-gram, mHC | 40L hybrid GDN + QSA sparse attn, 256-expert MoE, PLE n-gram | 48L hybrid GDN + QSA sparse attn, 512-expert top-10 MoE, per-layer n-gram |
| **Decode — prose, greedy** (`c1 / c4`) | TP3 **85.0 / 141.0** (`c8` **174.9**) · TP2 **52.3 / 87.4** tok/s | `E6AH-X6` **96.9 / 193.1** · FP8 **75.2 / 152.0** tok/s | **68.4 / 139.2 tok/s** |
| **Decode — structured, greedy** (`c1 / c4`) | TP3 **157.3 / 290.3** (`c8` **342.7**) · TP2 **106.3 / 202.6** tok/s | `E6AH-X6` **138.5 / 257.4** · FP8 **103.3 / 201.2** tok/s | **157.8 / 310.3 tok/s** |
| **Prefill (cold, served)** | TP3 **8,956–10,376** · TP2 **3,369–6,005** tok/s (8K–64K) | `E6AH-X6` **3,139–3,389** · FP8 **3,078–3,280** tok/s (4K–64K) | **~2,000 tok/s** (13K–77K) |
| **Max context / KV pool** | **1M** (TP3 **3.0M** pool · TP2 **1.1M** pool) | **1M** (on-demand KV) | **1M** (YaRN > 262K) |
| **Startup (cold)** | **10.5 s** (TP3) / **15 s** (TP2 w/ hot seed) | **6.3–7.3 s** | **6.4–7.8 s** |
| Speculative decoding | DSpark + full-history `T=1.0`/`T=0` hash lookup (16/24/32 tiers) | Native MTP + prompt lookup | Native MTP + prompt lookup |

Detailed methodology and full per-model tables: [docs/benchmarks.md](docs/benchmarks.md), [docs/ds41.md](docs/ds41.md#7-performance), and [docs/qwen4.md](docs/qwen4.md).

### Qwen4-35B-A3B (1× DGX Spark)

> **Recommended weights**: **`E6AH-X6`** (6-bit trunk / 6-bit routed experts quantized directly from original BF16) achieves lower held-out KL than official FP8 (`0.0249` vs `0.0277`), faster decode & prefill, and **−10 GiB lower RAM** (`74.4 GiB`, or **`55.3 GiB`** with `QWEN4_PLE_NVME=1`). Official FP8 remains the zero-setup default. Full details: [docs/qwen4.md](docs/qwen4.md).

| Qwen4-35B-A3B (1207 MTP + v0.3.24 lossless kernels) | Official FP8 | `E6AH-X6` (recommended) | `E4AH-X6` |
| --- | ---: | ---: | ---: |
| Served decode `c1` (T=1 thinking: prose / struct / code · greedy prose) | **60.3 / 98.6 / 85.7 · 75.2** | **95.7 / 134.3 / 119.1 · 96.9** | **103.9 / 152.0 / 127.6 · 109.5** |
| Served decode `c4` (T=1 thinking: prose / struct / code · greedy prose) | **129.4 / 190.4 / 163.3 · 152.0** | **176.5 / 248.9 / 197.3 · 193.1** | **187.4 / 266.4 / 224.5 · 196.5** |
| Served cold prefill `4K / 16K / 64K` (tok/s) | **3,280 / 3,269 / 3,078** | **3,389 / 3,211 / 3,139** | 2,994 / 3,050 / 2,892 |
| Resident RAM (1M KV + vision; −19.1 GiB w/ `QWEN4_PLE_NVME=1`) | 84.2 GiB | 74.4 GiB | 73.9 GiB |
| Held-out KL vs original BF16 | 0.0277 | **0.0249** | 0.0526 |

---

### Quantization & Runtime Precision

| Component | DeepSeek-V4.1-Flash | Qwen4-35B-A3B | Qwen3.8-Flash-Next |
| --- | --- | --- | --- |
| Routed experts | official **MXFP4** (E2M1 + E8M0/32) | official FP8 128×128 (or EXL3 6 bpw) | EXL3 **4.05 bpw** (mul1) |
| Dense weights (prefill) | official FP8 (32×32) / BF16 | BF16 (or EXL3 6/4-bit) | FP16 |
| Dense weights (decode) | official FP8 / BF16 block-scaled GEMV | lossless C12 grouped GEMV | FP16 (Q8 optional) |
| **KV cache** | official **physically packed FP4** global + FP8 128-tok window | FP16 | **FP8** (e4m3) |
| Output head | BF16 (FP8 coarse verify w/ exact certificate; FP4 draft only) | BF16 (FP8 coarse w/ exact certificate) | 6 bpw |

Precision classes: **L0** bitwise-identical, **L1** rounding-level (not worse than FP32 ref), **L2** drafter-only (target model stays lossless), **L3** lossy by design.

### Context Length & Concurrency

| | DeepSeek-V4.1-Flash (TP3 / TP2) | Qwen4-35B-A3B | Qwen3.8-Flash-Next |
| --- | --- | --- | --- |
| Max context | **1,048,576 tokens** | **1,048,576 tokens** | **1,048,576 tokens** |
| KV pool memory | **TP3: 3.0M tok (~2.69 GiB/rank)** · **TP2: 1.1M tok (~0.99 GiB/rank)** | on-demand granular pool | ~14.0 GiB (12 sparse-attn + MTP) |
| Default concurrency | **8** (TP3) / **4** (TP2) | **8** | **8** |
| Batched speculative verify | yes (up to **8** on TP3 w/ 64-row batch invariance; **4** on TP2) | yes (up to 8) | yes (up to 8) |
| Prefix reuse | in-memory + incremental NVMe cache (`DS41_PCACHE`, 512/2048-tok checkpoints) | in-memory + NVMe cache (`QWEN_PCACHE`) | prompt checkpoints + NVMe cache |

---

## What This Project Is

- **Written specifically for DGX Spark (GB10 / sm_121).** Custom CUDA kernels target sm_121 shared-memory and register limits (zero stack spills on hot decode paths), use native block-scaled MXFP4/FP8 Tensor Core MMA, capture every decode/verify shape in CUDA graphs, and size pools against unified-memory `MemAvailable`.
- **2- and 3-node tensor parallelism over ConnectX-7 RoCE.** Custom N-way RDMA all-reduce / reduce-scatter / all-gather over direct subnet-paired links (fixed summation order, 12–50 µs, BF16 wire decode combine, no NCCL group required for DS41).
- **Unified multi-model engine & serving stack.** Shared OpenAI-compatible HTTP API (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/tokenize`, `/detokenize`, `/health`, Prometheus `/metrics`), tool calling, reasoning effort split, image/video input, CUDA VMM grow-in-place KV pool, and persistent NVMe prefix cache.
- **Mathematically lossless first.** DeepSeek-V4.1-Flash runs official MXFP4/FP8 weights unchanged — including lossless 2-bit `S2` scale compression and `io_uring` cold-expert streaming on 2-node TP2 — with strict batch invariance (`DS41_BATCH_INVARIANT=1`) and pre-warmup cross-rank config verification.

---

## Quick Start (Release Binary)

Requirements: NVIDIA DGX Spark (GB10) with DGX OS / Ubuntu 24.04, NVIDIA driver with CUDA 13.5 runtime (`580.178.04+`), and `libibverbs`.
**Zero PyTorch / LibTorch required** (and **zero Python required at serving time for DeepSeek-V4.1-Flash** — `spark-engine ds41-http` is a single pure-Rust binary). DeepSeek-V4.1-Flash runs on **three** (TP3) or **two** (TP2) ConnectX-7-linked Sparks; Qwen4 and Qwen3.8 run on one (using lightweight Python front-end packages, no PyTorch). Full guides: [docs/deploy.md](docs/deploy.md), [docs/ds41.md](docs/ds41.md), [docs/ds41-1214.md](docs/ds41-1214.md).

```bash
# 1. Install the release archive (same path on every node for multi-node models)
sudo mkdir -p /opt/spark-engine && cd /opt/spark-engine
curl -L https://github.com/fly9i/spark-engine/releases/latest/download/spark-engine-linux-aarch64-cu135-sm121.tar.gz \
  | sudo tar xz --strip-components=1

# 2. Optional lightweight Python venv (NO PyTorch — only for Qwen front-end, model download, or Engram hash export)
python3.12 -m venv .venv
.venv/bin/pip install jinja2 tokenizers numpy pillow av tiktoken sympy "huggingface_hub[cli]"

# 3. Download a model (read its license first)
PATH=$PWD/.venv/bin:$PATH scripts/download-models.sh ds41-1214 /models   # or: qwen4, qwen, ds41 (1017)

# 4. Configure and start (ds41 needs one-time sharding per docs/ds41-1214.md; TP2/TP3 profiles are built in)
cp spark.env.example spark.env && $EDITOR spark.env
engine-rs/serve/start.sh ds41            # or: ds41-tp2 / ds41-tp3 / qwen4 / qwen

curl http://localhost:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":200}'
```

Versioned release archives (e.g. `spark-engine-v0.4.0-linux-aarch64-cu135-sm121.tar.gz`) are published on the [Releases page](https://github.com/fly9i/spark-engine/releases).

## Build from Source

See [docs/build.md](docs/build.md). Requires only **CUDA 13.5 toolkit**, **Rust (stable)**, and `libibverbs-dev` — **zero PyTorch, zero LibTorch, zero ExLlamaV3 build**:

```bash
scripts/fetch-deps.sh                                   # pinned NCCL 2.29.7 header only
export CUDA_HOME=/usr/local/cuda-13.5
cd engine-rs && cargo build --release --bin spark-engine  # -> engine-rs/target/release/spark-engine
```

GitHub Actions builds on an `ubuntu-24.04-arm` runner for version tags (and manual workflow runs) and publishes the release archives.

---

## Test System & Recommended NVMe Tuning

Reference benchmarks in this repository were measured on three identical DGX Sparks (GB10, 128 GB unified memory, default GPU clocks ~2.43–2.53 GHz under load, no throttling):

| Component | Version |
| --- | --- |
| DGX OS (`dgx-release`) / Kernel | `7.6.0` / `7.0.0-1019-nvidia` |
| NVIDIA driver / CUDA toolkit | `580.178.04` / `13.5` (`V13.5.79`) |
| EC / UEFI / BIOS / VBIOS | `0x03000d07` / `0x02009e0f` / `5.36_0ACUM028` / `9A.0B.34.00.00` |
| ConnectX-7 / Stock 4 TB NVMe firmware | `28.50.1002` / `NXHB202Q` (Samsung MZALC4T0HBL1) |

Host settings on every node: `vm.compaction_proactiveness = 0`, `vm.watermark_boost_factor = 0`, swap off, deep CPU idle states disabled (WFI kept).

### Recommended DGX Spark NVMe & PCIe Low-Latency Tuning

Stock DGX OS enables `nvidia-nvme-interrupt-coalescing.service` (NVMe feature `0x08 = 0x107`) and aggressive NVMe APST (`0x0c`: PS3 after **100 ms** idle, PS4 after **2,000 ms**). Workloads issuing low-queue-depth `O_DIRECT` reads — **DS41 TP2 cold-expert streaming**, **Engram n-gram prefill**, **Qwen4 `QWEN4_PLE_NVME=1`**, and **NVMe prefix cache** — benefit noticeably from disabling interrupt coalescing and relaxing APST on every node:

```bash
# Check current values
sudo nvme get-feature /dev/nvme0 -f 0x08          # stock: 0x00000107 -> recommended: 0x00000000
sudo nvme get-feature /dev/nvme0 -f 0x0c -H       # stock: 100ms/2000ms -> recommended: 2000ms/60000ms
cat /sys/module/pcie_aspm/parameters/policy       # recommended: [performance]
cat /sys/block/nvme0n1/queue/iostats              # recommended: 0
```

Apply persistently via `systemd` on every node:

```bash
sudo tee /usr/local/sbin/spark-nvme-tuning.sh > /dev/null <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
echo performance > /sys/module/pcie_aspm/parameters/policy 2>/dev/null || true
for p in /sys/class/nvme/nvme*/device/power/control; do [ -w "$p" ] && echo on > "$p" || true; done
for q in /sys/block/nvme*/queue/iostats; do [ -w "$q" ] && echo 0 > "$q" || true; done
nvme set-feature /dev/nvme0 -f 0x08 -v 0x0
python3 -c '
import struct, subprocess
buf = bytearray(256)
for off, ms, ps in [(0, 2000, 3), (8, 2000, 3), (16, 2000, 3), (24, 60000, 4)]:
    struct.pack_into("<Q", buf, off, (ms << 8) | (ps << 3))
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

sudo systemctl disable --now nvidia-nvme-interrupt-coalescing.service 2>/dev/null || true
sudo systemctl mask nvidia-nvme-interrupt-coalescing.service 2>/dev/null || true
sudo systemctl daemon-reload
sudo systemctl enable --now spark-nvme-tuning.service
```

---

## FAQ

**Max context is below 1,048,576 tokens or varies across restarts.**
The KV pool sizes against the tightest node's `MemAvailable` after loading. Check `grep -hE 'ds41-mem\].*margin|KV pool' /tmp/spark-ds41-rank*.log`: the minimum entry in `ranks [...] granules` identifies the limiting node. With the engine stopped, every node should have >100 GiB `MemAvailable`; clear leftover containers, `/dev/shm` files, or caches (`echo 3 > /proc/sys/vm/drop_caches`) and restart.

**Prefill or multi-stream decode is far below the reference numbers.**
1. **RDMA links**: `grep '\[rdma_arn\]' /tmp/spark-ds41-rank*.log` must list **two** links per node pair (both PCIe functions of each cable). Check `ibv_devinfo` (`PORT_ACTIVE`) and `ib_write_bw`.
2. **Binary & launcher**: verify identical `sha256sum` across nodes and launch via `start.sh ds41` / `start.sh ds41-tp2` so all tuning variables are forwarded consistently.
3. **Host sysctl & NVMe**: confirm `vm.compaction_proactiveness = 0`, `vm.watermark_boost_factor = 0`, no swap, local NVMe for checkpoints/shards, and the NVMe low-latency tuning above.

**My decode numbers differ by a few percent.**
Speculative decoding acceptance varies naturally across prompts and runs (~2–5%). Ensure `DS41_GLOBAL_LOOKUP=0` when comparing cold runs, warm up the OS page cache once after switching TP modes, verify GPU clocks are unlocked (`nvidia-smi -rgc`), and check that `bench/ds41_decode_bench.py` (256 tok, aggregate over wall window) matches the protocol.

**A node hangs or reboots under heavy load.**
GB10 shares unified CPU/GPU memory with no swap by default. Keep other GPU/memory-heavy services off the nodes and align DGX OS / kernel / firmware versions across all nodes.

---

## Documentation

| Document | Contents |
| --- | --- |
| [docs/ds41.md](docs/ds41.md) | DeepSeek-V4.1-Flash (TP3 & TP2): architecture, network, sharding, defaults, settings, performance |
| [docs/ds41-1214.md](docs/ds41-1214.md) | DeepSeek-V4.1-Flash-1214 download, sharding, upgrade, and verification guide |
| [docs/benchmarks.md](docs/benchmarks.md) | Benchmark scripts, protocols, and full per-model reference numbers |
| [docs/release-notes.md](docs/release-notes.md) | Complete version history and release notes (`v0.4.0` and earlier) |
| [docs/deploy.md](docs/deploy.md) | Hardware, installation, model download, 2/3-node setup, troubleshooting |
| [docs/qwen4.md](docs/qwen4.md) | Qwen4-35B-A3B on one node: `E6AH-X6` / `E4AH-X6` recipes, NVMe PLE, benchmarks |
| [docs/build.md](docs/build.md) | Building from source, dependencies, GitHub Actions CI |
| [docs/features.md](docs/features.md) | Engine internals: kernels, speculative decoding, RDMA, memory management |
| [docs/configuration.md](docs/configuration.md) | `spark.env`, profiles, engine and front-end switches |
| [docs/abliteration.md](docs/abliteration.md) | Optional refusal-removal switches (off by default) |

## Models and Licenses

This repository contains code only. Models are downloaded separately and keep their own licenses:

| Model | Source | License |
| --- | --- | --- |
| DeepSeek-V4.1-Flash-1214 | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | MIT (see model card) |
| DeepSeek-V4.1-Flash-1017 | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (`1bae0e10`) | MIT (see model card) |
| Qwen4-35B-A3B FP8 | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | Apache-2.0 |
| Qwen4-35B-A3B `E6AH-X6` / `E4AH-X6` overlays | [fly9i/Qwen4-35B-A3B-FP8-EXL3-6bit-trunk](https://huggingface.co/fly9i/Qwen4-35B-A3B-FP8-EXL3-6bit-trunk), [4bit-trunk](https://huggingface.co/fly9i/Qwen4-35B-A3B-FP8-EXL3-4bit-trunk) | Apache-2.0 |
| Qwen3.8-Flash-Next EXL3 | [turboderp/Qwen3.8-Flash-Next-exl3](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3) (`4.05bpw_h6_ng6`) | Qwen license (see model card) |
*(GLM-5.3-Flash was retired in `v0.4.0`; see the [`v0.3.32`](https://github.com/fly9i/spark-engine/releases/tag/v0.3.32) tag for legacy GLM support.)*

Third-party software used at build or run time is listed in [THIRD_PARTY.md](THIRD_PARTY.md).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`LicenseRef-MITNC-1.0`).
