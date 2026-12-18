![spark-engine](docs/assets/banner-tp3.png)

# spark-engine

[中文](README.zh-CN.md)

A from-scratch inference engine for **NVIDIA DGX Spark (GB10, aarch64, CUDA 13 / sm_121)** that serves four large MoE
models through one OpenAI-compatible API, with speculative decoding and 1M-token context:

- **DeepSeek-V4.1-Flash** (official MXFP4/FP8 checkpoints, **`-1214`** default and `-1017`) across **three DGX Sparks (TP3, 100% experts in RAM, 3.0M KV, 8-way concurrency)** or **two DGX Sparks (TP2, lossless `S2` NVMe expert cache with 69.3% hot residency, 1.1M KV)**, with DSpark speculative decoding, `io_uring` NVMe Engram streaming, and image input;
- **Qwen4-35B-A3B** (recommended **`E6AH-X6`** 6-bit trunk / 6-bit routed experts quantized directly from BF16, plus official FP8 and `E4AH-X6`) on **one DGX Spark**, with MTP drafting, NVMe Engram/PLE streaming (`QWEN4_PLE_NVME=1`), NVMe prefix cache (`QWEN_PCACHE=1`), and image/video input ([docs/qwen4.md](docs/qwen4.md));
- **Qwen3.8-Flash-Next** (EXL3 4-bit) on **one DGX Spark**, with native MTP drafting, image/video input, and the full hybrid stack;
- **GLM-5.3-Flash** (EXL3 4-bit / SPX1 V1.1) across **two or three DGX Sparks** (tensor parallel over ConnectX-7 RoCE links), with the DFlash2 drafter.

Everything on the hot path is the project's own code — MXFP4/FP8/EXL3 GEMM & MoE kernels, GDN/KDA linear-attention and sparse-attention kernels, physically packed FP4 KV, the speculative-decoding state machine, N-way RDMA all-reduce, NVMe prefix cache, and the OpenAI-compatible front end. One binary runs every model; `start.sh ds41|ds41-tp2|ds41-tp3|qwen4|qwen|glm|glm3` selects one.

---

## DeepSeek-V4.1-Flash-1214 Benchmarks (v0.3.32)

> **Major lossless speed optimizations for DeepSeek-V4.1-Flash (TP3 & TP2) are now largely complete.**
> All numbers below are measured live over HTTP on **DeepSeek-V4.1-Flash-1214** with **lossless defaults** (`DS41_GLOBAL_LOOKUP=0`, 256 completion tokens for decode, 2-rep median cold prefill with zero prefix-cache hits, default GB10 GPU clocks).

[Deployment & TP2/TP3 guide](docs/ds41.md) · [1214 upgrade guide](docs/ds41-1214.md) · [Release notes & history](docs/release-notes.md) · [Official weights (HF)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)

| Category | Scenario / Length | Mode / Conc | TP3 (3× DGX Spark) | TP2 (2× DGX Spark) |
| --- | --- | --- | ---: | ---: |
| **Cold Prefill (no cache)** | `8K` (8,172 tok) | 2-rep median | **6,916 tok/s** (TTFT 1,258 ms) | **3,320 tok/s** (TTFT 2,580 ms) |
| **Cold Prefill (no cache)** | `16K` (16,364 tok) | 2-rep median | **7,540 tok/s** (TTFT 2,248 ms) | **4,465 tok/s** (TTFT 3,784 ms) |
| **Cold Prefill (no cache)** | `32K` (32,748 tok) | 2-rep median | **7,695 tok/s** (TTFT 4,333 ms) | **4,922 tok/s** (TTFT 6,773 ms) |
| **Cold Prefill (no cache)** | `64K` (65,516 tok) | 2-rep median | **7,638 tok/s** (TTFT 8,656 ms) | **5,042 tok/s** (TTFT 13,114 ms) |
| **Greedy Decode (`T=0`)** | `prose` | `c1 / c2 / c4` | **83.1 / 110.2 / 138.8 tok/s** | **54.0 / 64.3 / 88.9 tok/s** |
| **Greedy Decode (`T=0`)** | `structured` | `c1 / c2 / c4` | **154.8 / 218.9 / 280.1 tok/s** | **105.5 / 156.5 / 201.1 tok/s** |
| **Greedy Decode (`T=0`)** | `code` | `c1 / c2 / c4` | **127.5 / 162.4 / 203.9 tok/s** | **79.5 / 101.3 / 117.4 tok/s** |
| **Greedy Decode (`T=0`)** | `zh_prose` | `c1` | **57.6 tok/s** (up to 59.5 w/ tree verify) | **33.7 tok/s** |
| **Greedy Decode (`T=0`)** | `story` | `c1` | **51.4 tok/s** | **32.2 tok/s** |
| **Greedy Decode (`T=0`)** | `qa` | `c1` | **57.7 tok/s** | **37.1 tok/s** |
| **Greedy Decode (`T=0`)** | `COPY_BENCH` | `c1` | **126.2 tok/s** | **70.7 tok/s** |
| **Sampled Decode (`T=1.0`)** | `prose / code / zh_prose / qa` | `c1` | **75.8 / 122.1 / 51.5 / 59.3 tok/s** | **48.9 / 71.3 / 31.5 / 32.7 tok/s** |
| **Sampled Decode (`T=0.7`)** | `prose / code / zh_prose / qa` | `c1` | **76.3 / 121.3 / 54.1 / 59.8 tok/s** | — |
| **Resource Capacity** | KV pool / hot-expert residency | — | **3.0M tok / 100% resident** | **1.1M tok / 69.3% (10,647 slots, 96.53% hit)** |

### Highlights in v0.3.32

- **8-way concurrency & 64-row batch-invariant verify on TP3**: `DS41_SERVE_STORES=8`, `DS41_SPEC_MAX_BATCH=8`, `DS41_INV_ROWS=64`, and `DS41_SPEC_ROW_STEP_MS=12`, alongside `DS41_CHAIN2_MIN_P=0.82` / `MAX_D=10` / `MAX_BATCH=2` and early Engram gather overlap (`DS41_ENGRAM_EARLY=1`).
- **TP2 hot-expert residency & drafter tuning**: `DS41_EXPERT_CACHE_HEADROOM_GB=9.0` (~69.3% / **10,647 slots**, **96.53%** hit rate) with a refreshed multi-domain `hot_experts_1214.bin` seed, draft-only MXFP4 Markov head & MTP `main_proj` (`DS41_MARKOV_FP4=1`, `DS41_MTP_MAIN_PROJ_FP4=1`), calibrated `DS41_SPEC_COST=41.5,2.0,5.3`, and `scan_resist` protection preventing 64K prefill scans from polluting `hot_experts.bin`.
- **Unified lossless prefill & lookup acceleration (TP3 & TP2)**: `O_DIRECT` `io_uring` Engram gather (`DS41_ENGRAM_URING=1`), `O(1)` incremental n-gram lookup index (`DS41_LOOKUP_FASTPATH=1`), BF16 MoE down-pair prefill intermediate (`DS41_MOE_PAIR_BF16=1`), and guarded prefill workspace retention (`DS41_MEM_KEEP_PREFILL=1`) on both topologies.
- **Serving responsiveness & memory safety**: non-blocking vision preprocessing and prefix-cache writes, on-demand KV pool growth with preemption/pressure Prometheus metrics, and a 34-field pre-warmup rank config consistency guard with an all-rank ACK barrier (`80/80` unit tests passing).

> **Note on `DS41_GLOBAL_LOOKUP`**: cross-request n-gram lookup is enabled by default for single-user / small-team Spark clusters (outputs remain 100% bit-exact because the main model verifies every draft). Set `DS41_GLOBAL_LOOKUP=0` for strict multi-tenant timing isolation or clean cold-prompt benchmarks (used for the table above).

---

## All Models at a Glance

| | **DeepSeek-V4.1-Flash-1214** | **Qwen4-35B-A3B (`E6AH-X6` / FP8)** | **Qwen3.8-Flash-Next** | **GLM-5.3-Flash** |
| --- | --- | --- | --- | --- |
| Hardware | 3× DGX Spark (TP3) or 2× (TP2) | 1× DGX Spark | 1× DGX Spark | 2× DGX Spark (TP2); 3× also supported |
| Architecture | 40L (20 enc + 20 dec): compressed sparse attn + hierarchical indexer, 384-expert top-6 MoE, Engram n-gram, mHC | 40L hybrid GDN + QSA sparse attn, 256-expert MoE, PLE n-gram | 48L hybrid GDN + QSA sparse attn, 512-expert top-10 MoE, per-layer n-gram | 45L hybrid KDA linear-attn + MLA/DSA sparse-attn, 288-expert MoE |
| **Decode — prose, greedy** (`c1 / c4`) | TP3 **83.1 / 138.8** · TP2 **54.0 / 88.9** tok/s | `E6AH-X6` **96.9 / 193.1** · FP8 **75.2 / 152.0** tok/s | **68.4 / 139.2 tok/s** | **52.9 / 82.9 tok/s** |
| **Decode — structured, greedy** (`c1 / c4`) | TP3 **154.8 / 280.1** · TP2 **105.5 / 201.1** tok/s | `E6AH-X6` **138.5 / 257.4** · FP8 **103.3 / 201.2** tok/s | **157.8 / 310.3 tok/s** | **92.5 / 168.0 tok/s** |
| **Prefill (cold, served)** | TP3 **6,916–7,695** · TP2 **3,320–5,042** tok/s (8K–64K) | `E6AH-X6` **3,139–3,389** · FP8 **3,078–3,280** tok/s (4K–64K) | **~2,000 tok/s** (13K–77K) | **~1,560 tok/s** (10K–55K) |
| **Max context / KV pool** | **1M** (TP3 **3.0M** pool · TP2 **1.1M** pool) | **1M** (on-demand KV) | **1M** (YaRN > 262K) | **1M** |
| **Startup (cold)** | ~16 s (TP3) / ~25 s (TP2 w/ hot seed) | ~18 s | ~19 s | ~33 s |
| Speculative decoding | DSpark (3 draft stages) + prompt/global lookup | Native MTP + prompt lookup | Native MTP + prompt lookup | DFlash2 drafter + prompt lookup |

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

| Component | DeepSeek-V4.1-Flash | Qwen4-35B-A3B | Qwen3.8-Flash-Next | GLM-5.3-Flash |
| --- | --- | --- | --- | --- |
| Routed experts | official **MXFP4** (E2M1 + E8M0/32) | official FP8 128×128 (or EXL3 6 bpw) | EXL3 **4.05 bpw** (mul1) | EXL3 **4 bpw** (mcg) / SPX1 |
| Dense weights (prefill) | official FP8 (32×32) / BF16 | BF16 (or EXL3 6/4-bit) | FP16 | FP16 |
| Dense weights (decode) | official FP8 / BF16 block-scaled GEMV | lossless C12 grouped GEMV | FP16 (Q8 optional) | **Q8** (lossless C12 optional) |
| **KV cache** | official **physically packed FP4** global + FP8 128-tok window | FP16 | **FP8** (e4m3) | **FP8** (e4m3) |
| Output head | BF16 (FP8 coarse verify w/ exact certificate; FP4 draft only) | BF16 (FP8 coarse w/ exact certificate) | 6 bpw | FP16 |

Precision classes: **L0** bitwise-identical, **L1** rounding-level (not worse than FP32 ref), **L2** drafter-only (target model stays lossless), **L3** lossy by design.

### Context Length & Concurrency

| | DeepSeek-V4.1-Flash (TP3 / TP2) | Qwen4-35B-A3B | Qwen3.8-Flash-Next | GLM-5.3-Flash |
| --- | --- | --- | --- | --- |
| Max context | **1,048,576 tokens** | **1,048,576 tokens** | **1,048,576 tokens** | **1,048,576 tokens** |
| KV pool memory | **TP3: 3.0M tok (~2.69 GiB/rank)** · **TP2: 1.1M tok (~0.99 GiB/rank)** | on-demand granular pool | ~14.0 GiB (12 sparse-attn + MTP) | ~7.05 GiB/node (11 MLA layers) |
| Default concurrency | **8** (TP3) / **4** (TP2) | **8** | **8** | **4** |
| Batched speculative verify | yes (up to **8** on TP3 w/ 64-row batch invariance; **4** on TP2) | yes (up to 8) | yes (up to 8) | yes (up to 4) |
| Prefix reuse | in-memory + NVMe cache (`DS41_PCACHE`, 512/2048-tok checkpoints) | in-memory + NVMe cache (`QWEN_PCACHE`) | prompt checkpoints + NVMe cache | in-memory + NVMe cache (`GLM53_PCACHE`) |

---

## What This Project Is

- **Written specifically for DGX Spark (GB10 / sm_121).** Custom CUDA kernels target sm_121 shared-memory and register limits (zero stack spills on hot decode paths), use native block-scaled MXFP4/FP8 Tensor Core MMA, capture every decode/verify shape in CUDA graphs, and size pools against unified-memory `MemAvailable`.
- **2- and 3-node tensor parallelism over ConnectX-7 RoCE.** Custom N-way RDMA all-reduce / reduce-scatter / all-gather over direct subnet-paired links (fixed summation order, 12–50 µs, BF16 wire decode combine, no NCCL group required for DS41).
- **Unified multi-model engine & serving stack.** Shared OpenAI-compatible HTTP API (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/tokenize`, `/detokenize`, `/health`, Prometheus `/metrics`), tool calling, reasoning effort split, image/video input, CUDA VMM grow-in-place KV pool, and persistent NVMe prefix cache.
- **Mathematically lossless first.** DeepSeek-V4.1-Flash runs official MXFP4/FP8 weights unchanged — including lossless 2-bit `S2` scale compression and `io_uring` cold-expert streaming on 2-node TP2 — with strict batch invariance (`DS41_BATCH_INVARIANT=1`) and pre-warmup cross-rank config verification.

---

## Quick Start (Release Binary)

Requirements: NVIDIA DGX Spark (GB10) with DGX OS / Ubuntu 24.04, NVIDIA driver with CUDA 13 support, Python 3.12.
DeepSeek-V4.1-Flash runs on **three** (TP3) or **two** (TP2) ConnectX-7-linked Sparks; GLM-5.3-Flash runs on two or three; Qwen4 and Qwen3.8 run on one. Full guides: [docs/deploy.md](docs/deploy.md), [docs/ds41.md](docs/ds41.md), [docs/ds41-1214.md](docs/ds41-1214.md).

```bash
# 1. Install the release archive (same path on every node for multi-node models)
sudo mkdir -p /opt/spark-engine && cd /opt/spark-engine
curl -L https://github.com/fly9i/spark-engine/releases/latest/download/spark-engine-linux-aarch64-cu130-sm121.tar.gz \
  | sudo tar xz --strip-components=1

# 2. Python environment: PyTorch 2.13 (CUDA 13.0) + front-end packages
python3.12 -m venv .venv
.venv/bin/pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install jinja2 tokenizers numpy pillow av tiktoken sympy "huggingface_hub[cli]"

# 3. Download a model (read its license first)
PATH=$PWD/.venv/bin:$PATH scripts/download-models.sh ds41-1214 /models   # or: qwen4, qwen, glm, ds41 (1017)

# 4. Configure and start (ds41 needs one-time sharding per docs/ds41-1214.md)
cp spark.env.example spark.env && $EDITOR spark.env
engine-rs/serve/start.sh ds41            # or: ds41-tp2 / ds41-tp3 / qwen4 / qwen / glm / glm3

curl http://localhost:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":200}'
```

Versioned release archives (e.g. `spark-engine-v0.3.32-linux-aarch64-cu130-sm121.tar.gz`) are published on the [Releases page](https://github.com/fly9i/spark-engine/releases).

## Build from Source

See [docs/build.md](docs/build.md). Requires CUDA 13.0 toolkit, Rust, and Python 3.12 with PyTorch 2.13 (`cu130`):

```bash
scripts/fetch-deps.sh                                   # pinned third-party sources (torch-sys, NCCL header)
PYTHON=.venv/bin/python scripts/build-exllamav3.sh      # EXL3 GEMM library from exllamav3 v1.4.9 (MIT)
export LIBTORCH=$(.venv/bin/python -c 'import torch, os; print(os.path.dirname(torch.__file__))')
cd engine-rs && cargo build --release                   # -> engine-rs/target/release/spark-engine
```

GitHub Actions builds on an `ubuntu-24.04-arm` runner for version tags (and manual workflow runs) and publishes the release archives.

---

## Test System & Recommended NVMe Tuning

Reference benchmarks in this repository were measured on three identical DGX Sparks (GB10, 128 GB unified memory, default GPU clocks ~2.43–2.53 GHz under load, no throttling):

| Component | Version |
| --- | --- |
| DGX OS (`dgx-release`) / Kernel | `7.6.0` / `7.0.0-1019-nvidia` |
| NVIDIA driver / CUDA toolkit | `580.178.04` / `13.0.3` |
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
| [docs/release-notes.md](docs/release-notes.md) | Complete version history and release notes (`v0.3.32` and earlier) |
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
| GLM-5.3-Flash EXL3 4 bpw | [brandonmusic/GLM-5.3-Flash-tr3-4bpw](https://huggingface.co/brandonmusic/GLM-5.3-Flash-tr3-4bpw) | see model card |
| GLM-5.3-Flash SPX1 V1.1 | [fly9i/GLM-5.3-Flash-SPX1-V1.1](https://huggingface.co/fly9i/GLM-5.3-Flash-SPX1-V1.1) | see model card |
| DFlash2 drafter for GLM | [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) | **CC BY-NC-ND 4.0 (non-commercial)** |

Third-party software used at build or run time is listed in [THIRD_PARTY.md](THIRD_PARTY.md).

## License

[MIT](LICENSE).
