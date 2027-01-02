![spark-engine](docs/assets/banner-tp3.png)

# spark-engine

[中文](README.zh-CN.md)

A pure-Rust + **CUDA 13.5** (`sm_121`) inference engine for **NVIDIA DGX Spark (GB10, aarch64)** — **zero PyTorch, zero LibTorch, zero ExLlamaV3 C++ build, and zero Python runtime for DeepSeek-V4.1-Flash** — serving two large MoE models from a single unified binary with speculative decoding and 1M-token context:

- **DeepSeek-V4.1-Flash-1214** (official MXFP4/FP8 checkpoint) across **three DGX Sparks (TP3: 100% experts in RAM, 2.0M KV, 8-way concurrency, 14.6K tok/s 32K cold prefill)** or **two DGX Sparks (TP2: lossless `S2` NVMe expert cache, 1.1M KV, 9.7K tok/s 32K cold prefill)**, with built-in pure-Rust multimodal HTTP server (`ds41-http`), DSpark + 63-row pattern & full-history `O(1)` lookup speculative decoding, native encoder resumption + single-image RAM prefix reuse, `io_uring` NVMe Engram streaming, and incremental NVMe prefix cache;
- **Qwen4-35B-A3B** (recommended **`E6AH-X6`** 6-bit trunk / 6-bit routed experts quantized directly from BF16, plus official FP8 and `E4AH-X6`) on **one DGX Spark**, with MTP drafting, deterministic FP8 MoE prefill reduction, NVMe Engram/PLE streaming (`QWEN4_PLE_NVME=1`), NVMe prefix cache (`QWEN_PCACHE=1`), and image/video input ([docs/qwen4.md](docs/qwen4.md)).

*(Qwen3.8-Flash-Next was retired in v0.5.0 — see `v0.4.6` tag for legacy Qwen3.8 support. GLM-5.3-Flash was retired in v0.4.0 — see `v0.3.32` tag.)*

Everything on the hot path is the project's own code — custom Rust tensor & CUDA slab/coalescing allocator (`src/rtorch/`), native `sm_121a` MXFP4/FP8/EXL3 GEMM & MoE kernels, GDN linear-attention and sparse-attention kernels, physically packed FP4 KV, built-in TP2/TP3 topology profiles (`src/ds41/profile.rs` + `engine-rs/profiles/ds41-1214*.env`), N-way RDMA all-reduce, incremental NVMe prefix cache, and the pure-Rust OpenAI-compatible front end (`ds41-http`). One binary runs every model; `start.sh ds41|ds41-tp2|ds41-tp3|qwen4` selects one.

---

[**v0.5.1 release notes**](docs/release-notes.md) · Lower idle CPU use and about one fewer CPU core per node during TP3 decode.

## DeepSeek-V4.1-Flash-1214 Benchmarks (v0.5.0 — Pure Rust + CUDA 13.5)

> All numbers below are measured live end-to-end over HTTP on **DeepSeek-V4.1-Flash-1214** with **100% mathematically lossless** serving (`DS41_PF_LT_WOA=0` official BF16 rounding preserved, `DS41_BATCH_INVARIANT=1`, `DS41_GLOBAL_LOOKUP=0`, default GB10 GPU clocks, zero clock locking, `deferred warm-up` complete). Cold prefill runs with zero prefix-cache hits (32,748 actual tokens for 32K). Reference 32K/decode runs used the full 1214 profile (all pure-code switches are enabled automatically via `engine-rs/profiles/ds41-1214*.env`; optional local ES09 Engram scale indices can be built from your checkpoint with `examples/ds41_pack_engram.rs`).

[Deployment & TP2/TP3 guide](docs/ds41.md) · [1214 upgrade guide](docs/ds41-1214.md) · [Release notes & history](docs/release-notes.md) · [Official weights (HF)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)

| Category | Scenario / Length | Mode / Conc | TP3 (3× DGX Spark, CUDA 13.5) | TP2 (2× DGX Spark, CUDA 13.5) |
| --- | --- | --- | ---: | ---: |
| **Cold Prefill (E2E HTTP)** | `32K` (32,748 tok) | client-calibrated / engine | **14,616 tok/s** (`14,164` engine, TTFT **2,316 ms**, **+34.9%** vs v0.4.4) | **9,667 tok/s** (`9,390` engine, TTFT **3,501 ms**, **+63.8%** vs v0.4.4) |
| **Cold Prefill (E2E HTTP)** | `4K` | client-calibrated | **7,658–7,867 tok/s** (TTFT **597–607 ms**) | **4,587 tok/s** (TTFT **1,002 ms**) |
| **Greedy Decode (`T=0`)** | `prose` (classic single prompt) | `c1` | **89.2 tok/s** (vs 85.0 in v0.4.4) | **55.4 tok/s** (vs 52.3 in v0.4.4) |
| **Greedy Decode (`T=0`)** | `prose-5` (5-prompt diverse avg) | `c1 / c4` | **72.5 / 121.6 tok/s** (`35.2 ms/rd`, **+9.2% / +9.5%** vs v0.4.4) | **49.5 / 82.9 tok/s** (**+18.4% / +21.0%** vs v0.4.4) |
| **Greedy Decode (`T=0`)** | `code` | `c1 / c4` (fixed-order `c4`) | **133.4 / 227.8 tok/s** (**284.4** fixed-order) | **84.2 / 141.8 tok/s** (**197.3** fixed-order) |
| **Greedy Decode (`T=0`)** | `structured` | `c1 / c4` (fixed-order `c4`) | **505.6–516.6 / 516.3 tok/s** (**593.3** fixed-order, **3.2×** vs v0.4.4) | **230.5 / 285.6 tok/s** (**326.9** fixed-order, **2.2×** vs v0.4.4) |
| **Long-Context Agent (45K)** | **`T=1.0` thinking / `T=1.0` code edit / `T=0` copy** | `c1` (`ds41_agent_bench.py`) | **192.5 / 148.6 / 173.8 tok/s** (L0 bit-exact via Gumbel-max) | **70.7 tok/s** (short `COPY_BENCH`) |
| **Resource Capacity** | KV pool / residency / cold load | — | **2.0M tok (`1.83 GiB/rank`) / 100% resident / ~11s load** · 1M max ctx | **1.1M tok (`0.99 GiB/rank`) / S2 NVMe cache / ~15s load** · 1M max ctx |

### Highlights in v0.5.0

- **+35% TP3 & +64% TP2 32K cold prefill (`14,616` & `9,667 tok/s`)**: natural-K resident `W1`/`W3` with 16-tile stripes (`DS41_MX_NATURAL=1`, `DS41_MX_STRIPE=16`), 2-stage Engram pipelining (`DS41_ENGRAM_PIPE=5`) with exact fixed-divisor indexing (`DS41_ENGRAM_FIXED=1`), `TOA` halo/pair/Q8/RoPE fusions, `G12` grouped projections, `DS41_PREFILL_CHUNK_IDLE=32768`, and official BF16 `WO_A` rounding preserved before FP8 `WO_B` (`DS41_PF_LT_WOA=0`).
- **3.2× structured decode (`506–517 tok/s` TP3 `c1`, `593` fixed-order `c4`) & faster prose/code (`89.2 / 133.4` TP3, `55.4 / 84.2` TP2)**: 63-row polynomial pattern drafting (`DS41_PATTERN_DRAFT=63`), decoder MXFP4 weight reuse (`DS41_MX_X8_REUSE=1`), coalesced column-reduced mHC (`DS41_HC_COLUMNS=1`, `DS41_HC_PAIRED=1`), C7 neighbor block layout (`DS41_C7=5`, `DS41_C7_NEIGHBOR=1`), wide RDMA wire framing (`DS41_ARN_WIRE=wide`), and `PACK6` exact-certificate head screening (`DS41_HEAD_PACK6=1`).
- **Native encoder resumption, active prefix sharing & single-image RAM reuse**: 4-frame RAM snapshot bank (`DS41_PROMPT_SNAPSHOT=fit4`), live active-prefix sharing (`DS41_SHARE_ACTIVE=1`), in-memory fork handoff (`DS41_RESTORE_FORK=1`), and single-image RAM prefix & interior boundary reuse (`DS41_IMAGE_SNAPSHOT=1`, `pic.end() >= 128`, exact RGB pixel + geometry verification, KV lease-eviction donor protection, concurrent disk-write fencing, RAM-only image continuations). Set `DS41_STRICT_PREFIX=1` to disable cross-question image reuse for strict audit runs.
- **TP2 cold-expert cache overhaul**: staged arena (`DS41_EXPERT_STAGE_ARENA=1`), 12-layer bridge carry (`DS41_EXPERT_BRIDGE=72`), ordered scan scheduling, 8-wave async verify prefetch, and gap-priced advisory scheduling — lifting TP2 32K prefill `5.9K -> 9.7K` and `prose-5 c1` `41.8 -> 49.5 tok/s`.
- **Qwen4 hardening & Qwen3.8 retirement**: Qwen4 keeps all three BF16 prefill activation terms, reduces FP8 prefill MoE contributions in deterministic routing order, fixes high-rank strided copies for image/video patchify, and validates checkpoint geometry before touching CUDA. Retired Qwen3.8-Flash-Next (use `v0.4.6` for legacy Qwen3.8) and obsolete serving options.
- **Topology-aware shutdown & `ds41_pack_engram` example**: `stop-ds41.sh` detects the active TP topology and warns cleanly on unreachable rank 2 during TP2 fallback; `examples/ds41_pack_engram.rs` builds verified ES09 Engram scale indices locally from official checkpoints.

> **Note on `DS41_GLOBAL_LOOKUP`**: `v0.5.0` defaults `DS41_GLOBAL_LOOKUP=0` in `profiles/ds41-1214.env` for clean multi-tenant timing isolation and reproducible cold benchmarks. Set `DS41_GLOBAL_LOOKUP=1` in `spark.env` for cross-request n-gram drafting on single-user clusters.

---

## All Models at a Glance

| | **DeepSeek-V4.1-Flash-1214** | **Qwen4-35B-A3B (`E6AH-X6` / FP8)** |
| --- | --- | --- |
| Hardware | 3× DGX Spark (TP3) or 2× (TP2) | 1× DGX Spark |
| Architecture | 40L (20 enc + 20 dec): compressed sparse attn + hierarchical indexer, 384-expert top-6 MoE, Engram n-gram, mHC | 40L hybrid GDN + QSA sparse attn, 256-expert MoE, PLE n-gram |
| **Decode — prose, greedy** (`c1 / c4`) | TP3 **89.2** (`prose-5` **72.5 / 121.6**) · TP2 **55.4** (`prose-5` **49.5 / 82.9**) tok/s | `E6AH-X6` **96.9 / 193.1** · FP8 **75.2 / 152.0** tok/s |
| **Decode — structured, greedy** (`c1 / c4`) | TP3 **505.6–516.6 / 516.3** (`593.3` fixed) · TP2 **230.5 / 285.6** tok/s | `E6AH-X6` **138.5 / 257.4** · FP8 **103.3 / 201.2** tok/s |
| **Prefill (cold, served 32K)** | TP3 **14,616** (engine **14,164**) · TP2 **9,667** (engine **9,390**) tok/s | `E6AH-X6` **3,139–3,389** · FP8 **3,078–3,280** tok/s (4K–64K) |
| **Max context / KV pool** | **1M** (TP3 **2.0M** pool · TP2 **1.1M** pool) | **1M** (on-demand KV) |
| **Startup (cold)** | **~11 s** (TP3) / **~15 s** (TP2 w/ hot seed) | **6.3–7.3 s** |
| Speculative decoding | DSpark + 63-row pattern + full-history `T=1.0`/`T=0` hash lookup | Native MTP + prompt lookup |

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

| Component | DeepSeek-V4.1-Flash | Qwen4-35B-A3B |
| --- | --- | --- |
| Routed experts | official **MXFP4** (E2M1 + E8M0/32) | official FP8 128×128 (or EXL3 6 bpw) |
| Dense weights (prefill) | official FP8 (32×32) / BF16 (`WO_A` BF16 rounding preserved) | BF16 (or EXL3 6/4-bit) |
| Dense weights (decode) | official FP8 / BF16 block-scaled GEMV | lossless C12 grouped GEMV |
| **KV cache** | official **physically packed FP4** global + FP8 128-tok window | FP16 |
| Output head | BF16 (`PACK6` coarse verify w/ exact certificate; FP4 draft only) | BF16 (FP8 coarse w/ exact certificate) |

Precision classes: **L0** bitwise-identical, **L1** rounding-level (not worse than FP32 ref), **L2** drafter-only (target model stays lossless), **L3** lossy by design.

### Context Length & Concurrency

| | DeepSeek-V4.1-Flash (TP3 / TP2) | Qwen4-35B-A3B |
| --- | --- | --- |
| Max context | **1,048,576 tokens** | **1,048,576 tokens** |
| KV pool memory | **TP3: 2.0M tok (~1.83 GiB/rank)** · **TP2: 1.1M tok (~0.99 GiB/rank)** | on-demand granular pool |
| Default concurrency | **8** (TP3) / **4** (TP2) | **8** |
| Batched speculative verify | yes (up to **8** on TP3 w/ 64-row batch invariance; **4** on TP2) | yes (up to 8) |
| Prefix reuse | RAM snapshots (`fit4`) + active prefix sharing + single-image RAM reuse + NVMe cache (`DS41_PCACHE`) | in-memory + NVMe cache (`QWEN_PCACHE`) |

---

## What This Project Is

- **Written specifically for DGX Spark (GB10 / sm_121).** Custom CUDA kernels target sm_121 shared-memory and register limits (zero stack spills on hot decode paths), use native block-scaled MXFP4/FP8 Tensor Core MMA, capture every decode/verify shape in CUDA graphs, and size pools against unified-memory `MemAvailable`.
- **2- and 3-node tensor parallelism over ConnectX-7 RoCE.** Custom N-way RDMA all-reduce / reduce-scatter / all-gather over direct subnet-paired links (fixed summation order, 12–50 µs, BF16 wire decode combine, no NCCL group required for DS41).
- **Unified multi-model engine & serving stack.** Shared OpenAI-compatible HTTP API (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/tokenize`, `/detokenize`, `/health`, Prometheus `/metrics`), tool calling, reasoning effort split, image/video input, CUDA VMM grow-in-place KV pool, and persistent NVMe prefix cache.
- **Mathematically lossless first.** DeepSeek-V4.1-Flash runs official MXFP4/FP8 weights unchanged — including lossless 2-bit `S2` scale compression and `io_uring` cold-expert streaming on 2-node TP2 — with strict batch invariance (`DS41_BATCH_INVARIANT=1`) and pre-warmup cross-rank config verification.

---

## Quick Start (Release Binary)

Requirements: NVIDIA DGX Spark (GB10) with DGX OS / Ubuntu 24.04, NVIDIA driver with CUDA 13.5 runtime (`580.178.04+`), and `libibverbs`.
**Zero PyTorch / LibTorch required** (and **zero Python required at serving time for DeepSeek-V4.1-Flash** — `spark-engine ds41-http` is a single pure-Rust binary). DeepSeek-V4.1-Flash runs on **three** (TP3) or **two** (TP2) ConnectX-7-linked Sparks; Qwen4 runs on one (using lightweight Python front-end packages, no PyTorch). Full guides: [docs/deploy.md](docs/deploy.md), [docs/ds41.md](docs/ds41.md), [docs/ds41-1214.md](docs/ds41-1214.md).

```bash
# 1. Install the release archive (same path on every node for multi-node models)
sudo mkdir -p /opt/spark-engine && cd /opt/spark-engine
curl -fL https://github.com/fly9i/spark-engine/releases/download/v0.5.1/spark-engine-v0.5.1-linux-aarch64-cu135-sm121.tar.gz \
  | sudo tar xz --strip-components=1

# 2. Optional lightweight Python venv (NO PyTorch — only for Qwen4 front-end, model download, or Engram hash export)
python3.12 -m venv .venv
.venv/bin/pip install jinja2 tokenizers numpy pillow av tiktoken sympy "huggingface_hub[cli]"

# 3. Download a model (read its license first)
PATH=$PWD/.venv/bin:$PATH scripts/download-models.sh ds41-1214 /models   # or: qwen4, ds41 (1017)

# 4. Configure and start (ds41 needs one-time sharding per docs/ds41-1214.md; TP2/TP3 profiles are built in)
cp spark.env.example spark.env && $EDITOR spark.env
engine-rs/serve/start.sh ds41            # or: ds41-tp2 / ds41-tp3 / qwen4

curl http://localhost:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":200}'
```

Versioned release archives (e.g. `spark-engine-v0.5.1-linux-aarch64-cu135-sm121.tar.gz`) are published on the [Releases page](https://github.com/fly9i/spark-engine/releases).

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
| [docs/release-notes.md](docs/release-notes.md) | Complete version history and release notes (`v0.5.1` and earlier) |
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
*(Qwen3.8-Flash-Next was retired in `v0.5.0` — see [`v0.4.6`](https://github.com/fly9i/spark-engine/releases/tag/v0.4.6). GLM-5.3-Flash was retired in `v0.4.0` — see [`v0.3.32`](https://github.com/fly9i/spark-engine/releases/tag/v0.3.32).)*

Third-party software used at build or run time is listed in [THIRD_PARTY.md](THIRD_PARTY.md).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`LicenseRef-MITNC-1.0`).
