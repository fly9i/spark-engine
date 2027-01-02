# spark-engine v0.5.1

This patch reduces CPU use during idle periods and DeepSeek-V4.1-Flash-1214 decoding on DGX Spark. It keeps the existing model weights, serving profiles and RDMA thread affinity.

## CPU use on three Sparks

- Idle RDMA workers can sleep after 50 ms without traffic when the server is waiting for input and the transfer queue is clear. A new request wakes them. During active transfers the two workers still poll on Cortex-A725 cores 14 and 13 by default.
- TP3 reuses a 4 KiB pinned buffer and a blocking CUDA event for small result packets. The serving thread can sleep while the GPU finishes. Larger packets use the existing readback path.

In a four-run A/B/B/A comparison of the previous and updated deployments, single-stream decode used **3.00 → 2.02 CPU cores per node**. Idle engine CPU use fell from **3.10% to 0.10%** of one core. These are whole-engine observations on three GB10 nodes.

| HTTP workload | Before | After |
| --- | ---: | ---: |
| Five prose prompts, single stream | 72.77 tok/s | 72.34 tok/s |
| Four prose streams, aggregate | 121.39 tok/s | 122.08 tok/s |
| Cold 32K prompt, time to first token | 2.311 s | 2.307 s |

Four-stream time to first token varied with prefix hits. The isolated runs averaged 178 ms before and 277 ms after. A separate serving-endpoint check averaged 276 ms before and 268 ms after.

## Other DeepSeek changes

Selected updates from #31, #32, #33, #34 and #35 improve how the engine handles prefix restores, MXFP4 indexing, speculative attention, distributed Engram reads and batched compression. Prefix restore readiness now travels over the host control channel. The engine also tries to raise its soft file descriptor limit up to 65,536 within the system hard limit.

## Verification and upgrade

Both candidate runs matched all 33 reference output checks, including cold prompts, concurrency, seeded sampling and prefix reuse. The 56,277-token aging check and image reuse checks passed. TP2 passed startup preflight. The performance figures above are for TP3.

Install the same Linux AArch64 archive on each node. Check the download with the adjacent `.sha256` file. The binary identity is part of the on-disk prefix cache key, so existing cache entries will be cold after the upgrade.

[Full changes since v0.5.0](https://github.com/fly9i/spark-engine/compare/v0.5.0...v0.5.1)

---

# spark-engine v0.5.0

Pure-Rust + CUDA 13.5 single-binary release for NVIDIA DGX Spark (GB10, `sm_121` / `sm_121a`) with zero PyTorch / LibTorch / Python runtime dependencies for DeepSeek-V4.1-Flash.

## Highlights

### DeepSeek-V4.1-Flash-1214: +35% TP3 & +64% TP2 Cold Prefill, 3.2× Structured Decode (100% Lossless)
- **Cold Prefill (32K, 32,748 tok, 0% prefix hits, E2E HTTP)**:
  - **TP3 (3× DGX Spark)**: **14,616 tok/s** client-calibrated (**14,164 tok/s** engine, TTFT **2,316 ms**, **+34.9%** vs v0.4.4's `10,837 tok/s`)
  - **TP2 (2× DGX Spark, S2 NVMe cache)**: **9,667 tok/s** client-calibrated (**9,390 tok/s** engine, TTFT **3,501 ms**, **+63.8%** vs v0.4.4's `5,903 tok/s`)
  - **4K cold prefill**: TP3 **7,658–7,867 tok/s** (TTFT 597–607 ms) · TP2 **4,587 tok/s** (TTFT 1,002 ms)
- **Greedy Decode (`T=0`, `DS41_GLOBAL_LOOKUP=0`, 256 tok)**:
  - **TP3**: `prose` classic **89.2 tok/s** · `prose-5` **72.5 / 121.6 tok/s** (`c1 / c4`, `35.2 ms/rd`) · `code` **133.4 / 227.8 tok/s** (`284.4` fixed-order `c4`) · `structured` **505.6–516.6 / 516.3 tok/s** (`593.3` fixed-order `c4`, **3.2×** vs v0.4.4)
  - **TP2**: `prose` classic **55.4 tok/s** · `prose-5` **49.5 / 82.9 tok/s** (`c1 / c4`) · `code` **84.2 / 141.8 tok/s** (`197.3` fixed-order `c4`) · `structured` **230.5 / 285.6 tok/s** (`326.9` fixed-order `c4`, **2.2×** vs v0.4.4)
- **Prefill & Decode Kernel Upgrades**:
  - Natural-K resident MXFP4 `W1`/`W3` with 16-tile stripes (`DS41_MX_NATURAL=1`, `DS41_MX_STRIPE=16`), decoder weight reuse (`DS41_MX_X8_REUSE=1`), `S1` W2 scale folding, and official `WO_A` BF16 rounding enforced before FP8 `WO_B` (`DS41_PF_LT_WOA=0`).
  - Coalesced column-reduced mHC (`DS41_HC_COLUMNS=1`, `DS41_HC_PAIRED=1`), C7 neighbor block layout (`DS41_C7=5`, `DS41_C7_NEIGHBOR=1`), `G12` grouped projections (`shim/ds41_g12.cu`), wide RDMA wire framing (`DS41_ARN_WIRE=wide`), `TOA` halo/pair/Q8/RoPE fusions, and exact-certificate `PACK6` head screening (`DS41_HEAD_PACK6=1`).
  - 63-row polynomial pattern drafting (`DS41_PATTERN_DRAFT=63`, `DS41_PATTERN_BATCH=4`), tiered/keyed lookup rewrites, and exact fixed-divisor Engram hashing (`DS41_ENGRAM_FIXED=1`) with two-window pipelining (`DS41_ENGRAM_PIPE=5`).
  - TP2 cold-expert cache overhaul: staged arena (`DS41_EXPERT_STAGE_ARENA=1`), 12-layer bridge carry (`DS41_EXPERT_BRIDGE=72`), ordered scan scheduling, and 8-wave async verify prefetch.
  - Added `engine-rs/profiles/ds41-1214{,-tp3,-tp2}.env` (automatically sourced by `ds41-rank.sh`, overridable via `spark.env` or `DS41_LEGACY_PROFILE=1`) and `engine-rs/examples/ds41_pack_engram.rs` to build verified ES09 Engram scale indices locally from official checkpoints.

### Native Encoder Resumption, Active Prefix Sharing & Single-Image RAM Reuse
- 4-frame RAM prompt snapshot bank (`DS41_PROMPT_SNAPSHOT=fit4`), active in-flight prefix sharing (`DS41_SHARE_ACTIVE=1`), in-memory fork handoff (`DS41_RESTORE_FORK=1`), and stable prefill boundaries (`DS41_STABLE_PREFILL=1`, `DS41_PREFILL_CHUNK_IDLE=32768`).
- Single-image RAM prefix & interior boundary reuse (`DS41_IMAGE_SNAPSHOT=1`, `pic.end() >= 128` within the first chunk): verifies exact RGB pixels and geometry before reuse, protects visual donor slots under KV lease-eviction pressure, fences concurrent async `pcache` disk writes across all ranks, and keeps `image_ram` continuations strictly RAM-only.
- Added `DS41_STRICT_PREFIX=1` to disable cross-question image reuse for strict audit runs, and bound persisted prefix caches to every TP rank's verified input generation.

### Qwen4-35B-A3B Hardening & Qwen3.8 Retirement
- Qwen4 retains all three BF16 prefill activation terms, reduces FP8 prefill MoE outputs in deterministic routing order, slices high-rank strided copies cleanly for image/video patchify (`src/rtorch/layout.rs`), validates checkpoint geometry before touching CUDA, and runs standalone `qwen4_server.py` / `mm_qwen4.py`.
- Retired **Qwen3.8-Flash-Next** (`qwen_server.py`, `mm_qwen.py`, `start-qwen.sh`, `stop-qwen.sh`, `assets/qwen38/`) and retired obsolete DS41 serving options (`DS41_WEIGHTS`, `DS41_PROMPT_LOG_DIR`, `DS41_HC_TF32`, `DS41_WO_A_ACT`, `DS41_TURN_TOKEN`, `DS41_INV_CNT`, `DS41_DEBUG_ROWS`). See tag `v0.4.6` for legacy Qwen3.8 support.
- Topology-aware `stop-ds41.sh` detects the active TP world and warns clearly if rank 2 SSH is unreachable during a TP2 fallback.

## Verification
- Verified live on 3× and 2× NVIDIA DGX Spark (GB10, CUDA 13.5): full 129,280-vocab cross-rank verification (107 verify rounds, 1,955 state records/rank), 20-prompt + 9 long-context (up to 79,855 tok) exact output/hit parity, `ds41_aging_guard.py` (0.00% host plan CPU, <1.8% drift), `ds41_vision_e2e.py boundary` (10/10), and tight-KV (`22,528` tok, 6 stores) + concurrent NVMe `pcache` write (452 MB / 71 files per rank) multi-node single-image stress test (0 errors/panics across all 3 ranks, 100% exact answers and 1-pixel mutation isolation).

---

# spark-engine v0.4.6

Pure-Rust + CUDA 13.5 single-binary release for NVIDIA DGX Spark (GB10, `sm_121` / `sm_121a`) with zero PyTorch / LibTorch / Python runtime dependencies.

## Highlights

### Fix: Distributed Engram Cache Link Selection on Arbitrary Subnets (#30)
- Replaced hardcoded IP-prefix guessing (`172.16.*` / `10.*`) in `local_ipv4s()` (`engine-rs/src/ds41/engram_dist.rs`) with Linux `sysfs` interface-attribute tiering:
  - **Tier 0**: RDMA / ConnectX / IPoIB interfaces (discovered via `/sys/class/infiniband/*/ports/*/gid_attrs/ndevs/*`, `/sys/class/net/<dev>/device/infiniband`, IPoIB `type == 32`, and VLAN/bond `lower_*` links) — regardless of whether links use `192.168.x.x`, `172.16.x.x`, or `10.x.x.x`.
  - **Tier 1**: High-speed wired interfaces (`>= 10 Gbps`).
  - **Tier 2**: Other wired interfaces.
  - **Tier 3**: Wireless / Wi-Fi interfaces (detected via `wireless` / `phy80211` / `DEVTYPE=wlan` / `wl*`), always ranked last even when using `10.x.x.x` or `172.18.x.x`.
- Switched peer endpoint discovery in `engram_dist::init()` to **parallel probing** with a latency safety net: fast-exits immediately when the highest-priority reachable link connects in `<= 2.0 ms`, and automatically falls back to a `> 2x` faster link (verified with a warm-ARP re-probe) if the top reachable link exceeds `2.0 ms` (e.g. inside containers without `sysfs` metadata).
- Added explicit overrides and observability:
  - `DS41_ENGRAM_DIST_IFACE`: comma-separated interface names (e.g. `enp1s0f0np0,enp1s0f1np1`) to pin discovery across all nodes.
  - `DS41_ENGRAM_DIST_ADDRS`: comma-separated IPv4 list to advertise directly per node.
  - Startup `[ds41-engram-dist] WARNING` whenever any connected peer exceeds `2.0 ms` connect latency.

## Verification
- `cargo check --release --bin spark-engine`: **0 warnings**; `cargo test --release`: **84/84** unit tests passed (including #30 regression tests for `192.168.x.x` ConnectX vs `172.18.x.x` / `10.x.x.x` Wi-Fi, interface filtering, probe ranking, and parallel loopback connect).
- Verified live on 3× NVIDIA DGX Spark (GB10, TP3, CUDA 13.5): all 3 ranks selected 200G ConnectX links (`0.13–0.34 ms` peer connect RTT, `0` warnings) and passed end-to-end HTTP chat completion & `/metrics` smoke checks.
