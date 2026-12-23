# Building from source

The engine targets NVIDIA DGX Spark: aarch64, **CUDA 13.5**, compute capability 12.1 (`sm_121` / `sm_121a`). As of `v0.4.0`, the build has **zero PyTorch, zero LibTorch, and zero ExLlamaV3 C++ dependencies**. Building does not need a GPU (GitHub Actions builds on a GPU-less arm64 runner), though running does.

## Requirements

| Item | Version | Notes |
| --- | --- | --- |
| OS | Ubuntu 24.04 / DGX OS (aarch64) | |
| CUDA toolkit | **13.5** | `nvcc`, cuBLAS / cuBLASLt development files (`cuda-toolkit-13-5`) |
| Rust | stable (1.85+) | via rustup |
| System libraries | `libibverbs-dev` | N-way RDMA all-reduce over ConnectX-7 |
| Tools | `git`, `curl`, `build-essential` | |
| Python (optional) | 3.12 | **Not needed for building or serving DeepSeek-V4.1-Flash.** Only needed for Qwen4/Qwen3.8 Python front ends, model download, or one-time Engram hash export (no PyTorch required). |

## Steps

```bash
git clone https://github.com/fly9i/spark-engine && cd spark-engine

# 1. Fetch pinned NCCL 2.29.7 header into third_party/nccl/
scripts/fetch-deps.sh

# 2. Build the pure-Rust + CUDA 13.5 unified binary
export CUDA_HOME=/usr/local/cuda-13.5
cd engine-rs && cargo build --release --bin spark-engine
```

The binary is `engine-rs/target/release/spark-engine`. Point `SPARK_BIN` in `spark.env` at it (or package it with
`scripts/package.sh`, which produces the same archive as a GitHub release: `spark-engine-<ver>-linux-aarch64-cu135-sm121.tar.gz`).

### Build variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `CUDA_HOME` | `/usr/local/cuda-13.5` (falls back to `/usr/local/cuda`) | CUDA 13.5 toolkit |
| `SPARK_CUDA_ARCH` | `121` | SM version for the engine's kernels (GB10; `ds41_mx.cu` automatically uses `sm_121a`) |
| `BUILD_JOBS` | `8` | Parallel C++/CUDA compiles in `build.rs` (each `nvcc` process can use several GB of RAM) |

`build.rs` caches compiled objects by content hash in `engine-rs/target/obj-cache`, so changing one `.cu` file rebuilds
only that object.

## Repository layout

| Path | Contents |
| --- | --- |
| `engine-rs/src/rtorch` | Pure-Rust tensor runtime, CUDA slab/coalescing allocator, CUDA streams/events/graphs, safetensors loader (replaces LibTorch) |
| `engine-rs/src/ds41` | DeepSeek-V4.1-Flash: sharding, model, kernels, built-in TP2/TP3 profiles (`profile.rs`), speculative decoding, O(1) lookup (`lookup.rs`), serving, and pure-Rust multimodal HTTP server (`http/`) |
| `engine-rs/src/qwen` | Qwen4-35B-A3B & Qwen3.8-Flash-Next models, MTP speculative decoding, serving, and vision |
| `engine-rs/src` | Shared modules: `kv_pool.rs`, `mm_canvas.rs`, `pcache_core.rs`, `tp.rs`, `sampling.rs`, `ablate.rs`, `c12.rs` |
| `engine-rs/shim` | CUDA / C++ kernels: `rtorch_ops.cu`, `ds41*.cu` (`ds41_mx.cu` uses `sm_121a`), `qwen_*.cu`, `moe_exl3.cuh`, `c12*`, `q8.cuh`, `rdma_arn.cu` (N-way RDMA), `lt.cpp` (version-keyed cuBLASLt MXFP8 cache), `spark_env.cuh`, `pdl.cuh`, `topk_select.cuh`, `mhc_common.cuh` |
| `engine-rs/serve` | Start/stop scripts (`start.sh`, `start-ds41.sh`, `ds41-rank.sh`, `start-qwen4.sh`, `start-qwen.sh`), minimal TP2/TP3 `.env.example`, hot-expert seed (`seed/`), and Python front ends for Qwen (`qwen4_server.py`, `qwen_server.py`) |
| `engine-rs/profiles` | `tp2-rdma.env` / `tp3-rdma.env`: RDMA transport per world size (`SPARK_*` variables) |
| `engine-rs/testdata` | Byte-exact manifest of the prefix-cache regression test (`spark-engine pcache-golden`) |
| `scripts` | `fetch-deps.sh`, `env.sh`, `package.sh`, `download-models.sh`, `update-ds41-1214.sh`, Qwen4 recipe builders |
| `bench` | Speed, long-context Agent (`ds41_agent_bench.py`), and text-consistency tools |
| `reference` | Python reference implementations and `reference/ds41/export_engram.py` (one-time Engram hash export) |
| `assets` | Qwen MTP draft sub-vocabularies |

## Continuous integration

`.github/workflows/build.yml` runs on GitHub's `ubuntu-24.04-arm` runner: installs `cuda-toolkit-13-5` from NVIDIA's SBSA apt repository and `libibverbs-dev`, fetches the NCCL header with `scripts/fetch-deps.sh`, then runs `cargo build --release --bin spark-engine` and `scripts/package.sh` (typically completes in a few minutes with zero Python/PyTorch/ExLlamaV3 build).
The archive is uploaded as a workflow artifact; for `v*` tags it is attached to a GitHub release.
