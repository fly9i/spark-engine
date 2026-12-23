# 从源码构建

引擎的目标平台是 NVIDIA DGX Spark：aarch64、**CUDA 13.5**、计算能力 12.1（`sm_121` / `sm_121a`）。自 `v0.4.0` 起，构建与运行**零 PyTorch、零 LibTorch、零 ExLlamaV3 C++ 编译依赖**。构建不需要 GPU（GitHub Actions 在无 GPU 的 arm64 runner 上完成），但运行需要。

## 要求

| 项目 | 版本 | 说明 |
| --- | --- | --- |
| 操作系统 | Ubuntu 24.04 / DGX OS（aarch64） | |
| CUDA 工具链 | **13.5** | `nvcc`、cuBLAS / cuBLASLt 开发文件（`cuda-toolkit-13-5`） |
| Rust | stable（1.85+） | 通过 rustup 安装 |
| 系统库 | `libibverbs-dev` | ConnectX-7 N 路 RDMA All-Reduce |
| 工具 | `git`、`curl`、`build-essential` | |
| Python（可选） | 3.12 | **构建引擎与运行 DeepSeek-V4.1-Flash 均不需要 Python。** 仅 Qwen4/Qwen3.8 的 Python 前端、下载权重或一次性导出 Engram 哈希时需要（无需 PyTorch）。 |

## 步骤

```bash
git clone https://github.com/fly9i/spark-engine && cd spark-engine

# 1. 拉取固定版本 NCCL 2.29.7 头文件至 third_party/nccl/
scripts/fetch-deps.sh

# 2. 编译纯 Rust + CUDA 13.5 统一二进制
export CUDA_HOME=/usr/local/cuda-13.5
cd engine-rs && cargo build --release --bin spark-engine
```

生成的二进制为 `engine-rs/target/release/spark-engine`。将 `spark.env` 中的 `SPARK_BIN` 指向它（或用 `scripts/package.sh` 打包，生成与 GitHub Release 一致的 `spark-engine-<ver>-linux-aarch64-cu135-sm121.tar.gz`）。

### 构建变量

| 变量 | 默认值 | 含义 |
| --- | --- | --- |
| `CUDA_HOME` | `/usr/local/cuda-13.5`（回退 `/usr/local/cuda`） | CUDA 13.5 工具链 |
| `SPARK_CUDA_ARCH` | `121` | 引擎内核的 SM 版本（GB10；`ds41_mx.cu` 自动使用 `sm_121a`） |
| `BUILD_JOBS` | `8` | `build.rs` 中并行的 C++/CUDA 编译数（每个 `nvcc` 进程可能占用数 GB 内存） |

`build.rs` 在 `engine-rs/target/obj-cache` 中按内容哈希缓存编译产物，因此修改单个 `.cu` 文件只会重新编译对应的目标文件。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| `engine-rs/src/rtorch` | 纯 Rust 张量运行时、CUDA slab/合并分配器、CUDA stream/event/graph、safetensors 加载器（取代 LibTorch） |
| `engine-rs/src/ds41` | DeepSeek-V4.1-Flash：分片、模型、内核、内置 TP2/TP3 画像（`profile.rs`）、投机解码、O(1) 查找（`lookup.rs`）、服务循环与纯 Rust 多模态 HTTP 前端（`http/`） |
| `engine-rs/src/qwen` | Qwen4-35B-A3B 与 Qwen3.8-Flash-Next 模型、MTP 投机解码、服务与视觉 |
| `engine-rs/src` | 共享模块：`kv_pool.rs`、`mm_canvas.rs`、`pcache_core.rs`、`tp.rs`、`sampling.rs`、`ablate.rs`、`c12.rs` |
| `engine-rs/shim` | CUDA / C++ 内核：`rtorch_ops.cu`、`ds41*.cu`（`ds41_mx.cu` 使用 `sm_121a`）、`qwen_*.cu`、`moe_exl3.cuh`、`c12*`、`q8.cuh`、`rdma_arn.cu`（N 路 RDMA）、`lt.cpp`（版本绑定 cuBLASLt MXFP8 缓存）、`spark_env.cuh`、`pdl.cuh`、`topk_select.cuh`、`mhc_common.cuh` |
| `engine-rs/serve` | 启动/停止脚本（`start.sh`、`start-ds41.sh`、`ds41-rank.sh`、`start-qwen4.sh`、`start-qwen.sh`）、极简 TP2/TP3 `.env.example`、热专家种子（`seed/`）与 Qwen 前端脚本（`qwen4_server.py`、`qwen_server.py`） |
| `engine-rs/profiles` | `tp2-rdma.env` / `tp3-rdma.env`：各 world size 的 RDMA 传输配置（`SPARK_*` 变量） |
| `engine-rs/testdata` | 前缀缓存回归测试（`spark-engine pcache-golden`）的逐字节清单 |
| `scripts` | `fetch-deps.sh`、`env.sh`、`package.sh`、`download-models.sh`、`update-ds41-1214.sh`、Qwen4 配方构建脚本 |
| `bench` | 测速脚本、长上下文 Agent 基准（`ds41_agent_bench.py`）与文本一致性校验工具 |
| `reference` | Python 参考实现与 `reference/ds41/export_engram.py`（一次性导出 Engram 哈希） |
| `assets` | Qwen MTP 草稿子词表 |

## 持续集成

`.github/workflows/build.yml` 运行在 GitHub 的 `ubuntu-24.04-arm` runner 上：从 NVIDIA SBSA apt 仓库安装 `cuda-toolkit-13-5` 与 `libibverbs-dev`，执行 `scripts/fetch-deps.sh` 拉取 NCCL 头文件，然后运行 `cargo build --release --bin spark-engine` 与 `scripts/package.sh`（全程零 Python/PyTorch/ExLlamaV3 编译）。
归档包作为 workflow artifact 上传；对于 `v*` tag，会自动附加到 GitHub Release。
