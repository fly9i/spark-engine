![spark-engine](docs/assets/banner-tp3.png)

# spark-engine

[English](README.md)

纯 Rust + **CUDA 13.5**（`sm_121`）从零编写的 **NVIDIA DGX Spark（GB10，aarch64）** 大模型推理引擎——**零 PyTorch、零 LibTorch、零 ExLlamaV3 编译依赖，且 DeepSeek-V4.1-Flash 运行时零 Python**——单个统一二进制通过 OpenAI 兼容 API 服务三个大型 MoE 模型，支持投机解码与 1M 上下文：

- **DeepSeek-V4.1-Flash-1214**（官方 MXFP4/FP8 检查点）：支持 **3 台 DGX Spark（TP3：100% 专家常驻、3.0M KV、8 路并发、10.3K+ tok/s 冷预填）** 与 **2 台 DGX Spark（TP2：无损 `S2` NVMe 冷专家缓存 70.4% / 10,818 热槽、1.1M KV、6.0K tok/s 64K 预填）**，内置纯 Rust 多模态 HTTP 服务（`ds41-http`）、DSpark 投机解码、**`T=1.0` 与 `T=0` 全历史 `O(1)` 提示查找**、`io_uring` NVMe Engram 流式读取与增量 NVMe 前缀缓存；
- **Qwen4-35B-A3B**（推荐基于原始 BF16 直接量化的 **`E6AH-X6`** 6-bit 主干 / 6-bit 路由专家，亦支持官方 FP8 与 `E4AH-X6`）：**单台 DGX Spark** 运行，支持 MTP 草稿、NVMe Engram/PLE 流式读取（`QWEN4_PLE_NVME=1`）、NVMe 前缀缓存（`QWEN_PCACHE=1`）与图片/视频输入（[docs/qwen4.zh-CN.md](docs/qwen4.zh-CN.md)）；
- **Qwen3.8-Flash-Next**（EXL3 4-bit）：**单台 DGX Spark** 运行，支持原生 MTP 草稿、图片/视频输入与完整混合注意力架构。*（GLM-5.3-Flash 已于 v0.4.0 退役，历史版本见 `v0.3.32` 标签。）*

所有性能关键路径均由本项目独立实现——自研 Rust 张量层与 CUDA slab/合并分配器（`src/rtorch/`）、MXFP4/FP8/EXL3 GEMM 与 MoE 内核、GDN 线性注意力与稀疏注意力内核、物理打包 FP4 KV、内置 TP2/TP3 拓扑画像（`src/ds41/profile.rs`）、N 路 RDMA All-Reduce、增量 NVMe 前缀缓存与纯 Rust OpenAI 兼容前端（`ds41-http`）。单个二进制覆盖全部模型，`start.sh ds41|ds41-tp2|ds41-tp3|qwen4|qwen` 一键切换。

---

## DeepSeek-V4.1-Flash-1214 权威速度表（v0.4.0 — 纯 Rust + CUDA 13.5）

> 下表全部数据均在 **DeepSeek-V4.1-Flash-1214** 线上 HTTP 服务以**100% 数学无损内置默认配置**（`src/ds41/profile.rs`，GB10 默认 GPU 时钟、不锁频、`deferred warm-up` 完成后）实测。冷预填零前缀命中；单提示经典 `prose`（`--prose-prompts 1`）与 5 提示多样 `prose-5`（`--prose-prompts 5`，默认）分别列出。

[部署与 TP2/TP3 指南](docs/ds41.zh-CN.md) · [1214 升级指南](docs/ds41-1214.zh-CN.md) · [版本历史与发布说明](docs/release-notes.md) · [官方权重 (HF)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)

| 类别 | 场景 / 长度 | 模式 / 并发 | TP3 速度（3× DGX Spark，CUDA 13.5） | TP2 速度（2× DGX Spark，CUDA 13.5） |
| --- | --- | --- | ---: | ---: |
| **冷预填（E2E HTTP）** | `8K`（8,172 tok） | 纯 Rust `ds41-http` | **8,956 tok/s**（峰值 **9,071**，TTFT 987 ms，engine 8,297） | **3,369 tok/s**（峰值 **3,444**，TTFT 2,543 ms） |
| **冷预填（E2E HTTP）** | `16K`（16,364 tok） | 纯 Rust `ds41-http` | **10,155 tok/s**（峰值 **10,761**，TTFT 1,686 ms，engine 9,723） | **5,211 tok/s**（TTFT 3,257 ms，比 cu130 +8.5%） |
| **冷预填（E2E HTTP）** | `32K`（32,748 tok） | 纯 Rust `ds41-http` | **10,361 tok/s**（峰值 **10,459**，TTFT 3,217 ms，engine 10,180） | **5,714 tok/s**（峰值 **5,744**，TTFT 5,849 ms） |
| **冷预填（E2E HTTP）** | `64K`（65,516 tok） | 纯 Rust `ds41-http` | **10,376 tok/s**（TTFT 6,390 ms，engine **10,268**，较 v0.3.32 **+35.8%**） | **6,005 tok/s**（TTFT 11,023 ms，较 v0.3.32 **+19.1%**） |
| **裸引擎预填参考** | `32K`（32,768 tok） | `ds41-bench` | **11,116 tok/s**（区间 `10,555–11,116`） | — |
| **贪心解码（T=0）** | `prose`（经典单提示） | `c1 / c4 / c8` | **85.0 / 141.0 / 174.9 tok/s**（`39.81–40.60 ms/rd`） | **52.3 / 87.4 tok/s**（`65.96 ms/rd`，TTFT 401 ms） |
| **贪心解码（T=0）** | `prose-5`（5 提示多样均值） | `c1 / c4 / c8` | **66.4 / 111.1 / 136.8 tok/s**（`38.46 ms/rd`，最高 73.4） | **41.8 / 68.5 tok/s**（`61.43 ms/rd`） |
| **贪心解码（T=0）** | `structured`（结构化） | `c1 / c4 / c8` | **157.3 / 290.3 / 342.7 tok/s**（`52.39 ms/rd`） | **106.3 / 202.6 tok/s**（`77.68 ms/rd`） |
| **贪心解码（T=0）** | `code`（代码生成） | `c1 / c4 / c8` | **128.6 / 214.1 / 241.5 tok/s**（`53.34 ms/rd`） | **78.7 / 121.6 tok/s**（`85.30 ms/rd`） |
| **贪心解码（T=0）** | `zh_prose / story / qa` | `c1` · `c4` | **59.3 / 52.7 / 59.4** · **124.2 / 113.9 / 114.5 tok/s** | **34.4 / 31.9 / 38.3** · **81.3 / 71.9 / 76.7 tok/s** |
| **长上下文 Agent（45K）** | **`T=1.0` 思考 / `T=1.0` 改码 / `T=0` 复述** | `c1`（`ds41_agent_bench.py`） | **192.5 (+73.3%) / 148.6 (+44.8%) / 173.8 (+60.8%) tok/s**（100% 逐位一致 SHA；52K `pcache` 增量恢复复用 `12/12 segs`，仅读 11.7 MiB） | **70.7 tok/s**（短 `COPY_BENCH`） |
| **采样解码（T=1.0）** | `prose / code / zh_prose / qa`（短提示） | `c1` | **71.6 / 111.9 / 50.0 / 55.2 tok/s** | **44.3 / 71.3 / 35.4 / 34.4 tok/s** |
| **资源容量与启动** | KV 池 / 热专家驻留 / 冷启动 | — | **3.0M tok / 100% 常驻 / 10.5s 冷启动（2.05×）** · 每节点多省 `+2.7 GiB` 内存 | **1.1M tok / 70.4%（10,818 槽）/ 15s 启动** · `deferred warm-up 7.2s` |

### v0.4.0 核心更新亮点

- **零 LibTorch / 零 Python 全栈单二进制（CUDA 13.5）**：彻底移除 PyTorch/LibTorch（666 MiB `.so`）、`exllamav3` 与 Python DS41 服务层，全面切换为自研纯 Rust 张量与 CUDA slab/合并分配器（`src/rtorch/`）、原生 CUDA 算子（`shim/rtorch_ops.cu`）及纯 Rust 多模态 OpenAI HTTP 服务（`spark-engine ds41-http`）。TP3 冷启动 **21.4s → 10.5s（2.05×）**，每节点多释放 **+2.7 GiB** 统一内存。
- **10.3K+ tok/s TP3 与 6.0K tok/s TP2 冷预填**：版本绑定 cuBLASLt MXFP8 GEMM 缓存、2-CTA `up_gemm_v2_64`、`down_gemm_v2`、64-head Token-Owner Attention（`PF_TOA`）、`PF_WOA_MX`、`PF_HC_FUSE`、Blackwell 硬件 FP4 解包（`PF_ATTN_HWDQ`）、`PF_SH_Q8` 与 TP3 rank-2 视觉卸载。
- **精确 IEEE Softmax 与解码核融合**：`k_softmax` 修复为精确 IEEE 除法（`0:39:226` 100% 比特等价 `max_abs=0.0`），新增零溢栈 `markov_step_fin_kernel`（每轮省 60 次微 launch）、融合 `ds41_mtp_window_attn_raq_q8` 与 `wo_a MT=2 U=2` 双倍占用率（`code c8 241.5 tok/s`）。
- **长上下文与 `T=1.0` Agent 加速（Gumbel-max 校验 100% 比特等价）**：`O(1)` 增量双哈希 3-gram + 6-gram 全历史查找（`DS41_LOOKUP_WINDOW=0`）、`T>0` 提示查找与 streak/cooldown 门控快路径、离散 16/24/32 行长复述草稿档位、增量 `pcache` 恢复跳过常驻 KV 段（52K 复用 `12/12 segs`），以及通过 `sdraft` 全节点同步的中心化岭回归在线代价模型（`DS41_SPEC_COST_ONLINE=1`）。
- **内置 TP2/TP3 拓扑画像与 `SPARK_*` 环境变量统一**：所有拓扑差异默认值统一收口在 `engine-rs/src/ds41/profile.rs`（`SPARK_TP_WORLD=3|2`，含 TP3 `DS41_SPEC_TREE=0` vs TP2 `DS41_SPEC_TREE=1`、TP2 `HEADROOM_GB=8.0` → 10,818 槽）；全部通用 `GLM53_*` 变量统一更名为 `SPARK_*` 并完整保留旧名回退；`start-ds41.sh` 自动轮转最近 5 份日志（`48/48` 单元测试全部通过）。

> **关于 `DS41_GLOBAL_LOOKUP`**：单人/小团队 Spark 集群默认开启跨请求 n-gram 复用（主模型逐位校验所有草稿，输出 100% 逐位一致且不会跨请求泄漏内容）。多租户场景需要严格时序隔离或复现干净冷提示测速时，请设置 `DS41_GLOBAL_LOOKUP=0`（上表已关闭）。

---

## 全模型速览

| | **DeepSeek-V4.1-Flash-1214** | **Qwen4-35B-A3B（`E6AH-X6` / FP8）** | **Qwen3.8-Flash-Next** |
| --- | --- | --- | --- |
| 硬件 | 3× DGX Spark（TP3）或 2×（TP2） | 1× DGX Spark | 1× DGX Spark |
| 架构 | 40 层（20 编码 + 20 解码）：压缩稀疏注意力 + 分层索引器、384 专家 top-6 MoE、Engram n-gram、mHC | 40 层混合 GDN + QSA 稀疏注意力、256 专家 MoE、PLE n-gram | 48 层混合 GDN + QSA 稀疏注意力、512 专家 top-10 MoE、逐层 n-gram |
| **解码 — prose 贪心**（`c1 / c4`） | TP3 **85.0 / 141.0**（`c8` **174.9**）· TP2 **52.3 / 87.4** tok/s | `E6AH-X6` **96.9 / 193.1** · FP8 **75.2 / 152.0** tok/s | **68.4 / 139.2 tok/s** |
| **解码 — structured 贪心**（`c1 / c4`） | TP3 **157.3 / 290.3**（`c8` **342.7**）· TP2 **106.3 / 202.6** tok/s | `E6AH-X6` **138.5 / 257.4** · FP8 **103.3 / 201.2** tok/s | **157.8 / 310.3 tok/s** |
| **冷预填（线上 HTTP）** | TP3 **8,956–10,376** · TP2 **3,369–6,005** tok/s（8K–64K） | `E6AH-X6` **3,139–3,389** · FP8 **3,078–3,280** tok/s（4K–64K） | **~2,000 tok/s**（13K–77K） |
| **最大上下文 / KV 池** | **1M**（TP3 **3.0M** 池 · TP2 **1.1M** 池） | **1M**（按需增长 KV 池） | **1M**（>262K 启用 YaRN） |
| **冷启动时间** | **10.5 s**（TP3）/ **15 s**（TP2 含热种子） | **6.3–7.3 s** | **6.4–7.8 s** |
| 投机解码 | DSpark + 全历史 `T=1.0`/`T=0` 双哈希查找（16/24/32 档） | 原生 MTP + 提示查找 | 原生 MTP + 提示查找 |

详细测速方法与分模型完整数据见 [docs/benchmarks.zh-CN.md](docs/benchmarks.zh-CN.md)、[docs/ds41.zh-CN.md](docs/ds41.zh-CN.md#7-性能) 与 [docs/qwen4.zh-CN.md](docs/qwen4.zh-CN.md)。

### Qwen4-35B-A3B（单台 DGX Spark）

> **推荐权重**：**`E6AH-X6`**（直接基于原始 BF16 量化的 6-bit 主干 / 6-bit 路由专家），相对原始 BF16 的评测 KL **低于官方 FP8**（`0.0249` vs `0.0277`），解码与预填全面更快，常驻内存再省 **10 GiB**（`74.4 GiB`，开启 `QWEN4_PLE_NVME=1` 仅 **`55.3 GiB`**）。官方 FP8 作为开箱默认保留。完整说明见 [docs/qwen4.zh-CN.md](docs/qwen4.zh-CN.md)。

| Qwen4-35B-A3B（1207 MTP + v0.3.24 无损内核） | 官方 FP8 | `E6AH-X6`（推荐） | `E4AH-X6` |
| --- | ---: | ---: | ---: |
| 线上解码 `c1`（T=1 开思考：prose / struct / code · 贪心 prose） | **60.3 / 98.6 / 85.7 · 75.2** | **95.7 / 134.3 / 119.1 · 96.9** | **103.9 / 152.0 / 127.6 · 109.5** |
| 线上解码 `c4`（T=1 开思考：prose / struct / code · 贪心 prose） | **129.4 / 190.4 / 163.3 · 152.0** | **176.5 / 248.9 / 197.3 · 193.1** | **187.4 / 266.4 / 224.5 · 196.5** |
| 线上冷预填 `4K / 16K / 64K`（tok/s） | **3,280 / 3,269 / 3,078** | **3,389 / 3,211 / 3,139** | 2,994 / 3,050 / 2,892 |
| 常驻内存（1M KV + 视觉；开 `QWEN4_PLE_NVME=1` 再减 19.1 GiB） | 84.2 GiB | 74.4 GiB | 73.9 GiB |
| 留出集 KL（对比原始 BF16） | 0.0277 | **0.0249** | 0.0526 |

---

### 量化与运行时精度

| 组件 | DeepSeek-V4.1-Flash | Qwen4-35B-A3B | Qwen3.8-Flash-Next |
| --- | --- | --- | --- |
| 路由专家 | 官方 **MXFP4**（E2M1 + E8M0/32） | 官方 FP8 128×128（或 EXL3 6 bpw） | EXL3 **4.05 bpw**（mul1） |
| 稠密权重（预填） | 官方 FP8（32×32）/ BF16 | BF16（或 EXL3 6/4-bit） | FP16 |
| 稠密权重（解码） | 官方 FP8 / BF16 块缩放 GEMV | 无损 C12 分组 GEMV | FP16（可选 Q8） |
| **KV 缓存** | 官方**物理打包 FP4** 全局 + FP8 128-tok 窗口 | FP16 | **FP8**（e4m3） |
| 输出头 | BF16（FP8 粗筛认证精确验证；草稿可用 FP4） | BF16（FP8 粗筛认证精确验证） | 6 bpw |

精度分级：**L0** 逐位一致，**L1** 舍入级无损（不劣于 FP32 参考），**L2** 仅影响草稿路径（主模型输出无损），**L3** 显式有损。

### 上下文长度与并发

| | DeepSeek-V4.1-Flash（TP3 / TP2） | Qwen4-35B-A3B | Qwen3.8-Flash-Next |
| --- | --- | --- | --- |
| 最大上下文 | **1,048,576 token** | **1,048,576 token** | **1,048,576 token** |
| KV 池内存占用 | **TP3：3.0M 池（~2.69 GiB/卡）** · **TP2：1.1M 池（~0.99 GiB/卡）** | 按需颗粒增长 KV 池 | ~14.0 GiB（12 层稀疏 + MTP） |
| 默认并发序列 | **8**（TP3）/ **4**（TP2） | **8** | **8** |
| 批量投机验证 | 是（TP3 最高 **8** 路 64 行批不变；TP2 最高 **4** 路） | 是（最高 8 路） | 是（最高 8 路） |
| 前缀复用 | 内存 + 增量 NVMe 前缀缓存（`DS41_PCACHE`，512/2048 token 检查点） | 内存 + NVMe 前缀缓存（`QWEN_PCACHE`） | 提示检查点 + NVMe 缓存 |

---

## 项目特性

- **专为 DGX Spark（GB10 / sm_121）打造**：自研 CUDA 内核针对 sm_121 共享内存与寄存器预算深度调优（解码热路径零栈溢出），原生调用块缩放 MXFP4/FP8 张量核 MMA，全解码/验证形状 CUDA Graph 捕获，按统一内存 `MemAvailable` 自动定容。
- **双机 / 三机 ConnectX-7 RoCE 张量并行**：自研 N 路 RDMA All-Reduce / Reduce-Scatter / All-Gather（按子网自动配对直连双口、固定求和顺序、12–50 µs、BF16 解码合并线协议，DS41 无需 NCCL 组）。
- **统一多模型引擎与生产级接口**：OpenAI 兼容 HTTP API（`/v1/chat/completions`、`/v1/completions`、`/v1/models`、`/tokenize`、`/detokenize`、`/health` 与 Prometheus `/metrics`），支持工具调用、思考内容分离、图片/视频输入、CUDA VMM 原地增长 KV 池与 NVMe 持久化前缀缓存。
- **数学无损优先**：DeepSeek-V4.1-Flash 原样运行官方 MXFP4/FP8 权重（含双机 TP2 无损 2-bit `S2` 缩放压缩与 `io_uring` 冷专家流式读取），默认开启批不变计算（`DS41_BATCH_INVARIANT=1`）与启动前跨 rank 配置强校验。

---

## 快速开始（发布版二进制）

要求：NVIDIA DGX Spark（GB10），DGX OS / Ubuntu 24.04，支持 CUDA 13.5 的 NVIDIA 驱动（`580.178.04+`）与 `libibverbs`。
**无需 PyTorch / LibTorch**（且 **DeepSeek-V4.1-Flash 运行时零 Python**——`spark-engine ds41-http` 为纯 Rust 单二进制）。DeepSeek-V4.1-Flash 支持 **3 台（TP3）** 或 **2 台（TP2）** ConnectX-7 直连 Spark；Qwen4 与 Qwen3.8 单台即可运行（仅需轻量 Python 前端包，无需 PyTorch）。完整指南见 [docs/deploy.zh-CN.md](docs/deploy.zh-CN.md)、[docs/ds41.zh-CN.md](docs/ds41.zh-CN.md)、[docs/ds41-1214.zh-CN.md](docs/ds41-1214.zh-CN.md)。

```bash
# 1. 下载发布包（多节点模型需放在每台节点的相同路径）
sudo mkdir -p /opt/spark-engine && cd /opt/spark-engine
curl -L https://github.com/fly9i/spark-engine/releases/latest/download/spark-engine-linux-aarch64-cu135-sm121.tar.gz \
  | sudo tar xz --strip-components=1

# 2. 可选轻量 Python 环境（无需 PyTorch —— 仅用于 Qwen 前端、下载模型或导出 Engram 哈希）
python3.12 -m venv .venv
.venv/bin/pip install jinja2 tokenizers numpy pillow av tiktoken sympy "huggingface_hub[cli]"

# 3. 下载模型（请先阅读对应许可证）
PATH=$PWD/.venv/bin:$PATH scripts/download-models.sh ds41-1214 /models   # 或：qwen4, qwen, ds41 (1017)

# 4. 编辑配置并启动（ds41 需先按 docs/ds41-1214.zh-CN.md 完成一次性分片；TP2/TP3 画像已内置）
cp spark.env.example spark.env && $EDITOR spark.env
engine-rs/serve/start.sh ds41            # 或：ds41-tp2 / ds41-tp3 / qwen4 / qwen

curl http://localhost:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"你好！"}],"max_tokens":200}'
```

带版本号的发布归档（例如 `spark-engine-v0.4.0-linux-aarch64-cu135-sm121.tar.gz`）位于 [Releases 页面](https://github.com/fly9i/spark-engine/releases)。

## 从源码构建

详见 [docs/build.zh-CN.md](docs/build.zh-CN.md)。仅需 **CUDA 13.5 工具链**、**Rust（stable）** 与 `libibverbs-dev`——**零 PyTorch、零 LibTorch、零 ExLlamaV3 编译**：

```bash
scripts/fetch-deps.sh                                   # 仅拉取固定版本 NCCL 2.29.7 头文件
export CUDA_HOME=/usr/local/cuda-13.5
cd engine-rs && cargo build --release --bin spark-engine  # -> engine-rs/target/release/spark-engine
```

GitHub Actions 会在 `ubuntu-24.04-arm` runner 上为版本 tag（及手动触发）自动编译并发布归档包。

---

## 测试系统与推荐 NVMe 调优

本仓库参考数据在三台完全一致的 DGX Spark（GB10，128 GB 统一内存，默认 GPU 时钟负载约 2.43–2.53 GHz，无降频）上实测：

| 组件 | 版本 |
| --- | --- |
| DGX OS（`dgx-release`）/ 内核 | `7.6.0` / `7.0.0-1019-nvidia` |
| NVIDIA 驱动 / CUDA toolkit | `580.178.04` / `13.5`（`V13.5.79`） |
| EC / UEFI / BIOS / VBIOS | `0x03000d07` / `0x02009e0f` / `5.36_0ACUM028` / `9A.0B.34.00.00` |
| ConnectX-7 / 原装 4 TB NVMe 固件 | `28.50.1002` / `NXHB202Q`（Samsung MZALC4T0HBL1） |

所有节点主机设置：`vm.compaction_proactiveness = 0`、`vm.watermark_boost_factor = 0`、关闭 swap、关闭 CPU 深度空闲（保留 WFI）。

### 推荐的 DGX Spark NVMe / PCIe 低延迟调优

DGX OS 出厂默认启用了 `nvidia-nvme-interrupt-coalescing.service`（NVMe 特性 `0x08 = 0x107`）和较激进的 NVMe APST 省电策略（`0x0c`：空闲 **100 ms** 进 PS3、**2,000 ms** 进 PS4）。对低队列深度 `O_DIRECT` 随机读敏感的负载——**DS41 TP2 冷专家流式读取**、**Engram n-gram 预填**、**Qwen4 `QWEN4_PLE_NVME=1`** 与 **NVMe 前缀缓存**——建议在每台节点关闭中断合并并放宽 APST：

```bash
# 查看当前状态
sudo nvme get-feature /dev/nvme0 -f 0x08          # 默认: 0x00000107 -> 推荐: 0x00000000
sudo nvme get-feature /dev/nvme0 -f 0x0c -H       # 默认: 100ms/2000ms -> 推荐: 2000ms/60000ms
cat /sys/module/pcie_aspm/parameters/policy       # 推荐: [performance]
cat /sys/block/nvme0n1/queue/iostats              # 推荐: 0
```

在每台节点通过 `systemd` 持久化：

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

## 常见问题

**最大上下文不到 1,048,576 token，或每次重启不一致。**
KV 池取加载完成后**最紧节点**的 `MemAvailable`。用 `grep -hE 'ds41-mem\].*margin|KV pool' /tmp/spark-ds41-rank*.log` 查看 `ranks [...] granules` 中的最小值定位瓶颈节点。停服状态下每台节点应有 >100 GiB `MemAvailable`，清理残留容器、`/dev/shm` 文件并执行 `echo 3 > /proc/sys/vm/drop_caches` 后重启即可。

**预填或多路解码远低于参考速度。**
1. **RDMA 链路**：`grep '\[rdma_arn\]' /tmp/spark-ds41-rank*.log` 中每对节点必须列出**两条**链路（每根线缆的两个 PCIe function），并核查 `ibv_devinfo`（`PORT_ACTIVE`）与 `ib_write_bw`。
2. **二进制与启动方式**：确认各节点 `sha256sum` 一致，通过 `start.sh ds41` / `start.sh ds41-tp2` 启动以确保全部调优参数一致下发。
3. **主机 sysctl 与 NVMe**：确认已设 `vm.compaction_proactiveness = 0`、`vm.watermark_boost_factor = 0`、关闭 swap、权重位于本地 NVMe 并应用上述 NVMe 低延迟调优。

**实测解码速度与 README 相差几个百分点。**
投机解码的接受率随文本与单次运行自然波动（约 2–5%）。做干净冷测速时请设置 `DS41_GLOBAL_LOOKUP=0`，切换 TP 模式后先预热一轮使 OS 页缓存生效，确认 GPU 时钟未锁频（`nvidia-smi -rgc`），并使用同口径脚本 `bench/ds41_decode_bench.py`（每流 256 token，按墙钟窗口计算聚合吞吐）。

**高负载下节点卡死或重启。**
GB10 的 CPU 与 GPU 共用统一内存且默认无 swap。请勿在推理节点混跑其他高显存/高内存负载，并保持各节点 DGX OS、内核与固件版本一致。

---

## 文档导航

| 文档 | 内容 |
| --- | --- |
| [docs/ds41.zh-CN.md](docs/ds41.zh-CN.md) | DeepSeek-V4.1-Flash（TP3 与 TP2）：架构、网络、分片、默认值、开关与性能 |
| [docs/ds41-1214.zh-CN.md](docs/ds41-1214.zh-CN.md) | DeepSeek-V4.1-Flash-1214 下载、分片、升级与验证指南 |
| [docs/benchmarks.zh-CN.md](docs/benchmarks.zh-CN.md) | 基准测试脚本、方法说明与全模型参考数据 |
| [docs/release-notes.md](docs/release-notes.md) | 完整版本历史与各版本发布说明（`v0.4.0` 及更早版本） |
| [docs/deploy.zh-CN.md](docs/deploy.zh-CN.md) | 硬件、安装、模型下载、双机与三机配置、故障排查 |
| [docs/qwen4.zh-CN.md](docs/qwen4.zh-CN.md) | 单节点 Qwen4-35B-A3B：`E6AH-X6` / `E4AH-X6` 配方、NVMe PLE 与实测 |
| [docs/build.zh-CN.md](docs/build.zh-CN.md) | 从源码构建、依赖与 GitHub Actions CI |
| [docs/features.zh-CN.md](docs/features.zh-CN.md) | 引擎内部原理：内核、投机解码、RDMA 与内存管理 |
| [docs/configuration.zh-CN.md](docs/configuration.zh-CN.md) | `spark.env`、profile 与常用引擎/前端开关 |
| [docs/abliteration.zh-CN.md](docs/abliteration.zh-CN.md) | 可选拒答移除开关（默认关闭） |

## 模型与许可证

本仓库仅包含代码，模型权重需单独下载并遵循各自许可证：

| 模型 | 来源 | 许可证 |
| --- | --- | --- |
| DeepSeek-V4.1-Flash-1214 | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | MIT（见模型卡） |
| DeepSeek-V4.1-Flash-1017 | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)（`1bae0e10`） | MIT（见模型卡） |
| Qwen4-35B-A3B FP8 | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | Apache-2.0 |
| Qwen4-35B-A3B `E6AH-X6` / `E4AH-X6` 覆盖层 | [fly9i/Qwen4-35B-A3B-FP8-EXL3-6bit-trunk](https://huggingface.co/fly9i/Qwen4-35B-A3B-FP8-EXL3-6bit-trunk)、[4bit-trunk](https://huggingface.co/fly9i/Qwen4-35B-A3B-FP8-EXL3-4bit-trunk) | Apache-2.0 |
| Qwen3.8-Flash-Next EXL3 | [turboderp/Qwen3.8-Flash-Next-exl3](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3)（`4.05bpw_h6_ng6`） | Qwen 许可证（见模型卡） |
*（GLM-5.3-Flash 已于 `v0.4.0` 退役；历史支持见 [`v0.3.32`](https://github.com/fly9i/spark-engine/releases/tag/v0.3.32) 标签。）*

构建或运行时使用的第三方软件见 [THIRD_PARTY.md](THIRD_PARTY.md)。

## 许可证

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)（`LicenseRef-MITNC-1.0`）。
