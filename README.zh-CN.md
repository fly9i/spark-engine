![spark-engine](docs/assets/banner-tp3.png)

# spark-engine

[English](README.md)

从零编写的 **NVIDIA DGX Spark（GB10，aarch64，CUDA 13 / sm_121）** 大模型推理引擎，通过统一的 OpenAI 兼容 API 服务四个大型 MoE 模型，支持投机解码与 1M 上下文：

- **DeepSeek-V4.1-Flash**（官方 MXFP4/FP8 检查点，默认 **`-1214`**，兼容 `-1017`）：支持 **3 台 DGX Spark（TP3，全专家常驻内存、3.0M KV、8 路并发）** 与 **2 台 DGX Spark（TP2，无损 `S2` NVMe 冷专家缓存、69.3% 热驻留、1.1M KV）**，内置 DSpark 投机解码、`io_uring` NVMe Engram 流式读取与图片输入；
- **Qwen4-35B-A3B**（推荐基于原始 BF16 直接量化的 **`E6AH-X6`** 6-bit 主干 / 6-bit 路由专家，亦支持官方 FP8 与 `E4AH-X6`）：**单台 DGX Spark** 运行，支持 MTP 草稿、NVMe Engram/PLE 流式读取（`QWEN4_PLE_NVME=1`）、NVMe 前缀缓存（`QWEN_PCACHE=1`）与图片/视频输入（[docs/qwen4.zh-CN.md](docs/qwen4.zh-CN.md)）；
- **Qwen3.8-Flash-Next**（EXL3 4-bit）：**单台 DGX Spark** 运行，支持原生 MTP 草稿、图片/视频输入与完整混合注意力架构；
- **GLM-5.3-Flash**（EXL3 4-bit / SPX1 V1.1）：**2 台或 3 台 DGX Spark** 张量并行（ConnectX-7 RoCE 链路），配 DFlash2 草稿模型。

所有性能关键路径均由本项目独立实现——MXFP4/FP8/EXL3 GEMM 与 MoE 内核、GDN/KDA 线性注意力与稀疏注意力内核、物理打包 FP4 KV、投机解码状态机、N 路 RDMA All-Reduce、NVMe 前缀缓存与 OpenAI 兼容前端。单个二进制覆盖全部模型，`start.sh ds41|ds41-tp2|ds41-tp3|qwen4|qwen|glm|glm3` 一键切换。

---

## DeepSeek-V4.1-Flash-1214 权威速度表（v0.3.32）

> **DeepSeek-V4.1-Flash（TP3 与 TP2）的主要数学无损速度优化已基本收官。**
> 下表全部数据均在 **DeepSeek-V4.1-Flash-1214** 线上 HTTP 服务以**默认无损配置**实测（`DS41_GLOBAL_LOOKUP=0`，解码每流 256 token，冷预填零前缀命中 2-rep 中位数，GB10 默认 GPU 时钟）。

[部署与 TP2/TP3 指南](docs/ds41.zh-CN.md) · [1214 升级指南](docs/ds41-1214.zh-CN.md) · [版本历史与发布说明](docs/release-notes.md) · [官方权重 (HF)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)

| 类别 | 场景 / 长度 | 模式 / 并发 | TP3 速度（3× DGX Spark） | TP2 速度（2× DGX Spark） |
| --- | --- | --- | ---: | ---: |
| **冷预填（无缓存）** | `8K`（8,172 tok） | 2-rep 中位数 | **6,916 tok/s**（TTFT 1,258 ms） | **3,320 tok/s**（TTFT 2,580 ms） |
| **冷预填（无缓存）** | `16K`（16,364 tok） | 2-rep 中位数 | **7,540 tok/s**（TTFT 2,248 ms） | **4,465 tok/s**（TTFT 3,784 ms） |
| **冷预填（无缓存）** | `32K`（32,748 tok） | 2-rep 中位数 | **7,695 tok/s**（TTFT 4,333 ms） | **4,922 tok/s**（TTFT 6,773 ms） |
| **冷预填（无缓存）** | `64K`（65,516 tok） | 2-rep 中位数 | **7,638 tok/s**（TTFT 8,656 ms） | **5,042 tok/s**（TTFT 13,114 ms） |
| **贪心解码（T=0）** | `prose`（英文长文） | `c1 / c2 / c4` | **83.1 / 110.2 / 138.8 tok/s** | **54.0 / 64.3 / 88.9 tok/s** |
| **贪心解码（T=0）** | `structured`（结构化） | `c1 / c2 / c4` | **154.8 / 218.9 / 280.1 tok/s** | **105.5 / 156.5 / 201.1 tok/s** |
| **贪心解码（T=0）** | `code`（代码生成） | `c1 / c2 / c4` | **127.5 / 162.4 / 203.9 tok/s** | **79.5 / 101.3 / 117.4 tok/s** |
| **贪心解码（T=0）** | `zh_prose`（中文散文） | `c1` | **57.6 tok/s**（树验证可达 59.5） | **33.7 tok/s** |
| **贪心解码（T=0）** | `story`（创意写作） | `c1` | **51.4 tok/s** | **32.2 tok/s** |
| **贪心解码（T=0）** | `qa`（知识问答） | `c1` | **57.7 tok/s** | **37.1 tok/s** |
| **贪心解码（T=0）** | `COPY_BENCH`（复述/编辑） | `c1` | **126.2 tok/s** | **70.7 tok/s** |
| **采样解码（T=1.0）** | `prose / code / zh_prose / qa` | `c1` | **75.8 / 122.1 / 51.5 / 59.3 tok/s** | **48.9 / 71.3 / 31.5 / 32.7 tok/s** |
| **采样解码（T=0.7）** | `prose / code / zh_prose / qa` | `c1` | **76.3 / 121.3 / 54.1 / 59.8 tok/s** | — |
| **资源容量** | KV 池 / 热专家驻留 | — | **3.0M tok / 100% 专家常驻** | **1.1M tok / 69.3%（10,647 槽，命中 96.53%）** |

### v0.3.32 核心更新亮点

- **TP3 默认 8 路并发与 64 行批不变投机验证**：默认开启 `DS41_SERVE_STORES=8`、`DS41_SPEC_MAX_BATCH=8`、`DS41_INV_ROWS=64`、`DS41_SPEC_ROW_STEP_MS=12`，配合 `DS41_CHAIN2_MIN_P=0.82` / `MAX_D=10` / `MAX_BATCH=2` 及 Engram 提前发射与 L0 计算重叠（`DS41_ENGRAM_EARLY=1`）。
- **TP2 热专家驻留率再提升与草稿头轻量化**：`DS41_EXPERT_CACHE_HEADROOM_GB=9.0`（热驻留 **69.3% / 10,647 槽**，命中率 **96.53%**），内置多领域校准的 `hot_experts_1214.bin` 预热种子、仅草稿路径 MXFP4 Markov 头与 MTP `main_proj`（`DS41_MARKOV_FP4=1`、`DS41_MTP_MAIN_PROJ_FP4=1`）、重新标定的 `DS41_SPEC_COST=41.5,2.0,5.3`，并修复 `scan_resist` 防止 64K 冷预填污染 `hot_experts.bin`。
- **TP3 + TP2 统一纯无损预填与查找加速**：`O_DIRECT` `io_uring` Engram 读取（`DS41_ENGRAM_URING=1`）、`O(1)` 增量 n-gram 查找索引（`DS41_LOOKUP_FASTPATH=1`）、预填 BF16 MoE down-pair 中间累加（`DS41_MOE_PAIR_BF16=1`），并在 TP3 与 TP2 上统一默认开启预填工作区保护性保留（`DS41_MEM_KEEP_PREFILL=1`）。
- **在线服务响应与跨 rank 安全加固**：异步视觉预处理与前缀缓存落盘、KV 池按需增长与抢占/背压 Prometheus 指标，以及预热前 34 项跨 rank 配置一致性强校验 + 全 rank ACK 屏障（`80/80` 单元测试全部通过）。

> **关于 `DS41_GLOBAL_LOOKUP`**：单人/小团队 Spark 集群默认开启跨请求 n-gram 复用（主模型逐位校验所有草稿，输出 100% 逐位一致且不会跨请求泄漏内容）。多租户场景需要严格时序隔离或复现干净冷提示测速时，请设置 `DS41_GLOBAL_LOOKUP=0`（上表已关闭）。

---

## 全模型速览

| | **DeepSeek-V4.1-Flash-1214** | **Qwen4-35B-A3B（`E6AH-X6` / FP8）** | **Qwen3.8-Flash-Next** | **GLM-5.3-Flash** |
| --- | --- | --- | --- | --- |
| 硬件 | 3× DGX Spark（TP3）或 2×（TP2） | 1× DGX Spark | 1× DGX Spark | 2× DGX Spark（TP2）；支持 3× |
| 架构 | 40 层（20 编码 + 20 解码）：压缩稀疏注意力 + 分层索引器、384 专家 top-6 MoE、Engram n-gram、mHC | 40 层混合 GDN + QSA 稀疏注意力、256 专家 MoE、PLE n-gram | 48 层混合 GDN + QSA 稀疏注意力、512 专家 top-10 MoE、逐层 n-gram | 45 层混合 KDA 线性注意力 + MLA/DSA 稀疏注意力、288 专家 MoE |
| **解码 — prose 贪心**（`c1 / c4`） | TP3 **83.1 / 138.8** · TP2 **54.0 / 88.9** tok/s | `E6AH-X6` **96.9 / 193.1** · FP8 **75.2 / 152.0** tok/s | **68.4 / 139.2 tok/s** | **52.9 / 82.9 tok/s** |
| **解码 — structured 贪心**（`c1 / c4`） | TP3 **154.8 / 280.1** · TP2 **105.5 / 201.1** tok/s | `E6AH-X6` **138.5 / 257.4** · FP8 **103.3 / 201.2** tok/s | **157.8 / 310.3 tok/s** | **92.5 / 168.0 tok/s** |
| **冷预填（线上 HTTP）** | TP3 **6,916–7,695** · TP2 **3,320–5,042** tok/s（8K–64K） | `E6AH-X6` **3,139–3,389** · FP8 **3,078–3,280** tok/s（4K–64K） | **~2,000 tok/s**（13K–77K） | **~1,560 tok/s**（10K–55K） |
| **最大上下文 / KV 池** | **1M**（TP3 **3.0M** 池 · TP2 **1.1M** 池） | **1M**（按需增长 KV 池） | **1M**（>262K 启用 YaRN） | **1M** |
| **冷启动时间** | 约 16 s（TP3）/ 约 25 s（TP2 含热种子） | 约 18 s | 约 19 s | 约 33 s |
| 投机解码 | DSpark（3 草稿级）+ 提示/全局查找 | 原生 MTP + 提示查找 | 原生 MTP + 提示查找 | DFlash2 草稿 + 提示查找 |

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

| 组件 | DeepSeek-V4.1-Flash | Qwen4-35B-A3B | Qwen3.8-Flash-Next | GLM-5.3-Flash |
| --- | --- | --- | --- | --- |
| 路由专家 | 官方 **MXFP4**（E2M1 + E8M0/32） | 官方 FP8 128×128（或 EXL3 6 bpw） | EXL3 **4.05 bpw**（mul1） | EXL3 **4 bpw**（mcg）/ SPX1 |
| 稠密权重（预填） | 官方 FP8（32×32）/ BF16 | BF16（或 EXL3 6/4-bit） | FP16 | FP16 |
| 稠密权重（解码） | 官方 FP8 / BF16 块缩放 GEMV | 无损 C12 分组 GEMV | FP16（可选 Q8） | **Q8**（可选无损 C12） |
| **KV 缓存** | 官方**物理打包 FP4** 全局 + FP8 128-tok 窗口 | FP16 | **FP8**（e4m3） | **FP8**（e4m3） |
| 输出头 | BF16（FP8 粗筛认证精确验证；草稿可用 FP4） | BF16（FP8 粗筛认证精确验证） | 6 bpw | FP16 |

精度分级：**L0** 逐位一致，**L1** 舍入级无损（不劣于 FP32 参考），**L2** 仅影响草稿路径（主模型输出无损），**L3** 显式有损。

### 上下文长度与并发

| | DeepSeek-V4.1-Flash（TP3 / TP2） | Qwen4-35B-A3B | Qwen3.8-Flash-Next | GLM-5.3-Flash |
| --- | --- | --- | --- | --- |
| 最大上下文 | **1,048,576 token** | **1,048,576 token** | **1,048,576 token** | **1,048,576 token** |
| KV 池内存占用 | **TP3：3.0M 池（~2.69 GiB/卡）** · **TP2：1.1M 池（~0.99 GiB/卡）** | 按需颗粒增长 KV 池 | ~14.0 GiB（12 层稀疏 + MTP） | ~7.05 GiB/节点（11 层 MLA） |
| 默认并发序列 | **8**（TP3）/ **4**（TP2） | **8** | **8** | **4** |
| 批量投机验证 | 是（TP3 最高 **8** 路 64 行批不变；TP2 最高 **4** 路） | 是（最高 8 路） | 是（最高 8 路） | 是（最高 4 路） |
| 前缀复用 | 内存 + NVMe 前缀缓存（`DS41_PCACHE`，512/2048 token 检查点） | 内存 + NVMe 前缀缓存（`QWEN_PCACHE`） | 提示检查点 + NVMe 缓存 | 内存 + NVMe 缓存（`GLM53_PCACHE`） |

---

## 项目特性

- **专为 DGX Spark（GB10 / sm_121）打造**：自研 CUDA 内核针对 sm_121 共享内存与寄存器预算深度调优（解码热路径零栈溢出），原生调用块缩放 MXFP4/FP8 张量核 MMA，全解码/验证形状 CUDA Graph 捕获，按统一内存 `MemAvailable` 自动定容。
- **双机 / 三机 ConnectX-7 RoCE 张量并行**：自研 N 路 RDMA All-Reduce / Reduce-Scatter / All-Gather（按子网自动配对直连双口、固定求和顺序、12–50 µs、BF16 解码合并线协议，DS41 无需 NCCL 组）。
- **统一多模型引擎与生产级接口**：OpenAI 兼容 HTTP API（`/v1/chat/completions`、`/v1/completions`、`/v1/models`、`/tokenize`、`/detokenize`、`/health` 与 Prometheus `/metrics`），支持工具调用、思考内容分离、图片/视频输入、CUDA VMM 原地增长 KV 池与 NVMe 持久化前缀缓存。
- **数学无损优先**：DeepSeek-V4.1-Flash 原样运行官方 MXFP4/FP8 权重（含双机 TP2 无损 2-bit `S2` 缩放压缩与 `io_uring` 冷专家流式读取），默认开启批不变计算（`DS41_BATCH_INVARIANT=1`）与启动前跨 rank 配置强校验。

---

## 快速开始（发布版二进制）

要求：NVIDIA DGX Spark（GB10），DGX OS / Ubuntu 24.04，支持 CUDA 13 的 NVIDIA 驱动，Python 3.12。
DeepSeek-V4.1-Flash 支持 **3 台（TP3）** 或 **2 台（TP2）** ConnectX-7 直连 Spark；GLM-5.3-Flash 需要 2 或 3 台；Qwen4 与 Qwen3.8 单台即可运行。完整指南见 [docs/deploy.zh-CN.md](docs/deploy.zh-CN.md)、[docs/ds41.zh-CN.md](docs/ds41.zh-CN.md)、[docs/ds41-1214.zh-CN.md](docs/ds41-1214.zh-CN.md)。

```bash
# 1. 下载发布包（多节点模型需放在每台节点的相同路径）
sudo mkdir -p /opt/spark-engine && cd /opt/spark-engine
curl -L https://github.com/fly9i/spark-engine/releases/latest/download/spark-engine-linux-aarch64-cu130-sm121.tar.gz \
  | sudo tar xz --strip-components=1

# 2. 创建 Python 环境：PyTorch 2.13 (CUDA 13.0) + 前端依赖
python3.12 -m venv .venv
.venv/bin/pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install jinja2 tokenizers numpy pillow av tiktoken sympy "huggingface_hub[cli]"

# 3. 下载模型（请先阅读对应许可证）
PATH=$PWD/.venv/bin:$PATH scripts/download-models.sh ds41-1214 /models   # 或：qwen4, qwen, glm, ds41 (1017)

# 4. 编辑配置并启动（ds41 需先按 docs/ds41-1214.zh-CN.md 完成一次性分片）
cp spark.env.example spark.env && $EDITOR spark.env
engine-rs/serve/start.sh ds41            # 或：ds41-tp2 / ds41-tp3 / qwen4 / qwen / glm / glm3

curl http://localhost:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"你好！"}],"max_tokens":200}'
```

带版本号的发布归档（例如 `spark-engine-v0.3.32-linux-aarch64-cu130-sm121.tar.gz`）位于 [Releases 页面](https://github.com/fly9i/spark-engine/releases)。

## 从源码构建

详见 [docs/build.zh-CN.md](docs/build.zh-CN.md)。需要 CUDA 13.0 工具链、Rust 及带 PyTorch 2.13（`cu130`）的 Python 3.12 环境：

```bash
scripts/fetch-deps.sh                                   # 拉取固定版本第三方依赖（torch-sys、NCCL 头文件）
PYTHON=.venv/bin/python scripts/build-exllamav3.sh      # 编译 exllamav3 v1.4.9 EXL3 GEMM 库（MIT）
export LIBTORCH=$(.venv/bin/python -c 'import torch, os; print(os.path.dirname(torch.__file__))')
cd engine-rs && cargo build --release                   # -> engine-rs/target/release/spark-engine
```

GitHub Actions 会在 `ubuntu-24.04-arm` runner 上为版本 tag（及手动触发）自动编译并发布归档包。

---

## 测试系统与推荐 NVMe 调优

本仓库参考数据在三台完全一致的 DGX Spark（GB10，128 GB 统一内存，默认 GPU 时钟负载约 2.43–2.53 GHz，无降频）上实测：

| 组件 | 版本 |
| --- | --- |
| DGX OS（`dgx-release`）/ 内核 | `7.6.0` / `7.0.0-1019-nvidia` |
| NVIDIA 驱动 / CUDA toolkit | `580.178.04` / `13.0.3` |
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
| [docs/release-notes.md](docs/release-notes.md) | 完整版本历史与各版本发布说明（`v0.3.32` 及更早版本） |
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
| GLM-5.3-Flash EXL3 4 bpw | [brandonmusic/GLM-5.3-Flash-tr3-4bpw](https://huggingface.co/brandonmusic/GLM-5.3-Flash-tr3-4bpw) | 见模型卡 |
| GLM-5.3-Flash SPX1 V1.1 | [fly9i/GLM-5.3-Flash-SPX1-V1.1](https://huggingface.co/fly9i/GLM-5.3-Flash-SPX1-V1.1) | 见模型卡 |
| GLM 的 DFlash2 草稿模型 | [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) | **CC BY-NC-ND 4.0（非商业）** |

构建或运行时使用的第三方软件见 [THIRD_PARTY.md](THIRD_PARTY.md)。

## 许可证

[MIT](LICENSE)。
