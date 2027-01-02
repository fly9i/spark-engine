![spark-engine](docs/assets/banner-tp3.png)

# spark-engine

[English](README.md)

纯 Rust + **CUDA 13.5**（`sm_121`）从零编写的 **NVIDIA DGX Spark（GB10，aarch64）** 大模型推理引擎——**零 PyTorch、零 LibTorch、零 ExLlamaV3 编译依赖，且 DeepSeek-V4.1-Flash 运行时零 Python**——单个统一二进制通过 OpenAI 兼容 API 服务两个大型 MoE 模型，支持投机解码与 1M 上下文：

- **DeepSeek-V4.1-Flash-1214**（官方 MXFP4/FP8 检查点）：支持 **3 台 DGX Spark（TP3：100% 专家常驻、2.0M KV、8 路并发、14.6K tok/s 32K 冷预填）** 与 **2 台 DGX Spark（TP2：无损 `S2` NVMe 冷专家缓存、1.1M KV、9.7K tok/s 32K 冷预填）**，内置纯 Rust 多模态 HTTP 服务（`ds41-http`）、DSpark + 63 行模式草稿与全历史 `O(1)` 查找、原生编码器续算与单图内存前缀复用、`io_uring` NVMe Engram 流式读取与增量 NVMe 前缀缓存；
- **Qwen4-35B-A3B**（推荐基于原始 BF16 直接量化的 **`E6AH-X6`** 6-bit 主干 / 6-bit 路由专家，亦支持官方 FP8 与 `E4AH-X6`）：**单台 DGX Spark** 运行，支持 MTP 草稿、确定性 FP8 MoE 预填归约、NVMe Engram/PLE 流式读取（`QWEN4_PLE_NVME=1`）、NVMe 前缀缓存（`QWEN_PCACHE=1`）与图片/视频输入（[docs/qwen4.zh-CN.md](docs/qwen4.zh-CN.md)）。

*（Qwen3.8-Flash-Next 已于 v0.5.0 退役，历史版本见 `v0.4.6` 标签；GLM-5.3-Flash 已于 v0.4.0 退役，历史版本见 `v0.3.32` 标签。）*

所有性能关键路径均由本项目独立实现——自研 Rust 张量层与 CUDA slab/合并分配器（`src/rtorch/`）、原生 `sm_121a` MXFP4/FP8/EXL3 GEMM 与 MoE 内核、GDN 线性注意力与稀疏注意力内核、物理打包 FP4 KV、内置 TP2/TP3 拓扑画像（`src/ds41/profile.rs` + `engine-rs/profiles/ds41-1214*.env`）、N 路 RDMA All-Reduce、增量 NVMe 前缀缓存与纯 Rust OpenAI 兼容前端（`ds41-http`）。单个二进制覆盖全部模型，`start.sh ds41|ds41-tp2|ds41-tp3|qwen4` 一键切换。

---

[**v0.5.1 发布说明**](docs/release-notes.md) · 降低空闲 CPU 占用，TP3 解码时每台节点节省约一个 CPU 核。

## DeepSeek-V4.1-Flash-1214 权威速度表（v0.5.0 — 纯 Rust + CUDA 13.5）

> 下表全部数据均在 **DeepSeek-V4.1-Flash-1214** 线上 HTTP 服务以**100% 数学无损配置**（强制保留官方 `WO_A` BF16 舍入 `DS41_PF_LT_WOA=0`、`DS41_BATCH_INVARIANT=1`、`DS41_GLOBAL_LOOKUP=0`、GB10 默认时钟不锁频、`deferred warm-up` 完成后）实测。冷预填零前缀命中（32K 实际输入 32,748 token）。开源脚本 `engine-rs/profiles/ds41-1214*.env` 默认启用全部纯代码无损优化；参考 32K 数据另包含可选的本地 ES09 Engram 尺度索引（可用 `examples/ds41_pack_engram.rs` 从官方检查点构建）及可选加载期筛选/预取表。

[部署与 TP2/TP3 指南](docs/ds41.zh-CN.md) · [1214 升级指南](docs/ds41-1214.zh-CN.md) · [版本历史与发布说明](docs/release-notes.md) · [官方权重 (HF)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)

| 类别 | 场景 / 长度 | 模式 / 并发 | TP3 速度（3× DGX Spark，CUDA 13.5） | TP2 速度（2× DGX Spark，CUDA 13.5） |
| --- | --- | --- | ---: | ---: |
| **冷预填（E2E HTTP）** | `32K`（32,748 tok） | 客户端校准 / 引擎 | **14,616 tok/s**（引擎 `14,164`，TTFT **2,316 ms**，较 v0.4.4 **+34.9%**） | **9,667 tok/s**（引擎 `9,390`，TTFT **3,501 ms**，较 v0.4.4 **+63.8%**） |
| **冷预填（E2E HTTP）** | `4K` | 客户端校准 | **7,658–7,867 tok/s**（TTFT **597–607 ms**） | **4,587 tok/s**（TTFT **1,002 ms**） |
| **贪心解码（T=0）** | `prose`（经典单提示） | `c1` | **89.2 tok/s**（v0.4.4 为 85.0） | **55.4 tok/s**（v0.4.4 为 52.3） |
| **贪心解码（T=0）** | `prose-5`（5 提示多样均值） | `c1 / c4` | **72.5 / 121.6 tok/s**（`35.2 ms/rd`，较 v0.4.4 **+9.2% / +9.5%**） | **49.5 / 82.9 tok/s**（较 v0.4.4 **+18.4% / +21.0%**） |
| **贪心解码（T=0）** | `code`（代码生成） | `c1 / c4`（固定顺序 `c4`） | **133.4 / 227.8 tok/s**（固定顺序 **284.4**） | **84.2 / 141.8 tok/s**（固定顺序 **197.3**） |
| **贪心解码（T=0）** | `structured`（结构化） | `c1 / c4`（固定顺序 `c4`） | **505.6–516.6 / 516.3 tok/s**（固定顺序 **593.3**，较 v0.4.4 **3.2×**） | **230.5 / 285.6 tok/s**（固定顺序 **326.9**，较 v0.4.4 **2.2×**） |
| **长上下文 Agent（45K）** | **`T=1.0` 思考 / `T=1.0` 改码 / `T=0` 复述** | `c1`（`ds41_agent_bench.py`） | **192.5 / 148.6 / 173.8 tok/s**（Gumbel-max L0 逐位一致） | **70.7 tok/s**（短 `COPY_BENCH`） |
| **资源容量与启动** | KV 池 / 驻留 / 冷启动 | — | **2.0M tok（`1.83 GiB/卡`）/ 100% 常驻 / ~11s 启动** · 1M 上下文 | **1.1M tok（`0.99 GiB/卡`）/ S2 NVMe 缓存 / ~15s 启动** · 1M 上下文 |

### v0.5.0 核心更新亮点

- **TP3 +35% / TP2 +64% 32K 冷预填（`14,616` / `9,667 tok/s`）**：自然 K 布局常驻 `W1`/`W3` + 16-tile 条带（`DS41_MX_NATURAL=1`、`DS41_MX_STRIPE=16`）、双阶段 Engram 流水线（`DS41_ENGRAM_PIPE=5`）与精确固定除数索引（`DS41_ENGRAM_FIXED=1`）、`TOA` halo/pair/Q8/RoPE 融合、`G12` 分组投影、`DS41_PREFILL_CHUNK_IDLE=32768`，并严格保留 `WO_A` 到 FP8 `WO_B` 之前的官方 BF16 舍入边界（`DS41_PF_LT_WOA=0`）。
- **结构化解码 3.2× 提速（TP3 `c1` `506–517 tok/s`、固定顺序 `c4` `593`）与全场景解码提速（`prose 89.2 / code 133.4`）**：63 行多项式模式草稿（`DS41_PATTERN_DRAFT=63`）、解码器 MXFP4 权重复用（`DS41_MX_X8_REUSE=1`）、按列归约合并 mHC（`DS41_HC_COLUMNS=1`、`DS41_HC_PAIRED=1`）、C7 相邻线程块排布（`DS41_C7=5`、`DS41_C7_NEIGHBOR=1`）、宽线协议 RDMA（`DS41_ARN_WIRE=wide`）与精确认证 `PACK6` 输出头粗筛（`DS41_HEAD_PACK6=1`）。
- **原生编码器续算、在途前缀共享与单图内存复用**：4 帧内存快照池（`DS41_PROMPT_SNAPSHOT=fit4`）、活跃请求在途前缀共享（`DS41_SHARE_ACTIVE=1`）、内存分叉交接（`DS41_RESTORE_FORK=1`），以及单图内存前缀与图尾边界复用（`DS41_IMAGE_SNAPSHOT=1`，`pic.end() >= 128`，精确 RGB 像素与几何校验、高 KV 压力下父槽免驱逐保护、并发写盘围栏与纯内存续算）；可选 `DS41_STRICT_PREFIX=1` 开启严格审计模式。
- **TP2 冷专家缓存深度升级**：分段暂存池（`DS41_EXPERT_STAGE_ARENA=1`）、12 层桥接携带（`DS41_EXPERT_BRIDGE=72`）、有序扫描调度与 8 波异步验证预取，推动 TP2 32K 预填 `5.9K → 9.7K`、`prose-5 c1` `41.8 → 49.5 tok/s`。
- **Qwen4 精度加固与 Qwen3.8 退役**：Qwen4 保留预填全部三项 BF16 激活项、按确定性路由顺序归约 FP8 预填专家贡献、修复图像/视频高维跨步拷贝（patchify）并在触碰 CUDA 前完成配置强校验；正式退役 Qwen3.8-Flash-Next（历史版本见 `v0.4.6`）并清理过时服务参数。
- **拓扑感知停机与 `ds41_pack_engram` 工具**：`stop-ds41.sh` 自动识别在线 TP 拓扑并在 TP2 降级遇 rank 2 SSH 不可达时发出明确告警；新增 `examples/ds41_pack_engram.rs` 支持从官方检查点本地生成带校验的 ES09 Engram 尺度索引。

> **关于 `DS41_GLOBAL_LOOKUP`**：`v0.5.0` 在 `profiles/ds41-1214.env` 中默认 `DS41_GLOBAL_LOOKUP=0`，确保多租户时序隔离与干净冷提示测速；单人集群可在 `spark.env` 中设为 `1` 开启跨请求 n-gram 复用。

---

## 全模型速览

| | **DeepSeek-V4.1-Flash-1214** | **Qwen4-35B-A3B（`E6AH-X6` / FP8）** |
| --- | --- | --- |
| 硬件 | 3× DGX Spark（TP3）或 2×（TP2） | 1× DGX Spark |
| 架构 | 40 层（20 编码 + 20 解码）：压缩稀疏注意力 + 分层索引器、384 专家 top-6 MoE、Engram n-gram、mHC | 40 层混合 GDN + QSA 稀疏注意力、256 专家 MoE、PLE n-gram |
| **解码 — prose 贪心**（`c1 / c4`） | TP3 **89.2**（`prose-5` **72.5 / 121.6**）· TP2 **55.4**（`prose-5` **49.5 / 82.9**）tok/s | `E6AH-X6` **96.9 / 193.1** · FP8 **75.2 / 152.0** tok/s |
| **解码 — structured 贪心**（`c1 / c4`） | TP3 **505.6–516.6 / 516.3**（固定顺序 **593.3**）· TP2 **230.5 / 285.6** tok/s | `E6AH-X6` **138.5 / 257.4** · FP8 **103.3 / 201.2** tok/s |
| **冷预填（线上 32K）** | TP3 **14,616**（引擎 **14,164**）· TP2 **9,667**（引擎 **9,390**）tok/s | `E6AH-X6` **3,139–3,389** · FP8 **3,078–3,280** tok/s（4K–64K） |
| **最大上下文 / KV 池** | **1M**（TP3 **2.0M** 池 · TP2 **1.1M** 池） | **1M**（按需增长 KV 池） |
| **冷启动时间** | **~11 s**（TP3）/ **~15 s**（TP2 含热种子） | **6.3–7.3 s** |
| 投机解码 | DSpark + 63 行模式草稿 + 全历史 `T=1.0`/`T=0` 双哈希查找 | 原生 MTP + 提示查找 |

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

| 组件 | DeepSeek-V4.1-Flash | Qwen4-35B-A3B |
| --- | --- | --- |
| 路由专家 | 官方 **MXFP4**（E2M1 + E8M0/32） | 官方 FP8 128×128（或 EXL3 6 bpw） |
| 稠密权重（预填） | 官方 FP8（32×32）/ BF16（保留 `WO_A` BF16 舍入） | BF16（或 EXL3 6/4-bit） |
| 稠密权重（解码） | 官方 FP8 / BF16 块缩放 GEMV | 无损 C12 分组 GEMV |
| **KV 缓存** | 官方**物理打包 FP4** 全局 + FP8 128-tok 窗口 | FP16 |
| 输出头 | BF16（`PACK6` 粗筛认证精确验证；草稿可用 FP4） | BF16（FP8 粗筛认证精确验证） |

精度分级：**L0** 逐位一致，**L1** 舍入级无损（不劣于 FP32 参考），**L2** 仅影响草稿路径（主模型输出无损），**L3** 显式有损。

### 上下文长度与并发

| | DeepSeek-V4.1-Flash（TP3 / TP2） | Qwen4-35B-A3B |
| --- | --- | --- |
| 最大上下文 | **1,048,576 token** | **1,048,576 token** |
| KV 池内存占用 | **TP3：2.0M 池（~1.83 GiB/卡）** · **TP2：1.1M 池（~0.99 GiB/卡）** | 按需颗粒增长 KV 池 |
| 默认并发序列 | **8**（TP3）/ **4**（TP2） | **8** |
| 批量投机验证 | 是（TP3 最高 **8** 路 64 行批不变；TP2 最高 **4** 路） | 是（最高 8 路） |
| 前缀复用 | 内存快照（`fit4`）+ 在途前缀共享 + 单图内存复用 + 增量 NVMe 缓存（`DS41_PCACHE`） | 内存 + NVMe 前缀缓存（`QWEN_PCACHE`） |

---

## 项目特性

- **专为 DGX Spark（GB10 / sm_121）打造**：自研 CUDA 内核针对 sm_121 共享内存与寄存器预算深度调优（解码热路径零栈溢出），原生调用块缩放 MXFP4/FP8 张量核 MMA，全解码/验证形状 CUDA Graph 捕获，按统一内存 `MemAvailable` 自动定容。
- **双机 / 三机 ConnectX-7 RoCE 张量并行**：自研 N 路 RDMA All-Reduce / Reduce-Scatter / All-Gather（按子网自动配对直连双口、固定求和顺序、12–50 µs、BF16 解码合并线协议，DS41 无需 NCCL 组）。
- **统一多模型引擎与生产级接口**：OpenAI 兼容 HTTP API（`/v1/chat/completions`、`/v1/completions`、`/v1/models`、`/tokenize`、`/detokenize`、`/health` 与 Prometheus `/metrics`），支持工具调用、思考内容分离、图片/视频输入、CUDA VMM 原地增长 KV 池与 NVMe 持久化前缀缓存。
- **数学无损优先**：DeepSeek-V4.1-Flash 原样运行官方 MXFP4/FP8 权重（含双机 TP2 无损 2-bit `S2` 缩放压缩与 `io_uring` 冷专家流式读取），默认开启批不变计算（`DS41_BATCH_INVARIANT=1`）与启动前跨 rank 配置强校验。

---

## 快速开始（发布版二进制）

要求：NVIDIA DGX Spark（GB10），DGX OS / Ubuntu 24.04，支持 CUDA 13.5 的 NVIDIA 驱动（`580.178.04+`）与 `libibverbs`。
**无需 PyTorch / LibTorch**（且 **DeepSeek-V4.1-Flash 运行时零 Python**——`spark-engine ds41-http` 为纯 Rust 单二进制）。DeepSeek-V4.1-Flash 支持 **3 台（TP3）** 或 **2 台（TP2）** ConnectX-7 直连 Spark；Qwen4 单台即可运行（仅需轻量 Python 前端包，无需 PyTorch）。完整指南见 [docs/deploy.zh-CN.md](docs/deploy.zh-CN.md)、[docs/ds41.zh-CN.md](docs/ds41.zh-CN.md)、[docs/ds41-1214.zh-CN.md](docs/ds41-1214.zh-CN.md)。

```bash
# 1. 下载发布包（多节点模型需放在每台节点的相同路径）
sudo mkdir -p /opt/spark-engine && cd /opt/spark-engine
curl -fL https://github.com/fly9i/spark-engine/releases/download/v0.5.1/spark-engine-v0.5.1-linux-aarch64-cu135-sm121.tar.gz \
  | sudo tar xz --strip-components=1

# 2. 可选轻量 Python 环境（无需 PyTorch —— 仅用于 Qwen4 前端、下载模型或导出 Engram 哈希）
python3.12 -m venv .venv
.venv/bin/pip install jinja2 tokenizers numpy pillow av tiktoken sympy "huggingface_hub[cli]"

# 3. 下载模型（请先阅读对应许可证）
PATH=$PWD/.venv/bin:$PATH scripts/download-models.sh ds41-1214 /models   # 或：qwen4, ds41 (1017)

# 4. 编辑配置并启动（ds41 需先按 docs/ds41-1214.zh-CN.md 完成一次性分片；TP2/TP3 画像已内置）
cp spark.env.example spark.env && $EDITOR spark.env
engine-rs/serve/start.sh ds41            # 或：ds41-tp2 / ds41-tp3 / qwen4

curl http://localhost:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"你好！"}],"max_tokens":200}'
```

带版本号的发布归档（例如 `spark-engine-v0.5.1-linux-aarch64-cu135-sm121.tar.gz`）位于 [Releases 页面](https://github.com/fly9i/spark-engine/releases)。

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
| [docs/release-notes.md](docs/release-notes.md) | 完整版本历史与各版本发布说明（`v0.5.1` 及更早版本） |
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
*（Qwen3.8-Flash-Next 已于 `v0.5.0` 退役，历史支持见 [`v0.4.6`](https://github.com/fly9i/spark-engine/releases/tag/v0.4.6)；GLM-5.3-Flash 已于 `v0.4.0` 退役，见 [`v0.3.32`](https://github.com/fly9i/spark-engine/releases/tag/v0.3.32)。）*

构建或运行时使用的第三方软件见 [THIRD_PARTY.md](THIRD_PARTY.md)。

## 许可证

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)（`LicenseRef-MITNC-1.0`）。
