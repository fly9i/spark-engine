![spark-engine](docs/assets/banner-tp3.png)

# spark-engine

[English](README.md)

一个为 **NVIDIA DGX Spark（GB10，aarch64，CUDA 13 / sm_121）** 从零写的推理引擎，用一套 OpenAI 兼容接口服务三个大型
MoE 模型，带投机解码、支持 1M token 上下文：

- **GLM-5.3-Flash**（EXL3 4-bit）：**两台或三台 DGX Spark**（经 ConnectX-7 RoCE 链路做张量并行），配 DFlash2 草稿器；
- **DeepSeek-V4.1-Flash**（官方 MXFP4/FP8 检查点，`-1017` 和 `-1214`）：**两台或三台 DGX Spark**（TP3 全内存常驻，或 TP2 无损
  2-bit `S2` 冷专家 NVMe 缓存 + 1M 内存 KV），DSpark 投机解码、Engram 表从 NVMe 流式读取、图片输入；
- **Qwen3.8-Flash-Next**（EXL3 4-bit）：**单台 DGX Spark**，原生 MTP 草稿、图片/视频输入、完整混合架构；
- **Qwen4-35B-A3B**（**推荐权重：`E6AH-X6` 6-bit 主干 / 6-bit 路由专家版本**，直接从原始 FP16/BF16 量化而来，损失较官方 FP8 更小、速度更快、显存更省；同时支持官方 FP8 与 `E4AH-X6`）：**单台 DGX Spark**，原生 MTP 草稿、支持 **NVMe Engram/PLE 流式读取（`QWEN4_PLE_NVME=1`）** 与 **NVMe 前缀缓存（`QWEN_PCACHE=1`）**、图片/视频输入与官方提示编码（[docs/qwen4.zh-CN.md](docs/qwen4.zh-CN.md)）。

所有影响性能的部分都是本项目自研代码——EXL3 的 GEMM/MoE 内核、GDN/KDA 线性注意力与稀疏注意力内核、投机解码状态机、
RDMA all-reduce、FP8 KV、NVMe 前缀缓存、服务前端。只链接 PyTorch 的 libtorch（张量胶水、cuBLAS、NCCL）和 EXL3 反量化
内核。一个二进制跑所有模型，`start.sh glm|glm3|ds41|ds41-tp2|ds41-tp3|qwen|qwen4` 选一个。

## DeepSeek-V4.1-Flash-1214 升级与实测

[完整升级步骤](docs/ds41-1214.zh-CN.md) · [Hugging Face 官方权重](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [可选消融参数（TP3）](docs/abliteration.zh-CN.md#deepseek-v41-flash-1214-tp3)

已经跑通 1017 的用户可以沿用引擎二进制。**先更新 Python 前端和启动脚本，再用 1214 权重重新切分。** TP3 与 TP2 共用原始权重，分片目录各自独立。双机还要生成 MX 和 S2 专家库。只准备实际使用的拓扑即可。

### 只更新脚本

源码安装在 main 分支执行 `git pull --ff-only origin main`。使用 v0.3.28 或 v0.3.29 压缩包的用户，在每台机器执行以下命令即可更新到支持 256K 最高档输出预算的前端和相关脚本，无需重新下载完整 Release。请先保存自定义修改。脚本会校验文件并备份，保留 `spark.env` 和现有二进制。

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

更新脚本不会切换模型。运行中的 1214 服务重启后，`max` 档默认输出预算从 v0.3.29 包中的 128K 增至 256K。已有 1214 分片可直接复用。

首次升级到 1214 时，用 `PATH="$PWD/.venv/bin:$PATH" bash scripts/download-models.sh ds41-1214 /models` 下载新权重，再按[分片、启动、验证与回退步骤](docs/ds41-1214.zh-CN.md)操作。`ds41` 下载项仍对应 1017。

### 1214 解码速度

2026-12-14，DGX Spark，200 Gb/s RoCE 直连。单位为 tok/s，多路列为总吞吐。TP2 为连续三轮中位数，TP3 为单轮实测。

| 模式 | 任务 | 单路 | 2 路 | 4 路 |
|---|---|---:|---:|---:|
| TP2 | 自然语言 | 47.3 | 63.5 | 85.3 |
| TP3 | 自然语言 | 82.5 | 109.9 | 138.2 |
| TP2 | 结构化计数 | 96.4 | 140.7 | 182.8 |
| TP3 | 结构化计数 | 154.0 | 206.3 | 281.1 |
| TP2 | 代码 | 67.1 | 110.7 | 114.1 |
| TP3 | 代码 | 122.7 | 159.5 | 201.1 |

两种拓扑使用同一个本地构建。按 `bench/ds41_decode_bench.py` 的计时方式，每轮预热 32 token，每路上限 256 token，贪心解码，关闭思考，`DS41_GLOBAL_LOOKUP=0`。TP2 使用 NVMe S2 专家缓存，未加载 1017 热专家列表。三轮单路自然语言分别为 39.5、50.2 和 47.3 tok/s。这些数据与旧版 400-token 测试的口径不同。

**长输入首 token 延迟**。两个不同的 32,744-token 请求均未命中前缀缓存。重放首条请求时，两种拓扑都命中 32,743 个 token。

| 模式 | 首条 | 第二条 | 重放首条 |
|---|---:|---:|---:|
| TP2 | 8.33 s | 8.30 s | 978 ms |
| TP3 | 4.96 s | 4.65 s | 233 ms |

**DeepSeek-V4.1 服务更新**。TP3 默认开启批不变计算，TP2 调整专家缓存自动预算。详见[实测、配置与逐轮统计](docs/ds41.zh-CN.md)。

## 概览

**解码测速方法**（DeepSeek 2026-10-30，v0.3.9；Qwen 2026-10-29，v0.3.8；与 DGX Spark 社区常用的方法一致）：用 `bench/decode_bench.py` 测运行中的服务，两种提示——
*prose*（逐步讲解哈希表原理）与 *structured*（从 1 数到 200）——每个请求输出 400 token，1~4 路并发（多路时每路提示前加一行 `Request ID: decode-<i>`），
每档 5 次取中位数。每行注明采样方式：**贪心、关思考**（温度 0）或 **T 1、开思考**（温度 1，思考 token 计入）。聚合 = 全部解码 token ÷ 从最早一路首 token
到最晚一路末 token 的时间窗。GLM 的数据较旧（2026-10-08，v0.1.1，贪心、关思考，多路用句尾 `(stream i/n)` 而不是 `Request ID` 行）。预填、TTFT 与启动：
DeepSeek 预填 2026-10-30，Qwen 预填 2026-10-29，启动 2026-10-28。更多见 [docs/benchmarks.zh-CN.md](docs/benchmarks.zh-CN.md)、[docs/ds41.zh-CN.md](docs/ds41.zh-CN.md#7-性能)。DeepSeek 与 Qwen 在
[测试系统与 GPU 频率](#测试系统与-gpu-频率)所述的更新后系统上、默认 GPU 时钟下测得（连续满载，每秒采样时钟，未记录到降频）；GLM 一列是旧数据（DGX OS 7.5.0，GPU 时钟锁定 2,200 MHz）。

| | **GLM-5.3-Flash** | **DeepSeek-V4.1-Flash** | **Qwen3.8-Flash-Next** |
| --- | --- | --- | --- |
| 硬件 | 2× DGX Spark（TP2，RoCE）；也支持 3× | 3× DGX Spark（TP3，RoCE 全互连）；也支持 2×（TP2） | 1× DGX Spark |
| 架构 | 45 层：KDA 线性注意力 + MLA/DSA 稀疏注意力，288 专家 MoE | 40 层（20 编码器 + 20 解码器）：带分层 indexer 的压缩稀疏注意力，384 专家 top-6 MoE，Engram n-gram 表，mHC | 48 层：门控 DeltaNet + QSA 稀疏注意力，512 专家 top-10 MoE，逐层 n-gram |
| **解码 — prose，贪心、关思考**（1/2/3/4 路） | 52.9 / 66.5 / 73.3 / 82.9 tok/s | **最高 82.1（72–82.1）/ 109.3–119.9 / 120.2 / 138.4–138.9 tok/s**（`v0.3.26` TP3；[测速条件](docs/benchmarks.zh-CN.md#v0326-测速条件与实测结果)） | 68.4 / 98.0 / 122.4 / 139.2 tok/s |
| **解码 — structured，贪心、关思考**（1/2/3/4 路） | 92.5 / 119.1 / 158.0 / 168.0 tok/s | **143.9–144.9 / 196.8–199.9 / 209.7 / 240.3–245.0 tok/s**（`v0.3.26` TP3） | 157.8 / 230.7 / 280.1 / 310.3 tok/s |
| **解码 — prose，T 1、开思考**（1/2/3/4 路） | 未测 | 57.2 / 82.2 / 95.0 / 105.5 tok/s | 51.2 / 74.3 / 90.9 / 103.8 tok/s |
| **解码 — structured，T 1、开思考**（1/2/3/4 路） | 未测 | 109.2 / 153.3 / 153.5 / 180.9 tok/s | 122.7 / 78.1 / 100.9 / 108.0 tok/s |
| **prefill** | ~1,560 tok/s（10K–55K 提示） | **v0.3.26**：TP3 离线 **7,435 tok/s** / 线上 **7,157 tok/s**（32K），131K 离线 **7,199** / 线上 **6,692 tok/s**；TP2 32K 离线 **4,615** / 线上 **4,370 tok/s**；支持 1M 上下文 | ~2,000 tok/s（13K–77K 提示） |
| **TTFT**（短提示） | ~370 ms | **~167 ms**（`v0.3.23` TP3）；7K 提示从 NVMe 前缀缓存恢复时 185 ms | ~140 ms |
| **启动**（加载→可服务） | ~33 s | ~16 s（冷启动，分片直接从 NVMe 读） | ~19 s（冷启动） |
| 投机解码 | DFlash2 草稿器，树/链验证 | DSpark（检查点自带的草稿级），每序列草稿数由代价模型决定 | 原生 MTP + prompt-lookup |

"prose" = 长篇解释（草稿接受率低）；"structured" = 从 1 数到 200（接受率高）。因为有投机，解码速度和文本相关。

### DeepSeek-V4.1-Flash 打包 FP4 KV（TP3 默认 3M）、TP2 视觉卸载与混合 NVMe I/O：v0.3.30（2026-12-17）

`v0.3.30` 为 **DeepSeek-V4.1-Flash** 的 **TP2（双机）与 TP3（三机）** 带来新一轮**数学无损**显存与 NVMe I/O 优化（64/64 单元测试含严格逐比特 `packed_kv_bitwise_exact`、`ds41-golden` `decode top1 = 100%` 且单/批一致性 `0.000e0`、`serve_test` 9/9、rank 1 跨块 `vision_e2e` 全通过）：

- **官方物理打包 FP4 KV（`DS41_KV_PACKED=1`，L0 逐位无损，TP2/TP3 默认开启）**：按模型原生 E2M1 FP4 格式物理打包存储 KV（4-bit nibble + 每 32 元素 E8M0 scale，16B 对齐 `288 B / 80 B`），在 `sparse_attn_online_kernel` 与 `index_score_tiled_kernel<true>` 中实现零额外 SMEM、100% 异步 `cp.async` 双缓冲解码。KV 池显存直降 **−70.4%**（`1.1M` KV：`3.34 GiB → 0.99 GiB/卡`），使 **TP3 默认升级至 3.0M token KV 池（`DS41_KV_TOKENS=3000000`，仅占 `2.62 GiB/卡`，每卡仍余 `10–13 GiB`）**，同时为 TP2 腾出 ~2.35 GiB 给常驻专家。
- **TP2 视觉编码器卸载至 rank 1（`DS41_VISION_RANK=1`，TP2 自动开启，TP3 保持 `0`）**：通过现有控制信道将 ~1.0 GiB 视觉编码器卸载至 rank 1（支持跨 4096-chunk 切片与自动释放），拉平 rank 0 内存瓶颈，TP2 自动槽位预算提升至 **10,387 / 15,360 个常驻路由专家（67.6%）**。
- **TP2 混合 `io_uring + pread-pool`（`DS41_EXPERT_IO_URING=1`，TP2 默认开启）**：小批量解码/验证 miss（`< 12`）走 `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN` + 预注册固定缓冲（`IORING_OP_READ_FIXED`，80×8.59 MiB）压低单次延迟，大批量预填自动切回 16 线程 `pread-pool` 吃满顺序吞吐。
- **明确正收益配置并入默认并精简示例配置**：将 `DS41_KV_PACKED=1`、`DS41_VISION_RANK`（自动）、`DS41_EXPERT_IO_URING=1`（混合）、`DS41_EXPERT_ORDERED=1`、`DS41_EXPERT_SCAN_PF=1`、`DS41_EXPERT_PRIOR=0.6`、`DS41_MOE_OUT_MB=2048`、`DS41_BATCH_INVARIANT=1` 并入默认，同时严格隔离 TP2 与 TP3 互斥参数（TP3 独享 `DS41_MEM_KEEP_PREFILL=1` 与 `DS41_KV_TOKENS=3000000`；TP2 独享 `DS41_EXPERT_CACHE=1` 与 `DS41_KV_TOKENS=1100000`）。示例文件 `engine-rs/serve/ds41-tp2.env.example` 与 `ds41-tp3.env.example` 已删除所有已默认的正收益项，仅保留路径与可选覆盖注释。

| DeepSeek-V4.1-Flash-1214（**v0.3.30**，贪心、关思考，`SD_FRESH=1`） | TP3（`1214`，3.0M KV） | TP2（`1214`，67.6% 热缓存 + 1.1M KV） |
| --- | ---: | ---: |
| 线上 HTTP 解码 `prose c1 / c2 / c4` | **82.2 / 110.9 / 138.2 tok/s** | **50.9 / 64.2 / 88.7 tok/s**（较 `v0.3.29` `c1 +7.6%`） |
| 线上 HTTP 解码 `code c1 / c2 / c4` | **121.8 / 174.2 / 197.9 tok/s** | **78.1 / 113.2 / 129.5 tok/s**（`c1 +16.4%`, `c4 +13.5%`） |
| 线上 HTTP 解码 `structured c1 / c2 / c4` | **152.1 / 259.3 / 280.0 tok/s** | **101.7 / 184.4 / 198.2 tok/s**（`c2 +31.1%`, `c4 +8.4%`） |
| 冷预填（`8K / 32K / 64K / 128K`；TP2 `8K / 16K / 32K / 64K`） | **6,277 / 6,977 / 7,040 / 6,838 tok/s** | **3,252 / 4,089 / 4,384 / 4,442 tok/s** |
| 32K TTFT（冷→重放） / 64K 解码 | 32K **4.78 s** · 64K 解码 **59.5 tok/s** | 32K **7.58 s → 456 ms**（`v0.3.29`: `8.30 s → 978 ms`） |

### DeepSeek-V4.1-Flash TP2/TP3 无损深度优化：v0.3.26（2026-12-11）

`v0.3.26` 为 **DeepSeek-V4.1-Flash** 的 **TP2（双机）与 TP3（三机）** 带来新一轮**数学无损**解码与专家缓存/预取优化（58/58 单元测试、TP3/TP2 `ds41-golden` `decode top1 = 100%` 且单/批一致性 `0.000e0`、`DS41_VERIFY_HEAD_CHECK=1` 零差异）：

- **43/43 全层注意力直出 MXFP8 `wo_a`（`DS41_WOA_DIRECT_Q8=1`，TP3/TP2 默认开启）**：`sparse_attn_kernel` / `attn_fin_kernel` 与 `rope_act_quant_q8_kernel` 直接输出 MXFP8 `(oq, os)` 送入原生 SM121 `mma_mx` 分组 `wo_a`（`fp8_gemv_mx_grouped_f32`，`REG: 128, STACK: 0`），注意力输出写带宽减半、**零额外 `act_quant` kernel launch**，TP3 线上 `decode_bench` 胜出 **11/14** 场景（`prose c1/c2/c4 +4.1%/+6.7%/+3.1%`、`structured c1 +4.0%`、`code c1/c2/c4 +2.4–2.7%`、`zh_prose +9.8%`）。
- **TP2 六项无损 MoE 专家缓存与预取升级**：零拷贝逻辑 **S3-FIFO** 分层（probation=192 + Ghost 队列 + SpecMD 复用间隔 EMA）、**AdapMoE + FATE** 浅层淘汰保护、**ExpertFlow** 逐层在线预取精准度 EMA 与 NVMe 队列反压、**MoE-SpeQ** MTP 草稿前提前 Layer-0 Token 预取、能量+重数 LFU 与行衰减预取排序、精细化预取门控（`KV=4, MIN_W=0.12, RANK_CAP=4, COACT=0`，无效 NVMe 预取大降 **−47%**），并打通全缓存路径 BF16 RDMA All-Reduce（`DS41_MOE_AR_B16=1`）。
- **首次部署热清单种子与 TP2/TP3 独立配置**：随仓提供 60 KiB 只读预热种子（`engine-rs/serve/seed/hot_experts_1017.bin`），TP2 首次启动缺省自动拷入本地（开箱即达 ~96% 命中率），`ds41-golden` 自动禁止覆写热清单防污染（`DS41_EXPERT_HOT_SAVE=0`）；引入逐偏移 `DS41_CHAIN2_CONF_BIAS=1.0,1.0,0.0` 与采样温度校准 `DS41_SPEC_CALIB=0.90,0.05`；提供独立的 `engine-rs/serve/ds41-tp3.env.example` 与 `ds41-tp2.env.example`。

| DeepSeek-V4.1-Flash（**v0.3.26**，热态，`GLOBAL_LOOKUP=0`，贪心、关思考） | TP3（3× DGX Spark） | TP2（2× DGX Spark，S2 NVMe 缓存 + 1M KV） |
| --- | ---: | ---: |
| 线上 HTTP 解码 `prose c1`（测速条件见 [docs/benchmarks.zh-CN.md](docs/benchmarks.zh-CN.md#v0326-测速条件与实测结果)） | **最高 82.1（72–82.1）tok/s** | **45.6–50.7 tok/s**（较 v0.3.23 +8%～+21%） |
| 线上 HTTP 解码 `prose c2 / c4` | **109.3–119.9 / 138.4–138.9 tok/s** | **67.4–69.1 tok/s**（`c2`） |
| 线上 HTTP 解码 `structured c1 / c2 / c4` | **143.9–144.9 / 196.8–199.9 / 240.3–245.0 tok/s** | **90.2–91.8 / 135.7–137.6 tok/s**（`c1 / c2`） |
| 线上 HTTP 解码 `code c1 / c2 / c4` | **114.0–116.0 / 144.4–148.5 / 179.4 tok/s** | **66.8–69.6 / 88.2–96.7 tok/s**（`c1 / c2`） |
| 预填（`32K` 线上 / 离线；TP3 `131K`） | **7,157 / 7,435 tok/s**（32K）· **6,692 / 7,199**（131K） | **4,370 / 4,615 tok/s**（32K） |

### Qwen4-35B-A3B：v0.3.17–v0.3.26（同步官方 1207 新版 MTP 与 v0.3.24 优化）

> **Qwen4-35B-A3B 推荐权重**：强烈推荐使用 **`E6AH-X6`（6-bit 主干 / 6-bit 路由专家）**——由原始 **FP16/BF16** 权重直接量化而来（而非二次量化自 FP8）。相比官方 FP8，**量化损失更小**（对原始 BF16 留出集 KL：`0.0215–0.0249` vs FP8 `0.0262–0.0277`）、**解码与预填更快**（`prose c1/c4 96.9 / 193.1 tok/s`、`structured 138.5 / 257.4`、`code 126.5 / 225.5`、`4K/16K/64K` 线上预填 `3,389 / 3,211 / 3,139 tok/s`、离线 12K `3,839 tok/s`）、**省 ~10 GiB 显存**（`74.4 GiB`，开启 NVMe PLE 后仅 **`55.3 GiB`**），同时完整支持 **NVMe Engram/PLE 流式读取（`QWEN4_PLE_NVME=1`）** 与 **NVMe 前缀缓存（`QWEN_PCACHE=1`，19K 对话恢复 TTFT `7.5 s → 0.22 s`）**。

单台 DGX Spark 运行 **Qwen4-35B-A3B** 支持官方 FP8 检查点，以及两个 EXL3 量化配方——**`E6AH-X6`**（**推荐**：6 bit 主干 + 6 bit 路由专家）与 **`E4AH-X6`**（4 bit 主干 + 6 bit 路由专家），由官方检查点叠加 Hugging Face 覆盖文件拼装。Qwen 官方在 2026-12-07 更新了新版 MTP 权重（`Qwen/Qwen4-35B-A3B-FP8` rev `96ea0a85`，仅替换 31–33 号分片，主干权重不变）；现有 EXL3 覆盖包均跳过 MTP 层，更新官方 FP8 底包后即可自动吃上新版 MTP 提速，无需重算量化。同一二进制、一台 DGX Spark（完整表格、更新前基线、测量方法与代价见 [docs/qwen4.zh-CN.md](docs/qwen4.zh-CN.md)）：

| | 官方 FP8（默认） | `E6AH-X6` | `E4AH-X6` |
| --- | ---: | ---: | ---: |
| 服务吞吐 tok/s，1 路（1207 新 MTP）：散文 / 结构化 / 代码 / 贪心 | **60.3 / 98.6 / 85.7 / 69.2** | **95.7 / 134.3 / 119.1 / 96.9** | **103.9 / 152.0 / 127.6 / 109.5** |
| 服务吞吐 tok/s，4 路（1207 新 MTP）：散文 / 结构化 / 代码 / 贪心 | **129.4 / 190.4 / 163.3 / 142.7** | **176.5 / 248.9 / 197.3 / 193.1** | **187.4 / 266.4 / 224.5 / 196.5** |
| 服务吞吐 tok/s，1 路（旧版 12-04 MTP） | 54.8 / 68.4 / 61.3 / 58.9 | 78.8 / 97.4 / 87.4 / 86.1 | 91.3 / 106.8 / 97.6 / 99.1 |
| 预填 tok/s，4K / 16K / 64K（`v0.3.24`） | **3280 / 3269 / 3078** | **3389 / 3211 / 3139** | 2994 / 3050 / 2892 |
| 常驻内存（1M token KV，开视觉） | 84.2 GiB | 74.4 GiB | 73.9 GiB |
| 困惑度 wikitext-2 / 中文维基（原始 BF16：6.5667 / 12.9297） | 6.5655 / 12.968 | 6.5702 / 12.986 | 6.6077 / 13.077 |
| 留出集 KL（对原始 BF16） | 0.0277 | 0.0249 | 0.0526 |
| 思考关生成类任务对 FP8 的合并差（95% CI） | — | −0.87 pp [−1.50, −0.25] | −0.83 pp [−1.55, −0.11] |

1207 新版 MTP 吞吐为 `decode_bench.py`（256 tokens，T = 1.0 开思考采样 + 散文 T = 0.0 贪心）；旧版 12-04 数据为 T = 0.7 开思考采样。开启 `QWEN4_PLE_NVME=1` 可将 20.48 GB FP8 n-gram 表留在 NVMe 上以 `O_DIRECT` 按需读（输出逐位不变，省 19.1 GiB、启动快约 2.3 s、预填不退、官方解码慢 1.4–3.1%）。因 128 GB 统一内存放得下官方 FP8 权重，本项目默认路径以保真为先（默认只开逐位不变的 L0 优化，舍入级 L1 与有损配方均为可选并附 KL 与代价，详见 [质量取向](docs/qwen4.zh-CN.md#6-质量取向)）。

### Qwen4-35B-A3B 数学无损预填与解码优化：v0.3.24（2026-12-10）

`v0.3.24` 为单机 **Qwen4-35B-A3B**（官方 FP8 默认与 `E6AH-X6` / `E4AH-X6` 配方）带来**数学无损的预填与解码全面加速**——经 54,566 行留出集对原始 BF16 验证，精度无退化反更贴近原始 BF16（`KL(B16 ‖ FP8)` 预填 `0.02796 → 0.02616`、解码 `0.02793 → 0.02668`，top-1 `95.59%`，`e2e.py` 27/27、`vision_e2e.py` 19/19 全过）：

- **预填无损加速**：`QWEN_BF16_TERMS` 默认设为 `1,hc=2`（`=2` 回退）并在 `bf16_gemm_planes` 单项路径接入 `cuBLASLt` `BF16×BF16→FP32`（`QWEN4_BF16_LT=0` 回退）；默认开启 `QWEN4_FP8_MOE_NOTOT=1` 与 `QWEN4_QSA_DB32=1`（均支持 `=0` 回退）；FP8 MoE 预填新增 `init_out_gate_kernel` + 融合 `down_a16_v2_kernel<true>`（FP32 `atomicAdd` 直写输出，消除 32.2 GB 中间量显存读写，`REG: 128, STACK: 0` / 2 CTAs/SM，`QWEN4_FP8_MOE_COMBINE=0` 回退）。
- **解码零栈溢出与占用率优化**：移除 `gemv_multi_kernel` 死路径 `deep` 分支（消除 `REG: 255 STACK: 208` 溢出）、`hc_down`/`hc_upmix` 去死 `PF=8`（`REG: 110/104 STACK: 0`）、`head_prep_kernel` 16B 对齐预转 `x → xf16` 配合 `PF=2` `head_fp8_kernel`（`REG: 110 STACK: 0`）、`R ≤ 8` 单遍流式 `up_kernel_s`/`down_kernel_s`（`REG: 90/86 STACK: 0`，`QWEN4_B128_STREAM=0` 回退），并默认启用与官方 BF16 模型一致的单平面 BF16 解码激活（`QWEN4_DEC_X1=1`，`gemv_multi_kernel` 降至 `REG: 122 STACK: 0`，`=0` 回退）。

以下为单机热态最快实测对比（线上 HTTP 服务，解码为贪心、关思考；预填均为无缓存命中的独立新提示）：

| Qwen4-35B-A3B（`v0.3.23` → **v0.3.24**） | `v0.3.23` | **v0.3.24** | 变化 |
| --- | ---: | ---: | ---: |
| 官方 FP8 线上 HTTP 解码 `prose`（`c1 / c4`） | 69.2 / 143.0 tok/s | **75.2 / 152.0 tok/s** | **+8.7% / +6.3%** |
| 官方 FP8 线上 HTTP 解码 `structured`（`c1 / c4`） | 99.3 / 194.8 tok/s | **103.3 / 201.2 tok/s** | **+4.0% / +3.3%** |
| 官方 FP8 线上 HTTP 解码 `code`（`c1 / c4`） | 90.4 / 169.1 tok/s | **94.2 / 173.3 tok/s** | **+4.2% / +2.5%** |
| 官方 FP8 线上 HTTP 预填（`4K / 16K / 64K`） | 2,730 / 2,687 / 2,647 tok/s | **3,280 / 3,269 / 3,078 tok/s** | **+20.2% / +21.7% / +16.3%** |
| 官方 FP8 离线 12K 预填 | 3,061 tok/s (4.01 s) | **3,710 tok/s (3.31 s)** | **+21.2%** |
| `E6AH-X6` 线上 HTTP 预填（`4K / 16K / 64K`） | 2,936 / 2,839 / 2,755 tok/s | **3,389 / 3,211 / 3,139 tok/s** | **+15.4% / +13.1% / +13.9%** |
| `E6AH-X6` 离线 12K 预填 | 3,232 tok/s (3.80 s) | **3,839 tok/s (3.20 s)** | **+18.8%** |

### DeepSeek-V4.1-Flash 数学无损解码优化：v0.3.23（2026-12-10）

`v0.3.23` 聚焦 **TP3（三机）与 TP2（双机）** 同一份代码的**数学无损解码加速**（官方原版 MXFP4/FP8 权重，黄金集 KL 无退化、`decode top1 = 100%`、`DS41_VERIFY_HEAD_CHECK=1` 与精确 C12 零差异）：

- **零栈溢出（`STACK: 0`）解码算子融合**：4-warp `route_small_kernel`、融合 `swiglu_quant_fp8_kernel`、`embed_slice_b16_kernel`、单 CTA/行跨步 `rms_norm_q8_1row_kernel`（`DS41_DECODE_NORM_Q8=1`）、`f32_to_act_quant_fp8_kernel`、通用 `rmsn_rope_act_quant_row_kernel`（支持 `head_dim <= 1024`，命中 DS41 `head_dim=512`）与单次发射跨层 `mtp_seed_kv_commit_kernel`。
- **MoE 与 RDMA 路径优化**：路由专家与 FP8 GEMV 启用 `__ldcs` 流式加载、`up_mx<1, 8>` 寄存器压缩至 `REG: 120/128, STACK: 0`（2 CTAs/SM）、融合 `combine_kernel_b16` + BF16 线缆 RDMA All-Reduce（`DS41_MOE_AR_B16=1`，通信量减半），以及高优先级侧流掩盖共享专家 MLP（`DS41_SIDE_PRIO=1`）。
- **验证头与 MTP 图融合**：`fp8_head_prep_kernel` 一次性预转 `x -> x_f16` 配合 `PF=2` `fp8_head_coarse_mma`（`4 CTAs/SM`，与精确 C12 逐位一致）、`mtp_body_graph` 融合 `hc_mixes_jobs` + `hc_post_pre`、重标定 `DS41_SPEC_COST=25.0,0.5,3.5`，线上服务脚本默认切换为无损极速配置（`DS41_BATCH_INVARIANT=0`、`DS41_SPEC_TREE=0`）。

以下为热态最快实测结果（`DS41_GLOBAL_LOOKUP=0`，贪心、关思考，预填均为无缓存命中的独立新提示）：

| DeepSeek-V4.1-Flash（`v0.3.22` → **v0.3.23**） | `v0.3.22` | **v0.3.23** | 变化 |
| --- | ---: | ---: | ---: |
| TP3 线上 HTTP 解码 `c1` prose（`256 / 400 tok`） | 71.1 / 69.6 tok/s | **78.1 / 79.4 tok/s** | **+9.8% / +14.1%** |
| TP3 线上 HTTP 短提示 TTFT（`prose c1`） | ~229 ms | **167 ms** | **−27.1%** |
| TP3 线上 HTTP 解码 `c1`（`structured / code / qa`） | 140.0 / 111.2 / ~53 | **144.9 / 116.0 / 58.5 tok/s** | **+3.5% / +4.3% / +10%** |
| TP3 线上 HTTP 解码（`c1 / c2 / c3 / c4`，prose） | 71.1 / 108.4 / 122.7 / 139.6 | **78.1 / 101.5 / 120.2 / 135.2 tok/s** | `c1 +9.8%` |
| TP3 线上 HTTP 解码（`c1 / c2 / c3 / c4`，structured） | 140.0 / 197.0 / 228.6 / 262.8 | **144.9 / 199.9 / 209.7 / 245.0 tok/s** | `code`: 116.0 / 148.5 / 161.8 / 179.6 |
| TP3 线上 HTTP 预填（`32K / 131K`，wall-clock） | 6,604 / 6,594 tok/s | **7,157 / 6,692 tok/s** | **+8.4% / +1.5%** |
| TP3 离线预填（`32K / 131K`，真实文本） | 7,252 / 6,888 tok/s | **7,435 / 7,199 tok/s** | **+2.5% / +4.5%** |
| TP3 离线无投机解码（`B=1` / `B=4`） | 39.3–40.1 / 100.2 tok/s | **40.8 / 100.9 tok/s** | `24.51 / 39.62 ms` |
| TP2 线上 HTTP 解码 `c1 / c2`（`prose`） | 43.0 / 56.0 tok/s | **42.8 / 66.8 tok/s** | **`c2 +19.3%`** |
| TP2 线上 HTTP 解码 `c1 / c2`（`structured / code`） | `c1` 81.8 / 63.5 | **`c1` 84.5 / 61.9 · `c2` 133.0 / 88.4 tok/s** | `c1 struct +3.3%` |
| TP2 线上 HTTP 预填（`16K / 32K`，wall-clock） | 2,621 / 3,523 tok/s | **2,970 / 4,370 tok/s** | **+13.3% / +24.0%** |
| TP2 离线 32K 预填 / 32K 单步解码 | 4,548 / 18.8 tok/s | **4,615 / 23.1 tok/s** | **+1.5% / +22.9%** |

### DeepSeek-V4.1-Flash 统一 TP3 + TP2 预填与解码优化：v0.3.22（2026-12-10）

`v0.3.22` 为 **TP3（三机）与 TP2（双机）** 同一份代码带来了全栈预填与解码优化：MoE 路由与 KV 压缩器原生 BF16×BF16→FP32 Tensor Core GEMM（`DS41_BF16_TC_GEMM=1`）、双缓冲零溢出单遍 Online FlashAttention（`DS41_ATTN_ONLINE=1`）+ 融合逆 RoPE/`act_quant32`、16K 序列并行零停顿 `reduce-scatter`/front-attention 重叠流水线（`DS41_CED_GROUP=4`、`DS41_SP_FRONT_PIPE=1`、`DS41_SP_WOA_EXCH`）、`fp8_gemm_mx4`、硬件 `mma_mx_bid`、小 batch warp-shuffle 分组核（`DS41_GROUP_SMALL=1`），以及 TP2 提前异步冷专家预取与线上 `DS41_PCACHE_EVERY=2048` 降频——**理论无精度损失**，且保留一键 L0 逐比特回退（`DS41_ATTN_ONLINE=0 DS41_BF16_TC_GEMM=0`）：

| DeepSeek-V4.1-Flash（v0.3.21 → **v0.3.22**） | 基线（`v0.3.21`） | **v0.3.22** | 提升 |
| --- | ---: | ---: | ---: |
| TP3 离线 32K 预填（真实文本，ABBA） | 5,880 tok/s（`5,573 ms`） | **7,252 tok/s**（`4,519 ms`） | **+23.3%** |
| TP3 离线 131K 预填 | 5,626 tok/s（`23,299 ms`） | **6,888 tok/s**（`19,030 ms`） | **+22.4%** |
| TP3 线上 HTTP 32K / 131K 预填（含 1M KV + 前缀缓存落盘） | ~5,600 / 5,616 tok/s | **6,604 / 6,594 tok/s** | **+17.4–17.9%** |
| TP3 离线并发解码 `B=4` | 95.8 tok/s（`41.78 ms/step`） | **100.2 tok/s**（`39.94 ms/step`） | **+4.6%** |
| TP3 线上 HTTP 解码（`c1 / c2 / c3 / c4`，`GLOBAL_LOOKUP=0`，prose） | 67.4 / 92.8 / 109.3 / 124.7（旧顶表） | **71.1 / 108.4 / 122.7 / 139.6 tok/s** | **+5.5% 至 +16.8%** |
| TP3 线上 HTTP 解码（`c1 / c2 / c3 / c4`，`GLOBAL_LOOKUP=0`，structured） | 126.6 / 181.9 / 194.8 / 226.0（旧顶表） | **140.0 / 197.0 / 228.6 / 262.8 tok/s** | `code`: 111.2 / 144.3 / 167.3 / 185.8 |
| TP2 离线 32K 预填（`ExpertCache S2 + SPLIT`） | 3,571–3,651 tok/s | **4,486–4,548 tok/s** | **+24–27%** |
| TP2 线上 HTTP 预填（`4K / 8K / 16K / 32K`，wall-clock） | 1,146 / 1,880 / 2,476 / —（v0.3.20） | **1,449 / 2,343 / 2,621 / 3,523 tok/s** | **4K–8K +25–26%** |
| TP2 线上 HTTP 解码 `c1` / `c2`（prose / structured / code） | `c1` 42.7/84.1/61.7 · `c2` 61.6/142.7/79.4 | **`c1` 43.0/81.8/63.5 · `c2` 56.0/166.6/95.5 tok/s** | **`c2` struct +16.7% / code +20.3%** |

### DeepSeek-V4.1-Flash 双机 TP2 模式：v0.3.20（2026-12-09）

同一个 `spark-engine` 二进制现已同时支持 **三台 DGX Spark（TP3，默认）** 与 **两台 DGX Spark（TP2）**，仅通过配置（`DS41_WORLD=2` 或 `start.sh ds41-tp2`）切换（[docs/ds41.zh-CN.md](docs/ds41.zh-CN.md#9-双机-tp2-模式冷专家-nvme-s2-缓存)）。TP3 路径完全不变、零回退（4 路实测 `137.7 / 262.9 / 200.2 tok/s`，`serve_test` 9/9 + Vision 全通过）。

TP2 模式下，32-head 稀疏注意力内核自动按 `H > 24` 拆成两趟 16-head SMEM 通道，无损 2-bit `S2` 专家缓存池（`DS41_EXPERT_CACHE_S2=1`）在统一内存中常驻 **约 66.8% 路由专家**（约 `10,260 / 15,360` 槽位、命中率 **~97.5%**），同时完整保留 **1,048,576 token（1M）内存 KV 池**、视觉编码器与 DSpark 投机解码；冷专家由 16 线程 1 MiB `O_DIRECT` 池并发加载，并结合 Split-MoE prefill（`DS41_EXPERT_SPLIT_PREFILL=1`）与多行投机校验 Split-MoE（`DS41_EXPERT_SPLIT_VERIFY=1`）将 NVMe 读盘与热专家计算完全重叠：

| TP2（2× DGX Spark，1M KV + Vision + DSpark，v0.3.20） | prose | structured | code |
| --- | ---: | ---: | ---: |
| 1 路（`c1`，默认 `pread-pool`，TTFT 442 / 482 / 880 ms） | **42.7 tok/s** | **84.1 tok/s** | **61.7 tok/s** |
| 2 路（`c2`，聚合） | **61.6 tok/s** | **142.7 tok/s** | **79.4 tok/s** |
| 1 路（可选 `DS41_EXPERT_IO_URING=1`） | **43.0 tok/s** | **85.4 tok/s** | **63.1 tok/s** |
| Prefill（`4K / 8K / 16K`，默认 `pread-pool`） | **1,146 tok/s**（4K） | **1,880 tok/s**（8K） | **2,476 tok/s**（16K） |

### DeepSeek-V4.1-Flash：v0.3.19（2026-12-08）

三台 DGX Spark（TP3，默认 GPU 时钟，`DS41_BATCH_INVARIANT=1`，热 Engram 页缓存，贪心、关思考）严格 ABBA（`A1 → B1 → B2 → A2`）相对 v0.3.18 的实测对比（每路 256 token；在 `T=0`、`T=1.0`、`c4` 及 3K/18K 长上下文下主模型输出均与 v0.3.18 100% 逐位一致）：

| 解码，聚合 tok/s（v0.3.18 → **v0.3.19**） | prose | structured | code |
| --- | --- | --- | --- |
| 1 路（`DS41_GLOBAL_LOOKUP=0`） | 70.3 → **72.3**（+2.9%） | 127.1 → **144.2**（+13.4%） | 111.3 → **117.5**（+5.6%） |
| 4 路（`DS41_GLOBAL_LOOKUP=0`） | 130.6 → **137.6**（+5.3%） | 251.3 → **262.1**（+4.3%） | 187.6 → **198.8**（+6.0%） |
| 1 路（默认 `DS41_GLOBAL_LOOKUP=1`） | 71.1 → **72.1**（+1.4%） | 129.2 → **144.5**（+11.8%） | 111.6 → **119.4**（+7.0%） |
| 4 路（默认 `DS41_GLOBAL_LOOKUP=1`） | 132.4 → **135.7**（+2.5%） | 255.2 → **265.3**（+4.0%） | 191.9 → **212.4**（+10.7%） |

v0.3.19 默认新增优化（全部 L0/L2，主模型输出 100% 逐位一致）：短上下文索引旁路（`DS41_INDEX_BYPASS=1`）、Per-row FP8 Tensor Core 认证粗筛验证头 + 跨 rank `global_lb`（`DS41_VERIFY_HEAD_COARSE=1`，221 MB vs. 331 MB C12，`m=1..32` 约 1.08 ms）、≤11 行中段进图（`DS41_MID_GRAPH=1`, `DS41_MID_GRAPH_MAX=11`）+ `mtp_seed` 三层 `wkv` 合并（`DS41_MTP_WKV_STACK=1`），以及高置信单流自适应两块 DSpark 续推（`DS41_DSPARK_CHAIN2=1`, `MIN_P=0.88`, `MAX_D=8`, 因果前缀掩码）。

### DeepSeek-V4.1-Flash：v0.3.16（2026-11-28）

v0.3.16 在三台 DGX Spark（TP3，默认 GPU 时钟，`DS41_BATCH_INVARIANT=1`，贪心、关思考，为保证冷请求公平对比设
`DS41_GLOBAL_LOOKUP=0`）上相对 v0.3.15 的实测对比（`bench/ds41_decode_bench.py --types prose,structured,code --conc 1,2,4`，
每路 256 token，3 次取中位数）：

| 解码，聚合 tok/s（v0.3.15 → **v0.3.16**） | prose | structured | code |
| --- | --- | --- | --- |
| 1 路 | 69.7 → **70.9**（+1.7%） | 127.6 → **128.5**（+0.7%） | 112.1 → **111.7**（−0.4%） |
| 2 路 | 95.8 → **95.4**（−0.4%） | 188.2 → **189.2**（+0.5%） | 149.7 → **161.2**（+7.7%） |
| 4 路 | 128.3 → **132.3**（+3.1%） | 247.8 → **250.5**（+1.1%） | 184.1 → **194.3**（+5.5%） |

v0.3.16 默认新增优化（全部 22/22 贪心校验 100% L0 逐位一致）：原生 `sm_121a` MXFP4 草稿头（`DS41_DRAFT_HEAD_FP4=1`，117.3 MB vs. 220.9 MB FP8，草稿头提速 1.88×、每卡省 103.6 MB 显存）、Engram 分块 BF16 All-Gather（`DS41_ENGRAM_AG=1`，RDMA 字节降 6×）及树验证 / 17–32 行多流后台异步 gather、批量多流 `mtp_seed`（`DS41_MTP_SEED_BATCH=1`）、重标定投机代价与置信度默认值（`DS41_SPEC_COST=21,0.5,2.2`、`DS41_SPEC_CALIB=1.165,0.085;1,0`），以及跨请求 64K token 确定性环形查找缓存（`DS41_GLOBAL_LOOKUP=1`）。

> **`DS41_GLOBAL_LOOKUP=1` 的局限性说明（面向个人/小团队工作站默认开启）**：主模型对每条草稿都做严格校验，输出保持 100% L0 逐位一致，绝不会跨请求泄露内容；但（1）在多租户隔离服务中，跨请求 n-gram 命中会带来时序侧信道（响应加速），多租户场景请设 `DS41_GLOBAL_LOOKUP=0`；（2）运行重复提示词的冷请求基准测试时请设 `DS41_GLOBAL_LOOKUP=0`，避免跨轮记忆虚高跑分（上表全部发布数据均在 `DS41_GLOBAL_LOOKUP=0` 下测得）。

详见 [docs/release-notes.md](docs/release-notes.md)、[docs/ds41.zh-CN.md](docs/ds41.zh-CN.md#5-设置)。

### DeepSeek-V4.1-Flash：v0.3.15（2026-11-28）

v0.3.15 在三台 DGX Spark（TP3，默认 GPU 时钟，`DS41_BATCH_INVARIANT=1`，贪心、关思考）上相对 v0.3.13 / v0.3.14
基线的实测对比（`bench/ds41_decode_bench.py --types prose,structured,code --conc 1,2,4`，每路 256 token，v0.3.15
取 3 次中位数 vs. v0.3.14 基线 6 次中位数）：

| 解码，聚合 tok/s（v0.3.14 → **v0.3.15**） | prose | structured | code |
| --- | --- | --- | --- |
| 1 路 | 69.3 → **69.7**（+0.6%） | 127.1 → **127.6**（+0.4%） | 112.5 → **112.1**（−0.4%） |
| 2 路 | 95.9 → **95.8**（−0.1%） | 188.1 → **188.2**（+0.1%） | 147.2 → **149.7**（+1.7%） |
| 4 路 | 128.3 → **128.3**（0.0%） | 242.9 → **247.8**（+2.0%） | 184.1 → **184.1**（0.0%） |

单路上下文复用场景（贪心，同集群，v0.3.14 → **v0.3.15**）：Python 代码重构 93.9 → **110.1 tok/s**（+17.3%），重复结构化 JSON
105.6 → **122.5 tok/s**（+16.0%），代码/文档原文 RAG 复用 100.6 → **127.3 tok/s**（+26.5%）。五项优化（熔合 Markov 采样、单图 MTP
主体、32 行单次读 `wo_a`、Prompt Lookup 草稿延伸、DSpark 置信度树验证）均保持 L0 逐位一致且默认开启。详见
[docs/release-notes.md](docs/release-notes.md)、[docs/ds41.zh-CN.md](docs/ds41.zh-CN.md#5-设置)。

### DeepSeek-V4.1-Flash：v0.3.13（2026-11-11）

v0.3.13 发布时的实测（2026-11-11）：三台 DGX Spark（TP3，即下文[测试系统](#测试系统与-gpu-频率)，默认 GPU 时钟），
DeepSeek-V4.1-Flash-1017，默认设置加可选的条件钳制（`DS41_ABLATE_CLAMP`，与本 README 其他 DeepSeek 数据相同），贪心、关思考。
同一构建分别关、开 `DS41_BATCH_INVARIANT`（v0.3.13 起默认开：多路并发时每个请求的输出与它单路运行时完全相同）。
解码：`bench/ds41_decode_bench.py --types prose,structured,code --conc 1,2,4`（每路 256 token，32 token 预热，流式；
聚合 = 全部流的 token ÷ 从最早一路首 token 到最晚一路末 token 的时间窗）；按关、开、开、关的顺序启动服务四次，每次跑 3 遍，
**每格 n = 6 取中位数**——与上表（5 次取中位数）的脚本、提示集合和样本数都不同，请同口径比较。

| 解码，聚合 tok/s（关 / **开**） | prose | structured | code |
| --- | --- | --- | --- |
| 1 路 | 69.3 / **69.3** | 126.3 / **127.1** | 111.6 / **112.5** |
| 2 路 | 99.0 / **95.9** | 179.8 / **188.1** | 148.4 / **147.2** |
| 4 路 | 126.2 / **128.3** | 220.6 / **242.9** | 169.1 / **184.1** |

超出轮间波动（两次“关”的启动之间最多约 4%）的：开关开时 4 路 structured +10.1%、code +8.9%，2 路 structured +4.6%，
2 路 prose −3.1%；其余各格在波动范围内。预填（`bench/ds41_prefill_bench.py 5 8k,32k`，流式，速率 = 提示 token ÷ TTFT，
每个样本前缀唯一，5 次取中位数，热测，交替启动）开关开、关相同，与 v0.3.12 也相同：8K 5,404–5,477 tok/s，
32K 5,519–5,603 tok/s。在 `spark.env` 中设 `DS41_BATCH_INVARIANT=0` 可关闭。详见 [docs/release-notes.md](docs/release-notes.md)、
[docs/ds41.zh-CN.md](docs/ds41.zh-CN.md#5-设置)。

v0.3.12（2026-11-10，相同环境，每格只跑一次、`--max-tokens 400`，不能直接比较）：解码 1 / 2 / 4 路 prose 69.3 / 97.7 / 129.4，
structured 127.1 / 180.0 / 219.4，code 112.3 / 150.4 / 176.5 tok/s；预填 8K 冷 5,400 / 热 5,432，32K 冷 5,677 / 热 5,505 tok/s。

### 量化与运行时精度

| 部件 | GLM-5.3-Flash | DeepSeek-V4.1-Flash | Qwen3.8-Flash-Next |
| --- | --- | --- | --- |
| 路由专家（权重） | EXL3 **4 bpw**，mcg 码本 | 官方 **MXFP4**（E2M1 + 每 32 一个 E8M0） | EXL3 **4.05 bpw**（头 6、MTP 4），mul1 码本；专家和稠密层为 K = 2..6 的版本也可加载，专家还可为 K = 2.5（自校准版本） |
| 稠密权重 — prefill | 原精度（FP16），cuBLAS | 官方 FP8（32×32 块 scale）/ BF16，块缩放张量核 MMA | 原精度 |
| 稠密权重 — decode | **Q8**（int8 + 每 128 一个 FP32 scale，约 0.67% RMS；可选无损 12-bit C12） | 官方 FP8 / BF16，块缩放 GEMV | FP16（可选 int8 副本） |
| 注意力计算 | MLA/DSA 用 FP32/TF32；DSA indexer 稀疏 | 稀疏注意力，FP32 累加；FP4 indexer，官方 KV 格式 | QSA FP32 累加；学习式稀疏选择 |
| **KV cache** | **FP8**（e4m3） | 官方：FP8 窗口，FP4 压缩全局 KV | **FP8**（e4m3） |
| 输出头 | FP16 | BF16（FP8 副本仅用于草稿） | 6 bpw |

全程用的精度分级：**L0** 逐位相同、**L1** 舍入级（不劣于 FP32 参考）、**L2** 仅草稿侧、**L3** 有意的有损。有损项（L3）
是 FP8 KV cache 和 GLM 的 Q8 decode 稠密权重，二者都实测与参考等价；路由专家保留检查点自带的 EXL3 量化。DeepSeek 运行官方检查点
自带的格式：对官方参考的 prefill KL 为 0.0236，噪声地板为 0.0224。

### 上下文长度与并发

| | GLM-5.3-Flash | DeepSeek-V4.1-Flash | Qwen3.8-Flash-Next |
| --- | --- | --- | --- |
| 最大上下文（KV 预算） | **1,048,576 token** | **1,048,576 token** | **1,048,576 token** |
| 该预算下 KV 显存 | ~7.05 GiB / 节点（11 个 MLA 层，7,216 B/token） | ~3.3 GiB / 节点（1.1 M token 池） | ~14.0 GiB（12 个稀疏注意力 + MTP，14,364 B/token） |
| 默认并发序列 | 4 | 4 | 8 |
| 批量投机验证 | 是（多序列共用一次前向） | 是（最多 4 个序列，超过则普通批量解码） | 是（最多 8） |
| 前缀复用 | 内存存储 + NVMe 持久缓存（`GLM53_PCACHE`） | 内存存储 + NVMe 缓存（`DS41_PCACHE`，每 512 token 一个检查点） | 多轮 prompt 检查点 + NVMe 缓存（`QWEN_PCACHE`） |
| 超长上下文 > 262K | — | — | YaRN 缩放 |

GLM 与 Qwen 是混合架构：大多数层是线性/门控注意力，状态大小固定（不随上下文增长），所以 1M token 窗口只花 7–14 GiB KV。
DeepSeek 压缩全局 KV（一个共享 KV 头，FP4），每层只保留 128 token 的 FP8 窗口。GB10 的 128 GB 统一内存其余部分放权重。

## 本项目的特点

- **专为 GB10 编写**：内核按 sm_121 的共享内存/占用率限制设计；decode 权重重排成每条 warp 加载正好连续 512 B（贴近
  ~230–250 GB/s 流式读上限）；每个 decode 形状都捕获 CUDA 图；内存按统一地址空间上的 `MemAvailable` 分配。
- **两节点、三节点经 RoCE 做张量并行**，配自研的 RDMA all-reduce（固定求和顺序、两节点时与 NCCL 逐位相同、12–50 µs），并融进
  消费它的 hyper-connection 更新里；三节点时在直连全互连上做 N 路 RDMA all-reduce / reduce-scatter / all-gather，链路按子网配对。
- **一份代码、一个二进制、按模型配置**：PDL 启动、top-k 选择、mHC、KV 池（CUDA VMM，原地增长）、多模态画布和 NVMe 前缀缓存
  核心由三个模型共用。
- **确定性、图捕获的投机解码**，保持精确贪心语义：KDA 状态修正回放、MLA 共享基态、DSA 逐行选择、置信度截断的草稿树、
  prompt-lookup（copy）草稿。
- **自研 MoE**：一套模板化 EXL3 MoE 内核两个模型共用（融合式持久 decode；分组张量核 prefill），不依赖任何外部 MoE 库。
- **完整的多模态与长上下文服务**：图片/视频走模型自带视觉塔，1M token KV 池按 16K 粒度 LRU、KV 区间原地增长、NVMe 持久
  前缀缓存。
- **一个 OpenAI 兼容二进制**服务两个模型，带 Prometheus 指标和针对 GB10 统一内存的内存护栏。

## 功能

**两个模型通用**
- OpenAI 兼容 HTTP API：`/v1/chat/completions`（流式输出、usage、停止字符串、工具调用、与回答分离的推理内容）、
  `/v1/completions`、`/v1/models`、`/tokenize`、`/detokenize`、`/health`，以及使用 vLLM 兼容指标名的 Prometheus
  `/metrics`。
- 多序列并发，批量投机验证（多个序列共享一次前向），所有 decode 形状均使用 CUDA graph，FP8 KV 缓存，缓存池大小根据空闲内存确定。
- 图像和视频输入（OpenAI `image_url`、`video_url`、data URL、base64、HTTP(S)），由引擎内模型自带的视觉塔编码。
- 长上下文：1M token KV 预算；跨请求复用前缀。
- 针对 GB10 统一内存设计：权重、KV 和临时缓冲区的大小均按 `MemAvailable` 确定，启动脚本内置内存保护。

**GLM-5.3-Flash（两节点或三节点）**
- 在两台 DGX Spark 上做张量并行：基于 RoCE 的 NCCL，加上引擎自带的用于小消息的 RDMA all-reduce
  （固定求和顺序，与 NCCL 逐位一致，每次调用 12–50 µs）。三节点（`start.sh glm3`）：KDA 22/21/21 头，路由专家每个
  6/5/5 个 Hadamard 块，序列并行 prefill，N 路 RDMA（其在公开检查点上的验证状态见 docs/deploy.zh-CN.md）。
- EXL3 4 bpw 路由专家（每个 rank 288 个）运行在引擎的 MoE 内核上：decode 使用一个融合的常驻（persistent）内核
  （gate/up、SwiGLU、down），prefill 使用分组 tensor core GEMM，并启用 programmatic dependent launch。
- decode 稠密权重使用 Q8（int8 + 每 128 个一个 FP32 scale，按 512 字节加载分块排布）；另提供无损 12 bit 编码（C12）；
  prefill 以原始精度运行稠密权重。
- DFlash2 草稿模型，支持树/链验证、KDA（线性注意力）状态修正重放、MLA 共享基础状态、DSA 稀疏注意力选择和基于置信度的截断；
  支持复制（prompt-lookup）草稿。
- NVMe 上的持久化前缀缓存（`GLM53_PCACHE`）；提示词从已缓存序列分叉处保存分叉检查点。
- 可选 abliteration，默认关闭（[docs/abliteration.zh-CN.md](docs/abliteration.zh-CN.md)）：o_proj 移植（`GLM53_ABLIT`）、方向消融（`SPARK_ABLATE`）和条件钳制（`SPARK_ABLATE_CLAMP`，DeepSeek 也可用）。

**DeepSeek-V4.1-Flash（三节点）**——部署方法：[docs/ds41.zh-CN.md](docs/ds41.zh-CN.md)
- 官方检查点原样使用（MXFP4 专家、FP8 块缩放权重），切分到三台 DGX Spark：注意力按头组切，专家和共享专家按中间维切（完全均衡），
  词表按行切。
- MXFP4 MoE 与 FP8 GEMM 用原生块缩放张量核 MMA（sm_121a）；多行 GEMV 的开销几乎不随行数增长，因此批量解码和投机验证几乎免费。
- CED prefill（解码器只跑最后一个窗口），prefill 通信与计算重叠；Engram 行用 O_DIRECT 从 NVMe 读取，提前一个块预取。
- DSpark 投机解码，每序列草稿数由代价模型决定；NVMe 前缀缓存，每 512 token 一个检查点；图片输入；官方提示词编码、工具调用和
  思考预算。

**Qwen3.8-Flash-Next（单节点）**
- 完整的混合架构：门控 DeltaNet 线性注意力、带索引器的稀疏注意力、512 专家 top-10 MoE、4 流 hyper-connection
  以及逐层 n-gram 嵌入（从 NVMe 内存映射）。
- 所有 EXL3 乘法（mul1 码本）均运行在引擎自有内核上；不依赖 exllamav3 运行时。
- 原生 MTP 草稿（使用 4 bit 子词表草稿头）和 prompt-lookup 草稿，最多 8 个序列批量验证。
- 1M 上下文（超过 262,144 token 时使用 YaRN），KV 池按粒度分配；多轮对话在最后一条消息边界处保存提示词检查点
  （16K 对话的后续轮次 TTFT 约 0.3 s）；`max_tokens` 按需预留，而非预先全部预留。
- 推理强度等级（`reasoning_effort`：none / low / medium / high）。

**Qwen4-35B-A3B(单节点)** —— 部署方法:[docs/qwen4.zh-CN.md](docs/qwen4.zh-CN.md)
- 官方 FP8 检查点原样运行(路由专家为 FP8 128×128 块缩放,主干 BF16),使用按模型维度模板化的共享 Qwen 内核:层优先
  预填(BF16 / FP8 分组 GEMM)、无损 C12 分组 GEMV 解码与 1–64 行 CUDA 图、带证书的 FP8 粗筛输出头 + 精确重打分。
- 可选的有损配方:EXL3 主干覆盖(6 bit 或 4 bit,hyper-connection 融合内核)与经共享 EXL3 MoE 内核的 6 bit 路由专家;
  格式逐张量识别。
- 引擎内执行完整采样(penalty、top_k、top_p、min_p),MTP 投机配 Qwen4 草稿子词表,官方视觉塔(fp32 精度张量核注意力),
  KV 默认 f16,官方 `encoding_qwen4.py` 提示编码,思考档位 xhigh / high / low / off,工具调用,启动自检。

## 快速开始（发布版二进制）

要求：DGX Spark（GB10），DGX OS / Ubuntu 24.04，支持 CUDA 13 的 NVIDIA 驱动，Python 3.12。
GLM-5.3-Flash 需要两台（或三台）通过 ConnectX-7 端口互连的 DGX Spark，DeepSeek-V4.1-Flash 需要三台。完整说明见
[docs/deploy.zh-CN.md](docs/deploy.zh-CN.md)、[docs/ds41.zh-CN.md](docs/ds41.zh-CN.md)。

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

发布包的文件名带有版本号，例如 `spark-engine-v0.1.0-linux-aarch64-cu130-sm121.tar.gz`；请从
[发布页面](https://github.com/fly9i/spark-engine/releases)选择。

## 从源码构建

见 [docs/build.zh-CN.md](docs/build.zh-CN.md)。简而言之：CUDA 13.0 工具链、Rust、带 PyTorch 2.13（cu130）的 Python 3.12 环境，
然后执行

```bash
scripts/fetch-deps.sh                                   # pinned third-party sources (torch-sys, NCCL header)
PYTHON=.venv/bin/python scripts/build-exllamav3.sh      # EXL3 GEMM library from exllamav3 v1.4.9 (MIT)
export LIBTORCH=$(.venv/bin/python -c 'import torch, os; print(os.path.dirname(torch.__file__))')
cd engine-rs && cargo build --release                   # -> engine-rs/target/release/spark-engine
```

GitHub Actions 在 arm64 runner 上为版本 tag（以及手动触发）构建，并发布归档包。

## 测试系统与 GPU 频率

本仓库数据所用的三台 DGX Spark（GB10），2026-10-29 系统与固件更新后的版本（三台完全一致）：

| 组件 | 版本 |
| --- | --- |
| DGX OS（`dgx-release`） | 7.6.0 |
| 内核 | 7.0.0-1019-nvidia |
| NVIDIA 驱动 | 580.178.04 |
| CUDA toolkit | 13.0.3 |
| EC 嵌入式控制器固件 | 0x03000d07 |
| UEFI 固件 | 0x02009e0f / 0x00000519 |
| BIOS | 5.36_0ACUM028 |
| GPU VBIOS | 9A.0B.34.00.00 |
| ConnectX-7 固件 | 28.50.1002 |
| NVMe（Samsung MZALC4T0HBL1，自带 4 TB）固件 | NXHB202Q |

主机设置：`vm.compaction_proactiveness = 0`、`vm.watermark_boost_factor = 0`、关闭 swap、关闭 CPU 深度空闲（保留 WFI）。
2026-10-29 之前节点运行 DGX OS 7.5.0（内核 6.17、驱动 580.173.02、较旧的 EC / UEFI / ConnectX-7 固件），且一个遗留服务把
GPU 时钟锁在 2,200 MHz；本仓库此前的数据都是在这种状态下测的。更新后的系统上用 `bench/decode_bench.py` 连续满载测试（每种设置约 11 分钟，
每秒采样时钟，两种设置都未记录到降频），默认时钟与锁定 2,200 MHz 相差在 ±5% 以内，贪心时默认时钟快 1–2%。

更新后的系统上 DeepSeek-V4.1-Flash-1017（TP3）在默认时钟与锁定 2,200 MHz（`nvidia-smi -lgc 2200`）下的对比。两组使用同一
版本与设置（默认设置加可选的条件钳制 `DS41_ABLATE_CLAMP`），脚本与 [docs/ds41.zh-CN.md](docs/ds41.zh-CN.md#7-性能) 相同：
`bench/ds41_decode_bench.py`（贪心、关思考、每流 256 token、各流合计 tok/s、3 次中位）和 `bench/ds41_prefill_bench.py`
（每个长度同一文本 5 次，取中位）。

| Decode，tok/s | Prose | Structured | Code |
| --- | --- | --- | --- |
| 1 路，默认时钟 | **72.3** | **132.1** | **117.6** |
| 1 路，2,200 MHz | 70.7 | 129.1 | 112.4 |
| 2 路，默认时钟 | **102.2** | **179.5** | **152.3** |
| 2 路，2,200 MHz | 102.0 | 175.5 | 150.3 |
| 4 路，默认时钟 | **130.0** | **220.0** | **175.4** |
| 4 路，2,200 MHz | 122.4 | 214.5 | 171.7 |

| Prefill | 4K | 8K | 16K | 32K | 64K |
| --- | --- | --- | --- | --- | --- |
| 默认时钟，tok/s | **4,749** | **5,467** | **5,565** | **5,622** | **5,623** |
| 2,200 MHz，tok/s | 4,602 | 5,258 | 5,385 | 5,425 | 5,425 |
| TTFT，默认时钟 | 0.94 s | 1.58 s | 3.02 s | 5.91 s | 11.73 s |

负载下默认时钟的 GPU 频率为 2,430–2,530 MHz（各节点中位），最高 84–89 °C；锁频时为 2,184–2,190 MHz，最高 75–84 °C。频率
高约 12%，decode 只快 2–4%（decode 受内存带宽限制），prefill 快约 3.5%。系统更新本身的影响更大：同样锁 2,200 MHz，单路
decode 从旧系统的 66.4 / 119.3 / 105.2 tok/s（旧系统那组未开钳制，钳制对 decode 速度的影响小于 1%）提高到 70.7 / 129.1 / 112.4。若长时间满载温度过高，可用
`nvidia-smi -lgc 300,2400` 之类的上限以少量速度换温度；`nvidia-smi -rgc` 恢复默认。

### 推荐的 DGX Spark NVMe / PCIe 低延迟系统调优

DGX OS 出厂默认启用了 `nvidia-nvme-interrupt-coalescing.service`（NVMe 特性 `0x08 = 0x107`，累积 8 次中断 / ~100 µs 才上报）和偏激进的 NVMe APST 省电策略（`0x0c`：仅空闲 **100 ms** 即掉入 PS3、**2,000 ms** 掉入 PS4）。对于依赖低队列深度 `O_DIRECT` 随机读的场景——**DeepSeek-V4.1-Flash TP2 冷专家流式加载**、**Engram n-gram 预填**、**Qwen4 `QWEN4_PLE_NVME=1`** 及 **NVMe 前缀缓存**——这会带来明显的尾延迟与短空闲后唤醒抖动。

**1. 检查当前 NVMe / PCIe 状态（每台节点执行）：**

```bash
sudo nvme get-feature /dev/nvme0 -f 0x08          # 默认: 0x00000107 -> 推荐: 0x00000000
sudo nvme get-feature /dev/nvme0 -f 0x0c -H       # 默认: 100ms->PS3 / 2000ms->PS4 -> 推荐: 2000ms / 60000ms
cat /sys/module/pcie_aspm/parameters/policy       # 推荐: [performance]
cat /sys/block/nvme0n1/queue/iostats              # 推荐: 0
```

**2. 通过 `systemd` 持久化低延迟调优（每台节点执行）：**

```bash
sudo tee /usr/local/sbin/spark-nvme-tuning.sh > /dev/null <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
# 关闭 PCIe ASPM 省电与 NVMe 控制器 runtime PM，关闭块设备 iostats
echo performance > /sys/module/pcie_aspm/parameters/policy 2>/dev/null || true
for p in /sys/class/nvme/nvme*/device/power/control; do
  [ -w "$p" ] && echo on > "$p" || true
done
for q in /sys/block/nvme*/queue/iostats; do
  [ -w "$q" ] && echo 0 > "$q" || true
done
# 关闭 NVMe 中断合并（feature 0x08 = 0x0）
nvme set-feature /dev/nvme0 -f 0x08 -v 0x0
# 放宽 NVMe APST：空闲 2000 ms 进 PS3，60000 ms 进 PS4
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

# 停用并屏蔽出厂的中断合并服务，防止重启后覆盖 0x08
sudo systemctl disable --now nvidia-nvme-interrupt-coalescing.service 2>/dev/null || true
sudo systemctl mask nvidia-nvme-interrupt-coalescing.service 2>/dev/null || true
sudo systemctl daemon-reload
sudo systemctl enable --now spark-nvme-tuning.service
```

> **实测收益**：在双机 DGX Spark TP2（`DeepSeek-V4.1-Flash-1017`）上仅做上述系统调优，8K 冷预填提升 `+5.0%`（`2,992 → 3,142 tok/s`）、32K 预填提升 `+3.0%`（`4,207 → 4,332 tok/s`）、`structured c1` 解码 `+4.2%`、`prose c2` `+5.8%`；在 TP3 上亦降低了 `code c1` TTFT（`271 → 216 ms`）并消除了连续请求间因 100 ms APST 休眠引发的唤醒抖动。

## 其他用户实测

一套独立部署的 DeepSeek-V4.1-Flash-1017（3 台 DGX Spark，TP3），由部署者本人于 2026-10-29 用公开发布版、默认引擎设置测得，
脚本与 [docs/ds41.zh-CN.md](docs/ds41.zh-CN.md#7-性能) 相同（`bench/ds41_decode_bench.py`：贪心、关思考、每流 256 token、
3 次中位；`bench/ds41_prefill_bench.py`）。括号内为我们 2026-10-29 系统更新后的数据（[测试系统与 GPU 频率](#测试系统与-gpu-频率)，默认时钟）。

| 流数 | Prose | Structured | Code |
| --- | --- | --- | --- |
| 1 | 70.6（72.3） | 127.9（132.1） | 113.7（117.6） |
| 2 | 97.5（102.2） | 176.0（179.5） | 142.0（152.3） |
| 4 | 129.8（130.0） | 222.3（220.0） | 173.8（175.4） |

| 提示长度 | 4K | 8K | 16K | 32K | 64K |
| --- | --- | --- | --- | --- | --- |
| Prefill，tok/s | 4,659（4,749） | 5,445（5,467） | 5,583（5,565） | 5,666（5,622） | 5,681（5,623） |

64K TTFT 11.6 s（我们 11.7 s）。同一套机器第一次测得的数要低得多（prefill 2,648–3,810 tok/s，上下文 687,872），按下面的
[常见问题](#常见问题)逐项排查后达到上表。在我们自己更新系统之前，他们的数比我们高 4–8%，原因是我们节点的系统较旧且 GPU 时钟被锁定
（见上一节）。欢迎以 issue 提交你自己部署的实测结果。

## 常见问题

**最大上下文不到 1,048,576 token，而且每次重启都不一样。**
KV 池取的是加载完那一刻**最紧的那台**还剩下的内存，所以它反映的是某台机器当时有多少空闲，不是引擎的上限。从 rank 日志找出
是哪台：`grep -hE 'ds41-mem\].*margin|KV pool' /tmp/spark-ds41-rank*.log`，`ranks [a, b, c] granules` 中最小的就是瓶颈
rank，它的 `MemAvailable` 一行是当时的可用内存（我们 rank 0 约 16 GiB，仍能放下 220 万 token）。停掉引擎后每台的
`MemAvailable` 应在 100 GiB 以上；检查其他推理栈或容器、dashboard 与监控 exporter、`/dev/shm` 里的文件、大页和卡住的
（D 状态）进程。清掉之后三台都 `echo 3 > /proc/sys/vm/drop_caches` 再启动。不需要调低 `DS41_MEM_MARGIN_GB`、关闭草稿模型或
改变启动顺序。

**要不要等引擎就绪后再启动前端，免得它占用 KV 池的内存？**
不需要。视觉编码器由 rank 0 引擎在确定 KV 池大小之前加载，已经计入；前端（`ds41_server.py`）不加载 torch、不使用 GPU，
主机内存约 0.7 GB。按 `start.sh` 的方式两者同时启动，能省约 4 s。

**Prefill（或多路 decode）远低于参考值。**
DeepSeek 的张量并行通信走引擎自己的 RDMA 链路；prefill 传输的数据最多，缺一条链路时最先在这里显现。按顺序检查：
1. 链路：`grep '\[rdma_arn\]' /tmp/spark-ds41-rank*.log` 中每对节点都应列出**两条**链路（每根线缆的两个 PCIe function）；
   `no RoCE subnet shared` 表示缺地址。再看 `ibv_devinfo`（端口 `PORT_ACTIVE`）、每对节点的 `ib_write_bw`，以及 prefill
   期间每个设备的计数（`/sys/class/infiniband/*/ports/1/counters/port_xmit_data`）是否都在增长。
2. 版本与启动方式：三台二进制相同（`sha256sum`）、使用最新发布版、经 `start.sh ds41` 启动（它会设置 `DS41_MOE_OUT_MB`、
   `GLM53_RDMA_ARN_ROWS_PIPE` 和 `GLM53_COMM_STREAM_PRIO`）。
3. 每台的主机设置（[docs/deploy.zh-CN.md](docs/deploy.zh-CN.md) §1）：`vm.compaction_proactiveness = 0`、
   `vm.watermark_boost_factor = 0`、关闭 swap。我们有一台漏设时 prefill 会随机多出 0.4–1.5 s；各 rank 同步运行，
   一台卡住会拖慢全部。
4. 检查点与分片放在本地 NVMe 上（prefill 期间从中读取 Engram 行）。

**启动比约 16 s 慢。**
约 16 s 指引擎加载（约 10 s）加预热（约 4 s），用的是 DGX Spark 自带的 4 TB NVMe（我们用的就是这块盘，O_DIRECT 读分片约
11.7 GB/s）；停掉旧模型、`drop_caches` 和外层脚本不在其中。`grep -hE 'loaded in|waited .* for reads|warm-up in'
/tmp/spark-ds41-rank*.log` 能看出时间花在哪。如果读盘等待占大头，检查盘的 `current_link_speed`
（`/sys/class/nvme/nvme0/device/`，应为 32 GT/s）、温度（`nvme smart-log`）和直接读速
（`dd if=<分片> of=/dev/null bs=64M iflag=direct`）；`DS41_LOAD_PREFETCH`、`DS41_DIRECT_LOAD`、`DS41_WARM_DEFER` 保持默认。
如果加载很快但启动仍慢，多半是脚本在等每台 `MemAvailable` 回到 100 GiB（上一个模型还在释放内存），或在等某台慢节点。

**我测的 decode 与 README 差几个百分点。**
先看测法：README 主表用 `bench/decode_bench.py`（400 token、5 次中位），DeepSeek 页用 `bench/ds41_decode_bench.py`
（256 token、3 次中位）；两者都报时间窗内的总吞吐，而把每路速度相加在 2–4 路时会多 3–10%。投机解码与文本相关，2–4 路的数
每次运行会差约 5%。机器方面：GPU 时钟没有被锁定（`nvidia-smi -q -d CLOCK`；`nvidia-smi -rgc` 可恢复）、没有服务把 CUDA
线程钉到 A725 小核、三台的 OS / 内核 / 固件一致，散热（我们的 GB10 负载下约 2.4–2.5 GHz），以及 DGX OS / 固件版本（见[测试系统与 GPU 频率](#测试系统与-gpu-频率)）。

**节点卡死或自动重启。**
GB10 的 CPU 与 GPU 共用一块内存，默认没有 swap，内存耗尽的节点可能失去响应，节点上不要运行其他负载。内核 oops / panic
（例如没有 OOM、没有 Xid 的 paging request 错误）来自内核或固件，而不是用户态进程：让各节点的 DGX OS 与固件一致，并开启
kdump 以便下次留下调用栈。卡在 ConnectX-7 上的 D 状态进程（例如插拔线缆或模块后的 `mstflint`）只能靠重启清除，重启后
请重新检查链路。

## 文档

| 文档 | 内容 |
| --- | --- |
| [docs/deploy.zh-CN.md](docs/deploy.zh-CN.md) | 硬件、安装、模型下载、两节点与三节点配置、启动 / 停止、故障排查 |
| [docs/ds41.zh-CN.md](docs/ds41.zh-CN.md) | 三节点运行 DeepSeek-V4.1-Flash-1017：网络、权重、分片、设置、API 说明、性能 |
| [docs/qwen4.zh-CN.md](docs/qwen4.zh-CN.md) | 单节点运行 Qwen4-35B-A3B:下载、`E6AH-X6` / `E4AH-X6` 配方及拼装、启动、API、开关、实测、限制 |
| [docs/build.zh-CN.md](docs/build.zh-CN.md) | 从源码构建、依赖、CI |
| [docs/features.zh-CN.md](docs/features.zh-CN.md) | 引擎工作原理：GLM、DeepSeek 与 Qwen 路径、内核、投机解码、内存 |
| [docs/configuration.zh-CN.md](docs/configuration.zh-CN.md) | `spark.env`、profile、最常用的引擎与前端开关 |
| [docs/abliteration.zh-CN.md](docs/abliteration.zh-CN.md) | 可选的拒答移除（全部机制）：是什么、如何启用、风险 |
| [docs/benchmarks.zh-CN.md](docs/benchmarks.zh-CN.md) | 如何测量速度、参考数据 |

## 模型与许可证

本仓库只包含代码。模型需单独下载，并保留各自的许可证：

| 模型 | 来源 | 许可证 |
| --- | --- | --- |
| GLM-5.3-Flash EXL3 4 bpw | [brandonmusic/GLM-5.3-Flash-tr3-4bpw](https://huggingface.co/brandonmusic/GLM-5.3-Flash-tr3-4bpw) | 见模型卡 |
| GLM-5.3-Flash SPX1 V1.1（本项目自己的量化） | [fly9i/GLM-5.3-Flash-SPX1-V1.1](https://huggingface.co/fly9i/GLM-5.3-Flash-SPX1-V1.1) | 见模型卡 |
| GLM 的 DFlash2 草稿模型 | [incoai/GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) | **CC BY-NC-ND 4.0（非商业）** |
| DeepSeek-V4.1-Flash-1017 | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)（`1bae0e10`） | MIT（见模型卡） |
| Qwen3.8-Flash-Next EXL3 | [turboderp/Qwen3.8-Flash-Next-exl3](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3)（`4.05bpw_h6_ng6`） | Qwen 许可证（见模型卡） |
| Qwen4-35B-A3B FP8 | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | Apache-2.0 |
| Qwen4-35B-A3B 配方 `E6AH-X6`、`E4AH-X6`(本项目自己的量化,FP8 检查点上的覆盖文件) | [fly9i/Qwen4-35B-A3B-FP8-EXL3-6bit-trunk](https://huggingface.co/fly9i/Qwen4-35B-A3B-FP8-EXL3-6bit-trunk)、[fly9i/Qwen4-35B-A3B-FP8-EXL3-4bit-trunk](https://huggingface.co/fly9i/Qwen4-35B-A3B-FP8-EXL3-4bit-trunk) | Apache-2.0 |

**GLM-5.3-Flash SPX1 V1.1**（[fly9i/GLM-5.3-Flash-SPX1-V1.1](https://huggingface.co/fly9i/GLM-5.3-Flash-SPX1-V1.1)，156 GB）是本项目为这个引擎做的 GLM-5.3-Flash 量化：路由专家用
EXL3 trellis 编码、按专家混合位宽（3–6 bit，平均 4.0 bpw），其余线性层用 6 bit 的 SPX1 格式（INT6 + Hadamard 旋转，GPTQ）。
对官方 FP8 模型的评测 KL 为 0.0171（统一 4 bpw 的 EXL3 检查点为 0.0231）。把 `GLM_MODEL` 指向它即可，引擎会识别 SPX1 张量
（`*.spx_q`）并替换原张量加载。（[docs/deploy.zh-CN.md](docs/deploy.zh-CN.md) 里 GLM TP3 的数据是用其后续未公开的 V1.2 版本测的。）DFlash2 草稿模型与
EXL3 检查点一样另行下载。

构建或运行时使用的第三方软件列于 [THIRD_PARTY.md](THIRD_PARTY.md)。

## 许可证

[MIT](LICENSE)。
