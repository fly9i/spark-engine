# 基准测试

## 工具

| 脚本 | 测量内容 |
| --- | --- |
| `bench/decode_bench.py [prose\|structured] [repeats] [max_tokens] [--temperature T] [--thinking] [--streams 1,2,3,4]` | 1~4 路并发下的 decode 速度（DGX Spark 社区常用方法，见[解码测速方法](#解码测速方法deepseek-与-qwen2026-10-29v038)）：默认贪心、关闭思考，32 token 预热，输出 400 个 token，多路时每路提示前加 `Request ID` 行；单流速度为 `(completion_tokens - 1) / (t_last - t_first)`，总速度 = 全部 decode token / 墙钟时间窗口；取 `repeats` 次运行的中位数 |
| `bench/prefill_bench.py TOKENS [SEED]` | 对约 `TOKENS` 个 token 的合成提示词做 prefill（随机单词，因此不同 seed 之间没有共享前缀）；输出引擎的 prefill 时间和 tok/s |
| `bench/ds41_decode_bench.py [--url URL] [--types prose,structured,code] [--conc 1,2,4]` | DeepSeek-V4.1-Flash 的数据（[ds41.zh-CN.md](ds41.zh-CN.md#7-性能)）：贪心，关闭思考，32 token 预热，每流 256 个 token，prose / structured / code 提示词 |
| `bench/ds41_agent_bench.py [--url URL]` | 45K–52K 长上下文 Agent 基准（`T=1.0` 思考、`T=1.0` 改码、`T=0` 长复述与增量 `pcache` 分叉，附带逐位 SHA-256 校验） |
| `bench/ds41_prefill_bench.py [repeats] [sizes]` | DeepSeek-V4.1-Flash 的 prefill 数据：4K–64K 的真实文本提示，每个唯一前缀，流式；tok/s = 提示 token 数 / TTFT，取 `repeats` 次的中位 |
| `bench/text_check.py LABEL [BASELINE]` | 20 个固定提示词，每个贪心生成 256 个 token，逐个运行：比较两个构建或两组设置（回复是否一致、首个分歧点） |

`decode_bench.py`、`prefill_bench.py` 和 `text_check.py` 连接 `SPARK_URL`（默认 `http://127.0.0.1:8888`）。decode 测试使用两类提示词：

- **散文（prose）**：一段长篇技术解释，典型的聊天输出；草稿接受率较低；
- **结构化（structured）**：从 1 数到 200；几乎每个草稿 token 都被接受，体现投机解码的上限。

投机解码使 decode 速度依赖于生成的文本。舍入方式不同的两个构建（例如精度等级为 L1 的内核改动）会生成略有不同的文本，
在单个提示词上可能相差几个百分点，但并不说明哪一个更快。比较内核时应在固定行数下比较每轮耗时，而不能只看端到端 tok/s。

## 结果

GLM-5.3-Flash（decode 与 prefill）：2026-10-08 在 DGX OS 7.5.0、GPU 时钟锁定 2,200 MHz 下，使用发布版二进制和默认设置测得（`spark.env` 默认值，`GLM53_PCACHE=0` 以测量冷 prefill），贪心、关思考，
多路用旧的句尾 `(stream i/n)`，3 次中位数。DeepSeek 与 Qwen 的 decode 以及 Qwen 的 prefill：2026-10-29，见[解码测速方法](#解码测速方法deepseek-与-qwen2026-10-29v038)。
表中为所有流的 decode 总吞吐；括号内为单流速度。

### GLM-5.3-Flash，2× DGX Spark（TP2）

| 流数 | 散文 | 结构化 | TTFT（散文） |
| --- | --- | --- | --- |
| 1 | 52.9 tok/s | 92.5 tok/s | 372 ms |
| 2 | 66.5（每流 33.5） | 119.1（每流 76.2） | 784 ms |
| 3 | 73.3（每流 25.7） | 158.0（每流 54.5） | 926 ms |
| 4 | 82.9（每流 21.9） | 168.0（每流 44.3） | 1137 ms |

| 提示词 | Prefill 时间 | Prefill 速度 |
| --- | --- | --- |
| 9,561 token | 6.13 s | 1,561 tok/s |
| 9,551 token | 6.27 s | 1,522 tok/s |
| 54,686 token | 35.17 s | 1,555 tok/s |
| 54,880 token | 35.22 s | 1,558 tok/s |

### 解码测速方法（DeepSeek 与 Qwen，2026-10-29，v0.3.8）

与 DGX Spark 社区常用的方法一致：用 `bench/decode_bench.py` 测运行中的服务；提示为 *prose*（逐步讲解哈希表原理）与 *structured*（从 1 数到 200）；
每个请求输出 400 token（本次每条回复都跑满 400）；在 README「测试系统与 GPU 频率」一节所述的更新后系统上、默认 GPU 时钟下测得，每秒采样时钟，未记录到降频；1~4 路并发，多路时每路提示前加一行 `Request ID: decode-<i>`（单路为原提示）；32 token 预热；
每档 5 次取中位数。两种采样方式在每列标注：**贪心、关思考**（温度 0）与 **T 1、开思考**（温度 1、top-p 1，思考 token 计入）。每路速度 =
（completion token − 1）÷（末 token − 首 token）；聚合 = 全部解码 token ÷ 从最早一路首 token 到最晚一路末 token 的时间窗。因为有投机解码，
速度随文本变化，换提示会得到不同数字。

### DeepSeek-V4.1-Flash-1214（v0.4.0，纯 Rust + CUDA 13.5，TP3 与 TP2）

在纯 Rust OpenAI 兼容 HTTP 服务（`spark-engine ds41-http`）上以**100% 数学无损内置默认配置**（`engine-rs/src/ds41/profile.rs`）、GB10 默认 GPU 时钟、不锁频、`deferred warm-up` 完成且 `DS41_GLOBAL_LOOKUP=0`（干净冷提示）实测：

| 类别 | 场景 / 长度 | 模式 / 并发 | TP3 速度（3× DGX Spark，CUDA 13.5） | TP2 速度（2× DGX Spark，CUDA 13.5） |
| --- | --- | --- | ---: | ---: |
| 冷预填（E2E HTTP） | `8K`（8,172 tok） | 纯 Rust `ds41-http` | **8,956 tok/s**（峰值 **9,071**，TTFT 987 ms，engine 8,297） | **3,369 tok/s**（峰值 **3,444**，TTFT 2,543 ms） |
| 冷预填（E2E HTTP） | `16K`（16,364 tok） | 纯 Rust `ds41-http` | **10,155 tok/s**（峰值 **10,761**，TTFT 1,686 ms，engine 9,723） | **5,211 tok/s**（TTFT 3,257 ms，比 cu130 +8.5%） |
| 冷预填（E2E HTTP） | `32K`（32,748 tok） | 纯 Rust `ds41-http` | **10,361 tok/s**（峰值 **10,459**，TTFT 3,217 ms，engine 10,180） | **5,714 tok/s**（峰值 **5,744**，TTFT 5,849 ms） |
| 冷预填（E2E HTTP） | `64K`（65,516 tok） | 纯 Rust `ds41-http` | **10,376 tok/s**（TTFT 6,390 ms，engine **10,268**，较 v0.3.32 **+35.8%**） | **6,005 tok/s**（TTFT 11,023 ms，较 v0.3.32 **+19.1%**） |
| 裸引擎预填参考 | `32K`（32,768 tok） | `ds41-bench` | **11,116 tok/s**（区间 `10,555–11,116`） | — |
| 贪心解码（T=0） | `prose`（经典单提示） | `c1 / c4 / c8` | **85.0 / 141.0 / 174.9 tok/s**（`39.81–40.60 ms/rd`） | **52.3 / 87.4 tok/s**（`65.96 ms/rd`，TTFT 401 ms） |
| 贪心解码（T=0） | `prose-5`（5 提示多样） | `c1 / c4 / c8` | **66.4 / 111.1 / 136.8 tok/s**（`38.46 ms/rd`，最高 73.4） | **41.8 / 68.5 tok/s**（`61.43 ms/rd`） |
| 贪心解码（T=0） | `structured`（结构化） | `c1 / c4 / c8` | **157.3 / 290.3 / 342.7 tok/s**（`52.39 ms/rd`） | **106.3 / 202.6 tok/s**（`77.68 ms/rd`） |
| 贪心解码（T=0） | `code`（代码生成） | `c1 / c4 / c8` | **128.6 / 214.1 / 241.5 tok/s**（`53.34 ms/rd`） | **78.7 / 121.6 tok/s**（`85.30 ms/rd`） |
| 贪心解码（T=0） | `zh_prose / story / qa` | `c1` · `c4` | **59.3 / 52.7 / 59.4** · **124.2 / 113.9 / 114.5 tok/s** | **34.4 / 31.9 / 38.3** · **81.3 / 71.9 / 76.7 tok/s** |
| 长上下文 Agent（45K） | `T=1.0` 思考 / `T=1.0` 改码 / `T=0` 复述 | `c1`（`ds41_agent_bench.py`） | **192.5 (+73.3%) / 148.6 (+44.8%) / 173.8 (+60.8%) tok/s**（100% 逐位一致 SHA；52K `pcache` 增量恢复复用 `12/12 segs`，仅读 11.7 MiB） | — |
| 采样解码（T=1.0） | `prose / code / zh_prose / qa`（短提示） | `c1` | **71.6 / 111.9 / 50.0 / 55.2 tok/s** | **44.3 / 71.3 / 35.4 / 34.4 tok/s** |
| 资源容量与启动 | KV 池 / 热专家驻留 / 冷启动 | — | **3.0M tok / 100% 常驻 / 10.5 s（2.05×）** · 每节点多省 `+2.7 GiB` 内存 | **1.1M tok / 70.4%（10,818 槽）/ 15 s** · `deferred warm-up 7.2 s` |

### DeepSeek-V4.1-Flash-1214（v0.3.32，TP3 与 TP2）

自 `v0.3.32` 起，DeepSeek-V4.1-Flash（TP3 与 TP2）的主要数学无损速度优化已基本收官。下表全部数据均在 **DeepSeek-V4.1-Flash-1214** 在线 OpenAI 兼容 HTTP 服务以默认无损配置实测：

- **测速协议**：`bench/ds41_decode_bench.py`（每流 256 token，32 token 预热，关思考）与 `bench/ds41_prefill_bench.py`（独立提示、零前缀命中，2-rep 中位数），GB10 默认 GPU 时钟。
- **干净冷提示口径**：全程关闭跨请求 n-gram 复用（`DS41_GLOBAL_LOOKUP=0`），防止重复提示抬高吞吐。
- **TP3 默认配置**：3× DGX Spark，100% 路由专家常驻内存，3.0M 物理打包 FP4 KV 池，8 路并发（`DS41_INV_ROWS=64`、`DS41_SPEC_MAX_BATCH=8`），默认开启 `DS41_ENGRAM_URING=1`、`DS41_ENGRAM_EARLY=1`、`DS41_LOOKUP_FASTPATH=1`、`DS41_MOE_PAIR_BF16=1`、`DS41_MEM_KEEP_PREFILL=1`。
- **TP2 默认配置**：2× DGX Spark，无损 `S2` NVMe 冷专家缓存（`DS41_EXPERT_CACHE_HEADROOM_GB=9.0`，**69.3% / 10,647 槽**，命中率 **96.53%**），1.1M 物理打包 FP4 KV 池，视觉编码器自动卸载至 rank 1，混合 `io_uring+pread`，草稿专用 MXFP4 Markov/MTP `main_proj`，默认开启 `DS41_ENGRAM_URING=1`、`DS41_LOOKUP_FASTPATH=1`、`DS41_MOE_PAIR_BF16=1`、`DS41_MEM_KEEP_PREFILL=1`。

| 类别 | 场景 / 长度 | 模式 / 并发 | TP3 速度（3× DGX Spark） | TP2 速度（2× DGX Spark） |
| --- | --- | --- | ---: | ---: |
| 冷预填（无缓存） | `8K`（8,172 tok） | 2-rep 中位数 | **6,916 tok/s**（TTFT 1,258 ms） | **3,320 tok/s**（TTFT 2,580 ms） |
| 冷预填（无缓存） | `16K`（16,364 tok） | 2-rep 中位数 | **7,540 tok/s**（TTFT 2,248 ms） | **4,465 tok/s**（TTFT 3,784 ms） |
| 冷预填（无缓存） | `32K`（32,748 tok） | 2-rep 中位数 | **7,695 tok/s**（TTFT 4,333 ms） | **4,922 tok/s**（TTFT 6,773 ms） |
| 冷预填（无缓存） | `64K`（65,516 tok） | 2-rep 中位数 | **7,638 tok/s**（TTFT 8,656 ms） | **5,042 tok/s**（TTFT 13,114 ms） |
| 贪心解码（T=0） | `prose`（英文长文） | `c1 / c2 / c4` | **83.1 / 110.2 / 138.8 tok/s** | **54.0 / 64.3 / 88.9 tok/s** |
| 贪心解码（T=0） | `structured`（结构化） | `c1 / c2 / c4` | **154.8 / 218.9 / 280.1 tok/s** | **105.5 / 156.5 / 201.1 tok/s** |
| 贪心解码（T=0） | `code`（代码生成） | `c1 / c2 / c4` | **127.5 / 162.4 / 203.9 tok/s** | **79.5 / 101.3 / 117.4 tok/s** |
| 贪心解码（T=0） | `zh_prose`（中文散文） | `c1` | **57.6 tok/s**（树验证可达 59.5） | **33.7 tok/s** |
| 贪心解码（T=0） | `story`（创意写作） | `c1` | **51.4 tok/s** | **32.2 tok/s** |
| 贪心解码（T=0） | `qa`（知识问答） | `c1` | **57.7 tok/s** | **37.1 tok/s** |
| 贪心解码（T=0） | `COPY_BENCH`（复述/编辑） | `c1` | **126.2 tok/s** | **70.7 tok/s** |
| 采样解码（T=1.0） | `prose / code / zh_prose / qa` | `c1` | **75.8 / 122.1 / 51.5 / 59.3 tok/s** | **48.9 / 71.3 / 31.5 / 32.7 tok/s** |
| 采样解码（T=0.7） | `prose / code / zh_prose / qa` | `c1` | **76.3 / 121.3 / 54.1 / 59.8 tok/s** | — |
| 资源容量 | KV 池 / 热专家驻留 | — | **3.0M tok / 100% 专家常驻** | **1.1M tok / 69.3%（10,647 槽，命中 96.53%）** |

### Qwen3.8-Flash-Next，1× DGX Spark

解码（聚合 tok/s；括号内为每路）：

| 流数 | Prose，贪心、关思考 | Structured，贪心、关思考 | Prose，T 1、开思考 | Structured，T 1、开思考 |
| --- | --- | --- | --- | --- |
| 1 | 68.4 tok/s（TTFT 136 ms） | 157.8 tok/s（TTFT 133 ms） | 51.2 tok/s（TTFT 203 ms） | 122.7 tok/s（TTFT 204 ms） |
| 2 | 98.0（每路 50.4，TTFT 242 ms） | 230.7（每路 119.7，TTFT 241 ms） | 74.3（每路 40.8，TTFT 330 ms） | 78.1（每路 40.1，TTFT 328 ms） |
| 3 | 122.4（每路 43.0，TTFT 342 ms） | 280.1（每路 99.2，TTFT 343 ms） | 90.9（每路 32.8，TTFT 467 ms） | 100.9（每路 39.0，TTFT 476 ms） |
| 4 | 139.2（每路 36.8，TTFT 438 ms） | 310.3（每路 83.3，TTFT 462 ms） | 103.8（每路 28.5，TTFT 615 ms） | 108.0（每路 36.5，TTFT 592 ms） |

采样（T 1）下数数提示 2~3 路的聚合反而低于单路；5 次结果一致（2 路 77.8~80.6 tok/s），是批量采样路径在高可预测文本上的表现，不是噪声。下面的 prefill
是 2026-10-29 用同一版本测的。

| 提示词 | Prefill 时间 | Prefill 速度 |
| --- | --- | --- |
| 13,449 token | 6.54 s | 2,056 tok/s |
| 13,456 token | 6.46 s | 2,084 tok/s |
| 77,204 token | 38.72 s | 1,994 tok/s |
| 77,274 token | 39.10 s | 1,976 tok/s |

TTFT 随流数增加而增长，因为新请求是在正在运行的请求的 decode 轮次之间被接纳的。
多轮对话的后续轮次会复用上一轮的状态：在 16K token 的对话中，Qwen 下一轮的 TTFT 约为 0.3 s，而无需完整 prefill
（提示词检查点）。

### 复现

```bash
engine-rs/serve/start.sh qwen                # 或 ds41 / glm
for k in prose structured; do
  SPARK_URL=http://127.0.0.1:8888 bench/decode_bench.py $k 5 400                              # 贪心、关思考
  SPARK_URL=http://127.0.0.1:8888 bench/decode_bench.py $k 5 400 --temperature 1 --thinking   # T 1、开思考
done
for s in 11 12; do bench/prefill_bench.py 8000 $s; done
for s in 21 22; do bench/prefill_bench.py 46000 $s; done
```

## 方法说明

- 每个模型测量前都重启了服务，并关闭持久化前缀缓存（`GLM53_PCACHE=0`），以保证 prefill 数据为冷启动结果。
- `decode_bench.py` 的每个并发级别运行 5 次（GLM 为 3 次）；表中为中位数。
- Prefill：每种长度使用两个不同 seed 的提示词；表中两者都列出。
- GLM-5.3-Flash 运行在通过两个 ConnectX-7 端口互连（2 × 200 Gb/s）的两台 DGX Spark 上；Qwen3.8-Flash-Next 运行在一台上。
