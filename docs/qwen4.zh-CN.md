# 在一台 DGX Spark 上运行 Qwen4-35B-A3B

[English](qwen4.md)

spark-engine 在**一台 DGX Spark** 上运行 **Qwen4-35B-A3B**(`qwen4_moe`:40 层门控 DeltaNet + QSA 稀疏注意力、256 专家
top-8 MoE 加共享专家、4 路 hyper-connection、逐层 n-gram 嵌入、MTP 头与视觉塔),与其他模型共用同一个二进制和同一套
OpenAI 兼容接口。可以运行:

- **官方 FP8 检查点** [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) 原样(路由专家与
  n-gram 表为 FP8 128×128 块缩放,其余 BF16)——**默认**;
- 两个**推荐量化配方**之一(有损,更快,占内存更少):**`E6AH-X6`**(6 bit 主干 + 6 bit 路由专家)或 **`E4AH-X6`**
  (4 bit 主干 + 6 bit 路由专家),由官方检查点加上 Hugging Face 上发布的覆盖文件拼装而成(第 4 节)。

本页所有数字均在一台 DGX Spark(GB10)上、用同一个引擎构建测得,以官方 FP8 目录为基线。

## 1. 要求

- 一台 DGX Spark(GB10,128 GB 统一内存)、DGX OS / Ubuntu 24.04,[快速开始](../README.zh-CN.md)中的发布包
  (v0.3.17 或更新)或源码构建。
- 内存:默认 1M token KV 池、开视觉时,官方检查点下引擎常驻 **84.2 GiB**(`E6AH-X6` / `E4AH-X6` 为 **74.4 / 73.9 GiB**)。
  设置 `QWEN4_PLE_NVME=1` 可把 20.48 GB FP8 n-gram 表留在 NVMe 上(`O_DIRECT` 按需读),省 **19.1 GiB**(官方约 **65.1 GiB**,
  `E6AH-X6` 约 **55.3 GiB**)。`MemAvailable` 低于 `QWEN4_MIN_AVAIL_GIB`(默认 70;`QWEN4_PLE_NVME=1` 时默认 50)时
  `start-qwen4.sh` 拒绝启动。先停掉其他模型(`start.sh qwen4` 会自动停)。
- 磁盘:官方检查点约 57 GB;配方另需 1.6 GiB(6 bit 主干)或 1.1 GiB(4 bit 主干)加 24.3 GB 的 6 bit 专家。拼装目录用
  硬链接,不额外占空间(需同一文件系统)。
- 前端的 Python 环境在快速开始那些包之外还需要 **`tiktoken`**:`.venv/bin/pip install tiktoken`。

## 2. 下载

```bash
scripts/download-models.sh qwen4 /models          # Qwen/Qwen4-35B-A3B-FP8 -> /models/Qwen4-35B-A3B-FP8
```

请下载官方仓库的**全部文件**。前端用检查点自带的 `encoding_qwen4.py`、`tokenization_qwen4.py`、`tiktoken.model` 与
`tokenizer_config.json` 做分词和对话编码;它们是第三方文件(Apache-2.0,属于模型仓库),运行时从模型目录加载,spark-engine
不打包它们。`start-qwen4.sh` 会检查这些文件是否存在。

草稿头的子词表(`draft_vocab_65536.json`,按 Qwen4 输出统计的 token id)随发布包放在 `assets/qwen4/`。

## 3. 启动、使用、停止

在 `spark.env` 中:

```bash
QWEN4_MODEL=/models/Qwen4-35B-A3B-FP8      # 或拼装好的配方目录,例如 /models/Qwen4-35B-A3B-FP8-E6AH-X6
```

```bash
engine-rs/serve/start.sh qwen4             # 先停掉正在运行的模型,再执行 start-qwen4.sh
curl http://localhost:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"你好!"}],"reasoning_effort":"low"}'
engine-rs/serve/stop-qwen4.sh              # 或:start.sh stop
```

文件:socket `/tmp/spark-qwen4.sock`,日志 `/tmp/spark-qwen4-engine.log` / `/tmp/spark-qwen4-front.log`,内存守护日志
`/tmp/spark-qwen4-memguard.log`,请求日志 `/tmp/qwen4-requests.jsonl`(`QWEN_REQLOG=` 置空关闭)。

**启动自检。** 前端在开始监听前打印实际生效的配置(以 `[qwen4]` 开头,`start-qwen4.sh` 也会显示):引擎二进制与 sha256、
引擎的 `QWEN_*` 环境、模型类型与权重格式(主干、路由专家)、n-gram 表、KV 精度、解码图、投机(MTP 与草稿头)、分词文件及其
sha256、README 示例逐 token 自检、采样默认值。以下情况前端退出、启动失败,而不是静默退化:模型不是 `qwen4_moe`;路由专家
格式与预期不符(`QWEN4_EXPECT_EXPERTS`;配方目录的 `config.json` 含 `spark_experts`,预期 `Exl3`,否则 `Fp8`);KV 不是
f16(`QWEN4_EXPECT_KV`);投机开关与 `QWEN4_SPEC` 不符;引擎与前端的视觉开关不一致。运行中若草稿平均接受数低于
`QWEN4_MIN_ACCEPT`(默认每轮 0.3,每 200 轮检查一次),前端日志打印警告。

启动到 `/health` 的时间:官方目录冷启动(清空页缓存)9.7 s、热启动 8.5 s(`QWEN4_PLE_NVME=1` 时 7.5 / 6.1 s,快约 2.3 s);
配方目录 10.9 / 9.5 s(`QWEN4_PLE_NVME=1` 时 8.6 / 7.3 s)。前端与引擎同时加载(`QWEN_FRONT_EARLY=1`,Qwen4 默认),
引擎就绪后开始监听。

### 接口行为

| 项 | 行为 |
| --- | --- |
| 模型名 | `Qwen4-35B-A3B`(`QWEN4_MODEL_NAME`),可省略 |
| 提示编码 | 一律用官方 `encoding_qwen4.py`(不用 `tokenizer-compat/` 的 Jinja 模板,它对部分输入的分词不同)。只有协议分隔符是控制 token:消息内容、思考、工具参数 / 结果里的 `<\|im_end\|>`、`<think>`、`<tool_call>` 等字符串按普通文本编码。 |
| 思考 | 档位 `xhigh` / `high`(默认)/ `low` / `off`。映射:`reasoning_effort`(或 `chat_template_kwargs.reasoning_effort`、`reasoning.effort`)`none`/`off` → off,`minimal`/`low` → low,`medium`/`high` → high,`xhigh`/`max`/`ultra` → xhigh;0–100 整数(0 off、≤ 50 low、≤ 75 high、其余 xhigh)。开关:`chat_template_kwargs.enable_thinking`(或 `thinking`)、顶层 `enable_thinking`、Anthropic 式 `thinking: {"type": "disabled" \| "enabled"}`;开关优先于档位。思考内容在 `message.reasoning_content`(同时有 `reasoning`)。 |
| 历史 | 默认保留以前各轮的思考(官方 `preserve_thinking=true`),原样回传 `reasoning_content` 可保持前缀复用;`chat_template_kwargs.preserve_thinking: false` 时只保留最后一条 user 之后的思考。 |
| 采样 | 请求未给的参数按官方推荐补齐:思考 T 1.0 / top_p 0.95 / top_k 20;非思考 T 0.7 / top_p 0.8 / top_k 20 / presence_penalty 1.5(`QWEN4_OFFICIAL_SAMPLING=0` 关闭)。引擎按 penalty → T → top_k → top_p → min_p 执行(vLLM 语义);`temperature: 0` 为贪心;同一 `seed` 开不开投机输出相同。 |
| 长度 | 不给 `max_tokens` 时思考 64K(`QWEN4_DEFAULT_MAX_TOKENS_THINKING`)、非思考 8K,且不超过剩余上下文。上下文上限为 KV 池(默认 1M token,`QWEN_KV_TOKENS`)。 |
| 工具 | OpenAI `tools` / `tool_calls` / role `tool`。输出按 qwen3_coder XML 解析,只从 `<tool_call>` 控制 token 开始;参数按工具 schema 定型。`tool_choice: none` 不渲染工具;`required` / 指定函数按 `auto` 处理。 |
| 图片 / 视频 | OpenAI `image_url`(`detail: low` 限 1024 token)、`input_image`、`video_url`、HF 式 `{"type": "image" \| "video", ...}`、Anthropic `source`(base64);视频也可给帧列表加 `fps`。来源:data URL、base64、http(s)(拒绝回环 / 链路本地地址,重定向逐跳检查;`--allowed-media-domains`、`--media-deny-private`),本地路径仅限 `--allowed-local-media-path`(默认关)。几何同官方处理器:图片 64–16,384 token,视频 2 fps、4–768 帧、≤ 12,288 token(可用 `mm_processor_kwargs` 调整)。重复的媒体可命中前缀缓存。 |
| 结束 | `<\|im_end\|>` / `<\|endoftext\|>`;`stop` 字符串只在正文中匹配;支持 `stop_token_ids`。 |

## 4. 推荐配方:`E6AH-X6` 与 `E4AH-X6`

两个配方都 = 官方 `Qwen/Qwen4-35B-A3B-FP8` + 一个 EXL3 主干覆盖 + 6 bit EXL3 路由专家 `X6/`。两者都有损(精度等级 L3),
且可选:**官方 FP8 目录仍是默认**,是否采用配方请结合下面列出的代价自行决定。

| 配方 | 主干 | 路由专家 | 下载 |
| --- | --- | --- | --- |
| **`E6AH-X6`** | 6 bit EXL3(`E6AH/`:GDN qkv/z/out、QSA q/k/v/o/indexer、共享专家、lm_head、全部 81 处 HC down/up = 423 个线性层,1.59 GiB) | 6 bit EXL3(`X6/`) | [`fly9i/Qwen4-35B-A3B-FP8-EXL3-6bit-trunk`](https://huggingface.co/fly9i/Qwen4-35B-A3B-FP8-EXL3-6bit-trunk):`E6AH/`、`X6/`、`E6AH-X6/`、`assemble_recipe.py` |
| **`E4AH-X6`** | 4 bit EXL3(`E4AH/`:同样 423 个线性层,K=4,1.06 GiB) | 6 bit EXL3(`X6/`) | [`fly9i/Qwen4-35B-A3B-FP8-EXL3-4bit-trunk`](https://huggingface.co/fly9i/Qwen4-35B-A3B-FP8-EXL3-4bit-trunk):`E4AH/`、`E4AH-X6/`、`assemble_recipe.py`;`X6/` 从 6 bit 仓库取 |

两者共同点:主干覆盖由原始 BF16 权重量化(Hessian 校准,exllamav3 `quantize_exl3`);router、PLE 投影、HC inject 行、
小张量与 MTP 层保持 BF16。`X6/` 含全部路由专家(40 层 × 256 专家 × gate/up/down = 30,720 个线性层,24.3 GB,每层一个
文件),EXL3 K=6、mul1 码本,**由原始 BF16 权重量化**,不是由 FP8 权重量化。MTP 层保留 FP8 专家。引擎逐张量识别格式:
`<名>.trellis` 张量遮蔽同名的 BF16 或 FP8 张量,后者不加载(专家常驻 24.3 GB,原为 32.2 GB)。

### 拼装

1. 下载 `Qwen/Qwen4-35B-A3B-FP8`(全部文件)和配方各部分。用辅助脚本:

   ```bash
   scripts/download-models.sh qwen4 /models            # 官方 FP8 检查点
   scripts/download-models.sh qwen4-e6ah-x6 /models    # E6AH/、X6/、E6AH-X6/ -> /models/qwen4-overlays/6bit
   scripts/download-models.sh qwen4-e4ah-x6 /models    # E4AH/、E4AH-X6/(以及 6 bit 仓库的 X6/)
   ```

2. 拼装(硬链接;`--copy` 改为复制):

   ```bash
   python3 scripts/qwen4_assemble_recipe.py /models/Qwen4-35B-A3B-FP8 \
     /models/qwen4-overlays/6bit/E6AH /models/qwen4-overlays/6bit/X6 /models/qwen4-overlays/6bit/E6AH-X6 \
     /models/Qwen4-35B-A3B-FP8-E6AH-X6
   # E4AH-X6:.../4bit/E4AH  .../6bit/X6  .../4bit/E4AH-X6  /models/Qwen4-35B-A3B-FP8-E4AH-X6
   ```

   脚本链接全部官方文件、加入主干覆盖、把 `X6/part-Lxx.safetensors` 改名为 `model-x6-Lxx.safetensors`、用配方的
   `config.json` / `model.safetensors.index.json` 替换官方的,并核对索引中的每个张量。(`scripts/qwen4_assemble_recipe.py`
   与 Hugging Face 仓库里的 `assemble_recipe.py` 是同一个脚本。)`scripts/qwen4_build_x6.py SRC X6_DIR OUT` 可从已经带主干
   覆盖的目录(或官方目录,得到官方主干 + 6 bit 专家)构建同样的目录。

3. 把 `QWEN4_MODEL` 设为新目录,按第 3 节启动。启动自检会报告并核对 `routed experts: Exl3 …`。

### 实测

同一二进制，一台 DGX Spark，以官方 FP8 目录为基线。

> **2026-12-07 官方新版 MTP 权重更新（`Qwen/Qwen4-35B-A3B-FP8` rev `96ea0a85`，仅更新 31–33 号分片）**：官方仅替换了 MTP 投机层（主干权重、`config.json` 与 `model.safetensors.index.json` 均未变化）。由于 `E6AH-X6` / `E4AH-X6` 均保留官方 FP8 分片中的 MTP 层，更新这三个分片后所有配方即可直接享受新版 MTP 提速，无需重新量化（1207 新 MTP 为 `decode_bench.py` 256 tokens，T = 1.0 采样 + 散文 T = 0.0 贪心；下表同时保留 12-04 旧 MTP 基线便于对照）。

**`E6AH-X6`**（6 bit 主干 + 6 bit 路由专家）：

| | 官方 FP8 | `E6AH-X6` |
|---|---:|---:|
| 单步解码（无投机），1 行 / 4 行 | 27.8 / 35.9 ms | 18.0 / 24.2 ms（−35% / −33%） |
| 服务吞吐 tok/s，1 路（1207 新 MTP）：散文 / 结构化 / 代码 / 贪心 | **60.3 / 98.6 / 85.7 / 69.2** | **95.7 / 134.3 / 119.1 / 96.9**（+36–59%） |
| 服务吞吐 tok/s，4 路（1207 新 MTP）：散文 / 结构化 / 代码 / 贪心 | **129.4 / 190.4 / 163.3 / 142.7** | **176.5 / 248.9 / 197.3 / 193.1**（+21–36%） |
| 服务吞吐 tok/s，1 路（旧版 12-04 MTP） | 54.8 / 68.4 / 61.3 / 58.9 | 78.8 / 97.4 / 87.4 / 86.1（+42–46%） |
| 服务吞吐 tok/s，4 路（旧版 12-04 MTP） | 124.8 / 181.0 / 128.8 / 127.4 | 168.0 / 242.0 / 170.8 / 180.0（+33–41%） |
| 预填 tok/s，4K / 16K / 64K | 2723 / 2790 / 2659 | 2964 / 2873 / 2750 |
| 常驻内存（1M token KV 池，开视觉） | 84.2 GiB | 74.4 GiB |
| 冷 / 热启动到就绪 | 9.8 / 8.5 s | 11.0 / 9.5 s |
| 困惑度，wikitext-2 test（原始 BF16：6.5667） | 6.5655 | 6.5702（对 BF16 +0.05%，对 FP8 +0.07%） |
| 困惑度，中文维基样本（原始 BF16：12.9297） | 12.968 | 12.986（对 BF16 +0.43%，对 FP8 +0.14%） |
| 留出集 KL（对原始 BF16）/ exp(KL)−1 | 0.0277 / 2.8% | 0.0249 / 2.5% |
| top-1 一致率（对 BF16 / 对 FP8） | 95.46% / 98.58% | 95.63% / 95.04% |
| 留出集 KL（对官方 FP8） | 0.0045（数值底） | 0.0310 |

**`E4AH-X6`**（4 bit 主干 + 6 bit 路由专家）：

| | 官方 FP8 | `E4AH-X6` |
|---|---:|---:|
| 单步解码（无投机），1 行 / 4 行 | 27.8 / 35.9 ms | 15.1 / 21.3 ms（−46% / −41%） |
| 服务吞吐 tok/s，1 路（1207 新 MTP）：散文 / 结构化 / 代码 / 贪心 | **60.3 / 98.6 / 85.7 / 69.2** | **103.9 / 152.0 / 127.6 / 109.5**（+49–72%） |
| 服务吞吐 tok/s，4 路（1207 新 MTP）：散文 / 结构化 / 代码 / 贪心 | **129.4 / 190.4 / 163.3 / 142.7** | **187.4 / 266.4 / 224.5 / 196.5**（+37–45%） |
| 服务吞吐 tok/s，1 路（旧版 12-04 MTP） | 54.8 / 68.4 / 61.3 / 58.9 | 91.3 / 106.8 / 97.6 / 99.1（+56–68%） |
| 服务吞吐 tok/s，4 路（旧版 12-04 MTP） | 124.8 / 181.0 / 128.8 / 127.4 | 178.1 / 256.9 / 183.1 / 186.8（+42–47%） |
| 预填 tok/s,4K / 16K / 64K | 2723 / 2790 / 2659 | 2994 / 3050 / 2892 |
| 常驻内存(1M token KV 池,开视觉) | 84.2 GiB | 73.9 GiB |
| 冷 / 热启动到就绪 | 9.8 / 8.5 s | 11.0 / 9.5 s |
| 困惑度,wikitext-2 test(原始 BF16:6.5667) | 6.5655 | 6.6077(对 BF16 +0.62%,对 FP8 +0.64%) |
| 困惑度,中文维基样本(原始 BF16:12.9297) | 12.968 | 13.077(对 BF16 +1.14%,对 FP8 +0.84%) |
| 留出集 KL(对原始 BF16)/ exp(KL)−1 | 0.0277 / 2.8% | 0.0526 / 5.4% |
| top-1 一致率(对 BF16 / 对 FP8) | 95.46% / 98.58% | 93.27% / 93.05% |
| 留出集 KL(对官方 FP8) | 0.0045(数值底) | 0.0562 |

**任务准确率**,贪心,与官方 FP8 逐题配对(同一二进制):

| 任务 | 官方 FP8 | `E6AH-X6` | `E4AH-X6` |
|---|---:|---:|---:|
| CMMLU(11,582) | 82.19 | 82.68 | 82.76 |
| GSM8K,思考关(1,319) | 97.04 | 95.98 | 96.29 |
| GSM8K,思考开(前 300) | 97.67 | 98.00 | 98.33 |
| HumanEval,思考关 / 开 | 94.51 / 95.12 | 93.29 / 95.73 | 91.46 / 96.34 |
| MBPP(500) | 79.80 | 78.20 | 77.80 |
| 工具调用(189,自建) | 100 | 99.47 | 99.47 |
| 捞针 64K/128K,4 键与 64 键(各 40) | 40/40、40/40 | 40/40、40/40 | 40/40、40/40 |
| 合并差,不含 CMMLU(2,636 题),95% CI | — | −0.87 pp [−1.50, −0.25] | −0.83 pp [−1.55, −0.11] |
| 合并差,含 CMMLU(14,218 题),95% CI | — | +0.24 pp [−0.10, +0.57] | +0.31 pp [−0.04, +0.66] |

**配方的代价。** 思考关的生成类任务(GSM8K、代码)合并约 −0.85 个百分点,统计显著(`E6AH-X6`:−0.87 pp,其中 GSM8K
思考关单项 −1.06 pp [−1.76, −0.37];`E4AH-X6`:−0.83 pp,其中 HumanEval 思考关单项 −3.05 pp [−5.68, −0.42]);CMMLU 约
+0.5 个百分点(同样显著);思考开时差异在约 ±1 个百分点以内。只换主干、专家仍为官方 FP8 的覆盖(`E6AH` / `E4AH`)在同样
的生成类任务上为 −0.19 / −0.34 pp,因此这部分损失主要随 6 bit 专家而来,尽管 6 bit 专家使对 BF16 模型的 KL 下降。
`E4AH-X6` 对原始 BF16 模型的 KL 约为官方 FP8 检查点的两倍。冷启动比官方目录慢约 1 s(原因未查明)。更难的任务、长文写作
与 128K 以上的上下文未测。

**测量方法。**
- 单步解码:一次不带投机的引擎步(`qwen-step`),1 行或 4 行,两遍平均。
- 服务吞吐:对运行中的服务,T 0.7、开思考采样(散文 / 结构化 / 代码提示),另加散文提示贪心;1 路或 4 路并发;各臂先顺序
  再倒序各跑一遍,两遍平均。
- 预填:对运行中的服务(1M token KV 池),每次新文本,3 次均值。内存:引擎进程,1M token KV 池、开视觉。启动:到 `/health`,
  冷启动先清空页缓存。
- 困惑度只在人写的公开语料上报告(窗口 4096、步幅 2048,每个 token 只评一次)。留出集(54,566 个评分行,teacher
  forcing)是模型生成的文本,只报告 KL、不报告困惑度;exp(KL)−1 相当于在 BF16 模型采样文本上的困惑度增幅。BF16 的数字来自
  参考实现;引擎 FP8 的困惑度与参考实现 FP8 相差在 0.05% 以内。

### 预填提速与可选 L1 开关

默认开启的 L0 预填优化(2 block/SM XOR 交错共享内存的 FP8 MoE 预填 GEMM 与向量化 combine、多 warp 双 v-head GDN 递推、
BF16 GDN `conv + prep` 融合、上游核直接写 BF16 平面消除独立 `split_kernel` 及零拷贝 `layer_attn` 切片)在保证 logits 与贪心输出
**逐位不变**的前提下,全面提升三个目录的服务口径预填吞吐(4K / 16K / 64K,3 次新文本均值):

| 目录 | 优化前(tok/s) | 默认 L0(tok/s) | 提升 |
| --- | ---: | ---: | ---: |
| 官方 FP8 | 2550 / 2654 / 2586 | **2723 / 2790 / 2659** | +6.8% / +5.1% / +2.8% |
| `E6AH-X6` | 2815 / 2747 / 2612 | **2964 / 2873 / 2750** | +5.3% / +4.6% / +5.3% |
| `E4AH-X6` | 2837 / 2876 / 2740 | **2994 / 3050 / 2892** | +5.5% / +6.1% / +5.5% |

另提供两个**默认关闭**的舍入级(L1)预填开关:

- **`QWEN4_FP8_MOE_NOTOT=1`**(官方 FP8):FP8 MoE 预填 up GEMM 去掉 512-k `tot` 分片归约(仅改变跨 k 块的 FP32 加法树)。
  12K 引擎预填再快 **+2.7%**(4.130 → 4.023 s);对默认路径的留出集直接 KL 为 **0.0017**(中位 0.00000,top-1 一致 99.26%)。
- **`QWEN4_QSA_DB32=1`**:双缓冲 `FT=32` QSA 预填注意力(3 block/SM,将 V 与下一块 K 的加载和 MMA 重叠)。在 `E6AH-X6` 上
  16K / 64K 预填再快约 **3–4 个百分点**(2873 → 2995 tok/s,较基线 +9.0%;2750 → 2831 tok/s,较基线 +8.4%);对默认路径的留出集
  直接 KL 为 **0.0048**。

### 将 n-gram 表留在 NVMe(`QWEN4_PLE_NVME=1`)

默认情况下,Qwen4 的 20.48 GB FP8 逐层 n-gram(PLE)表常驻统一内存。设置 `QWEN4_PLE_NVME=1`(默认关闭)后,该表留在 NVMe 上,
每步通过 **`O_DIRECT`** 按需读取(`QWEN4_PLE_NVME_IO=direct`,解码走 32 线程持久池,预填走 128 线程合并读 + 下一宏块异步预取)。
输出与常驻路径**逐位相同**(含 20K 跨宏块预取在内的 17/17 logits 与 64 贪心 token 全一致)。

- **内存**:省 **19.1 GiB** 常驻内存(官方 FP8 GPU 分配 86,268 → 66,736 MiB,`MemAvailable` +19.5 GiB;`E6AH-X6` 76,199 →
  56,667 MiB),且 **OS 页缓存零增长**(`O_DIRECT` 绕过页缓存;对照 `mmap` 单轮预填 `Cached` 即涨约 2 GiB)。`start-qwen4.sh` 会自动
  把默认 `QWEN4_MIN_AVAIL_GIB` 从 70 降到 50。
- **启动**:冷/热启动均快约 **2.3 s**(官方 FP8 冷 9.73 → 7.48 s、热 8.45 → 6.08 s;`E6AH-X6` 冷 10.93 → 8.62 s、热 9.48 → 7.31 s)。
- **预填**:不退化,冷热一致(官方 FP8 4K/16K/64K 冷 2697 / 2810 / 2816 tok/s、热 2691 / 2804 / 2791 tok/s)。
- **解码**:官方 FP8 慢 **1.4–3.1%**(散文 C1 −1.8%、C4 −1.4%;结构化 C4 −3.1%;代码 C4 −1.4%),`E6AH-X6` 慢 **3.7–5.8%**
  (散文 C1 −3.8%、C4 −3.7%;结构化 C4 −4.3%;代码 C4 −5.8%)。
- **长稳**:10 分钟混合压测(602.3 s、158 请求、13,225 解码块、0 错误)步时 **P50 34.5 ms / P99 44.8 ms**(max 53.5 ms),
  无读盘尖峰;累计读取 660 万行,`Cached` 仅增 4 MiB。与 `QWEN_PCACHE=1` 和视觉功能共存。

## 5. 开关

在 `spark.env` 中设置(导出给引擎和前端)。精度等级同 [qwen-switches.zh-CN.md](qwen-switches.zh-CN.md):L0 逐位相同,
L1 舍入级,L2 只影响草稿,L3 有损。

| 变量 | 默认 | 含义 | 等级 |
| --- | --- | --- | --- |
| `QWEN4_MODEL` | 无 | 模型目录:官方 FP8 检查点或拼装好的配方目录。 | — |
| `QWEN4_ASSETS` | `$SPARK_HOME/assets/qwen4` | `draft_vocab_65536.json` 所在目录(以 `QWEN_ASSETS` 传给引擎)。 | — |
| `QWEN4_MODEL_NAME` | `Qwen4-35B-A3B` | 对外的模型名。 | — |
| `QWEN4_SPEC` | `1` | `1`:MTP 投机解码(`QWEN_MTP=1`);`0`:普通批量解码。两者输出相同(按种子)。 | L0 |
| `QWEN4_MIN_AVAIL_GIB` | `70`(`QWEN4_PLE_NVME=1` 时为 `50`) | `MemAvailable` 低于该值时不启动。 | — |
| `QWEN4_PLE_NVME` | `0` | `1`:将 20.48 GB FP8 PLE n-gram 表留在 NVMe(`O_DIRECT` 按需读 + 宏块异步预取)。省 19.1 GiB、启动快约 2.3 s、预填不退、解码慢 1.4–3.1%(官方)/ 3.7–5.8%(`E6AH-X6`)。 | L0 |
| `QWEN4_PLE_NVME_IO` | `direct` | `QWEN4_PLE_NVME=1` 时的 I/O 模式:`direct`(`O_DIRECT`,页缓存零增长,默认),或诊断模式 `mmap` / `mmap_dontneed`。线程数调参:`QWEN4_PLE_NVME_THREADS`(解码池,默认 32)、`QWEN4_PLE_NVME_PF_THREADS`(预填池,默认 128)。 | L0 |
| `QWEN4_FP8_MOE_NOTOT` | `0` | `1`:FP8 MoE 预填 up GEMM 去掉 512-k `tot` 分片归约(12K 预填 +2.7%,对默认直接 KL 0.0017)。 | L1 |
| `QWEN4_QSA_DB32` | `0` | `1`:双缓冲 `FT=32` QSA 预填注意力(`E6AH-X6` 16K/64K 预填再快约 3–4 个百分点,对默认直接 KL 0.0048)。 | L1 |
| `QWEN4_FP8_MOE_V1` / `QWEN4_GDN_ROWS_V1` / `QWEN4_GDN_CONV_PREP` / `QWEN4_PF_FUSE_SPLIT` | `0` / `0` / `1` / `1` | 默认开启的 L0 预填优化单项回退开关(分别设为 `1` / `1` / `0` / `0` 可回退到旧核)。 | L0 |
| `QWEN_VISION` | `1` | 官方 BF16 视觉塔(常驻 +0.84 GiB)与图片 / 视频请求;`0` = 纯文本(带媒体的请求返回 400)。两种取值下文本输出相同。 | — |
| `QWEN_KV` | `f16` | Qwen4 的 KV 精度:`f16`(与 bf16 同字节、舍入细 8 倍,预填注意力快 3%)、`bf16`、`f32`(最准,KV 内存翻倍)。带图提示对 KV 精度最敏感。 | L1 |
| `QWEN_KV_TOKENS` | `1048576` | KV 池 token 数(f16 约 21 GB);前端最大长度随之。 | — |
| `QWEN_DRAFT_TEMP` | Qwen4 `0.7`(Qwen3.8 `1.0`) | 耦合起草以该值 × T 采样草稿。按种子输出不变;服务吞吐 +0.5–2.6%。 | L2 |
| `QWEN_SERVE_HEAD_TOPK` | 开(`=0` 关) | 所有序列都只需前 k 个候选时(贪心,或 top_k ≤ 20 且 penalty 非负),验证 / 解码行用 FP8 粗筛头 + 1024 候选精确重打分;证书不成立的行回退精确头。 | L0 |
| `QWEN_SPEC_K` / `QWEN_SPEC_KMAX` / `QWEN_SPEC_CUMCONF` / `QWEN_SPEC_COST` | Qwen4:`2` / `3`(3 路起为 2)/ `0.7` / `28.2,3.3,2.2,1.9,1.5,0.15` | 草稿策略(按 Qwen4 成本曲线标定)。 | L0 |
| `QWEN_VIS_ATT` | `f32x` | 视觉注意力:`f32x` fp32 精度的张量核注意力(共享 `shim/vit_attn.cu`);`f32` 普通 fp32 路径;`auto` 每段超过 `QWEN_VIS_ATT32_MAX`(16384)patch 时用 f16;`f16` 全部 f16(超大图更快,logits 上有可测 KL)。 | L1 |
| `QWEN_LOAD_GAP_MB` | `8` | 加载预读区段在不属于该层的字节超过此值处切开(官方分片中夹着 n-gram 表;`0` = 每文件一段,会把 18.4 GB 读两遍)。 | L0 |
| `QWEN_DRAFT_GATHER` | 开(`=0` 关) | 草稿头直接从 BF16 输出头按行取(0.06 s,原 0.9 s)。 | L0 |
| `QWEN_FRONT_EARLY` | Qwen4 为 `1` | 前端与引擎同时启动;`0` = 引擎就绪后再启动前端。 | — |
| `MM_CANVAS_DROP` | Qwen4 为 `1` | 前端媒体缓存只保留 `/dev/shm` 画布文件,不在进程内再存一份像素(媒体请求下前端 RSS 不再上涨)。 | — |
| `QWEN_PCACHE` | 关(`=1`) | NVMe 前缀缓存(`QWEN_PCACHE_DIR`、`QWEN_PCACHE_GIB`)。已在 Qwen4 上验证:19K token 对话重启后从盘恢复,TTFT 7.5 → 0.22 s,输出相同。 | L0 |
| `QWEN4_MOE_GEMV` | 按行数调好的默认值 | 6 bit 专家解码 GEMV 的调参(仅配方目录);改 K 切片数会改变求和顺序。 | L1 |
| `QWEN_FP8_ACT=a8` / `QWEN_BF16_TERMS=1` | 关 | 有损的预填捷径(预填时间 −9% / −6%;KL 0.015 / 0.0085)。不建议开启。 | L3 |
| `QWEN4_EXPECT_EXPERTS` / `QWEN4_EXPECT_KV` / `QWEN4_EXPECT_SPEC` | 按目录判断 / `f16` / 按 `QWEN4_SPEC` | 前端启动自检的预期值。 | — |

[qwen-switches.zh-CN.md](qwen-switches.zh-CN.md) 中 Qwen3.8 的开关同样适用于 Qwen4,除非上表给出了 Qwen4 的默认值。

## 6. 质量取向

DGX Spark 的 128 GB 统一内存足以在 1M token KV 池下轻松放下官方 FP8 权重,因此 spark-engine 的默认路径以**保真为先**:

- **默认加载官方 FP8 权重。** 默认配置原样加载 `Qwen/Qwen4-35B-A3B-FP8`(FP8 路由专家与 n-gram 表、BF16 主干、f16 KV 缓存、
  fp32 精度视觉注意力)。
- **默认开启的优化只允许输出逐位不变(L0)。** 任何默认打开的算子或数据流优化——包括预填 GEMM / GDN / 拆面融合与可选的
  `QWEN4_PLE_NVME=1` 按需读取——都要求在 logits 和贪心解码上与参考路径逐位相同。
- **只改变舍入顺序的做成默认关闭开关(L1)并给出 KL。** 仅改变浮点求和或舍入顺序的优化默认关闭,同时提供相对默认路径的实测留出集
  KL(`QWEN4_FP8_MOE_NOTOT=1`:KL 0.0017;`QWEN4_QSA_DB32=1`:KL 0.0048)。
- **量化配方是可选项,且公开每项指标与代价。** `E6AH-X6` 与 `E4AH-X6` 由用户按需拼装启用,每个配方都给出对原始 BF16 的留出集
  KL、公开人工语料困惑度(仅报告 wikitext-2 与中文维基;留出集只报对 BF16 的 KL,不报留出集困惑度)、配对任务集得分及实测代价
  (生成类任务不开思考时合并约低 0.85 个百分点、冷启动多约 1 s),由用户自行在速度/内存与保真度之间取舍。
- **更激进的有损路线不进默认路径。** 例如把权重和激活都降到 4 位(或降低稠密累加精度)以换取更高预填 / 解码速度的做法,不会进入
  默认路径。

## 7. 已知限制

- 只支持单节点(Qwen4 没有张量并行)。
- 不支持音频输入(400)。`response_format` 与 `tool_choice: required` 不生效;`n` 只能为 1。
- 大图视觉编码较慢:1K token 图约 0.4 s,4K token 约 2.7 s,16K token(4096×4096)约 32 s;编码期间其他请求不解码。
  `QWEN_VIS_ATT=auto` / `f16` 更快,但有 KL 代价。
- 需要缩放的图片,像素可能与官方 torchvision 后端相差一级(与官方 PIL 后端逐位相同);16 位 PNG 按 PIL 的方式转为 8 位。
- 带图提示比纯文本对 KV 精度更敏感;`QWEN_KV=f32` 最准(KV 内存翻倍)。
- 只给 `temperature`、或 `top_k` > 20 的请求不走粗筛输出头(官方采样默认会补上 `top_k` 20,默认请求不受影响)。
- 配方目录启动比官方目录慢约 1 s;其草稿头由 EXL3 前向构建(0.5 s)。
- 配方是有损的,见上文"配方的代价"。

## 8. 许可证

Qwen4-35B-A3B 及其 FP8 检查点:Apache-2.0(Qwen)。覆盖仓库 `fly9i/Qwen4-35B-A3B-FP8-EXL3-6bit-trunk` 与
`fly9i/Qwen4-35B-A3B-FP8-EXL3-4bit-trunk`:Apache-2.0,派生自基础模型。spark-engine 不分发其中任何文件。
