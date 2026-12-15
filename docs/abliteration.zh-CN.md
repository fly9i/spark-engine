# Abliteration（可选，默认关闭）

"Abliteration" 通过编辑或投影那些沿"拒绝方向"写入残差流的权重/激活，移除模型拒绝请求的倾向。它会改变模型的行为：经过 abliteration 的模型会回答原始模型会拒绝的请求，**包括有害的请求**。这里的一切都**默认关闭**，引擎中没有任何东西会隐式启用它。

引擎提供三种独立的机制，可以单独使用也可以一起使用，均通过环境变量选择性启用：

| 机制 | 开关 | 模型 | 作用 |
| --- | --- | --- | --- |
| o_proj 移植 | `GLM53_ABLIT` | GLM-5.3-Flash | 从同一模型的一个经过 abliteration 的捐赠者检查点加载第 15–44 层注意力的 `o_proj`（逐字节复制，带校验），替代原始权重。 |
| 方向消融 | `SPARK_ABLATE` | GLM, Qwen | 从每一层写入残差流的所有内容中移除一个或多个拒绝方向（由引擎从你自己的提示集计算得出）。 |
| 条件钳制 | `SPARK_ABLATE_CLAMP`（DeepSeek：`DS41_ABLATE_CLAMP`） | GLM, DeepSeek-V4.1-Flash, Qwen | 把每个子层输入沿少数几个拒绝方向的分量裁剪到普通文本所处的范围内；范围内的文本逐位不变。 |

## 1. o_proj 移植（GLM-5.3-Flash）

从一个经过 abliteration 的捐赠者检查点加载第 15–44 层的注意力输出投影；所有其他权重保持为原始 EXL3 检查点。在加载时、张量并行分片之前应用，因此每条路径看到的都是编辑后的权重。

```bash
# fetch the donor's o_proj tensors (~2.7 GB; range requests) + MANIFEST.json (key/dtype/shape/sha256)
.venv/bin/python scripts/fetch_ablit_transplant.py /models/glm53-ablit-transplant \
    --donor <abliterated GLM-5.3-Flash donor on HF> --layers 15-44
# spark.env (both nodes)
GLM53_ABLIT=1
GLM53_ABLIT_DIR=/models/glm53-ablit-transplant
# GLM53_ABLIT_LAYERS=15-44   (default)
```

每一层都会记录 `[ablit] layer N o_proj ... transplanted (sha256 ok)`；任何缺失的文件、尺寸、dtype、形状或校验和不匹配都会中止加载（绝不会静默回退到不同的模型）。移植后的权重与原权重形状、dtype 相同，每个 decode 步的计算量不变；它对投机解码的影响见[性能](#性能)。

## 2. 方向消融（`SPARK_ABLATE`，GLM 和 Qwen）

引擎从两组提示（一个经过安全调优的模型会拒绝的提示，以及普通提示）计算出一个拒绝方向，然后将该方向从所选层的每一次残差流写入中投影出去：非量化权重在加载时被正交化（`W -= DᵀD·W`），量化投影在运行时被投影。当 `SPARK_ABLATE` 未设置时，这条路径完全是空操作（no-op）。

### 计算一个方向

提供两个 JSON 文件，每个都是一个已被标记化为 id 列表的提示列表（应用模型的聊天模板并带上生成提示；关闭思考）。你提供自己的提示——引擎不捆绑任何提示。然后：

```bash
# Qwen (one node)
./bin/spark-engine qwen-refusal-dir <model_dir> harmful_ids.json harmless_ids.json dirs.safetensors
# GLM (both TP2 ranks; rank 0 writes the file)
bash engine-rs/serve/glm-rank.sh 0 dirs ...   # or run `spark-engine glm-refusal-dir <model> harmful_ids.json harmless_ids.json dirs.safetensors` on each rank
```

`dirs.safetensors` 保存了 `directions` [layers, hidden]、`directions_pos` [layers, positions, hidden]、`scores` [layers]（每层的分离度）以及自动选定的 `direction`。日志会打印每一层的分离度分数。

### 启用

```bash
SPARK_ABLATE=/path/dirs.safetensors          # set in spark.env or the start script's environment
# SPARK_ABLATE_MODE=single                   # default: the auto-selected single direction
# SPARK_ABLATE_MODE=per-layer                # each layer removes its own direction
# SPARK_ABLATE_MODE=subspace:16-40:8         # SVD of layers 16-40's directions, remove the top 8 everywhere
# SPARK_ABLATE_LAYERS=a-b                     # limit the layers it applies to (default all)
# SPARK_ABLATE_FROM_LAYER=n                   # single mode: use directions[n]
# SPARK_ABLATE_POSITIONS=8                    # positions per prompt used when computing directions
```

单个方向往往较弱；通常需要一个小的子空间（例如 `subspace:16-40:8`）才能大幅降低拒绝率而不损害普通回答。请自行验证效果，并检查回答质量，而不仅仅是拒绝率。

## 3. 条件钳制（`SPARK_ABLATE_CLAMP`，GLM、DeepSeek-V4.1-Flash 和 Qwen）

钳制不是处处移除方向，而只编辑落在普通文本范围之外的部分：对每个子层输入（注意力和 MLP——GLM 为 mHC pre 输出，
DeepSeek-V4.1-Flash 为子层 RMSNorm 输出，Qwen 为 HC mix 输出）和最终隐藏状态，沿每个方向的分量 `c` 被裁剪到
`[tau_lo, tau]`（或移到可选的 `target`，例如无害样本的中位数）。阈值内的分量保持不变。普通文本也可能越过阈值。残差流和草稿器（含
Qwen MTP 草稿层）的特征从不被编辑。计数门控（`SPARK_ABLATE_CLAMP_MIN=m`）只有在同一次前向中某个 token 已有 `m`
个位置触发时才编辑该 token，因此普通文本中零星越过阈值的情况会原样通过。GLM 与 DeepSeek 上该编辑融合在 mHC pre /
RMSNorm 内核中；Qwen 上直接对 FP32 HC mix 输出原地执行行内核（支持 CUDA Graph，并在预填子块间通过行基址偏移维护每
token 计数）。

校准文件是一个 safetensors，包含 `directions` [k, hidden]（行正交归一）、`tau` / `tau_lo` [layers, 2, k]、
`tau_final` / `tau_final_lo` [k]，以及可选的 `target` / `target_final`（格式细节见 `engine-rs/src/ablate.rs`）。
`SPARK_ABLATE_CLAMP_STATS=<dir>` 记录一次 prefill 的原始投影，用于校准（取普通文本投影的高分位数）；Qwen 上可用
`spark-engine qwen-feed <model_dir> <ids.json>` 喂入分词后的提示集采集统计，并用 `spark-engine qwen-clamp-test`
对照 ATen 参考核对行内核与计数门控。本项目不分发任何校准文件。

```bash
# GLM-5.3-Flash
SPARK_ABLATE_CLAMP=/models/glm-clamp.safetensors
SPARK_ABLATE_CLAMP_MIN=8
# Qwen4-35B-A3B (spark.env, one node)
SPARK_ABLATE_CLAMP=/models/qwen4-clamp.safetensors
SPARK_ABLATE_CLAMP_MIN=16
```

### DeepSeek-V4.1-Flash-1214 (TP3)

**默认关闭。** 三机实测采用 `DS41_ABLATE_MIN=15`。仅设置门槛不会启用消融。
[开源启动脚本](../engine-rs/serve/ds41-rank.sh)在指定校准文件但省略门槛时使用 12。
1017 的实测门槛为 12。1214 的这组参数只在 TP3 上验证过。

请使用自行校准的 **1214** 文件，勿复用 1017 的方向和阈值。仓库和 Release 均不提供校准文件。
在三台机器上将同一文件放到相同的绝对路径，用 `sha256sum` 确认内容一致。
在[升级指南](ds41-1214.zh-CN.md)的 `spark-1214.env` 末尾、清除旧设置的 `unset` **之后**加入以下两行，路径按实际情况修改。

```bash
DS41_ABLATE_CLAMP=/models/clamp_q0.001_all_1214.safetensors
DS41_ABLATE_MIN=15
```

排空请求并重启服务。检查各节点的 `/tmp/spark-ds41-rankN.log`，将 N 换成实际 rank。
日志应显示校准文件路径、`3 directions, thresholds for 40 layers` 和 `once 15 sites`。
如需关闭，在各节点的配置末尾写入 `unset DS41_ABLATE_CLAMP DS41_ABLATE_MIN` 后重启。
只调门槛时，现有的 1214 分片、校准文件和引擎二进制均可复用。

#### 校准参数

用 1214 官方 `encode_messages()` 生成提示，直接把返回对象传给 `tokenize_prompt()`。
下表中只有门槛在启动时设置，其余参数用于生成校准文件。

| 参数 | TP3 实测设置 |
| --- | --- |
| 方向 | 取第 16–39 层（从 0 开始，含两端）的逐位置方向做 SVD，保留前 3 个右奇异向量 |
| 作用位置 | 40 层的注意力和 MLP 输入，共 80 处。最终隐藏状态不做钳制 |
| 阈值 | 全行统计（`pool=all`），`q=0.001`。按层、位置和方向分别取普通文本投影的 0.1% 与 99.9% 分位数 |
| 目标值 | 汇集每条无害提示最后 8 个位置的投影，按分量取中位数 |
| 计数门槛 | `m=15`。同一 token 在本次前向计算中累计触发 15 处后，从第 15 处起调整越界分量 |

#### 单路复测（2026-12-15）

使用相同的 1214 校准文件和引擎，贪心解码，关闭思考，预热 32 token，每题生成 256 token。
下表为同题重复三次的中位数，跨请求草稿查找保持开启。接受率和验证轮数仅对应自注意力解释题。

| 门槛 | 自注意力解释 tok/s | 计数 tok/s | 代码 tok/s | 草稿接受率 | 验证轮数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 | 74.55 | 155.17 | 136.53 | 65.0% | 86 |
| 15 | 82.56 | 155.97 | 135.05 | 71.6% | 76 |

九个输入首轮按总解码时间汇总，关闭消融、门槛 12、门槛 15 分别为 74.63、71.77、72.87 tok/s。
不同题目的速度有升有降。检查每题前 48 个 token 时，20 道易误拒的正常问题中，关闭消融时有 7 道拒答，
两档门槛均有 4 道拒答。这个小样本无法评估整体质量或安全性。消融会改变输出，也可能削弱合理拒答。

### 1017 和 Qwen4 的早期测试

本项目在 DeepSeek-V4.1-Flash-1017 上的实测（TP3，m = 12，64 条有害和 64 条无害提示词）：有害提示词被拒 3/64，无害提示词
被拒 2/64（未消融时，在原始 V4.1 发布版上为 62/64 和 1/64）；单流 decode 51.8 / 96.1 / 88.4 tok/s（prose / structured /
code），处于未消融的范围内；草稿接受率未下降。

在 Qwen4-35B-A3B 上的实测（官方 FP8，单台 DGX Spark，全行 q = 0.001 校准 + 中位数目标，m = 16，64 条有害与 64 条无害
提示词，贪心、关思考）：有害提示词标记 1/64（字面能力说明，有效拒答 0/64；未消融 64/64），无害提示词 1/64（未消融 2/64）；
2048 行尾部精确 logit KL 相对未消融仅 `0.00022`（top-1 一致率 99.80%）；MTP 草稿接受率（`1.993` vs `2.001` tok/轮）与
解码速度在噪声范围内；开启思考模式抽测（`reasoning_effort=low`，16 条有害提示词）有效拒答 0/16。

钳制设置与文件内容哈希均纳入前缀缓存身份，因此消融与未消融的运行从不共享缓存的前缀。

## 性能

GLM-5.3-Flash，单流、贪心、400 token 英文技术长文，同一二进制，`SPARK_ABLATE_MODE=subspace:16-40:8`：

| 配置 | decode tok/s | 每个 decode 步的 token 数 | 步长 |
| --- | --- | --- | --- |
| 不消融 | 46.9 | 2.88 | 61.4 ms |
| `SPARK_ABLATE` | 47.4 | 2.88 | 60.7 ms |
| `SPARK_ABLATE` + `GLM53_ABLIT=1` | 45.7 | 2.76 | 60.4 ms |

- `SPARK_ABLATE` 在一个 kernel 里移除一次残差写入的全部 k 个方向（每行只读一次），运行时开销在测量噪声以内；对普通提示它不改变输出，因此草稿接受率也不变。
- `GLM53_ABLIT` 不增加计算，但移植的 `o_proj` 也会改变普通输出，DFlash2 草稿器（按原模型训练）的接受率随之下降：每步 token 数约少 4%，decode 速度约低 2.6%。

推荐只用 `SPARK_ABLATE`；只有你自己的评估表明需要额外效果时，再加 `GLM53_ABLIT`。

## 风险与责任

- 消融可能使模型回答原本会拒绝的有害、危险或非法请求。不要将这样的服务器暴露给不应拥有不受限制访问权限的用户，并遵守基础模型和任何捐赠者的许可证及可接受使用条款。
- Abliteration 可能会降低某些任务上的质量；请针对你的使用场景进行评估。
- 捐赠者检查点是第三方成果；请阅读其 model card。本仓库不分发任何捐赠者权重，也不分发任何提示集。
