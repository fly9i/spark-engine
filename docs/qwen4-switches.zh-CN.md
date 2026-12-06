# Qwen4-35B-A3B：环境变量开关

Qwen4 路径没有 profile 文件：所有默认值都编译在代码里（或由 `engine-rs/serve/start-qwen4.sh` 设置），并且就是调好的
设置。要改某一项，在 `spark.env` 或 `start-qwen4.sh` 的环境里设置对应变量。引擎在加载时或第一次用到时读取每个变量，
只读一次；decode 的 CUDA 图按启动时的取值捕获。

精度等级（与 [qwen-switches.zh-CN.md](qwen-switches.zh-CN.md) 相同）：

- **L0**：输出逐位相同。
- **L1**：舍入级差别，与 FP32 参考相比不劣化。
- **L2**：只影响草稿侧；验证后的输出不变。
- **L3**：有损。
- **—**：不是数值开关（资源、路径、日志）。

布尔约定："开（`=0` 关）"表示除 `0` 以外的任何值都保持开启；"关（`=1`）"表示只有 `1` 才打开。

## 服务设置

| 变量 | 默认值 | 含义 | 等级 |
| --- | --- | --- | --- |
| `QWEN4_MODEL` | 无（在 `spark.env` 中设置） | 模型目录（`RadixArk/Qwen4-35B-A3B-NVFP4`），由 `start-qwen4.sh` 传给引擎（`qwen4-serve`）和前端（`--model-dir`，前端从中读取分词器和 `encoding_qwen4.py`）。 | — |
| `QWEN4_DFLASH_MODEL` | `start-qwen4.sh`：`none` | DFlash2 草稿模型目录（`RadixArk/Qwen4-35B-A3B-Dflash2`）。`none` 或不设置：不做推测解码（每步一个 token）。加载时会检查草稿模型的形状是否与内核一致。 | L2 |
| `QWEN4_DFLASH_K` | `3`（限制在 0..7） | 每轮草稿数，最多为草稿模型的 `block_size − 1`（7）。`0`：不加载草稿模型。 | L2 |
| `QWEN4_DFLASH_FP4` | 开（`=0` 用 FP8） | 草稿模型的输出头（目标模型 `lm_head` 的副本）用 NVFP4（286 MB）；`0`：逐行 FP8。k = 3 时每轮的 propose 阶段用 NVFP4 为 2.14 ms，用 FP8 为 3.19 ms（`QWEN4_PROFILE=1`，3 个 512 token 回复的中位数）。只改变提出哪些草稿。 | L2 |
| `QWEN4_DENSE_MODE` | `mixed` | 稠密（非专家）线性层 decode 副本的精度；prefill 始终用它们的 BF16 权重。`mixed`：GDN `in_proj_qkvz` / `out_proj` 和共享专家用 NVFP4；注意力 q/k/v/o、QSA indexer、hyper-connection 混合、PLE 的 key / value 投影和 `lm_head` 用逐行 FP8；router、`shared_expert_gate` 和 GDN a / b 保持 BF16。`fp8`：原本 NVFP4 的也改用 FP8。`bf16`：不做量化副本（decode 更慢，占用更多内存）。与 `bf16` 相比的 decode logits（1,695 行 teacher forcing）：`mixed` KL 0.200 / top-1 0.866，`fp8` 0.142 / 0.902；仅把 BF16 decode 的激活舍入到 BF16 就有 0.113 / 0.912。 | L3 |
| `QWEN4_HC_FP4` | 关（`=1`） | 在 `QWEN4_DENSE_MODE=mixed` 下，hyper-connection 混合改用 NVFP4，不用逐行 FP8。比融合后的 FP8 kernel 略慢（短上下文下 k = 3 每轮投机 20.2 ms，FP8 为 19.9 ms），精度也更差（与 `bf16` 的 KL 为 0.278，FP8 为 0.200）。 | L3 |
| `QWEN4_KV_TOKENS` | `262144` | KV 池大小（token，向下取到 4 的倍数，最少 1,024），平均分给各个存储。单个请求（prompt + 输出）最多用到所在存储的份额减去几行；`start-qwen4.sh` 把引擎日志里的上限（`max_len`）作为 `--max-model-len` 传给前端。 | — |
| `QWEN4_SERVE_STORES` | `1`（1..4） | 序列存储数。每个存储保留已提交的历史和 prompt 检查点，用于完全相同前缀的复用（GDN 递推状态无法回退）；没有任何存储持有其前缀的 prompt 占用最久未用的那个。请求仍然一个接一个地运行：多个存储只是让更多对话保持热状态，代价是每个的上下文更短。 | — |
| `QWEN4_SERVE_CKPT` | 开（`=0` 关） | 在 prompt 最后一个 `<\|im_start\|>` 处保存检查点（GDN 和 conv 状态、QSA indexer 环、PLE 窗口、DFlash2 上下文）。对话的下一轮恢复检查点，只 prefill 后面的部分，即使客户端回传的上一轮回复与生成的 token 对不上。 | L1 |
| `QWEN4_SERVE_CKPT_MIN` | `256` | 保存检查点所需的最短 prompt 长度（检查点位置之前的 token 数）。 | L1 |
| `QWEN4_PREFILL_MACRO` | `8192`（≥ 1） | 每个 prefill 宏块的 prompt token 数（embedding、PLE 收集、一批 MoE）。每个宏块都要把 40 × 256 个专家完整读一遍，块越大，这部分开销摊得越薄：8192 / 4096（配合 `QWEN4_PREFILL_CHUNK`）在 2K–64K 比 2048 / 2048 快 13–14%，在 131K–250K 快 7–8%，峰值激活多约 0.5 GB。 | L1（改变分块边界） |
| `QWEN4_PREFILL_CHUNK` | `4096`（> 0，4 的倍数） | 宏块内层优先 prefill 子块的行数（注意力、GDN、稠密投影）。 | L1 |
| `QWEN4_MEMGUARD_GIB` | `8` | `start-qwen4.sh` 的看门狗：每 0.5 s 检查 `MemAvailable`，低于这个 GiB 数就杀掉引擎（统一内存耗尽可能让 GB10 卡死）。`0`：不启用看门狗。 | — |
| `QWEN4_SERVED_NAME` | `qwen4-35b-a3b` | `/v1/models` 报告的模型 id（前端 `--model-name`）。 | — |
| `QWEN4_DEFAULT_TEMPERATURE`、`QWEN4_DEFAULT_TOP_P`、`QWEN4_DEFAULT_TOP_K` | `1.0`、`0.95`、`20` | 前端：请求没有给出时使用的采样参数（取自检查点的 `generation_config.json`）。`top_k` 为 0 或 −1 表示关闭。 | — |

## 内核与调度开关

保留用于 A/B 测试；默认值即实测最优。等级相对于默认路径。

| 变量 | 默认值 | 含义 | 等级 |
| --- | --- | --- | --- |
| `QWEN4_GDN_FUSED_COMMIT` | 开（`=0` 关） | 最多 8 行的提交不再把接受的行重放一遍 GDN 递推，而是把它们的递推输入复制到每个序列的缓冲区，由下一次 verify 的递推内核先把它们应用到状态上（每轮每层省掉一次 2 MB 状态的读写）。prefill 之前和请求结束时冲刷，重置 / 恢复检查点时丢弃。运算和顺序都不变：`=0` 时 14 个回归请求（贪心、采样、流式、并发）的输出完全相同，decode 速度在噪声范围内一致。 | L0 |
| `QWEN4_MOE_TC` | 开（`=0` 关） | 超过 32 行的 MoE 调用（prefill）走块缩放 FP4 张量核内核（`mxf4nvf4`，sm_121a），激活量化为 NVFP4；`0`：任何行数都用 decode 内核（FP32 激活、NVFP4 权重），prefill 慢约 4 倍（16K 提示：923 对 4,031 tok/s）。每次 MoE 调用时读取。`0` 会改变 14 个回归请求中 6 个的贪心输出（都是提示超过 32 token 的请求）；哪种设置更接近参考没有测过（`qwen4-kl` 只覆盖 decode 行）。 | L1 |

## 诊断与开发工具

供 `qwen4-gen`、`qwen4-spec`、`qwen4-kl` 探测工具和计时使用；服务时不需要。

| 变量 / 命令 | 含义 |
| --- | --- |
| `QWEN4_PROFILE=1` | 推测解码轮（服务端和 `qwen4-spec`）在各阶段前后同步，打印 `[prof]` 行（PLE 打包、verify、采样、commit、absorb、propose）。会拖慢 decode。 |
| `QWEN4_LAYER_PROFILE=1` | eager 的 decode / verify 步打印各组件耗时（`[lprof]`：HC、GDN、QSA、MoE、PLE、`lm_head`）；`qwen4-spec` 此时跳过图捕获，在 prefill 之后计时 eager verify 步。 |
| `QWEN4_PREFILL_PROFILE=1` | prefill 在各阶段之间同步，打印各阶段耗时（PLE 主机侧 / GPU 侧、HC、GDN、QSA、MoE）。 |
| `spark-engine qwen4-gen <model> <ids_csv> [max_new=64]` | 不带推测的贪心生成；打印 prefill / decode 速度和 token id。 |
| `spark-engine qwen4-spec <model> <dflash\|none> <ids_csv\|len:N> [max_new=256] [k=3] [temp=0]` | 用服务端同样的 CUDA 图对单个 prompt 做推测解码；打印速度、轮数和接受的草稿数。 |
| `spark-engine qwen4-kl <model> <seqs.txt> <ref.pt> [keep=384]` | decode 精度探测：把每行 token id 以 teacher forcing 方式走一遍 decode 路径（每步 4 行，同 k = 3 的 verify），保留最后 `keep` 行的 log-softmax。没有 `ref.pt` 时写出它（参考用 `QWEN4_DENSE_MODE=bf16` 运行）；有则打印 KL(ref ‖ 本次) 和 top-1 一致率。 |
