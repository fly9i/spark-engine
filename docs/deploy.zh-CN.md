# 部署

本页介绍 GLM-5.3-Flash（两节点或三节点）、Qwen3.8-Flash-Next 和 Qwen4-35B-A3B（各为单节点）。三节点运行 DeepSeek-V4.1-Flash 有单独的部署方法
[ds41.zh-CN.md](ds41.zh-CN.md)，它以本页第 1、3、5 节为基础。

## 1. 硬件与系统

| | GLM-5.3-Flash | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
| --- | --- | --- | --- |
| 机器 | 2× DGX Spark（GB10），每台 128 GB 统一内存；或 3×（TP3） | 1× DGX Spark | 1× GB10 级机器（DGX Spark 或 RTX Spark N1X） |
| 互连 | 两台 Spark 的两个 ConnectX-7 QSFP 端口直连（2 × 200 Gb/s RoCE） | — | — |
| 磁盘 | 每个节点约 170 GB（checkpoint 164 GB + 草稿模型 2.2 GB），两个节点路径相同 | 约 101 GB（含一个运行时从 NVMe 读取的 39 GB n-gram 嵌入表） | 约 45 GB（checkpoint 44 GB，含运行时从 NVMe 读取的 FP8 n-gram 嵌入表，+ 草稿模型 0.75 GB） |
| 软件 | DGX OS 7 / Ubuntu 24.04 aarch64，支持 CUDA 13 的 NVIDIA 驱动，Python 3.12 | 同左 | 同左；只在 Linux 下的 RTX Spark N1X 上测试过（驱动 620.73.04，CUDA 13.4），没有在 DGX OS 上跑过 |

两个模型都会占用 128 GB 中的大部分：每台机器同一时间只运行一个模型，GPU 上不要运行其他任务。引擎在启动时根据空闲内存确定
KV 缓存大小；服务期间请保持至少 8 GB `MemAvailable`（GB10 的内存与 CPU 共享，耗尽可能导致机器卡死）。Qwen 和 Qwen4 的启动脚本内置内存保护（`QWEN_MEMGUARD_GIB` / `QWEN4_MEMGUARD_GIB`，默认 8）。

推荐的主机设置（所有节点）：关闭主动内存规整（proactive compaction）和水位线提升（watermark boosting）。两者都会让
`kcompactd` 在内存碎片化的节点上成批扫描内存，在统一内存上导致 decode 一次变慢数秒（开着 watermark boosting 时，一台运行了
几天的节点即使关了主动规整，仍然每 6 秒扫描约 800 万页）：

```bash
printf 'vm.compaction_proactiveness = 0\nvm.watermark_boost_factor = 0\n' | sudo tee /etc/sysctl.d/90-spark-engine.conf
sudo sysctl --system
```

引擎自身的 pinned 主机缓冲也避开了内存规整：它们是用 `cudaHostRegister` 注册的匿名页，内存规整从不隔离这类页（而
`cudaHostAlloc` 的内存由共享内存支撑，会被隔离）。设 `GLM53_HOST_REGISTER=0` 可退回 `cudaHostAlloc`。

## 2. GLM 的网络配置

将每台 ConnectX-7 的 0 号端口连到另一台 Spark 的 0 号端口（如果有两根线缆，两个 QSFP 端口都连上）。为每个节点的两个接口配置点对点地址，例如：

| 接口 | 节点 A（rank 0，主节点） | 节点 B（rank 1，工作节点） |
| --- | --- | --- |
| `enp1s0f0np0`（RDMA 设备 `rocep1s0f0`） | 172.16.1.1/30 | 172.16.1.2/30 |
| `enP2p1s0f0np0`（RDMA 设备 `roceP2p1s0f0`） | 172.16.2.1/30 | 172.16.2.2/30 |

用 `ibv_devinfo -d rocep1s0f0`（`PORT_ACTIVE`，链路层为 Ethernet）和 `ping 172.16.1.2` 检查。在 DGX OS 上 RoCE v2 使用 GID 索引 3；
NCCL 和引擎自带的 RDMA all-reduce 会同时使用两个 RDMA 设备。

节点 A 通过 ssh 在节点 B 上启动 rank 1：为运行服务的用户配置从 A 到 B 的密钥登录（示例使用 `root@172.16.1.2`）。在**两个节点的相同路径下**安装发布包、Python 环境和模型；如果两个节点的引擎二进制不一致，启动脚本会拒绝启动。

### 三节点（GLM TP3）

GLM-5.3-Flash 也可以用同一个二进制、同一个检查点和同一个 profile 在三台 Spark 上运行（`GLM_WORLD=3` 或
`start.sh glm3`）：KDA 头按 22/21/21 切分，MLA 头按 32/16/16，每个路由专家的 16 个 Hadamard 块按 6/5/5 切分，prefill
为序列并行。三个节点需要 ConnectX-7 端口全互连（每对节点一根线缆，每个 function 各用一个 /30）；引擎只使用这些直连链路
（v0.3.11 起不建 NCCL 组，局域网只承载 ssh 与 HTTP 前端）。布局以及引擎如何配对链路见 [ds41.zh-CN.md](ds41.zh-CN.md) §2，
它使用同一个集群。在 `spark.env` 中设置 `SPARK_WORKERS` 和 `SPARK_MASTER_ADDRS`。

TP3 是用本项目自己的 GLM-5.3-Flash SPX1 检查点开发和验收的（V1.2 版本，未公开；V1.1 见 [fly9i/GLM-5.3-Flash-SPX1-V1.1](https://huggingface.co/fly9i/GLM-5.3-Flash-SPX1-V1.1)）：投机解码比 TP2 快 21%（在本项目的混合基准上
60.2 对 49.7 tok/s），prefill 快 4%（v0.3.10 的成对 prefill 调度再快 3.5% / 3.3%：8K 1,779 → 1,841、32K 1,694 → 1,754 tok/s，交替 A/B，输出逐位不变），对 FP8 参考的 KL 不变（0.01370 对 0.01364）。使用公开的 EXL3 检查点时，TP3 走相同的
代码路径，但**尚未实测**；对该检查点，TP2 仍是经过测试的配置。

## 3. 安装

在每个节点上执行：

```bash
sudo mkdir -p /opt/spark-engine && sudo chown $USER /opt/spark-engine && cd /opt/spark-engine
# download the archive from https://github.com/fly9i/spark-engine/releases, then
tar xzf spark-engine-<version>-linux-aarch64-cu130-sm121.tar.gz --strip-components=1

python3.12 -m venv .venv
.venv/bin/pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install jinja2 tokenizers numpy pillow av "huggingface_hub[cli]"
```

检查二进制能否找到所需的库：`source scripts/env.sh && ldd bin/spark-engine | grep "not found"` 应无任何输出。

## 4. 模型

```bash
PATH=/opt/spark-engine/.venv/bin:$PATH /opt/spark-engine/scripts/download-models.sh glm /models    # both nodes
PATH=/opt/spark-engine/.venv/bin:$PATH /opt/spark-engine/scripts/download-models.sh qwen /models
PATH=/opt/spark-engine/.venv/bin:$PATH /opt/spark-engine/scripts/download-models.sh qwen4 /models
```

脚本固定了引擎测试时使用的版本（revision）。GLM 的 DFlash2 草稿模型的许可证为 CC BY-NC-ND 4.0（仅限非商业用途）；
Qwen4 草稿模型的仓库没有声明许可证（见 [THIRD_PARTY.md](../THIRD_PARTY.md)）。

## 5. 设置

```bash
cp spark.env.example spark.env
```

编辑 `spark.env`（每个节点内容相同）：路径、各工作节点的 ssh 目标（`SPARK_WORKERS`）、各 rank 看到的 rank 0 地址
（`SPARK_MASTER_ADDRS`）和 NCCL 接口名。每项设置在文件内和 [configuration.zh-CN.md](configuration.zh-CN.md) 中都有说明。

## 6. 启动、使用、停止

```bash
engine-rs/serve/start.sh glm      # on node A; about a minute (loading 82 GB per node); GLM_WORLD nodes
engine-rs/serve/start.sh glm3     # GLM over three nodes
engine-rs/serve/start.sh ds41     # DeepSeek-V4.1-Flash over three nodes (ds41.md)
engine-rs/serve/start.sh qwen     # one node; about 50 s
engine-rs/serve/start.sh qwen4    # one node; about 25 s
engine-rs/serve/start.sh status   # glm | ds41 | qwen | qwen4 | none
engine-rs/serve/start.sh stop
```

`start.sh` 会先停止另一个模型，并等待其内存释放。服务在所有网络接口上监听 `SPARK_PORT`（默认 8888）：

```bash
curl http://<node-A>:8888/v1/models
curl http://<node-A>:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a haiku about the sea."}],
  "max_tokens": 300, "stream": false}'
```

思考：两个模型默认都会思考。可在单个请求中用 `"chat_template_kwargs": {"enable_thinking": false}` 关闭；
Qwen 还接受 `"reasoning_effort": "none" | "low" | "medium" | "high"`，Qwen4 接受 `"none" | "low" | "medium" | "high" |
"xhigh"`。图像：在消息内容中放入 `{"type": "image_url", "image_url": {"url": "https://... or data:image/png;base64,..."}}`；
视频：`"type": "video_url"`（Qwen4 只处理文本，不支持）。

日志：`/tmp/spark-glm-rank0.log`、`/tmp/spark-glm-rank<r>.log`（在各工作节点上）、`/tmp/spark-glm-front.log`、
`/tmp/spark-qwen-engine.log`、`/tmp/spark-qwen-front.log`、`/tmp/spark-qwen4-engine.log`、`/tmp/spark-qwen4-front.log`。
Prometheus 指标：`GET /metrics`。

## 7. 故障排查

| 现象 | 原因 / 解决方法 |
| --- | --- |
| `engine binary differs on rank N` | 在每个节点上安装同一个发布版本（相同的 `SPARK_BIN` 路径）。 |
| `no address of rank 0 for rank N` / `no node for rank N` | `spark.env` 中 `SPARK_MASTER_ADDRS` / `SPARK_WORKERS` 列出的节点少于 world size。 |
| TP3 下 rank 0 一直等待 | 检查 `SPARK_MASTER_ADDRS`（各 rank 经自己直连链路看到的 rank 0 地址），以及每对节点是否共享一个 RoCE 子网。 |
| `QP ... transition to RTR failed` | 旧版本把 RDMA path MTU 写死为 4096；v0.3.11 起按端口 active MTU 协商。直连口设 MTU 9000 可获得完整速度（`ibv_devinfo` 的 `active_mtu` 为 4096）。 |
| `rank 0 exited` 并伴有 NCCL 错误 | 检查互连网络地址、`NCCL_SOCKET_IFNAME`、`NCCL_IB_HCA`、`ibv_devinfo` 端口状态，以及 rank 1 是否已启动（节点 B 上的 `/tmp/spark-glm-rank1.log`）。 |
| 启动时内存不足 | 有其他进程占用 GPU 内存，或另一个模型仍在释放内存：执行 `start.sh stop`，等待后再启动。调低 `GLM_KV_TOKENS`（或 `QWEN_KV_TOKENS`、`QWEN4_KV_TOKENS`）以缩小 KV 池。 |
| 找不到 `libexllamav3_ext.so` / `libtorch_cuda.so` | 在 `SPARK_PYTHON` 指向装有 torch 2.13 cu130 的环境时 source `scripts/env.sh`。 |
| 前端返回 503 | 引擎仍在加载；等待引擎日志中出现 `ready`。 |
| 图像/视频请求失败 | Python 环境中缺少 `pillow` / `av`，或视觉功能已关闭（`QWEN_VISION=0`、`GLM53_VISION=0`）。 |
