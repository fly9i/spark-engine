# Deployment

This page covers GLM-5.3-Flash (two or three nodes), Qwen3.8-Flash-Next and Qwen4-35B-A3B (one node each). DeepSeek-V4.1-Flash on three
nodes has its own recipe, [ds41.md](ds41.md), which builds on sections 1, 3 and 5 here.

## 1. Hardware and system

| | GLM-5.3-Flash | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
| --- | --- | --- | --- |
| Machines | 2× DGX Spark (GB10), each 128 GB unified memory; or 3× (TP3) | 1× DGX Spark | 1× GB10-class machine (DGX Spark or RTX Spark N1X) |
| Interconnect | the two ConnectX-7 QSFP ports cabled directly between the Sparks (2 × 200 Gb/s RoCE) | — | — |
| Disk | ~170 GB per node (checkpoint 164 GB + drafter 2.2 GB), same path on both nodes | ~101 GB (includes a 39 GB n-gram embedding table read from NVMe at run time) | ~45 GB (checkpoint 44 GB, including the FP8 n-gram embedding table read from NVMe at run time, + drafter 0.75 GB) |
| Software | DGX OS 7 / Ubuntu 24.04 aarch64, NVIDIA driver with CUDA 13 support, Python 3.12 | same | same; tested only on an RTX Spark N1X under Linux (driver 620.73.04, CUDA 13.4), not on DGX OS |

Both models use most of the 128 GB: run one model at a time per machine, and nothing else on the GPU. The engine sizes its
KV cache from free memory at start-up; keep at least 8 GB `MemAvailable` while serving (GB10 memory is shared with the
CPU, and exhausting it can hang the machine). The Qwen and Qwen4 launchers include a memory guard (`QWEN_MEMGUARD_GIB` / `QWEN4_MEMGUARD_GIB`, default 8).

Recommended host settings (all nodes): disable proactive compaction and watermark boosting. Both make `kcompactd`
scan memory in bursts on a fragmented node; on unified memory that stalls decoding for seconds at a time (with
watermark boosting on, a node that had been up for days scanned ~8 M pages every 6 s even with proactive compaction
off):

```bash
printf 'vm.compaction_proactiveness = 0\nvm.watermark_boost_factor = 0\n' | sudo tee /etc/sysctl.d/90-spark-engine.conf
sudo sysctl --system
```

The engine itself keeps its pinned host buffers out of compaction's way: they are anonymous pages registered with
`cudaHostRegister`, which compaction never isolates (`cudaHostAlloc` memory is shared-memory backed and is). Set
`GLM53_HOST_REGISTER=0` to go back to `cudaHostAlloc`.

## 2. Networking for GLM

Connect port 0 of each ConnectX-7 to the other Spark's port 0 (both QSFP ports if you have two cables). Give the two
interfaces of each node a point-to-point address, for example:

| Interface | Node A (rank 0, head) | Node B (rank 1, worker) |
| --- | --- | --- |
| `enp1s0f0np0` (RDMA device `rocep1s0f0`) | 172.16.1.1/30 | 172.16.1.2/30 |
| `enP2p1s0f0np0` (RDMA device `roceP2p1s0f0`) | 172.16.2.1/30 | 172.16.2.2/30 |

Check with `ibv_devinfo -d rocep1s0f0` (`PORT_ACTIVE`, link layer Ethernet) and `ping 172.16.1.2`. RoCE v2 uses GID index 3
on DGX OS; NCCL and the engine's RDMA all-reduce use both RDMA devices.

Node A starts rank 1 on node B over ssh: set up key-based login from A to B for the user that runs the server (the
example uses `root@172.16.1.2`). Install the release, the Python environment and the models **at the same paths on both
nodes**; the launcher refuses to start if the two engine binaries differ.

### Three nodes (GLM TP3)

GLM-5.3-Flash also runs over three Sparks with the same binary, checkpoint and profile (`GLM_WORLD=3` or
`start.sh glm3`): KDA heads split 22/21/21, MLA heads 32/16/16, each routed expert 6/5/5 of its 16 Hadamard blocks, and
prefill is sequence-parallel. The three nodes need a full mesh of the ConnectX-7 ports (one cable per pair, each
function on its own /30); the engine itself uses only those links (since v0.3.11 no NCCL group, so the LAN carries just
ssh and the HTTP front end). The layout and how the engine pairs links is in [ds41.md](ds41.md) §2, which uses the same
cluster. Set `SPARK_WORKERS` and `SPARK_MASTER_ADDRS` in `spark.env`.

TP3 was developed and accepted with the project's own SPX1 checkpoint of GLM-5.3-Flash (revision V1.2, not published;
V1.1 is [fly9i/GLM-5.3-Flash-SPX1-V1.1](https://huggingface.co/fly9i/GLM-5.3-Flash-SPX1-V1.1)): spec decode
+21% over TP2 (60.2 vs 49.7 tok/s on the project's mixed benchmark), prefill +4% (v0.3.10's paired prefill schedule adds +3.5% / +3.3%: 8K 1,779 → 1,841, 32K 1,694 → 1,754 tok/s,
alternated A/B, outputs bitwise unchanged), KL vs. the FP8 reference unchanged
(0.01370 vs 0.01364). With the public EXL3 checkpoint TP3 uses the same code paths but has **not been measured**; TP2
remains the tested configuration for it.

## 3. Install

On every node:

```bash
sudo mkdir -p /opt/spark-engine && sudo chown $USER /opt/spark-engine && cd /opt/spark-engine
# download the archive from https://github.com/fly9i/spark-engine/releases, then
tar xzf spark-engine-<version>-linux-aarch64-cu130-sm121.tar.gz --strip-components=1

python3.12 -m venv .venv
.venv/bin/pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install jinja2 tokenizers numpy pillow av "huggingface_hub[cli]"
```

Check that the binary resolves its libraries: `source scripts/env.sh && ldd bin/spark-engine | grep "not found"` prints
nothing.

## 4. Models

```bash
PATH=/opt/spark-engine/.venv/bin:$PATH /opt/spark-engine/scripts/download-models.sh glm /models    # both nodes
PATH=/opt/spark-engine/.venv/bin:$PATH /opt/spark-engine/scripts/download-models.sh qwen /models
PATH=/opt/spark-engine/.venv/bin:$PATH /opt/spark-engine/scripts/download-models.sh qwen4 /models
```

The script pins the revisions the engine was tested with. GLM's DFlash2 drafter is licensed CC BY-NC-ND 4.0
(non-commercial use only). The Qwen4 drafter's repository states no license (see [THIRD_PARTY.md](../THIRD_PARTY.md)).

## 5. Settings

```bash
cp spark.env.example spark.env
```

Edit `spark.env` (same content on every node): paths, the workers' ssh targets (`SPARK_WORKERS`), the address of rank 0
as each rank sees it (`SPARK_MASTER_ADDRS`) and the NCCL interface names.
Every setting is explained in the file and in [configuration.md](configuration.md).

## 6. Start, use, stop

```bash
engine-rs/serve/start.sh glm      # on node A; about a minute (loading 82 GB per node); GLM_WORLD nodes
engine-rs/serve/start.sh glm3     # GLM over three nodes
engine-rs/serve/start.sh ds41     # DeepSeek-V4.1-Flash over three nodes (ds41.md)
engine-rs/serve/start.sh qwen     # one node; about 50 s
engine-rs/serve/start.sh qwen4    # one node; about 25 s
engine-rs/serve/start.sh status   # glm | ds41 | qwen | qwen4 | none
engine-rs/serve/start.sh stop
```

`start.sh` stops the other model first and waits for its memory to come back. The server listens on `SPARK_PORT`
(default 8888) on all interfaces:

```bash
curl http://<node-A>:8888/v1/models
curl http://<node-A>:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a haiku about the sea."}],
  "max_tokens": 300, "stream": false}'
```

Thinking: both models think by default. Turn it off per request with `"chat_template_kwargs": {"enable_thinking": false}`;
Qwen also accepts `"reasoning_effort": "none" | "low" | "medium" | "high"`, Qwen4 `"none" | "low" | "medium" | "high" |
"xhigh"`. Images: put `{"type": "image_url", "image_url": {"url": "https://... or data:image/png;base64,..."}}` in the
message content; videos: `"type": "video_url"` (not Qwen4, which serves text only).

Logs: `/tmp/spark-glm-rank0.log`, `/tmp/spark-glm-rank<r>.log` (on the worker nodes), `/tmp/spark-glm-front.log`,
`/tmp/spark-qwen-engine.log`, `/tmp/spark-qwen-front.log`, `/tmp/spark-qwen4-engine.log`, `/tmp/spark-qwen4-front.log`.
Prometheus metrics: `GET /metrics`.

## 7. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `engine binary differs on rank N` | Install the same release on every node (same `SPARK_BIN` path). |
| `no address of rank 0 for rank N` / `no node for rank N` | `SPARK_MASTER_ADDRS` / `SPARK_WORKERS` in `spark.env` list fewer nodes than the world size. |
| rank 0 waits forever under TP3 | Check `SPARK_MASTER_ADDRS` (rank 0's address as seen from each rank over its direct link) and that every node pair shares a RoCE subnet. |
| `QP ... transition to RTR failed` | Older releases fixed the RDMA path MTU at 4096; since v0.3.11 it follows the ports' active MTU. Use MTU 9000 on the direct links for full speed (`ibv_devinfo` `active_mtu` 4096). |
| `rank 0 exited` with NCCL errors | Check the fabric addresses, `NCCL_SOCKET_IFNAME`, `NCCL_IB_HCA`, `ibv_devinfo` port state, and that rank 1 started (`/tmp/spark-glm-rank1.log` on node B). |
| Out of memory at start | Another process holds GPU memory, or the other model is still releasing memory: `start.sh stop`, wait, start again. Lower `GLM_KV_TOKENS` (or `QWEN_KV_TOKENS`, `QWEN4_KV_TOKENS`) to shrink the KV pool. |
| `libexllamav3_ext.so` / `libtorch_cuda.so` not found | Source `scripts/env.sh` with `SPARK_PYTHON` pointing at the environment that has torch 2.13 cu130. |
| Front end returns 503 | The engine is still loading; wait for `ready` in the engine log. |
| Image/video requests fail | `pillow` / `av` missing in the Python environment, or vision disabled (`QWEN_VISION=0`, `GLM53_VISION=0`). |
