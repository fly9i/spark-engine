# Qwen4-35B-A3B on one DGX Spark

[中文](qwen4.zh-CN.md)

spark-engine serves **Qwen4-35B-A3B** (`qwen4_moe`: 40 layers of gated DeltaNet + QSA sparse attention, a 256-expert
top-8 MoE with a shared expert, 4-stream hyper-connections, per-layer n-gram embeddings, an MTP head and a vision
tower) on **one DGX Spark** through the same binary and OpenAI-compatible API as the other models. It runs either

- the **official FP8 checkpoint** [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) as
  published (FP8 128×128 block-scaled routed experts and n-gram tables, BF16 everything else) — **the default**; or
- one of two **recommended quantized recipes** (lossy, faster, less memory): **`E6AH-X6`** (6-bit trunk + 6-bit routed
  experts) or **`E4AH-X6`** (4-bit trunk + 6-bit routed experts), assembled from the official checkpoint plus overlay
  files published on Hugging Face (section 4).

All numbers on this page were measured on one DGX Spark (GB10) with the same engine build, the official FP8
directory as the baseline.

## 1. Requirements

- One DGX Spark (GB10, 128 GB unified memory), DGX OS / Ubuntu 24.04, the release of
  [Quick start](../README.md#quick-start-release-binary) (v0.3.17 or later) or a source build.
- Memory: with the default 1M-token KV pool and vision on, the engine holds **84.2 GiB** with the official checkpoint
  (**74.4 / 73.9 GiB** with `E6AH-X6` / `E4AH-X6`). With `QWEN4_PLE_NVME=1`, the 20.48 GB FP8 n-gram table stays on
  NVMe (`O_DIRECT` on-demand reads), saving **19.1 GiB** (about **65.1 GiB** official, **55.3 GiB** `E6AH-X6`).
  `start-qwen4.sh` refuses to start when `MemAvailable` is below `QWEN4_MIN_AVAIL_GIB` (default 70; 50 when
  `QWEN4_PLE_NVME=1`). Stop any other model first (`start.sh qwen4` does that).
- Disk: the official checkpoint is about 57 GB; a recipe adds 1.6 GiB (6-bit trunk) or 1.1 GiB (4-bit trunk) plus
  24.3 GB of 6-bit experts. Hard links keep the assembled directory free (same file system).
- The front end's Python environment needs **`tiktoken`** in addition to the packages of the quick start:
  `.venv/bin/pip install tiktoken`.

## 2. Download

```bash
scripts/download-models.sh qwen4 /models          # Qwen/Qwen4-35B-A3B-FP8 -> /models/Qwen4-35B-A3B-FP8
```

Download **every file** of the official repository. The front end tokenizes and encodes chats with the checkpoint's
own `encoding_qwen4.py`, `tokenization_qwen4.py`, `tiktoken.model` and `tokenizer_config.json`; they are third-party
files (Apache-2.0, part of the model repository) and are loaded from the model directory at run time, not shipped
with spark-engine. `start-qwen4.sh` checks that they are there.

The draft head's sub-vocabulary (`draft_vocab_65536.json`, token ids counted on Qwen4 output) ships with the release
in `assets/qwen4/`.

## 3. Start, use, stop

In `spark.env`:

```bash
QWEN4_MODEL=/models/Qwen4-35B-A3B-FP8      # or an assembled recipe directory, e.g. /models/Qwen4-35B-A3B-FP8-E6AH-X6
```

```bash
engine-rs/serve/start.sh qwen4             # stops whatever runs, then start-qwen4.sh
curl http://localhost:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"Hello!"}],"reasoning_effort":"low"}'
engine-rs/serve/stop-qwen4.sh              # or: start.sh stop
```

Files: socket `/tmp/spark-qwen4.sock`, logs `/tmp/spark-qwen4-engine.log` / `/tmp/spark-qwen4-front.log`, memory
guard log `/tmp/spark-qwen4-memguard.log`, request log `/tmp/qwen4-requests.jsonl` (`QWEN_REQLOG=` empty turns it off).

**Start-up check.** Before it listens, the front end prints the effective configuration (lines starting with
`[qwen4]`, also shown by `start-qwen4.sh`): engine binary and sha256, the engine's `QWEN_*` environment, model type and
weight formats (trunk, routed experts), n-gram tables, KV precision, decode graphs, speculation (MTP and draft head),
tokenizer files and their sha256, a token-by-token check of the README example, and the sampling defaults. It exits —
so the start fails instead of silently degrading — when the model is not `qwen4_moe`, the routed experts are not in the
expected format (`QWEN4_EXPECT_EXPERTS`; `Exl3` for recipe directories, whose `config.json` carries `spark_experts`,
else `Fp8`), the KV cache is not f16 (`QWEN4_EXPECT_KV`), speculation does not match `QWEN4_SPEC`, or the engine's and
front end's vision settings differ. During serving, a draft acceptance below `QWEN4_MIN_ACCEPT` (default 0.3 per round,
checked every 200 rounds) is logged as a warning.

Start-up time to `/health`: official directory 9.7 s cold (page cache dropped) / 8.5 s warm (7.5 / 6.1 s with
`QWEN4_PLE_NVME=1`, about 2.3 s faster); recipe directories 10.9 / 9.5 s (8.6 / 7.3 s with `QWEN4_PLE_NVME=1`). The
front end loads while the engine does (`QWEN_FRONT_EARLY=1`, default for Qwen4) and listens once the engine is ready.

### API behavior

| Item | Behavior |
| --- | --- |
| Model name | `Qwen4-35B-A3B` (`QWEN4_MODEL_NAME`); may be omitted |
| Prompt encoding | Always the official `encoding_qwen4.py` (not the Jinja template in `tokenizer-compat/`, which tokenizes some inputs differently). Only protocol separators are control tokens: strings such as `<\|im_end\|>`, `<think>` or `<tool_call>` inside message content, reasoning, tool arguments or results are encoded as plain text. |
| Thinking | Effort `xhigh` / `high` (default) / `low` / `off`. Mapping: `reasoning_effort` (or `chat_template_kwargs.reasoning_effort`, `reasoning.effort`) `none`/`off` → off, `minimal`/`low` → low, `medium`/`high` → high, `xhigh`/`max`/`ultra` → xhigh; integers 0–100 (0 off, ≤ 50 low, ≤ 75 high, else xhigh). Switches: `chat_template_kwargs.enable_thinking` (or `thinking`), top-level `enable_thinking`, Anthropic-style `thinking: {"type": "disabled" \| "enabled"}`; a switch wins over an effort. Reasoning is returned in `message.reasoning_content` (also `reasoning`). |
| History | Earlier reasoning is kept by default (official `preserve_thinking=true`), so echoing `reasoning_content` back keeps the prefix reusable; `chat_template_kwargs.preserve_thinking: false` keeps only the reasoning after the last user message. |
| Sampling | Missing parameters get the official recommendations: thinking T 1.0 / top_p 0.95 / top_k 20; non-thinking T 0.7 / top_p 0.8 / top_k 20 / presence_penalty 1.5 (`QWEN4_OFFICIAL_SAMPLING=0` turns this off). The engine applies penalty → T → top_k → top_p → min_p (vLLM semantics); `temperature: 0` is greedy; outputs for a given `seed` are the same with and without speculation. |
| Length | Without `max_tokens`: 64K tokens when thinking (`QWEN4_DEFAULT_MAX_TOKENS_THINKING`), 8K otherwise, capped by the remaining context. Context up to the KV pool (default 1M tokens, `QWEN_KV_TOKENS`). |
| Tools | OpenAI `tools` / `tool_calls` / role `tool`. Output is parsed as qwen3_coder XML only after the `<tool_call>` control token; arguments are typed by the tool schema. `tool_choice: none` hides the tools; `required` / a named function are treated as `auto`. |
| Images / video | OpenAI `image_url` (`detail: low` caps at 1024 tokens), `input_image`, `video_url`, HF-style `{"type": "image" \| "video", ...}`, Anthropic `source` (base64); video also as a frame list with `fps`. Sources: data URLs, base64, http(s) (loopback / link-local addresses refused, redirects checked hop by hop; `--allowed-media-domains`, `--media-deny-private`), local paths only under `--allowed-local-media-path` (off by default). Geometry follows the official processors: images 64–16,384 tokens, video 2 fps, 4–768 frames, ≤ 12,288 tokens (adjustable with `mm_processor_kwargs`). Repeated media reuse the prefix cache. |
| Stop | `<\|im_end\|>` / `<\|endoftext\|>`; `stop` strings match in the answer text only; `stop_token_ids` supported. |

## 4. Recommended recipes: `E6AH-X6` and `E4AH-X6`

Both recipes = official `Qwen/Qwen4-35B-A3B-FP8` + an EXL3 trunk overlay + the 6-bit EXL3 routed experts `X6/`. Both
are lossy (precision class L3) and optional: **the official FP8 directory remains the default**, and whether to use
a recipe is your choice given the costs listed below.

| Recipe | Trunk | Routed experts | Where |
| --- | --- | --- | --- |
| **`E6AH-X6`** | 6-bit EXL3 (`E6AH/`: GDN qkv/z/out, QSA q/k/v/o/indexer, shared expert, lm_head, HC down/up at all 81 sites = 423 linears, 1.59 GiB) | 6-bit EXL3 (`X6/`) | [`fly9i/Qwen4-35B-A3B-FP8-EXL3-6bit-trunk`](https://huggingface.co/fly9i/Qwen4-35B-A3B-FP8-EXL3-6bit-trunk): `E6AH/`, `X6/`, `E6AH-X6/`, `assemble_recipe.py` |
| **`E4AH-X6`** | 4-bit EXL3 (`E4AH/`: the same 423 linears at K=4, 1.06 GiB) | 6-bit EXL3 (`X6/`) | [`fly9i/Qwen4-35B-A3B-FP8-EXL3-4bit-trunk`](https://huggingface.co/fly9i/Qwen4-35B-A3B-FP8-EXL3-4bit-trunk): `E4AH/`, `E4AH-X6/`, `assemble_recipe.py`; `X6/` from the 6-bit repository |

Common to both: the trunk overlay is quantized from the original BF16 weights (Hessian-calibrated, exllamav3
`quantize_exl3`); router, PLE projections, HC inject rows, small tensors and the MTP layer stay BF16. `X6/` holds all
routed experts (40 layers × 256 experts × gate/up/down = 30,720 linears, 24.3 GB, one file per layer), EXL3 K=6 with
the mul1 codebook, quantized **from the original BF16 weights**, not from the FP8 ones. The MTP layer keeps its FP8
experts. The engine recognizes the formats per tensor: a `<name>.trellis` tensor shadows the BF16 or FP8 tensor of the
same name, which is then not loaded (expert weights resident: 24.3 GB instead of 32.2 GB).

### Assembling

1. Download `Qwen/Qwen4-35B-A3B-FP8` (all files) and the recipe's parts. With the helper script:

   ```bash
   scripts/download-models.sh qwen4 /models            # official FP8 checkpoint
   scripts/download-models.sh qwen4-e6ah-x6 /models    # E6AH/, X6/, E6AH-X6/  -> /models/qwen4-overlays/6bit
   scripts/download-models.sh qwen4-e4ah-x6 /models    # E4AH/, E4AH-X6/ (+ X6/ from the 6-bit repository)
   ```

2. Assemble (hard links; `--copy` copies):

   ```bash
   python3 scripts/qwen4_assemble_recipe.py /models/Qwen4-35B-A3B-FP8 \
     /models/qwen4-overlays/6bit/E6AH /models/qwen4-overlays/6bit/X6 /models/qwen4-overlays/6bit/E6AH-X6 \
     /models/Qwen4-35B-A3B-FP8-E6AH-X6
   # E4AH-X6: .../4bit/E4AH  .../6bit/X6  .../4bit/E4AH-X6  /models/Qwen4-35B-A3B-FP8-E4AH-X6
   ```

   It links every official file, adds the trunk overlay, renames `X6/part-Lxx.safetensors` to
   `model-x6-Lxx.safetensors`, replaces `config.json` / `model.safetensors.index.json` with the recipe's, and checks
   every indexed tensor. (`scripts/qwen4_assemble_recipe.py` is the same script as `assemble_recipe.py` in the Hugging
   Face repositories.) `scripts/qwen4_build_x6.py SRC X6_DIR OUT` builds the same directory from a directory that
   already has a trunk overlay (or from the official one, giving official trunk + 6-bit experts).

3. Set `QWEN4_MODEL` to the new directory and start as in section 3. The start-up check then reports
   `routed experts: Exl3 …` and expects it.

### Measurements

Same binary, one DGX Spark, official FP8 directory as the baseline.

> **2026-12-07 official MTP update (`Qwen/Qwen4-35B-A3B-FP8` rev `96ea0a85`, shards 31–33)**: Qwen updated only the MTP speculative layers (main weights, `config.json`, and `model.safetensors.index.json` are unchanged). Because `E6AH-X6` and `E4AH-X6` keep MTP in the official FP8 shards, updating those three shards immediately accelerates all recipes with no re-quantization needed (1207 MTP measured with `decode_bench.py`, 256 tokens, T = 1.0 sampled + T = 0.0 greedy prose; earlier 12-04 numbers retained below for reference).

**`E6AH-X6`** (6-bit trunk + 6-bit routed experts):

| | official FP8 | `E6AH-X6` |
|---|---:|---:|
| Decode step, no speculation, 1 row / 4 rows | 27.8 / 35.9 ms | 18.0 / 24.2 ms (−35% / −33%) |
| Served tok/s, 1 stream (1207 MTP): prose / structured / code / greedy | **60.3 / 98.6 / 85.7 / 69.2** | **95.7 / 134.3 / 119.1 / 96.9** (+36–59%) |
| Served tok/s, 4 streams (1207 MTP): prose / structured / code / greedy | **129.4 / 190.4 / 163.3 / 142.7** | **176.5 / 248.9 / 197.3 / 193.1** (+21–36%) |
| Served tok/s, 1 stream (earlier 12-04 MTP) | 54.8 / 68.4 / 61.3 / 58.9 | 78.8 / 97.4 / 87.4 / 86.1 (+42–46%) |
| Served tok/s, 4 streams (earlier 12-04 MTP) | 124.8 / 181.0 / 128.8 / 127.4 | 168.0 / 242.0 / 170.8 / 180.0 (+33–41%) |
| Prefill tok/s at 4K / 16K / 64K | 2723 / 2790 / 2659 | 2964 / 2873 / 2750 |
| Resident memory (1M-token KV pool, vision on) | 84.2 GiB | 74.4 GiB |
| Cold / warm start to ready | 9.8 / 8.5 s | 11.0 / 9.5 s |
| Perplexity, wikitext-2 test (original BF16: 6.5667) | 6.5655 | 6.5702 (+0.05% vs BF16, +0.07% vs FP8) |
| Perplexity, Chinese Wikipedia sample (original BF16: 12.9297) | 12.968 | 12.986 (+0.43% vs BF16, +0.14% vs FP8) |
| Held-out KL vs original BF16 / exp(KL)−1 | 0.0277 / 2.8% | 0.0249 / 2.5% |
| Top-1 agreement vs BF16 / vs FP8 | 95.46% / 98.58% | 95.63% / 95.04% |
| Held-out KL vs official FP8 | 0.0045 (numeric floor) | 0.0310 |

**`E4AH-X6`** (4-bit trunk + 6-bit routed experts):

| | official FP8 | `E4AH-X6` |
|---|---:|---:|
| Decode step, no speculation, 1 row / 4 rows | 27.8 / 35.9 ms | 15.1 / 21.3 ms (−46% / −41%) |
| Served tok/s, 1 stream (1207 MTP): prose / structured / code / greedy | **60.3 / 98.6 / 85.7 / 69.2** | **103.9 / 152.0 / 127.6 / 109.5** (+49–72%) |
| Served tok/s, 4 streams (1207 MTP): prose / structured / code / greedy | **129.4 / 190.4 / 163.3 / 142.7** | **187.4 / 266.4 / 224.5 / 196.5** (+37–45%) |
| Served tok/s, 1 stream (earlier 12-04 MTP) | 54.8 / 68.4 / 61.3 / 58.9 | 91.3 / 106.8 / 97.6 / 99.1 (+56–68%) |
| Served tok/s, 4 streams (earlier 12-04 MTP) | 124.8 / 181.0 / 128.8 / 127.4 | 178.1 / 256.9 / 183.1 / 186.8 (+42–47%) |
| Prefill tok/s at 4K / 16K / 64K | 2723 / 2790 / 2659 | 2994 / 3050 / 2892 |
| Resident memory (1M-token KV pool, vision on) | 84.2 GiB | 73.9 GiB |
| Cold / warm start to ready | 9.8 / 8.5 s | 11.0 / 9.5 s |
| Perplexity, wikitext-2 test (original BF16: 6.5667) | 6.5655 | 6.6077 (+0.62% vs BF16, +0.64% vs FP8) |
| Perplexity, Chinese Wikipedia sample (original BF16: 12.9297) | 12.968 | 13.077 (+1.14% vs BF16, +0.84% vs FP8) |
| Held-out KL vs original BF16 / exp(KL)−1 | 0.0277 / 2.8% | 0.0526 / 5.4% |
| Top-1 agreement vs BF16 / vs FP8 | 95.46% / 98.58% | 93.27% / 93.05% |
| Held-out KL vs official FP8 | 0.0045 (numeric floor) | 0.0562 |

**Task accuracy**, greedy, paired with the official FP8 run (same binary):

| Task | official FP8 | `E6AH-X6` | `E4AH-X6` |
|---|---:|---:|---:|
| CMMLU (11,582) | 82.19 | 82.68 | 82.76 |
| GSM8K, thinking off (1,319) | 97.04 | 95.98 | 96.29 |
| GSM8K, thinking on (first 300) | 97.67 | 98.00 | 98.33 |
| HumanEval, thinking off / on | 94.51 / 95.12 | 93.29 / 95.73 | 91.46 / 96.34 |
| MBPP (500) | 79.80 | 78.20 | 77.80 |
| Tool calling (189, in-house) | 100 | 99.47 | 99.47 |
| Needle 64K/128K, 4 keys and 64 keys (40 each) | 40/40, 40/40 | 40/40, 40/40 | 40/40, 40/40 |
| Pooled difference without CMMLU (2,636 items), 95% CI | — | −0.87 pp [−1.50, −0.25] | −0.83 pp [−1.55, −0.11] |
| Pooled difference with CMMLU (14,218 items), 95% CI | — | +0.24 pp [−0.10, +0.57] | +0.31 pp [−0.04, +0.66] |

**What the recipes cost.** Generation tasks with thinking off (GSM8K, code) lose about 0.85 pp pooled, which is
statistically significant (`E6AH-X6`: −0.87 pp, GSM8K thinking off alone −1.06 pp [−1.76, −0.37]; `E4AH-X6`:
−0.83 pp, HumanEval thinking off alone −3.05 pp [−5.68, −0.42]); CMMLU gains about 0.5 pp (also significant); with
thinking on the differences are within about ±1 pp. The trunk-only overlays with the official FP8 experts measured
−0.19 pp (`E6AH`) and −0.34 pp (`E4AH`) on the same generation tasks, so most of this loss comes with the 6-bit
experts, even though they lower the KL to the BF16 model. `E4AH-X6`'s KL to the original BF16 model is about twice that
of the official FP8 checkpoint. Cold start is about 1 s slower than the official directory (cause not identified).
Harder tasks, long-form writing and contexts above 128K were not measured.

**How these were measured.**
- Decode step: one engine step without speculation (`qwen-step`), 1 or 4 rows, mean of two passes.
- Served tok/s: the running server, sampled at T 0.7 with thinking on (prose / structured / code prompts), and the
  prose prompt greedy; 1 or 4 concurrent requests; arms run in order and then in reverse, mean of the two passes.
- Prefill: the running server (1M-token KV pool), a new text per request, mean of 3. Memory: the engine process with
  the 1M-token KV pool and vision on. Start: to `/health`, cold = page cache dropped.
- Perplexity is measured on human-written text only (window 4096, stride 2048, every token scored once). The held-out
  KL set (54,566 scored rows, teacher forcing) is model-generated text and is reported as KL, not perplexity;
  exp(KL)−1 is the equivalent perplexity increase on text sampled from the BF16 model. BF16 numbers come from a
  reference implementation; the engine's FP8 perplexity agrees with the reference's FP8 within 0.05%.

### Prefill optimizations and optional L1 switches

Default-on L0 prefill optimizations (v2 2-blocks/SM XOR-swizzled FP8 MoE prefill GEMMs and vectorized combine,
multi-warp 2-vhead GDN recurrence, fused BF16 GDN `conv + prep`, producer-fused BF16 plane splits and zero-copy
`layer_attn` slices) keep logits and greedy tokens **bitwise identical** to the unoptimized path while raising served
prefill throughput across all three directories (4K / 16K / 64K, mean of 3 new texts):

| Directory | Before (tok/s) | Default L0 (tok/s) | Gain |
| --- | ---: | ---: | ---: |
| Official FP8 | 2550 / 2654 / 2586 | **2723 / 2790 / 2659** | +6.8% / +5.1% / +2.8% |
| `E6AH-X6` | 2815 / 2747 / 2612 | **2964 / 2873 / 2750** | +5.3% / +4.6% / +5.3% |
| `E4AH-X6` | 2837 / 2876 / 2740 | **2994 / 3050 / 2892** | +5.5% / +6.1% / +5.5% |

Two additional rounding-level (L1) prefill switches are **off by default**:

- **`QWEN4_FP8_MOE_NOTOT=1`** (official FP8): skips the 512-k `tot` slice reduction in the FP8 MoE up GEMM (only
  changes the FP32 reduction tree across k-blocks). Measured **+2.7%** faster at 12K engine prefill (4.130 → 4.023 s);
  direct held-out KL vs. default is **0.0017** (median 0.00000, top-1 agreement 99.26%).
- **`QWEN4_QSA_DB32=1`**: double-buffered `FT=32` QSA prefill attention (3 blocks/SM, overlaps V and next-K loads with
  MMA). On `E6AH-X6`, adds another **3–4 percentage points** at 16K / 64K (2873 → 2995 tok/s, +9.0% vs. baseline;
  2750 → 2831 tok/s, +8.4% vs. baseline); direct held-out KL vs. default is **0.0048**.

### Keeping the n-gram table on NVMe (`QWEN4_PLE_NVME=1`)

By default, Qwen4's 20.48 GB FP8 per-layer n-gram (PLE) table stays resident in unified memory. Setting
`QWEN4_PLE_NVME=1` (off by default) keeps the table on NVMe and reads only the rows needed per step via **`O_DIRECT`**
(`QWEN4_PLE_NVME_IO=direct`, with a persistent 32-thread pool for decode and 128-thread coalesced asynchronous
prefetch for prefill macro-chunks). Outputs remain **bitwise identical** (17/17 logits including 20K cross-chunk
prefetch + 64 greedy tokens).

- **Memory**: saves **19.1 GiB** resident (official FP8: 86,268 → 66,736 MiB GPU allocated, `MemAvailable` +19.5 GiB;
  `E6AH-X6`: 76,199 → 56,667 MiB) with **zero OS page-cache growth** (`O_DIRECT` bypasses the page cache; `mmap`
  grew `Cached` by ~2 GiB in one prefill sweep). `start-qwen4.sh` lowers the default `QWEN4_MIN_AVAIL_GIB` from 70 to
  50.
- **Start-up**: about **2.3 s faster** cold and warm (official FP8: 9.73 → 7.48 s cold, 8.45 → 6.08 s warm;
  `E6AH-X6`: 10.93 → 8.62 s cold, 9.48 → 7.31 s warm).
- **Prefill**: no regression; cold and warm TTFT match the resident path (official FP8 4K/16K/64K: 2697 / 2810 / 2816
  tok/s cold, 2691 / 2804 / 2791 tok/s warm).
- **Decode**: **1.4–3.1% slower** on official FP8 (prose C1 −1.8%, C4 −1.4%; structured C4 −3.1%; code C4 −1.4%) and
  **3.7–5.8% slower** on `E6AH-X6` (prose C1 −3.8%, C4 −3.7%; structured C4 −4.3%; code C4 −5.8%).
- **Stability**: 10-minute mixed soak (602.3 s, 158 requests, 13,225 decode chunks, 0 errors): decode step latency
  **P50 34.5 ms / P99 44.8 ms** (max 53.5 ms) with no disk-read spikes; `Cached` moved by only +4 MiB across 6.6M
  gathered rows. Coexists with `QWEN_PCACHE=1` and vision.

## 5. Switches

Set them in `spark.env` (exported to the engine and the front end). Precision classes as in
[qwen-switches.md](qwen-switches.md): L0 bitwise identical, L1 rounding-level, L2 draft side only, L3 lossy.

| Variable | Default | Meaning | Class |
| --- | --- | --- | --- |
| `QWEN4_MODEL` | none | Model directory: the official FP8 checkpoint or an assembled recipe. | — |
| `QWEN4_ASSETS` | `$SPARK_HOME/assets/qwen4` | Directory with `draft_vocab_65536.json` (passed to the engine as `QWEN_ASSETS`). | — |
| `QWEN4_MODEL_NAME` | `Qwen4-35B-A3B` | Served model name. | — |
| `QWEN4_SPEC` | `1` | `1`: MTP speculative decoding (`QWEN_MTP=1`); `0`: plain batched decode. Outputs are the same either way (per seed). | L0 |
| `QWEN4_MIN_AVAIL_GIB` | `70` (`50` when `QWEN4_PLE_NVME=1`) | Do not start below this `MemAvailable`. | — |
| `QWEN4_PLE_NVME` | `0` | `1`: keep the 20.48 GB FP8 PLE n-gram table on NVMe (`O_DIRECT` on-demand reads, async macro-chunk prefetch). Saves 19.1 GiB, −2.3 s start, no prefill loss, −1.4–3.1% (official) / −3.7–5.8% (`E6AH-X6`) decode. | L0 |
| `QWEN4_PLE_NVME_IO` | `direct` | I/O mode when `QWEN4_PLE_NVME=1`: `direct` (`O_DIRECT`, zero page-cache growth; default), or diagnostic `mmap` / `mmap_dontneed`. Tuning: `QWEN4_PLE_NVME_THREADS` (decode pool, default 32), `QWEN4_PLE_NVME_PF_THREADS` (prefill pool, default 128). | L0 |
| `QWEN4_FP8_MOE_NOTOT` | `0` | `1`: FP8 MoE prefill up GEMM without 512-k `tot` slice reduction (+2.7% 12K prefill; direct KL vs. default 0.0017). | L1 |
| `QWEN4_QSA_DB32` | `0` | `1`: double-buffered `FT=32` QSA prefill attention (+3–4 pp on `E6AH-X6` 16K/64K prefill; direct KL vs. default 0.0048). | L1 |
| `QWEN4_FP8_MOE_V1` / `QWEN4_GDN_ROWS_V1` / `QWEN4_GDN_CONV_PREP` / `QWEN4_PF_FUSE_SPLIT` | `0` / `0` / `1` / `1` | Individual rollback switches for the default-on L0 prefill optimizations (set `1` / `1` / `0` / `0` to revert to the previous kernels). | L0 |
| `QWEN_VISION` | `1` | Official BF16 vision tower (+0.84 GiB resident) and image / video requests; `0` = text only (media requests get 400). Text outputs are the same either way. | — |
| `QWEN_KV` | `f16` | KV cache precision for Qwen4: `f16` (same bytes as bf16, 8× finer rounding, prefill attention 3% faster), `bf16`, `f32` (most accurate, twice the memory). The KV precision matters most for image prompts. | L1 |
| `QWEN_KV_TOKENS` | `1048576` | KV pool in tokens (about 21 GB at f16); the front end's maximum length follows it. | — |
| `QWEN_DRAFT_TEMP` | `0.7` for Qwen4 (`1.0` for Qwen3.8) | Coupled drafting samples drafts at this × T. Outputs per seed unchanged; +0.5–2.6% served throughput. | L2 |
| `QWEN_SERVE_HEAD_TOPK` | on (`=0` off) | Verify / decode rows use an FP8 coarse head + exact rescoring of 1024 candidates when every sequence needs only its top-k (greedy, or top_k ≤ 20 with non-negative penalties); rows whose certificate fails fall back to the exact head. | L0 |
| `QWEN_SPEC_K` / `QWEN_SPEC_KMAX` / `QWEN_SPEC_CUMCONF` / `QWEN_SPEC_COST` | Qwen4: `2` / `3` (2 from 3 streams) / `0.7` / `28.2,3.3,2.2,1.9,1.5,0.15` | Draft policy (calibrated on Qwen4's cost curve). | L0 |
| `QWEN_VIS_ATT` | `f32x` | Vision attention: `f32x` fp32-accurate tensor-core attention (shared `shim/vit_attn.cu`); `f32` the plain fp32 path; `auto` f16 above `QWEN_VIS_ATT32_MAX` (16384) patches per segment; `f16` everywhere (faster on very large images, measurable KL on the logits). | L1 |
| `QWEN_LOAD_GAP_MB` | `8` | Load read-ahead ranges are split where more than this many bytes do not belong to the layer (the official shards interleave the n-gram tables; `0` = one range per file, which reads 18.4 GB twice). | L0 |
| `QWEN_DRAFT_GATHER` | on (`=0` off) | Build the draft head from a BF16 output head by gathering rows (0.06 s instead of 0.9 s). | L0 |
| `QWEN_FRONT_EARLY` | `1` for Qwen4 | Start the front end with the engine; `0` = after the engine is ready. | — |
| `MM_CANVAS_DROP` | `1` for Qwen4 | The front end's media cache keeps only the `/dev/shm` canvas files, not a second in-process copy of the pixels (keeps the front end's RSS flat under media traffic). | — |
| `QWEN_PCACHE` | off (`=1`) | NVMe prefix cache (`QWEN_PCACHE_DIR`, `QWEN_PCACHE_GIB`). Verified on Qwen4: a 19K-token conversation restored from disk after a restart, TTFT 7.5 → 0.22 s, same output. | L0 |
| `QWEN4_MOE_GEMV` | tuned per row count | Tuning of the 6-bit expert decode GEMV (recipes only); changing the K-slice counts changes the summation order. | L1 |
| `QWEN_FP8_ACT=a8` / `QWEN_BF16_TERMS=1` | off | Lossy prefill shortcuts (−9% / −6% prefill time; KL 0.015 / 0.0085). Not recommended. | L3 |
| `QWEN4_EXPECT_EXPERTS` / `QWEN4_EXPECT_KV` / `QWEN4_EXPECT_SPEC` | from the directory / `f16` / from `QWEN4_SPEC` | What the front end's start-up check expects. | — |

The Qwen3.8 switches of [qwen-switches.md](qwen-switches.md) apply to Qwen4 too unless the table above gives a Qwen4
default.

## 6. Quality stance

A DGX Spark's 128 GB of unified memory holds the official FP8 weights comfortably alongside a 1M-token KV pool, so
spark-engine's default path puts **fidelity first**:

- **Official FP8 by default.** The default configuration loads `Qwen/Qwen4-35B-A3B-FP8` as published (FP8 routed
  experts and n-gram tables, BF16 trunk, f16 KV cache, fp32-accurate vision attention).
- **Default-on optimizations must be bitwise identical (L0).** Any kernel or data-flow optimization turned on by
  default—including the prefill GEMM/GDN/plane-split optimizations and optional `QWEN4_PLE_NVME=1` on-demand reads—is
  required to match the reference path bit for bit on logits and greedy decoding.
- **Rounding-order changes are opt-in (L1) with measured KL.** Optimizations that only change floating-point summation
  or rounding order stay off by default and ship with their measured held-out KL against the default path
  (`QWEN4_FP8_MOE_NOTOT=1`: KL 0.0017; `QWEN4_QSA_DB32=1`: KL 0.0048).
- **Quantized recipes are optional, with published trade-offs.** `E6AH-X6` and `E4AH-X6` are opt-in directories, and
  each is documented with its held-out KL against original BF16, public-corpus perplexity on human-written text only
  (wikitext-2 and Chinese Wikipedia; the held-out set reports KL vs. BF16, not perplexity), paired task-suite scores,
  and measured costs (about −0.85 pp on generation tasks with thinking off and about +1 s cold start). Users decide
  whether the speed and memory gains are worth those costs.
- **Aggressive lossy shortcuts stay out of the default path.** Routes that drop both weights and activations to 4-bit
  (or lower dense accumulation precision) to chase higher prefill or decode throughput are not enabled by default.

## 7. Known limitations

- One node only (no tensor parallelism for Qwen4).
- No audio input (400). `response_format` and `tool_choice: required` are not applied; `n` must be 1.
- Large images encode slowly: about 0.4 s for a 1K-token image, 2.7 s for 4K tokens, about 32 s for a 16K-token
  (4096×4096) image; other requests do not decode while an image is encoded. `QWEN_VIS_ATT=auto` / `f16` is faster at a
  KL cost.
- Pixels can differ by one level from the official torchvision backend on images that need resizing (identical to the
  official PIL backend); 16-bit PNGs are converted to 8 bit as PIL does.
- Image prompts are more sensitive to the KV precision than text; `QWEN_KV=f32` is the most accurate (twice the KV
  memory).
- Requests that give only `temperature`, or `top_k` > 20, do not use the coarse output head (the official sampling
  defaults fill in `top_k` 20, so default requests do).
- Recipe directories start about 1 s slower than the official one; their draft head is built by an EXL3 forward
  (0.5 s).
- The recipes are lossy; see "What the recipes cost" above.

## 8. Licenses

Qwen4-35B-A3B and its FP8 checkpoint: Apache-2.0 (Qwen). The overlay repositories `fly9i/Qwen4-35B-A3B-FP8-EXL3-6bit-trunk`
and `fly9i/Qwen4-35B-A3B-FP8-EXL3-4bit-trunk`: Apache-2.0, derived from the base model. spark-engine ships none of
these files.
