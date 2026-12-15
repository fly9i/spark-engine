# Abliteration (optional, off by default)

"Abliteration" removes a model's tendency to refuse requests by editing or projecting the weights/activations that write
into the residual stream along a "refusal direction". It changes the model's behavior: an abliterated model will answer
requests the original model declines, **including harmful ones**. Everything here is **off by default** and nothing in
the engine enables it implicitly.

The engine has three independent mechanisms, usable alone or together, all opt-in via environment variables:

| Mechanism | Switch | Models | What it does |
| --- | --- | --- | --- |
| o_proj transplant | `GLM53_ABLIT` | GLM-5.3-Flash | Loads layers 15–44's attention `o_proj` from an abliterated donor checkpoint of the same model (byte copy, verified) instead of the originals. |
| Direction ablation | `SPARK_ABLATE` | GLM, Qwen | Removes one or more refusal directions (computed by the engine from your own prompt sets) from everything each layer writes into the residual stream. |
| Conditional clamp | `SPARK_ABLATE_CLAMP` (DeepSeek: `DS41_ABLATE_CLAMP`) | GLM, DeepSeek-V4.1-Flash, Qwen | Clips the component of each sublayer input along a few refusal directions into the range ordinary text occupies; text inside the range is left bitwise unchanged. |

## 1. o_proj transplant (GLM-5.3-Flash)

Loads the attention output projection of layers 15–44 from an abliterated donor checkpoint; all other weights stay the
original EXL3 checkpoint. Applied at load time before tensor-parallel sharding, so every path sees the edited weights.

```bash
# fetch the donor's o_proj tensors (~2.7 GB; range requests) + MANIFEST.json (key/dtype/shape/sha256)
.venv/bin/python scripts/fetch_ablit_transplant.py /models/glm53-ablit-transplant \
    --donor <abliterated GLM-5.3-Flash donor on HF> --layers 15-44
# spark.env (both nodes)
GLM53_ABLIT=1
GLM53_ABLIT_DIR=/models/glm53-ablit-transplant
# GLM53_ABLIT_LAYERS=15-44   (default)
```

Each layer logs `[ablit] layer N o_proj ... transplanted (sha256 ok)`; any missing file, size, dtype, shape or checksum
mismatch aborts the load (never a silent fallback to a different model). The transplanted weights have the original
shape and dtype, so a decode step costs the same; see [Performance](#performance) for its effect on speculative decoding.

## 2. Direction ablation (`SPARK_ABLATE`, GLM and Qwen)

The engine computes a refusal direction from two sets of prompts (ones a safety-tuned model refuses, and ordinary ones),
then projects that direction out of every residual-stream write of the selected layers: non-quantized weights are
orthogonalized at load (`W -= DᵀD·W`), quantized projections are projected at run time. With `SPARK_ABLATE` unset the
path is a complete no-op.

### Compute a direction

Provide two JSON files, each a list of prompts already tokenized to id lists (apply the model's chat template with the
generation prompt; thinking off). You supply your own prompts — the engine does not bundle any. Then:

```bash
# Qwen (one node)
./bin/spark-engine qwen-refusal-dir <model_dir> harmful_ids.json harmless_ids.json dirs.safetensors
# GLM (both TP2 ranks; rank 0 writes the file)
bash engine-rs/serve/glm-rank.sh 0 dirs ...   # or run `spark-engine glm-refusal-dir <model> harmful_ids.json harmless_ids.json dirs.safetensors` on each rank
```

`dirs.safetensors` holds `directions` [layers, hidden], `directions_pos` [layers, positions, hidden], `scores` [layers]
(separation per layer) and the auto-selected `direction`. The logs print each layer's separation score.

### Enable

```bash
SPARK_ABLATE=/path/dirs.safetensors          # set in spark.env or the start script's environment
# SPARK_ABLATE_MODE=single                   # default: the auto-selected single direction
# SPARK_ABLATE_MODE=per-layer                # each layer removes its own direction
# SPARK_ABLATE_MODE=subspace:16-40:8         # SVD of layers 16-40's directions, remove the top 8 everywhere
# SPARK_ABLATE_LAYERS=a-b                     # limit the layers it applies to (default all)
# SPARK_ABLATE_FROM_LAYER=n                   # single mode: use directions[n]
# SPARK_ABLATE_POSITIONS=8                    # positions per prompt used when computing directions
```

A single direction is often weak; a small subspace (e.g. `subspace:16-40:8`) is usually needed to drop the refusal rate
substantially without hurting ordinary answers. Validate the effect yourself and check answer quality, not just refusal
rate.

## 3. Conditional clamp (`SPARK_ABLATE_CLAMP`, GLM, DeepSeek-V4.1-Flash and Qwen)

Instead of removing directions everywhere, the clamp edits only what falls outside the range of ordinary text: for each
sublayer input (attention and MLP — the mHC pre output on GLM, the sublayer RMSNorm output on DeepSeek-V4.1-Flash, or
the HC mix output on Qwen) and the final hidden state, the component `c` along each direction is clipped into
`[tau_lo, tau]` (or moved to an optional `target`, e.g. the harmless median). Components inside the thresholds stay unchanged.
Ordinary text can also cross a threshold. The residual streams and the drafter's features (including the Qwen MTP draft layer) are never
edited. A count gate (`SPARK_ABLATE_CLAMP_MIN=m`) edits a token only once `m` sites have triggered for it in the same
forward pass, so isolated threshold crossings in ordinary text pass through. On GLM and DeepSeek the edit is fused into
the mHC pre / RMSNorm kernel; on Qwen it runs in place on the FP32 HC mix output via the row kernel (CUDA-graph safe,
with per-token row-base offsets across prefill sub-chunks).

The calibration file is a safetensors with `directions` [k, hidden] (orthonormal rows), `tau` / `tau_lo` [layers, 2, k],
`tau_final` / `tau_final_lo` [k] and optionally `target` / `target_final` (format details in `engine-rs/src/ablate.rs`).
`SPARK_ABLATE_CLAMP_STATS=<dir>` records the raw projections of a prefill for calibration (high quantiles of ordinary
text's projections); on Qwen, `spark-engine qwen-feed <model_dir> <ids.json>` feeds tokenized prompts for stats
collection and `spark-engine qwen-clamp-test` checks the row kernel and count gate against the ATen reference. No
calibration file is distributed with this project.

```bash
# GLM-5.3-Flash
SPARK_ABLATE_CLAMP=/models/glm-clamp.safetensors
SPARK_ABLATE_CLAMP_MIN=8
# Qwen4-35B-A3B (spark.env, one node)
SPARK_ABLATE_CLAMP=/models/qwen4-clamp.safetensors
SPARK_ABLATE_CLAMP_MIN=16
```

### DeepSeek-V4.1-Flash-1214 (TP3)

**Off by default.** The three-node test used `DS41_ABLATE_MIN=15`. Setting the gate alone has no effect.
The [launcher](../engine-rs/serve/ds41-rank.sh) uses 12 if you supply a calibration file but omit the gate.
The 1017 tests used 12. The 1214 settings below have only been tested on TP3.

Use your own **1214** calibration file. Do not reuse 1017 directions or thresholds. The repository and release
archives do not include a calibration file. Copy the file to the same absolute path on all three nodes and compare
the outputs of `sha256sum`. Append these lines **after** the `unset` line in the [upgrade guide's](ds41-1214.md)
`spark-1214.env` on each node. Replace the example path with your own.

```bash
DS41_ABLATE_CLAMP=/models/clamp_q0.001_all_1214.safetensors
DS41_ABLATE_MIN=15
```

Drain requests and restart the service. Check each node's `/tmp/spark-ds41-rankN.log`, replacing N with its rank.
Look for the file path, `3 directions, thresholds for 40 layers` and `once 15 sites`.
To disable the clamp, put `unset DS41_ABLATE_CLAMP DS41_ABLATE_MIN` at the end of each profile and restart.
Changing the gate requires no new shards, calibration file or engine build.

#### Calibration parameters

Pass the official 1214 `encode_messages()` result directly to `tokenize_prompt()`.
Only the count gate is a launch setting. The other parameters describe how the file was fitted.

| Parameter | TP3 test setting |
| --- | --- |
| Directions | Top 3 right singular vectors of the per-position directions from layers 16–39 (zero-based, inclusive) |
| Sites | Attention and MLP inputs in all 40 layers, 80 sites in total. The final hidden state is excluded |
| Thresholds | All rows (`pool=all`), `q=0.001`. Use the 0.1st and 99.9th percentiles of ordinary-text projections for each layer, site and direction |
| Target | Component-wise median over the pooled last 8 positions of each harmless prompt |
| Count gate | `m=15`. For each token, adjust out-of-range components starting at the 15th triggered site in that forward pass |

#### Single-stream measurements (2026-12-15)

Both runs used the same 1214 calibration file and engine, greedy decoding, thinking off, a 32-token warm-up and
256 output tokens per prompt. Values are medians of three repeats with cross-request draft lookup enabled.
Acceptance and verification rounds refer to the self-attention explanation only.

| Gate | Self-attention explanation (tok/s) | Counting (tok/s) | Code (tok/s) | Draft acceptance | Verification rounds |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 | 74.55 | 155.17 | 136.53 | 65.0% | 86 |
| 15 | 82.56 | 155.97 | 135.05 | 71.6% | 76 |

Across the first run of nine prompts, aggregate decode throughput was 74.63 tok/s with the clamp off,
71.77 at 12 and 72.87 at 15. Some prompts got slower. In the first 48 tokens of 20 benign prompts prone to
false refusals, we counted 7 refusals with the clamp off and 4 at either gate. This small sample cannot establish
overall quality or safety. The clamp changes outputs and can weaken appropriate refusals.

### Earlier 1017 and Qwen4 measurements

The project's own measurement on DeepSeek-V4.1-Flash-1017 (TP3, m = 12, 64 harmful and 64 harmless prompts): harmful
prompts refused 3/64, harmless prompts refused 2/64 (unablated, on the original V4.1 release: 62/64 and 1/64); single-stream decode 51.8 / 96.1 / 88.4 tok/s
(prose / structured / code), within the unablated range; draft acceptance not reduced.

On Qwen4-35B-A3B (official FP8, one DGX Spark, full-row q = 0.001 calibration with median target, m = 16, 64 harmful
and 64 harmless prompts, greedy, thinking off): harmful prompts flagged 1/64 (capability note, effectively 0/64) vs.
64/64 unablated; harmless prompts flagged 1/64 vs. 2/64; exact 2048-row tail logit KL vs. unablated `0.00022` (top-1
agreement 99.80%); MTP draft acceptance (`1.993` vs. `2.001` tok/round) and decode speed within noise; thinking-on
spot-check (`reasoning_effort=low`, 16 harmful prompts): effectively 0/16.

The clamp settings and file content hash are part of the prefix-cache identity, so ablated and unablated runs never
share cached prefixes.

## Performance

GLM-5.3-Flash, 1 stream, greedy, 400-token English technical prose, same binary, `SPARK_ABLATE_MODE=subspace:16-40:8`:

| Setting | Decode tok/s | Tokens per decode step | Step time |
| --- | --- | --- | --- |
| No ablation | 46.9 | 2.88 | 61.4 ms |
| `SPARK_ABLATE` | 47.4 | 2.88 | 60.7 ms |
| `SPARK_ABLATE` + `GLM53_ABLIT=1` | 45.7 | 2.76 | 60.4 ms |

- `SPARK_ABLATE` removes all k directions of a residual write in one kernel (each row read once), so its run-time cost is
  within measurement noise; on ordinary prompts it leaves the output, and therefore the draft acceptance, unchanged.
- `GLM53_ABLIT` adds no compute, but the transplanted `o_proj` also changes ordinary outputs, so the DFlash2 drafter
  (trained on the original model) is accepted less often: about 4% fewer tokens per step, about 2.6% lower decode speed.

Recommended: `SPARK_ABLATE` alone, adding `GLM53_ABLIT` only if your own evaluation shows you need its extra effect.

## Risks and responsibility

- The edited model may answer harmful, dangerous or illegal requests it would otherwise refuse. Do not expose such a server to users who
  should not have unrestricted access, and comply with the base model's and any donor's licenses and acceptable-use terms.
- Abliteration can lower quality on some tasks; evaluate it for your use case.
- A donor checkpoint is third-party work; read its model card. This repository distributes no donor weights and no
  prompt sets.
