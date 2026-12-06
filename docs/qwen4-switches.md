# Qwen4-35B-A3B: environment switches

The Qwen4 path has no profile file: every default is compiled in (or set by `engine-rs/serve/start-qwen4.sh`) and is
the tuned setting. To change one, set the variable in `spark.env` or in the environment of `start-qwen4.sh`. The engine
reads each variable once, at load or on first use; the decode graphs are captured with the values in effect at start-up.

Precision classes (as in [qwen-switches.md](qwen-switches.md)):

- **L0**: bitwise identical output.
- **L1**: rounding-level difference, not worse than the FP32 reference.
- **L2**: draft side only; the verified output is unchanged.
- **L3**: lossy.
- **—**: not a numerics switch (resources, paths, logging).

Boolean conventions: "on (`=0` off)" means any value other than `0` keeps it on; "off (`=1`)" means only `1` turns it
on.

## Serving settings

| Variable | Default | Meaning | Class |
| --- | --- | --- | --- |
| `QWEN4_MODEL` | none (set in `spark.env`) | Model directory (`RadixArk/Qwen4-35B-A3B-NVFP4`), passed by `start-qwen4.sh` to the engine (`qwen4-serve`) and to the front end (`--model-dir`, for the tokenizer and `encoding_qwen4.py`). | — |
| `QWEN4_DFLASH_MODEL` | `start-qwen4.sh`: `none` | DFlash2 drafter directory (`RadixArk/Qwen4-35B-A3B-Dflash2`). `none` or unset: no speculative decoding (one token per step). The drafter is checked against the shapes the kernels are built for at load. | L2 |
| `QWEN4_DFLASH_K` | `3` (clamped 0..7) | Drafts per round; at most the drafter's `block_size − 1` (7). `0`: no drafter is loaded. | L2 |
| `QWEN4_DFLASH_FP4` | on (`=0` FP8) | The drafter's output head (a copy of the target's `lm_head`) in NVFP4 (286 MB); `0`: per-row FP8. The propose phase of a k = 3 round takes 2.14 ms with NVFP4 and 3.19 ms with FP8 (`QWEN4_PROFILE=1`, median over 3 × 512-token replies). Changes only which drafts are proposed. | L2 |
| `QWEN4_DENSE_MODE` | `mixed` | Precision of the decode copies of the dense (non-expert) linears; prefill always uses their BF16 weights. `mixed`: GDN `in_proj_qkvz` / `out_proj` and the shared expert in NVFP4; attention q/k/v/o, the QSA indexer, the hyper-connection mixes, the PLE key / value projections and `lm_head` in per-row FP8; router, `shared_expert_gate` and GDN a / b in BF16. `fp8`: the NVFP4 ones in FP8 too. `bf16`: no quantized copies (slower decode, more memory). Decode logits vs. `bf16` (1,695 teacher-forced rows): KL 0.200 / top-1 0.866 for `mixed`, 0.142 / 0.902 for `fp8`; rounding the BF16 decode's activations to BF16 alone gives 0.113 / 0.912. | L3 |
| `QWEN4_HC_FP4` | off (`=1`) | With `QWEN4_DENSE_MODE=mixed`: hyper-connection mixes in NVFP4 instead of per-row FP8. Slightly slower than the fused FP8 kernels (k = 3 spec round 20.2 vs. 19.9 ms at short context) and less accurate (KL vs. `bf16` 0.278 instead of 0.200). | L3 |
| `QWEN4_KV_TOKENS` | `262144` | KV pool size in tokens (rounded down to a multiple of 4, at least 1,024), split equally over the stores. One request (prompt + output) can use its store's share minus a few rows; `start-qwen4.sh` passes the limit the engine logs (`max_len`) to the front end as `--max-model-len`. | — |
| `QWEN4_SERVE_STORES` | `1` (1..4) | Sequence stores. Each keeps its committed history and its prompt checkpoint for exact-prefix reuse (the recurrent GDN state cannot rewind); a prompt no store holds a prefix of takes the least recently used one. Requests still run one at a time: more stores only keep more conversations warm, at a smaller context each. | — |
| `QWEN4_SERVE_CKPT` | on (`=0` off) | Prompt checkpoint at the last `<\|im_start\|>` of the prompt (GDN and conv states, QSA indexer ring, PLE window, DFlash2 context). The next turn of a conversation restores it and prefills only the suffix, even when the client's echo of the previous reply does not match the generated tokens. | L1 |
| `QWEN4_SERVE_CKPT_MIN` | `256` | Minimum prompt length (tokens before the checkpoint position) for taking a checkpoint. | L1 |
| `QWEN4_PREFILL_MACRO` | `8192` (≥ 1) | Prompt tokens per prefill macro chunk (embedding, PLE gather, one MoE batch). Every macro chunk reads all 40 × 256 experts once, so larger chunks amortize that: 8192 / 4096 (with `QWEN4_PREFILL_CHUNK`) prefills 13–14% faster than 2048 / 2048 at 2K–64K and 7–8% at 131K–250K, for about 0.5 GB more peak activations. | L1 (moves chunk boundaries) |
| `QWEN4_PREFILL_CHUNK` | `4096` (> 0, multiple of 4) | Rows of one layer-major prefill sub-chunk (attention, GDN, dense projections) within a macro chunk. | L1 |
| `QWEN4_MEMGUARD_GIB` | `8` | `start-qwen4.sh` watchdog: polls `MemAvailable` every 0.5 s and kills the engine if it falls below this many GiB (unified-memory exhaustion can hang the GB10). `0`: no watchdog. | — |
| `QWEN4_SERVED_NAME` | `qwen4-35b-a3b` | Model id reported by `/v1/models` (front end `--model-name`). | — |
| `QWEN4_DEFAULT_TEMPERATURE`, `QWEN4_DEFAULT_TOP_P`, `QWEN4_DEFAULT_TOP_K` | `1.0`, `0.95`, `20` | Front end: sampling parameters of a request that does not set them (the checkpoint's `generation_config.json`). `top_k` 0 or −1 is off. | — |

## Kernel and schedule switches

Kept for A/B testing; the defaults are the measured best. Classes are relative to the default.

| Variable | Default | Meaning | Class |
| --- | --- | --- | --- |
| `QWEN4_GDN_FUSED_COMMIT` | on (`=0` off) | A commit of up to 8 accepted rows does not replay them through the GDN recurrence; it copies their recurrence inputs to a per-sequence buffer, and the next verify's recurrence kernel applies them to the state first (one read and write of each 2 MB layer state saved per round). Flushed before a prefill and at the end of a request; dropped on reset / checkpoint restore. Same operations in the same order: `0` gives identical outputs on the 14-request regression set (greedy, sampled, streamed, concurrent), at the same decode speed within noise there. | L0 |
| `QWEN4_MOE_TC` | on (`=0` off) | MoE calls on more than 32 rows (prefill) run the block-scaled FP4 tensor-core kernels (`mxf4nvf4`, sm_121a) with NVFP4-quantized activations; `0`: the decode kernels (FP32 activations, NVFP4 weights) for every row count, about 4× slower prefill (16K prompt: 923 vs. 4,031 tok/s). Read on every MoE call. `0` changes the greedy output of 6 of the 14 regression requests (all with prompts over 32 tokens); which setting is closer to a reference was not measured (`qwen4-kl` covers only decode rows). | L1 |

## Diagnostics and developer tools

Used by the `qwen4-gen`, `qwen4-spec` and `qwen4-kl` probes and for timing; not needed for serving.

| Variable / command | Meaning |
| --- | --- |
| `QWEN4_PROFILE=1` | Speculative rounds (server and `qwen4-spec`) synchronize around each phase and print `[prof]` lines (PLE pack, verify, sample, commit, absorb, propose). Slows decoding. |
| `QWEN4_LAYER_PROFILE=1` | Eager decode / verify steps print per-component times (`[lprof]`: HC, GDN, QSA, MoE, PLE, `lm_head`); `qwen4-spec` then skips graph capture and times eager verify steps after the prefill. |
| `QWEN4_PREFILL_PROFILE=1` | Prefill synchronizes between phases and prints per-phase times (PLE host / GPU, HC, GDN, QSA, MoE). |
| `spark-engine qwen4-gen <model> <ids_csv> [max_new=64]` | Greedy generation without speculation; prints prefill / decode speed and the token ids. |
| `spark-engine qwen4-spec <model> <dflash\|none> <ids_csv\|len:N> [max_new=256] [k=3] [temp=0]` | Speculative decoding with the serving graphs on one prompt; prints speed, rounds and accepted drafts. |
| `spark-engine qwen4-kl <model> <seqs.txt> <ref.pt> [keep=384]` | Decode-precision probe: teacher-forces each line of token ids through the decode path (4 rows per step, like a k = 3 verify) and keeps the last `keep` rows' log-softmax. Without `ref.pt` it writes it (run with `QWEN4_DENSE_MODE=bf16` for the reference); with it, it prints KL(ref ‖ this run) and the top-1 agreement. |
