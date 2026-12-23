# Benchmarks

## Tools

| Script | What it measures |
| --- | --- |
| `bench/decode_bench.py [prose\|structured] [repeats] [max_tokens] [--temperature T] [--thinking] [--streams 1,2,3,4]` | Decode speed at 1–4 concurrent streams (the DGX Spark community method, see [Decode method](#decode-method-deepseek-and-qwen-2026-10-29-v038)): greedy and thinking off by default, 32-token warm-up, 400 output tokens, a `Request ID` line before each concurrent prompt; per stream `(completion_tokens - 1) / (t_last - t_first)`, aggregate = all decode tokens / wall window; median of `repeats` runs |
| `bench/prefill_bench.py TOKENS [SEED]` | Prefill of a synthetic prompt of about `TOKENS` tokens (random words, so different seeds share no prefix); prints the engine's prefill time and tok/s |
| `bench/ds41_decode_bench.py [--url URL] [--types prose,structured,code] [--conc 1,2,4]` | The DeepSeek-V4.1-Flash numbers ([ds41.md](ds41.md#7-performance)): greedy, thinking off, 32-token warm-up, 256 tokens per stream, prose / structured / code prompts |
| `bench/ds41_agent_bench.py [--url URL]` | 45K–52K long-context Agent benchmark (`T=1.0` thinking, `T=1.0` code edit, `T=0` long copy, and incremental `pcache` fork with bit-exact SHA-256 verification) |
| `bench/ds41_prefill_bench.py [repeats] [sizes]` | The DeepSeek-V4.1-Flash prefill numbers: 4K–64K prompts of real text, each with a unique prefix, streamed; tok/s = prompt tokens / TTFT, median of `repeats` |
| `bench/text_check.py LABEL [BASELINE]` | 20 fixed prompts, 256 greedy tokens each, one at a time: compares two builds or settings (identical replies, first divergence) |

`decode_bench.py`, `prefill_bench.py` and `text_check.py` talk to `SPARK_URL` (default `http://127.0.0.1:8888`). Two prompt types are used for decoding:

- **prose**: a long technical explanation, typical chat output; drafts are accepted less often;
- **structured**: counting from 1 to 200; nearly every draft token is accepted, which shows the upper end of speculative
  decoding.

Speculative decoding makes decode speed depend on the generated text. Two builds that round differently (for example a
kernel change of precision class L1) generate slightly different text and can differ by a few percent on one prompt
without either being faster. Compare kernels with per-round timings at fixed row counts, not with end-to-end tok/s alone.

## Results

GLM-5.3-Flash (decode and prefill): measured on 2026-10-08 on DGX OS 7.5.0 with the GPU clock locked at 2,200 MHz, with the release binary and default settings (`spark.env`
defaults, `GLM53_PCACHE=0` for cold prefill), greedy, thinking off, the older `(stream i/n)` suffix on concurrent prompts,
median of 3. DeepSeek and Qwen decode and Qwen prefill: 2026-10-29, see [Decode method](#decode-method-deepseek-and-qwen-2026-10-29-v038).
Aggregate decode throughput over all streams; per-stream speed in parentheses.

### GLM-5.3-Flash, 2× DGX Spark (TP2)

| Streams | Prose | Structured | TTFT (prose) |
| --- | --- | --- | --- |
| 1 | 52.9 tok/s | 92.5 tok/s | 372 ms |
| 2 | 66.5 (33.5 each) | 119.1 (76.2 each) | 784 ms |
| 3 | 73.3 (25.7 each) | 158.0 (54.5 each) | 926 ms |
| 4 | 82.9 (21.9 each) | 168.0 (44.3 each) | 1137 ms |

| Prompt | Prefill time | Prefill speed |
| --- | --- | --- |
| 9,561 tokens | 6.13 s | 1,561 tok/s |
| 9,551 tokens | 6.27 s | 1,522 tok/s |
| 54,686 tokens | 35.17 s | 1,555 tok/s |
| 54,880 tokens | 35.22 s | 1,558 tok/s |

### Decode method (DeepSeek and Qwen, 2026-10-29, v0.3.8)

The method commonly used for DGX Spark: `bench/decode_bench.py` against the running server; prompts *prose* (a
step-by-step explanation of how a hash map works) and *structured* (count from 1 to 200); 400 output tokens per request
(every reply ran the full 400 here); measured on the updated system of the README's "Test system and GPU clock"
section at default GPU clocks, clock sampled every second, no throttling recorded; 1 to 4 concurrent requests, each concurrent request with a `Request ID: decode-<i>`
line before the prompt (one request: the prompt alone); 32-token warm-up; median of 5 runs. Two samplings, labelled on
every column: **greedy, thinking off** (temperature 0) and **T 1, thinking on** (temperature 1, top-p 1; reasoning tokens
are counted). Per request: (completion tokens − 1) / (last token − first token); aggregate = all decode tokens / the
window from the first token of the earliest request to the last token of the latest. Speculative decoding makes the
speed depend on the text, so other prompts give other numbers.

### DeepSeek-V4.1-Flash-1214 (v0.4.0, Pure Rust + CUDA 13.5, TP3 & TP2)

Measured live end-to-end over the pure-Rust OpenAI-compatible HTTP server (`spark-engine ds41-http`) with **100% lossless built-in defaults** (`engine-rs/src/ds41/profile.rs`), default GB10 GPU clocks, zero clock locking, `deferred warm-up` complete, and `DS41_GLOBAL_LOOKUP=0` (clean cold prompts):

| Category | Scenario / Length | Mode / Conc | TP3 (3× DGX Spark, CUDA 13.5) | TP2 (2× DGX Spark, CUDA 13.5) |
| --- | --- | --- | ---: | ---: |
| Cold Prefill (E2E HTTP) | `8K` (8,172 tok) | pure-Rust `ds41-http` | **8,956 tok/s** (peak **9,071**, TTFT 987 ms, engine 8,297) | **3,369 tok/s** (peak **3,444**, TTFT 2,543 ms) |
| Cold Prefill (E2E HTTP) | `16K` (16,364 tok) | pure-Rust `ds41-http` | **10,155 tok/s** (peak **10,761**, TTFT 1,686 ms, engine 9,723) | **5,211 tok/s** (TTFT 3,257 ms, +8.5% vs cu130) |
| Cold Prefill (E2E HTTP) | `32K` (32,748 tok) | pure-Rust `ds41-http` | **10,361 tok/s** (peak **10,459**, TTFT 3,217 ms, engine 10,180) | **5,714 tok/s** (peak **5,744**, TTFT 5,849 ms) |
| Cold Prefill (E2E HTTP) | `64K` (65,516 tok) | pure-Rust `ds41-http` | **10,376 tok/s** (TTFT 6,390 ms, engine **10,268**, **+35.8%** vs v0.3.32) | **6,005 tok/s** (TTFT 11,023 ms, **+19.1%** vs v0.3.32) |
| Bare Engine Prefill (ref) | `32K` (32,768 tok) | `ds41-bench` | **11,116 tok/s** (range `10,555–11,116`) | — |
| Greedy Decode (`T=0`) | `prose` (classic single prompt) | `c1 / c4 / c8` | **85.0 / 141.0 / 174.9 tok/s** (`39.81–40.60 ms/rd`) | **52.3 / 87.4 tok/s** (`65.96 ms/rd`, TTFT 401 ms) |
| Greedy Decode (`T=0`) | `prose-5` (5-prompt diverse) | `c1 / c4 / c8` | **66.4 / 111.1 / 136.8 tok/s** (`38.46 ms/rd`, max 73.4) | **41.8 / 68.5 tok/s** (`61.43 ms/rd`) |
| Greedy Decode (`T=0`) | `structured` | `c1 / c4 / c8` | **157.3 / 290.3 / 342.7 tok/s** (`52.39 ms/rd`) | **106.3 / 202.6 tok/s** (`77.68 ms/rd`) |
| Greedy Decode (`T=0`) | `code` | `c1 / c4 / c8` | **128.6 / 214.1 / 241.5 tok/s** (`53.34 ms/rd`) | **78.7 / 121.6 tok/s** (`85.30 ms/rd`) |
| Greedy Decode (`T=0`) | `zh_prose / story / qa` | `c1` · `c4` | **59.3 / 52.7 / 59.4** · **124.2 / 113.9 / 114.5 tok/s** | **34.4 / 31.9 / 38.3** · **81.3 / 71.9 / 76.7 tok/s** |
| Long-Context Agent (45K) | `T=1.0` thinking / `T=1.0` code edit / `T=0` copy | `c1` (`ds41_agent_bench.py`) | **192.5 (+73.3%) / 148.6 (+44.8%) / 173.8 (+60.8%) tok/s** (100% bit-exact SHA; 52K `pcache` fork reuses `12/12 segs`, 11.7 MiB read) | — |
| Sampled Decode (`T=1.0`) | `prose / code / zh_prose / qa` (short) | `c1` | **71.6 / 111.9 / 50.0 / 55.2 tok/s** | **44.3 / 71.3 / 35.4 / 34.4 tok/s** |
| Resource Capacity | KV pool / hot residency / cold load | — | **3.0M tok / 100% resident / 10.5 s (2.05×)** · `+2.7 GiB/rank` free RAM | **1.1M tok / 70.4% (10,818 slots) / 15 s** · `deferred warm-up 7.2 s` |

### DeepSeek-V4.1-Flash-1214 (v0.3.32, TP3 & TP2)

Major lossless speed optimizations for DeepSeek-V4.1-Flash (TP3 and TP2) are largely complete as of `v0.3.32`. All numbers below are measured live over the OpenAI-compatible HTTP server on **DeepSeek-V4.1-Flash-1214** with lossless defaults:

- **Protocol**: `bench/ds41_decode_bench.py` (`256` output tokens/stream, `32`-token warm-up, thinking off) and `bench/ds41_prefill_bench.py` (unique prompts, zero prefix-cache hits, 2-rep median), default GB10 GPU clocks.
- **Clean cold-prompt rule**: `DS41_GLOBAL_LOOKUP=0` (cross-request n-gram lookup disabled so repeated runs do not inflate scores).
- **TP3 defaults**: 3× DGX Spark, 100% routed experts in RAM, 3.0M packed FP4 KV pool, 8 concurrent stores (`DS41_INV_ROWS=64`, `DS41_SPEC_MAX_BATCH=8`), `DS41_ENGRAM_URING=1`, `DS41_ENGRAM_EARLY=1`, `DS41_LOOKUP_FASTPATH=1`, `DS41_MOE_PAIR_BF16=1`, `DS41_MEM_KEEP_PREFILL=1`.
- **TP2 defaults**: 2× DGX Spark, lossless `S2` NVMe expert cache (`DS41_EXPERT_CACHE_HEADROOM_GB=9.0`, **69.3% / 10,647 slots**, **96.53%** hit rate), 1.1M packed FP4 KV pool, rank-1 vision offload, hybrid `io_uring+pread`, draft-only MXFP4 Markov/MTP `main_proj`, `DS41_ENGRAM_URING=1`, `DS41_LOOKUP_FASTPATH=1`, `DS41_MOE_PAIR_BF16=1`, `DS41_MEM_KEEP_PREFILL=1`.

| Category | Scenario / Length | Mode / Conc | TP3 (3× DGX Spark) | TP2 (2× DGX Spark) |
| --- | --- | --- | ---: | ---: |
| Cold Prefill (no cache) | `8K` (8,172 tok) | 2-rep median | **6,916 tok/s** (TTFT 1,258 ms) | **3,320 tok/s** (TTFT 2,580 ms) |
| Cold Prefill (no cache) | `16K` (16,364 tok) | 2-rep median | **7,540 tok/s** (TTFT 2,248 ms) | **4,465 tok/s** (TTFT 3,784 ms) |
| Cold Prefill (no cache) | `32K` (32,748 tok) | 2-rep median | **7,695 tok/s** (TTFT 4,333 ms) | **4,922 tok/s** (TTFT 6,773 ms) |
| Cold Prefill (no cache) | `64K` (65,516 tok) | 2-rep median | **7,638 tok/s** (TTFT 8,656 ms) | **5,042 tok/s** (TTFT 13,114 ms) |
| Greedy Decode (`T=0`) | `prose` | `c1 / c2 / c4` | **83.1 / 110.2 / 138.8 tok/s** | **54.0 / 64.3 / 88.9 tok/s** |
| Greedy Decode (`T=0`) | `structured` | `c1 / c2 / c4` | **154.8 / 218.9 / 280.1 tok/s** | **105.5 / 156.5 / 201.1 tok/s** |
| Greedy Decode (`T=0`) | `code` | `c1 / c2 / c4` | **127.5 / 162.4 / 203.9 tok/s** | **79.5 / 101.3 / 117.4 tok/s** |
| Greedy Decode (`T=0`) | `zh_prose` | `c1` | **57.6 tok/s** (up to 59.5 w/ tree verify) | **33.7 tok/s** |
| Greedy Decode (`T=0`) | `story` | `c1` | **51.4 tok/s** | **32.2 tok/s** |
| Greedy Decode (`T=0`) | `qa` | `c1` | **57.7 tok/s** | **37.1 tok/s** |
| Greedy Decode (`T=0`) | `COPY_BENCH` | `c1` | **126.2 tok/s** | **70.7 tok/s** |
| Sampled Decode (`T=1.0`) | `prose / code / zh_prose / qa` | `c1` | **75.8 / 122.1 / 51.5 / 59.3 tok/s** | **48.9 / 71.3 / 31.5 / 32.7 tok/s** |
| Sampled Decode (`T=0.7`) | `prose / code / zh_prose / qa` | `c1` | **76.3 / 121.3 / 54.1 / 59.8 tok/s** | — |
| Resource Capacity | KV pool / hot-expert residency | — | **3.0M tok / 100% resident** | **1.1M tok / 69.3% (10,647 slots, 96.53% hit)** |

### Qwen3.8-Flash-Next, 1× DGX Spark

Decode (aggregate tok/s; per request in parentheses):

| Streams | Prose, greedy, thinking off | Structured, greedy, thinking off | Prose, T 1, thinking on | Structured, T 1, thinking on |
| --- | --- | --- | --- | --- |
| 1 | 68.4 tok/s (TTFT 136 ms) | 157.8 tok/s (TTFT 133 ms) | 51.2 tok/s (TTFT 203 ms) | 122.7 tok/s (TTFT 204 ms) |
| 2 | 98.0 (50.4 each, TTFT 242 ms) | 230.7 (119.7 each, TTFT 241 ms) | 74.3 (40.8 each, TTFT 330 ms) | 78.1 (40.1 each, TTFT 328 ms) |
| 3 | 122.4 (43.0 each, TTFT 342 ms) | 280.1 (99.2 each, TTFT 343 ms) | 90.9 (32.8 each, TTFT 467 ms) | 100.9 (39.0 each, TTFT 476 ms) |
| 4 | 139.2 (36.8 each, TTFT 438 ms) | 310.3 (83.3 each, TTFT 462 ms) | 103.8 (28.5 each, TTFT 615 ms) | 108.0 (36.5 each, TTFT 592 ms) |

With sampling (T 1) the counting prompt at 2–3 concurrent requests is slower in aggregate than one request; the five runs
agree (2 requests 77.8–80.6 tok/s), so this is the batched sampled path on highly predictable text, not noise. Prefill
(below) was measured on 2026-10-29 with the same build.

| Prompt | Prefill time | Prefill speed |
| --- | --- | --- |
| 13,449 tokens | 6.54 s | 2,056 tok/s |
| 13,456 tokens | 6.46 s | 2,084 tok/s |
| 77,204 tokens | 38.72 s | 1,994 tok/s |
| 77,274 tokens | 39.10 s | 1,976 tok/s |

TTFT grows with the number of streams because new requests are admitted between decode rounds of the running ones.
Multi-turn follow-ups reuse the previous turn's state: on a 16K-token conversation the next turn's TTFT with Qwen is
about 0.3 s instead of a full prefill (prompt checkpoints).

### Reproducing

```bash
engine-rs/serve/start.sh qwen                # or ds41 / glm
for k in prose structured; do
  SPARK_URL=http://127.0.0.1:8888 bench/decode_bench.py $k 5 400                              # greedy, thinking off
  SPARK_URL=http://127.0.0.1:8888 bench/decode_bench.py $k 5 400 --temperature 1 --thinking   # T 1, thinking on
done
for s in 11 12; do bench/prefill_bench.py 8000 $s; done
for s in 21 22; do bench/prefill_bench.py 46000 $s; done
```

## Method notes

- The server was restarted before each model's measurements, with the persistent prefix cache off (`GLM53_PCACHE=0`) so
  that prefill numbers are cold.
- Each concurrency level of `decode_bench.py` runs 5 times (GLM: 3); the tables report the median.
- Prefill: two prompts per size with different seeds; the table reports both.
- GLM-5.3-Flash ran on two DGX Sparks connected by both ConnectX-7 ports (2 × 200 Gb/s); Qwen3.8-Flash-Next on one.
