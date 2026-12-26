# spark-engine v0.4.4

Pure-Rust + CUDA 13.5 single-binary release for NVIDIA DGX Spark (GB10, `sm_121` / `sm_121a`) with zero PyTorch / LibTorch / Python runtime dependencies.

## Highlights

### 1. Flat Intrusive `HistoryIndex` Chains & `pcache` Prefix Retention (#25)
- Replaced per-key `HashMap<u64, Vec<u32>>` allocations in `HistoryIndex` (`engine-rs/src/ds41/lookup.rs`) with flat intrusive chains (`FastU32Map<u32>` heads + contiguous `prev3`/`prev6: Vec<u32>`) and full-entropy H2 SIMD tag replication in `IdentityU32Hasher` — reducing 1M-token index heap footprint to **31.25 MiB** (~80% lower, ~1 GiB/rank saved under 8×1M concurrency), accelerating `65K` sync **2.64×** (`11.54 → 4.37 ms`), and reclaiming to `0 B` immediately on `clear()`.
- Rebased cleanly onto `v0.4.3`'s monotonic `GlobalLookupRing` (`0.54 µs/rd` steady-state rolling lookup) and adapted `HistoryIndex::retain_prefix()` to flat-chain head rewinding across `pcache` incremental prefix restores (`serve.rs`), eliminating first-turn rebuild spikes on long restored sessions.

### 2. `ds41-http` Protocol & vLLM Compatibility Upgrades (#26)
- **RFC 9110 `Expect: 100-continue`** (`engine-rs/src/ds41/http/server.rs`): validates `Content-Length <= 256 MiB` (and chunked size limits) before replying `HTTP/1.1 100 Continue`, eliminating the ~1 s upload stall on long prompts from `curl`/`httpx`/`openai-python` (32 KiB `100-continue` + `/tokenize` completes in **6.2 ms**).
- **vLLM-compatible `POST /tokenize` & `POST /v1/tokenize`**: supports `prompt`, `text`, and `messages`, `add_special_tokens`, and `return_token_strs` using the exact same tokenizer & chat-template path as `/v1/chat/completions`.
- **Proxy-safe SSE headers & `O(L)` stop scanning**: emits `Cache-Control: no-cache, no-transform` and `X-Accel-Buffering: no`, and replaces quadratic stop-sequence rescanning with UTF-8 boundary-safe incremental scanning (`find_earliest_stop_from`).

### 3. 2.5×–24.4× Faster Pure-Rust BPE Tokenizer (#27)
- Rewrote `BpeTokenizer::encode_literal` (`engine-rs/src/ds41/http/bpe.rs`) with flat raw-byte `RawVocabTable` & `FlatMergeTable` (~12 MiB lower startup RSS), zero-allocation ASCII LUT `stage3_ascii` + AArch64 NEON non-digit scanning, per-worker `PieceMissCache`, and provably context-free parallel chunking (capped at 8 workers to avoid CPU contention with co-located `ds41-serve`).
- **100% exact token-for-token parity** against the scalar reference across all corpora on real `DeepSeek-V4.1-Flash-1214/tokenizer.json`: `real-serial-12K` **2.5×**, `code+cjk` **7.1×** (`206 MB/s`), `real-repo-corpus` **8.5×** (`350 MB/s`), `unicode` **14.9×**, `minified-json` **24.4×** (`788 MB/s`).

### 4. Always-On Decode Hot-Path `/metrics` & Stateful Aging Regression Guard
- Exposed lightweight per-round wall latency and `plan_verify_trees` host CPU metrics (`spark_decode_{rounds,round_seconds,round_ewma_ms,plan_host_seconds,plan_host_ewma_ms,plan_host_max_ms}`) and distributed Engram counters (`spark_engram_dist_*`) on `/metrics`.
- Added `bench/ds41_aging_guard.py` for automated pre-release stateful/aging drift checks and `perf` main-thread CPU share gating.

## Verification
- `cargo test --release`: **79/79** unit tests passed (0 compiler warnings) against real `DeepSeek-V4.1-Flash-1214/tokenizer.json`.
- Verified live on 3× NVIDIA DGX Spark (TP3, CUDA 13.5): **3/3 L0 bit-exact greedy SHA-256 parity**, `serve_test` **9/9**, `ds41_aging_guard.py --perf-check` passed (`prose -0.27%`, `structured -0.11%`, `code +1.30%`, `plan_verify_trees` **0.00%** main-thread CPU share).
