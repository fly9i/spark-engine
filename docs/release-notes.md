# spark-engine v0.4.3

Pure-Rust + CUDA 13.5 single-binary release for NVIDIA DGX Spark (GB10, `sm_121` / `sm_121a`) with zero PyTorch / LibTorch / Python runtime dependencies.

## Highlights

### 1. Fix Long-Running Decode Throughput Regression (`GlobalLookupRing` Full-Window Rebuild) & Persistent Engram RPC Workers
- **Root cause fixed (`engine-rs/src/ds41/lookup.rs`)**: once `GlobalLookupRing` filled its 65,536-token capacity after serving sustained traffic, every subsequent decode round called `ring.drain(..drop_n)`, shifting the leading tokens and invalidating `HistoryIndex::head_fingerprint`. This caused all TP ranks to clear and rebuild both 65,536-token `map3`/`map6` hash tables (~11.4 ms/round + cross-rank sync jitter) on every single decode step, degrading long-running decode throughput by ~20%–28%.
- Replaced head-draining `GlobalLookupRing` with **monotonic absolute coordinates + lazy 2× compaction** (exact bit-for-bit parity on the trailing 65,536-token window): steady-state rolling update + lookup drops from **11.39 ms/rd → 0.57 µs/rd (20,000× faster)**, restoring full TP3 decode throughput (`prose c1` **84.1 tok/s** / `40.48 ms/rd`, `structured c1` **155.1 tok/s** / `51.33 ms/rd`, `code c1` **124.8 tok/s** / `53.55 ms/rd`, `c4` **110.2 / 314.0 / 217.3 tok/s**).
- **Zero-spawn distributed Engram peer RPC (`engine-rs/src/ds41/engram_dist.rs`)**: replaced per-gather `std::thread::scope` OS thread creation (`clone3`) on decode cold misses with persistent per-peer RPC worker threads (plus zero-switch inline dispatch for single-peer misses).

### 2. Full `vllm:*` `/metrics` Parity (#22) & TP2 Streaming `expert_cache` / `io_uring` Cancel / `WAIT_SPLIT` (#23)
- Added `engine-rs/src/ds41/http/metrics.rs` restoring full Prometheus `vllm:*` counters/histograms and `glm53_*` engine gauges across `/v1/chat/completions` and `/v1/completions` (#22).
- Upgraded TP2 `expert_cache.rs` and `shim/ds41_uring.cpp` with deterministic preallocation, streaming `>= 8` micro-batch completion, adaptive short/medium prefill scan gating, `IORING_OP_ASYNC_CANCEL`, and `SPARK_RDMA_ARN_WAIT_SPLIT=1` in shared serve defaults (#23).

### 3. Monotonic SSE Keepalives, Disconnect Detection & `ds41-http` CLI/Streaming Fixes (#24)
- Added monotonic-clock SSE keepalive pings (`: ping\n\n`) and 1s disconnect polling across quiet prefills and long buffered DSML tool-call streams without leaking partial arguments or sending redundant pings on active text streams (#24).
- Added early `-h`/`--help` handling and `--host` binding to `ds41-http`, and ensured streaming `/v1/completions` flushes trailing bytes and emits a final non-empty `finish_reason` chunk (with `stream_options.include_usage` support).

## Verification
- `cargo test --release` passes **72/72** unit tests (including `global_lookup_ring_rolling_full_window_is_exact_and_o1` verifying bit-exact equivalence across full-window rolling & lazy compaction at `0.57 µs/rd`, and `loopback_peer_rpc_matches_raw_table_bitwise` exercising persistent peer RPC workers).
- Verified live on 3× NVIDIA DGX Spark (TP3, CUDA 13.5): `serve_test` 9/9 passed, `decode_bench` c1 `84.1 / 155.1 / 124.8 tok/s` and c4 `110.2 / 314.0 / 217.3 tok/s`.
