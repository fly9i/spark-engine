# spark-engine v0.4.1

Pure-Rust + CUDA 13.5 single-binary release for NVIDIA DGX Spark (GB10, `sm_121` / `sm_121a`) with zero PyTorch / LibTorch / Python runtime dependencies.

## Highlights

- **Fix streaming `<` leak before `<｜DSML｜ calls>` tool calls** (`engine-rs/src/ds41/http/encoding.rs`, `server.rs`): `OutputSplitter::safe_content_len()` now holds back a trailing `<` across speculative chunk boundaries while `!in_dsml` and strips it immediately when `｜DSML｜` arrives, preventing stray `<` characters in SSE tool-call streams while preserving literal `<` comparisons and same-chunk prose.
- **Native SM121 `MXFP4 × MXFP4` Lightning Indexer MMA & compact candidate block indexing** (#20 by @HyacinthLo):
  - 100% lossless (`0 stack / 0 spills`, zero new env switches).
  - Real 3× DGX Spark TP3 (CUDA 13.5, `DS41_PCACHE=0`) E2E gains: **145K cold prefill `10,279 tok/s` (+14.3%)**, **307K cold prefill `9,231 tok/s` (+15.2%, −5.05 s)**, **307K `c1` decode `−9.6%` step time** (`49.60 → 44.83 ms/rd`).
- **Batched `c4` DSpark `chain2` drafting, MTP `WideScope`, and `MT=2 U=2` GEMV register reduction** (#21 by @HyacinthLo):
  - `+12 / -8` lines, L0 bit-exact (`25/25` greedy parity), `166 → 106` regs (`0 spills`), zero new env switches.
  - Real 3× DGX Spark TP3 (CUDA 13.5, `DS41_GLOBAL_LOOKUP=0`) E2E gains: **`structured c4` `291.5 → 316.8 tok/s` (+8.7%)**, **`code c4` `208.7 → 219.9 tok/s` (+5.4%)**, **`zh_prose c4` `123.1 → 127.0 tok/s` (+3.2%)**, zero `c1` regression.
- **Fix `cargo test --release` static archive linking** (#18 by @HyacinthLo): merges C++ shim and CUDA kernel objects into a single static archive in `engine-rs/build.rs`.

## Verification
- `cargo test --release` passes **50/50** unit tests (including `dsml_leading_angle_bracket_never_leaks_across_stream_chunks` and `mxf4_indexer_and_compact_cand_bitwise_exact`).
- Verified live on 3× NVIDIA DGX Spark (CUDA 13.5, `DeepSeek-V4.1-Flash-1214`).
