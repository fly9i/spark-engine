# TP2 Expert Cache Pre-Warm Seeds

Read-only initial hot-expert hit histograms (60 KiB each: 40 layers × 384 routed experts × `u32`, TP-rank independent) for DeepSeek-V4.1-Flash TP2 (`DS41_EXPERT_CACHE=1`).

- **`hot_experts_1017.bin`**: Initial pre-warm seed for `DeepSeek-V4.1-Flash-1017` (`DS41_WEIGHTS=1017`).
- **How it works**: On TP2 startup, `start-ds41.sh` copies this read-only seed to `$shards/rank{0,1}/hot_experts.bin` **only if the local file does not yet exist**, so first-time deployments start at ~96% cache hit rate immediately instead of falling back to cold balanced pre-warming (~82–86%).
- **Runtime behavior**: The engine adapts and persists only the local copy under `$shards/rank*/hot_experts.bin`; this seed file is never modified at runtime. Offline validation (`ds41-golden`) automatically suppresses saving (`DS41_EXPERT_HOT_SAVE=0`) so diagnostic runs never pollute production hot lists.
