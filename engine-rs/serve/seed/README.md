# TP2 Expert Cache Pre-Warm Seeds

Read-only initial hot-expert hit histograms (60 KiB each: 40 layers × 384 routed experts × `u32`, TP-rank independent) for DeepSeek-V4.1-Flash TP2 (`DS41_EXPERT_CACHE=1`).

- **`hot_experts_1214.bin`**: Default initial pre-warm seed for `DeepSeek-V4.1-Flash-1214` (`DS41_WEIGHTS=1214`, achieves ~96.53% cache hit rate on ~10,647 slots immediately on startup).
- **`hot_experts_1017.bin`**: Initial pre-warm seed for `DeepSeek-V4.1-Flash-1017` (`DS41_WEIGHTS=1017`).
- **How it works**: On TP2 startup, `start-ds41.sh` copies the matching read-only seed to `$shards/rank{0,1}/hot_experts.bin` **only if the local file does not yet exist**, so first-time deployments start hot immediately instead of falling back to cold balanced pre-warming (~82–86%).
- **Runtime behavior**: The engine adapts and persists only the local copy under `$shards/rank*/hot_experts.bin`; seed files are never modified at runtime. Under `DS41_EXPERT_SCAN_RESIST=1` (default), long prefill scans do not increment `key_hits`, preventing cold prefill traffic from flattening the persisted hot list. Offline validation (`ds41-golden`) automatically suppresses saving (`DS41_EXPERT_HOT_SAVE=0`).
