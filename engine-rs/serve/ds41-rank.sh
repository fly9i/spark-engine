#!/usr/bin/env bash
# One engine rank of the DeepSeek-V4.1-Flash server (two or three DGX Sparks). Usage: ds41-rank.sh RANK SOCKET MASTER_ADDR [WORLD]
# Every rank reads the same spark.env, so all ranks run with the same DS41_* settings (the prefix cache requires it).
set -euo pipefail
for v in ${!GLM53_@}; do unset "$v"; done
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
rank=${1:?rank 0, 1 or 2}; socket=${2:?socket path}; master=${3:?address of rank 0}; world=${4:-${DS41_WORLD:-3}}
[[ $world == 2 || $world == 3 ]] || { echo "DS41_WORLD must be 2 or 3 (got $world)" >&2; exit 1; }
# The launcher forwards explicit numeric tuning overrides after each rank loads spark.env.
for setting in "${@:5}"; do
  [[ $setting =~ ^DS41_[A-Z0-9_]+= ]] || { echo "invalid DS41 setting" >&2; exit 2; }
  export "$setting"
done
export SPARK_PYTHON=$py
source "$SPARK_HOME/scripts/env.sh"
export GLM53_TP_RANK=$rank GLM53_TP_WORLD=$world GLM53_MASTER_ADDR=$master GLM53_MASTER_PORT=${DS41_MASTER_PORT:-29961}
# TP2 mode enables cold-expert NVMe S2 streaming cache + split prefill/verify + 1M KV headroom by default;
# TP3 keeps all routed experts RAM-resident unless DS41_EXPERT_CACHE=1 is explicitly set in spark.env.
if [[ $world == 2 ]]; then
  shards=${DS41_SHARDS_TP2:-${DS41_SHARDS:?}}
  # First-deploy hot-list seeding: copy read-only 60 KiB seed if local hot_experts.bin is missing
  seed_hot=${DS41_HOT_SEED:-}
  ckpt=${DS41_CKPT:-}
  if [[ -z "$seed_hot" && ${ckpt%/} == */DeepSeek-V4.1-Flash-1214 ]]; then
    seed_hot=$here/seed/hot_experts_1214.bin
  elif [[ -z "$seed_hot" && ${ckpt%/} == */DeepSeek-V4.1-Flash-1017 ]]; then
    seed_hot=$here/seed/hot_experts_1017.bin
  fi
  if [[ -f "$seed_hot" && ! -f "$shards/rank$rank/hot_experts.bin" ]]; then
    cp "$seed_hot" "$shards/rank$rank/hot_experts.bin" 2>/dev/null || true
  fi
  # TP2 optimal defaults (see engine-rs/serve/ds41-tp2.env.example):
  # lossless S2 expert cache (~69.3% resident, ~10,647 hot slots) + packed FP4 KV + rank1 vision offload
  # + hybrid io_uring+pread + S3-FIFO/AdapMoE/ExpertFlow/Early-L0/Ordered/Scan-PF/Split-Verify
  # + BF16 AR + direct MXFP8 wo_a + MXFP4 drafter (Markov + MTP main_proj) + guarded prefill workspace retention
  spec_calib_def='1.04,0.11;1.10,0.11'
  if [[ ${ckpt%/} == */DeepSeek-V4.1-Flash-1017 ]]; then spec_calib_def='1.165,0.085;0.90,0.05'; fi
  export DS41_EXPERT_CACHE=${DS41_EXPERT_CACHE:-1} \
    DS41_EXPERT_CACHE_S2=${DS41_EXPERT_CACHE_S2:-1} \
    DS41_EXPERT_IO_URING=${DS41_EXPERT_IO_URING:-1} \
    DS41_EXPERT_COACT=${DS41_EXPERT_COACT:-0} \
    DS41_EXPERT_PREFETCH=${DS41_EXPERT_PREFETCH:-1} \
    DS41_EXPERT_PREFETCH_K1=${DS41_EXPERT_PREFETCH_K1:-3} \
    DS41_EXPERT_PREFETCH_KV=${DS41_EXPERT_PREFETCH_KV:-4} \
    DS41_EXPERT_PREFETCH_S1=${DS41_EXPERT_PREFETCH_S1:-1} \
    DS41_EXPERT_PREFETCH_S2=${DS41_EXPERT_PREFETCH_S2:-0} \
    DS41_EXPERT_PREFETCH_L2=${DS41_EXPERT_PREFETCH_L2:-0} \
    DS41_EXPERT_PREFETCH_L2_IDLE=${DS41_EXPERT_PREFETCH_L2_IDLE:-0} \
    DS41_EXPERT_PREFETCH_L0=${DS41_EXPERT_PREFETCH_L0:-1} \
    DS41_EXPERT_SCAN_RESIST=${DS41_EXPERT_SCAN_RESIST:-1} \
    DS41_EXPERT_PREFETCH_MIN_W=${DS41_EXPERT_PREFETCH_MIN_W:-0.12} \
    DS41_EXPERT_PREFETCH_RANK_CAP=${DS41_EXPERT_PREFETCH_RANK_CAP:-4} \
    DS41_EXPERT_PIECE_KB=${DS41_EXPERT_PIECE_KB:-1024} \
    DS41_EXPERT_SPLIT_PREFILL=${DS41_EXPERT_SPLIT_PREFILL:-1} \
    DS41_EXPERT_SPLIT_VERIFY=${DS41_EXPERT_SPLIT_VERIFY:-1} \
    DS41_CACHE_MID_GRAPH=${DS41_CACHE_MID_GRAPH:-0} \
    DS41_EXPERT_IO_THREADS=${DS41_EXPERT_IO_THREADS:-16} \
    DS41_EXPERT_CACHE_HEADROOM_GB=${DS41_EXPERT_CACHE_HEADROOM_GB:-9.0} \
    DS41_SPEC_COST=${DS41_SPEC_COST:-41.5,2.0,5.3} \
    DS41_SPEC_CALIB=${DS41_SPEC_CALIB:-$spec_calib_def} \
    DS41_CHAIN2_MIN_P=${DS41_CHAIN2_MIN_P:-0.78} \
    DS41_CHAIN2_MAX_D=${DS41_CHAIN2_MAX_D:-8} \
    DS41_CHAIN2_MAX_BATCH=${DS41_CHAIN2_MAX_BATCH:-2} \
    DS41_CHAIN2_CONF_BIAS=${DS41_CHAIN2_CONF_BIAS:-1.0,1.0,0.0} \
    DS41_MARKOV_FP4=${DS41_MARKOV_FP4:-1} \
    DS41_MTP_MAIN_PROJ_FP4=${DS41_MTP_MAIN_PROJ_FP4:-1} \
    DS41_WOA_DIRECT_Q8=${DS41_WOA_DIRECT_Q8:-1} \
    DS41_SERVE_STORES=${DS41_SERVE_STORES:-4} \
    DS41_KV_TOKENS=${DS41_KV_TOKENS:-1100000}
else
  shards=${DS41_SHARDS:?}
  ckpt=${DS41_CKPT:-}
  spec_calib_def='1.04,0.11;1.10,0.11'
  if [[ ${ckpt%/} == */DeepSeek-V4.1-Flash-1017 ]]; then spec_calib_def='1.165,0.085;0.90,0.05'; fi
  # TP3 optimal defaults (see engine-rs/serve/ds41-tp3.env.example):
  # 100% RAM-resident routed experts + packed FP4 KV (3.0M pool, ~2.69 GiB/rank)
  # + 8-way concurrency with 64-row batch-invariant speculative verify
  # + early Engram overlap + guarded prefill workspace retention + direct MXFP8 wo_a
  export DS41_KV_TOKENS=${DS41_KV_TOKENS:-3000000} \
    DS41_SERVE_STORES=${DS41_SERVE_STORES:-8} \
    DS41_SPEC_MAX_BATCH=${DS41_SPEC_MAX_BATCH:-8} \
    DS41_INV_ROWS=${DS41_INV_ROWS:-64} \
    DS41_SPEC_ROW_STEP_MS=${DS41_SPEC_ROW_STEP_MS:-12} \
    DS41_SPEC_COST=${DS41_SPEC_COST:-28.0,1.0,2.8} \
    DS41_SPEC_CALIB=${DS41_SPEC_CALIB:-$spec_calib_def} \
    DS41_CHAIN2_MIN_P=${DS41_CHAIN2_MIN_P:-0.82} \
    DS41_CHAIN2_MAX_D=${DS41_CHAIN2_MAX_D:-10} \
    DS41_CHAIN2_MAX_BATCH=${DS41_CHAIN2_MAX_BATCH:-2} \
    DS41_CHAIN2_CONF_BIAS=${DS41_CHAIN2_CONF_BIAS:-1.0,1.0,0.0} \
    DS41_ENGRAM_EARLY=${DS41_ENGRAM_EARLY:-1} \
    DS41_WOA_DIRECT_Q8=${DS41_WOA_DIRECT_Q8:-1}
fi
# transport: every collective goes over the engine's N-way RDMA (subnet-paired links); no NCCL group (GLM53_TP_NCCL=0:
# the ranks meet at rank 0's TCP store over the direct links). GLM53_TP_NCCL=1 (debugging) needs SPARK_TP3_IFNAME.
export GLM53_TP_NCCL=${GLM53_TP_NCCL:-0} NCCL_IB_DISABLE=1 GLM53_RDMA_ARN_INIT=1 GLM53_RDMA_AR=1
if [[ -n ${SPARK_TP3_IFNAME:-} ]]; then export NCCL_SOCKET_IFNAME=$SPARK_TP3_IFNAME; fi
# prefill: RDMA row reduce-scatter / all-gather depth 12 in flight, highest-priority comm stream,
# MoE down-projection output buffer up to 2048 MiB, BF16 MoE down-pair intermediate for prefill (R>64),
# and guarded prefill workspace retention on both TP2 and TP3.
export GLM53_RDMA_ARN_ROWS_PIPE=${GLM53_RDMA_ARN_ROWS_PIPE:-12} GLM53_COMM_STREAM_PRIO=${GLM53_COMM_STREAM_PRIO:-1} \
  DS41_MOE_OUT_MB=${DS41_MOE_OUT_MB:-2048} DS41_MOE_PAIR_BF16=${DS41_MOE_PAIR_BF16:-1} \
  DS41_MEM_KEEP_PREFILL=${DS41_MEM_KEEP_PREFILL:-1}
# serving: TP3 defaults to 8 concurrent sequences (TP2: 4), DSpark speculative decoding, NVMe prefix cache,
# image input (TP3 on rank 0; TP2 offloads automatically to rank 1), batch-invariant math,
# io_uring Engram gather, and O(1) lookup fastpath (both default on in binary).
# DS41_SPEC_TREE=0 (default): single-chain speculative verify; set DS41_SPEC_TREE=1 to enable top-2 tree branching.
export DS41_MTP=${DS41_MTP:-1} DS41_SPEC=${DS41_SPEC:-1} \
  DS41_BATCH_INVARIANT=${DS41_BATCH_INVARIANT:-1} DS41_SPEC_TREE=${DS41_SPEC_TREE:-0} \
  DS41_PCACHE=${DS41_PCACHE:-1} \
  DS41_VISION=${DS41_VISION:-1} DS41_PCACHE_DIR=${DS41_PCACHE_DIR:-$SPARK_HOME/var/ds41-prefix-cache}
export CUBLAS_WORKSPACE_CONFIG=:16:8 GLM53_GRAPH_SHARED_WS=1
# host memory: after the warm-up the checkpoint's file pages are dropped from the process and glibc's free pages returned;
# glibc malloc gets fixed mmap / trim thresholds and at most 8 arenas (by default each prefill chunk's ~100 MiB of engram
# buffers stayed in the arenas when freed and host RSS grew by GBs). DS41_MALLOC_TUNE=0: glibc defaults.
export GLM53_RELEASE_FILE_CACHE=${DS41_RELEASE_FILE_CACHE:-1} GLM53_HOST_TRIM=${DS41_HOST_TRIM:-1}
[[ ${DS41_MALLOC_TUNE:-1} == 1 ]] && export GLIBC_TUNABLES=glibc.malloc.mmap_threshold=1048576:glibc.malloc.trim_threshold=33554432:glibc.malloc.arena_max=8
# optional conditional-clamp ablation (off unless DS41_ABLATE_CLAMP names a calibration file; docs/abliteration.md)
ablate_min_def=12
if [[ ${ckpt%/} == */DeepSeek-V4.1-Flash-1214 ]]; then ablate_min_def=15; fi
export SPARK_ABLATE_CLAMP=${DS41_ABLATE_CLAMP:-} SPARK_ABLATE_CLAMP_MIN=${DS41_ABLATE_MIN:-$ablate_min_def}
export CUDA_VISIBLE_DEVICES=0
for kv in ${DS41_EXTRA_ENV:-}; do export "$kv"; done   # diagnostics / overrides, e.g. DS41_EXTRA_ENV="DS41_STEP_STATS=1"
[[ $DS41_PCACHE == 0 ]] || mkdir -p "$DS41_PCACHE_DIR"
cd "$SPARK_HOME"
exec "$SPARK_BIN" ds41-serve "$shards/rank$rank" "$socket" "${DS41_ENGRAM_HASH:?}"
