#!/usr/bin/env bash
# One engine rank of the DeepSeek-V4.1-Flash server (two or three DGX Sparks).
# Usage: ds41-rank.sh RANK SOCKET MASTER_ADDR [WORLD] [KEY=VAL ...]
# Per-topology defaults are built into `spark-engine` (`src/ds41/profile.rs`),
# layered with the verified pure-code 1214 lossless profile (`profiles/ds41-1214*.env`)
# unless DS41_1214_ASSETS is set or DS41_LEGACY_PROFILE=1.
set -euo pipefail
for v in ${!GLM53_@}; do unset "$v"; done
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
rank=${1:?rank 0, 1 or 2}; socket=${2:?socket path}; master=${3:?address of rank 0}; world=${4:-${SPARK_TP_WORLD:-${DS41_WORLD:-3}}}
[[ $world == 2 || $world == 3 ]] || { echo "SPARK_TP_WORLD / DS41_WORLD must be 2 or 3 (got $world)" >&2; exit 1; }

# Forward explicit operational or diagnostic overrides passed by start-ds41.sh.
for setting in "${@:5}"; do
  [[ $setting =~ ^(DS41|SPARK)_[A-Z0-9_]+= ]] || { echo "invalid setting: $setting" >&2; exit 2; }
  export "$setting"
done

[[ -f "$SPARK_HOME/scripts/env.sh" ]] && source "$SPARK_HOME/scripts/env.sh"
export SPARK_TP_RANK=$rank SPARK_TP_WORLD=$world SPARK_MASTER_ADDR=$master SPARK_MASTER_PORT=${SPARK_MASTER_PORT:-${DS41_MASTER_PORT:-29961}}

if [[ $world == 2 ]]; then
  shards=${DS41_SHARDS_TP2:-${DS41_SHARDS:?}}
  # First-deploy hot-list seeding: copy read-only 60 KiB seed if local hot_experts.bin is missing.
  seed_hot=${DS41_HOT_SEED:-$here/seed/hot_experts_1214.bin}
  if [[ -f "$seed_hot" && ! -f "$shards/rank$rank/hot_experts.bin" ]]; then
    cp "$seed_hot" "$shards/rank$rank/hot_experts.bin" 2>/dev/null || true
  fi
else
  shards=${DS41_SHARDS:?}
fi

# Transport profile (RoCE RDMA all-reduce, NCCL off).
if [[ -f "$here/../profiles/tp${world}-rdma.env" ]]; then
  set -a; source "$here/../profiles/tp${world}-rdma.env"; set +a
fi

# Verified pure-code 1214 lossless profile (explicit spark.env / CLI overrides always win).
if [[ -z ${DS41_1214_ASSETS:-} && ${DS41_LEGACY_PROFILE:-0} != 1 ]]; then
  if [[ -z ${DS41_TOKENIZER:-} && -n ${DS41_CKPT:-} && -f "$DS41_CKPT/tokenizer.json" ]]; then
    export DS41_TOKENIZER="$DS41_CKPT/tokenizer.json"
  fi
  for pf in "$here/../profiles/ds41-1214.env" "$here/../profiles/ds41-1214-tp${world}.env"; do
    if [[ -f "$pf" ]]; then
      set -a; source "$pf"; set +a
    fi
  done
fi

# Optional conditional clamp abliteration (off by default in OSS; see docs/abliteration.md).
if [[ -n ${DS41_ABLATE_CLAMP:-} ]]; then
  export SPARK_ABLATE_CLAMP=$DS41_ABLATE_CLAMP
  export SPARK_ABLATE_CLAMP_MIN=${DS41_ABLATE_MIN:-15}
fi

# glibc malloc hygiene: return freed prefill scratch arenas promptly to unified memory.
if [[ ${DS41_MALLOC_TUNE:-1} == 1 ]]; then
  export GLIBC_TUNABLES=glibc.malloc.mmap_threshold=1048576:glibc.malloc.trim_threshold=33554432:glibc.malloc.arena_max=8
fi
export CUBLAS_WORKSPACE_CONFIG=:16:8

exec "${SPARK_BIN:?}" ds41-serve "$shards/rank$rank" "$socket" "${DS41_ENGRAM_HASH:?}"
