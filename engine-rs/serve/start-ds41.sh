#!/usr/bin/env bash
# DeepSeek-V4.1-Flash on two or three DGX Sparks (pure-Rust + CUDA 13.5 single-binary full stack:
# `spark-engine ds41-serve` + `spark-engine ds41-http`, zero Python / zero LibTorch).
# Default TP3; `start-ds41.sh 2` or `SPARK_TP_WORLD=2` runs TP2 with built-in S2 cold-expert cache.
# Logs: /tmp/spark-ds41-rank<r>.log (rotated .1-.5 on rank 0), /tmp/spark-ds41-front.log (rotated .1-.5).
set -euo pipefail
unset LD_PRELOAD LD_LIBRARY_PATH LIBTORCH
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

# Fail before stopping an active server if retired options remain in the environment.
retired=(DS41_WEIGHTS DS41_PROMPT_LOG_DIR DS41_HC_TF32 DS41_WO_A_ACT DS41_TURN_TOKEN DS41_INV_CNT DS41_DEBUG_ROWS)
for key in "${retired[@]}"; do
  if [[ -v $key ]]; then echo "unsupported serving option: $key" >&2; exit 2; fi
done
if [[ -v DS41_STRICT_PREFIX && ! ${DS41_STRICT_PREFIX:-} =~ ^[01]$ ]]; then
  echo "DS41_STRICT_PREFIX must be 0 or 1" >&2
  exit 2
fi

world=${1:-${SPARK_TP_WORLD:-${DS41_WORLD:-3}}}
[[ $world == 2 || $world == 3 ]] || { echo "SPARK_TP_WORLD / DS41_WORLD must be 2 or 3 (got $world)" >&2; exit 1; }

ckpt=${DS41_CKPT:?}
: "${DS41_MODEL_NAME:=DeepSeek-V4.1-Flash-1214}"
socket=/tmp/spark-ds41.sock

overrides=()
for name in DS41_VISION DS41_PCACHE DS41_STRICT_PREFIX DS41_1214_ASSETS DS41_ENGRAM_SCALES DS41_LEGACY_PROFILE DS41_SERVE_CAP DS41_GLOBAL_LOOKUP DS41_MIX_DECODE_SHARE DS41_EXPERT_HOT_SAVE; do
  if [[ -n ${!name:-} ]]; then overrides+=("$name=${!name}"); fi
done
if [[ -n ${DS41_SERVE_EXTRA_ENV:-} ]]; then
  read -r -a extra_env <<< "$DS41_SERVE_EXTRA_ENV"
  for kv in "${extra_env[@]}"; do
    for key in "${retired[@]}"; do
      if [[ ${kv%%=*} == "$key" ]]; then echo "unsupported serving option: $key" >&2; exit 2; fi
    done
  done
  overrides+=("${extra_env[@]}")
fi

bash "$here/stop-ds41.sh" > /dev/null 2>&1 || true
need_nodes "$world"
wait_memory "$world"

launches=()
for ((r = world - 1; r >= 1; r--)); do
  printf -v worker_cmd '%q ' env "SPARK_ENV=$SPARK_ENV" nohup bash "$here/ds41-rank.sh" \
    "$r" /tmp/spark-ds41-unused.sock "${MASTERS[$r]}" "$world" "${overrides[@]}"
  ssh "${ssho[@]}" "${WORKERS[$r]}" "$worker_cmd > /tmp/spark-ds41-rank$r.log 2>&1 < /dev/null &" &
  launches+=($!)
done

# Rotate previous rank0 / frontend logs (keep last 5) so production history is preserved across restarts.
for lf in /tmp/spark-ds41-rank0.log /tmp/spark-ds41-front.log; do
  if [[ -f "$lf" ]]; then
    for k in 4 3 2 1; do [[ -f "${lf}.${k}" ]] && mv -f "${lf}.${k}" "${lf}.$((k+1))"; done
    mv -f "$lf" "${lf}.1"
  fi
done

nohup bash "$here/ds41-rank.sh" 0 "$socket" "${MASTERS[0]}" "$world" "${overrides[@]}" > /tmp/spark-ds41-rank0.log 2>&1 < /dev/null &
wait "${launches[@]}"

ready=/tmp/spark-ds41-ready.$SPARK_PORT; rm -f "$ready"
vision=$([[ ${DS41_VISION:-1} == 1 ]] && echo on || echo off)
nohup "${SPARK_BIN:?}" ds41-http --socket "$socket" --model-dir "$ckpt" \
  --port "$SPARK_PORT" --model-name "$DS41_MODEL_NAME" --vision "$vision" \
  --canvas-dir /dev/shm/spark-ds41-mm --ready-file "$ready" > /tmp/spark-ds41-front.log 2>&1 < /dev/null &

echo "engine loading (TP$world, ~10-16 s on fast NVMe)..."
started=$(date +%s)
until grep -q "\[ds41-serve\] ready" /tmp/spark-ds41-rank0.log 2>/dev/null; do
  if (( $(date +%s) - started > 45 )) && ! pgrep -f "[d]s41-serve .* $socket" > /dev/null; then
    echo "rank 0 exited; see /tmp/spark-ds41-rank0.log" >&2
    bash "$here/stop-ds41.sh" "$world" > /dev/null 2>&1 || true
    exit 1
  fi
  if (( $(date +%s) - started > 1200 )); then
    echo "timeout waiting for rank 0" >&2
    bash "$here/stop-ds41.sh" "$world" > /dev/null 2>&1 || true
    exit 1
  fi
  sleep 0.1
done
cap=$(grep -o "\[ds41-serve\] ready on .* (max context [0-9]*)" /tmp/spark-ds41-rank0.log | grep -o "[0-9]*)" | tr -d ')')
echo "$cap" > "$ready.tmp" && mv "$ready.tmp" "$ready"
for _ in $(seq 600); do [[ $(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$SPARK_PORT/health") == 200 ]] && break; sleep 0.05; done
curl -sf "http://127.0.0.1:$SPARK_PORT/health" > /dev/null || { echo "front end not healthy; see /tmp/spark-ds41-front.log" >&2; bash "$here/stop-ds41.sh" "$world" > /dev/null 2>&1 || true; exit 1; }
compact_nodes "$world"
echo "TP$world serving -> http://$(hostname -I | awk '{print $1}'):$SPARK_PORT/v1 (max context $cap tokens)"
