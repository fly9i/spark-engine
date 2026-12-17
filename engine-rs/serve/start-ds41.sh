#!/usr/bin/env bash
# DeepSeek-V4.1-Flash on two or three DGX Sparks (DS41_WORLD=3 default; `start-ds41.sh 2` or DS41_WORLD=2 runs TP2 with
# cold-expert NVMe S2 caching + 1M in-RAM KV): ranks 1.. on SPARK_WORKERS (ssh), rank 0 here, OpenAI-compatible front
# end on $SPARK_PORT. Both modes share the same binary; each rank loads its pre-split shard ($DS41_SHARDS/rank<r> or
# $DS41_SHARDS_TP2/rank<r>, docs/ds41.md). Logs: /tmp/spark-ds41-rank<r>.log (on each node), /tmp/spark-ds41-front.log.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
world=${1:-${DS41_WORLD:-3}}   # an argument wins over spark.env
[[ $world == 2 || $world == 3 ]] || { echo "DS41_WORLD must be 2 or 3 (got $world)" >&2; exit 1; }
# Keep custom API aliases. Infer only the official directory names.
ckpt=${DS41_CKPT:?}
if [[ ${ckpt%/} == */DeepSeek-V4.1-Flash-1214 ]]; then
  : "${DS41_MODEL_NAME:=DeepSeek-V4.1-Flash-1214}"
fi
socket=/tmp/spark-ds41.sock
bash "$here/stop-ds41.sh" > /dev/null 2>&1 || true
need_nodes "$world"
wait_memory "$world"
# worker ranks start together, then rank 0, then the front end, which loads while the engine does and listens once the
# ready file holds the context limit
# (wait only for the ssh launches: rank 0 is a job of this shell too and runs until stopped, so a bare `wait`
# never returned and the front end was never started)
# Workers source their own spark.env. Keep explicit tuning values from the launcher
# consistent across ranks, including the two semicolon-separated calibration pairs.
tuning=()
for name in DS41_BATCH_INVARIANT DS41_SPEC_COST DS41_SPEC_CALIB DS41_SPEC_MAX_BATCH DS41_SPEC_MAX_ROWS \
    DS41_CHAIN2_MIN_P DS41_CHAIN2_MAX_D DS41_CHAIN2_CONF_BIAS DS41_CHAIN2_MAX_BATCH \
    DS41_MOE_AR_B16 DS41_GLOBAL_LOOKUP DS41_GEMV32 DS41_HC32 DS41_WOA_DIRECT_Q8 \
    DS41_EXPERT_S3FIFO DS41_EXPERT_LAYER_PROT DS41_EXPERT_ENERGY_LFU DS41_EXPERT_ADAPT_PF \
    DS41_EXPERT_EARLY_L0 DS41_EXPERT_PREFETCH_ENERGY DS41_EXPERT_PREFILL_PF DS41_EXPERT_CACHE_HEADROOM_GB \
    DS41_EXPERT_STAGED_L2 DS41_EXPERT_EARLY_PF \
    DS41_PREFILL_CHUNK DS41_PREFILL_CHUNK_IDLE DS41_MIX_DECODE_SHARE DS41_WARM_DEFER; do
  if [[ -n ${!name:-} ]]; then tuning+=("$name=${!name}"); fi
done
launches=()
for ((r = world - 1; r >= 1; r--)); do
  printf -v worker_cmd '%q ' env "SPARK_ENV=$SPARK_ENV" nohup bash "$here/ds41-rank.sh" \
    "$r" /tmp/spark-ds41-unused.sock "${MASTERS[$r]}" "$world" "${tuning[@]}"
  ssh "${ssho[@]}" "${WORKERS[$r]}" "$worker_cmd > /tmp/spark-ds41-rank$r.log 2>&1 < /dev/null &" &
  launches+=($!)
done
rm -f /tmp/spark-ds41-rank0.log
nohup bash "$here/ds41-rank.sh" 0 "$socket" "${MASTERS[0]}" "$world" "${tuning[@]}" > /tmp/spark-ds41-rank0.log 2>&1 < /dev/null &
wait "${launches[@]}"
ready=/tmp/spark-ds41-ready.$SPARK_PORT; rm -f "$ready"
vision=$([[ ${DS41_VISION:-1} == 1 ]] && echo on || echo off)
GLM53_SERVE_MAX_SEQS=${DS41_SERVE_STORES:-4} nohup "$py" "$here/ds41_server.py" --socket "$socket" --model-dir "${DS41_CKPT:?}" \
  --port "$SPARK_PORT" --model-name "${DS41_MODEL_NAME:-DeepSeek-V4.1-Flash-1017}" --vision "$vision" \
  --canvas-dir /dev/shm/spark-ds41-mm --ready-file "$ready" > /tmp/spark-ds41-front.log 2>&1 &
echo "engine loading (TP$world, about 20 s with the shards on a fast NVMe)..."
started=$(date +%s)
until grep -q "\[ds41-serve\] ready" /tmp/spark-ds41-rank0.log 2>/dev/null; do
  if (( $(date +%s) - started > 45 )) && ! pgrep -f "[d]s41-serve .* $socket" > /dev/null; then
    echo "rank 0 exited, see /tmp/spark-ds41-rank0.log" >&2
    bash "$here/stop-ds41.sh" > /dev/null 2>&1 || true; exit 1; fi
  if (( $(date +%s) - started > 1200 )); then
    echo "timeout, see /tmp/spark-ds41-rank*.log" >&2
    bash "$here/stop-ds41.sh" > /dev/null 2>&1 || true; exit 1; fi
  sleep 0.1
done
# the engine sizes one shared KV pool from the memory left after its warm-up and reports the longest request it can take
cap=$(grep -o "\[ds41-serve\] ready on .* (max context [0-9]*)" /tmp/spark-ds41-rank0.log | grep -o "[0-9]*)" | tr -d ')')
echo "$cap" > "$ready.tmp" && mv "$ready.tmp" "$ready"
for _ in $(seq 600); do [[ $(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$SPARK_PORT/health") == 200 ]] && break; sleep 0.05; done
curl -sf "http://127.0.0.1:$SPARK_PORT/health" > /dev/null || { echo "front end not healthy, see /tmp/spark-ds41-front.log" >&2; bash "$here/stop-ds41.sh" > /dev/null 2>&1 || true; exit 1; }
compact_nodes "$world"
echo "DeepSeek-V4.1-Flash ready (TP$world, max context $cap): http://$(hostname -I | awk '{print $1}'):$SPARK_PORT/v1"
