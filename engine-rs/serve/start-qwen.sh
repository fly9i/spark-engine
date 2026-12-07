#!/usr/bin/env bash
# One DGX Spark: engine `spark-engine qwen-serve` + OpenAI-compatible front end on $SPARK_PORT, and a memory guard that
# stops the engine if MemAvailable falls below QWEN_MEMGUARD_GIB (default 8; unified memory exhaustion can hang a GB10).
#   start-qwen.sh          Qwen3.8-Flash-Next (QWEN_MODEL, front end qwen_server.py)
#   start-qwen.sh qwen4    Qwen4-35B-A3B (QWEN4_MODEL, front end qwen4_server.py; start-qwen4.sh runs this)
# Files: /tmp/spark-<qwen|qwen4>{.sock,-engine.log,-front.log,-engine.pid,-front.pid,-guard.pid,-memguard.log}.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
kind=${1:-qwen}
case $kind in
  qwen)
    model=$QWEN_MODEL; front=qwen_server.py; label=Qwen3.8-Flash-Next; front_args=()
    export QWEN_ASSETS=${QWEN_ASSETS:-$SPARK_HOME/assets/qwen38}
    early=${QWEN_FRONT_EARLY:-0} ;;
  qwen4)
    model=${QWEN4_MODEL:?set QWEN4_MODEL in spark.env (the official Qwen4-35B-A3B-FP8 directory or an assembled recipe directory)}
    front=qwen4_server.py; label=${QWEN4_MODEL_NAME:-Qwen4-35B-A3B}
    # the draft head's sub-vocabulary (draft_vocab_65536.json, counted on Qwen4 output); spark.env's QWEN_ASSETS is Qwen3.8's
    export QWEN_ASSETS=${QWEN4_ASSETS:-$SPARK_HOME/assets/qwen4}
    if ! grep -q '"model_type": *"qwen4_moe"' "$model/config.json" 2> /dev/null; then
      echo "$model is not a Qwen4 (qwen4_moe) checkpoint" >&2; exit 2
    fi
    # the front end tokenizes with the checkpoint's own encoder files (not shipped here)
    for f in encoding_qwen4.py tokenization_qwen4.py tiktoken.model tokenizer_config.json; do
      [[ -f $model/$f ]] || { echo "$model/$f missing (download every file of Qwen/Qwen4-35B-A3B-FP8)" >&2; exit 2; }
    done
    # QWEN4_PLE_NVME=1 keeps the 20.48 GB FP8 PLE n-gram table on NVMe (O_DIRECT on-demand reads; default 0 = GPU resident).
    # Other Qwen4 switches in spark.env (QWEN4_PLE_NVME_IO, QWEN4_FP8_MOE_NOTOT, QWEN4_QSA_DB32, and rollback switches
    # QWEN4_FP8_MOE_V1, QWEN4_GDN_ROWS_V1, QWEN4_GDN_CONV_PREP, QWEN4_PF_FUSE_SPLIT) are exported automatically by common.sh.
    export QWEN4_PLE_NVME=${QWEN4_PLE_NVME:-0}
    # resident: ~57 GB with the official FP8 experts (~38 GB with QWEN4_PLE_NVME=1; ~49 GB with 6-bit expert recipes) plus KV and graphs
    if [[ $QWEN4_PLE_NVME == 1 ]]; then
      min=${QWEN4_MIN_AVAIL_GIB:-50}
    else
      min=${QWEN4_MIN_AVAIL_GIB:-70}
    fi
    avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    (( avail >= min )) || { echo "MemAvailable ${avail} GiB < ${min} GiB: not starting Qwen4 (QWEN4_MIN_AVAIL_GIB)" >&2; exit 2; }
    # speculative decoding (MTP drafts) on by default; QWEN4_SPEC=0: plain batched decode. The front end checks the
    # engine's reported configuration against what is asked here.
    if [[ ${QWEN4_SPEC:-1} == 1 ]]; then export QWEN_MTP=${QWEN_MTP:-1} QWEN4_EXPECT_SPEC=${QWEN4_EXPECT_SPEC:-1}
    else export QWEN_MTP=0 QWEN4_EXPECT_SPEC=${QWEN4_EXPECT_SPEC:-0}; fi
    # the media cache keeps only the /dev/shm canvas files, not a second in-process copy of their pixels
    export MM_CANVAS_DROP=${MM_CANVAS_DROP:-1}
    front_args=(--model-name "$label" --engine-log /tmp/spark-qwen4-engine.log --engine-pid /tmp/spark-qwen4-engine.pid)
    early=${QWEN_FRONT_EARLY:-1} ;;
  *) echo "usage: start-qwen.sh [qwen|qwen4]" >&2; exit 2 ;;
esac
tag=spark-$kind
socket=/tmp/$tag.sock; elog=/tmp/$tag-engine.log; epid=/tmp/$tag-engine.pid; flog=/tmp/$tag-front.log
export QWEN_VISION=${QWEN_VISION:-1}            # vision tower + image/video requests; 0 = text only
# Qwen3.8: only the 4.05 bpw revision ships the tower the engine reads (vision_k6.safetensors); the others start
# text-only. Qwen4: the official tower is in the checkpoint shards (model.visual.* in the index).
if [[ $QWEN_VISION == 1 && ! -f $model/vision_k6.safetensors ]] && ! grep -q '"model.visual.' "$model/model.safetensors.index.json" 2> /dev/null; then
  echo "no vision tower in $model: starting text-only (QWEN_VISION=0)"; export QWEN_VISION=0
fi
vision=$([[ $QWEN_VISION == 1 ]] && echo on || echo off)
bash "$here/stop-qwen.sh" "$kind" > /dev/null 2>&1 || true
rm -f "$elog"
(
  export SPARK_PYTHON=$py; source "$SPARK_HOME/scripts/env.sh"
  exec "$SPARK_BIN" qwen-serve "$model" "$socket"
) > "$elog" 2>&1 &
echo $! > "$epid"
(
  limit=${QWEN_MEMGUARD_GIB:-8}; pid=$(cat "$epid")
  while kill -0 "$pid" 2> /dev/null; do
    a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    if [[ -z $a ]] || (( a < limit )); then
      kill -9 "$pid" 2> /dev/null || true
      echo "$(date '+%F %T') MemAvailable ${a} GiB < ${limit}: stopping $pid" >> "/tmp/$tag-memguard.log" 2> /dev/null || true
      break
    fi
    sleep 0.5
  done
) > /dev/null 2>&1 &
echo $! > "/tmp/$tag-guard.pid"
# QWEN_FRONT_EARLY=1 (Qwen4 default): the front end starts with the engine (imports, tokenizer and encoder self-checks
# overlap the weight load) and listens once the ready file holds the max length (the engine's KV pool - 32);
# 0 = start it after the engine is ready (Qwen3.8 default)
ready=/tmp/$tag-ready.$SPARK_PORT; rm -f "$ready"
start_front() {
  local extra=()
  [[ $early == 1 ]] && extra=(--ready-file "$ready")
  nohup "$py" "$here/$front" --socket "$socket" --model-dir "$model" --port "$SPARK_PORT" --vision "$vision" \
    "${front_args[@]}" "${extra[@]}" > "$flog" 2>&1 &
  fpid=$!
  echo $fpid > "/tmp/$tag-front.pid"
}
[[ $early == 1 ]] && start_front
ok=0
for _ in $(seq 3000); do
  grep -q "ready on" "$elog" 2> /dev/null && { ok=1; break; }
  kill -0 "$(cat "$epid")" 2> /dev/null || { echo "engine exited:"; tail -5 "$elog"; bash "$here/stop-qwen.sh" "$kind" > /dev/null 2>&1 || true; exit 1; }
  sleep 0.1
done
[[ $ok == 1 ]] || { echo "engine startup timed out"; tail -5 "$elog"; bash "$here/stop-qwen.sh" "$kind" > /dev/null 2>&1 || true; exit 1; }
if [[ $early == 1 ]]; then
  pool=$(grep -o 'KV pool [0-9]* tokens' "$elog" | head -1 | grep -o '[0-9]*' || true)
  echo $(( ${pool:-1048576} - 32 )) > "$ready.tmp" && mv "$ready.tmp" "$ready"
else
  start_front
fi
# the Qwen4 front end prints its start-up check ([qwen4] lines: engine, weights, KV, speculation, tokenizer, sampling)
report() { [[ $kind == qwen4 ]] && grep -E '^\[qwen4\]' "$flog" || true; }
for _ in $(seq 300); do
  curl -sf "http://127.0.0.1:$SPARK_PORT/health" > /dev/null 2>&1 && { rm -f "$ready"; report; echo "$label ready: http://$(hostname -I | awk '{print $1}'):$SPARK_PORT/v1 ($(grep -o 'loaded in [0-9.]*s' "$elog" | head -1 || true))"; exit 0; }
  kill -0 "$fpid" 2> /dev/null || break
  sleep 0.1
done
rm -f "$ready"
echo "front end did not come up"; report; tail -5 "$flog"; bash "$here/stop-qwen.sh" "$kind" > /dev/null 2>&1 || true; exit 1
