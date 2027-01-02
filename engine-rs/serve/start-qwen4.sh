#!/usr/bin/env bash
# Qwen4-35B-A3B on one DGX Spark (official FP8 checkpoint, or an assembled E6AH-X6 / E4AH-X6 recipe directory; docs/qwen4.md).
# Files: /tmp/spark-qwen4{.sock,-engine.log,-front.log,-engine.pid,-front.pid,-guard.pid,-memguard.log}.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

model=${QWEN4_MODEL:?set QWEN4_MODEL in spark.env (official Qwen4-35B-A3B-FP8 directory or assembled recipe directory)}
front=qwen4_server.py
label=${QWEN4_MODEL_NAME:-Qwen4-35B-A3B}
export QWEN_ASSETS=${QWEN4_ASSETS:-$SPARK_HOME/assets/qwen4}

if ! grep -q '"model_type": *"qwen4_moe"' "$model/config.json" 2> /dev/null; then
  echo "$model is not a Qwen4 (qwen4_moe) checkpoint" >&2; exit 2
fi
for f in encoding_qwen4.py tokenization_qwen4.py tiktoken.model tokenizer_config.json; do
  [[ -f $model/$f ]] || { echo "$model/$f missing (download every file of Qwen/Qwen4-35B-A3B-FP8)" >&2; exit 2; }
done

export QWEN4_PLE_NVME=${QWEN4_PLE_NVME:-0}
if [[ $QWEN4_PLE_NVME == 1 ]]; then
  min=${QWEN4_MIN_AVAIL_GIB:-50}
else
  min=${QWEN4_MIN_AVAIL_GIB:-70}
fi
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
(( avail >= min )) || { echo "MemAvailable ${avail} GiB < ${min} GiB: not starting Qwen4 (QWEN4_MIN_AVAIL_GIB)" >&2; exit 2; }

if [[ ${QWEN4_SPEC:-1} == 1 ]]; then export QWEN_MTP=${QWEN_MTP:-1} QWEN4_EXPECT_SPEC=${QWEN4_EXPECT_SPEC:-1}
else export QWEN_MTP=0 QWEN4_EXPECT_SPEC=${QWEN4_EXPECT_SPEC:-0}; fi
export MM_CANVAS_DROP=${MM_CANVAS_DROP:-1}

tag=spark-qwen4
socket=/tmp/$tag.sock; elog=/tmp/$tag-engine.log; epid=/tmp/$tag-engine.pid; flog=/tmp/$tag-front.log
export QWEN_VISION=${QWEN_VISION:-1}
if [[ $QWEN_VISION == 1 ]] && ! grep -q '"model.visual.' "$model/model.safetensors.index.json" 2> /dev/null; then
  echo "no vision tower in $model: starting text-only (QWEN_VISION=0)"; export QWEN_VISION=0
fi
vision=$([[ $QWEN_VISION == 1 ]] && echo on || echo off)
front_args=(--model-name "$label" --engine-log "$elog" --engine-pid "$epid")
early=${QWEN_FRONT_EARLY:-1}

bash "$here/stop-qwen4.sh" > /dev/null 2>&1 || true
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
  kill -0 "$(cat "$epid")" 2> /dev/null || { echo "engine exited:"; tail -5 "$elog"; bash "$here/stop-qwen4.sh" > /dev/null 2>&1 || true; exit 1; }
  sleep 0.1
done
[[ $ok == 1 ]] || { echo "engine startup timed out"; tail -5 "$elog"; bash "$here/stop-qwen4.sh" > /dev/null 2>&1 || true; exit 1; }
if [[ $early == 1 ]]; then
  pool=$(grep -o 'KV pool [0-9]* tokens' "$elog" | head -1 | grep -o '[0-9]*' || true)
  echo $(( ${pool:-1048576} - 32 )) > "$ready.tmp" && mv "$ready.tmp" "$ready"
else
  start_front
fi
report() { grep -E '^\[qwen4\]' "$flog" || true; }
for _ in $(seq 300); do
  curl -sf "http://127.0.0.1:$SPARK_PORT/health" > /dev/null 2>&1 && { rm -f "$ready"; report; echo "$label ready: http://$(hostname -I | awk '{print $1}'):$SPARK_PORT/v1 ($(grep -o 'loaded in [0-9.]*s' "$elog" | head -1 || true))"; exit 0; }
  kill -0 "$fpid" 2> /dev/null || break
  sleep 0.1
done
rm -f "$ready"
echo "front end did not come up"; report; tail -5 "$flog"; bash "$here/stop-qwen4.sh" > /dev/null 2>&1 || true; exit 1
