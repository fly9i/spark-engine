#!/usr/bin/env bash
# Qwen4-35B-A3B on one GB10-class machine (DGX Spark or RTX Spark N1X): engine `spark-engine qwen4-serve` + OpenAI-compatible front end on $SPARK_PORT, and a
# memory guard that stops the engine if MemAvailable falls below QWEN4_MEMGUARD_GIB (default 8; 0 = off).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
socket=/tmp/spark-qwen4.sock
[[ -d ${QWEN4_MODEL:-} ]] || { echo "QWEN4_MODEL (${QWEN4_MODEL:-unset}) is not a directory: set it in $SPARK_ENV" >&2; exit 1; }
export QWEN4_DFLASH_MODEL=${QWEN4_DFLASH_MODEL:-none}   # "none": no speculative decoding
[[ $QWEN4_DFLASH_MODEL == none || -d $QWEN4_DFLASH_MODEL ]] || { echo "QWEN4_DFLASH_MODEL ($QWEN4_DFLASH_MODEL) is not a directory" >&2; exit 1; }
export QWEN4_SERVE_STORES=${QWEN4_SERVE_STORES:-1}
[[ $QWEN4_SERVE_STORES =~ ^[1-4]$ ]] || { echo "QWEN4_SERVE_STORES must be 1..4 (got $QWEN4_SERVE_STORES)" >&2; exit 1; }
export QWEN4_SERVED_NAME=${QWEN4_SERVED_NAME:-qwen4-35b-a3b}

bash "$here/stop-qwen4.sh" > /dev/null 2>&1 || true
rm -f /tmp/spark-qwen4-engine.log
(
  export SPARK_PYTHON=$py; source "$SPARK_HOME/scripts/env.sh"
  exec "$SPARK_BIN" qwen4-serve "$QWEN4_MODEL" "$socket"
) > /tmp/spark-qwen4-engine.log 2>&1 &
echo $! > /tmp/spark-qwen4-engine.pid

limit=${QWEN4_MEMGUARD_GIB:-8}
if (( limit > 0 )); then
  (
    pid=$(cat /tmp/spark-qwen4-engine.pid)
    while kill -0 "$pid" 2> /dev/null; do
      a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
      if [[ -z $a ]] || (( a < limit )); then
        kill -9 "$pid" 2> /dev/null || true
        echo "$(date '+%F %T') MemAvailable ${a} GiB < ${limit}: stopping $pid" >> /tmp/spark-qwen4-memguard.log 2> /dev/null || true
        break
      fi
      sleep 0.5
    done
  ) > /dev/null 2>&1 &
  echo $! > /tmp/spark-qwen4-guard.pid
fi

ready=0
for _ in $(seq 300); do
  grep -q "^\[qwen4-serve\] ready on" /tmp/spark-qwen4-engine.log 2> /dev/null && { ready=1; break; }
  kill -0 "$(cat /tmp/spark-qwen4-engine.pid)" 2> /dev/null || { echo "engine exited:"; tail -10 /tmp/spark-qwen4-engine.log; bash "$here/stop-qwen4.sh" > /dev/null 2>&1 || true; exit 1; }
  sleep 1
done
[[ $ready == 1 ]] || { echo "engine startup timed out"; tail -10 /tmp/spark-qwen4-engine.log; bash "$here/stop-qwen4.sh" > /dev/null 2>&1 || true; exit 1; }

# the engine's limit for one request (prompt + output, per store)
max_len=$(grep -o "max_len [0-9]*" /tmp/spark-qwen4-engine.log | head -1 | cut -d' ' -f2)
nohup "$py" "$here/qwen4_server.py" --socket "$socket" --model-dir "$QWEN4_MODEL" --model-name "$QWEN4_SERVED_NAME" \
  --port "$SPARK_PORT" --max-model-len "$max_len" --vision off \
  > /tmp/spark-qwen4-front.log 2>&1 &
echo $! > /tmp/spark-qwen4-front.pid

for _ in $(seq 30); do
  curl -sf "http://127.0.0.1:$SPARK_PORT/health" > /dev/null 2>&1 && { echo "Qwen4-35B-A3B ready: http://127.0.0.1:$SPARK_PORT/v1"; exit 0; }
  sleep 1
done
echo "front end did not come up"; tail -10 /tmp/spark-qwen4-front.log; bash "$here/stop-qwen4.sh" > /dev/null 2>&1 || true; exit 1
