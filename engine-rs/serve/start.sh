#!/usr/bin/env bash
# Switch the running model on this cluster (one model at a time on $SPARK_PORT).
# Usage: start.sh ds41|ds41-tp2|ds41-tp3|qwen|qwen4|status|stop
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
running() {
  if pgrep -f "[d]s41-serve .* /tmp/spark-ds41.sock" > /dev/null; then echo ds41
  elif pgrep -f "[q]wen-serve .* /tmp/spark-qwen.sock" > /dev/null; then echo qwen
  elif pgrep -f "[q]wen-serve .* /tmp/spark-qwen4.sock" > /dev/null; then echo qwen4
  else echo none; fi
}
wait_memory() {
  for _ in $(seq 120); do (( $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) >= ${SPARK_MIN_FREE_GIB:-100} )) && return; sleep 1; done
}
stop_running() {
  case $(running) in
    ds41) bash "$here/stop-ds41.sh" ;;
    qwen) bash "$here/stop-qwen.sh" ;;
    qwen4) bash "$here/stop-qwen4.sh" ;;
    none) return 0 ;;
  esac
  wait_memory
}
case ${1:-${SPARK_MODEL:-status}} in
  ds41) stop_running; exec bash "$here/start-ds41.sh" ;;
  ds41-tp2) stop_running; exec bash "$here/start-ds41.sh" 2 ;;
  ds41-tp3) stop_running; exec bash "$here/start-ds41.sh" 3 ;;
  qwen) stop_running; exec bash "$here/start-qwen.sh" ;;
  qwen4) stop_running; exec bash "$here/start-qwen4.sh" ;;
  stop) bash "$here/stop-ds41.sh" > /dev/null 2>&1 || true; bash "$here/stop-qwen.sh" > /dev/null 2>&1 || true; bash "$here/stop-qwen4.sh" > /dev/null 2>&1 || true ;;
  status) running ;;
  *) echo "usage: start.sh ds41|ds41-tp2|ds41-tp3|qwen|qwen4|status|stop" >&2; exit 2 ;;
esac
