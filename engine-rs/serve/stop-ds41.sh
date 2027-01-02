#!/usr/bin/env bash
# Stop DeepSeek-V4.1-Flash (ds41-http front end, legacy ds41_server.py if any, and ds41-serve on reachable ranks).
# Usage: stop-ds41.sh [2|3]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

live_world() {
  local pid w
  for pid in $(pgrep -f "[d]s41-serve .* /tmp/spark-ds41\.sock" 2>/dev/null || true); do
    w=$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | sed -n 's/^SPARK_TP_WORLD=//p' | head -n 1 || true)
    if [[ $w == 2 || $w == 3 ]]; then echo "$w"; return 0; fi
  done
  return 1
}

world=${1:-$(live_world || echo "${SPARK_TP_WORLD:-${DS41_WORLD:-${#WORKERS[@]}}}")}
[[ $world == 2 || $world == 3 ]] || { echo "invalid DS41 topology: $world" >&2; exit 2; }

pkill -f "ds41-http .*--socket /tmp/spark-ds41\.sock" 2>/dev/null || true
pkill -f "ds41_server\.py .*--socket /tmp/spark-ds41\.sock" 2>/dev/null || true
pkill -f "[d]s41-serve .* /tmp/spark-ds41\.sock" 2>/dev/null || true

rc=0
for ((r = 1; r < world && r < ${#WORKERS[@]}; r++)); do
  status=0
  ssh "${ssho[@]}" "${WORKERS[$r]}" "pkill -f '[d]s41-serve .* /tmp/spark-ds41-unused\.sock' 2>/dev/null || true" || status=$?
  if (( r == 2 && status == 255 )); then
    echo "WARNING: rank 2 (${WORKERS[$r]}) SSH unavailable; remote shutdown unconfirmed, check before TP3 restart." >&2
  elif (( status != 0 )); then
    rc=$status
  fi
done
sleep 1
rm -f /tmp/spark-ds41.sock /tmp/spark-ds41-ready."$SPARK_PORT"
echo "ds41 stopped on reachable ranks"
exit "$rc"
