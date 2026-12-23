#!/usr/bin/env bash
# Stop DeepSeek-V4.1-Flash (ds41-http front end, legacy ds41_server.py if any, and ds41-serve on all nodes).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
kill_local() {
  pkill -f "ds41-http .*--socket /tmp/spark-ds41\.sock" 2>/dev/null || true
  pkill -f "ds41_server\.py .*--socket /tmp/spark-ds41\.sock" 2>/dev/null || true
  pkill -f "[d]s41-serve .* /tmp/spark-ds41\.sock" 2>/dev/null || true
}
kill_local
for ((r = 1; r < ${#WORKERS[@]}; r++)); do
  ssh "${ssho[@]}" "${WORKERS[$r]}" "pkill -f '[d]s41-serve .* /tmp/spark-ds41-unused\.sock' 2>/dev/null || true" &
done
wait
sleep 1
rm -f /tmp/spark-ds41.sock /tmp/spark-ds41-ready."$SPARK_PORT"
echo "ds41 stopped"
