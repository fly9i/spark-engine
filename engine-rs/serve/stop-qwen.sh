#!/usr/bin/env bash
# Stop the Qwen server: stop-qwen.sh [qwen|qwen4] (default qwen = Qwen3.8-Flash-Next). Only the engine on that
# model's socket is matched.
kind=${1:-qwen}
tag=spark-$kind
sock=/tmp/$tag.sock
for f in front guard; do
  p=/tmp/$tag-$f.pid
  [[ -f $p ]] && { kill "$(cat "$p")" 2> /dev/null; rm -f "$p"; }
done
# Graceful shutdown first so qwen::pcache flushes pending writes before exit.
python3 - "$sock" <<'PY' 2> /dev/null || true
import socket, sys
s = socket.socket(socket.AF_UNIX); s.settimeout(10); s.connect(sys.argv[1]); s.sendall(b'{"shutdown":true}\n')
PY
ep=/tmp/$tag-engine.pid
epid=$([[ -f $ep ]] && cat "$ep" 2> /dev/null || true)
pat="[q]wen-serve [^ ]+ $sock( |\$)"
alive() { ([[ -n "$epid" ]] && kill -0 "$epid" 2> /dev/null) || pgrep -f "$pat" > /dev/null 2>&1; }
for _ in $(seq 60); do alive || break; sleep 0.5; done
for sig in TERM KILL; do
  alive || break
  [[ -n "$epid" ]] && kill -$sig "$epid" 2> /dev/null || true
  pkill -$sig -f "$pat" 2> /dev/null || true
  sleep 2
done
rm -f "$ep" "$sock"
[[ $kind == qwen4 ]] && echo "Qwen4 stopped" || echo "Qwen stopped"
