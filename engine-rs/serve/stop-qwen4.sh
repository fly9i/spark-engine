#!/usr/bin/env bash
# Stop the Qwen4-35B-A3B server.
sock=/tmp/spark-qwen4.sock
for f in front guard; do
  p=/tmp/spark-qwen4-$f.pid
  [[ -f $p ]] && { kill "$(cat "$p")" 2> /dev/null; rm -f "$p"; }
done
python3 - "$sock" <<'PY' 2> /dev/null || true
import socket, sys
s = socket.socket(socket.AF_UNIX); s.settimeout(10); s.connect(sys.argv[1]); s.sendall(b'{"shutdown":true}\n')
PY
ep=/tmp/spark-qwen4-engine.pid
epid=$([[ -f $ep ]] && cat "$ep" 2> /dev/null || true)
alive() { ([[ -n "$epid" ]] && kill -0 "$epid" 2> /dev/null) || pgrep -f "[q]wen4-serve .* $sock" > /dev/null 2>&1; }
for _ in $(seq 40); do alive || break; sleep 0.25; done
for sig in TERM KILL; do
  alive || break
  [[ -n "$epid" ]] && kill -$sig "$epid" 2> /dev/null || true
  pkill -$sig -f "[q]wen4-serve .* $sock" 2> /dev/null || true
  sleep 1
done
rm -f "$ep" "$sock"
echo "Qwen4 stopped"
