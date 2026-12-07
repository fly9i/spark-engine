#!/usr/bin/env bash
# Stop the Qwen4-35B-A3B server (start-qwen4.sh).
exec bash "$(dirname "${BASH_SOURCE[0]}")/stop-qwen.sh" qwen4
