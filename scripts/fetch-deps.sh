#!/usr/bin/env bash
# Fetch the pinned third-party header needed by the build into third_party/ (not part of this repository):
#   - NCCL 2.29.7 public header template (NVIDIA, BSD-3-Clause)
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
tp=$root/third_party
mkdir -p "$tp/nccl"
if [[ ! -f $tp/nccl/nccl.h.in ]]; then
  curl -fsSL https://raw.githubusercontent.com/NVIDIA/nccl/v2.29.7-1/src/nccl.h.in -o "$tp/nccl/nccl.h.in"
  curl -fsSL https://raw.githubusercontent.com/NVIDIA/nccl/v2.29.7-1/LICENSE.txt -o "$tp/nccl/LICENSE.txt"
fi
echo "third_party ready: $(ls "$tp" | tr '\n' ' ')"
