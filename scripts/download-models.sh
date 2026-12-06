#!/usr/bin/env bash
# Download the model checkpoints with the Hugging Face CLI (pip install -U "huggingface_hub[cli]").
# Usage: download-models.sh glm|qwen|qwen4|ds41 [DEST]   (DEST default /models). Read each model's license first.
set -euo pipefail
dest=${2:-/models}
case ${1:-} in
  glm)
    hf download brandonmusic/GLM-5.3-Flash-tr3-4bpw --revision 5ab363a8dcf6405955fd5f99671e01a1c9fb124b --local-dir "$dest/GLM-5.3-Flash-tr3-4bpw"
    # speculative drafter, CC BY-NC-ND 4.0 (non-commercial)
    hf download incoai/GLM-5.3-Flash-DFlash2 --revision bf582e4eacc1810f76656d1811693ff6c6737d2a --local-dir "$dest/GLM-5.3-Flash-DFlash2" ;;
  qwen)
    hf download turboderp/Qwen3.8-Flash-Next-exl3 --revision 4.05bpw_h6_ng6 --local-dir "$dest/Qwen3.8-Flash-Next-exl3" ;;
  qwen4)
    # Qwen4-35B-A3B NVFP4 (~44 GB, Apache-2.0) and its DFlash2 drafter (~0.75 GB, no license stated; THIRD_PARTY.md)
    hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7 --local-dir "$dest/Qwen4-35B-A3B-NVFP4"
    hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 --local-dir "$dest/Qwen4-35B-A3B-Dflash2" ;;
  ds41)
    # DeepSeek-V4.1-Flash-1017, ~510 GB (every node of the three needs the full checkpoint; docs/ds41.md)
    hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --revision 1bae0e1088993b9b82de08f59de5be5a34e42170 --local-dir "$dest/DeepSeek-V4.1-Flash-1017" ;;
  *) echo "usage: download-models.sh glm|qwen|qwen4|ds41 [DEST]" >&2; exit 2 ;;
esac
