#!/usr/bin/env bash
# Download the model checkpoints with the Hugging Face CLI (pip install -U "huggingface_hub[cli]").
# Usage: download-models.sh glm|qwen|ds41|ds41-1214|qwen4|qwen4-e6ah-x6|qwen4-e4ah-x6 [DEST]   (DEST default /models).
# Read each model's license first. The Qwen4 recipes (docs/qwen4.md) are overlay parts: assemble them with
# scripts/qwen4_assemble_recipe.py on top of the official FP8 download (qwen4).
set -euo pipefail
dest=${2:-/models}
case ${1:-} in
  glm)
    hf download brandonmusic/GLM-5.3-Flash-tr3-4bpw --revision 5ab363a8dcf6405955fd5f99671e01a1c9fb124b --local-dir "$dest/GLM-5.3-Flash-tr3-4bpw"
    # speculative drafter, CC BY-NC-ND 4.0 (non-commercial)
    hf download incoai/GLM-5.3-Flash-DFlash2 --revision bf582e4eacc1810f76656d1811693ff6c6737d2a --local-dir "$dest/GLM-5.3-Flash-DFlash2" ;;
  qwen)
    hf download turboderp/Qwen3.8-Flash-Next-exl3 --revision 4.05bpw_h6_ng6 --local-dir "$dest/Qwen3.8-Flash-Next-exl3" ;;
  ds41-1214)
    hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision 8108c1f477ea07125394e8be834696f6f9b13cfe --local-dir "$dest/DeepSeek-V4.1-Flash-1214" ;;
  ds41)
    # DeepSeek-V4.1-Flash-1017, ~510 GB (every node of the three needs the full checkpoint; docs/ds41.md)
    hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --revision 1bae0e1088993b9b82de08f59de5be5a34e42170 --local-dir "$dest/DeepSeek-V4.1-Flash-1017" ;;
  qwen4)
    # Qwen/Qwen4-35B-A3B-FP8, ~57 GB, every file (the front end loads encoding_qwen4.py / tiktoken.model from it)
    hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir "$dest/Qwen4-35B-A3B-FP8" ;;
  qwen4-e6ah-x6)
    # 6-bit trunk overlay E6AH/, 6-bit routed experts X6/ (24.3 GB) and the recipe folder E6AH-X6/
    hf download fly9i/Qwen4-35B-A3B-FP8-EXL3-6bit-trunk --include "E6AH/*" "X6/*" "E6AH-X6/*" "assemble_recipe.py" \
      --local-dir "$dest/qwen4-overlays/6bit" ;;
  qwen4-e4ah-x6)
    # 4-bit trunk overlay E4AH/ and the recipe folder E4AH-X6/; X6/ comes from the 6-bit repository
    hf download fly9i/Qwen4-35B-A3B-FP8-EXL3-4bit-trunk --include "E4AH/*" "E4AH-X6/*" "assemble_recipe.py" \
      --local-dir "$dest/qwen4-overlays/4bit"
    hf download fly9i/Qwen4-35B-A3B-FP8-EXL3-6bit-trunk --include "X6/*" --local-dir "$dest/qwen4-overlays/6bit" ;;
  *) echo "usage: download-models.sh glm|qwen|ds41|ds41-1214|qwen4|qwen4-e6ah-x6|qwen4-e4ah-x6 [DEST]" >&2; exit 2 ;;
esac
