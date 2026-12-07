#!/usr/bin/env bash
# Qwen4-35B-A3B on one DGX Spark (official FP8 checkpoint, or an assembled E6AH-X6 / E4AH-X6 recipe directory; docs/qwen4.md):
# start-qwen.sh with the Qwen4 model (QWEN4_MODEL), its own files (/tmp/spark-qwen4*) and front end (qwen4_server.py:
# the checkpoint's encoding_qwen4.py + tiktoken, reasoning effort xhigh / high / low / off, official sampling defaults).
# Before it listens the front end prints the effective configuration and exits when a key item is not as expected.
# Settings come from spark.env (exported by common.sh): QWEN4_MODEL, QWEN4_PLE_NVME / QWEN4_PLE_NVME_IO,
# QWEN4_FP8_MOE_NOTOT, QWEN4_QSA_DB32, and rollback switches QWEN4_FP8_MOE_V1 / QWEN4_GDN_ROWS_V1 /
# QWEN4_GDN_CONV_PREP / QWEN4_PF_FUSE_SPLIT (see spark.env.example and docs/qwen4.md).
exec bash "$(dirname "${BASH_SOURCE[0]}")/start-qwen.sh" qwen4
