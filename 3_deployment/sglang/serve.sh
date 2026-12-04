#!/usr/bin/env bash
# The baseline: SGLang with DFlash multi-token prediction, FlashRobo-27B-NVFP4 + the FlashRobo DFlash2 drafter.
# This is the configuration behind the page's SGLang numbers on 2x B300 (TP2, one request at a time).
#   MODEL=<FlashRobo-27B-NVFP4 dir> DRAFT=<FlashRobo-27B-DFlash2 dir> [GPUS=0,1] [TP=2] [PORT=30000] bash serve.sh [extra args]
# Install (a fresh venv): pip install "sglang[all]==0.5.23"   (tag v0.5.23 = commit 297e54fd105e974cdf401e5b4d20253a22c16f90)
# Not changed from the release: SGLang chose its attention backend itself (trtllm_mha on B300); the KV cache is BF16
# (kv_cache_dtype auto); the GDN recurrent state is FP32.
set -euo pipefail

MODEL=${MODEL:?local dir or HF id of DCTR/FlashRobo-27B-NVFP4}
DRAFT=${DRAFT:?local dir or HF id of DCTR/FlashRobo-27B-DFlash2}
GPUS=${GPUS:-0,1}
TP=${TP:-2}
PORT=${PORT:-30000}
NAME=${NAME:-flashrobo}
PYTHON=${PYTHON:-python}

export CUDA_VISIBLE_DEVICES=$GPUS
# the drafter's block size is 8: --speculative-num-draft-tokens must equal it (a different value starts without an
# error but gives wrong results)
exec "$PYTHON" -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 --port "$PORT" \
  --served-model-name "$NAME" --tp-size "$TP" --context-length 131072 --enable-metrics \
  --max-running-requests 16 --mem-fraction-static 0.85 --mamba-ssm-dtype float32 \
  --speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT" --speculative-num-draft-tokens 8 \
  "$@"
