#!/usr/bin/env bash
# An OpenAI-compatible endpoint for the policy, with the server flags of PEAR's own vLLM servers
# (examples/eval/eval_general.sh and MODEL_SERVER_ARGS of examples/models/qwen3_8_27b_pear/qwen3_8_27b.sh).
# Derived from mit-han-lab/pear (Apache License 2.0).
#
# The four benchmark scripts do NOT use it: PEAR's recipes start their own vLLM replicas on the rollout machines.
# Use it to try the model on a request, or to drive your own loop. The fast serving paths (drafter, TP2 megakernel)
# are in ../../3_deployment.
#
#   MODEL=<FlashRobo-27B dir> bash scripts/serve_model.sh                 # vLLM on all visible GPUs, TP 2
#   BACKEND=sglang MODEL=<FlashRobo-27B dir> bash scripts/serve_model.sh  # SGLang instead
# Variables: MODEL (required); BACKEND vllm | sglang (default vllm); NAME served model name (default flashrobo-27b);
# HOST (default 0.0.0.0), PORT (default 8000), TP (default 2), MAX_MODEL_LEN (default 4096 + 256000, PEAR's
# MAX_PROMPT + MAX_RESPONSE), MAX_NUM_SEQS (default 32, PEAR's sessions per replica), IMAGES_PER_PROMPT (default 64).
# Extra arguments go to the server. Sample as PEAR does: temperature 1.0, top_p 0.95, top_k -1.
set -euo pipefail

MODEL=${MODEL:?the model directory or Hugging Face id, e.g. DCTR/FlashRobo-27B}
BACKEND=${BACKEND:-vllm}
NAME=${NAME:-flashrobo-27b}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-8000}
TP=${TP:-2}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-$((4096 + 256000))}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-32}
IMAGES_PER_PROMPT=${IMAGES_PER_PROMPT:-64}

case "$BACKEND" in
  vllm)
    exec vllm serve "$MODEL" \
      --served-model-name "$NAME" \
      --host "$HOST" \
      --port "$PORT" \
      --tensor-parallel-size "$TP" \
      --max-model-len "$MAX_MODEL_LEN" \
      --max-num-seqs "$MAX_NUM_SEQS" \
      --gpu-memory-utilization 0.90 \
      --reasoning-parser qwen3 \
      --mamba-cache-mode align \
      --enable-prefix-caching \
      --limit-mm-per-prompt "{\"image\": $IMAGES_PER_PROMPT, \"video\": 0}" \
      --generation-config vllm \
      "$@"
    ;;
  sglang)
    exec python -m sglang.launch_server \
      --model-path "$MODEL" \
      --served-model-name "$NAME" \
      --host "$HOST" \
      --port "$PORT" \
      --tp-size "$TP" \
      --context-length "$MAX_MODEL_LEN" \
      --dtype bfloat16 \
      --reasoning-parser qwen3 \
      "$@"
    ;;
  *)
    echo "BACKEND must be vllm or sglang, not $BACKEND"
    exit 1
    ;;
esac
