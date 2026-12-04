#!/usr/bin/env bash
# Serve FlashRobo-27B-NVFP4 + the FlashRobo DFlash2 drafter on two B300s (NVLink) with the TP2 decode megakernel:
# PEAR's deploy server (vLLM with PEAR's deploy kernels) and gpu/b300_tp2.yaml from patch 0003. One request at a time;
# the in-kernel speculative sampler and the fused draft run inside each megakernel launch.
#   PEAR_DIR=<patched PEAR checkout> WORK_DIR=<PEAR install dir> MODEL=<FlashRobo-27B-NVFP4 dir> \
#   DRAFT=<FlashRobo-27B-DFlash2 dir> RUN=<run dir> bash serve.sh
# The OpenAI-compatible server answers at http://<host>:$PORT/v1 as $NAME.
set -euo pipefail

PEAR_DIR=${PEAR_DIR:?the PEAR checkout that checkout_pear.sh patched}
export WORK_DIR=${WORK_DIR:?the directory PEAR scripts/install.sh built}
export MODEL=${MODEL:?local dir of DCTR/FlashRobo-27B-NVFP4}
export DRAFT=${DRAFT:?local dir of DCTR/FlashRobo-27B-DFlash2}
export RUN=${RUN:?a run directory (hydra logs)}
export GPU=b300_tp2
export GPU_INDEX=${GPU_INDEX:-0,1}  # both GPUs: the engine's ranks 0 and 1
export PORT=${PORT:-8000} NAME=${NAME:-flashrobo}
# the TP2 build and the per-rank schedule shapes (also set by gpu/b300_tp2.yaml for the engine's processes)
export PEAR_TP=2
# a B300 has 148 SMs; the schedules split 144 of them (both ranks must use the same count)
export PEAR_NSM=${PEAR_NSM:-144}
# 1: every launch first compares its host inputs across the two ranks (a gloo all-gather per launch). The page's
# numbers were measured with it on; 0 skips it.
export PEAR_TP2_CHECK=${PEAR_TP2_CHECK:-1}

mkdir -p "$RUN"
cd "$PEAR_DIR"
export PYTHONPATH=$PEAR_DIR${PYTHONPATH:+:$PYTHONPATH}
exec bash examples/models/qwen3_8_27b_pear/deploy/run_server.sh "$@"
