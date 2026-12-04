#!/usr/bin/env bash
# LIBERO with PEAR's evaluation recipe (examples/eval/eval_libero.sh of the PEAR checkout). MuJoCo renders on the CPU
# of the rollout machines; no simulator machines.
# Derived from mit-han-lab/pear examples/eval/eval_libero.sh (Apache License 2.0).
# Episodes: episodes/libero_2000.json, 2,000 = 4 suites x 10 tasks x initial states 0-49 (PEAR's libero_all.json).
# Variables: scripts/_common.sh. Example (FlashRobo-27B, cards prompt, 256k):
#   PEAR_ROOT=<pear> WORK_DIR=<work dir> GPU=h100 ROLLOUT_NNODES=<n> \
#     MODEL=<FlashRobo-27B dir> RESULTS_DIR=<results> bash scripts/eval_libero.sh
# The baseline: MODEL=<Qwen3.8-27B-PEAR dir> PROMPT=plain.
source "$(dirname "$0")/_common.sh"
run_benchmark libero "$@"
