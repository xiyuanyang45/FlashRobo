#!/usr/bin/env bash
# RoboDojo general_pickup + align_blocks with PEAR's evaluation recipe (examples/eval/eval_robodojo.sh of the PEAR
# checkout). Isaac Sim runs on simulator machines of their own (SIM_NNODES, started as `robodojo`).
# Derived from mit-han-lab/pear examples/eval/eval_robodojo.sh (Apache License 2.0).
# Episodes: episodes/robodojo_328.json, 328 layouts, random_seed 0 (PEAR's pickup_align_all.json).
# Variables: scripts/_common.sh, plus ROBODOJO_APPS_PER_GPU (PEAR's). Example (FlashRobo-27B, cards prompt, 256k):
#   PEAR_ROOT=<pear> WORK_DIR=<work dir> GPU=h100 ROLLOUT_NNODES=<n> SIM_NNODES=<n> \
#     MODEL=<FlashRobo-27B dir> RESULTS_DIR=<results> bash scripts/eval_robodojo.sh
# The baseline: MODEL=<Qwen3.8-27B-PEAR dir> PROMPT=plain.
source "$(dirname "$0")/_common.sh"
run_benchmark robodojo "$@"
