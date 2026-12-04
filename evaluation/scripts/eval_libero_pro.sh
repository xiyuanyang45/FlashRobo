#!/usr/bin/env bash
# LIBERO-Pro with PEAR's evaluation recipe (examples/eval/eval_libero_pro.sh of the PEAR checkout). MuJoCo renders on
# the CPU of the rollout machines; no simulator machines.
# Derived from mit-han-lab/pear examples/eval/eval_libero_pro.sh (Apache License 2.0).
# Episodes: episodes/libero_pro_1600.json, 1,600 = the four perturbations the LIBERO-Pro paper reports (lan, object,
# swap, task) x 4 suites x 10 tasks x initial states 0-9. PEAR's own all.json (10,000) adds "none" and states 10-49:
# EPISODES=$PEAR_ROOT/pear/envs/libero_pro/configs/all.json.
# Variables: scripts/_common.sh. Example (FlashRobo-27B, cards prompt, 256k):
#   PEAR_ROOT=<pear> WORK_DIR=<work dir> GPU=h100 ROLLOUT_NNODES=<n> \
#     MODEL=<FlashRobo-27B dir> RESULTS_DIR=<results> bash scripts/eval_libero_pro.sh
# The baseline: MODEL=<Qwen3.8-27B-PEAR dir> PROMPT=plain.
source "$(dirname "$0")/_common.sh"
run_benchmark libero_pro "$@"
