#!/usr/bin/env bash
# RoboLab-120 with PEAR's evaluation recipe (examples/eval/eval_robolab.sh of the PEAR checkout). Isaac Sim runs on
# simulator machines of their own (SIM_NNODES, started as `robolab`). Zero-shot for FlashRobo-27B: a Franka + Robotiq
# arm and 120 tasks that none of its training saw.
# Derived from mit-han-lab/pear examples/eval/eval_robolab.sh (Apache License 2.0).
# Episodes: episodes/robolab_120.json, 120 tasks, one episode each (PEAR's benchmark.json).
# Variables: scripts/_common.sh, plus ROBOLAB_APPS_PER_GPU (PEAR's) and, on Isaac Sim 6.x only,
# ROBOLAB_MIRRORED_PAD_GAP_CM=16.62 (README.md, "Simulators"). Example (FlashRobo-27B, cards prompt, 256k):
#   PEAR_ROOT=<pear> WORK_DIR=<work dir> GPU=h100 ROLLOUT_NNODES=<n> SIM_NNODES=<n> \
#     MODEL=<FlashRobo-27B dir> RESULTS_DIR=<results> bash scripts/eval_robolab.sh
# The baseline: MODEL=<Qwen3.8-27B-PEAR dir> PROMPT=plain.
source "$(dirname "$0")/_common.sh"
run_benchmark robolab "$@"
