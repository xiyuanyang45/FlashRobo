#!/usr/bin/env bash
# Measure a drafter's acceptance length (tokens per verification step).
#
#   online:  TARGET_MODEL=<policy> DRAFT=<drafter dir> [GPUS=..] [TP=2] \
#              scripts/eval_acceptance.sh online <out dir> [eval_libero | eval_pro | <plan>]
#            closed-loop rollouts with the drafter (configs/rollouts.env, default eval_libero), then
#            eval/summarize_al.py: token-weighted AL over all rounds, by context length, with a bootstrap CI.
#   summary: scripts/eval_acceptance.sh summary <run dir> [<run dir> ...]
#            the same summary for existing rollout dirs (e.g. one LIBERO and one LIBERO-Pro run pooled).
#   compare: scripts/eval_acceptance.sh compare <run dir A> <run dir B>
#            two drafters' closed-loop runs, per round with context as covariate (eval/analyze_pair.py).
#   replay:  TARGET_MODEL=.. DRAFT_INIT=.. scripts/eval_acceptance.sh replay <shard dir> <out dir> NAME=PATH [NAME=PATH ...]
#            offline: every drafter on the SAME recorded trajectories (eval/replay_eval.py, one GPU per drafter).
#            Shards must come from prep_backbone.py on rollouts of TARGET_MODEL that include the four standard suites.
#            Set SPLIT=test EPISODES=0 for the full test half.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
[[ -f ${FR_MTP_ENV:-$ROOT/third_party/env.sh} ]] && source "${FR_MTP_ENV:-$ROOT/third_party/env.sh}"
MODE=${1:?usage: eval_acceptance.sh online|summary|compare|replay ...}; shift
PY=${SGLANG_PYTHON:-python3}

case $MODE in
  online)
    OUT=${1:?out dir}; WHICH=${2:-eval_libero}
    : "${DRAFT:?DRAFT (the drafter to measure)}"
    ROLLOUT_DRAFT=$DRAFT bash "$ROOT/scripts/collect.sh" "$OUT" "$WHICH"
    "$PY" "$ROOT/eval/summarize_al.py" "$OUT" --out "$OUT/AL.md" --json "$OUT/AL.json"
    ;;
  summary)
    [[ $# -ge 1 ]] || { echo "need run dirs"; exit 2; }
    "$PY" "$ROOT/eval/summarize_al.py" "$@"
    ;;
  compare)
    A=${1:?run dir A}; B=${2:?run dir B}
    "$PY" "$ROOT/eval/analyze_pair.py" --a "$A" --b "$B" --name-a "${NAME_A:-A}" --name-b "${NAME_B:-B}" ${OUT:+--out "$OUT"}
    ;;
  replay)
    DATA=${1:?shard dir}; OUT=${2:?out dir}; shift 2
    [[ $# -ge 1 ]] || { echo "need NAME=PATH drafters (PATH: init | drafter dir | trainer state dict)"; exit 2; }
    : "${TARGET_MODEL:?TARGET_MODEL}" "${DRAFT_INIT:?DRAFT_INIT}" "${DFLASH_SRC:?DFLASH_SRC}"
    export TARGET_MODEL DRAFT_INIT DFLASH_SRC PYTHONPATH=$ROOT/train PYTHONUNBUFFERED=1
    GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}
    IFS=, read -r -a G <<< "$GPUS"
    DARGS=(); for d in "$@"; do DARGS+=(--draft "$d"); done
    PIDS=()
    for i in "${!G[@]}"; do          # rank i takes drafters i, i+N, ... (replay_eval.py strides on RANK/WORLD_SIZE)
      CUDA_VISIBLE_DEVICES=${G[$i]} RANK=$i WORLD_SIZE=${#G[@]} "$PY" "$ROOT/eval/replay_eval.py" --data "$DATA" \
        --out "$OUT" --split "${SPLIT:-val}" --episodes "${EPISODES:-40}" "${DARGS[@]}" &
      PIDS+=($!)
    done
    rc=0; for p in "${PIDS[@]}"; do wait "$p" || rc=1; done
    "$PY" - "$OUT" <<'PY'
import json, sys
from pathlib import Path
for f in sorted(Path(sys.argv[1]).glob("*.json")):
    r = json.loads(f.read_text())
    print(f"{r['draft']:>20}  replay AL {r['replay_al']:.4f}  ({r['n_turns']} turns, {r['n_tokens']:,} tokens, split {r['split']})")
PY
    exit $rc
    ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
