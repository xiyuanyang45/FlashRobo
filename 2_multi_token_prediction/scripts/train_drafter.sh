#!/usr/bin/env bash
# Train a drafter on rollouts: prep shards -> merge -> check -> train -> export a servable dir.
#
#   TARGET_MODEL=<policy whose rollouts these are> DRAFT_INIT=<drafter to start from> [GPUS=0,...,7] \
#     scripts/train_drafter.sh <config.env> <work dir> <rollout dir>[:<mode>] [<rollout dir>[:<mode>] ...]
#
#   config:  configs/stage1_b7.env (B7 recipe) or configs/stage2_flashrobo.env (the released drafter)
#   mode:    a label that becomes part of every shard key (default gen-df2); distinct rollout dirs of the same
#            suite need distinct modes or their keys collide
#   STEPS:   any of "prep merge check train export" (default all, in that order)
#   GPUS:    GPUs for prep (one worker each); TRAIN_GPUS for training (default: the recipe's NPROC_TOTAL of them)
#
# Output: <work>/shards/<mode>/*.pt (~0.7-0.9 GB per episode), <work>/data (symlinks), <work>/run (train_backbone
# output: draft_best.safetensors, metrics.jsonl, ckpt/), <work>/drafter (servable: config.json + model.safetensors).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
[[ -f ${FR_MTP_ENV:-$ROOT/third_party/env.sh} ]] && source "${FR_MTP_ENV:-$ROOT/third_party/env.sh}"
CFG=${1:?usage: train_drafter.sh <config.env> <work dir> <rollout dir>[:mode] ...}; WORK=${2:?work dir}; shift 2
[[ $# -ge 1 ]] || { echo "need at least one rollout dir"; exit 2; }
source "$CFG"
: "${TARGET_MODEL:?TARGET_MODEL}" "${DRAFT_INIT:?DRAFT_INIT}" "${DFLASH_SRC:?DFLASH_SRC}" "${SGLANG_PYTHON:?SGLANG_PYTHON}"
export TARGET_MODEL DRAFT_INIT DFLASH_SRC
PY=$SGLANG_PYTHON
STEPS=${STEPS:-prep merge check train export}
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}
IFS=, read -r -a G <<< "$GPUS"
TRAIN=$ROOT/train
export PYTHONPATH=$TRAIN PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
mkdir -p "$WORK/shards"
has() { [[ " $STEPS " == *" $1 "* ]]; }

if has prep; then
  for spec in "$@"; do
    dir=${spec%%:*}; mode=gen-df2; [[ $spec == *:* ]] && mode=${spec##*:}
    out=$WORK/shards/$mode; mkdir -p "$out"
    # pin the episode list once, so every worker strides over the same list
    list=$out/episodes.txt
    find "$dir/episodes" -mindepth 2 -maxdepth 2 -name episode.json -printf '%h\n' | sed "s|.*/|${mode}__|" | sort > "$list"
    echo "PREP $dir -> $out: $(wc -l < "$list") episodes on ${#G[@]} GPUs"
    PIDS=()
    for i in "${!G[@]}"; do
      ( sleep $((i * 25))                    # stagger the CPU-side 27B loads
        CUDA_VISIBLE_DEVICES=${G[$i]} TRITON_CACHE_DIR=${TMPDIR:-/tmp}/fr_mtp_prep_$i \
          "$PY" "$TRAIN/prep_backbone.py" --out "$out" --episode-root "$dir" --mode-name "$mode" \
          --episode-list "$list" --shard "$i/${#G[@]}" ${PREP_ARGS:-} > "$out/prep.w$i.out" 2>&1 ) &
      PIDS+=($!)
    done
    rc=0; for p in "${PIDS[@]}"; do wait "$p" || rc=1; done
    [[ $rc == 0 ]] || { echo "prep failed, see $out/prep.w*.out"; exit 1; }
  done
fi

if has merge; then
  srcs=(); for spec in "$@"; do mode=gen-df2; [[ $spec == *:* ]] && mode=${spec##*:}; srcs+=("$WORK/shards/$mode"); done
  bash "$TRAIN/merge_shards.sh" "$WORK/data" "${srcs[@]}"
fi

if has check; then
  "$PY" "$TRAIN/check_shards.py" --data "$WORK/data" --workers 16
  bad=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['bad'])" "$WORK/data/check_shards.json")
  [[ $bad == 0 ]] || { echo "$bad bad shards: re-run with STEPS=prep after deleting them (check_shards.py --delete-bad)"; exit 1; }
fi

if has train; then
  # TRAIN_GPUS: default = the first NPROC_TOTAL of GPUS (the recipe's rank count), or all of GPUS if fewer
  if [[ -z ${TRAIN_GPUS:-} ]]; then
    k=${NPROC_TOTAL:-${#G[@]}}; (( k > ${#G[@]} )) && k=${#G[@]}
    TRAIN_GPUS=$(IFS=,; echo "${G[*]:0:$k}")
  fi
  n=$(echo "$TRAIN_GPUS" | tr , '\n' | wc -l)
  [[ $n == "${NPROC_TOTAL:-$n}" ]] || echo "NOTE: the recipe ran on $NPROC_TOTAL ranks, this run has $n: the effective batch" \
    "(ranks x --accum x --group) changes unless you adjust --accum (EXTRA_TRAIN_ARGS)"
  # shellcheck disable=SC2086
  if [[ $n == 1 ]]; then
    CUDA_VISIBLE_DEVICES=$TRAIN_GPUS "$PY" "$TRAIN/train_backbone.py" --data "$WORK/data" --out "$WORK/run" $TRAIN_ARGS ${EXTRA_TRAIN_ARGS:-}
  else
    CUDA_VISIBLE_DEVICES=$TRAIN_GPUS "$PY" -m torch.distributed.run --standalone --nproc_per_node "$n" \
      "$TRAIN/train_backbone.py" --data "$WORK/data" --out "$WORK/run" $TRAIN_ARGS ${EXTRA_TRAIN_ARGS:-}
  fi
fi

if has export; then
  "$PY" "$TRAIN/export_draft.py" --weights "$WORK/run/draft_best.safetensors" --out "$WORK/drafter" --full
  echo "servable drafter: $WORK/drafter (block size $("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['dflash_config']['block_size'])" "$WORK/drafter/config.json"))"
fi
