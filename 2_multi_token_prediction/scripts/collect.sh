#!/usr/bin/env bash
# Collect the policy's own LIBERO rollouts for drafter training, fanned out over the local GPUs.
#
#   TARGET_MODEL=<policy dir> [ROLLOUT_DRAFT=<drafter dir>] [GPUS=0,1,...] [TP=2] \
#     scripts/collect.sh <out dir> <plan | four_suites | libero90 | stage2 | stage2_heldout | eval_libero | eval_pro>
#
# The GPU list is cut into servers of TP GPUs each; server i runs driver shard i/N, all writing into <out dir>
# (episodes are strided over the shards; finished episodes are skipped, so re-running resumes).
# ROLLOUT_DRAFT only makes collection faster (verification keeps the text target-distributed); default none.
# Named plans come from configs/rollouts.env; libero90 sets its env class, eval_pro the LIBERO-Pro sim env.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/configs/serve.env"
source "$ROOT/configs/rollouts.env"
OUT=${1:?usage: collect.sh <out dir> <plan or plan name>}; WHICH=${2:?plan or plan name}
case $WHICH in
  four_suites)    PLAN=$PLAN_FOUR_SUITES ;;
  libero90)       PLAN=$PLAN_LIBERO90; export ENV_CLASS=${ENV_CLASS:-$ENV_CLASS_LIBERO90} ;;
  stage2)         PLAN=$PLAN_STAGE2 ;;
  stage2_heldout) PLAN=$PLAN_STAGE2_HELDOUT ;;
  eval_libero)    PLAN=$PLAN_EVAL_LIBERO ;;
  eval_pro)       PLAN=$PLAN_EVAL_PRO; export SIM_FAMILY=${SIM_FAMILY:-libero_pro} \
                    ENV_CLASS=${ENV_CLASS:-pear.envs.libero_pro.env.LiberoProEnv} ;;
  *:*)            PLAN=$WHICH ;;
  *)              echo "unknown plan '$WHICH'"; exit 2 ;;
esac
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}
IFS=, read -r -a G <<< "$GPUS"
(( ${#G[@]} % TP == 0 )) || { echo "GPUS=$GPUS is not a multiple of TP=$TP"; exit 2; }
N=$(( ${#G[@]} / TP ))
BASE_PORT=${BASE_PORT:-31000}
mkdir -p "$OUT"
echo "COLLECT out=$OUT servers=$N tp=$TP plan=$PLAN draft=${ROLLOUT_DRAFT:-none}"
PIDS=()
for i in $(seq 0 $((N - 1))); do
  gpus=$(IFS=,; echo "${G[*]:$((i * TP)):$TP}")
  ( sleep $((i * 20))                   # stagger weight loads / graph captures
    OUT=$OUT PLAN=$PLAN GPUS=$gpus PORT=$((BASE_PORT + i)) SHARD=$i/$N DRAFT=${ROLLOUT_DRAFT:-none} \
      bash "$ROOT/data/run_rollouts.sh" ) &
  PIDS+=($!)
done
rc=0
for p in "${PIDS[@]}"; do wait "$p" || rc=1; done
echo "COLLECT_DONE out=$OUT episodes=$(find "$OUT/episodes" -mindepth 2 -maxdepth 2 -name episode.json | wc -l) rc=$rc"
exit $rc
