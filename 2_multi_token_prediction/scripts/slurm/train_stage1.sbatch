#!/usr/bin/env bash
#SBATCH --job-name=fr-mtp-stage1
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --exclusive
#SBATCH --time=12:00:00
# Example only: the stage-1 (B7) training step as it was run, 2 nodes x 8 GPUs = 16 ranks, one torchrun per node.
# Prep / merge / check first on one node (scripts/train_drafter.sh with STEPS="prep merge check"), then:
#   WORK=<work dir with data/> TARGET_MODEL=... DRAFT_INIT=... sbatch scripts/slurm/train_stage1.sbatch
# Add your cluster's --account / --partition / --qos lines.  Measured: 60,000 steps in 8 h 28 m on 16 H200.
set -euo pipefail
ROOT=${FR_MTP_ROOT:?FR_MTP_ROOT = the 2_multi_token_prediction dir (sbatch copies this script)}
[[ -f ${FR_MTP_ENV:-$ROOT/third_party/env.sh} ]] && source "${FR_MTP_ENV:-$ROOT/third_party/env.sh}"
source "$ROOT/configs/stage1_b7.env"
: "${WORK:?WORK}" "${TARGET_MODEL:?TARGET_MODEL}" "${DRAFT_INIT:?DRAFT_INIT}" "${DFLASH_SRC:?DFLASH_SRC}"
export TARGET_MODEL DRAFT_INIT DFLASH_SRC PYTHONPATH=$ROOT/train PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
MASTER=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
# shellcheck disable=SC2086
srun --kill-on-bad-exit=1 "$SGLANG_PYTHON" -m torch.distributed.run --nnodes "$SLURM_JOB_NUM_NODES" --nproc_per_node 8 \
  --rdzv_backend c10d --rdzv_endpoint "$MASTER:29500" --rdzv_id "$SLURM_JOB_ID" \
  "$ROOT/train/train_backbone.py" --data "$WORK/data" --out "$WORK/run" $TRAIN_ARGS ${EXTRA_TRAIN_ARGS:-}
