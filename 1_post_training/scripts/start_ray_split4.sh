#!/usr/bin/env bash
# Modified from mit-han-lab/pear (Apache-2.0) by FlashRobo: scripts/start_ray_node.sh for one 8 x H100 machine that
# holds two Ray nodes (LAYOUT=split4 of scripts/train.sh): PEAR gives a whole machine to one role, here the trainer
# takes 4 GPUs and one TP4 vLLM replica (with LIBERO's CPU simulators) the other 4. Start the head first; each call
# stays in the foreground until Ray stops.
#   PEAR_DIR=<patched PEAR tree> WORK_DIR=<PEAR's install dir> bash scripts/start_ray_split4.sh trainer 0,1,2,3
#   PEAR_DIR=... WORK_DIR=... bash scripts/start_ray_split4.sh rollout 4,5,6,7 <head ip>:6379
# The RoboDojo simulator machines join with PEAR's own: bash scripts/start_ray_node.sh robodojo <head ip>:6379
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd -P)
ROOT=$(cd "${PEAR_DIR:-$HERE/3rdparty/pear}" && pwd -P)
ROLE=${1:?trainer | rollout}
GPUS=${2:?the GPU list of this node, e.g. 0,1,2,3}
HEAD_ADDRESS=${3:-}
cd "$ROOT"

WORK_DIR=${WORK_DIR:?the directory PEAR scripts/install.sh built}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear}  # the machine's own disk, not a shared file system
LIBERO_SLOTS=${LIBERO_SLOTS:-24}  # LIBERO simulator processes on the rollout node, one session each
OBJECT_STORE_GB=${OBJECT_STORE_GB:-64}

GPU_N=$(echo "$GPUS" | tr ',' '\n' | wc -l)
export CUDA_VISIBLE_DEVICES=$GPUS
export WORK_DIR LOCAL_DIR
# shellcheck source=/dev/null
source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
# two nodes on one machine: their own Ray temp directories (a socket path must stay under 107 bytes), worker-port
# ranges and dashboard-agent ports
RAY_TMPDIR=${RAY_TMPDIR:-$LOCAL_DIR/ray}
mkdir -p -m 700 "$LOCAL_DIR"
case "$ROLE" in
  trainer)
    TEMP_DIR=$RAY_TMPDIR
    NODE_ARGS=(--head --port=6379 --include-dashboard=false --num-cpus=60 --resources="{\"trainer\": $GPU_N}"
      --min-worker-port=3000 --max-worker-port=4499)
    ;;
  rollout)
    : "${HEAD_ADDRESS:?the address of the head, <ip>:6379}"
    TEMP_DIR=${RAY_TMPDIR}_r
    NODE_ARGS=(--address="$HEAD_ADDRESS" --num-cpus=120 --resources="{\"rollout\": $GPU_N, \"libero\": $LIBERO_SLOTS}"
      --dashboard-agent-listen-port=52375 --min-worker-port=4500 --max-worker-port=5999)
    ;;
  *)
    echo "unknown role $ROLE (trainer | rollout)" >&2
    exit 1
    ;;
esac
mkdir -p "$TEMP_DIR"
PYTHONPATH=$ROOT/pear/utils/sitecustomize exec "$VERL_ENV/bin/ray" start --block --disable-usage-stats \
  --num-gpus="$GPU_N" --temp-dir="$TEMP_DIR" --object-store-memory=$((OBJECT_STORE_GB << 30)) "${NODE_ARGS[@]}"
