#!/usr/bin/env bash
# One Ray node for a split of one machine's GPUs between the vLLM replicas and RoboLab's Isaac Apps (PEAR's
# scripts/start_ray_node.sh gives a whole machine to one role). Same settings as that script, with the node's GPUs named
# by CUDA_VISIBLE_DEVICES. The RoboLab role uses the Isaac Sim 6.0.1 environment of install_robolab60.sh.
#   PEAR_ROOT=<PEAR checkout> WORK_DIR=<PEAR work dir> bash start_ray_split.sh rollout 0,1,2,3,4          # the head
#   PEAR_ROOT=<PEAR checkout> WORK_DIR=<PEAR work dir> bash start_ray_split.sh robolab 5,6,7 <head ip>:6379
# Optional: LOCAL_DIR (local-disk scratch, default /var/tmp/$USER/pear), RAY_TMPDIR (default /tmp/ray_$USER: Ray's socket
# paths must stay under 107 bytes), ROBOLAB_ENV (default robolab60), NVIDIA_GRAPHICS_DIR (the driver's graphics
# libraries extracted from its runfile, default $WORK_DIR/robolab_runtime/nvidia-graphics/<driver version>).
# Derived from mit-han-lab/pear scripts/start_ray_node.sh (Apache License 2.0).
set -u
ROOT=${PEAR_ROOT:?the PEAR checkout}; WORK_DIR=${WORK_DIR:?the PEAR work directory}
LOCAL_DIR=${LOCAL_DIR:-/var/tmp/$USER/pear}; RAY_TMPDIR=${RAY_TMPDIR:-/tmp/ray_$USER}
cd "$ROOT" || exit 1
ROLE=${1:?rollout | robolab}
GPUS=${2:?gpu list}
HEAD_ADDRESS=${3:-}
GPU_N=$(echo "$GPUS" | tr ',' '\n' | wc -l)
VERL_ENV=$WORK_DIR/envs/verl
mkdir -p "$LOCAL_DIR" "$RAY_TMPDIR"
export CUDA_VISIBLE_DEVICES=$GPUS
if [ "$ROLE" = rollout ]; then
  source scripts/gpu_process_variables.sh "$VERL_ENV"
  PYTHONPATH=$ROOT/pear/utils/sitecustomize exec "$VERL_ENV/bin/ray" start --block --disable-usage-stats \
    --head --port=6379 --include-dashboard=false \
    --num-cpus=120 --num-gpus="$GPU_N" --resources="{\"rollout\": $GPU_N, \"libero\": 16}" \
    --temp-dir="$RAY_TMPDIR" --object-store-memory=$((64 << 30)) \
    --min-worker-port=3000 --max-worker-port=5999
elif [ "$ROLE" = robolab ]; then
  : "${HEAD_ADDRESS:?the address of the head}"
  DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)
  SIM_RUNTIME_DIR=$WORK_DIR/robolab_runtime
  G=${NVIDIA_GRAPHICS_DIR:-$SIM_RUNTIME_DIR/nvidia-graphics/$DRIVER}
  # the Isaac Sim 6.0.1 environment: 5.1 (envs/robolab, PEAR's lock) crashes on drivers 580 and newer
  export ROBOLAB_PYTHON=$WORK_DIR/envs/${ROBOLAB_ENV:-robolab60}/bin/python
  export ROBOLAB_LOCAL_DIR=$LOCAL_DIR/robolab_sim
  export ROBOLAB_OMNI_CONFIG_PATH=$SIM_RUNTIME_DIR/omni_config
  export ROBOLAB_HOST_LIB_DIR=$SIM_RUNTIME_DIR/host/lib
  # with a full driver install the ICD and the EGL vendor file are in the system paths: then G may not exist
  if [ -e "$G/nvidia_icd.json" ]; then
    export ROBOLAB_VULKAN_ICD=$G/nvidia_icd.json          # read by patch_robolab_icd.py's switch
    # the NVIDIA Vulkan driver initializes through EGL: libglvnd finds the NVIDIA EGL vendor file here
    export __EGL_VENDOR_LIBRARY_DIRS=$G/egl_vendor.d
  fi
  for path in "$ROBOLAB_PYTHON" "$ROBOLAB_OMNI_CONFIG_PATH/omniverse.toml" "$ROBOLAB_HOST_LIB_DIR"; do
    [ -e "$path" ] || { echo "$path is missing"; exit 1; }
  done
  mkdir -p "$ROBOLAB_LOCAL_DIR"
  export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
  PYTHONPATH=$ROOT/pear/utils/sitecustomize:$ROOT exec "$VERL_ENV/bin/ray" start --block --disable-usage-stats \
    --address="$HEAD_ADDRESS" \
    --num-cpus=0 --num-gpus="$GPU_N" --resources="{\"robolab\": $GPU_N}" \
    --object-store-memory=$((8 << 30))
else
  echo "unknown role $ROLE"; exit 1
fi
