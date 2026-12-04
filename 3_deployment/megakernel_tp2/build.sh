#!/usr/bin/env bash
# Build the TP2 decode megakernel and the draft kernel ahead of the server (otherwise the first server start builds them).
#   PEAR_DIR=<patched PEAR checkout> WORK_DIR=<dir that PEAR's scripts/install.sh built> bash build.sh
#       on a B300 machine: torch's cpp_extension JIT build of torch.ops.pear_deploy_blackwell_nvfp4_tp2 and of the
#       draft kernel, for this GPU's architecture (sm_103a), into $LOCAL_DIR/torch_extensions; the GPU is only queried
#       for its compute capability.
#   PEAR_DIR=... WORK_DIR=... bash build.sh --compile-only
#       no GPU needed: nvcc compiles megakernel.cu for sm_103a with the TP2 flags into an object file, to check that
#       the sources build (the flags are the ones extension.py passes; nothing is loaded).
set -euo pipefail

PEAR_DIR=${PEAR_DIR:?the PEAR checkout that checkout_pear.sh patched}
WORK_DIR=${WORK_DIR:?the directory PEAR scripts/install.sh built}
SERVER_ENV=${SERVER_ENV:-$WORK_DIR/envs/server}
LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear}
export WORK_DIR LOCAL_DIR
# shellcheck disable=SC1091
source "$PEAR_DIR/scripts/gpu_process_variables.sh" "$SERVER_ENV"
cd "$PEAR_DIR"
export PYTHONPATH=$PEAR_DIR${PYTHONPATH:+:$PYTHONPATH}

if [ "${1:-}" = "--compile-only" ]; then
  OUT=${OUT:-$LOCAL_DIR/tp2_compile_check}
  mkdir -p "$OUT"
  # the TP2 build's -D flags (tp_shapes.py) and torch's include paths, from the server environment
  FLAGS=$(python -c "from pear.models.qwen3_5.deploy.blackwell.nvfp4.tp_shapes import TpShapes; print(' '.join(TpShapes.of(2).cuda_flags()))")
  INC=$(python -c "import torch.utils.cpp_extension as c, sysconfig; print(' '.join('-I' + p for p in [*c.include_paths(), sysconfig.get_paths()['include']]))")
  echo "TP2 flags: $FLAGS"
  # shellcheck disable=SC2086
  "$CUDA_HOME/bin/nvcc" -std=c++17 -gencode=arch=compute_103a,code=sm_103a -O3 -lineinfo \
    -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ \
    -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr --compiler-options '-fPIC' \
    -DTORCH_EXTENSION_NAME=pear_deploy_blackwell_nvfp4_tp2 -DTORCH_API_INCLUDE_EXTENSION_H -D_GLIBCXX_USE_CXX11_ABI=1 \
    $INC $FLAGS -c pear/models/qwen3_5/deploy/blackwell/nvfp4/csrc/megakernel.cu -o "$OUT/megakernel_tp2.o"
  echo "BUILD_OK $OUT/megakernel_tp2.o"
  exit 0
fi

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} PEAR_TP=2 MAX_JOBS=${MAX_JOBS:-32}
for c in pear.models.qwen3_5.deploy.blackwell.nvfp4.extension:BlackwellNvfp4Tp2Extension \
         pear.models.qwen3_5.deploy.blackwell.nvfp4.draft.extension:BlackwellNvfp4DraftExtension; do
  python -c "import pkgutil; pkgutil.resolve_name('$c').load(); print('BUILT $c')"
done
