#!/usr/bin/env bash
# RoboLab's newest release with its isaac60 extra (Isaac Lab 3.0 beta / Isaac Sim 6.0.1, Python 3.12), next to PEAR's
# pinned RoboLab (Isaac Sim 5.1): Isaac Sim 5.1's renderer crashes at start on NVIDIA drivers 580 and newer
# (IsaacSim issues 677, 912); 6.0 runs on them. Run PEAR's own `scripts/install.sh robolab` first: this script
# installs only RoboLab's code and Python environment and reuses the assets, host libraries, omni_config and Vulkan
# ICD of PEAR's $WORK_DIR/robolab_runtime.
#   checkout: $WORK_DIR/robolab60_runtime/RoboLab     environment: $WORK_DIR/envs/robolab60
#   PEAR_ROOT=<PEAR checkout> WORK_DIR=<PEAR work dir> bash install_robolab60.sh
ROOT=${PEAR_ROOT:?the PEAR repository}; WORK_DIR=${WORK_DIR:?the work dir}; ENVS=${ENVS:-$WORK_DIR/envs}
# the RoboLab release we used (v0.3.3); origin/main moves
ROBOLAB_COMMIT=${ROBOLAB_COMMIT:-dc3383888b7279b4256312268a35a5f9046c44d3}
cd "$ROOT" || exit 1
source scripts/install/common.sh
export PATH=$ENVS/gitlfs/bin:$PATH
RT=$WORK_DIR/robolab60_runtime
CHECKOUT=$RT/RoboLab
mkdir -p "$RT"
date -u
if [ ! -d "$CHECKOUT/.git" ]; then
  git clone -q --no-checkout https://github.com/NVlabs/RoboLab.git "$CHECKOUT" || exit 1
fi
git -C "$CHECKOUT" fetch -q origin main
git -C "$CHECKOUT" checkout -q --detach --force "$ROBOLAB_COMMIT"
git -C "$CHECKOUT" log --oneline -1
grep -n "^version" "$CHECKOUT/pyproject.toml"
git -C "$CHECKOUT" lfs install --local > /dev/null
git -C "$CHECKOUT" lfs pull
echo "== uv sync --extra isaac60 (Python 3.12)"
(
  cd "$CHECKOUT"
  env -u UV_NO_CONFIG UV_PROJECT_ENVIRONMENT="$ENVS/robolab60" uv sync --extra isaac60 --python 3.12
)
echo "INSTALL60_EXIT=$?"
"$ENVS/robolab60/bin/python" -c "
import importlib.metadata as m
for p in ('isaacsim', 'isaaclab', 'robolab', 'torch', 'numpy'):
    try: print(p, m.version(p))
    except Exception as e: print(p, 'missing', e)"
du -sh "$ENVS/robolab60" "$RT"
date -u
