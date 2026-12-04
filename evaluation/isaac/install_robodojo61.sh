#!/usr/bin/env bash
# Builds the RoboDojo simulator environment on Isaac Sim 6.1 from pinned sources: RoboDojo at the head of its PR 74
# (the Isaac Sim 6.1 recipe, `contrib/isaacsim61/`), Isaac Sim 6.1.0 wheels, Isaac Lab / cuRobo / XPolicyLab at PR 74's
# pinned revisions, Python 3.12 and the Assets, laid out where PEAR's RoboDojo env looks for them (`pear/envs/robodojo`:
# ROBODOJO_ROOT, ROBODOJO_KIT_EXTS_DIR, the Isaac Lab headless rendering experience). Our RoboDojo results ran on an
# environment built by hand on 2026-11-16 with this recipe (README.md lists what those machines reported); this script
# codifies the recipe and has not yet been run end to end on a fresh machine.
#
#   OMNI_KIT_ACCEPT_EULA=YES bash install_robodojo61.sh <WORK_DIR>     (WORK_DIR: PEAR's work directory)
#
# Layout written (the paths PEAR expects, under WORK_DIR):
#   envs/robodojo61/          Python 3.12 venv with isaacsim[all,extscache]==6.1.0 and the pinned packages
#   robodojo_runtime/RoboDojo checkout at PR 74's head, submodules at PR 74's pins, patches applied (prepare.py)
#   robodojo_runtime/kit_exts Kit extension cache directory (empty; filled by the first warm-up)
#   bin/git-lfs               (the Assets are LFS objects), when git-lfs is not installed
# Pins (verified against PR 74's install.sh at commit 538f838b on 2026-11-18):
ROBODOJO_REPO=https://github.com/RoboDojo-Benchmark/RoboDojo.git
ROBODOJO_PR=74
ROBODOJO_COMMIT=538f838b2be45889e02eae50665e9b9f47d4880e   # PR 74 head, 2026-10-19: "[compat] Replace single-task verifier..."
ISAACLAB_COMMIT=afca7b09d60d8beb9c1cb28b43066499940b969b   # third_party/IsaacLab (yuechen0614/IsaacLab), PR 74 pin
CUROBO_COMMIT=895c6517243f8cb091c73c018c8167192d39599a     # third_party/curobo (yuechen0614/curobo), PR 74 pin
XPOLICYLAB_COMMIT=4a6b28475872317d46a5288f772a8bc82826407a # XPolicyLab, PR 74 pin
ISAACSIM_VERSION=6.1.0
PYTHON=${PYTHON:-python3.12}
GIT_LFS_VERSION=3.6.1
set -euo pipefail
: "${OMNI_KIT_ACCEPT_EULA:?Review the NVIDIA Omniverse license, then set OMNI_KIT_ACCEPT_EULA=YES}"
WORK_DIR=${1:?WORK_DIR, PEAR's work directory}
mkdir -p "$WORK_DIR/envs" "$WORK_DIR/robodojo_runtime/kit_exts" "$WORK_DIR/bin"
# PyPI directly (a local package mirror may lack llvmlite and other wheels Isaac Sim pulls); Isaac's own index for
# the isaacsim wheels
export PIP_INDEX_URL=https://pypi.org/simple PIP_CONFIG_FILE=/dev/null

# 1. git-lfs (the Assets)
if ! command -v git-lfs > /dev/null && [ ! -x "$WORK_DIR/bin/git-lfs" ]; then
  curl -sSL "https://github.com/git-lfs/git-lfs/releases/download/v$GIT_LFS_VERSION/git-lfs-linux-amd64-v$GIT_LFS_VERSION.tar.gz" \
    | tar xz -C "$WORK_DIR/bin" --strip-components=1 "git-lfs-$GIT_LFS_VERSION/git-lfs"
fi
export PATH=$WORK_DIR/bin:$PATH
git lfs install --skip-repo

# 2. the checkout at PR 74's head, submodules at its pins (the Isaac Sim 6.1 recipe applies its patches to them)
DOJO=$WORK_DIR/robodojo_runtime/RoboDojo
if [ ! -d "$DOJO/.git" ]; then
  git clone "$ROBODOJO_REPO" "$DOJO"
fi
cd "$DOJO"
git fetch origin "pull/$ROBODOJO_PR/head:pr$ROBODOJO_PR"
git checkout --detach "$ROBODOJO_COMMIT"
git submodule update --init third_party/IsaacLab third_party/curobo XPolicyLab
git -C third_party/IsaacLab fetch origin "$ISAACLAB_COMMIT" && git -C third_party/IsaacLab checkout --detach "$ISAACLAB_COMMIT"
git -C third_party/curobo fetch origin "$CUROBO_COMMIT" && git -C third_party/curobo checkout --detach "$CUROBO_COMMIT"
git -C XPolicyLab fetch origin "$XPOLICYLAB_COMMIT" && git -C XPolicyLab checkout --detach "$XPOLICYLAB_COMMIT"
# (keep .git/modules in any package of this tree: cuRobo asks setuptools-scm for its version at import time)

# 3. the Python 3.12 environment, PR 74's installer (isaacsim wheels, pinned constraints, patches, editable installs)
ENV=$WORK_DIR/envs/robodojo61
[ -x "$ENV/bin/python" ] || "$PYTHON" -m venv "$ENV"
export ROBODOJO61_ENV=$ENV
bash contrib/isaacsim61/install.sh          # pins: 'isaacsim[all,extscache]==6.1.0' from pypi.nvidia.com,
                                             # contrib/isaacsim61/constraints.txt, prepare.py (isaaclab61.patch,
                                             # robodojo61-portable.patch, isaac61_compat.py, surface_cloth61.py)
"$ENV/bin/python" -c "from importlib.metadata import version; v = version('isaacsim'); assert v.startswith('$ISAACSIM_VERSION'), v; print('isaacsim', v)"

# 4. the Assets (LFS; ~66 GB) and the embodiment paths
bash scripts/init_assets.sh
"$ENV/bin/python" utils/update_embodiment_config_path.py

# 5. the record of what was built
{
  echo "built $(date -u +%Y-%m-%dT%H:%M:%SZ) on $(hostname)"
  echo "robodojo_python $("$ENV/bin/python" -c 'import sys; print(sys.version.split()[0])')"
  "$ENV/bin/python" -m pip list --format=freeze | grep -iE "^(isaacsim|isaaclab|torch|warp-lang|numpy|nvidia-curobo|curobo|omegaconf|hydra-core|gymnasium|cuda-core|cuda-bindings)" | sed "s/^/robodojo_pip /"
  for d in . third_party/IsaacLab third_party/curobo XPolicyLab; do echo "robodojo_git $(basename $(realpath $d)) $(git -C $d log -1 --format=%H)"; done
  du -sh Assets | sed "s/^/robodojo_assets /"
} | tee "$WORK_DIR/robodojo_runtime/MANIFEST.txt"
echo "done: $ENV, $DOJO (record: $WORK_DIR/robodojo_runtime/MANIFEST.txt)"
