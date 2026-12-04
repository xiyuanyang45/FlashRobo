#!/usr/bin/env bash
# Pinned third-party checkouts and environments for 2_multi_token_prediction/.
#
#   bash install/install.sh [libero] [libero_pro] [libero_plus]      (default: libero)
#
# Makes, under THIRD_PARTY (default: 2_multi_token_prediction/third_party, git-ignored):
#   pear/          mit-han-lab/pear @ d604856a    the LIBERO env classes, the agent protocol, the sim installers
#   dflash/        z-lab/dflash     @ 07ebd93d    DFlash2DraftModel (the drafter's model definition)
#   sglang/        sgl-project/sglang @ 7224fce1  the serving engine (DFLASH), installed editable, no patches
#   sglang_env/    a venv with that sglang; also runs the drafter training (torch, transformers, fla kernels)
#   work/          PEAR's WORK_DIR: envs/<family> simulator venvs and src/<LIBERO checkout> per family, made by
#                  PEAR's own installer, which pins LIBERO 8f1084e3, LIBERO-plus 4976dc30, LIBERO-PRO eafdb809
#   env.sh         the exports every script in scripts/ sources (DFLASH_SRC, PEAR_ROOT, SGLANG_PYTHON, ...)
#
# Needs: git, a Python >= 3.10 (PYTHON, default python3), uv (PEAR's installer uses it), a CUDA GPU machine for
# sglang, and a Rust toolchain (cargo) because sglang's build compiles Rust extensions.  Re-running is safe:
# existing checkouts are re-pinned, existing envs are reused.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
TP=${THIRD_PARTY:-$HERE/third_party}
WORK=${WORK_DIR:-$TP/work}
PYTHON=${PYTHON:-python3}
FAMILIES=("$@"); [[ ${#FAMILIES[@]} -gt 0 ]] || FAMILIES=(libero)

PEAR_URL=https://github.com/mit-han-lab/pear.git;   PEAR_COMMIT=d604856a
DFLASH_URL=https://github.com/z-lab/dflash.git;     DFLASH_COMMIT=07ebd93db9f472af339b644bb70221ad8428328a
SGLANG_URL=https://github.com/sgl-project/sglang.git; SGLANG_COMMIT=7224fce1b5e488c9916f20ec0556d696e595d512
declare -A LIBERO_PIN=([libero]=8f1084e3 [libero_plus]=4976dc30 [libero_pro]=eafdb809)
declare -A LIBERO_DIR=([libero]=LIBERO [libero_plus]=LIBERO-plus [libero_pro]=LIBERO-PRO)

for f in "${FAMILIES[@]}"; do
  [[ -n ${LIBERO_PIN[$f]:-} ]] || { echo "unknown family '$f' (libero, libero_pro, libero_plus)"; exit 2; }
done
mkdir -p "$TP" "$WORK"

pin() {   # url dir commit
  local url=$1 dir=$2 commit=$3
  [[ -d $dir/.git ]] || git clone -q "$url" "$dir"
  git -C "$dir" fetch -q origin 2>/dev/null || true
  git -C "$dir" checkout -q "$commit"
  echo "  $(basename "$dir"): $(git -C "$dir" log --oneline -1)"
}

echo "== checkouts"
pin "$PEAR_URL" "$TP/pear" "$PEAR_COMMIT"
pin "$DFLASH_URL" "$TP/dflash" "$DFLASH_COMMIT"
pin "$SGLANG_URL" "$TP/sglang" "$SGLANG_COMMIT"

echo "== sglang (editable) into $TP/sglang_env"
[[ -x $TP/sglang_env/bin/python ]] || "$PYTHON" -m venv "$TP/sglang_env"
"$TP/sglang_env/bin/python" -m pip install -q --upgrade pip
"$TP/sglang_env/bin/python" -m pip install -e "$TP/sglang/python"
"$TP/sglang_env/bin/python" - <<'PY'
import sglang, torch, transformers
print(f"  sglang {sglang.__version__}, torch {torch.__version__}, transformers {transformers.__version__}")
PY

echo "== LIBERO simulator envs (PEAR's installer, WORK_DIR=$WORK): ${FAMILIES[*]}"
for f in "${FAMILIES[@]}"; do
  # each LIBERO family is the package `libero` with different benchmarks registered: own venv, own checkout
  (cd "$TP/pear" && unset PYTHONPATH HF_HUB_OFFLINE TRANSFORMERS_OFFLINE && WORK_DIR=$WORK bash scripts/install.sh "$f")
  co=$WORK/src/${LIBERO_DIR[$f]}
  got=$(git -C "$co" rev-parse --short=8 HEAD)
  [[ $got == "${LIBERO_PIN[$f]}" ]] || { echo "$co is at $got, expected ${LIBERO_PIN[$f]}"; exit 1; }
  echo "  $f: $co @ $got"
done

cat > "$TP/env.sh" <<EOF
# written by install/install.sh; sourced by scripts/*.sh
export DFLASH_SRC=$TP/dflash
export PEAR_ROOT=$TP/pear
export SGLANG_PYTHON=$TP/sglang_env/bin/python
export PEAR_WORK_DIR=$WORK
export LIBERO_MESA_DIR=$WORK/envs/mesa
EOF
echo "== wrote $TP/env.sh"
