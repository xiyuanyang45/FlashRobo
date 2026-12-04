#!/usr/bin/env bash
# CPU-only checks (no GPU, no models): shell syntax, Python byte-compile, and the unit / regression tests.
#   scripts/cpu_tests.sh            (PYTHON defaults to SGLANG_PYTHON from third_party/env.sh, else python3; needs torch)
# The driver test imports PEAR: it runs when PEAR_ROOT (or third_party/pear) exists, else it is skipped.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
[[ -f ${FR_MTP_ENV:-$ROOT/third_party/env.sh} ]] && source "${FR_MTP_ENV:-$ROOT/third_party/env.sh}"
PY=${PYTHON:-${SGLANG_PYTHON:-python3}}
cd "$ROOT"
for f in $(find . -path ./third_party -prune -o -name '*.sh' -print -o -name '*.sbatch' -print -o -name '*.env' -print); do
  bash -n "$f"
done
echo "[ok ] bash -n on every script"
"$PY" -m py_compile $(find . -path ./third_party -prune -o -name '*.py' -print)
find . -path ./third_party -prune -o -name __pycache__ -type d -print | xargs rm -rf
echo "[ok ] py_compile on every .py"
(cd train && "$PY" test_split.py)
PYTHONPATH=train "$PY" eval/test_eval.py
PEAR=${PEAR_ROOT:-$ROOT/third_party/pear}
if [[ -d $PEAR/pear ]]; then
  PYTHONPATH=$PEAR:$ROOT/data:$ROOT/data/envs "$PY" data/test_driver_plan.py
else
  echo "[skip] data/test_driver_plan.py (no PEAR checkout; run install/install.sh or set PEAR_ROOT)"
fi
find . -path ./third_party -prune -o -name __pycache__ -type d -print | xargs rm -rf
echo "CPU_TESTS_DONE"
