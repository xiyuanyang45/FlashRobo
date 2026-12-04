#!/usr/bin/env bash
# Clone PEAR (mit-han-lab/pear) at the commit the TP2 patches are written against and apply them in order.
#   bash checkout_pear.sh [target dir, default ./pear]
# Then install PEAR's server environment as PEAR's README describes (scripts/install.sh server) and continue with
# build.sh and serve.sh.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
DEST=${1:-pear}
PEAR_REPO=${PEAR_REPO:-https://github.com/mit-han-lab/pear.git}
PEAR_COMMIT=b8dbee647068c3e5bfec389e7236d0b29174e6ef

if [ ! -d "$DEST/.git" ]; then
  git clone "$PEAR_REPO" "$DEST"
fi
cd "$DEST"
git checkout --detach "$PEAR_COMMIT"
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "error: $DEST has local changes; use a fresh checkout" >&2
  exit 1
fi

for p in "$HERE"/patches/000*.patch; do
  git apply --check "$p"
  git apply "$p"
  echo "applied $(basename "$p")"
done
echo "PEAR $PEAR_COMMIT with the TP2 patches is in $(pwd)"
