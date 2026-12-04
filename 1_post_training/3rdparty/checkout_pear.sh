#!/usr/bin/env bash
# The PEAR tree FlashRobo trains with: mit-han-lab/pear at the pinned commit, with patches/ applied and the new files
# of flashrobo_rl/ copied in (pear/envs/*.py, pear/trainer/*.py). Modelled on PEAR's own 3rdparty/verl checkout.
# Idempotent: a patch that is already applied is skipped; one that applies neither way stops the script.
#   bash 3rdparty/checkout_pear.sh [<dir>]           builds <dir> (default: 3rdparty/pear) or brings it up to date
#   bash 3rdparty/checkout_pear.sh --check [<dir>]   only checks that <dir> is the commit + patches + files
# Then install PEAR's environments in it as its README says (bash scripts/install.sh ...: verl, libero, robodojo).
set -euo pipefail

PEAR_URL=https://github.com/mit-han-lab/pear.git
# "[misc] feat: the first version of PEAR" (2026-11-13), the commit our patches and the released model use
PEAR_COMMIT=f32aa1f7c2ec9c3f45630cc9f8541b3201e8e087

HERE=$(cd "$(dirname "$0")" && pwd -P)
NEW_FILES=$(cd "$HERE/../flashrobo_rl" && pwd -P)
MODE=build
if [ "${1:-}" = --check ]; then
  MODE=check
  shift
fi
DIR=${1:-$HERE/pear}

fail() {
  echo "checkout_pear: $*" >&2
  exit 1
}

if [ ! -d "$DIR/.git" ]; then
  [ "$MODE" = check ] && fail "$DIR is not a git checkout: run bash $0 $DIR"
  [ -e "$DIR" ] && fail "$DIR exists but is not a git checkout: remove it or give another directory"
  # a partial checkout is built beside the target and renamed into place, so a failed build leaves nothing behind
  PARTIAL=$(mktemp -d "${DIR%/}.partial.XXXXXX")
  trap 'rm -rf "$PARTIAL"' EXIT
  git -C "$PARTIAL" init -q
  git -C "$PARTIAL" fetch -q --depth 1 "$PEAR_URL" "$PEAR_COMMIT"
  git -C "$PARTIAL" -c advice.detachedHead=false checkout -q FETCH_HEAD
  mv "$PARTIAL" "$DIR"
  trap - EXIT
  echo "cloned $PEAR_URL at ${PEAR_COMMIT:0:8} into $DIR"
fi

HEAD=$(git -C "$DIR" rev-parse HEAD)
[ "$HEAD" = "$PEAR_COMMIT" ] || fail "$DIR is at $HEAD, not $PEAR_COMMIT"

# the patches, in order: applied (reverse applies cleanly), to apply (forward applies cleanly), or neither (stop)
for patch in "$HERE"/patches/*.patch; do
  name=$(basename "$patch")
  if git -C "$DIR" apply --reverse --check "$patch" 2> /dev/null; then
    echo "already applied: $name"
  elif [ "$MODE" = check ]; then
    fail "not applied: $name"
  elif git -C "$DIR" apply --check "$patch"; then
    git -C "$DIR" apply "$patch"
    echo "applied: $name"
  else
    fail "$name does not apply to $DIR (local changes?): see the git apply error above"
  fi
done

# the new files: copied when missing or different
for source in "$NEW_FILES"/envs/*.py "$NEW_FILES"/trainer/*.py; do
  target=$DIR/pear/$(basename "$(dirname "$source")")/$(basename "$source")
  [ -e "$(dirname "$target")" ] || fail "$(dirname "$target") is missing: not a PEAR tree?"
  if cmp -s "$source" "$target"; then
    continue
  elif [ "$MODE" = check ]; then
    fail "${target#"$DIR"/} differs from flashrobo_rl/: run bash $0 $DIR"
  fi
  cp "$source" "$target"
  echo "copied: ${target#"$DIR"/}"
done

echo "PEAR at ${PEAR_COMMIT:0:8} + $(find "$HERE/patches" -name '*.patch' | wc -l) patches + flashrobo_rl/: $DIR"
