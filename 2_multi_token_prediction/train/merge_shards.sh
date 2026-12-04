#!/usr/bin/env bash
# Join several prep_backbone.py output dirs into one training set WITHOUT copying ~0.7 GB per episode twice.
#
# train_backbone.py takes --data DIR and reads sorted(DIR.glob("*.pt")), so a directory of symlinks to
# the real .pt files is a valid training set.  Keeping the sources separate also lets a control arm
# train on one source alone while another arm trains on all of them.
#
# Keys are "{mode}__{episode tag}" and the tag carries the suite (gen-df2__libero_10_t0_r1 vs
# gen-df2__libero_90_t0_r0), so dirs of different suites cannot collide; a collision is reported and
# the first source wins (sources are taken in the order given).
#
# Usage: merge_shards.sh OUT_DIR SRC_DIR [SRC_DIR ...]
set -euo pipefail
OUT=${1:?OUT_DIR}; shift
[[ $# -ge 1 ]] || { echo "need at least one source dir"; exit 2; }
mkdir -p "$OUT"

total=0 clashes=0
for src in "$@"; do
  [[ -d $src ]] || { echo "missing source $src"; exit 1; }
  src=$(readlink -f "$src")
  n=0
  for pt in "$src"/*.pt; do
    [[ -e $pt ]] || continue
    dst=$OUT/$(basename "$pt")
    if [[ -e $dst ]]; then
      [[ $(readlink -f "$dst") == $(readlink -f "$pt") ]] || { echo "CLASH $(basename "$pt") (keeping first)"; clashes=$((clashes + 1)); }
      continue
    fi
    ln -s "$(readlink -f "$pt")" "$dst"
    n=$((n + 1))
  done
  echo "  $src: +$n episodes"
  total=$((total + n))
done
echo "MERGE_DONE out=$OUT episodes=$(find "$OUT" -name '*.pt' | wc -l) added=$total clashes=$clashes"
