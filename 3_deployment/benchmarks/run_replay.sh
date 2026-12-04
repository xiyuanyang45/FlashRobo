#!/usr/bin/env bash
# Replay recorded FlashRobo-27B episodes against a running server, one request at a time, and time every turn:
# the measurement behind Figures 8 and 9. The history is the recorded one (the same context for every system) and
# each turn is forced to its recorded length (ignore_eos + max_tokens), so every system generates the same tokens.
#   PORT=8000 NAME=flashrobo OUT=<results dir> bash run_replay.sh      (BENCH_DIR: where the dataset is downloaded)
# Then: python e2e_tps.py <results dir> [<other results dir>]           (end-to-end tok/s, Figure 8)
#       python ctx_table.py <server log> <results dir>/turns.jsonl <prefix>   (megakernel only, Figure 9)
set -euo pipefail

PORT=${PORT:-8000}
NAME=${NAME:-flashrobo}
OUT=${OUT:?a results directory}
BENCH_DIR=${BENCH_DIR:-./infer-bench}
EPISODES=${EPISODES:-8}  # per benchmark (the first N episodes, sorted)
PYTHON=${PYTHON:-python}
# the replay harness and the traces (32 recorded episodes per benchmark, contexts up to 128k), public on the Hub
BENCH_REPO=DCTR/ours-infer-bench
BENCH_REV=171ab8249cd91b92c7464bb1e5d0ec0a860b85b5

if [ ! -f "$BENCH_DIR/replay.py" ]; then
  hf download "$BENCH_REPO" --repo-type dataset --revision "$BENCH_REV" --local-dir "$BENCH_DIR"
fi
until curl -s -m 2 "localhost:$PORT/v1/models" | grep -q "\"$NAME\""; do sleep 3; done
echo "server up: $(date -u +%T)"
"$PYTHON" "$BENCH_DIR/replay.py" --base-url "http://127.0.0.1:$PORT" --model "$NAME" --traces "$BENCH_DIR/traces" \
  --datasets libero,libero_pro,robodojo,robolab --episodes "$EPISODES" --concurrency 1 --length recorded \
  --temperature 1.0 --top-p 0.95 --effort xhigh --keep-text 1 --out "$OUT"
