#!/usr/bin/env bash
# One SGLang server (target policy [+ drafter]) on the given GPUs, plus one libero_driver.py shard against it.
# The driver writes OUT/episodes/<suite>_t<task>_r<trial>/{episode.json,turns.jsonl,system_prompt.txt,frames/};
# an episode whose episode.json exists is skipped, so re-running the same command resumes.
#
# Env (required): TARGET_MODEL  OUT  PLAN  GPUS (e.g. 0,1)
# Env (optional): DRAFT (servable drafter dir; "none" = plain autoregressive decoding; default none)
#                 PORT (default 31000)  SHARD (RANK/WORLD, default 0/1)  CONC  TP  MEM_FRACTION  SERVER_EXTRA
#                 ENV_CLASS (default pear.envs.libero.env.LiberoEnv)  SIM_FAMILY (libero | libero_pro | libero_plus)
#                 DRIVER_EXTRA (more libero_driver.py flags)
# Paths (from third_party/env.sh, written by install/install.sh): SGLANG_PYTHON PEAR_ROOT PEAR_WORK_DIR LIBERO_MESA_DIR
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
[[ -f ${FR_MTP_ENV:-$ROOT/third_party/env.sh} ]] && source "${FR_MTP_ENV:-$ROOT/third_party/env.sh}"
source "$ROOT/configs/serve.env"
source "$ROOT/configs/rollouts.env"
: "${TARGET_MODEL:?TARGET_MODEL}" "${OUT:?OUT}" "${PLAN:?PLAN}" "${GPUS:?GPUS}"
: "${SGLANG_PYTHON:?SGLANG_PYTHON (run install/install.sh)}" "${PEAR_ROOT:?PEAR_ROOT}" "${PEAR_WORK_DIR:?PEAR_WORK_DIR}"
DRAFT=${DRAFT:-none}; PORT=${PORT:-31000}; SHARD=${SHARD:-0/1}
ENV_CLASS=${ENV_CLASS:-pear.envs.libero.env.LiberoEnv}; SIM_FAMILY=${SIM_FAMILY:-libero}
SIM_ENV=$PEAR_WORK_DIR/envs/$SIM_FAMILY
TP=$(echo "$GPUS" | tr , '\n' | wc -l)
NAME=rollout-$(echo "$SHARD" | tr / -)
TMPB=${TMPDIR:-/tmp}/fr_mtp_${NAME}_$PORT
mkdir -p "$OUT/servers" "$TMPB/srv" "$TMPB/sim"
LOG=$OUT/servers/$NAME

SPEC=()
if [[ $DRAFT != none ]]; then
  # --speculative-num-draft-tokens MUST equal the drafter's block size; a mismatch runs silently wrong
  NDT=$("$SGLANG_PYTHON" -c "import json,sys; print(json.load(open(sys.argv[1]))['dflash_config']['block_size'])" "$DRAFT/config.json")
  SPEC=(--speculative-algorithm "$SPEC_ALGO" --speculative-draft-model-path "$DRAFT"
        --speculative-num-draft-tokens "$NDT" --speculative-draft-attention-backend "$DRAFT_ATTN")
fi
echo "$(date -u +%T) shard=$SHARD gpus=$GPUS tp=$TP port=$PORT target=$TARGET_MODEL draft=$DRAFT plan=$PLAN" | tee "$LOG.manifest"
# shellcheck disable=SC2086
( export CUDA_VISIBLE_DEVICES=$GPUS TMPDIR=$TMPB/srv SGLANG_CACHE_DIR=$TMPB/sglang TRITON_CACHE_DIR=$TMPB/triton
  exec "$SGLANG_PYTHON" -m sglang.launch_server --model-path "$TARGET_MODEL" --host 127.0.0.1 --port "$PORT" \
    --served-model-name "$NAME" --tp-size "$TP" --mem-fraction-static "$MEM_FRACTION" $SERVER_EXTRA "${SPEC[@]}" \
    > "$LOG.server.out" 2> "$LOG.server.err" ) &
SPID=$!
trap 'kill "$SPID" 2>/dev/null || true' EXIT
# first start: ~10-17 min (JIT kernels + the drafter's CUDA-graph capture); a quiet log there is normal
ok=0
for _ in $(seq 1 240); do
  kill -0 "$SPID" 2>/dev/null || break
  curl -fsS "http://127.0.0.1:$PORT/health" > /dev/null 2>&1 && { ok=1; break; }
  sleep 10
done
[[ $ok == 1 ]] || { echo "SERVER_FAILED shard=$SHARD (see $LOG.server.err)"; tail -n 30 "$LOG.server.err"; exit 1; }
curl -fsS "http://127.0.0.1:$PORT/v1/models" | grep -q "\"$NAME\"" || { echo "another server answers on port $PORT"; exit 1; }
echo "$(date -u +%T) server up"

rc=0
# shellcheck disable=SC2086
env TMPDIR="$TMPB/sim" PYTHONPATH="$PEAR_ROOT:$HERE/envs" \
  LIBERO_PYTHON="$SIM_ENV/bin/python" LIBERO_CONFIG_PATH="$SIM_ENV/etc/libero" LIBERO_MESA_DIR="$LIBERO_MESA_DIR" \
  "$SIM_ENV/bin/python" "$HERE/libero_driver.py" --base-url "http://127.0.0.1:$PORT" --model "$NAME" \
    --plan "$PLAN" --shard "$SHARD" --concurrency "$CONC" --env-class "$ENV_CLASS" --out "$OUT" ${DRIVER_EXTRA:-} \
  > "$LOG.driver.log" 2>&1 || rc=$?
n=$(find "$OUT/episodes" -mindepth 2 -maxdepth 2 -name episode.json 2>/dev/null | wc -l)
echo "$(date -u +%T) ROLLOUTS_DONE shard=$SHARD driver_rc=$rc episodes_in_out=$n"
exit $rc
