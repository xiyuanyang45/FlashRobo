# shellcheck shell=bash
# Sourced by eval_<benchmark>.sh: runs one benchmark through PEAR's own recipe, examples/eval/eval_<benchmark>.sh of
# the PEAR checkout, with the policy, the prompt, the token budget and the episode set of the FlashRobo evaluation.
#
# Derived from mit-han-lab/pear examples/eval/ (Apache License 2.0); see ../README.md.
#
# Required:
#   PEAR_ROOT       the PEAR checkout (../1_post_training/3rdparty/checkout_pear.sh; + ../patches for RoboLab 6.x)
#   WORK_DIR        the work directory PEAR's scripts/install.sh built (its envs/, models/, simulator runtimes)
#   GPU             PEAR's GPU config: h100 | gb300 (examples/models/qwen3_8_27b_pear/qwen3_8_27b.sh), or your own;
#                   a100: PEAR's h100 config without its Hopper kernels and LMCache (see ../README.md, Inference)
#   ROLLOUT_NNODES  GPU machines of the Ray cluster started as `rollout` (PEAR's scripts/start_ray_node.sh)
#   MODEL           the policy's model directory (FlashRobo-27B, or Qwen3.8-27B-PEAR for the baseline)
#   RESULTS_DIR     where run directories go: $RESULTS_DIR/<NAME>-r<REP>_<benchmark>_<budget>k
# Required for RoboDojo / RoboLab:
#   SIM_NNODES      simulator machines started as `robodojo` / `robolab`
# Optional:
#   NAME            run label (default: the model directory's name)
#   PROMPT          cards (default, FlashRobo-27B's training prompt) | plain (PEAR's own prompt, for Qwen3.8-27B-PEAR)
#   BUDGET          generation budget in tokens per episode, PEAR's MAX_RESPONSE (default 256000)
#   REP             repeat index, for independent repeats of the same episodes (default 1)
#   EVAL_STEP       integer that names PEAR's result files val_dumps/eval_<EVAL_STEP>.jsonl (default 0)
#   EPISODES        episode file (default: ../episodes/<benchmark set>.json)
#   SMOKE=1         two episodes from ../episodes/smoke/<benchmark>.json; use a separate RESULTS_DIR
#   SESSIONS_PER_REPLICA  sessions per vLLM replica (default 32, PEAR's value)
#   RAY_ADDRESS     default auto
# Extra arguments are passed on to PEAR's recipe as Hydra overrides.

set -uo pipefail

run_benchmark() {
  local bench=$1
  shift
  local here
  here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
  : "${PEAR_ROOT:?the PEAR checkout}" "${WORK_DIR:?the PEAR work directory}" "${GPU:?h100 | gb300 | a100 | your config}"
  : "${ROLLOUT_NNODES:?rollout machines}" "${MODEL:?the model directory}" "${RESULTS_DIR:?the results root}"
  case "$bench" in
    robodojo | robolab) : "${SIM_NNODES:?$bench needs SIM_NNODES simulator machines}" ;;
  esac

  local prompt=${PROMPT:-cards} budget=${BUDGET:-256000} rep=${REP:-1}
  local name=${NAME:-$(basename "$MODEL")}
  case "$prompt" in
    cards)
      [ -f "$PEAR_ROOT/pear/envs/asset_cards.py" ] \
        || { echo "PROMPT=cards needs the FlashRobo patch in $PEAR_ROOT (pear/envs/asset_cards.py)"; return 1; }
      ;;
    plain) ;;
    *) echo "PROMPT must be cards or plain, not $prompt"; return 1 ;;
  esac
  local hints=""
  [ "$prompt" = cards ] && hints=cards

  # the benchmark's episode set
  local episodes
  case "$bench" in
    libero) episodes=$here/../episodes/libero_2000.json ;;
    libero_pro) episodes=$here/../episodes/libero_pro_1600.json ;;
    robodojo) episodes=$here/../episodes/robodojo_328.json ;;
    robolab) episodes=$here/../episodes/robolab_120.json ;;
  esac
  episodes=${EPISODES:-$episodes}
  [ "${SMOKE:-0}" = 1 ] && episodes=$here/../episodes/smoke/$bench.json
  episodes=$(readlink -f "$episodes")

  local run=$RESULTS_DIR/${name}-r${rep}_${bench}_$((budget / 1000))k
  local step=${EVAL_STEP:-0}
  if [ -s "$run/val_dumps/eval_${step}_summary.json" ]; then
    echo "skip $run: it has a summary"
    return 0
  fi
  mkdir -p "$RESULTS_DIR"

  # A100: PEAR has no A100 kernel backend. Its h100 configuration with vLLM's own model implementation, without the fp32
  # head override that only PEAR's kernels know, and without the LMCache host-memory tier: the settings of our A100 runs
  # (8x A100 40 GB, TP4, 8 sessions per replica at 256k)
  local a100=()
  if [ "$GPU" = a100 ]; then
    export GPU=h100 TP=${TP:-4} SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-8}
    a100=("actor_rollout_ref.rollout.kernels=null" "~actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.head_dtype"
          "actor_rollout_ref.rollout.custom.lmcache.enable=false")
  fi

  # PEAR's settings, unchanged: temperature 1.0, top_p 0.95, thinking on at the chat template's default effort (xhigh),
  # one trajectory per episode, MAX_PROMPT 4096. The budget is MAX_RESPONSE only: every token after the first prompt.
  export MODEL RUN=$run EVAL_STEP=$step MAX_RESPONSE=$budget EPISODES=$episodes N=1
  export SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-32} RAY_ADDRESS=${RAY_ADDRESS:-auto}
  # per-family budgets of the patch would override MAX_RESPONSE: left unset
  unset ROBODOJO_RESPONSE_BUDGET ROBOLAB_RESPONSE_BUDGET

  local env_var=++ray_kwargs.ray_init.runtime_env.env_vars
  local extra=(
    "$env_var.PEAR_ASSET_HINTS='$hints'"
    # two paths of PEAR's config, relative to the working directory, that the Ray workers cannot resolve
    "data.custom_cls.path=$PEAR_ROOT/pear/agent_loop/dataset.py"
    "actor_rollout_ref.rollout.agent.agent_loop_config_path=$PEAR_ROOT/pear/agent_loop/config.yaml"
    ${a100[@]+"${a100[@]}"}
  )
  # RoboLab on Isaac Sim 6.x only (see ../README.md): the gripper-width correction of ../patches
  if [ "$bench" = robolab ] && [ -n "${ROBOLAB_MIRRORED_PAD_GAP_CM:-}" ]; then
    grep -q _correct_reading "$PEAR_ROOT/pear/envs/tool.py" \
      || { echo "ROBOLAB_MIRRORED_PAD_GAP_CM needs patches/robolab-gripper-width.patch in $PEAR_ROOT"; return 1; }
    extra+=("$env_var.ROBOLAB_MIRRORED_PAD_GAP_CM='$ROBOLAB_MIRRORED_PAD_GAP_CM'")
  fi

  echo "$(date -u +%FT%TZ) $bench: $name, prompt $prompt, budget $budget, $(basename "$episodes") -> $run"
  (cd "$PEAR_ROOT" && bash "examples/eval/eval_${bench}.sh" "${extra[@]}" "$@") > "$run.log" 2>&1
  local code=$?
  echo "$(date -u +%FT%TZ) $bench: exit $code, log $run.log"
  return $code
}
