#!/usr/bin/env bash
# Modified from mit-han-lab/pear (Apache-2.0) by FlashRobo: examples/models/qwen3_8_27b_pear/train/run_stage3.sh with
# our recipe (configs/flashrobo_27b.env): LoRA, the success-gated length reward, the picture-card prompt, our episode
# files and per-family budgets.
#
# GRPO post-training of Qwen3.8-27B-PEAR on LIBERO + RoboDojo. Run it on the Ray head of a cluster whose nodes were
# started from the patched PEAR tree (README.md: "Train"). Extra arguments are Hydra overrides; an existing RUN
# resumes from RUN/ckpt.
#   PEAR_DIR=<patched PEAR tree> WORK_DIR=<PEAR's install dir> MODEL=<Qwen3.8-27B-PEAR dir> RUN=<run dir> \
#     GPU=h100 LAYOUT=split4 TRAINER_NNODES=1 ROLLOUT_NNODES=1 SIM_NNODES=<RoboDojo machines> \
#     bash scripts/train.sh [<Hydra overrides>]
# DRY=1 prints the settings and the trainer's command line without starting anything.
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd -P)
CONFIG_DIR=$HERE/configs
# shellcheck source=../configs/flashrobo_27b.env
source "${CONFIG:-$CONFIG_DIR/flashrobo_27b.env}"

# ---- the machines (required unless a default is given) ----
ROOT=$(cd "${PEAR_DIR:-$HERE/3rdparty/pear}" && pwd -P)  # the PEAR tree of 3rdparty/checkout_pear.sh
WORK_DIR=${WORK_DIR:?the directory PEAR scripts/install.sh built}
MODEL=${MODEL:?the Qwen3.8-27B-PEAR model directory (Hugging Face mit-han-lab/Qwen3.8-27B-PEAR)}
RUN=${RUN:?the run directory}
GPU=${GPU:?h100 | gb300}
TRAINER_NNODES=${TRAINER_NNODES:?the Ray nodes started as trainer}
ROLLOUT_NNODES=${ROLLOUT_NNODES:?the Ray nodes started as rollout}
# pear: PEAR's layout, every machine one role (scripts/start_ray_node.sh). split4: an 8 x H100 machine as two Ray
# nodes, trainer on GPUs 0-3 (FSDP 4 x Ulysses SP 4) and one TP4 replica on 4-7 (scripts/start_ray_split4.sh)
LAYOUT=${LAYOUT:-pear}
# RoboDojo's servers, a simulator GPU each; PEAR: the simulator machines x their GPUs
SIM_NNODES=${SIM_NNODES:-0}
VERL_ENV=${VERL_ENV:-$WORK_DIR/envs/verl}
# the head's own disk (as scripts/start_ray_node.sh uses it): the JIT caches of what the driver compiles
LOCAL_DIR=${LOCAL_DIR:-/var/tmp/${USER:-$(id -un)}/pear}
MAX_PROMPT=${MAX_PROMPT:-4096}
EPOCHS=${EPOCHS:-100}
LOGGER=${LOGGER:-'["console","file","tensorboard"]'}

# ---- checks ----
bash "$HERE/3rdparty/checkout_pear.sh" --check "$ROOT" > /dev/null
case "$ADV_NORM" in
  mean) ADV_STD=False ;;
  std) ADV_STD=True ;;
  *) echo "ADV_NORM must be mean or std, not $ADV_NORM" >&2; exit 1 ;;
esac
case "$BASE_DTYPE" in
  fp32) DTYPE_ARGS=() ;;
  bf16) DTYPE_ARGS=(actor_rollout_ref.actor.fsdp_config.model_dtype=bf16) ;;
  *) echo "BASE_DTYPE must be fp32 or bf16, not $BASE_DTYPE" >&2; exit 1 ;;
esac

# ---- the model file: PEAR's, or PEAR's with the split4 sizes ----
MAX_MODEL_LEN=$((MAX_PROMPT + MAX_RESPONSE))
RUN_DIR=$(readlink -m "$RUN")
mkdir -p "$RUN_DIR"
MODEL_FILE=$ROOT/examples/models/qwen3_8_27b_pear/qwen3_8_27b.sh
case "$LAYOUT" in
  pear) ;;
  split4)
    [ "$GPU" = h100 ] || { echo "LAYOUT=split4 is for GPU=h100" >&2; exit 1; }
    # 4 GPUs per Ray node, FSDP 4 x SP 4, and an LMCache tier that leaves the trainer its share of host memory
    sed -e 's/^  GPUS_PER_NODE=8$/  GPUS_PER_NODE=4/' -e 's/^  SP=8$/  SP=4/' -e 's/^  FSDP_SIZE=8$/  FSDP_SIZE=4/' \
      -e 's/l1_size_gb: 700}/l1_size_gb: ${LMCACHE_GB:-150}}/' "$MODEL_FILE" > "$RUN_DIR/qwen3_8_27b_split4.sh"
    [ "$(diff "$MODEL_FILE" "$RUN_DIR/qwen3_8_27b_split4.sh" | grep -c '^>')" = 4 ] \
      || { echo "PEAR's qwen3_8_27b.sh is not the one this script edits for split4" >&2; exit 1; }
    MODEL_FILE=$RUN_DIR/qwen3_8_27b_split4.sh
    ;;
  *) echo "LAYOUT must be pear or split4, not $LAYOUT" >&2; exit 1 ;;
esac
export SESSIONS_PER_REPLICA=$SESSIONS
# shellcheck source=/dev/null
source "$MODEL_FILE"  # MODEL_ARGS, MODEL_ROLLOUT_ARGS, MODEL_TRAINING_ARGS, MODEL_MODULES, GPUS_PER_NODE, model_image_tokens

# ---- derived ----
ROBODOJO_SERVER_N=${ROBODOJO_SERVER_N:-$((SIM_NNODES * GPUS_PER_NODE))}
[ "$ROBODOJO_SERVER_N" -gt 0 ] || { echo "no RoboDojo servers: set SIM_NNODES (or ROBODOJO_SERVER_N)" >&2; exit 1; }
EPISODES=$LIBERO_EPISODES
for _ in $(seq 1 "$ROBODOJO_REPEAT"); do  # a file listed k times weighs k
  EPISODES+=",$ROBODOJO_EPISODES"
done
IMAGE_TOKENS=$(model_image_tokens 512 512)  # the smallest frame: one 512 x 512 LIBERO frame
LIMIT_IMAGES=$((MAX_MODEL_LEN / IMAGE_TOKENS))  # only the token budget bounds the observations
VERL_SRC=$ROOT/3rdparty/verl/src
PEAR_LOG_DIR=$RUN_DIR/sim
START_TIME=$(date -u +%Y%m%dT%H%M%SZ)
GUARD_RUN=
[ "$GUARD" = on ] && GUARD_RUN=$RUN_DIR
DITHER_TARGETS=${TARGETS#\[}
DITHER_TARGETS=${DITHER_TARGETS%\]}
[ "$DITHER" = on ] || DITHER_TARGETS=
HOST_CACHE=$HOST_CACHE_GB
[ "$HOST_CACHE" != 0 ] || HOST_CACHE=

# ---- parameter arrays ----
DATA_ARGS=(
  "data.train_files=[$EPISODES]"
  "data.val_files=[$VAL_EPISODES]"
  data.max_prompt_length="$MAX_PROMPT"
  data.max_response_length="$MAX_RESPONSE"
  data.train_batch_size="$BATCH"
  "data.custom_cls.path=$ROOT/pear/agent_loop/dataset.py"
)
ROLLOUT_ARGS=(
  actor_rollout_ref.rollout.nnodes="$ROLLOUT_NNODES"
  actor_rollout_ref.rollout.n_gpus_per_node="$GPUS_PER_NODE"
  actor_rollout_ref.rollout.n="$N"
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN"
  +actor_rollout_ref.rollout.limit_images="$LIMIT_IMAGES"
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG"
  "actor_rollout_ref.rollout.agent.agent_loop_config_path=$ROOT/pear/agent_loop/config.yaml"
)
ACTOR_ARGS=(
  actor_rollout_ref.actor.ppo_mini_batch_size="$BATCH"  # the step's batch as one mini-batch
  actor_rollout_ref.actor.optim.lr="$LR"
  "${DTYPE_ARGS[@]}"
)
LORA_ARGS=(
  actor_rollout_ref.model.lora_rank="$LORA_RANK"
  actor_rollout_ref.model.lora_alpha="$LORA_ALPHA"
  "actor_rollout_ref.model.target_modules=$TARGETS"
  "actor_rollout_ref.model.exclude_modules='.*visual.*'"
  actor_rollout_ref.model.lora.merge=True  # the replicas get merged weights (cast by lora_dither)
  +actor_rollout_ref.actor.checkpoint.save_lora_only=True
)
# a resume from a LoRA written into RUN/ckpt by hand restarts Adam with LOAD_CONTENTS='[model]'
[ -n "${LOAD_CONTENTS:-}" ] && LORA_ARGS+=("actor_rollout_ref.actor.checkpoint.load_contents=$LOAD_CONTENTS")
ALGORITHM_ARGS=(
  algorithm.norm_adv_by_std_in_grpo="$ADV_STD"
  trainer.v1.sampler.max_off_policy_threshold="$STALE"
)
TRAINER_ARGS=(
  run_dir="$RUN_DIR"
  trainer.n_gpus_per_node="$GPUS_PER_NODE"
  trainer.nnodes="$TRAINER_NNODES"
  trainer.validation_data_dir="$RUN_DIR/val_dumps"
  trainer.total_training_steps="$STEPS"
  trainer.total_epochs="$EPOCHS"
  trainer.test_freq="$TEST_FREQ"
  trainer.val_before_train=false
  trainer.max_actor_ckpt_to_keep="$KEEP"
  trainer.logger="$LOGGER"
  trainer.experiment_name="$(basename "$RUN_DIR")"
  trainer.default_local_dir="$RUN_DIR/ckpt"
  hydra.run.dir="$RUN_DIR/hydra/$START_TIME"
  run_sizes.sessions_per_replica="$SESSIONS_PER_REPLICA"
)
# the modules verl imports in every process: PEAR's replica and answer parser, our reward and LoRA helpers
EXTERNAL_MODULES=pear.rollout.server,$MODEL_MODULES,pear.trainer.length_reward,pear.trainer.lora_compat
ENV_VAR=+ray_kwargs.ray_init.runtime_env.env_vars
RAY_ARGS=(
  "$ENV_VAR.VERL_USE_EXTERNAL_MODULES='$EXTERNAL_MODULES'"
  "$ENV_VAR.PYTHONPATH='$ROOT/pear/utils/sitecustomize:$ROOT:$VERL_SRC'"
  "$ENV_VAR.VERL_FILE_LOGGER_PATH=$RUN_DIR/metrics_$START_TIME.jsonl"
  "$ENV_VAR.LIBERO_CONFIG_PATH=$WORK_DIR/envs/libero/etc/libero"
  "$ENV_VAR.LIBERO_PYTHON=$WORK_DIR/envs/libero/bin/python"
  "$ENV_VAR.LIBERO_MESA_DIR=$WORK_DIR/envs/mesa"
  "$ENV_VAR.ROBODOJO_SERVER_N='$ROBODOJO_SERVER_N'"
  "$ENV_VAR.ROBODOJO_RESPONSE_BUDGET='$ROBODOJO_BUDGET'"
  "$ENV_VAR.LIBERO_RESPONSE_BUDGET='$LIBERO_BUDGET'"
  # the reward, the prompt and the LoRA helpers (flashrobo_rl/)
  "$ENV_VAR.PEAR_LENGTH_REWARD='$LENGTH_REWARD'"
  "$ENV_VAR.PEAR_LENGTH_REWARD_LOG='$RUN_DIR/length_reward.jsonl'"
  "$ENV_VAR.PEAR_TRAIN_GUARD='$GUARD_RUN'"
  "$ENV_VAR.PEAR_LORA_DITHER='$DITHER_TARGETS'"
  "$ENV_VAR.PEAR_LORA_DITHER_LOG='$RUN_DIR/lora_dither.jsonl'"
  "$ENV_VAR.PEAR_HOST_CACHE_GB='$HOST_CACHE'"
  "$ENV_VAR.PEAR_ASSET_HINTS='$ASSET_HINTS'"
  "$ENV_VAR.PEAR_MANUAL='$MANUAL'"
)
if [ -n "${ROBODOJO_APPS_PER_GPU:-}" ]; then
  RAY_ARGS+=("$ENV_VAR.ROBODOJO_APPS_PER_GPU='$ROBODOJO_APPS_PER_GPU'")
fi

if [ "${DRY:-0}" = 1 ]; then
  echo "PEAR tree $ROOT, model $MODEL, run $RUN_DIR, layout $LAYOUT, model file $MODEL_FILE"
  echo "episodes $EPISODES; RoboDojo servers $ROBODOJO_SERVER_N; budgets $LIBERO_BUDGET / $ROBODOJO_BUDGET of $MAX_RESPONSE"
  echo "reward $LENGTH_REWARD; ADV_NORM=$ADV_NORM; $STEPS steps of $BATCH x $N; lr $LR; LoRA r$LORA_RANK alpha $LORA_ALPHA"
  printf '  %s\n' "${DATA_ARGS[@]}" "${ROLLOUT_ARGS[@]}" "${ACTOR_ARGS[@]}" "${LORA_ARGS[@]}" "${ALGORITHM_ARGS[@]}" \
    "${TRAINER_ARGS[@]}" "${RAY_ARGS[@]}" "$@"
  exit 0
fi

# ---- launch ----
# the variables the driver reads: it computes the advantages (length_reward.py) and writes the groups' records
export PEAR_LOG_DIR PEAR_LENGTH_REWARD=$LENGTH_REWARD PEAR_LENGTH_REWARD_LOG=$RUN_DIR/length_reward.jsonl
export PEAR_TRAIN_GUARD=$GUARD_RUN
export ROBODOJO_SERVER_N ROBODOJO_RESPONSE_BUDGET=$ROBODOJO_BUDGET LIBERO_RESPONSE_BUDGET=$LIBERO_BUDGET
cd "$ROOT"
# shellcheck source=/dev/null
source "$ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
export RAY_ADDRESS=${RAY_ADDRESS:-auto}
export WANDB_DIR=$RUN_DIR
export VERL_USE_EXTERNAL_MODULES=$EXTERNAL_MODULES
export PYTHONPATH=$ROOT/pear/utils/sitecustomize:$ROOT:$VERL_SRC${PYTHONPATH:+:$PYTHONPATH}
# PEAR's own check: the launch goes on only with the patched verl of scripts/install.sh verl
bash "$ROOT/3rdparty/verl/scripts/checkout_verl.sh" --check | tee -a "$RUN_DIR/train.log"
echo "$(date -u +%FT%TZ) launch from step $(cat "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" 2> /dev/null || echo 0):" \
  "LENGTH_REWARD=$LENGTH_REWARD BATCH=$BATCH N=$N LR=$LR STEPS=$STEPS LAYOUT=$LAYOUT SESSIONS=$SESSIONS" >> "$RUN_DIR/CHANGES.log"
# a marker for train_guard.py: the batches logged from here on are the steps after this checkpoint
echo "{\"restart\": $(date +%s), \"resumed_from_step\": $(cat "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" 2> /dev/null || echo 0)}" \
  >> "$RUN_DIR/length_reward.jsonl"
python -m pear.monitor.progress_panel --target $((BATCH * N)) --group "$N" --run "$RUN_DIR" --json \
  >> "$RUN_DIR/progress.log" 2>&1 &
PROGRESS_PID=$!
trap 'kill "$PROGRESS_PID" 2> /dev/null || true' EXIT
python -m pear.trainer.main \
  "${DATA_ARGS[@]}" \
  "${MODEL_ARGS[@]}" \
  "${MODEL_ROLLOUT_ARGS[@]}" \
  "${MODEL_TRAINING_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${ACTOR_ARGS[@]}" \
  "${LORA_ARGS[@]}" \
  "${ALGORITHM_ARGS[@]}" \
  "${TRAINER_ARGS[@]}" \
  "${RAY_ARGS[@]}" \
  "$@" 2>&1 | tee -a "$RUN_DIR/train.log"
