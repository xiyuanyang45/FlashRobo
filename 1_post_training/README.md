# ① Efficient-Reasoning Post-Training

📄 [Paper](https://xiyuanyang45.github.io/FlashRobo/paper/FlashRobo.pdf) &nbsp;·&nbsp; 🌐 [Project page](https://xiyuanyang45.github.io/FlashRobo/#post) &nbsp;·&nbsp; 🤗 [FlashRobo-27B](https://huggingface.co/DCTR/FlashRobo-27B) &nbsp;·&nbsp; 🏠 [Repository](../README.md)

RL post-training that makes Qwen3.8-27B-PEAR reason with fewer tokens while succeeding more often. The output is
[DCTR/FlashRobo-27B](https://huggingface.co/DCTR/FlashRobo-27B): 0.66× the tokens and +4.4 pp success on average
([project page, Section 2.1](https://xiyuanyang45.github.io/FlashRobo/#post)).

**Contents**

1. [Method](#1-method): the reward and the recipe, in one table
2. [Train](#2-train): the command, and where the run is saved
3. [Export the model](#3-export-the-model): from a LoRA checkpoint to a BF16 model
4. [Expected results](#4-expected-results)
5. [Install](#5-install)
6. [Files](#6-files)

## 1. Method

GRPO with LoRA on PEAR's training stack, on LIBERO and RoboDojo. Every step samples 12 scenes and rolls each one out 8
times (a group). A failed rollout earns 0, and a successful rollout $i$ earns

$$r_i = 1 - \lambda(p)\,\Bigl(1 - \max\Bigl(f,\ \frac{L_{\min}}{L_i}\Bigr)\Bigr)$$

where:
- $L_i$ is the rollout's generated tokens plus a fixed cost $c$ per action round;
- $L_{\min}$ is the group's shortest success;
- $f$ is a floor;
- $\lambda(p)$ is a gate on the group's success rate $p$: 0 while at most half of the group succeeds, rising linearly
  to 1 when all 8 do.

So the shortest success always gets 1, and length only costs something once a scene is mostly solved. A rare, long
success on a hard scene keeps its full reward.

| Setting | Value |
|---|---|
| Base model | [mit-han-lab/Qwen3.8-27B-PEAR](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR) |
| Algorithm | GRPO; advantage = reward − group mean (no std division) |
| Groups × rollouts per step | 12 × 8 |
| Steps | 76 |
| Learning rate | 2 × 10⁻⁵ |
| LoRA | rank 64, alpha 128, on the 304 attention and Gated DeltaNet projections (not the MLPs, not the vision tower) |
| Cost per round $c$ | 900 tokens (LIBERO), 2,500 (RoboDojo) |
| Floor $f$ | 0.60 (LIBERO), 0.75 (RoboDojo) |
| Gate threshold | 0.5 |
| RoboDojo failure that broke the scene | −0.25 instead of 0 |
| Token budget per training episode | 64k (LIBERO), 96k (RoboDojo) |
| Sampling | temperature 1.0; off-policy staleness under 8 steps |
| Prompt | PEAR's, plus a small picture card per scene object (`PEAR_ASSET_HINTS=cards`, also used at evaluation) |
| Training episodes | LIBERO: 1,024 initial states (40 tasks, trials 5–49). RoboDojo: 256 of 328 layouts, listed twice |
| Held out | LIBERO trials 0–4 (200 episodes); the other 72 RoboDojo layouts |
| Hardware | one 8× H100 machine plus RoboDojo simulator machines; about 22 min per step |

The whole recipe is [`configs/flashrobo_27b.env`](configs/flashrobo_27b.env), and the reward is
[`flashrobo_rl/trainer/length_reward.py`](flashrobo_rl/trainer/length_reward.py).

## 2. Train

Do [Install](#5-install) once. Then, on one 8× H100 machine (this is how we ran):
- GPUs 0–3 run the trainer;
- GPUs 4–7 run one vLLM replica and the LIBERO simulators;
- RoboDojo runs on simulator machines of its own.

```bash
export PEAR_DIR=$PWD/3rdparty/pear WORK_DIR=<PEAR work dir>
bash scripts/start_ray_split4.sh trainer 0,1,2,3 &                    # the Ray head
bash scripts/start_ray_split4.sh rollout 4,5,6,7 <head ip>:6379 &
# on each RoboDojo machine: (cd $PEAR_DIR && bash scripts/start_ray_node.sh robodojo <head ip>:6379)

MODEL=$WORK_DIR/models/Qwen3.8-27B-PEAR RUN=runs/flashrobo GPU=h100 LAYOUT=split4 \
  TRAINER_NNODES=1 ROLLOUT_NNODES=1 SIM_NNODES=<RoboDojo machines> \
  bash scripts/train.sh
```

- 76 steps take about 28 hours.
- Re-running the same command with the same `RUN` resumes from the last checkpoint.
- `DRY=1` prints the settings and the trainer's command line without starting anything.

**Where the run is saved** (everything under `RUN`):

| Path | What it holds |
|---|---|
| `ckpt/global_step_<N>/actor/` | the LoRA-only checkpoint of step N, with its Adam moments; the last 8 are kept (`KEEP`) |
| `ckpt/latest_checkpointed_iteration.txt` | the step a resume starts from |
| `train.log` | the trainer's output |
| `length_reward.jsonl` | per group and step: successes, lengths, gate value, rewards |
| `metrics_<start time>.jsonl` | the trainer's metrics per step |
| `CHANGES.log` | one line per launch, with its settings |
| `sim/` | the simulators' logs |

**Options.**

| Variable | Default | Meaning |
|---|---|---|
| `LAYOUT` | `pear` | `split4` (one 8× H100 machine, as above) or `pear` (PEAR's own layout, one role per machine) |
| `GPU` | required | `h100` or `gb300` (PEAR's model settings) |
| `TRAINER_NNODES`, `ROLLOUT_NNODES` | required | Ray nodes started as trainer / rollout |
| `SIM_NNODES` | required | RoboDojo simulator machines (or `ROBODOJO_SERVER_N` simulator servers) |
| `ROBODOJO_APPS_PER_GPU` | 8 | RoboDojo episodes per simulator GPU |
| `CONFIG` | `configs/flashrobo_27b.env` | the recipe; any variable in it can also be set in the environment |

Extra arguments to `train.sh` are passed on as Hydra overrides.

## 3. Export the model

Turn a LoRA checkpoint into one adapter file, then merge it into the base model. This runs on CPU and needs `torch`
and `safetensors`. The output is a plain BF16 model directory, the same format as `DCTR/FlashRobo-27B`.

```bash
python3 scripts/export_lora.py runs/flashrobo/ckpt/global_step_76/actor adapter.safetensors
python3 scripts/merge_lora.py $WORK_DIR/models/Qwen3.8-27B-PEAR adapter.safetensors FlashRobo-27B
```

The merge rounds to BF16 with the same dithering the training run used for its rollout replicas. Plain
round-to-nearest (`--nearest`) loses most of a small LoRA update.

## 4. Expected results

FlashRobo-27B, evaluated with [`../evaluation/`](../evaluation/): success rate and generated tokens per episode
(thousands, failures included) at three generation budgets.

| Benchmark | Success, 64k | Success, 128k | Success, 256k | Tokens, 64k | Tokens, 128k | Tokens, 256k |
|---|---|---|---|---|---|---|
| LIBERO (4,000 episodes) | 73.1 | 74.3 | 74.5 | 17.3k | 22.2k | 23.0k |
| LIBERO-Pro (3,200) | 62.8 | 63.6 | 63.7 | 20.9k | 26.3k | 26.8k |
| RoboDojo (328) | 66.2 | 69.5 | 69.5 | 25.0k | 28.9k | 28.9k |
| RoboLab-120 (240) | 27.9 | 33.3 | 35.4 | 38.9k | 66.3k | 90.0k |

- LIBERO-Pro and RoboLab were never trained on; RoboLab also uses another robot.
- RoboDojo is the noisiest set: about a third of its episodes change outcome between two runs of the same model.
- The comparison with Qwen3.8-27B-PEAR is in [Section 2.1 of the project page](https://xiyuanyang45.github.io/FlashRobo/#post).

## 5. Install

```bash
bash 3rdparty/checkout_pear.sh                  # PEAR at f32aa1f + our patches -> 3rdparty/pear
cd 3rdparty/pear
export WORK_DIR=<a work directory outside your home>
bash scripts/install.sh verl                    # training + rollout environment (PEAR's patched veRL)
bash scripts/install.sh libero                  # LIBERO simulators (CPU rendering)
bash scripts/install.sh robodojo                # the RoboDojo simulator machines
hf download mit-han-lab/Qwen3.8-27B-PEAR --local-dir $WORK_DIR/models/Qwen3.8-27B-PEAR
```

- Details are in PEAR's
  [installation guide](https://github.com/mit-han-lab/pear/blob/f32aa1f7c2ec9c3f45630cc9f8541b3201e8e087/docs/getting_started/installation.md).
- On NVIDIA drivers 580 and newer, PEAR's Isaac Sim 5.1 does not start. Run RoboDojo on Isaac Sim 6.1 as described in
  [`../evaluation/isaac/`](../evaluation/isaac/).

## 6. Files

```
3rdparty/checkout_pear.sh   clones mit-han-lab/pear at f32aa1f, applies patches/, copies flashrobo_rl/ in
3rdparty/patches/           0001 the length reward's trajectory hook, 0002 the picture-card prompt,
                            0003 containers without iproute2 / set_mempolicy and RoboDojo on a pip-installed Isaac Sim 6.x
flashrobo_rl/envs/          the picture cards (asset_cards.py, prompt_hints.py); prompt_manual.py is unused (off)
flashrobo_rl/trainer/       length_reward.py, lora_compat.py, lora_dither.py, train_guard.py (optional monitor)
configs/                    flashrobo_27b.env (the recipe), tool config, episodes/ (training and held-out lists)
scripts/                    train.sh, start_ray_split4.sh, export_lora.py, merge_lora.py, make_posttrain_sets.py
tests/test_length_reward.py CPU checks of the reward: python3 tests/test_length_reward.py
```

- Every change to PEAR is off unless its variable is set, so the patched tree still runs PEAR's own recipes.
- `scripts/make_posttrain_sets.py` rebuilds the episode lists byte for byte from PEAR's task files.

**Credits.** Built on [PEAR](https://github.com/mit-han-lab/pear) by MIT Han Lab (Apache-2.0), which builds on
[veRL](https://github.com/volcengine/verl). The patches and the files marked "Modified from mit-han-lab/pear" stay
under Apache-2.0.
