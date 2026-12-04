# ① Efficient-Reasoning Post-Training

PEAR-27B ([mit-han-lab/pear](https://github.com/mit-han-lab/pear), the RL-trained Qwen3.8-27B robot policy) reasons
in plain language before every action, often for thousands of tokens per move. This folder post-trains it with RL so
that it reasons less without losing success. The result is
[DCTR/FlashRobo-27B](https://huggingface.co/DCTR/FlashRobo-27B). At a 128k-token budget it generates 0.55–0.58× PEAR-27B's
tokens on LIBERO, LIBERO-Pro and RoboDojo (0.74× on RoboLab), and over the eight benchmark × budget pairs at 64k and
128k its success rate is 4.4 points higher on average.

## Method

**Training.** GRPO on PEAR's own training stack (veRL), LoRA only (base frozen), on LIBERO and RoboDojo. Every step
draws 12 scenes and rolls each one out 8 times (a *group*). Rewards are compared within the group.

**Reward.** A failed rollout gets 0. A successful rollout $i$ gets

$$
r_i = 1 - \lambda(p)\,\Bigl(1 - \max\Bigl(f,\ \frac{L_{\min}}{L_i}\Bigr)\Bigr)
$$

where

- $L_i$ is the rollout's length: generated tokens plus a fixed cost $c$ per action round (model turn). A round costs
  wall time besides its tokens (prefill of the new images, the simulator step), and the cost stops the policy from
  splitting the same thinking over more rounds.
- $L_{\min}$ is the length of the shortest success in the group.
- $p$ is the group's success rate (successes / 8).
- $\lambda(p)$ is the gate: 0 while $p \le 0.5$, rising linearly to 1 at $p = 1$:
  $\lambda(p) = \min\bigl(1, \max(0, (p - 0.5) / 0.5)\bigr)$.
- $f$ is the floor: no success gets less than $f$.

So the shortest success always gets 1. Longer successes get less only once the group mostly succeeds, so a rare, long
recovery on a hard scene still earns the full reward, and a short failure never earns anything. The advantage is the
reward minus the group mean (no division by the group's standard deviation). One more term applies to RoboDojo
only: a failure whose scene broke (the simulator's end reason `unstable`) gets −0.25 instead of 0, because length
pressure alone taught the policy bolder pushes that break the scene.

| | LIBERO | RoboDojo |
|---|---|---|
| cost per round $c$ (tokens) | 900 | 2,500 |
| floor $f$ | 0.60 | 0.75 |
| gate threshold | 0.5 | 0.5 |
| token budget per training episode | 64k | 96k |

**Settings.** LoRA rank 64, alpha 128, on the 304 attention and Gated-DeltaNet projections of the language model
(not the MLPs or the vision tower). Learning rate $2\times10^{-5}$, 12 groups × 8 rollouts per step, 76 steps,
sampling temperature 1.0, off-policy staleness under 8 steps.

**Prompt.** PEAR's prompt plus one small *picture card* per scene object in the first user turn: how the fixed camera
sees it and, on LIBERO, how it looks from straight above (as the wrist camera will see it); on RoboDojo, the object
cut from the head camera's first frame. Training and evaluation both use it (`PEAR_ASSET_HINTS=cards`).

**Data.** LIBERO: 1,024 initial states of the 40 tasks of the four suites, trials 5–49 only. RoboDojo: 256 of PEAR's
328 `general_pickup` / `align_blocks` layouts, stratified per task and layout set. The RoboDojo list is used twice, so
about a third of the groups are RoboDojo's. LIBERO trials 0–4 (200 episodes) and the other 72 RoboDojo layouts are
held out. The lists are in `configs/episodes/`; `scripts/make_posttrain_sets.py` regenerates them byte for byte from
PEAR's task files.

The reward's code is `flashrobo_rl/trainer/length_reward.py`; the exact recipe of the released run is
`configs/flashrobo_27b.env`.

## Layout

```
3rdparty/checkout_pear.sh   clones mit-han-lab/pear at f32aa1f, applies patches/, copies flashrobo_rl/ in
3rdparty/patches/           our changes to PEAR's files, one topic each (each patch's message says why)
  0001  agent loop: the trajectory reward of the length reward
  0002  envs: the picture-card prompt hooks
  0003  envs, rollout: containers without iproute2 / set_mempolicy, RoboDojo on a pip-installed Isaac Sim 6.x
flashrobo_rl/envs/          asset_cards.py, prompt_hints.py (the cards); prompt_manual.py (a text manual we did not
                            use, kept because the prompt hooks call it; off unless PEAR_MANUAL is set)
flashrobo_rl/trainer/       length_reward.py (the reward, hooked into veRL's GRPO advantage)
                            lora_compat.py (LoRA on PEAR's kernels, dithered weight sync, host-memory bound)
                            lora_dither.py (the unbiased fp32 -> bf16 cast), train_guard.py (optional run monitor)
configs/                    flashrobo_27b.env (the recipe), the tool config, episodes/ (training and held-out lists)
scripts/                    train.sh, start_ray_split4.sh, export_lora.py, merge_lora.py, make_posttrain_sets.py
tests/test_length_reward.py CPU checks of the reward: python3 tests/test_length_reward.py
```

Every change to PEAR is off unless its variable is set (the container fallbacks: unless the tool they replace is
missing), so the patched tree still runs PEAR's own recipes as before.

## Install

```bash
bash 3rdparty/checkout_pear.sh                  # -> 3rdparty/pear (or give a directory; --check verifies one)
cd 3rdparty/pear
export WORK_DIR=<a work directory outside your home>
bash scripts/install.sh verl                    # training + rollout environment, with PEAR's patched veRL
bash scripts/install.sh libero                  # LIBERO simulators (CPU rendering)
bash scripts/install.sh robodojo                # Ray environment of the RoboDojo simulator machines
huggingface-cli download mit-han-lab/Qwen3.8-27B-PEAR --local-dir $WORK_DIR/models/Qwen3.8-27B-PEAR
```

PEAR's [installation guide](https://github.com/mit-han-lab/pear/blob/f32aa1f7c2ec9c3f45630cc9f8541b3201e8e087/docs/getting_started/installation.md)
has the details; RoboDojo runs in an Isaac Sim container on GPU machines of its own. PEAR pins Isaac Sim 5.1, which
crashes on recent NVIDIA drivers (595+), so our RoboDojo Apps ran on a pip-installed Isaac Sim 6.x. Patch 0003 adds
the switches for that, set on the RoboDojo machines before Ray starts there: `ROBODOJO_PYTHON` (the Apps' python),
`ROBODOJO_EXPERIENCE` (Isaac Lab's headless rendering `.kit` file), `ROBODOJO_SKIP_DENOISER_WAIT=1` and
`ROBODOJO_XDG_RUNTIME_DIR`. Porting RoboDojo itself to Isaac Sim 6.x is not part of this folder.

## Train

Start Ray from the patched tree, then run `scripts/train.sh` on the head. Two layouts:

- `LAYOUT=pear` (default): PEAR's own, one role per machine (`bash scripts/start_ray_node.sh trainer|rollout`
  inside `3rdparty/pear`).
- `LAYOUT=split4`: one 8×H100 machine as two Ray nodes, the trainer on GPUs 0–3 (FSDP 4 × Ulysses SP 4) and one TP4
  vLLM replica plus the LIBERO simulators on GPUs 4–7. This is how we ran.

RoboDojo simulator machines join with PEAR's `bash scripts/start_ray_node.sh robodojo <head ip>:6379`.

```bash
export PEAR_DIR=$PWD/3rdparty/pear WORK_DIR=<work dir>
bash scripts/start_ray_split4.sh trainer 0,1,2,3 &                 # the head
bash scripts/start_ray_split4.sh rollout 4,5,6,7 <head ip>:6379 &
# on each RoboDojo machine: (cd $PEAR_DIR && bash scripts/start_ray_node.sh robodojo <head ip>:6379)

MODEL=$WORK_DIR/models/Qwen3.8-27B-PEAR RUN=<run dir> GPU=h100 LAYOUT=split4 \
  TRAINER_NNODES=1 ROLLOUT_NNODES=1 SIM_NNODES=<RoboDojo machines> \
  bash scripts/train.sh
```

| Variable | Default | Meaning |
|---|---|---|
| `PEAR_DIR` | `3rdparty/pear` | the patched PEAR tree |
| `WORK_DIR` | required | what PEAR's `scripts/install.sh` built |
| `MODEL` | required | the Qwen3.8-27B-PEAR model directory |
| `RUN` | required | the run directory; an existing one resumes from `RUN/ckpt` |
| `GPU` | required | `h100` or `gb300` (PEAR's model settings) |
| `LAYOUT` | `pear` | `pear` or `split4` (H100 only) |
| `TRAINER_NNODES`, `ROLLOUT_NNODES` | required | the Ray nodes started as trainer / rollout |
| `SIM_NNODES` or `ROBODOJO_SERVER_N` | required | RoboDojo machines, or RoboDojo servers (one per simulator GPU) |
| `ROBODOJO_APPS_PER_GPU` | 8 | RoboDojo Apps per simulator GPU, one episode each |
| `CONFIG` | `configs/flashrobo_27b.env` | the recipe; any of its variables can also be set in the environment |
| `DRY` | 0 | 1: print the settings and the trainer's arguments, start nothing |

Extra arguments to `train.sh` are Hydra overrides. Every step appends to `RUN/length_reward.jsonl` each group's
successes, lengths, gate value and rewards. On our H100 machine a step took about 22 minutes.

## Export and merge the LoRA

The run saves LoRA-only checkpoints. Turn one into a single adapter file, then merge it into the base model (CPU
only, needs `torch` and `safetensors`; the output is a plain bf16 model directory that vLLM loads as is):

```bash
python3 scripts/export_lora.py <RUN>/ckpt/global_step_76/actor adapter.safetensors
python3 scripts/merge_lora.py $WORK_DIR/models/Qwen3.8-27B-PEAR adapter.safetensors <out dir>
```

The merge computes $W' = \mathrm{bf16}(W + \tfrac{\alpha}{r} BA)$ in fp32 with the same dithered rounding the training
run used for its rollout replicas (`lora_dither.py`). Plain round-to-nearest (`--nearest`) loses most of a small LoRA
update, because many per-element updates are smaller than one bf16 step.

## Expected results

Success rate (%) and generated tokens per episode (thousands, failures included) at three generation budgets (the
most tokens an episode may generate). PEAR-27B = the released Qwen3.8-27B-PEAR, evaluated by us; FlashRobo-27B = the
released checkpoint. Both use PEAR's evaluation settings (temperature 1.0, top_p 0.95). PEAR-27B uses PEAR's own
prompt as released, FlashRobo-27B the picture-card prompt it was trained with (without the cards, an earlier
checkpoint of our run lost about 6.5 points on LIBERO-200).
LIBERO = 2,000 episodes (976 of them never seen in training); LIBERO-Pro = 1,600 (4 perturbations × 4 suites × 10
tasks × 10 initial states); RoboDojo = PEAR's 328 (72 held out); RoboLab = 120 tasks. LIBERO-Pro and RoboLab were never
trained on; RoboLab also uses a different robot.

| Benchmark | Budget | PEAR-27B success | FlashRobo-27B success | PEAR-27B tokens | FlashRobo-27B tokens |
|---|---|---|---|---|---|
| LIBERO | 64k | 68.3 | **73.1** | 25.9k | **17.3k** |
| | 128k | 71.6 | **74.3** | 38.5k | **22.2k** |
| | 256k | 72.5 | **74.5** | 48.5k | **23.0k** |
| LIBERO-Pro | 64k | 57.9 | **62.8** | 30.3k | **20.9k** |
| | 128k | 62.6 | **63.6** | 45.8k | **26.3k** |
| | 256k | 63.4 | **63.7** | 56.2k | **26.8k** |
| RoboDojo | 64k | 52.1 | **66.2** | 38.7k | **25.0k** |
| | 128k | **71.3** | 69.5 | 52.1k | **28.9k** |
| | 256k | **72.6** | 69.5 | 55.1k | **28.9k** |
| RoboLab | 64k | 20.0 | **27.9** | 49.2k | **38.9k** |
| | 128k | 31.7 | **33.3** | 89.0k | **66.3k** |
| | 256k | **36.7** | 35.4 | 143.0k | **90.0k** |

Caveats:

- **Repeats and machines differ.** PEAR-27B ran one trajectory per episode on our H100 / A100 machines.
  FlashRobo-27B's LIBERO, LIBERO-Pro and RoboLab numbers are two trajectories per episode on 8×B200 machines; its
  RoboDojo numbers are one run on A100 on the same 328 episodes. Only RoboDojo is paired episode by episode.
- **RoboDojo depends on the renderer** (Isaac Sim version, path tracing vs real-time rendering): compare models on
  one setup.
- **Small sets.** RoboLab has 120 tasks; the RoboDojo gaps at 128k and 256k (2–3 points) are within noise.
- **One base model.** Only PEAR-27B has been post-trained this way. All results are in simulation.

## Credits

Built on [PEAR](https://github.com/mit-han-lab/pear) by MIT Han Lab (Apache-2.0): its training stack, environments,
model and recipes. The patches in `3rdparty/patches/` and the files marked "Modified from mit-han-lab/pear" derive
from PEAR's files and stay under Apache-2.0. PEAR builds on [veRL](https://github.com/volcengine/verl). Benchmarks:
LIBERO, LIBERO-Pro, RoboDojo, RoboLab.
