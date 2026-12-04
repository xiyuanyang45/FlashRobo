# ② Multi-Token Prediction

A 27B robot policy that thinks in plain language spends most of its time decoding: one token per forward pass of
the 27B model. Multi-token prediction lets a small **drafter** propose a block of tokens, and the 27B model checks the
whole block in one pass and keeps the longest prefix it agrees with. Verification is rejection sampling against the
27B model's own sampling distribution, so the output text is distributed exactly as without the drafter; only the
speed changes.

This folder trains that drafter on **the policy's own robot rollouts**. The result is
[DCTR/FlashRobo-27B-DFlash2](https://huggingface.co/DCTR/FlashRobo-27B-DFlash2), the drafter of
[DCTR/FlashRobo-27B](https://huggingface.co/DCTR/FlashRobo-27B). With it the 27B model accepts **4.06 tokens per
verification step** on its LIBERO and LIBERO-Pro decision rounds, against 3.2 for the off-the-shelf DFlash2 drafter,
and SGLang decodes **~3.5× faster** than plain autoregressive decoding.

The drafter training code, the rollout driver and the analysis tools were written by
**Lingjie Chen** ([lingjiechen2](https://github.com/lingjiechen2), repository `pear-dflash2`); this folder is a cleaned-up
copy of them.

## Background: the drafter

The drafter is a DFlash2 block drafter ([Inco](https://inco.ai/blog/dflash2/); model code in
[z-lab/dflash](https://github.com/z-lab/dflash)):

- 5 transformer layers (1.665 B trained parameters). It shares the target's token embedding and `lm_head`, and reads
  the target's hidden states after layers 5 / 19 / 33 / 47 / 61 (projected by a frozen `fc` + `hidden_norm`), so a
  drafter works with exactly one target architecture (64 layers, vocabulary 248,320).
- One **block** = the last accepted token plus 7 mask tokens (block size 8). The drafter fills the 7 slots in one
  pass: non-causal attention over the block and over the last 2,047 positions of target context.
- A candidate selector picks one path through the top-16 candidates of each slot; the 27B model then verifies the
  block. Server flag `--speculative-num-draft-tokens` **must equal the block size** (8): a mismatch does not error,
  it runs silently wrong.

We start from Inco's DFlash2 drafter for Qwen3.8-27B (trained on general text) and fine-tune it on rollouts of the
robot policy.

## Why the policy's own rollouts

A decision round of the policy is unlike general text: a long multimodal context (system prompt, robot state JSON,
two camera frames per round, every earlier round's thinking), and reasoning in a narrow vocabulary of objects, poses
and gripper actions. The off-the-shelf drafter accepts 3.2 tokens per step on it. Training on what the policy itself
writes in the simulator closes most of the gap:

- **Labels.** At every generated position the label is the target's own next-token distribution (top-p 0.95, stored
  as its top-256), not the sampled token. This is distillation onto exactly the distribution verification uses.
- **Loss** (`--loss tv`). The expected accepted length of a block, through the frozen selector:
  $$\mathbb{E}[\text{tokens per step}] = 1 + \sum_{k=1}^{7} \prod_{e=1}^{k} a_e,\qquad a_e = \sum_{c} \min\bigl(p_e(c),\, q_e(c)\bigr)$$
  where $p_e$ is the target's distribution at slot $e$, $q_e$ the drafter's (selector) distribution over the slot's
  16 candidates, and $a_e$ the probability that slot $e$ is accepted under rejection sampling. Training maximizes
  this directly; a cross-entropy loss on the same data gave +0.4 % instead of +10.9 % in a 1,000-step comparison.
- **Every episode counts**, failed ones included: the drafter learns what the policy writes next, not whether the
  task succeeded.
- **Sampling = deployment**: T = 1, top-p 0.95, top-k −1, thinking on with `reasoning_effort=xhigh`, at most 25 rounds
  and 32,768 tokens per round. Rollouts may be collected *with* a drafter for speed; that does not change the text.

## The released drafter: two stages

| | stage 1 ("B7") | stage 2 (released) |
|---|---|---|
| target (whose rollouts) | Qwen3.8-27B-PEAR (base policy) | FlashRobo-27B |
| initialization | Inco's DFlash2 | stage 1 |
| rollouts | 6,490 episodes, 376 M generated tokens: four LIBERO suites × 10 tasks × 50 trials (1,990) + LIBERO-90 × 50 trials (4,500) | 296 LIBERO episodes |
| training | 60,000 steps, 16 GPUs, lr 3e-4 | 3,000 steps, 1 GPU, lr 3e-5 |
| config | `configs/stage1_b7.env` | `configs/stage2_flashrobo.env` |

Held out from training in both stages: tasks 7–9 of the four standard LIBERO suites (LIBERO-90 is training-only;
LIBERO-Pro is never trained on). Stage 1 carries the gain. Stage 2 changed nothing measurable (+0.2 % offline,
479 vs 481 tok/s in serving), because the stage-1 drafter already transfers to FlashRobo-27B (AL 4.20 on its rounds).
The released checkpoint is the stage-2 one.

## Pipeline

```
collect rollouts ──► prep shards ──► train ──► export ──► measure acceptance
scripts/collect.sh   scripts/train_drafter.sh (prep, merge, check, train, export)   scripts/eval_acceptance.sh
```

1. **Collect** (`data/`). An SGLang server with the target (and optionally a drafter, for speed) plus
   `libero_driver.py`, which reproduces PEAR's deployment conversation and drives PEAR's LIBERO simulator. Each
   episode is saved as `episodes/<suite>_t<task>_r<trial>/{episode.json, turns.jsonl, system_prompt.txt, frames/}`.
   `data/envs/` adds LIBERO-90 to PEAR's env classes and a persistent MuJoCo scene (bit-exact against PEAR's
   re-open-and-replay path, checked by `sim_persist_check.py`).
2. **Prep** (`train/prep_backbone.py`). Re-renders each episode exactly as the server saw it (prompt lengths are
   checked turn by turn), runs one teacher-forced pass of the 27B target, and stores the drafter's context features
   plus the target's top-p distribution at every generated position: ~0.7–0.9 GB per episode.
3. **Train** (`train/train_backbone.py`). Trains the drafter's 5 layers; `fc`, `hidden_norm`, the selector and the
   borrowed embedding / `lm_head` stay frozen. Multi-GPU through `torchrun`; the effective batch is
   ranks × `--accum` × `--group` anchors.
4. **Export** (`train/export_draft.py`). Writes a servable directory (`config.json` + `model.safetensors`).
5. **Measure** (`eval/`). Online: closed-loop rollouts with the drafter, then `summarize_al.py`. Offline:
   `replay_eval.py` scores drafters on the same recorded trajectories (see Metrics).

## Install

```bash
bash install/install.sh libero libero_pro     # default: libero only
source third_party/env.sh
```

`install/install.sh` clones into `third_party/` (git-ignored) and pins:

| project | commit | used for |
|---|---|---|
| [mit-han-lab/pear](https://github.com/mit-han-lab/pear) | `d604856a` | LIBERO env classes, agent protocol, simulator installers |
| [z-lab/dflash](https://github.com/z-lab/dflash) | `07ebd93d` | `DFlash2DraftModel` |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | `7224fce1` | serving (`--speculative-algorithm DFLASH`), editable install, no patches |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | `8f1084e3` | via PEAR's installer |
| [LIBERO-plus](https://github.com/sylvestf/LIBERO-plus) | `4976dc30` | via PEAR's installer (optional) |
| [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) | `eafdb809` | via PEAR's installer (optional) |

Each LIBERO family is the Python package `libero` with different benchmarks registered, so each gets its own venv
and checkout under `third_party/work/`. Training runs in the same venv as sglang (`third_party/sglang_env`). Needs a
CUDA machine, `uv`, and a Rust toolchain (sglang's build compiles Rust extensions). If sglang's JIT kernels fail with
"nvcc not found" or a CUDA header mismatch, point `CUDA_HOME` at a CUDA toolkit matching torch's CUDA runtime.

Models:

```bash
hf download z-lab/Qwen3.8-27B-DFlash2 --local-dir $MODELS/Qwen3.8-27B-DFlash2          # Inco's drafter (stage-1 init)
hf download mit-han-lab/Qwen3.8-27B-PEAR --revision 65176e435e5fa80a059ebfafaf8215e6ad00a83e \
  --local-dir $MODELS/Qwen3.8-27B-PEAR                                                   # stage-1 target
hf download DCTR/FlashRobo-27B --local-dir $MODELS/FlashRobo-27B
hf download DCTR/FlashRobo-27B-DFlash2 --local-dir $MODELS/FlashRobo-27B-DFlash2
```

### Environment variables

| variable | meaning |
|---|---|
| `TARGET_MODEL` | the policy (HF dir) whose rollouts are collected / used / served |
| `DRAFT_INIT` | the drafter training starts from (and whose non-trained files the export copies) |
| `DRAFT`, `ROLLOUT_DRAFT` | drafter served while measuring / while collecting (`none` = autoregressive) |
| `GPUS`, `TRAIN_GPUS`, `TP` | GPUs to use, GPUs for training, GPUs per server (default 2; 80 GB GPUs need 2, 141 GB ones work with 1) |
| `DFLASH_SRC`, `PEAR_ROOT`, `SGLANG_PYTHON`, `PEAR_WORK_DIR`, `LIBERO_MESA_DIR` | written to `third_party/env.sh` by the installer |

## Commands

**Serve the released drafter** (what every number below uses):

```bash
python -m sglang.launch_server --model-path $MODELS/FlashRobo-27B --tp-size 2 \
  --attention-backend fa3 --mamba-ssm-dtype float32 \
  --speculative-algorithm DFLASH --speculative-draft-model-path $MODELS/FlashRobo-27B-DFlash2 \
  --speculative-num-draft-tokens 8 --speculative-draft-attention-backend fa3
python eval/smoke_al.py http://127.0.0.1:30000 <served model name>    # AL ~1 means the drafter is not running
```

The first start takes 10–17 min (kernel JIT and the drafter's CUDA-graph capture).

**Stage 1** (base policy rollouts → B7):

```bash
export TARGET_MODEL=$MODELS/Qwen3.8-27B-PEAR
ROLLOUT_DRAFT=$MODELS/Qwen3.8-27B-DFlash2 scripts/collect.sh $RUNS/pear-four four_suites   # 2,000 episodes
ROLLOUT_DRAFT=$MODELS/Qwen3.8-27B-DFlash2 scripts/collect.sh $RUNS/pear-l90 libero90       # 4,500 episodes
DRAFT_INIT=$MODELS/Qwen3.8-27B-DFlash2 \
  scripts/train_drafter.sh configs/stage1_b7.env $WORK/stage1 $RUNS/pear-four $RUNS/pear-l90
```

The recipe ran on 16 GPUs (2 nodes; `scripts/slurm/train_stage1.sbatch` is an example). On 8 GPUs keep the batch
with `EXTRA_TRAIN_ARGS="--accum 8"` (not re-run that way). Measured costs: collecting the 4,500 LIBERO-90 episodes
took 6 h 45 m on 48 H200; prep ~234 GPU-s per million generated tokens; training 8 h 28 m on 16 H200; shards
~5 TB.

**Stage 2** (FlashRobo-27B rollouts → released drafter):

```bash
export TARGET_MODEL=$MODELS/FlashRobo-27B
ROLLOUT_DRAFT=$WORK/stage1/drafter scripts/collect.sh $RUNS/fr-train stage2           # tasks 0-6
ROLLOUT_DRAFT=$WORK/stage1/drafter scripts/collect.sh $RUNS/fr-heldout stage2_heldout  # tasks 7-9 (eval only)
DRAFT_INIT=$WORK/stage1/drafter \
  scripts/train_drafter.sh configs/stage2_flashrobo.env $WORK/stage2 $RUNS/fr-train $RUNS/fr-heldout
```

**Measure acceptance:**

```bash
export TARGET_MODEL=$MODELS/FlashRobo-27B DRAFT=$MODELS/FlashRobo-27B-DFlash2
scripts/eval_acceptance.sh online $RUNS/al-libero eval_libero     # held-out LIBERO tasks, 24 episodes
scripts/eval_acceptance.sh online $RUNS/al-pro eval_pro           # LIBERO-Pro, 160 episodes
scripts/eval_acceptance.sh summary $RUNS/al-libero $RUNS/al-pro   # pooled + per run, by context length
scripts/eval_acceptance.sh compare $RUNS/run-a $RUNS/run-b        # two drafters (or drafter vs none) per round
DRAFT_INIT=$MODELS/Qwen3.8-27B-DFlash2 SPLIT=test EPISODES=0 \
  scripts/eval_acceptance.sh replay $WORK/stage1/data $WORK/replay init=init b7=$WORK/stage1/drafter
```

**CPU checks** (no GPU): `scripts/cpu_tests.sh` runs `bash -n` and `py_compile` on everything, the split / sampling
regression test, the shard checker, the replay-DP and AL-summary tests, and the driver's plan parser.

## Metrics

- **Acceptance length (AL)**, the number we report: tokens generated per verification step, as the server counts it,
  AL = Σ `completion_tokens` / Σ `spec_verify_ct`, summed over decision rounds (token-weighted). It includes the one token the target adds after every block, so plain autoregressive decoding
  has AL = 1 and a block of 8 has AL ≤ 8.
- **Replay AL** (offline, `eval/replay_eval.py`). For every generated position of recorded rounds, the per-slot
  accept probabilities $a_e$ give the distribution of tokens emitted by a step started there; a dynamic program over
  positions gives the expected number of steps per round, and replay AL = tokens / expected steps. All drafters are
  scored on the *same* trajectories, which removes the run-to-run divergence of T = 1 sampling. On 298 held-out
  episodes it read 3.1747 for the stock drafter against a measured 3.2315 (−1.8 %).
- The training log's held-out `tokens/step` averages over strided positions instead of over steps and reads high
  (gains ~1.3× too large); use it only for trends inside one run.

## Results

Same 27B policy, LIBERO rounds, T = 1. "Measured" = server counters on closed-loop rollouts.

| drafter | target | measurement | AL |
|---|---|---|---|
| Inco DFlash2 (off the shelf) | Qwen3.8-27B-PEAR | measured, 298 held-out LIBERO episodes, H200 | 3.23 |
| stage 1 (B7) | Qwen3.8-27B-PEAR | replay AL, same 298 episodes | 3.98 |
| stage 1 (B7) | Qwen3.8-27B-PEAR | measured, 48 episodes, concurrency 1 | 4.07 |
| stage 1 (B7) | FlashRobo-27B | measured, 24 held-out episodes, 2× H100 | 4.20 |
| **released (stage 2)** | **FlashRobo-27B** | **measured, 44,623 LIBERO + LIBERO-Pro rounds** | **4.06** |

By prompt length of the round (released drafter, the same 44,623 rounds): 4.63 (< 16k tokens, 25,666 rounds),
3.94 (16–32k, 9,495), 3.71 (32–64k, 7,483), 3.68 (≥ 64k, 1,979). Long contexts are harder to draft.

On one fixed benchmark (64 requests = 16 rounds × 4 datasets, FlashRobo-27B BF16 as the target, 2× H100):
PEAR team's retrained drafter ([mit-han-lab/Qwen3.8-27B-PEAR-DFlash2](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR-DFlash2)) 4.04,
stage 1 3.99, released 3.96, Inco's 3.27. The three trained drafters are within noise of each other.

**Decoding speed** (SGLang, 2× H100 TP2, per round, 24 held-out LIBERO episodes per arm, stage-1 drafter vs plain
autoregressive decoding): 3.40× [3.24, 3.58] on Qwen3.8-27B-PEAR's rounds (213 vs 63 tok/s) and 3.54× [3.33, 3.79] on
FlashRobo-27B's (233 vs 66 tok/s); by context 3.61× (< 16k), 3.22× (16–32k), 2.74× (32–64k), 2.91× (≥ 64k). Task
success did not change (lossless decoding; differences within binomial noise).

## Caveats

- **Stage 2 is not where the gain comes from.** The released drafter equals its stage-1 initialization within noise,
  and the speed-up above was measured with the stage-1 drafter.
- **Different numbers, different measurements.** 4.06 is token-weighted over our own LIBERO / LIBERO-Pro runs; 3.2
  is the off-the-shelf drafter as used in the PEAR paper; on one shared benchmark the PEAR team's drafter (4.04) is
  slightly above ours (3.96). Compare drafters on the same trajectories (`replay`) or per round with context as the
  covariate (`compare`): at T = 1 two runs diverge after the first round and AL falls with context, so a pooled ratio
  is dominated by whichever run talked longer.
- **AL is not speed.** It counts accepted tokens per step, not what a step costs. A block-16 variant reached a higher
  AL (4.33–4.52 vs 4.21) but each step cost 45.7 % more at concurrency 15, a net loss; block 8 is the default.
  Decoding speed-up also excludes the simulator: whole episodes were ~2.3–2.6× faster.
- **Coverage.** Trained on LIBERO only (four standard suites + LIBERO-90). LIBERO-Pro rounds are out of distribution
  for the drafter; RoboDojo / RoboLab were not measured here.
- **Hyperparameters.** The learning rate was swept in both stages (`configs/*.env` list the values); group size,
  accumulation, warm-up and episode sampling were not.

## Layout

```
install/install.sh          pinned checkouts (PEAR, z-lab/dflash, sglang) + LIBERO sim envs via PEAR's installer
configs/                    serve.env (server flags), rollouts.env (sampling, plans), stage1_b7.env, stage2_flashrobo.env
data/libero_driver.py       closed-loop LIBERO driver against an OpenAI-compatible SGLang server
data/run_rollouts.sh        one server + one driver shard (generic launcher)
data/envs/                  LIBERO-90 env, persistent MuJoCo scene, its bit-exactness check
train/                      prep_backbone.py, train_backbone.py, export_draft.py, check_shards.py, merge_shards.sh
eval/                       summarize_al.py, analyze_pair.py, replay_eval.py, smoke_al.py
scripts/                    collect.sh, train_drafter.sh, eval_acceptance.sh, cpu_tests.sh, slurm/ example
```

## Credits

- **Lingjie Chen** ([lingjiechen2](https://github.com/lingjiechen2)) wrote the drafter training code (re-deriving the
  training semantics from SGLang's and z-lab's inference implementations, which ship no training recipe), the rollout
  driver, the persistent scene and the analysis tools, and trained the stage-1 drafter.
- [z-lab/dflash](https://github.com/z-lab/dflash) (MIT License): the DFlash2 model definition; two numerical details
  (the rotary formula, the top-p nucleus rule) follow it and say so in the code.
- [Inco DFlash2](https://inco.ai/blog/dflash2/): the drafter architecture and the initial weights.
- [SGLang](https://github.com/sgl-project/sglang) (Apache 2.0): the serving engine and its DFLASH implementation.
- [PEAR](https://github.com/mit-han-lab/pear) (Apache 2.0): the policy, its deployment protocol and LIBERO env
  classes; `data/envs/persist_scene.py` follows PEAR's `LiberoEnv.rollout`.
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO),
  [LIBERO-plus](https://github.com/sylvestf/LIBERO-plus): the simulated benchmarks.
