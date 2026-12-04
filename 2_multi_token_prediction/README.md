# ② Multi-Token Prediction

📄 [Paper](https://xiyuanyang45.github.io/FlashRobo/paper/FlashRobo.pdf) &nbsp;·&nbsp; 🌐 [Project page](https://xiyuanyang45.github.io/FlashRobo/#draft) &nbsp;·&nbsp; 🤗 [FlashRobo-27B-DFlash2](https://huggingface.co/DCTR/FlashRobo-27B-DFlash2) &nbsp;·&nbsp; 🏠 [Repository](../README.md)

Trains the drafter that lets the 27B policy decode several tokens per forward pass. The output is
[DCTR/FlashRobo-27B-DFlash2](https://huggingface.co/DCTR/FlashRobo-27B-DFlash2), the drafter of
[DCTR/FlashRobo-27B](https://huggingface.co/DCTR/FlashRobo-27B). With it, FlashRobo-27B accepts **4.06 tokens per
verification step** on its robot rounds, and decoding is about **3.5× faster** than without a drafter
([project page, Section 2.2](https://xiyuanyang45.github.io/FlashRobo/#draft)).

The training code, the rollout driver and the analysis tools were written by **Lingjie Chen**
([lingjiechen2](https://github.com/lingjiechen2)); this folder is a cleaned-up copy of them.

**Contents**

1. [Method](#1-method): the drafter, its loss and the two training stages, in one table
2. [Train](#2-train): collect rollouts, then train and export; where everything is saved
3. [Serve and measure](#3-serve-and-measure)
4. [Results](#4-results)
5. [Install](#5-install)
6. [Files](#6-files)

## 1. Method

The drafter is a DFlash2 block drafter ([Inco](https://inco.ai/blog/dflash2/), model code from
[z-lab/dflash](https://github.com/z-lab/dflash)). It reads the 27B model's hidden states and proposes the next 7
tokens in one pass. The 27B model then verifies the block by rejection sampling, so the output text is distributed
exactly as without a drafter; only the speed changes.

We fine-tune Inco's drafter on the policy's **own robot rollouts**, failed episodes included:
- the label at every position is the 27B model's own next-token distribution, not the sampled token;
- the loss is the expected number of accepted tokens per block (`--loss tv`).

Two stages:

| | Stage 1 | Stage 2 (released) |
|---|---|---|
| Starts from | Inco's DFlash2 for Qwen3.8-27B | stage 1 |
| Rollouts of | Qwen3.8-27B-PEAR | FlashRobo-27B |
| Episodes | 6,490 LIBERO episodes, 376 M generated tokens (4 suites × 10 tasks × 50 trials, + LIBERO-90 × 50 trials) | 296 LIBERO episodes |
| Steps, learning rate | 60,000, 3 × 10⁻⁴ (swept) | 3,000, 3 × 10⁻⁵ (swept) |
| Batch | 4,096 positions per step (16 GPUs × accumulation 4 × group 64) | 1 GPU |
| Hardware, time | 16 H200 (2 nodes), 8 h 28 m | 1 H100 |
| Config | `configs/stage1_b7.env` | `configs/stage2_flashrobo.env` |

| Drafter and rollout settings | Value |
|---|---|
| Architecture | 5 layers (1.665 B trained parameters), block size 8; shares the target's embedding and `lm_head`; reads its hidden states after layers 5 / 19 / 33 / 47 / 61 |
| Labels | the target's top-p 0.95 distribution, stored as its top-256 tokens |
| Rollout sampling | as deployed: temperature 1, top-p 0.95, thinking at `reasoning_effort=xhigh`, at most 25 rounds and 32,768 tokens per round |
| Held out | tasks 7–9 of the four LIBERO suites (LIBERO-Pro is never trained on) |

Stage 2 changed nothing measurable (+0.2% offline): the stage-1 drafter already transfers to FlashRobo-27B. The
released checkpoint is the stage-2 one.

## 2. Train

Do [Install](#5-install) once. Each stage is two commands:
- `collect.sh` rolls the policy out in LIBERO;
- `train_drafter.sh` prepares the training shards, trains and exports a servable drafter.

**Stage 1** (rollouts of the base policy):

```bash
export TARGET_MODEL=$MODELS/Qwen3.8-27B-PEAR
ROLLOUT_DRAFT=$MODELS/Qwen3.8-27B-DFlash2 scripts/collect.sh $RUNS/pear-four four_suites   # 2,000 episodes
ROLLOUT_DRAFT=$MODELS/Qwen3.8-27B-DFlash2 scripts/collect.sh $RUNS/pear-l90 libero90       # 4,500 episodes
DRAFT_INIT=$MODELS/Qwen3.8-27B-DFlash2 \
  scripts/train_drafter.sh configs/stage1_b7.env $WORK/stage1 $RUNS/pear-four $RUNS/pear-l90
```

- The recipe ran on 16 GPUs; `scripts/slurm/train_stage1.sbatch` is an example.
- On 8 GPUs, keep the batch with `EXTRA_TRAIN_ARGS="--accum 8"`; we have not re-run it that way.

**Stage 2** (rollouts of FlashRobo-27B, giving the released drafter):

```bash
export TARGET_MODEL=$MODELS/FlashRobo-27B
ROLLOUT_DRAFT=$WORK/stage1/drafter scripts/collect.sh $RUNS/fr-train stage2           # tasks 0-6
ROLLOUT_DRAFT=$WORK/stage1/drafter scripts/collect.sh $RUNS/fr-heldout stage2_heldout  # tasks 7-9 (evaluation only)
DRAFT_INIT=$WORK/stage1/drafter \
  scripts/train_drafter.sh configs/stage2_flashrobo.env $WORK/stage2 $RUNS/fr-train $RUNS/fr-heldout
```

A drafter during collection (`ROLLOUT_DRAFT`) only makes it faster; it does not change the text. Re-running a
command resumes: finished episodes are skipped.

**Where everything is saved:**

| Path | What it holds |
|---|---|
| `<rollout dir>/episodes/<suite>_t<task>_r<trial>/` | one episode: `episode.json`, `turns.jsonl`, `system_prompt.txt`, `frames/` |
| `<work>/shards/<mode>/*.pt` | training shards, 0.7–0.9 GB per episode (stage 1: about 5 TB) |
| `<work>/run/` | training output: `draft_best.safetensors`, `metrics.jsonl`, `ckpt/` |
| `<work>/drafter/` | **the servable drafter** (`config.json` + `model.safetensors`) |

Measured costs: collecting the 4,500 LIBERO-90 episodes took 6 h 45 m on 48 H200. Preparing the shards takes about
234 GPU-seconds per million generated tokens.

## 3. Serve and measure

Serve the released drafter with SGLang (every number below uses this):

```bash
python -m sglang.launch_server --model-path $MODELS/FlashRobo-27B --tp-size 2 \
  --attention-backend fa3 --mamba-ssm-dtype float32 \
  --speculative-algorithm DFLASH --speculative-draft-model-path $MODELS/FlashRobo-27B-DFlash2 \
  --speculative-num-draft-tokens 8 --speculative-draft-attention-backend fa3
python eval/smoke_al.py http://127.0.0.1:30000 <served model name>    # AL ~1 means the drafter is not running
```

- `--speculative-num-draft-tokens` **must equal the block size (8)**. A mismatch gives no error; it silently runs
  wrong.
- The first start takes 10–17 min (kernel JIT and the drafter's CUDA-graph capture).

Measure the acceptance length (AL):

```bash
export TARGET_MODEL=$MODELS/FlashRobo-27B DRAFT=$MODELS/FlashRobo-27B-DFlash2
scripts/eval_acceptance.sh online $RUNS/al-libero eval_libero     # held-out LIBERO tasks, 24 episodes
scripts/eval_acceptance.sh online $RUNS/al-pro eval_pro           # LIBERO-Pro, 160 episodes
scripts/eval_acceptance.sh summary $RUNS/al-libero $RUNS/al-pro   # pooled and per run, by context length
scripts/eval_acceptance.sh compare $RUNS/run-a $RUNS/run-b        # two drafters, per round
```

- **AL** is tokens per verification step, as the server counts them: Σ `completion_tokens` / Σ `spec_verify_ct`
  over all decision rounds. Plain decoding has AL = 1, and a block of 8 has AL ≤ 8.
- **Comparing drafters:** use `replay` (all drafters scored offline on the same recorded trajectories) or `compare`.
  At temperature 1, two runs diverge after the first round, and AL falls with context length.

## 4. Results

The released drafter on FlashRobo-27B's own rounds (closed-loop rollouts, server counters, temperature 1):

| | Value |
|---|---|
| Acceptance length, 44,623 LIBERO + LIBERO-Pro rounds | **4.06** |
| By prompt length of the round | 4.63 (< 16k), 3.94 (16–32k), 3.71 (32–64k), 3.68 (≥ 64k) |
| Decoding speed with vs without the drafter (SGLang, 2× H100) | **3.54×** (233 vs 66 tokens/s per round) |
| By prompt length | 3.61× (< 16k), 3.22× (16–32k), 2.74× (32–64k), 2.91× (≥ 64k) |
| Task success | unchanged (verification keeps the output distribution) |

- The speed-up was measured with the stage-1 drafter, which the released one equals within noise.
- Trained on LIBERO only. LIBERO-Pro rounds are out of distribution for the drafter; RoboDojo and RoboLab were not
  measured here.
- AL is not speed: a block-16 variant had a higher AL, but each step cost 45.7% more, a net loss.
- Comparisons with other drafters are in
  [Section 2.2 of the project page](https://xiyuanyang45.github.io/FlashRobo/#draft).

## 5. Install

```bash
bash install/install.sh libero libero_pro     # pinned checkouts + LIBERO simulator envs (default: libero only)
source third_party/env.sh
hf download z-lab/Qwen3.8-27B-DFlash2 --local-dir $MODELS/Qwen3.8-27B-DFlash2          # stage-1 starting point
hf download mit-han-lab/Qwen3.8-27B-PEAR --revision 65176e435e5fa80a059ebfafaf8215e6ad00a83e \
  --local-dir $MODELS/Qwen3.8-27B-PEAR                                                   # stage-1 target
hf download DCTR/FlashRobo-27B --local-dir $MODELS/FlashRobo-27B
hf download DCTR/FlashRobo-27B-DFlash2 --local-dir $MODELS/FlashRobo-27B-DFlash2
```

Pinned checkouts (in `third_party/`, git-ignored):

| Project | Commit | Used for |
|---|---|---|
| [mit-han-lab/pear](https://github.com/mit-han-lab/pear) | `d604856a` | LIBERO env classes, agent protocol, simulator installers |
| [z-lab/dflash](https://github.com/z-lab/dflash) | `07ebd93d` | `DFlash2DraftModel` |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | `7224fce1` | serving (`--speculative-algorithm DFLASH`), no patches |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) / [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) / [LIBERO-plus](https://github.com/sylvestf/LIBERO-plus) | `8f1084e3` / `eafdb809` / `4976dc30` | via PEAR's installer |

- **Needs** a CUDA machine, `uv` and a Rust toolchain (sglang's build compiles Rust extensions).
- **"nvcc not found" or a CUDA header mismatch** in sglang's JIT kernels: point `CUDA_HOME` at a CUDA toolkit that
  matches torch's CUDA runtime.

| Variable | Meaning |
|---|---|
| `TARGET_MODEL` | the policy whose rollouts are collected, trained on or served |
| `DRAFT_INIT` | the drafter training starts from |
| `DRAFT`, `ROLLOUT_DRAFT` | the drafter served while measuring / while collecting (`none` = plain decoding) |
| `GPUS`, `TRAIN_GPUS`, `TP` | GPUs to use, GPUs for training, GPUs per server (default 2; 80 GB GPUs need 2) |

CPU checks (no GPU): `scripts/cpu_tests.sh`.

## 6. Files

```
install/install.sh          pinned checkouts (PEAR, z-lab/dflash, sglang) + LIBERO sim envs via PEAR's installer
configs/                    serve.env, rollouts.env (sampling, plans), stage1_b7.env, stage2_flashrobo.env
data/libero_driver.py       closed-loop LIBERO driver against an OpenAI-compatible SGLang server
data/envs/                  LIBERO-90 env, a persistent MuJoCo scene, its bit-exactness check
train/                      prep_backbone.py (shards), train_backbone.py, export_draft.py, check_shards.py
eval/                       summarize_al.py, analyze_pair.py, replay_eval.py, smoke_al.py
scripts/                    collect.sh, train_drafter.sh, eval_acceptance.sh, cpu_tests.sh, slurm/ example
```

**Credits.**
- **Lingjie Chen** wrote the training code, the rollout driver, the persistent scene and the analysis tools, and
  trained the stage-1 drafter.
- [z-lab/dflash](https://github.com/z-lab/dflash) (MIT): the DFlash2 model definition.
- [Inco DFlash2](https://inco.ai/blog/dflash2/): the architecture and the initial weights.
- [SGLang](https://github.com/sgl-project/sglang) (Apache-2.0): the serving engine.
- [PEAR](https://github.com/mit-han-lab/pear) (Apache-2.0): the policy, its deployment protocol and the LIBERO env
  classes.
- LIBERO, LIBERO-PRO and LIBERO-plus: the benchmarks.
