# Evaluation

This folder evaluates FlashRobo-27B ([DCTR/FlashRobo-27B](https://huggingface.co/DCTR/FlashRobo-27B)) and its
baseline PEAR-27B ([mit-han-lab/Qwen3.8-27B-PEAR](https://huggingface.co/mit-han-lab/Qwen3.8-27B-PEAR), the final
release) on four simulated manipulation benchmarks. Every number on the
[project page](https://xiyuanyang45.github.io/FlashRobo/) comes from this protocol. We use MIT Han Lab's PEAR
evaluation harness ([mit-han-lab/pear](https://github.com/mit-han-lab/pear), `examples/eval/`) unchanged, except for
three things: the policy, its prompt and the episode set of LIBERO-Pro. There is one script per benchmark, in the
style of PEAR's own `eval_<benchmark>.sh`.

## At a glance

- **Model.** The accuracy numbers come from the BF16 checkpoint, loaded directly:
  [DCTR/FlashRobo-27B](https://huggingface.co/DCTR/FlashRobo-27B) (the LoRA already merged). The baseline is
  `mit-han-lab/Qwen3.8-27B-PEAR` in BF16. No quantization and no drafter are involved. The speed numbers are measured
  separately, in `../3_deployment/`.
- **Inference.** PEAR's recipe starts vLLM replicas inside its Ray `rollout` workers. On an 8-GPU machine that is two
  tensor-parallel-4 replicas with 32 sessions each. The sampling is PEAR's (temperature 1.0, top_p 0.95), one
  trajectory per episode. See [Inference](#inference) for the H100 and A100 settings.
- **Budgets.** We ran every benchmark once at 256k tokens per episode. **The 64k and 128k numbers are the same 256k
  records cut at the lower budget** (truncation replay with `summarize.py`). The section
  [How 64k and 128k were obtained](#how-64k-and-128k-were-obtained-truncation-replay) explains why this is valid and how
  it was checked.
- **Simulators.**
  - LIBERO and LIBERO-Pro: MuJoCo on the inference machines' CPUs.
  - RoboDojo and RoboLab: Isaac Sim on simulator GPUs. We ran them on A100 and H100.
  - Setup, versions, Apps per GPU and the fixes these simulators need: [`isaac/README.md`](isaac/README.md).

## Protocol

**The policy loop.** The policy is the VLM itself; there are no perception tools or planners. On each turn it gets the
camera frames and the arm state, writes its reasoning, and ends with one JSON action (end-effector pose and gripper).
PEAR executes the action through inverse kinematics and appends the next observation. The context is never truncated.
An episode ends in one of three ways: success, the simulator's own step or time limit, or the generation budget.

**Benchmarks and episode sets.** All four sets are PEAR's full sets, except LIBERO-Pro (see the note below the table).

| Benchmark | Episodes | Episode file | What it tests | Simulator | Frames per observation |
|---|---|---|---|---|---|
| LIBERO | 2,000 = 4 suites × 10 tasks × initial states 0–49 | `episodes/libero_2000.json` (PEAR's `libero_all.json`) | the training tasks | MuJoCo, CPU rendering on the rollout machines | 2 × 512×512 (256 tokens each) |
| LIBERO-Pro | 1,600 = 4 perturbations (lan, object, swap, task) × 4 suites × 10 tasks × initial states 0–9 | `episodes/libero_pro_1600.json` | new instructions, swapped objects, moved layouts in familiar scenes | as LIBERO | 2 × 512×512 |
| RoboDojo | 328 = general_pickup + align_blocks, 3 layout sets each, random_seed 0 | `episodes/robodojo_328.json` (PEAR's `pickup_align_all.json`) | the training tasks (two-arm ARX X5) | Isaac Sim, on simulator machines | 3 × 640×480 (300 tokens each) |
| RoboLab-120 | 120 tasks, one episode each | `episodes/robolab_120.json` (PEAR's `benchmark.json`) | zero-shot: a Franka + Robotiq arm and tasks that no training saw | Isaac Sim, on simulator machines | 2 × 640×360 (220 tokens each) |

- **LIBERO-Pro.** PEAR's own set (`pear/envs/libero_pro/configs/all.json`) has 10,000 episodes: it adds a fifth
  category, "none", and initial states 10–49. "none" is the unperturbed LIBERO task (already covered by LIBERO), and
  the PEAR paper reports only the four perturbations. Initial states 0–9 keep the 95% interval of the four-perturbation
  mean at about ±2.4 points, close to LIBERO's ±2.0. To run the full set, set
  `EPISODES=$PEAR_ROOT/pear/envs/libero_pro/configs/all.json` and pass `--expected libero_pro=10000` to `summarize.py`.
- **Training overlap.** FlashRobo-27B's post-training used 1,024 of the 2,000 LIBERO episodes (initial states) and
  256 of the 328 RoboDojo layouts. `summarize.py` also reports the unseen parts: `episodes/libero_heldout_976.json`
  and `episodes/robodojo_heldout_72.json`. PEAR-27B itself was trained on LIBERO and RoboDojo.
- **Smoke sets.** `episodes/smoke/<benchmark>.json` hold two episodes each.

**Settings.** These are PEAR's defaults, and we do not change them: temperature 1.0, top_p 0.95, top_k −1; thinking
on, at the chat template's default effort (xhigh); one trajectory per episode; `MAX_PROMPT` 4096; 32 sessions per vLLM
replica; BF16 weights. The prompts differ by model:

- FlashRobo-27B uses the prompt it was trained with: `PROMPT=cards` (the default here, `PEAR_ASSET_HINTS=cards`).
  The first user turn adds a small picture card per scene object, showing it as the fixed camera sees it and from
  straight above. Cards exist for LIBERO, LIBERO-Pro and RoboDojo. RoboLab has none, so its prompt is PEAR's own.
- PEAR-27B uses PEAR's own prompt: `PROMPT=plain`.

**Generation budget.** The generation budget $B$ is PEAR's `MAX_RESPONSE`, the only budget setting. vLLM's
`max_model_len` is $4096 + B$. The budget counts every token after the first prompt: the model's turns plus the
observations appended after each action. An episode $e$ with turns $t = 1..T_e$ spends

$$R_e = \sum_{t} g_{e,t} + \sum_{t<T_e} \big(s_{e,t} + c \cdot f\big)$$

where $g_{e,t}$ is the tokens of turn $t$ (reasoning, action JSON, end-of-turn mark), $s_{e,t}$ the text tokens of
the observation after it (state JSON and a reminder), $c$ the cameras and $f$ the tokens per frame. When the next turn
or observation would bring $R_e$ to $B$, the episode ends as a failure. There is no limit on turns, and the per-turn
generation limit is the remaining budget. We report $B$ = 64k, 128k (the page's default) and 256k (PEAR's own value,
in the page's appendix).

### How 64k and 128k were obtained: truncation replay

We ran every benchmark only at 256k. The 64k and 128k numbers,
for both models, are the same 256k records cut at the lower budget. This is valid because the model never sees its
budget: there is no budget text in any prompt and no per-turn cap other than the remaining budget. An episode's first
$B$ tokens at 256k are therefore a sample of what a run at budget $B$ would produce. The episode counts as a success at
$B$ if it succeeded before reaching $B$. `summarize.py` rebuilds each episode's $R_e$ turn by turn with the model's
tokenizer and chat template, then applies the rule above. Two checks:

- **Rebuild check.** Replaying at the run's own budget must reproduce every recorded outcome. It did on every run we
  checked (0 changes), and episodes that the 256k budget ended rebuild to 256,001–256,008 tokens.
- **Against separate runs.** On RoboLab-120 we compared the replay against a separate run at a 96k budget. PEAR-27B
  gave 24.2% (replay) vs 19.2% (run); an intermediate checkpoint of our training gave 29.2% vs 26.7%. Two independent
  120-episode samples differ by up to about ±10 points by chance, so both gaps are within noise. Both replays came out
  higher, though, so a small optimistic bias of the replay cannot be ruled out; it would affect both models' 64k and
  128k numbers.

**Metrics.** Both are computed per benchmark and budget.

- **Success rate**: $\hat p = k/n$, with $k$ the successful episodes and $n$ the episodes attempted (all of them, also
  those that the budget or the simulator ended). The 95% Wilson interval is
  $\big(\hat p + \tfrac{z^2}{2n} \pm z\sqrt{\hat p(1-\hat p)/n + z^2/(4n^2)}\big) / (1 + z^2/n)$ with $z = 1.96$.
- **Generated tokens per episode**: the mean over the $n$ episodes of $\sum_t g_{e,t}$, counted up to the budget cut
  and including failures. This is the tokens the model writes, without the observation tokens. The page reports it in
  thousands.

Repeats of the same episodes (`REP=1,2,...`) are pooled into one rate over all their episodes. Their interval treats
the repeats as independent, so it is slightly too narrow.

## Inference

The scripts load the policy as a plain model directory: `MODEL=<dir>`, a download of `DCTR/FlashRobo-27B` (BF16) or
of `mit-han-lab/Qwen3.8-27B-PEAR`. PEAR's recipe serves it with vLLM inside its Ray rollout workers.
- Replicas: `TP` GPUs each (4 for the 27B model), `SESSIONS_PER_REPLICA` episodes in flight per replica.
- LMCache: a host-memory KV tier that keeps long contexts cheap to resume after each simulator step.

The settings per GPU type:

| GPU | `GPU=` | What it sets | Sessions per replica | Ran here |
|---|---|---|---|---|
| H100 80 GB | `h100` | PEAR's own H100 configuration: its Hopper decode kernels, an fp32 `lm_head`, LMCache | 32 | PEAR-27B on part of LIBERO, RoboDojo and RoboLab; FlashRobo-27B on RoboDojo |
| A100 40 GB | `a100` | PEAR's H100 configuration, plus `rollout.kernels=null` (vLLM's own model: PEAR has no A100 kernels), the fp32-head override removed, and LMCache off | 8 at 256k (16 at 64k) | PEAR-27B on part of LIBERO and all of LIBERO-Pro |
| GB300 | `gb300` | PEAR's own GB300 configuration | 32 | not run by us. FlashRobo-27B's LIBERO, LIBERO-Pro and RoboLab numbers come from a co-author's 8×B200 machines |

- `GPU=a100` is a shortcut of `scripts/_common.sh` for the three Hydra overrides our A100 runs used, also passed as
  extra arguments:
  - `actor_rollout_ref.rollout.kernels=null`
  - `~actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.head_dtype`
  - `actor_rollout_ref.rollout.custom.lmcache.enable=false`
- With A100 80 GB cards, more sessions per replica should fit; we did not measure it.
- Do not go above 32 sessions per replica on any GPU (see Notes).
- `scripts/serve_model.sh` starts a standalone OpenAI-compatible endpoint. The four evaluation scripts do not use it.

## Setup

1. **PEAR.** Get the checkout with `../1_post_training/3rdparty/checkout_pear.sh`: PEAR at commit `f32aa1f`
   (2026-11-13), the one we used, plus the FlashRobo patches. For evaluation, they add the cards prompt
   (`pear/envs/asset_cards.py`, `prompt_hints.py`; off unless `PEAR_ASSET_HINTS` is set). For RoboLab on Isaac Sim
   6.x, also apply the gripper-width correction (off unless `ROBOLAB_MIRRORED_PAD_GAP_CM` is set; see step 3):
   `git -C $PEAR_ROOT apply $PWD/patches/robolab-gripper-width.patch`. Then install PEAR's environments as its docs
   describe (`docs/getting_started/installation.md`):

   ```bash
   cd $PEAR_ROOT && export WORK_DIR=<a directory every node sees>
   bash scripts/install.sh libero_run                        # model server, verl, LIBERO, with a GPU check
   bash scripts/install.sh libero_pro
   bash scripts/install.sh robodojo                          # RoboDojo's simulator nodes (Isaac Sim)
   bash scripts/install.sh robolab                           # RoboLab's runtime (Isaac Sim)
   ```

   Then start a Ray cluster as PEAR's quick start shows (`scripts/start_ray_node.sh`). GPU machines start as
   `rollout`; they serve the vLLM replicas and run LIBERO's CPU simulators. RoboDojo and RoboLab need simulator
   machines started as `robodojo` / `robolab`.

2. **Models.** Download FlashRobo-27B (`DCTR/FlashRobo-27B`, merged BF16) and the baseline
   `mit-han-lab/Qwen3.8-27B-PEAR`. To build FlashRobo-27B from a LoRA adapter instead, use
   `../1_post_training/scripts/merge_lora.py`.

3. **Simulators (RoboDojo, RoboLab).** Follow [`isaac/README.md`](isaac/README.md): what the machine must
   provide, the Isaac Sim version for your driver, Apps per GPU on A100 / H100 / B200, and the fixes.
   - With a driver older than 580, PEAR's own installs work unchanged.
   - From 580 on, use Isaac Sim 6.x and two fixes that change results:
     - RoboDojo's Fabric fix (`isaac/patch_robodojo_fabric.py`). Without it, the frames stay frozen and success
       collapses.
     - RoboLab's gripper-width correction (`patches/robolab-gripper-width.patch` + `ROBOLAB_MIRRORED_PAD_GAP_CM=16.62`).
       Without it, PEAR-27B scores 15–16% instead of 36.7%.

## Commands

```bash
export PEAR_ROOT=<pear checkout> WORK_DIR=<PEAR work dir> GPU=h100 RAY_ADDRESS=<head>:6379
export ROLLOUT_NNODES=<rollout machines> SIM_NNODES=<simulator machines>   # SIM_NNODES: RoboDojo / RoboLab only
export RESULTS_DIR=<results root>
export ROBOLAB_MIRRORED_PAD_GAP_CM=16.62                                   # RoboLab on Isaac Sim 6.x only

# smoke: two episodes per benchmark, in a results root of its own
for b in libero libero_pro robodojo robolab; do
  SMOKE=1 RESULTS_DIR=<smoke dir> MODEL=<FlashRobo-27B dir> BUDGET=64000 bash scripts/eval_$b.sh
done

# FlashRobo-27B (cards prompt) and PEAR-27B (plain prompt), 256k; 64k and 128k come from the replay
for b in libero libero_pro robodojo robolab; do
  MODEL=<FlashRobo-27B dir> NAME=flashrobo bash scripts/eval_$b.sh
  MODEL=<Qwen3.8-27B-PEAR dir> NAME=pear PROMPT=plain bash scripts/eval_$b.sh
done
# optional: a second independent repeat of the same episodes
MODEL=<FlashRobo-27B dir> NAME=flashrobo REP=2 bash scripts/eval_libero.sh

# table: success and generated tokens at 64k / 128k / 256k, held-out subsets, repeat check
python summarize.py "$RESULTS_DIR" --tokenizer <FlashRobo-27B dir> --out "$RESULTS_DIR/summary"
```

- **Run directories.** Each run writes `$RESULTS_DIR/<NAME>-r<REP>_<benchmark>_<budget>k/`, with PEAR's
  `val_dumps/eval_<EVAL_STEP>.jsonl` and `sim/turns_*.jsonl`, `sim/actions_*.jsonl`, plus the log `<run dir>.log`.
  **Keep `sim/`**: the replay needs it. A run whose PEAR summary exists is skipped, so rerunning the same command
  resumes.
- **`summarize.py`** needs a `transformers` that loads the model's tokenizer (PEAR's `$WORK_DIR/envs/verl/bin/python`
  does; we tested 5.17). Both models share PEAR's tokenizer.
- **Incomplete sets.** A set with fewer episodes than expected is marked PARTIAL. Do not quote it: successful
  episodes finish first, so a partial rate is biased upward. PEAR restarts a lost episode by itself
  (`TRAJECTORY_RESTART` in the log).
- **Repeat check.** Two repeats are independent samples at temperature 1.0, so they must not share outputs.
  `summarize.py` warns if more than 5% of the episodes have identical outputs.
- **Concurrency.** For more speed, add replicas or machines. Do not raise `SESSIONS_PER_REPLICA` above 32: on H100,
  64 or more sessions per replica made vLLM preempt KV cache repeatedly and halved generation speed.
- **Scale.** One pass of FlashRobo-27B is 4,048 episodes at 256k, roughly 770 episode-hours (estimated from our
  runs); on one 8×H100 machine (2 TP4 replicas × 32 sessions) that is about 12–13 hours. PEAR-27B writes about twice
  the tokens and takes longer. RoboLab's longest episodes take 1.5–1.7 h each.

## Expected results

These numbers are from the project page: 256k runs, replayed at 64k and 128k by `summarize.py`. Each cell gives the
success rate (%) and the generated tokens per episode (thousands).

| Benchmark | Episodes (PEAR-27B / FlashRobo-27B) | 64k: PEAR-27B | 64k: FlashRobo-27B | 128k: PEAR-27B | 128k: FlashRobo-27B |
|---|---|---|---|---|---|
| LIBERO | 2,000 / 4,000 | 68.3 · 25.9k | **73.1 · 17.3k** | 71.6 · 38.5k | **74.3 · 22.2k** |
| LIBERO-Pro | 1,600 / 3,200 | 57.9 · 30.3k | **62.8 · 20.9k** | 62.6 · 45.8k | **63.6 · 26.3k** |
| RoboDojo | 328 / 328 | 52.1 · 38.7k | **66.2 · 25.0k** | **71.3** · 52.1k | 69.5 · **28.9k** |
| RoboLab-120 | 120 / 240 | 20.0 · 49.2k | **27.9 · 38.9k** | 31.7 · 89.0k | **33.3 · 66.3k** |

The 256k results are in the page's [appendix](https://xiyuanyang45.github.io/FlashRobo/appendix.html).

Where each number comes from:

- **PEAR-27B**: our runs of the final Qwen3.8-27B-PEAR with the plain prompt; the page quotes one run per
  benchmark. Inference ran on 8×H100 machines (LIBERO and LIBERO-Pro also on 8×A100); Isaac Sim ran on separate
  simulator GPUs. The PEAR paper's own LIBERO and LIBERO-Pro numbers (74.4, 62.1) come from a different, LIBERO-only
  checkpoint, so they are not this row.
- **FlashRobo-27B**: LIBERO, LIBERO-Pro and RoboLab are two repeats pooled (hence 4,000 / 3,200 / 240 episodes), run
  on a co-author's 8×B200 machines. RoboDojo is one run with the same simulator setup as PEAR-27B's (Isaac Sim 6.1 on
  A100, real-time rendering), on the same 328 episodes.

Caveats:

- **Not paired.** Except on RoboDojo, the two models ran on different hardware and simulator installs.
- **Prompt confound.** The two models use different prompts (cards vs plain), and PEAR-27B was not evaluated with
  cards.
- **RoboDojo run-to-run spread.** RoboDojo is the noisiest set: about a third of the episodes change outcome between
  two runs of the same model. The table quotes one designated run per model, so FlashRobo-27B's 128k deficit to
  PEAR-27B (−1.8) is within noise.
- **Small set.** RoboLab-120 has 120 tasks, so its 95% interval is about ±8 points per run.

## Files

```
README.md              this file
summarize.py           runs -> table: success [95% CI] and generated tokens at each budget (truncation replay),
                       held-out / per-suite / per-perturbation / per-task subsets, pooled repeats, repeat-identity check
episodes/
  libero_2000.json         LIBERO, 2,000 (PEAR's libero_all.json)
  libero_pro_1600.json     LIBERO-Pro, the four paper perturbations x initial states 0-9
  robodojo_328.json        RoboDojo general_pickup + align_blocks (PEAR's pickup_align_all.json)
  robolab_120.json         RoboLab-120 (PEAR's benchmark.json)
  libero_heldout_976.json  the LIBERO episodes FlashRobo-27B never trained on
  robodojo_heldout_72.json the RoboDojo layouts FlashRobo-27B never trained on
  smoke/<benchmark>.json   two episodes each
patches/
  robolab-gripper-width.patch  PEAR pear/envs/tool.py: RoboLab gripper-width correction for Isaac Sim 6.x (opt-in)
isaac/                     Isaac Sim for RoboDojo / RoboLab on A100, H100, B200: README.md, installers, PEAR fixes,
                           a launcher that splits one machine between inference and RoboLab
scripts/
  _common.sh               shared by the four: model, prompt, budget, episodes -> PEAR's examples/eval/eval_<benchmark>.sh
  eval_libero.sh, eval_libero_pro.sh, eval_robodojo.sh, eval_robolab.sh
  serve_model.sh           a standalone OpenAI-compatible vLLM / SGLang endpoint for the policy (not used by the four
                           scripts: PEAR's recipes start their own vLLM replicas; fast serving is in ../3_deployment)
```

The scripts and the patch derive from mit-han-lab/pear (`examples/eval/`, `pear/envs/tool.py`) and keep its license,
Apache License 2.0. The episode
files for LIBERO, RoboDojo and RoboLab are PEAR's own.
