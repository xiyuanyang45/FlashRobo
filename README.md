<div align="center">

# FlashRobo: Your VLM is a Robot Policy via Real-Time Reasoning

**An open 27B vision-language model that reasons in plain language before every move, at 1.0–1.8 decisions per second.**

[**Project page**](https://xiyuanyang45.github.io/FlashRobo/) &nbsp;|&nbsp;
[**Models**](https://huggingface.co/DCTR/FlashRobo-27B) &nbsp;|&nbsp;
[**Full results**](https://xiyuanyang45.github.io/FlashRobo/appendix.html) &nbsp;|&nbsp;
[**Citation**](#citation)

Xiyuan Yang<sup>1†</sup>, Lingjie Chen<sup>1†</sup>, Pinxin Liu<sup>2†</sup>, Shentao Yang<sup>3</sup>, Tianxin Wei<sup>4</sup>, Xuying Ning<sup>1</sup>, Yuejia Li<sup>5</sup>, Jing Lyu<sup>6</sup>, Jianshu Zhang<sup>7</sup>, Bingxuan Li<sup>1</sup>, Rui Pan<sup>1</sup>, Hanghang Tong<sup>1*</sup>, Jingrui He<sup>1*</sup>, Zhenyu Liao<sup>6*</sup>

<sup>1</sup>University of Illinois Urbana-Champaign &nbsp; <sup>2</sup>University of Rochester &nbsp; <sup>3</sup>The University of Texas at Austin &nbsp; <sup>4</sup>Meta &nbsp; <sup>5</sup>UC Berkeley &nbsp; <sup>6</sup>Independent Researcher &nbsp; <sup>7</sup>Northwestern University

<sup>†</sup>Equal contribution &nbsp; <sup>*</sup>Corresponding authors

</div>

<p align="center">
  <img src="docs/assets/readme/teaser.jpg" width="900" alt="FlashRobo and GPT 6 Astral on the same LIBERO task and initial state: FlashRobo has finished in 19.2 s while GPT 6 Astral is 31 s into a 100 s episode">
</p>
<p align="center"><sub>Same LIBERO task, same initial state, replayed at measured speed: FlashRobo has finished (19.2 s) while GPT 6 Astral is
31 s into its 100 s episode. Reasoning speed-up of FlashRobo on this task: 10.2× over GPT 6 Astral, 43.0× over Opus 5.5,
9.1× over Qwen3.8-27B (PEAR) + DFlash. More comparisons are in the project page's Video Demos.</sub></p>

| Policy frequency | Reasoning speed | In-domain (LIBERO) | OOD (LIBERO-Pro) | Zero-shot (RoboLab) |
|:---:|:---:|:---:|:---:|:---:|
| **1.0–1.8 Hz** | **1,000+ TPS** per request | **74.3%** | **63.6%** | **33.3%** |

<sub>Hz = decisions per second (reasoning + executing the move) over the LIBERO and LIBERO-Pro demo episodes. TPS = single-request
decoding on 2× B300 for prompts up to 16k tokens. Success rates at a 128k-token budget.</sub>

## About

Open VLMs post-trained with RL already work as robot policies on LIBERO, LIBERO-Pro, RoboDojo and RoboLab, but they
think for over 3,200 tokens before each move, which is more than 4 s per action even on a GB300. FlashRobo is a recipe
and a serving stack that make such a policy reason in near real time, with full chains of thought. It has three parts,
each in its own folder with its own README:

| | Component | What it changes | Result | Code |
|---|---|---|---|---|
| ① | **Efficient-reasoning post-training**: RL with a length-aware reward | fewer tokens per decision | 0.58× tokens, +4.4 pp success on average | [`1_post_training/`](1_post_training/) |
| ② | **Multi-token prediction**: a drafter trained on the policy's own rollouts | longer acceptance length | 4.06 accepted tokens per step (3.2 off the shelf), 3.5× faster decoding | [`2_multi_token_prediction/`](2_multi_token_prediction/) |
| ③ | **Deployment optimization**: NVFP4 + PEAR's decode megakernel extended to TP2 | less time per decoding step | 1,000+ TPS per request on 2× B300, 1.7× faster than SGLang on average | [`3_deployment/`](3_deployment/) |

Together, thinking time per LIBERO decision drops from 18.2 s to 1.3 s (14× less) against Qwen3.8-27B (PEAR) without
acceleration, and from 4.3 s to 1.3 s (3.4× less) against PEAR as published (DFlash2 + its megakernel on a GB300).
[`evaluation/`](evaluation/) runs all four benchmarks with the same protocol for every model.

- **Trains with** PEAR's veRL-based RL stack (LoRA on Qwen3.8-27B-PEAR) on LIBERO and RoboDojo.
- **Speeds up with** a DFlash2 drafter fine-tuned on the policy's own decision rounds.
- **Deploys with** an NVFP4 checkpoint (NVIDIA ModelOpt) on SGLang, or on our TP2 megakernel on 2× B300.
- **Evaluates on** LIBERO, LIBERO-Pro, RoboDojo and RoboLab-120 (zero-shot).

## News

- **[2026/12/04]** Code release: post-training, multi-token prediction, deployment and evaluation.
- **[2026/12/03]** Project page and models: [FlashRobo-27B](https://huggingface.co/DCTR/FlashRobo-27B),
  [FlashRobo-27B-NVFP4](https://huggingface.co/DCTR/FlashRobo-27B-NVFP4) and
  [FlashRobo-27B-DFlash2](https://huggingface.co/DCTR/FlashRobo-27B-DFlash2).

## Models

| Model | Precision | Role | Use with |
|---|---|---|---|
| [DCTR/FlashRobo-27B](https://huggingface.co/DCTR/FlashRobo-27B) | BF16 | the post-trained policy (①), merged LoRA on Qwen3.8-27B-PEAR | training, evaluation |
| [DCTR/FlashRobo-27B-NVFP4](https://huggingface.co/DCTR/FlashRobo-27B-NVFP4) | NVFP4 | the policy quantized for deployment (③) | SGLang, the TP2 megakernel |
| [DCTR/FlashRobo-27B-DFlash2](https://huggingface.co/DCTR/FlashRobo-27B-DFlash2) | BF16 | the drafter for multi-token prediction (②), block size 8 | either checkpoint above |

## Results

**Success and tokens.** Success rate (%) and mean generated tokens per episode, Qwen3.8-27B-PEAR → FlashRobo-27B, both
run by us on each benchmark's full set. 64k / 128k = generation budget per episode.

| Benchmark | Setting | Success, 64k | Success, 128k | Tokens per episode, 64k | Tokens per episode, 128k |
|---|---|---|---|---|---|
| LIBERO | training tasks | 68.3 → **73.1** (+4.8) | 71.6 → **74.3** (+2.7) | 25.9k → **17.3k** | 38.5k → **22.2k** |
| LIBERO-Pro | unseen tasks | 57.9 → **62.8** (+4.9) | 62.6 → **63.6** (+1.0) | 30.3k → **20.9k** | 45.8k → **26.3k** |
| RoboDojo | training tasks | 52.1 → **66.2** (+14.1) | 71.3 → 69.5 (−1.8) | 38.7k → **25.0k** | 52.1k → **28.9k** |
| RoboLab-120 | unseen arm + tasks, zero-shot | 20.0 → **27.9** (+7.9) | 31.7 → **33.3** (+1.6) | 49.2k → **38.9k** | 89.0k → **66.3k** |

**Speed.** Batch size one, 2× B300, the same NVFP4 model and DFlash2 drafter in both systems; ranges span the four
benchmarks. Details in [`3_deployment/benchmarks/`](3_deployment/benchmarks/).

| | SGLang + DFlash (TP2) | TP2 megakernel (ours) |
|---|---|---|
| Decoding TPS per request, prompts up to 16k (prefill excluded) | 553–597 | **1,012–1,160** (1.85×) |
| End-to-end TPS per request, whole episodes (prompts up to 64k) | 423–534 | **803–880** (1.7×) |
| Time per decoding step (draft + verify) | 8.2 ms | **4.6 ms** |

All results are in simulation. Episode timing comes from replaying recorded episodes at the measured decoding speeds.
The 256k-budget results are in the [appendix](https://xiyuanyang45.github.io/FlashRobo/appendix.html).

## Quick start

Serve FlashRobo with its drafter on SGLang (two GPUs, tensor parallel 2):

```bash
git clone https://github.com/xiyuanyang45/FlashRobo && cd FlashRobo
pip install "sglang[all]==0.5.23"
hf download DCTR/FlashRobo-27B-NVFP4   --local-dir models/FlashRobo-27B-NVFP4
hf download DCTR/FlashRobo-27B-DFlash2 --local-dir models/FlashRobo-27B-DFlash2
MODEL=models/FlashRobo-27B-NVFP4 DRAFT=models/FlashRobo-27B-DFlash2 GPUS=0,1 TP=2 bash 3_deployment/sglang/serve.sh
```

The server speaks the OpenAI-compatible API on port 30000. To run it as a robot policy in the simulators, follow
[`evaluation/README.md`](evaluation/README.md) (PEAR's environments, then one script per benchmark). For 1,000+ TPS,
serve on the TP2 megakernel instead ([`3_deployment/README.md`](3_deployment/README.md), 2× B300).

## Components

**① Efficient-reasoning post-training** ([`1_post_training/`](1_post_training/)). GRPO with a success-gated,
length-aware reward on top of PEAR's training stack: a failure gets 0, a success earns more the shorter it is relative
to the shortest success in its group, and the length term only turns on once more than half of a scene's 8 tries
succeed. LoRA (rank 64) on Qwen3.8-27B-PEAR, LIBERO + RoboDojo, 76 steps. Includes the recipe and episode lists, launch
scripts for one 8× H100 node, LoRA export and merge, and CPU tests of the reward.

**② Multi-token prediction** ([`2_multi_token_prediction/`](2_multi_token_prediction/)). Collect the policy's own
decision rounds in the simulators, fine-tune a DFlash2 drafter on them, and measure the acceptance length offline and
in serving. Includes the rollout driver, the two-stage training recipe (with a Slurm example) and the evaluation tools.

**③ Deployment optimization** ([`3_deployment/`](3_deployment/)). NVFP4 post-training quantization with NVIDIA ModelOpt,
calibrated on the policy's own long trajectories; the SGLang + DFlash baseline; PEAR's open-source decode megakernel
extended to tensor parallelism 2 (one persistent kernel per step runs the 27B target, the speculative sampler and the
draft; the two GPUs swap partial sums over NVLink); and the benchmarks behind every speed number. `DESIGN.md` explains
what changes for TP2 and why.

**Evaluation** ([`evaluation/`](evaluation/)). One script per benchmark, the exact episode lists, and a summary script
for the tables.
- The accuracy numbers come from the BF16 checkpoint, served by vLLM inside PEAR's recipe. Settings for H100 and
  A100 (`GPU=h100` / `GPU=a100`) are in the evaluation README.
- Every benchmark ran once at 256k. The 64k and 128k numbers replay those records at the lower budget; the README
  explains why this is valid and how it was checked.
- [`evaluation/isaac/`](evaluation/isaac/) sets up RoboDojo and RoboLab on Isaac Sim 6.x on A100 / H100 / B200: what
  the machine needs, the installers, Apps per GPU, and two fixes that change results.

## Hardware we used

| Step | Hardware | Notes |
|---|---|---|
| Post-training | one 8× H100 node (trainer on GPUs 0–3, rollout on 4–7) + RoboDojo simulator machines | `train.sh` also has PEAR's one-role-per-machine layout and its GB300 settings |
| Drafter training | stage 1: 16 GPUs on 2 nodes; stage 2: 1 GPU | acceptance measured on 2× H100 |
| Quantization | 2× H100 80 GB | ModelOpt at a pinned commit plus our long-context patch |
| Serving, SGLang | 2 GPUs, tensor parallel 2 | |
| Serving, TP2 megakernel | 2× B300 with NVLink (SM103, `sm_103a`) | one request at a time, NVFP4 weights, BF16 KV cache |
| Evaluation | 8× H100 or 8× A100 for the model (and LIBERO's CPU simulators); A100 40 GB / H100 80 GB simulator GPUs for RoboDojo and RoboLab | see [`evaluation/isaac/`](evaluation/isaac/) |

## Repository layout

```
1_post_training/            ① RL post-training with the length-aware reward
  3rdparty/                   checkout_pear.sh + patches (PEAR at a pinned commit)
  flashrobo_rl/               the reward, the picture-card prompt, LoRA helpers
  configs/ scripts/ tests/    the released recipe and episode lists, train.sh, LoRA export / merge, CPU tests
2_multi_token_prediction/   ② the drafter: collect rollouts -> train -> measure acceptance
  install/ data/ train/ eval/ configs/ scripts/
3_deployment/               ③ serving at batch size one
  quantization/nvfp4/         NVFP4 with NVIDIA ModelOpt
  sglang/                     the SGLang + DFlash baseline
  megakernel_tp2/             checkout + patches, build, serve, DESIGN.md
  benchmarks/                 how every speed number was measured
evaluation/                 LIBERO, LIBERO-Pro, RoboDojo, RoboLab: scripts, episode lists, summarize.py, patches
  isaac/                      Isaac Sim 6.x for RoboDojo / RoboLab on A100, H100, B200
docs/                       the project page (GitHub Pages)
```

Third-party code is not copied in: each install script checks out the upstream project at a pinned commit and
applies our patches, the way PEAR handles its patched veRL. The recorded trajectories behind the released checkpoints
are not part of this repository.

## Acknowledgments

FlashRobo builds on [PEAR](https://github.com/mit-han-lab/pear) (the training and evaluation stack, the base policy
Qwen3.8-27B-PEAR, and the decode megakernel we extend), [DFlash](https://github.com/z-lab/dflash) and Inco's
[DFlash2](https://inco.ai/blog/dflash2/) (the drafter), [SGLang](https://github.com/sgl-project/sglang) (the serving
baseline), [vLLM](https://github.com/vllm-project/vllm) (the engine under PEAR's deploy server) and
[NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) (NVFP4). We thank the authors of
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), LIBERO-Pro, [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo)
and [RoboLab](https://github.com/NVlabs/RoboLab) for their benchmarks.

## License

Code: Apache-2.0 ([`LICENSE`](LICENSE)); [`NOTICE`](NOTICE) lists what derives from which project. The models on
Hugging Face follow the license of their base model.

## Citation

```bibtex
@misc{yang2026flashrobo,
  title        = {FlashRobo: Your VLM is a Robot Policy via Real-Time Reasoning},
  author       = {Yang, Xiyuan and Chen, Lingjie and Liu, Pinxin and Yang, Shentao and Wei, Tianxin and
                  Ning, Xuying and Li, Yuejia and Lyu, Jing and Zhang, Jianshu and Li, Bingxuan and Pan, Rui and Tong, Hanghang and He, Jingrui and Liao, Zhenyu},
  year         = {2026},
  howpublished = {\url{https://xiyuanyang45.github.io/FlashRobo/}},
  note         = {Code: https://github.com/xiyuanyang45/FlashRobo}
}
```

Contact: xiyuany4@illinois.edu, lingjie7@illinois.edu, liaozhenyu2004@gmail.com
