# ③ Deployment Optimization

📄 [Paper](https://xiyuanyang45.github.io/FlashRobo/paper/FlashRobo.pdf) &nbsp;·&nbsp; 🌐 [Project page](https://xiyuanyang45.github.io/FlashRobo/#mk) &nbsp;·&nbsp; 🤗 [FlashRobo-27B-NVFP4](https://huggingface.co/DCTR/FlashRobo-27B-NVFP4) &nbsp;·&nbsp; 🏠 [Repository](../README.md)

Serves FlashRobo-27B for one robot at a time (batch size one) on two B300 GPUs. With the NVFP4 checkpoint, the DFlash2
drafter and our TP2 decode megakernel it decodes at **1,000+ tokens/s per request**
([project page, Section 2.3](https://xiyuanyang45.github.io/FlashRobo/#mk)).

**Contents**

1. [Method](#1-method): what makes a decoding step fast, and the settings in one table
2. [Quantize](#2-quantize): FlashRobo-27B → FlashRobo-27B-NVFP4
3. [Serve](#3-serve): SGLang + DFlash, or the TP2 megakernel
4. [Measure](#4-measure): the benchmarks behind every speed number
5. [Results](#5-results)
6. [Files](#6-files)

## 1. Method

**Quantization.** NVFP4 weights, made with NVIDIA ModelOpt and NVIDIA's own NVFP4 recipe for Qwen3.8-27B. Only the
calibration set is ours: the policy's own long robot trajectories.

**TP2 megakernel.** It extends PEAR's open-source decode megakernel to two GPUs.
- One persistent kernel per decoding step runs the whole 27B target model, the in-kernel speculative sampler and the
  fused draft, instead of about 1,300 small kernels.
- Each GPU holds half of every layer, and the two swap partial sums over NVLink after each layer.
- [`megakernel_tp2/DESIGN.md`](megakernel_tp2/DESIGN.md) explains what changes for TP2 and why.

| Setting | Value |
|---|---|
| Serving hardware | 2× NVIDIA B300 with NVLink; the megakernel is built for SM103 (`sm_103a`, B300 / GB300) |
| Request pattern | one request at a time (a robot waits for every decision) |
| Weights | [DCTR/FlashRobo-27B-NVFP4](https://huggingface.co/DCTR/FlashRobo-27B-NVFP4): NVFP4 (block 16) MLP and `lm_head`, the same 401 quantized layers as `nvidia/Qwen3.8-27B-NVFP4` |
| Quantizer | NVIDIA ModelOpt at commit `4898c65`, plus our long-context patch; 2× H100 80 GB |
| Calibration | 640 samples (5.3 M tokens) of FlashRobo-27B's trajectories on the four benchmarks: 128 whole trajectories of up to 64k tokens, 512 windows of 2k tokens |
| Drafter | [DCTR/FlashRobo-27B-DFlash2](https://huggingface.co/DCTR/FlashRobo-27B-DFlash2), block size 8 |
| KV cache | BF16 |
| Megakernel | PEAR at `b8dbee6` + our patches 0001–0005; 144 CTAs per launch (a B300 has 148 SMs) |
| Baseline engine | SGLang 0.5.23 with DFlash, tensor parallel 2, the same model and drafter |

## 2. Quantize

The published `DCTR/FlashRobo-27B-NVFP4` came from these commands. It is the only quantized checkpoint we release.

```bash
cd quantization/nvfp4
python build_calib.py long    --tokenizer $BF16 --out long.jsonl    libero=L.jsonl libero_pro=P.jsonl robodojo=D.jsonl robolab=R.jsonl
python build_calib.py windows --tokenizer $BF16 --out windows.jsonl libero=L.jsonl libero_pro=P.jsonl robodojo=D.jsonl robolab=R.jsonl
python build_calib.py mix --out calib_mix.jsonl long.jsonl windows.jsonl
BF16=<FlashRobo-27B dir> CALIB=calib_mix.jsonl OUT=FlashRobo-27B-NVFP4 MO_DIR=<ModelOpt checkout> bash quantize_nvfp4.sh
```

- **Inputs:** one recorded trajectory per line (`{"text": ...}` in the chat markup). The trajectories behind the
  published checkpoint are not part of this repository.
- **Output:** the checkpoint directory `OUT`.
- **Patch:** calibrating on 64k-token samples needs `modelopt_4898c65_long_context.patch` (four switches, each off
  unless its environment variable is set; see the patch header).

## 3. Serve

**SGLang + DFlash** (any two GPUs; the baseline of the speed numbers):

```bash
pip install "sglang[all]==0.5.23"
MODEL=DCTR/FlashRobo-27B-NVFP4 DRAFT=DCTR/FlashRobo-27B-DFlash2 GPUS=0,1 TP=2 bash sglang/serve.sh   # port 30000
```

`--speculative-num-draft-tokens` must equal the drafter's block size (8); `serve.sh` sets it.

**TP2 megakernel** (2× B300):

```bash
bash megakernel_tp2/checkout_pear.sh pear                     # PEAR b8dbee6 + patches 0001-0005
(cd pear && WORK_DIR=<work dir> bash scripts/install.sh server) # PEAR's server environment
PEAR_DIR=$PWD/pear WORK_DIR=<work dir> bash megakernel_tp2/build.sh
PEAR_DIR=$PWD/pear WORK_DIR=<work dir> MODEL=<NVFP4 dir> DRAFT=<drafter dir> RUN=<run dir> \
  bash megakernel_tp2/serve.sh 2>&1 | tee serve.log           # port 8000
```

- Without a GPU, `build.sh --compile-only` compiles the TP2 kernel with nvcc for `sm_103a`, to check the sources.
- TP1 (one GPU) is PEAR's original path and stays unchanged.

| Variable | Meaning |
|---|---|
| `MODEL`, `DRAFT` | the NVFP4 checkpoint and the drafter (local dirs; SGLang also takes Hub ids) |
| `PEAR_DIR`, `WORK_DIR` | the patched PEAR checkout and the directory its `install.sh server` built |
| `RUN` | the megakernel server's log directory |
| `GPU_INDEX` / `GPUS`, `PORT`, `NAME` | the two GPUs (default `0,1`), server port, served model name |
| `LOCAL_DIR` | local-disk cache for JIT builds (default `/var/tmp/$USER/pear`) |
| `PEAR_NSM` | CTAs per launch, default 144 |
| `PEAR_TP2_CHECK` | 1 (default): a per-launch cross-rank check of the host inputs |

## 4. Measure

Replay recorded episodes against a running server, one request at a time:

```bash
PORT=8000  NAME=flashrobo OUT=runs/megakernel_tp2 bash benchmarks/run_replay.sh   # the megakernel server
PORT=30000 NAME=flashrobo OUT=runs/sglang_tp2 bash benchmarks/run_replay.sh       # the SGLang server
python benchmarks/e2e_tps.py runs/sglang_tp2 runs/megakernel_tp2                  # end-to-end tokens/s per benchmark
python benchmarks/ctx_table.py serve.log runs/megakernel_tp2/turns.jsonl runs/ctx_table   # tokens/s vs context
python benchmarks/sglang_step_profile.py --port 30000 --traces infer-bench/traces --out runs/sglang_profile
```

- `run_replay.sh` downloads the replay set into `BENCH_DIR`, and writes per-turn timings to `OUT/turns.jsonl`.
- [`benchmarks/README.md`](benchmarks/README.md) says how each number on the page was measured, with caveats.

## 5. Results

Batch size one, 2× B300; ranges span the four benchmarks (LIBERO, LIBERO-Pro, RoboDojo, RoboLab).

| | TP2 megakernel |
|---|---|
| Decoding speed per request, prompts up to 16k (prefill excluded) | **1,012–1,160 tokens/s** |
| Decoding speed per request, whole episodes (prompts up to 64k) | **803–880 tokens/s** |
| Time per decoding step (draft + verify) | **4.6 ms**: one launch, target 3.19 ms + draft 0.53 ms |

The comparison with SGLang (1.7× on average end to end) is in
[Section 2.3 of the project page](https://xiyuanyang45.github.io/FlashRobo/#mk).

## 6. Files

```
quantization/nvfp4/         build_calib.py (calibration set), quantize_nvfp4.sh (ModelOpt PTQ),
                            modelopt_4898c65_long_context.patch (64k-token calibration samples)
sglang/serve.sh             the SGLang + DFlash server (sglang 0.5.23)
megakernel_tp2/             checkout_pear.sh, patches/0001-0005 (kernel, schedule + host, serving config, CPU tests,
                            B300 fixes), build.sh, serve.sh, DESIGN.md, LICENSE + NOTICE (Apache-2.0, derived from PEAR)
benchmarks/                 run_replay.sh, e2e_tps.py, ctx_table.py, sglang_step_profile.py,
                            nvlink_exchange_pingpong.cu (latency of one TP2 exchange), README.md
```

**Credits.**
- [PEAR](https://github.com/mit-han-lab/pear) (Apache-2.0) wrote the decode megakernel, its schedule builder, the
  in-kernel speculative sampler, the fused DFlash draft and the deploy server; `megakernel_tp2/patches` extend them
  to two GPUs.
- [SGLang](https://github.com/sgl-project/sglang): the baseline engine.
- [DFlash / DFlash2](https://github.com/z-lab/dflash): the drafter.
- [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) (Apache-2.0): the NVFP4 recipe and tooling.
- [vLLM](https://github.com/vllm-project/vllm): the engine under PEAR's deploy server.
