# ③ Deployment optimization

FlashRobo-27B is served at batch size one: a robot waits for every decision. This folder holds the three parts that
cut the time per decoding step on two B300 GPUs:

1. **Quantization** (`quantization/nvfp4/`): the NVFP4 checkpoint of FlashRobo-27B (`DCTR/FlashRobo-27B-NVFP4`).
2. **Baseline serving** (`sglang/`): SGLang with DFlash multi-token prediction, tensor parallel 2.
3. **Decode megakernel, TP2** (`megakernel_tp2/`): PEAR's open-source decode megakernel, extended by us to tensor
   parallelism 2. One persistent kernel per step runs the whole 27B target model, the in-kernel speculative sampler
   and the fused draft. On two GPUs, each GPU holds half of every layer and the two swap partial sums over NVLink.

```
3_deployment/
  quantization/
    nvfp4/build_calib.py        calibration set from the policy's own trajectories (long + 2k windows, mixed)
    nvfp4/quantize_nvfp4.sh     ModelOpt PTQ with NVIDIA's Qwen3.8-27B NVFP4 recipe
    nvfp4/modelopt_4898c65_long_context.patch   env-gated ModelOpt changes for 64k-token calibration samples
  sglang/serve.sh               the SGLang + DFlash baseline (sglang 0.5.23)
  megakernel_tp2/
    checkout_pear.sh            clone mit-han-lab/pear at b8dbee6 and apply patches/
    patches/0001-0005           our TP2 extension (kernel, schedule + host, serving config, CPU tests, B300 fixes)
    build.sh                    prebuild the TP2 kernel (or --compile-only: nvcc check, no GPU)
    serve.sh                    serve on 2x B300 with PEAR's deploy server
    DESIGN.md                   what changes for TP2 and why
    LICENSE, NOTICE             Apache-2.0 (the patches are derived from PEAR)
  benchmarks/
    README.md                   how the page's numbers were measured, with caveats
    run_replay.sh               single-request replay of recorded episodes (end-to-end and per-context speed)
    e2e_tps.py                  end-to-end tok/s per benchmark
    ctx_table.py                megakernel decoding tok/s vs context, with the step-time fit
    sglang_step_profile.py      GPU kernels per SGLang decoding step (torch profiler)
    nvlink_exchange_pingpong.cu latency of one TP2 partial-sum exchange over NVLink
```

## Hardware

- Serving and all speed numbers: one machine with 2x NVIDIA B300 (NVLink). The TP2 megakernel is built for SM103
  (`sm_103a`, B300 / GB300) and needs two GPUs with peer access.
- Quantization: two NVIDIA H100 80 GB GPUs.

## Results (from the project page)

Batch size one, 2x B300, the same NVFP4 model and DFlash2 drafter in both systems. Ranges span the four benchmarks
(LIBERO, LIBERO-Pro, RoboDojo, RoboLab). Measurement details are in `benchmarks/README.md`.

| | SGLang + DFlash (TP2) | TP2 megakernel |
|---|---|---|
| End-to-end TPS per request, whole episodes (prompts up to 64k) | 423–534 | 803–880 |
| Decoding TPS per request, prompts up to 16k (prefill excluded) | 553–597 | 1,012–1,160 (1.85×) |
| Time per decoding step (draft + verify) | 8.2 ms | 4.6 ms |
| GPU kernels per step | about 1,300 (83% shorter than 10 µs, median 4.4 µs) | one launch: target 3.19 ms + draft 0.53 ms |

- Speed-up over SGLang: 1.7× on average over the four benchmarks (end to end: 1.90× LIBERO, 1.89× LIBERO-Pro,
  1.65× RoboDojo, 1.55× RoboLab).
- The 3.6 ms per step that the megakernel saves is the difference of the two step times. The page attributes it to
  kernel launches, synchronisation and host scheduling; it is not measured on its own.

## How to reproduce

The environment variables below replace all machine-specific paths.

| Variable | Meaning |
|---|---|
| `MODEL`, `DRAFT` | local dirs (or Hub ids for SGLang) of `DCTR/FlashRobo-27B-NVFP4` and `DCTR/FlashRobo-27B-DFlash2` |
| `PEAR_DIR` | the PEAR checkout patched by `checkout_pear.sh` |
| `WORK_DIR` | the directory PEAR's `scripts/install.sh server` built (its `envs/server` runs the megakernel server) |
| `LOCAL_DIR` | a local-disk cache for JIT builds (default `/var/tmp/$USER/pear`) |
| `RUN` | a run directory for the megakernel server's logs |
| `GPU_INDEX` / `GPUS` | the two GPUs (default `0,1`) |
| `PORT`, `NAME` | server port and served model name |
| `PEAR_NSM` | CTAs per launch, default 144 (a B300 has 148 SMs) |
| `PEAR_TP2_CHECK` | 1 (default): per-launch cross-rank check of the host inputs |
| `BF16`, `CALIB`, `OUT`, `MO_DIR` | NVFP4 quantization: input checkpoint, calibration JSONL, output dir, ModelOpt checkout |
| `BENCH_DIR` | where `run_replay.sh` downloads the replay dataset |

### 1. Quantization

**NVFP4** (`quantization/nvfp4/`): the published `DCTR/FlashRobo-27B-NVFP4`, the only quantized checkpoint we release. It uses NVIDIA ModelOpt (commit
`4898c65`) with NVIDIA's recipe `nvfp4_w4a4_mlp_fp8_attn_local_hessian` for Qwen3.8-27B:

- NVFP4 (block 16, FP8 scales) for the MLP and `lm_head`, FP8 for the attention and GDN projections, BF16 for
  `in_proj_a` / `in_proj_b`;
- local-Hessian scales, calibrated layer by layer;
- the same 401 quantized layers as `nvidia/Qwen3.8-27B-NVFP4`.

Only the calibration set differs from NVIDIA's: 640 samples (5.3M tokens) of FlashRobo-27B's own trajectories on the
four benchmarks. 128 are whole trajectories of up to 64k tokens and 512 are 2k-token windows. Calibrating on 64k-token
samples needs the ModelOpt patch (four env-gated switches, see the patch header).

```bash
cd quantization/nvfp4
python build_calib.py long    --tokenizer $BF16 --out long.jsonl    libero=L.jsonl libero_pro=P.jsonl robodojo=D.jsonl robolab=R.jsonl
python build_calib.py windows --tokenizer $BF16 --out windows.jsonl libero=L.jsonl libero_pro=P.jsonl robodojo=D.jsonl robolab=R.jsonl
python build_calib.py mix --out calib_mix.jsonl long.jsonl windows.jsonl
BF16=... CALIB=calib_mix.jsonl OUT=FlashRobo-27B-NVFP4 MO_DIR=... bash quantize_nvfp4.sh
```

The input files hold one recorded trajectory per line (`{"text": ...}` in the chat markup). The trajectories behind
the published checkpoint are not part of this repository.

### 2. Baseline: SGLang + DFlash

```bash
pip install "sglang[all]==0.5.23"
MODEL=DCTR/FlashRobo-27B-NVFP4 DRAFT=DCTR/FlashRobo-27B-DFlash2 GPUS=0,1 TP=2 bash sglang/serve.sh
```

`--speculative-num-draft-tokens` must equal the drafter's block size (8).

### 3. TP2 megakernel

```bash
bash megakernel_tp2/checkout_pear.sh pear                     # PEAR b8dbee6 + patches 0001-0005
(cd pear && WORK_DIR=... bash scripts/install.sh server)      # PEAR's server environment (see PEAR's README)
PEAR_DIR=$PWD/pear WORK_DIR=... bash megakernel_tp2/build.sh  # on the B300 machine
PEAR_DIR=$PWD/pear WORK_DIR=... MODEL=... DRAFT=... RUN=... bash megakernel_tp2/serve.sh 2>&1 | tee serve.log
```

Without a GPU, `build.sh --compile-only` compiles the TP2 kernel with nvcc for `sm_103a` to check the sources.

Scope of the TP2 build: one request at a time, two B300s (SM103) with NVLink, the NVFP4 checkpoint, a BF16 KV cache.
TP1 (one GPU) is PEAR's original path.

### 4. Measure

```bash
PORT=30000 NAME=flashrobo OUT=runs/sglang_tp2 bash benchmarks/run_replay.sh       # against the SGLang server
PORT=8000  NAME=flashrobo OUT=runs/megakernel_tp2 bash benchmarks/run_replay.sh   # against the megakernel server
python benchmarks/e2e_tps.py runs/sglang_tp2 runs/megakernel_tp2
python benchmarks/ctx_table.py serve.log runs/megakernel_tp2/turns.jsonl runs/ctx_table
python benchmarks/sglang_step_profile.py --port 30000 --traces infer-bench/traces --out runs/sglang_profile
```

## Credits

- **PEAR** ([mit-han-lab/pear](https://github.com/mit-han-lab/pear), Apache-2.0) wrote the decode megakernel, its
  schedule builder, the in-kernel speculative sampler, the fused DFlash draft and the deploy server.
  `megakernel_tp2/patches` extend that code to tensor parallelism 2; see `megakernel_tp2/NOTICE`.
- **SGLang** ([sgl-project/sglang](https://github.com/sgl-project/sglang)) is the baseline serving engine.
- **DFlash / DFlash2** ([z-lab/dflash](https://github.com/z-lab/dflash), Inco AI) provide the drafter architecture
  and multi-token prediction.
- **NVIDIA Model Optimizer** ([NVIDIA/Model-Optimizer](https://github.com/NVIDIA/Model-Optimizer), Apache-2.0)
  provides the NVFP4 quantization recipe and tooling. `quantization/nvfp4/modelopt_4898c65_long_context.patch` is a
  local change to it.
- **vLLM** is the engine under PEAR's deploy server.
