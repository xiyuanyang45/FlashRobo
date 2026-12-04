#!/usr/bin/env bash
# FlashRobo-27B (BF16) -> FlashRobo-27B-NVFP4 with NVIDIA Model Optimizer (ModelOpt), NVIDIA's own recipe for
# Qwen3.8-27B: nvfp4_w4a4_mlp_fp8_attn_local_hessian.yaml = MLP + lm_head NVFP4 W4A4 (block 16, FP8 scales), attention
# and GDN projections FP8 W8A8, in_proj_a / in_proj_b BF16, local-Hessian scales, layer by layer. The quantized layer
# set is the one of nvidia/Qwen3.8-27B-NVFP4 (401 layers). The only change from NVIDIA's recipe is the calibration set
# (build_calib.py: 640 samples of the policy's own trajectories, up to 64k tokens, 5.3M tokens).
#
#   BF16=<FlashRobo-27B dir> CALIB=<calib_mix.jsonl> OUT=<new dir> MO_DIR=<ModelOpt checkout> bash quantize_nvfp4.sh
#
# ModelOpt setup (once): git clone https://github.com/NVIDIA/Model-Optimizer "$MO_DIR"; cd "$MO_DIR";
#   git checkout 4898c655cdf15adc6e2372b27209bebfe7be8a2c; git apply <this dir>/modelopt_4898c65_long_context.patch;
#   pip install -e . (the published run: torch 2.14.1+cu130, transformers 5.19.0, accelerate 1.16.0) plus
#   flash-linear-attention 0.6.0 (fla, for the GDN chunk kernel).
# The patch adds four env-gated switches, all needed for 64k-token samples (upstream behavior when unset):
#   MO_NO_GLOBAL_PAD=1         tokenize each sample on its own; upstream pads every sample to the longest of the set
#   MO_CPU_CAPTURE=1           keep the captured layer inputs in pinned host memory (64k inputs do not fit one GPU)
#   MO_LMHEAD_CHUNK=4096       feed lm_head in chunks (one 64k sample is a [64k x 248k] logits tensor, 32 GB)
#   MO_OUTSIDE_MAX_BATCHES=320 calibrate the quantizers outside the decoder layers (lm_head) on the first 320 samples
# The published checkpoint took about 2 hours on two H100 80 GB GPUs (GPUS=0,1).
set -euo pipefail

BF16=${BF16:?the BF16 checkpoint dir}
CALIB=${CALIB:?the calibration JSONL (build_calib.py mix)}
OUT=${OUT:?a new output dir}
MO_DIR=${MO_DIR:?the patched ModelOpt checkout}
PYTHON=${PYTHON:-python}
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1}
export TOKENIZERS_PARALLELISM=false MO_NO_GLOBAL_PAD=1 MO_CPU_CAPTURE=1 MO_LMHEAD_CHUNK=4096 MO_OUTSIDE_MAX_BATCHES=320

cd "$MO_DIR"
"$PYTHON" examples/hf_ptq/hf_ptq.py \
  --pyt_ckpt_path "$BF16" \
  --recipe modelopt_recipes/models/Qwen/Qwen3.8-27B/ptq/nvfp4_w4a4_mlp_fp8_attn_local_hessian.yaml \
  --dataset "$CALIB" --calib_size "$(wc -l < "$CALIB")" --calib_seq 65536 --batch_size 1 --attn_implementation sdpa \
  --export_path "$OUT"
[ -f "$OUT/hf_quant_config.json" ] || { echo "no export in $OUT" >&2; exit 1; }
echo "NVFP4 checkpoint in $OUT"
