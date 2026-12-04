"""fp32 -> bf16 for merged LoRA weights, without the dead zone of rounding to nearest.

The replicas hold bf16 weights. A merged weight W + dW starts exactly on the bf16 grid (the base model's weights are
bf16) and the LoRA update dW of the first steps is a small fraction of a grid step (measured at step 1 of
our first length-reward run: mean |dW| 4.8e-6 against a grid step of ~6e-5): rounded to nearest, 91% of the elements do not move and
about 18% of the update reaches the replicas, so the rollout policy lags the trainer's by several steps.

Here every element goes to one of its two bf16 neighbours: the one further from zero iff its position between them
(0..1) exceeds the element's own fixed threshold, a hash of the weight's name and the element's index. Over the
elements the cast is unbiased (a fraction p of those at position p round up), a single element changes once as its
update grows (no flicker from step to step), an element already on the grid stays (so the cast is exact for
weights without an adapter), and the result depends on nothing but the values and the name: the same on any device,
so an evaluation that merges an adapter into the base weights gets the weights the replicas had.
"""
from __future__ import annotations

import zlib

import torch

CHUNK = 1 << 24  # elements hashed at a time (the indices are int64: ~0.5 GB of temporaries)


def seed_of(name: str) -> int:
    return zlib.crc32(name.encode())


def thresholds(start: int, count: int, seed: int, device) -> torch.Tensor:
    """Elements start..start+count-1's thresholds in [0, 65535]: murmur3's 32-bit finalizer of index + seed."""
    h = (torch.arange(start, start + count, device=device, dtype=torch.int64) + seed) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    h = h ^ (h >> 16)

    return (h & 0xFFFF).to(torch.int32)


def to_bf16(x: torch.Tensor, name: str) -> torch.Tensor:
    """The fp32 tensor in bf16, dithered as the module's text says."""
    if x.dtype != torch.float32:
        raise TypeError(f"{name}: {x.dtype}, not float32")
    bits = x.contiguous().view(torch.int32).reshape(-1)
    out = torch.empty_like(bits)
    seed = seed_of(name)
    for start in range(0, bits.numel(), CHUNK):
        chunk = bits[start : start + CHUNK]
        # bf16 is the upper 16 bits of fp32: the lower 16 are the position between the two bf16 neighbours, and
        # adding one unit of bit 16 is the neighbour further from zero (the carry runs into the exponent)
        low = chunk & 0xFFFF
        up = low > thresholds(start, chunk.numel(), seed, x.device)
        out[start : start + CHUNK] = (chunk - low) + (up.to(torch.int32) << 16)

    return out.view(torch.float32).reshape(x.shape).to(torch.bfloat16)


def report(x: torch.Tensor, dithered: torch.Tensor) -> dict:
    """What the dithered cast did to one tensor, next to rounding to nearest (a diagnostic)."""
    nearest = x.to(torch.bfloat16)
    scale = float(x.abs().mean())
    low = x.contiguous().view(torch.int32) & 0xFFFF

    return {
        "elements": x.numel(),
        "off_grid": round(float((low != 0).float().mean()), 5),
        "differs_from_nearest": round(float((dithered != nearest).float().mean()), 5),
        # the mean signed error of each cast, relative to the mean magnitude of the weights
        "error_dithered": float((dithered.float() - x).mean()) / scale,
        "error_nearest": float((nearest.float() - x).mean()) / scale,
    }
