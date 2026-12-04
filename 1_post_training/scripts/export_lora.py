"""Turns a LoRA-only checkpoint of a PEAR / verl training run (scripts/train.sh) into one portable file.

verl's FSDP2 engine saves, per trainer rank, that rank's shard of every LoRA tensor
(<ckpt>/actor/model_world_size_<W>_rank_<r>.pt: a parameter is split along its first dimension over the ranks, in
rank order). This joins the shards, checks the result against the adapter's shape rules and writes a safetensors
file with one "<module>.lora_A" and "<module>.lora_B" per adapted linear layer, <module> being the layer's name in
the model's own state dict (model.language_model.layers.0.linear_attn.in_proj_qkv, ...). CPU only.

    export_lora.py <ckpt>/actor <out.safetensors>
"""
import glob
import json
import re
import sys
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import save_file

KEY = re.compile(r"^(?:base_model\.model\.)?(?P<module>.+)\.lora_(?P<side>[AB])\.(?P<adapter>[^.]+)\.weight$")


def local_tensor(value) -> torch.Tensor:
    """A rank's shard: a plain tensor, or the local part of a distributed tensor."""
    if isinstance(value, torch.Tensor) and type(value).__name__ != "DTensor":
        return value.detach().cpu()
    if hasattr(value, "to_local"):
        return value.to_local().detach().cpu()
    return value._local_tensor.detach().cpu()


def main() -> None:
    actor, out = Path(sys.argv[1]), Path(sys.argv[2])
    meta = json.loads((actor / "lora_train_meta.json").read_text())
    rank, alpha = int(meta["r"]), int(meta["lora_alpha"])
    files = sorted(glob.glob(str(actor / "model_world_size_*_rank_*.pt")),
                   key=lambda path: int(re.search(r"_rank_(\d+)\.pt$", path).group(1)))
    world = int(re.search(r"world_size_(\d+)_", files[0]).group(1))
    if len(files) != world:
        raise SystemExit(f"{len(files)} shard files for a world of {world}")
    shards: dict[str, list[torch.Tensor]] = {}
    for path in files:
        state = torch.load(path, map_location="cpu", weights_only=False)
        for key, value in state.items():
            shards.setdefault(key, []).append(local_tensor(value))
        print(f"{Path(path).name}: {len(state)} tensors, first value {type(next(iter(state.values()))).__name__}")
    tensors: dict[str, torch.Tensor] = {}
    kinds: Counter = Counter()
    for key, parts in shards.items():
        match = KEY.match(key)
        if match is None or len(parts) != world:
            raise SystemExit(f"unexpected entry {key} ({len(parts)} shards)")
        full = torch.cat([part for part in parts if part.numel()], dim=0).to(torch.float32).contiguous()
        if match["side"] == "A" and full.shape[0] != rank or match["side"] == "B" and full.shape[1] != rank:
            raise SystemExit(f"{key}: shape {tuple(full.shape)} does not fit rank {rank}")
        tensors[f"{match['module']}.lora_{match['side']}"] = full
        kinds[match["module"].rsplit(".", 1)[-1] + "." + match["side"]] += 1
    modules = sorted({name.rsplit(".lora_", 1)[0] for name in tensors})
    for module in modules:
        a, b = tensors.get(f"{module}.lora_A"), tensors.get(f"{module}.lora_B")
        if a is None or b is None:
            raise SystemExit(f"{module}: one side of the pair is missing")
    zero_b = sum(1 for module in modules if not tensors[f"{module}.lora_B"].any())
    step = re.search(r"global_step_(\d+)", str(actor))
    save_file(tensors, str(out), metadata={
        "r": str(rank), "lora_alpha": str(alpha), "modules": str(len(modules)),
        "step": step.group(1) if step else "", "source": str(actor)})
    print(f"{len(modules)} adapted layers (r {rank}, alpha {alpha}), {sum(t.numel() for t in tensors.values()) / 1e6:.1f}M "
          f"parameters; lora_B still all zero in {zero_b}; per kind: {dict(sorted(kinds.items()))}")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
