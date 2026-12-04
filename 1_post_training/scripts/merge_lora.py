"""Merges an exported LoRA checkpoint (export_lora.py) into the base model: a model directory vLLM loads as it is.

For every adapted linear layer: W' = bf16( fp32(W) + (alpha / r) * B @ A ), the sum in fp32 and one cast to bf16 -
the cast of the training run's weight sync to its replicas (flashrobo_rl/trainer/lora_compat.py): lora_dither.to_bf16,
dithered by the weight's name and the elements' indices, so the merged weights are the replicas' weights (but for
the few elements whose fp32 sum differs in its last bits between this CPU and the trainer's GPU). --nearest rounds
to nearest instead (verl's own sync: most of a small update is lost). Every other tensor and file is copied
unchanged. CPU only; needs the model's size in memory twice for its largest shard.

    merge_lora.py <base model dir> <adapter.safetensors> <out dir> [--nearest]

It imports flashrobo_rl/trainer/lora_dither.py, the module the training run casts with. Needs torch and safetensors.
"""
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "flashrobo_rl" / "trainer"))
import lora_dither  # noqa: E402  (the training run's own cast)


def main() -> None:
    base, adapter_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    nearest = "--nearest" in sys.argv[4:]
    out.mkdir(parents=True, exist_ok=True)
    with safe_open(str(adapter_path), framework="pt") as handle:
        meta = handle.metadata()
    scale = int(meta["lora_alpha"]) / int(meta["r"])
    adapter = load_file(str(adapter_path))
    modules = sorted({name.rsplit(".lora_", 1)[0] for name in adapter})
    print(f"adapter: {len(modules)} layers, r {meta['r']}, alpha {meta['lora_alpha']} (scale {scale}), step {meta.get('step')}")
    index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    missing = [module for module in modules if f"{module}.weight" not in index]
    if missing:
        raise SystemExit(f"{len(missing)} adapted layers are not in the base model, e.g. {missing[:3]}")
    by_file: dict[str, list[str]] = {}
    for module in modules:
        by_file.setdefault(index[f"{module}.weight"], []).append(module)
    merged = changed = elements = 0
    largest = 0.0
    for file in sorted(set(index.values())):
        started = time.time()
        tensors = load_file(str(base / file))
        with safe_open(str(base / file), framework="pt") as handle:
            file_meta = handle.metadata() or {"format": "pt"}
        for module in by_file.get(file, []):
            key = f"{module}.weight"
            weight = tensors[key]
            delta = scale * (adapter[f"{module}.lora_B"].float() @ adapter[f"{module}.lora_A"].float())
            if delta.shape != weight.shape:
                raise SystemExit(f"{key}: the adapter's product is {tuple(delta.shape)}, the weight {tuple(weight.shape)}")
            if weight.dtype != torch.bfloat16:
                raise SystemExit(f"{key}: stored as {weight.dtype}, not bf16")
            total = weight.float() + delta
            new = total.to(torch.bfloat16) if nearest else lora_dither.to_bf16(total, key)
            changed += int((new != weight).sum())
            elements += weight.numel()
            largest = max(largest, float(delta.abs().max()))
            tensors[key] = new
            merged += 1
        save_file(tensors, str(out / file), metadata=file_meta)
        print(f"{file}: {len(tensors)} tensors, {len(by_file.get(file, []))} merged, {time.time() - started:.0f} s", flush=True)
        del tensors
    if merged != len(modules):
        raise SystemExit(f"merged {merged} of {len(modules)} layers")
    for path in base.iterdir():
        if path.is_file() and not path.name.endswith(".safetensors"):
            shutil.copy2(path, out / path.name)
    summary = {"layers": merged, "elements": elements, "elements_changed_after_rounding": changed,
               "share_changed": round(changed / max(1, elements), 5), "largest_delta": largest,
               "cast": "nearest" if nearest else "dithered", "adapter": str(adapter_path), "meta": meta}
    (out / "MERGED_OK").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
