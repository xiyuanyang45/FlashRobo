"""Write a servable DFlash2 drafter dir: DRAFT_INIT's files with its tensors replaced by trained ones.

SGLang loads the result unchanged (--speculative-draft-model-path <out>).  `--weights` is either the full
drafter state dict that train_backbone.py writes (draft_best.safetensors, or ckpt/stepN/draft.safetensors)
or any subset of it.  Every tensor is matched by name and shape against DRAFT_INIT's model.safetensors;
the trainer's state dict carries a ".weight" suffix on the two selector codebooks that the servable
checkpoint stores without, which is mapped here.  Tensors not in --weights are copied as they are.

Usage: DRAFT_INIT=<drafter the run started from> export_draft.py --weights <file> --out <new dir> [--full]
       --full: require --weights to cover every tensor of the checkpoint (the backbone-run case).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="trained state dict (.safetensors) from train_backbone.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--full", action="store_true", help="every checkpoint tensor must be replaced")
    args = ap.parse_args()
    src_dir = C.draft_dir()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    out.mkdir(parents=True)
    for f in src_dir.iterdir():
        if f.is_dir():
            shutil.copytree(f, out / f.name)
        elif not f.name.endswith(".safetensors"):
            shutil.copy2(f, out / f.name)
    new = load_file(args.weights)
    src = src_dir / "model.safetensors"
    sd, meta = {}, None
    with safe_open(str(src), framework="pt") as f:
        meta = f.metadata()
        for k in f.keys():
            sd[k] = f.get_tensor(k)
    replaced = []
    for k, v in new.items():
        name = k if k in sd else (k + ".weight" if k + ".weight" in sd else k[: -len(".weight")])
        assert name in sd, f"{k} not in checkpoint"
        assert sd[name].shape == v.shape, (name, sd[name].shape, v.shape)
        delta = (sd[name].float() - v.float()).norm() / sd[name].float().norm().clamp_min(1e-12)
        sd[name] = v.to(sd[name].dtype).contiguous()
        replaced.append(f"{name} {tuple(v.shape)} rel change {delta:.4f}")
    if args.full and len(replaced) != len(sd):
        raise SystemExit(f"--full: {len(sd) - len(replaced)} of {len(sd)} checkpoint tensors not in --weights")
    save_file(sd, str(out / "model.safetensors"), metadata=meta)
    (out / "EXPORT.txt").write_text(f"weights from {Path(args.weights).name}, base {src_dir.name}\n"
                                    + "\n".join(replaced) + "\n")
    print(f"exported {out}: {len(replaced)} of {len(sd)} tensors replaced")


if __name__ == "__main__":
    main()
