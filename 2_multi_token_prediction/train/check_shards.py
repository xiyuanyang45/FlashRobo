"""Is every prep_backbone shard in a data dir complete and self-consistent?

Written after an incident: prep workers that started while the episode root was still being
written globbed different episode lists, so `eps[rank::world]` stopped partitioning and two workers
could take the same episode.  Both then wrote the SAME "<key>.pt.tmp", so one could rename the
other's half-written file into place -- and a torn .pt is skipped as "exists" until training fails
to load it.  This loads every shard and checks the fields the training step actually indexes.

--delete-bad removes the shards that fail, so a re-run of the prep step regenerates exactly those.
CPU only.  Usage: check_shards.py --data DIR [--delete-bad] [--workers 16]
"""
from __future__ import annotations

import argparse
import json
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

import common as C

REQUIRED = ("key", "mode", "tag", "task_id", "n_tokens", "spans", "ids", "T", "prow", "p_ids", "p_val")


def check(path_str: str) -> dict:
    p = Path(path_str)
    out = {"path": p.name, "ok": False, "why": "", "n_tokens": 0, "starts": 0}
    try:
        r = torch.load(p, map_location="cpu", weights_only=False)
    except Exception as exc:
        out["why"] = f"load: {type(exc).__name__}: {str(exc)[:160]}"
        return out
    try:
        miss = [k for k in REQUIRED if k not in r]
        if miss:
            out["why"] = f"missing fields {miss}"
            return out
        if r["key"] != p.stem:
            out["why"] = f"key {r['key']!r} != file name {p.stem!r}"   # a renamed foreign .tmp
            return out
        n = int(r["n_tokens"])
        if int(r["ids"].numel()) != n:
            out["why"] = f"ids {int(r['ids'].numel())} != n_tokens {n}"
            return out
        if int(r["prow"].numel()) != n:
            out["why"] = f"prow {int(r['prow'].numel())} != n_tokens {n}"
            return out
        if int(r["T"].shape[0]) != n:
            out["why"] = f"T rows {int(r['T'].shape[0])} != n_tokens {n}"
            return out
        if int(r["p_ids"].shape[0]) != int(r["p_val"].shape[0]):
            out["why"] = f"p_ids {tuple(r['p_ids'].shape)} vs p_val {tuple(r['p_val'].shape)}"
            return out
        pr = r["prow"]
        used = pr[pr >= 0]
        if used.numel() and int(used.max()) >= int(r["p_ids"].shape[0]):
            out["why"] = f"prow max {int(used.max())} >= p_ids rows {int(r['p_ids'].shape[0])}"
            return out
        spans = r["spans"]
        if not spans or any(not (0 <= s < e <= n) for s, e in spans):
            out["why"] = f"spans out of range (n={n}): {spans[:3]}"
            return out
        out["n_tokens"] = n
        out["starts"] = C.group_starts(spans, 7, 64)
        out["ok"] = True
    except Exception:
        out["why"] = "check: " + traceback.format_exc().splitlines()[-1][:160]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--delete-bad", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    d = Path(args.data)
    paths = sorted(str(p) for p in d.glob("*.pt"))
    tmps = sorted(d.glob("*.tmp"))
    print(f"CHECK_START data={d} shards={len(paths)} leftover_tmp={len(tmps)}", flush=True)

    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(check, paths, chunksize=4), 1):
            rows.append(r)
            if not r["ok"]:
                print(f"  BAD {r['path']}: {r['why']}", flush=True)
            if i % 200 == 0:
                print(f"  ... {i}/{len(paths)}", flush=True)

    bad = [r for r in rows if not r["ok"]]
    good = [r for r in rows if r["ok"]]
    tot_tok = sum(r["n_tokens"] for r in good)
    tot_starts = sum(r["starts"] for r in good)
    (d / "check_shards.json").write_text(json.dumps(
        {"shards": len(rows), "ok": len(good), "bad": len(bad), "tokens": tot_tok,
         "group_starts": tot_starts, "bad_list": [(r["path"], r["why"]) for r in bad]}, indent=1))
    if args.delete_bad:
        for r in bad:
            (d / r["path"]).unlink(missing_ok=True)
        for t in tmps:
            t.unlink(missing_ok=True)
        print(f"  deleted {len(bad)} bad shards and {len(tmps)} leftover .tmp", flush=True)
    print(f"CHECK_DONE shards={len(rows)} ok={len(good)} bad={len(bad)} "
          f"tokens={tot_tok} group_starts={tot_starts}", flush=True)


if __name__ == "__main__":
    main()
