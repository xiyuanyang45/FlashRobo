"""Does the (suite, task) split keep every earlier run's held-out set and still train on all 90 LIBERO-90 tasks?

The old split was `task_id in TRAIN_TASKS` / `in HELDOUT_TASKS`, which is only correct while every suite has ten
tasks.  common.is_heldout replaces it; this checks the replacement on synthetic names and, when --data-dir is
given, on a real four-suite shard dir (so the comparison is against what actually trained, not a hand-written list).
Also checks check_shards.check() on a synthetic shard.

CPU only (needs torch).  Usage: test_split.py [--data-dir <prep_backbone dir of the four standard suites>]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import common as C

SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="", help="optional: a real four-suite shard dir")
    args = ap.parse_args()
    fails = []

    def check(name, ok, detail=""):
        print(f"[{'ok ' if ok else 'FAIL'}] {name}{(': ' + detail) if detail else ''}", flush=True)
        if not ok:
            fails.append(name)

    # 1. suite parsing
    cases = {"gen-df2__libero_10_t7_r1": "libero_10", "gen-df2__libero_spatial_t0_r49": "libero_spatial",
             "gen-df2__libero_90_t89_r49": "libero_90", "bf16-df2__libero_object_t3_r12": "libero_object"}
    bad = {k: C.shard_suite(k) for k, v in cases.items() if C.shard_suite(k) != v}
    check("shard_suite parses every key", not bad, str(bad))

    # 2. on the four original suites the new split EQUALS the old one, for every task id
    mism = [(s, t) for s in SUITES for t in range(10)
            if C.is_heldout(f"gen-df2__{s}_t{t}_r0", t) != (t in C.HELDOUT_TASKS)]
    check("four original suites: new split == old split", not mism, str(mism[:5]))

    # 3. LIBERO-90: every one of its 90 tasks trains, none is dropped and none lands in held-out
    held = [t for t in range(90) if C.is_heldout(f"gen-df2__libero_90_t{t}_r0", t)]
    check("libero_90: all 90 tasks train", not held, f"held out: {held}")
    old_dropped = [t for t in range(90) if t not in C.TRAIN_TASKS and t not in C.HELDOUT_TASKS]
    check("libero_90: the OLD split would have dropped t10..t89", len(old_dropped) == 80,
          f"{len(old_dropped)} tasks")

    # 4. against a real four-suite training set: the split must not move a single shard
    d = Path(args.data_dir) if args.data_dir else None
    keys = sorted(p.stem for p in d.glob("*.pt")) if d is not None and d.is_dir() else []
    if d is None:
        print("[skip] real shard names (no --data-dir)", flush=True)
    elif not keys:
        check(f"real shard names from {d}", False, "no .pt files found")
    else:
        def task_of(k):
            return int(k.rsplit("_t", 1)[1].split("_r")[0])

        moved = [k for k in keys if C.is_heldout(k, task_of(k)) != (task_of(k) in C.HELDOUT_TASKS)]
        n_ho = sum(1 for k in keys if C.is_heldout(k, task_of(k)))
        check(f"{d.name} ({len(keys)} shards): no shard changes side", not moved, str(moved[:5]))
        check(f"{d.name}: held-out set is non-empty", n_ho > 0, f"{n_ho} held out, {len(keys) - n_ho} train")
        suites = sorted({C.shard_suite(k) for k in keys})
        check(f"{d.name}: suites as expected", suites == sorted(SUITES), str(suites))

    # 5. group_starts must equal the training loop's own `good` construction, span by span
    import random
    rnd = random.Random(0)
    n_slots, group = 7, 64
    worst = None
    for _ in range(2000):
        spans = []
        p = rnd.randrange(0, 50)
        for _ in range(rnd.randrange(1, 6)):
            s_ = p + rnd.randrange(0, 200)
            spans.append((s_, s_ + rnd.randrange(0, 400)))
            p = spans[-1][1]
        good = [(s_, e_ - 1 - n_slots - (group - 1)) for s_, e_ in spans]   # train_backbone.py's lines
        want = sum(hi - s_ + 1 for s_, hi in good if hi >= s_)
        got = C.group_starts(spans, n_slots, group)
        if got != want:
            worst = (spans, want, got)
            break
    check("group_starts == the training loop's `good` count (2000 random span sets)", worst is None, str(worst))
    check("group_starts is 0 for a span shorter than one group",
          C.group_starts([(0, 10)], n_slots, group) == 0)
    check("group_starts counts a long span exactly",
          C.group_starts([(0, 1000)], n_slots, group) == 1000 - 1 - n_slots - (group - 1) + 1)

    # 6. the three --ep-sample modes on the real measured sizes (check_shards.py over the B7 data):
    #    four suites 1990 shards / 72 286 146 starts, of which 1393 train; LIBERO-90 59 134 starts/episode.
    import torch
    old_n, old_starts_total = 1393, 72286146.0 * 1393 / 1990
    new_n, new_per = 4500, 59134.0
    w = torch.tensor([old_starts_total / old_n] * old_n + [new_per] * new_n)
    prim = torch.tensor([True] * old_n + [False] * new_n)
    share = {"uniform": old_n / (old_n + new_n),
             "starts": float(w[prim].sum() / w.sum())}
    wb = w.clone()
    for side in (prim, ~prim):
        wb[side] = wb[side] / (2 * float(wb[side].sum()))
    share["balanced"] = float(wb[prim].sum() / wb.sum())
    for mode, want in (("uniform", 0.236), ("starts", 0.164), ("balanced", 0.5)):
        check(f"--ep-sample {mode}: deployment-suite share", abs(share[mode] - want) < 0.005,
              f"{100 * share[mode]:.1f}% (want {100 * want:.1f}%)")
    check("balanced: weights still sum to 1 within rounding", abs(float(wb.sum()) - 1.0) < 1e-5,
          f"{float(wb.sum()):.6f}")
    def balanced_share(n_old, per_old, n_new, per_new):
        v = torch.tensor([per_old] * n_old + [per_new] * n_new)
        p = torch.tensor([True] * n_old + [False] * n_new)
        for side in (p, ~p):
            v[side] = v[side] / (2 * float(v[side].sum()))
        return float(v[p].sum() / v.sum())

    big = balanced_share(old_n, old_starts_total / old_n, 3 * new_n, new_per)
    check("balanced: tripling the new suite does not move the deployment share",
          abs(big - 0.5) < 1e-5, f"{100 * big:.3f}%")

    # 7. check_shards.check() accepts a well-formed shard and rejects a torn / inconsistent one
    import tempfile
    import check_shards as CS
    with tempfile.TemporaryDirectory() as td:
        n, M, K = 300, 120, 8
        prow = torch.full((n,), -1, dtype=torch.int32)
        prow[100:220] = torch.arange(M, dtype=torch.int32)
        rec = {"key": "gen-df2__libero_10_t0_r0", "mode": "gen-df2", "tag": "libero_10_t0_r0", "task_id": 0,
               "n_tokens": n, "spans": [(100, 220)], "ids": torch.zeros(n, dtype=torch.int32),
               "T": torch.zeros(n, 4, dtype=torch.bfloat16), "prow": prow,
               "p_ids": torch.zeros(M, K, dtype=torch.int32), "p_val": torch.zeros(M, K, dtype=torch.float16)}
        good = Path(td) / "gen-df2__libero_10_t0_r0.pt"
        torch.save(rec, good)
        r = CS.check(str(good))
        check("check_shards: well-formed shard passes", r["ok"], r["why"])
        check("check_shards: group starts counted", r["starts"] == C.group_starts([(100, 220)], 7, 64), str(r["starts"]))
        bad = Path(td) / "gen-df2__libero_10_t1_r0.pt"        # file name != key: a renamed foreign .tmp
        torch.save(rec, bad)
        r = CS.check(str(bad))
        check("check_shards: key/file-name mismatch is caught", not r["ok"] and "key" in r["why"], r["why"])
        torn = Path(td) / "gen-df2__libero_10_t2_r0.pt"
        torn.write_bytes(good.read_bytes()[:1000])
        r = CS.check(str(torn))
        check("check_shards: truncated file is caught", not r["ok"] and r["why"].startswith("load"), r["why"])

    print(("ALL_OK" if not fails else "FAILED: " + ", ".join(fails)), flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
