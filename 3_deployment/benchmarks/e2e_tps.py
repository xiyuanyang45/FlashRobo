"""e2e_tps.py <replay dir> [<replay dir> ...]: end-to-end single-request speed per benchmark from replay runs
(run_replay.sh): Figure 8 of the page.
    end-to-end tok/s = sum of generated tokens / sum of turn times      (turn time = request sent -> last token,
                                                                          so prefill and time to first token count)
With two or more runs it also compares them on the turns they share (same benchmark, episode, turn)."""
import json, sys
from pathlib import Path

DATASETS = ["libero", "libero_pro", "robodojo", "robolab"]
runs = {}
for d in sys.argv[1:]:
    rows = [json.loads(line) for line in open(Path(d) / "turns.jsonl")]
    runs[d] = {(r["dataset"], r["episode"], r["turn"]): r for r in rows if r.get("completion_tokens") and r.get("turn_s")}


def e2e(rows):
    return sum(r["completion_tokens"] for r in rows) / sum(r["turn_s"] for r in rows)


print("| run | benchmark | episodes | turns | generated tokens | end-to-end tok/s |")
print("|---|---|---|---|---|---|")
for name, rr in runs.items():
    for ds in DATASETS:
        rows = [r for k, r in rr.items() if k[0] == ds]
        if rows:
            eps = len({k[1] for k in rr if k[0] == ds})
            print(f"| {name} | {ds} | {eps} | {len(rows)} | {sum(r['completion_tokens'] for r in rows)} | {e2e(rows):.0f} |")

if len(runs) > 1:
    shared = set.intersection(*[set(rr) for rr in runs.values()])
    print(f"\nshared turns: {len(shared)}")
    for ds in DATASETS:
        keys = [k for k in shared if k[0] == ds]
        if keys:
            print(f"  {ds:11s} " + "  ".join(f"{name}: {e2e([rr[k] for k in keys]):.0f}" for name, rr in runs.items()))
