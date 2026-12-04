"""Acceptance length of one drafter, measured on closed-loop rollouts (libero_driver.py run dirs).

AL is the server's own definition, completion tokens / verification steps (spec_verify_ct), per model
turn (= one decision round).  Reported:
  * token-weighted AL over all rounds, sum(completion_tokens) / sum(spec_verify_ct), with a 95 % cluster
    bootstrap CI over episodes (rounds of one episode share a trajectory);
  * the same per context bin (the round's prompt length): AL falls as the context grows;
  * per run dir, when several are given (e.g. one LIBERO and one LIBERO-Pro run).
AL ~ 1 means multi-token prediction was not active (e.g. --speculative-* flags missing), not a bad drafter.

Usage: summarize_al.py <run dir> [<run dir> ...] [--out report.md] [--json out.json]
Standard library only; no GPU.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_pair import BINS, bootstrap_al, load_turns, weighted_al


def summarize(turns):
    lo, hi = bootstrap_al(turns)
    row = {"episodes": len({t["ep"] for t in turns}), "rounds": len(turns),
           "completion_tokens": sum(t["ct"] for t in turns), "verify_steps": sum(t["vc"] for t in turns),
           "al": weighted_al(turns), "al_ci95": [lo, hi] if lo else None, "by_context": []}
    for b_lo, b_hi, lab in BINS:
        sub = [t for t in turns if b_lo <= t["ctx"] < b_hi]
        row["by_context"].append({"context": lab, "rounds": len(sub), "al": weighted_al(sub) if sub else None})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="libero_driver.py --out dirs")
    ap.add_argument("--out", default="", help="write the markdown report here")
    ap.add_argument("--json", default="", help="write the numbers here")
    args = ap.parse_args()

    per_run = {r: load_turns(r) for r in args.runs}
    pooled = [t for ts in per_run.values() for t in ts]
    if not pooled:
        raise SystemExit("no rounds with spec_verify_ct found: was the server started with a drafter and "
                         "the driver run against it?")
    res = {"pooled": summarize(pooled), "runs": {r: summarize(ts) for r, ts in per_run.items() if ts}}

    def fmt(x, d=3):
        return "—" if x is None else f"{x:.{d}f}"

    md = ["# Acceptance length (tokens per verification step)", "",
          "| run | episodes | rounds | tokens | AL (token-weighted) | 95% CI | " + " | ".join(b[2] for b in BINS) + " |",
          "|---|---|---|---|---|---|" + "---|" * len(BINS)]
    rows = list(res["runs"].items()) + ([("pooled", res["pooled"])] if len(res["runs"]) > 1 else [])
    for name, r in rows:
        ci = f"[{fmt(r['al_ci95'][0])}, {fmt(r['al_ci95'][1])}]" if r["al_ci95"] else "—"
        bins = " | ".join(f"{fmt(c['al'])} (n={c['rounds']})" for c in r["by_context"])
        md.append(f"| {name} | {r['episodes']} | {r['rounds']} | {r['completion_tokens']:,} | {fmt(r['al'])} | {ci} | {bins} |")
    text = "\n".join(md) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
