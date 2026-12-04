"""Compare two closed-loop LIBERO runs of the same target with different drafts.

Why not just divide total tokens by total verify steps: at T=1 the two runs diverge from the first
turn, so their episodes differ in length by up to 10x, and AL falls with context (~3.7 at <16K to
~3.1 at >64K).  The token-weighted aggregate is then dominated by whichever run happened to ramble.

So the unit of observation here is the TURN, with the turn's own prompt length as the covariate:
  * per context bin: mean AL and mean decode tok/s, with turn counts and standard errors
  * aggregate: token-weighted AL with a bootstrap CI over turns (clustered by episode)
  * a log-context regression of AL on the draft indicator, which uses all turns at once

Usage: analyze_pair.py --a <run dir>[,<run dir>...] --b <run dir>[,...] [--name-a ..] [--name-b ..] [--out report.md]
A run dir is a libero_driver.py --out dir (it holds episodes/<tag>/{episode.json,turns.jsonl}); several
comma-separated dirs are pooled.  Relative paths resolve against --root (default: the current directory).
Standard library only; no GPU.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

BINS = [(0, 16384, "<16K"), (16384, 32768, "16-32K"), (32768, 65536, "32-64K"), (65536, 1 << 30, ">=64K")]


def load_turns(rels: str, root: Path = Path(".")):
    """One record per model turn that reported multi-token-prediction counters (spec_verify_ct).

    `rels` is a comma-separated list of run dirs, pooled (episodes are keyed by dir + tag, so the
    same task/trial run in two dirs stays two clusters).
    """
    out = []
    # driven off episode.json, so an episode still in flight (turns.jsonl but no summary) is skipped
    for rel in rels.split(","):
      for summary in sorted((root / rel.strip() / "episodes").glob("*/episode.json")):
          env = json.loads(summary.read_text())["env"]
          task, trial = env.get("task_id"), env.get("trial_id")
          ep = summary.parent / "turns.jsonl"
          if not ep.exists():
              continue
          for line in ep.read_text().splitlines():
              if not line.strip():
                  continue
              r = json.loads(line)
              ct, vc = r.get("completion_tokens"), r.get("spec_verify_ct")
              if not ct or not vc:
                  continue
              out.append({"ep": f"{rel.strip()}/{summary.parent.name}", "task": task, "trial": trial,
                          "turn": r["turn"], "ct": ct, "vc": vc, "al": ct / vc,
                          "ctx": r.get("prompt_tokens") or 0,
                          "dec": r.get("decode_throughput"), "gen_s": r.get("gen_seconds")})
    return out


def mean_se(xs):
    n = len(xs)
    if n == 0:
        return None, None, 0
    m = sum(xs) / n
    if n < 2:
        return m, None, n
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var / n), n


def weighted_al(turns):
    ct = sum(t["ct"] for t in turns)
    vc = sum(t["vc"] for t in turns)
    return ct / vc if vc else None


def bootstrap_al(turns, n_boot=2000, seed=0):
    """Cluster bootstrap over episodes (turns inside an episode are correlated)."""
    by_ep = {}
    for t in turns:
        by_ep.setdefault(t["ep"], []).append(t)
    eps = list(by_ep.values())
    if len(eps) < 2:
        return None, None
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        sample = [eps[rng.randrange(len(eps))] for _ in range(len(eps))]
        flat = [t for e in sample for t in e]
        v = weighted_al(flat)
        if v:
            vals.append(v)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]


def ols_al_on_draft(a, b, key="al"):
    """`key` ~ 1 + log10(ctx) + is_b. Returns (coef, se_iid, se_cluster, n, n_clusters).

    Turns inside one episode are strongly correlated (same trajectory, same context regime), so the
    iid standard error is optimistic; the cluster-robust one (CR1, clustered by episode) is the
    number to read.
    """
    rows = [(math.log10(max(t["ctx"], 1)), 0.0, t[key], "a:" + t["ep"]) for t in a if t.get(key)] + \
           [(math.log10(max(t["ctx"], 1)), 1.0, t[key], "b:" + t["ep"]) for t in b if t.get(key)]
    n = len(rows)
    if n < 10:
        return None, None, None, n, 0
    X = [[1.0, r[0], r[1]] for r in rows]
    y = [r[2] for r in rows]
    grp = [r[3] for r in rows]
    k = 3
    XtX = [[sum(X[i][p] * X[i][q] for i in range(n)) for q in range(k)] for p in range(k)]
    Xty = [sum(X[i][p] * y[i] for i in range(n)) for p in range(k)]
    # Gauss-Jordan on the augmented matrix, tracking the inverse for the standard error
    A = [row[:] + [1.0 if i == j else 0.0 for j in range(k)] + [Xty[i]] for i, row in enumerate(XtX)]
    for col in range(k):
        piv = max(range(col, k), key=lambda r: abs(A[r][col]))
        if abs(A[piv][col]) < 1e-12:
            return None, None, None, n, 0
        A[col], A[piv] = A[piv], A[col]
        d = A[col][col]
        A[col] = [v / d for v in A[col]]
        for r in range(k):
            if r != col and A[r][col]:
                f = A[r][col]
                A[r] = [v - f * w for v, w in zip(A[r], A[col])]
    beta = [A[i][2 * k] for i in range(k)]
    inv = [[A[i][k + j] for j in range(k)] for i in range(k)]
    resid = [y[i] - sum(beta[p] * X[i][p] for p in range(k)) for i in range(n)]
    s2 = sum(r * r for r in resid) / (n - k)
    se_iid = math.sqrt(s2 * inv[2][2])
    # CR1: V = inv * (sum_g Xg' ug ug' Xg) * inv, with the usual small-sample factor
    sums = {}
    for i in range(n):
        v = sums.setdefault(grp[i], [0.0] * k)
        for pq in range(k):
            v[pq] += X[i][pq] * resid[i]
    meat = [[0.0] * k for _ in range(k)]
    for v in sums.values():
        for pp in range(k):
            for qq in range(k):
                meat[pp][qq] += v[pp] * v[qq]
    G = len(sums)
    mid = [[sum(inv[pp][r] * meat[r][qq] for r in range(k)) for qq in range(k)] for pp in range(k)]
    V = [[sum(mid[pp][r] * inv[r][qq] for r in range(k)) for qq in range(k)] for pp in range(k)]
    fac = (G / max(1, G - 1)) * ((n - 1) / (n - k)) if G > 1 else 1.0
    se_cl = math.sqrt(max(V[2][2] * fac, 0.0)) if G > 1 else None
    return beta[2], se_iid, se_cl, n, G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="comma-separated run dirs")
    ap.add_argument("--b", required=True, help="comma-separated run dirs")
    ap.add_argument("--root", default=".", help="base for relative run dirs")
    ap.add_argument("--name-a", default="A")
    ap.add_argument("--name-b", default="B")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    a, b = load_turns(args.a, Path(args.root)), load_turns(args.b, Path(args.root))
    md = [f"# Closed-loop pair: {args.name_a} vs {args.name_b}", "",
          f"`{args.a}` vs `{args.b}`. Unit of observation = one model turn; context = that turn's "
          "prompt length. At T=1 the two runs diverge, so only within-bin and covariate-adjusted "
          "comparisons are meaningful.", ""]

    for nm, t in ((args.name_a, a), (args.name_b, b)):
        eps = len({x["ep"] for x in t})
        md.append(f"- **{nm}**: {eps} episodes, {len(t)} turns, {sum(x['ct'] for x in t):,} generated tokens, "
                  f"token-weighted AL {weighted_al(t):.3f}" if t else f"- **{nm}**: no turns")
    md.append("")

    md += ["## AL by context bin", "",
           f"| context | {args.name_a} AL | n | {args.name_b} AL | n | diff | diff/SE |", "|---|---|---|---|---|---|---|"]
    for lo, hi, lab in BINS:
        xa = [t["al"] for t in a if lo <= t["ctx"] < hi]
        xb = [t["al"] for t in b if lo <= t["ctx"] < hi]
        ma, sa, na = mean_se(xa)
        mb, sb, nb = mean_se(xb)
        if ma is None or mb is None:
            md.append(f"| {lab} | {'—' if ma is None else f'{ma:.3f}'} | {na} | "
                      f"{'—' if mb is None else f'{mb:.3f}'} | {nb} | — | — |")
            continue
        d = mb - ma
        se = math.sqrt((sa or 0) ** 2 + (sb or 0) ** 2) or None
        md.append(f"| {lab} | {ma:.3f} ± {sa or 0:.3f} | {na} | {mb:.3f} ± {sb or 0:.3f} | {nb} | "
                  f"{d:+.3f} | {('%.1f' % (d / se)) if se else '—'} |")
    md.append("")

    md += ["## decode tok/s by context bin (server-side, excludes TTFT)", "",
           f"| context | {args.name_a} | n | {args.name_b} | n | diff |", "|---|---|---|---|---|---|"]
    for lo, hi, lab in BINS:
        xa = [t["dec"] for t in a if lo <= t["ctx"] < hi and t["dec"]]
        xb = [t["dec"] for t in b if lo <= t["ctx"] < hi and t["dec"]]
        ma, sa, na = mean_se(xa)
        mb, sb, nb = mean_se(xb)
        if ma is None or mb is None:
            md.append(f"| {lab} | {'—' if ma is None else f'{ma:.1f}'} | {na} | "
                      f"{'—' if mb is None else f'{mb:.1f}'} | {nb} | — |")
            continue
        md.append(f"| {lab} | {ma:.1f} ± {sa or 0:.1f} | {na} | {mb:.1f} ± {sb or 0:.1f} | {nb} | "
                  f"{100 * (mb / ma - 1):+.1f}% |")
    md.append("")

    la, ha = bootstrap_al(a)
    lb, hb = bootstrap_al(b)
    md += ["## aggregate, with a cluster bootstrap over episodes", "",
           "| run | token-weighted AL | 95% CI |", "|---|---|---|"]
    for nm, t, lo, hi in ((args.name_a, a, la, ha), (args.name_b, b, lb, hb)):
        w = weighted_al(t)
        md.append(f"| {nm} | {w:.3f} | {f'[{lo:.3f}, {hi:.3f}]' if lo else '—'} |" if w else f"| {nm} | — | — |")
    md += ["", f"## context-adjusted effect of the draft (`y ~ 1 + log10(context) + is_{args.name_b}`)", "",
           "| y | coef on is_" + args.name_b + " | SE (iid) | SE (clustered by episode) | t (clustered) | n turns | clusters |",
           "|---|---|---|---|---|---|---|"]
    for key, lab in (("al", "AL"), ("dec", "decode tok/s")):
        coef, se, se_cl, n, G = ols_al_on_draft(a, b, key)
        if coef is None:
            md.append(f"| {lab} | — | — | — | — | {n} | {G} |")
            continue
        t = coef / se_cl if se_cl else None
        md.append(f"| {lab} | {coef:+.4f} | {se:.4f} | {se_cl:.4f} | {t:+.2f} | {n} | {G} |"
                  if se_cl else f"| {lab} | {coef:+.4f} | {se:.4f} | — | — | {n} | {G} |")
    md += ["", f"A negative coefficient means {args.name_b} is worse at matched context. Read the "
           "**clustered** t: turns inside an episode share a trajectory, so the iid SE is optimistic. "
           "|t| < 2 means this data cannot resolve the effect — collect more trials rather than "
           "reading the sign."]
    text = "\n".join(md) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
