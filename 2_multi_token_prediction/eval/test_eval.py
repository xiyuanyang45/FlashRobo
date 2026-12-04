"""CPU checks for the acceptance-length tools (no GPU, no models).

1. replay_eval.replay_turn_reach: the vectorised DP equals a direct loop, and equals a Monte-Carlo
   simulation of verify steps (advance k+1 tokens with P(K = k) from the per-slot accepts).
2. summarize_al / analyze_pair on synthetic driver run dirs: token-weighted AL = sum ct / sum verify,
   per-context binning, and the two-run comparison runs end to end.
Usage: PYTHONPATH=train python3 eval/test_eval.py
"""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_pair as AP  # noqa: E402
import replay_eval as RE  # noqa: E402
import summarize_al as SA  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'ok ' if ok else 'FAIL'}] {name}{(': ' + str(detail)) if detail else ''}", flush=True)
    if not ok:
        FAILS.append(name)


def loop_dp(reach):
    n, S = reach.shape
    ge = torch.cat([torch.ones(n, 1, dtype=torch.float64), reach.double()], -1)
    adv = torch.cat([ge[:, :-1] - ge[:, 1:], ge[:, -1:]], -1)
    w = torch.zeros(n + S + 1, dtype=torch.float64)
    w[0] = 1.0
    for i in range(n):
        w[i + 1:i + S + 2] += w[i] * adv[i]
    return w[:n].sum().item()


def simulate(a, n_sim, rng):
    """Mean number of verify steps to emit the turn, sampling the accept chain slot by slot."""
    n = a.shape[0]
    tot = 0
    for _ in range(n_sim):
        t, steps = 0, 0
        while t < n:
            steps += 1
            k = 0
            while k < a.shape[1] and rng.random() < a[t, k]:
                k += 1
            t += k + 1
        tot += steps
    return tot / n_sim


def main():
    g = torch.Generator().manual_seed(0)
    worst = 0.0
    for _ in range(50):
        n = random.randint(1, 60)
        reach = torch.cumprod(torch.rand(n, 7, generator=g, dtype=torch.float64), -1)
        worst = max(worst, abs(loop_dp(reach) - RE.replay_turn_reach(reach, 0, n + 1)[1]))
    check("replay DP == direct loop (50 random turns)", worst < 1e-9, f"max abs diff {worst:.2e}")

    rng = random.Random(1)
    a = torch.rand(40, 7, generator=g, dtype=torch.float64) * 0.4 + 0.55
    n_tok, steps, _ = RE.replay_turn(a, 0, 41)
    sim = simulate(a.numpy(), 20000, rng)
    check("replay DP == Monte-Carlo verify steps", abs(steps - sim) / sim < 0.01, f"DP {steps:.3f} vs sim {sim:.3f}")
    check("replay AL in [1, 8]", 1.0 <= n_tok / steps <= 8.0, f"{n_tok / steps:.3f}")

    with tempfile.TemporaryDirectory() as td:
        def make_run(name, al_fn):
            root = Path(td) / name
            for ep in range(6):
                d = root / "episodes" / f"libero_10_t{ep}_r0"
                d.mkdir(parents=True)
                (d / "episode.json").write_text(json.dumps({"env": {"suite": "libero_10", "task_id": ep, "trial_id": 0}}))
                lines = []
                for turn in range(5):
                    ctx = 8000 + 15000 * turn
                    ct = 500 + 100 * turn
                    vc = max(1, round(ct / al_fn(ctx)))
                    lines.append(json.dumps({"turn": turn, "completion_tokens": ct, "spec_verify_ct": vc,
                                             "prompt_tokens": ctx, "decode_throughput": 200.0 - turn, "gen_seconds": 3.0}))
                (d / "turns.jsonl").write_text("\n".join(lines) + "\n")
            return root

        ra = make_run("a", lambda c: 4.5 - c / 40000)
        rb = make_run("b", lambda c: 4.7 - c / 40000)
        turns = AP.load_turns(str(ra))
        want = sum(t["ct"] for t in turns) / sum(t["vc"] for t in turns)
        res = SA.summarize(turns)
        check("summarize: 30 rounds over 6 episodes", res["rounds"] == 30 and res["episodes"] == 6, res["rounds"])
        check("summarize: token-weighted AL = sum ct / sum verify", abs(res["al"] - want) < 1e-12, f"{res['al']:.4f}")
        bins = [c["rounds"] for c in res["by_context"]]
        check("summarize: context bins hold every round", sum(bins) == 30, bins)
        lo, hi = res["al_ci95"]
        check("summarize: bootstrap CI brackets the estimate", lo <= res["al"] <= hi, f"[{lo:.3f}, {hi:.3f}]")
        coef, se, se_cl, n, G = AP.ols_al_on_draft(AP.load_turns(str(ra)), AP.load_turns(str(rb)))
        check("analyze_pair: context-adjusted effect recovers +0.2", coef is not None and abs(coef - 0.2) < 0.05,
              f"{coef:+.3f}")
        out = subprocess.run([sys.executable, str(HERE / "summarize_al.py"), str(ra), str(rb)],
                             capture_output=True, text=True)
        check("summarize_al.py CLI runs on two dirs", out.returncode == 0 and "pooled" in out.stdout, out.stderr[-300:])
        out = subprocess.run([sys.executable, str(HERE / "analyze_pair.py"), "--a", str(ra), "--b", str(rb)],
                             capture_output=True, text=True)
        check("analyze_pair.py CLI runs", out.returncode == 0 and "AL by context bin" in out.stdout, out.stderr[-300:])

    print("ALL_OK" if not FAILS else "FAILED: " + ", ".join(FAILS), flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    np.random.seed(0)
    random.seed(0)
    main()
