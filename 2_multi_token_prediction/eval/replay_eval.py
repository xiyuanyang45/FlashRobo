"""Closed-loop REPLAY of speculative decoding on recorded LIBERO trajectories.

Every offline tokens/step number so far is an arithmetic mean over strided anchors ("if a verify
step started here"), which reads ~8 % above the server-measured AL on the same trajectories: the
server averages over verify STEPS, and steps do not start at uniformly random positions.  This
script removes that mismatch instead of reweighting it:

  1. For EVERY generated position a of a turn, run the draft (group forward, shared context) and
     get the per-slot accept probabilities a_1..a_7 against the target's stored nucleus p, with the
     selector scoring the recorded predecessor (same teacher forcing as train_backbone.evaluate).
  2. A step started at anchor a emits K+1 tokens, P(K >= j) = a_1 * ... * a_j (K <= 7).
  3. w[a] = expected number of verify steps that start at a: w[s] = 1 for the turn's first token s
     (produced by prefill), w[b] = sum_k w[b-k] P(advance k from b-k).  Steps = sum of w over
     anchors before the turn's last token.
  4. Replay AL = completion tokens / expected steps  -- the server's definition
     (completion_tokens / spec_verify_ct), so it is directly comparable to the measured AL of the
     original draft on the same turns.

Also reports the old strided-anchor mean on the same positions, so the two estimators can be
compared on identical data.  One process per GPU (RANK / WORLD_SIZE from the environment split the
--draft list); each process evaluates one draft at a time.

Measured on 298 held-out LIBERO episodes: replay AL of the stock drafter 3.1747, its server-measured
AL on the same turns 3.2315 (-1.8 %); the strided anchor mean reads ~8 % high.

Usage: replay_eval.py --data DIR --out DIR --draft NAME=PATH [--draft ...] [--split val|test] [--episodes N]
       PATH = "init" (DRAFT_INIT as is) | a servable drafter dir | a train_backbone.py state dict
              (draft_best.safetensors, ckpt/stepN/draft.safetensors)
Env: TARGET_MODEL (embed_tokens + lm_head), DRAFT_INIT (architecture + untouched tensors), DFLASH_SRC.
Needs train/ on PYTHONPATH (common.py, train_backbone.py).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

import common as C
import train_backbone as TB


def load_drafter(path: str, log):
    from safetensors.torch import load_file

    C.setup_paths()
    from dflash.model import DFlash2DraftModel

    if path != "init" and Path(path).is_dir():                       # a servable drafter dir
        drafter = DFlash2DraftModel.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    else:
        drafter = DFlash2DraftModel.from_pretrained(C.draft_dir(), dtype=torch.bfloat16).cuda().eval()
        if path != "init":                                           # a trainer state dict
            sd = load_file(path, device="cuda")
            miss, unexp = drafter.load_state_dict(sd, strict=False)
            if miss or unexp:
                raise RuntimeError(f"{path}: missing {miss[:4]} unexpected {unexp[:4]}")
    log(f"[draft] {path}")
    return drafter


@torch.no_grad()
def turn_accepts(drafter, sh, s, e, embed_w, lm, G, n_slots):
    """a[e_slot] for every anchor in [s, e-2] of one turn span: [n_anchor, 7] fp32.
    Slots whose target position lies past the turn's last token are irrelevant (generation stops)
    and are left as computed; replay_turn ignores them."""
    sel = drafter.candidate_selector
    last = e - 2                                   # last anchor that still has a token to predict
    out = []
    for t0 in range(s, last + 1, G):
        g = min(G, last + 1 - t0)
        h = TB.group_slots(drafter, sh["T"], embed_w, sh["ids"], t0, g)        # [g, 7, H]
        t = t0 + torch.arange(g, device="cuda")
        logits = drafter.compute_logits(h.reshape(-1, h.shape[-1]), lm).float().view(g, n_slots, -1)
        unary, cand = torch.topk(logits, sel.top_k, dim=-1, sorted=False)
        rows = (t[:, None] + torch.arange(n_slots, device="cuda")).clamp(max=e - 1).reshape(-1)
        p_cand, _, _ = TB.p_at(sh, rows, cand.reshape(-1, sel.top_k))
        p_cand = p_cand.view(g, n_slots, sel.top_k)
        tok = sh["ids"][(t[:, None] + torch.arange(n_slots + 1, device="cuda")).clamp(max=sh["ids"].numel() - 1)].long()
        scores = C.selector_scores(sel.hidden_projection.weight, sel.predecessor_codebook.weight,
                                   sel.successor_codebook.weight, h, cand, unary, tok[:, :-1])
        a, _ = C.block_metrics(p_cand, torch.softmax(scores.float(), -1))
        out.append(a.float())
    return torch.cat(out) if out else torch.zeros(0, n_slots, device="cuda")


def replay_turn(a, s, e):
    """Expected verify steps for one turn given per-anchor accepts a [e-1-s, 7] (anchors s..e-2)."""
    if a.shape[0] == 0:
        return e - s, 0.0, None
    return replay_turn_reach(torch.cumprod(a.double().cpu(), -1), s, e)


def replay_turn_reach(reach, s, e, return_w=False):
    """replay_turn with P(K >= j) [e-1-s, S] given directly (S = block size - 1).
    return_w: also return w [e-1-s] = expected step starts per anchor."""
    n_tok = e - s                                  # completion tokens incl. the prefill token at s
    n_anc = reach.shape[0]
    if n_anc == 0:
        return (n_tok, 0.0, None, None) if return_w else (n_tok, 0.0, None)
    reach = reach.double().cpu()                   # P(K >= j), j = 1..S
    S = reach.shape[1]
    ge = torch.cat([torch.ones(n_anc, 1, dtype=torch.float64), reach], -1)   # P(K >= j), j = 0..S
    adv = torch.cat([ge[:, :-1] - ge[:, 1:], ge[:, -1:]], -1).numpy()        # P(advance = 1..S+1)
    w = np.zeros(n_anc + S + 1, dtype=np.float64)
    w[0] = 1.0
    for i in range(n_anc):                         # anchors s+i
        if w[i] == 0:
            continue
        w[i + 1:i + S + 2] += w[i] * adv[i]
    steps = float(w[:n_anc].sum())                 # starts at anchors s..e-2
    tok_strided = (1.0 + reach.sum(-1))            # old estimator, every anchor
    if return_w:
        return n_tok, steps, tok_strided, w[:n_anc]
    return n_tok, steps, tok_strided


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="prep_backbone.py shards that include the four standard suites")
    ap.add_argument("--out", required=True)
    ap.add_argument("--draft", action="append", required=True, help="NAME=PATH, repeatable")
    ap.add_argument("--split", choices=["val", "test"], default="val",
                    help="even (val) / odd (test) positions of the sorted held-out list; choose on val, report test")
    ap.add_argument("--episodes", type=int, default=40, help="stride subsample of the split (0 = all)")
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--max-turn-tokens", type=int, default=0, help="debug: truncate turns")
    args = ap.parse_args()

    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = (out / f"replay.r{rank}.log").open("a")

    def log(msg):
        print(f"[r{rank}] {msg}", flush=True)
        logf.write(msg + "\n")
        logf.flush()

    shards = TB.Shards(Path(args.data), log)
    # (suite, task) split as in training; on four-suite data identical to `task in HELDOUT_TASKS`
    ho = [i for i, m in enumerate(shards.meta) if C.is_heldout(m["key"], m["task"])]
    ho = ho[0::2] if args.split == "val" else ho[1::2]
    if args.episodes and len(ho) > args.episodes:
        ho = ho[:: max(1, len(ho) // args.episodes)][: args.episodes]
    # same subsample rule as train_backbone --eval-shards, so --episodes 40 = its 40 val shards
    lm, embed_w = TB.load_target_heads(log)

    drafts = [d.split("=", 1) for d in args.draft][rank::world]
    for name, path in drafts:
        dst = out / f"{name}.json"
        if dst.exists():
            log(f"[skip] {name} done")
            continue
        drafter = load_drafter(path, log)
        n_slots = drafter.block_size - 1
        t0 = time.time()
        tot = {"ct": 0, "steps": 0.0, "verify": 0.0, "strided_sum": 0.0, "n_anchor": 0}
        per_turn = []
        for i in ho:
            sh = shards.load(i)
            r = torch.load(shards.paths[i], map_location="cpu", weights_only=False, mmap=True)
            for (s, e), k in zip(r["spans"], r["span_turn"]):
                if args.max_turn_tokens:
                    e = min(e, s + args.max_turn_tokens)
                a = turn_accepts(drafter, sh, s, e, embed_w, lm, args.group, n_slots)
                n_tok, steps, tok_str = replay_turn(a, s, e)
                if steps == 0:
                    continue
                al_meas = r["turn_al"][k]
                ct_srv = r["checks"][k]["completion_server"]
                tot["ct"] += n_tok
                tot["steps"] += steps
                tot["strided_sum"] += tok_str.sum().item()
                tot["n_anchor"] += tok_str.numel()
                if al_meas and not args.max_turn_tokens:
                    tot["verify"] += ct_srv / al_meas
                per_turn.append({"ep": r["key"], "turn": k, "ct": n_tok, "ct_server": ct_srv,
                                 "replay_al": n_tok / steps, "strided": tok_str.mean().item(),
                                 "measured_al": al_meas})
            log(f"[ep] {name} {shards.meta[i]['key']} turns {len(per_turn)} "
                f"replay {tot['ct'] / max(tot['steps'], 1e-9):.4f} {time.time() - t0:.0f}s")
        res = {"draft": name, "path": path, "split": args.split,
               "episodes": [shards.meta[i]["key"] for i in ho], "n_turns": len(per_turn),
               "n_tokens": tot["ct"], "n_anchor": tot["n_anchor"],
               "replay_al": tot["ct"] / max(tot["steps"], 1e-9),
               "strided_mean": tot["strided_sum"] / max(1, tot["n_anchor"]),
               # measured AL of whichever drafter generated these rollouts, on the same turns
               "measured_al_rollout_drafter": (sum(t["ct_server"] for t in per_turn if t["measured_al"])
                                               / tot["verify"]) if tot["verify"] else None,
               "block_size": n_slots + 1, "seconds": time.time() - t0, "per_turn": per_turn}
        # pid in the scratch name: two jobs sharing one --out must not replace each other's half-written file
        tmp = dst.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(res))
        os.replace(tmp, dst)
        log(f"[done] {name}: replay AL {res['replay_al']:.4f}, strided mean {res['strided_mean']:.4f}, "
            f"measured (rollout drafter) {res['measured_al_rollout_drafter']}, {res['n_turns']} turns, "
            f"{res['n_tokens']} tokens, {res['seconds']:.0f}s")
        del drafter
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
