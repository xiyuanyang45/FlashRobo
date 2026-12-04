"""Per-episode training data for the drafter backbone, from libero_driver.py rollouts.

For backbone training the draft's `fc` + `hidden_norm` are frozen, so the attention context
    T = hidden_norm(fc(cat(target layers 5/19/33/47/61)))        [n_tokens, 5120] bf16
can be precomputed once per episode (10.2 KB/token) instead of re-running the 27B target forward
every epoch.  The supervision is the target's own next-token distribution at every generated
position (anchor t needs rows t..t+6), stored as the top-K ids plus the top-p(0.95) renormalised
probability of each (0 for ids outside the nucleus), i.e. exactly the p that serving verifies
against, truncated to K.

Shard: ids[N] int32, T[N,5120] bf16, prow[N] int32 (row of p for that position, -1 if none),
       p_ids[M,K] int32, p_val[M,K] fp16, spans, span_turn, checks, task_id, mode, turn_*.
Usage: prep_backbone.py --episode-root <run dir> --out <dir> [--mode-name gen-df2] [--top-k 256]
       [--episode-list FILE] [--shard RANK/WORLD]
Env: TARGET_MODEL (the policy whose tokens these are), DRAFT_INIT (its fc + hidden_norm make T), DFLASH_SRC.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

import common as C
import features as P


@torch.inference_mode()
def nucleus_topk(logits: torch.Tensor, top_k: int, top_p: float):
    """Top-k ids and their top-p renormalised probs (0 outside the nucleus).

    Nucleus = smallest prefix of the sorted distribution with cumulative prob >= top_p, i.e. keep a
    token iff the mass strictly before it is < top_p (the rule of z-lab/dflash's _sampling_probs and flashinfer's
    top-p renormalisation).
    Returns (ids [n,k] int32, val [n,k] fp32, n_over [n] bool: nucleus did not fit in top_k).
    """
    probs = torch.softmax(logits.float(), dim=-1)
    val, ids = torch.topk(probs, top_k, dim=-1)                  # sorted descending
    cum_before = val.cumsum(-1) - val
    keep = cum_before < top_p
    n_over = keep.all(-1) & (cum_before[:, -1] + val[:, -1] < top_p)   # nucleus extends past top_k
    val = torch.where(keep, val, torch.zeros_like(val))
    val = val / val.sum(-1, keepdim=True).clamp_min(1e-9)
    return ids.int(), val, n_over


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", default="")
    ap.add_argument("--episode-list", default="", help="file of episode keys, one per line, that fixes "
                                                       "the list and its order for every worker of a "
                                                       "fan-out (see --shard); required when the root "
                                                       "may still be written while the workers start")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="RANK/WORLD: this worker preps episodes[RANK::WORLD]")
    ap.add_argument("--episode-root", required=True, help="a libero_driver.py --out dir "
                                                         "(holds episodes/<tag>/{episode.json,turns.jsonl,...})")
    ap.add_argument("--mode-name", default="gen-df2", help="mode label for --episode-root episodes")
    ap.add_argument("--top-k", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=1024, help="positions per lm_head/topk chunk")
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="skip episodes longer than this many rendered tokens (0 = no limit). The target "
                         "forward runs over a whole episode at once: on 80 GB GPUs episodes of 110K-131K tokens ran "
                         "out of memory, and we used 96000")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rank, world = (int(x) for x in args.shard.split("/"))
    if not 0 <= rank < world:
        raise SystemExit(f"--shard {args.shard}: need 0 <= RANK < WORLD")
    # one log per shard: many workers share one --out and appending to one file interleaves lines
    logf = (out_dir / (f"prep.{rank:03d}.log" if world > 1 else "prep.log")).open("a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    log(f"[env] {json.dumps(C.env_report())} args {vars(args)}")
    gdn = P.patch_gdn_kernel(log)
    target, processor, chat_template, drafter = P.load_models(log)
    lm_head = target.lm_head
    n_slots = drafter.block_size - 1

    eps = C.list_run_episodes(args.episode_root, args.mode_name)
    if args.episode_list:
        # Every worker MUST stride over the same list.  Workers start seconds apart, so if the root is
        # still being written (generation and prep overlapping, 11-21) each one globs a different
        # number of episodes and the strides overlap: two workers then take the same episode.  The
        # caller snapshots the list once and passes it here.
        want = [l.strip() for l in Path(args.episode_list).read_text().splitlines() if l.strip()]
        by_key = {e.key: e for e in eps}
        missing = [k for k in want if k not in by_key]
        if missing:
            raise SystemExit(f"--episode-list names {len(missing)} episodes not under the root, e.g. {missing[:3]}")
        eps = [by_key[k] for k in want]
    if args.episodes:
        want_set = set(args.episodes.split(","))
        eps = [e for e in eps if e.key in want_set]
    if args.limit:
        eps = eps[: args.limit]
    # Stride slice, so the long and the short episodes spread evenly over the workers.  This partitions
    # the episodes only when every worker sees the same list -- hence --episode-list above.  An episode
    # whose .pt exists is skipped below, so a requeued shard resumes exactly.
    if world > 1:
        eps = eps[rank::world]
    log(f"[plan] {len(eps)} episodes, shard {rank}/{world}, gdn kernel {gdn}, "
        f"target {C.target_dir()}, top_k {args.top_k}")

    for n_ep, ep in enumerate(eps):
        dst = out_dir / f"{ep.key}.pt"
        if dst.exists():
            log(f"[skip] {ep.key} exists")
            continue
        t0 = time.time()
        inputs, spans, span_turn, checks = C.render(processor, chat_template, ep)
        N = int(inputs["input_ids"].shape[-1])
        if args.max_tokens and N > args.max_tokens:
            log(f"[skip] {ep.key}: {N} tokens > --max-tokens {args.max_tokens}")
            continue
        ids = inputs["input_ids"][0].cuda()
        checked = [c for c in checks if c["prompt_ours"] is not None]
        n_bad = sum(c["prompt_server"] != c["prompt_ours"] for c in checked)
        log(f"[render] {ep.key}: {N} tokens, {len(spans)} spans, prompt-len mismatches {n_bad}")

        feats, final = P.target_forward(target, inputs, drafter.target_layer_ids)
        t_fwd = time.time() - t0
        T = P.context_features(drafter, feats)                 # [N, 5120] bf16, fc+norm frozen
        del feats

        # rows needing a target distribution: every position of every span (anchor t uses t..t+6)
        prow = torch.full((N,), -1, dtype=torch.int32, device="cuda")
        pos = torch.cat([torch.arange(s, e, device="cuda") for s, e in spans])
        prow[pos] = torch.arange(pos.numel(), dtype=torch.int32, device="cuda")
        M = int(pos.numel())
        p_ids = torch.empty(M, args.top_k, dtype=torch.int32, device="cuda")
        p_val = torch.empty(M, args.top_k, dtype=torch.float16, device="cuda")
        n_over = 0
        for s in range(0, M, args.chunk):
            r = pos[s:s + args.chunk]
            with torch.inference_mode():
                logits = lm_head(final[r]).float()
            i_, v_, o_ = nucleus_topk(logits, args.top_k, C.TOP_P)
            p_ids[s:s + args.chunk] = i_
            p_val[s:s + args.chunk] = v_.half()
            n_over += int(o_.sum())
            del logits
        del final

        rec = {"key": ep.key, "mode": ep.mode, "tag": ep.tag, "task_id": ep.task_id, "n_tokens": N,
               "spans": spans, "span_turn": span_turn, "checks": checks, "top_k": args.top_k,
               "turn_al": [t.get("al") for t in ep.turns], "turn_prompt": [t["prompt_tokens"] for t in ep.turns],
               "ids": ids.int().cpu(), "T": T.cpu(), "prow": prow.cpu(),
               "p_ids": p_ids.cpu(), "p_val": p_val.cpu()}
        # The scratch name carries the pid: a shared "<key>.pt.tmp" is the SAME path for two workers
        # that happen to take the same episode, and then one renames the other's half-written file
        # into place (one worker once died on the rename, and a torn .pt would have been
        # skipped as "exists" until training failed to load it).
        tmp = Path(f"{dst}.{os.getpid()}.tmp")
        torch.save(rec, tmp)
        tmp.rename(dst)
        # true token inside the stored nucleus (parity with the selector prep's "outside nucleus")
        tok_next = ids[(pos + 1).clamp(max=N - 1)]
        match = p_ids.long() == tok_next[:, None]
        hit = match.any(-1)
        got = (p_val.float() * match.float()).sum(-1)
        log(f"[done] {n_ep + 1}/{len(eps)} {ep.key}: {M} target rows, fwd {t_fwd:.0f}s total {time.time() - t0:.0f}s, "
            f"nucleus>top_k {n_over / max(1, M):.4%}, true token in top_k {hit.float().mean():.4%}, "
            f"true token zero-prob {(got == 0).float().mean():.4%}, "
            f"T {T.numel() * 2 / 2**30:.1f}G, peak mem {torch.cuda.max_memory_allocated() / 2**30:.0f}G")
        del T, p_ids, p_val, prow
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    log("[all done]")


if __name__ == "__main__":
    main()
