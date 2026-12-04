"""Drafter backbone fine-tune on prep_backbone.py shards (the training step of the released drafter).

Trains the 5 draft layers (1.665 B) — and optionally `fc` — against the target's own next-token
distribution, so that the top-16 candidates the backbone produces actually contain the right token.
`candidate_selector` and `hidden_norm` stay frozen; the target's `embed_tokens` and `lm_head` are
loaded (frozen) because the draft borrows both.

Only this changes the **coverage ceiling**; selector training cannot.

Serving-equivalent forward, two implementations:
  anchor  — exactly prep.draft_slots: each anchor gathers its own 2047-token context. Correct by
            construction, but k_proj/v_proj are recomputed per anchor (~8x waste).
  group   — G consecutive anchors share one contiguous context range, so each layer's context K/V
            is computed once per group. Checked against `anchor` at startup; on mismatch the job
            falls back to `anchor`.

Usage: train_backbone.py --data <prep_backbone dir> --out <run dir> [--eval-only] [...]
       multi-GPU: torchrun --nproc_per_node N train_backbone.py ... (effective batch = N x --accum x --group anchors)
Env: TARGET_MODEL (embed_tokens + lm_head only), DRAFT_INIT (the drafter to start from), DFLASH_SRC.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import common as C


# ---------------------------------------------------------------- distributed

WORLD = int(os.environ.get("WORLD_SIZE", "1"))
RANK = int(os.environ.get("RANK", "0"))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))


def dist_init() -> bool:
    """One rank per GPU.

    Gradients are averaged by hand after the accumulation loop instead of through DDP: the training
    step calls group_slots() and drafter.compute_logits() directly and never drafter.forward(), so
    DDP's forward hooks would never fire and nothing would be reduced.  Each rank draws its own
    episodes and anchor groups, so the effective batch is WORLD x accum x group anchors per step.
    """
    if WORLD > 1:
        # LOCAL_RANK indexes the visible devices; a launcher that already pinned one GPU per
        # task leaves a single visible device, where only index 0 is valid
        dev = LOCAL_RANK if torch.cuda.device_count() > 1 else 0
        torch.cuda.set_device(dev)
        # device_id pins this rank GPU for NCCL eager connection setup.  Without it torch warns
        # "Guessing device ID based on global rank" and guesses from the GLOBAL rank, which is
        # wrong past the first node (rank 8 -> cuda:8 on an 8-GPU box) and can hang.
        torch.distributed.init_process_group("nccl", device_id=torch.device("cuda", dev))
    return WORLD > 1


def flat_buf(params):
    """fp32 staging buffer for the gradient all-reduce (6.7 GB at 1.665 B params).

    fp32 and not bf16 because a bf16 ring-sum over many ranks loses low bits of the average, and
    the gradients here are already small enough that clipping at 1.0 rarely binds.
    """
    if WORLD == 1:
        return None
    return torch.zeros(sum(p.numel() for p in params), dtype=torch.float32, device="cuda")


def grad_allreduce(params, buf):
    """Average the trainable grads across ranks in one NCCL call."""
    if WORLD == 1:
        return
    off = 0
    for p in params:
        n = p.numel()
        if p.grad is None:
            buf[off:off + n].zero_()
        else:
            buf[off:off + n].copy_(p.grad.reshape(-1))
        off += n
    torch.distributed.all_reduce(buf, op=torch.distributed.ReduceOp.SUM)
    buf /= WORLD
    off = 0
    for p in params:
        n = p.numel()
        if p.grad is None:
            p.grad = torch.empty_like(p)
        p.grad.copy_(buf[off:off + n].view_as(p))
        off += n


def lr_at(step, args):
    """Linear warm-up over --warmup steps, then cosine decay to 0.1 x --lr at --steps."""
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    prog = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))


# ---------------------------------------------------------------- model pieces

def load_target_heads(log):
    """Just embed_tokens + lm_head of the 27B target (the draft borrows both); ~5 GB, not 54 GB."""
    from safetensors import safe_open

    tgt = C.target_dir()
    idx = json.loads((tgt / "model.safetensors.index.json").read_text())["weight_map"]
    want = {}
    for k in idx:
        if k == "lm_head.weight" or k.endswith("language_model.embed_tokens.weight"):
            want[k] = idx[k]
    assert len(want) == 2, f"expected lm_head + embed_tokens, got {list(want)}"
    out = {}
    for k, shard in want.items():
        with safe_open(str(tgt / shard), framework="pt") as f:
            out["lm_head" if k == "lm_head.weight" else "embed"] = f.get_tensor(k).cuda()
    log(f"[heads] lm_head {tuple(out['lm_head'].shape)} embed {tuple(out['embed'].shape)}")
    lm = torch.nn.Linear(out["lm_head"].shape[1], out["lm_head"].shape[0], bias=False, device="meta")
    lm.weight = torch.nn.Parameter(out["lm_head"], requires_grad=False)
    return lm, out["embed"]


GRAD_CKPT = [False]


def _rope(x, cos, sin):
    """Same formula as z-lab's apply_rotary_pos_emb; cos/sin broadcast over the head axis."""
    from transformers.models.qwen3.modeling_qwen3 import rotate_half

    return x * cos + rotate_half(x) * sin


def layer_forward(layer, x, ctx_kv, pe_q, mask, scaling):
    """One draft layer with the context K/V precomputed once and shared across the batch.

    x        [G, 8, H] block hidden states (position 0 = anchor token, 1..7 = MASK)
    ctx_kv   (k [R, Hkv, D] post k_norm + rope, v [R, Hkv, D])
    pe_q     (cos, sin) for the 8 block positions, [G, 8, D]
    mask     [1, 1, G*8, R + G*8] bool, True = visible

    The convolutions need the [G, 8] block shape; attention is done flat ([1, G*8] queries over the
    shared context plus every anchor's own 8 block keys, which the mask restricts), so the same
    fused SDPA kernel as prep.draft_slots is used and the two forms agree to kernel noise.
    """
    a = layer.self_attn
    res = x
    h = layer.input_layernorm(x)
    h, ker = layer.attention_conv.prepare(h)
    G, B, _ = h.shape
    nh, nkv, D = a.config.num_attention_heads, a.config.num_key_value_heads, a.head_dim
    q = a.q_norm(a.q_proj(h).view(G, B, nh, D))
    k_b = a.k_norm(a.k_proj(h).view(G, B, nkv, D))
    v_b = a.v_proj(h).view(G, B, nkv, D)
    cos, sin = pe_q
    q = _rope(q, cos[:, :, None], sin[:, :, None])
    k_b = _rope(k_b, cos[:, :, None], sin[:, :, None])
    k_ctx, v_ctx = ctx_kv
    rep = nh // nkv
    q = q.reshape(1, G * B, nh, D).transpose(1, 2)                       # [1, nh, G*8, D]
    k = torch.cat([k_ctx, k_b.reshape(G * B, nkv, D)], dim=0)            # [R + G*8, nkv, D]
    v = torch.cat([v_ctx, v_b.reshape(G * B, nkv, D)], dim=0)
    k = k.repeat_interleave(rep, dim=1).permute(1, 0, 2)[None]           # [1, nh, R + G*8, D]
    v = v.repeat_interleave(rep, dim=1).permute(1, 0, 2)[None]
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scaling)
    o = a.o_proj(o.transpose(1, 2).reshape(G, B, nh * D))
    o = layer.attention_conv.finish(o, ker)
    x = res + o
    res = x
    h = layer.post_attention_layernorm(x)
    h, ker2 = layer.mlp_conv.prepare(h)
    h = layer.mlp(h)
    h = layer.mlp_conv.finish(h, ker2)
    return res + h


def group_slots(drafter, T, embed_w, ids, t0, G):
    """Draft hidden at slots 1..7 for the G consecutive anchors t0..t0+G-1 (shared context)."""
    W = int(drafter.config.sliding_window)
    L = W - 1
    blk = drafter.block_size
    dev = T.device
    base = t0 - L
    R = L + G - 1
    j = torch.arange(R, device=dev)
    abs_pos = base + j
    ctx_idx = abs_pos.clamp(min=0)
    ctx = T[ctx_idx]                                                  # [R, H]
    g = torch.arange(G, device=dev)[:, None, None]
    i = torch.arange(blk, device=dev)[None, :, None]
    jj = j[None, None, :]
    vis = (jj >= g + i) & (jj <= g + L - 1) & (abs_pos[None, None, :] >= 0)        # [G, 8, R]
    own = (torch.arange(G, device=dev)[None, None, :, None] == g[..., None])        # [G, 8, G, 1]
    own = own.expand(G, blk, G, blk).reshape(G, blk, G * blk)                       # own block only
    mask = torch.cat([vis, own], dim=-1).reshape(1, 1, G * blk, R + G * blk)

    t = t0 + torch.arange(G, device=dev)
    block_ids = torch.full((G, blk), int(drafter.mask_token_id), dtype=torch.long, device=dev)
    block_ids[:, 0] = ids[t].long()
    x = F.embedding(block_ids, embed_w)
    q_pos = t[:, None] + torch.arange(blk, device=dev)
    pe_q = drafter.rotary_emb(x, q_pos)
    pe_c = drafter.rotary_emb(ctx[None], abs_pos[None])
    cos_c, sin_c = (p[0] for p in pe_c)
    scaling = drafter.layers[0].self_attn.scaling
    kv = []
    for layer in drafter.layers:
        a = layer.self_attn
        nkv, D = a.config.num_key_value_heads, a.head_dim
        k = a.k_norm(a.k_proj(ctx).view(R, nkv, D))
        v = a.v_proj(ctx).view(R, nkv, D)
        kv.append((_rope(k, cos_c[:, None], sin_c[:, None]), v))
    ckpt = torch.is_grad_enabled() and GRAD_CKPT[0]
    for layer, ctx_kv in zip(drafter.layers, kv):
        if ckpt:
            x = torch.utils.checkpoint.checkpoint(layer_forward, layer, x, ctx_kv, pe_q, mask,
                                                  scaling, use_reentrant=False)
        else:
            x = layer_forward(layer, x, ctx_kv, pe_q, mask, scaling)
    return drafter.norm(x)[:, 1:]


def anchor_slots(drafter, T, embed_w, ids, anchors, bs=16):
    """prep.draft_slots, but differentiable (no inference_mode)."""
    W = int(drafter.config.sliding_window)
    L = W - 1
    blk = drafter.block_size
    offs = torch.arange(-L, 0, device=T.device)
    out = []
    for s in range(0, anchors.numel(), bs):
        t = anchors[s:s + bs]
        b = t.numel()
        idx = t[:, None] + offs
        valid = idx >= 0
        ctx = T[idx.clamp(min=0)]
        block_ids = torch.full((b, blk), int(drafter.mask_token_id), dtype=torch.long, device=T.device)
        block_ids[:, 0] = ids[t].long()
        hidden = F.embedding(block_ids, embed_w)
        pos = torch.cat([idx.clamp(min=0), t[:, None] + torch.arange(blk, device=T.device)], dim=1)
        qi = torch.arange(blk, device=T.device)[:, None]
        kj = torch.arange(L, device=T.device)[None, :]
        ctx_vis = valid[:, None, :] & (kj >= qi)[None]
        mask = torch.cat([ctx_vis, torch.ones(b, blk, blk, dtype=torch.bool, device=T.device)], dim=-1)[:, None]
        pe = drafter.rotary_emb(hidden, pos)
        for layer in drafter.layers:
            hidden = layer(hidden_states=hidden, target_hidden=ctx, attention_mask=mask,
                           position_ids=pos, position_embeddings=pe)
        out.append(drafter.norm(hidden)[:, 1:])
    return torch.cat(out)


# ---------------------------------------------------------------- data

class Shards:
    """prep_backbone shards, loaded to GPU one episode at a time (T is ~1.8 GB for 180K tokens)."""

    def __init__(self, data_dir: Path, log):
        self.paths = sorted(Path(data_dir).glob("*.pt"))
        if not self.paths:
            raise SystemExit(f"no shards in {data_dir}")
        self.meta = []
        for p in self.paths:
            r = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
            self.meta.append({"key": r["key"], "mode": r["mode"], "task": r["task_id"],
                              "n": r["n_tokens"], "spans": r["spans"], "path": p})
        log(f"[data] {len(self.paths)} shards; tasks {sorted({m['task'] for m in self.meta})}")
        self.cur = None
        self.cur_i = -1

    def load(self, i):
        if self.cur_i == i:
            return self.cur
        self.cur = None
        torch.cuda.empty_cache()
        r = torch.load(self.paths[i], map_location="cpu", weights_only=False)
        self.cur = {"ids": r["ids"].cuda(), "T": r["T"].cuda(), "prow": r["prow"].cuda(),
                    "p_ids": r["p_ids"].cuda(), "p_val": r["p_val"].cuda(),
                    "spans": r["spans"], "task": r["task_id"], "key": r["key"]}
        self.cur_i = i
        return self.cur


def anchors_of(spans, n_slots, stride, phase=0):
    out = []
    for s, e in spans:
        last = e - 1 - n_slots
        if last >= s:
            out.extend(range(s + phase % stride, last + 1, stride))
    return out


def p_at(sh, rows, cand):
    """Target nucleus prob of each candidate, and the coverage, for positions `rows`. cand [n,K16]."""
    pr = sh["prow"][rows].long()
    ids = sh["p_ids"][pr].long()                      # [n, 256]
    val = sh["p_val"][pr].float()
    match = ids[:, :, None] == cand[:, None, :].long()
    p_cand = (val[:, :, None] * match).sum(1)
    return p_cand, ids, val


# ---------------------------------------------------------------- eval

@torch.no_grad()
def evaluate(drafter, sh_set, shards, sel, embed_w, lm, args, n_slots):
    """coverage@16 and tokens/step (with the frozen original selector) over a fixed anchor sample."""
    cov = torch.zeros(n_slots, device="cuda")
    a_sum = torch.zeros(n_slots, device="cuda")
    tok_sum = torch.zeros((), device="cuda")
    ceil_sum = torch.zeros((), device="cuda")
    n_tot = 0
    # Collective when WORLD > 1: each rank evaluates its own stride of the held-out shards and the
    # accumulators are summed, so the reported number is over the same anchor set as single-GPU.
    # Every rank must therefore call evaluate() at the same step.
    sh_set = list(sh_set)[RANK::WORLD] if WORLD > 1 else list(sh_set)
    for i in sh_set:
        sh = shards.load(i)
        anc = anchors_of(sh["spans"], n_slots, args.eval_stride)
        anc = anc[: args.eval_max]
        if not anc:
            continue
        at = torch.tensor(anc, device="cuda")
        for s in range(0, at.numel(), args.group):
            t = at[s:s + args.group]
            h = anchor_slots(drafter, sh["T"], embed_w, sh["ids"], t, bs=args.eval_bs)
            logits = drafter.compute_logits(h, lm)
            unary, cand = torch.topk(logits.float(), sel.top_k, dim=-1, sorted=False)
            rows = (t[:, None] + torch.arange(n_slots, device="cuda")).reshape(-1)
            p_cand, _, _ = p_at(sh, rows, cand.reshape(-1, sel.top_k))
            p_cand = p_cand.view(t.numel(), n_slots, sel.top_k)
            tok = sh["ids"][(t[:, None] + torch.arange(n_slots + 1, device="cuda"))].long()
            scores = C.selector_scores(sel.hidden_projection.weight, sel.predecessor_codebook.weight,
                                       sel.successor_codebook.weight, h, cand, unary, tok[:, :-1])
            a, tk = C.block_metrics(p_cand, torch.softmax(scores.float(), -1))
            c = p_cand.sum(-1)
            cov += c.sum(0)
            a_sum += a.sum(0)
            tok_sum += tk.sum()
            ceil_sum += (1.0 + torch.cumprod(c, -1).sum(-1)).sum()
            n_tot += t.numel()
    n_cnt = torch.tensor(float(n_tot), device="cuda")
    if WORLD > 1:
        for t_ in (cov, a_sum, tok_sum, ceil_sum, n_cnt):
            torch.distributed.all_reduce(t_, op=torch.distributed.ReduceOp.SUM)
    n_tot = int(n_cnt.item())
    return {"n": n_tot, "coverage": (cov / max(1, n_tot)).tolist(), "a": (a_sum / max(1, n_tot)).tolist(),
            "tokens": (tok_sum / max(1, n_tot)).item(), "ceiling": (ceil_sum / max(1, n_tot)).item()}


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--train", choices=["layers", "layers_fc"], default="layers")
    ap.add_argument("--loss", choices=["soft_ce", "tv"], default="soft_ce",
                    help="tv maximises the expected accepted length through the frozen selector")
    ap.add_argument("--forward", choices=["group", "anchor"], default="group")
    ap.add_argument("--group", type=int, default=64, help="consecutive anchors per forward")
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--ep-every", type=int, default=4, help="resample the episode every N steps")
    ap.add_argument("--ep-sample", choices=["uniform", "starts", "balanced"], default="uniform",
                    help="how the episode is drawn.  uniform: every episode alike (the default, and"
                         " what every run before 11-21 used).  starts: in proportion to the"
                         " group-aligned anchor starts it offers, i.e. to its trainable signal."
                         " balanced: starts-weighted WITHIN each of two groups -- the four suites the"
                         " deployment metric is measured on (common.HELDOUT_SUITES) and everything"
                         " else -- with half the mass each, so a large added suite cannot starve the"
                         " distribution that has to hold up.")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-stride", type=int, default=64)
    ap.add_argument("--eval-max", type=int, default=512, help="anchors per held-out episode")
    ap.add_argument("--eval-bs", type=int, default=16)
    ap.add_argument("--eval-split", choices=["all", "val", "test"], default="all",
                    help="fixed halves of the held-out episodes (alternate in sorted-key order, so both"
                         " keep every suite and task).  Pick lr / steps / checkpoints on val; touch test once.")
    ap.add_argument("--eval-shards", type=int, default=0,
                    help="evaluate on a stride subsample of this many held-out episodes"
                         " (0 = all).  The four-suite set has ~600 held-out shards at ~0.5 GB each, so a"
                         " full eval reads ~300 GB, and concurrent shard reads were the measured"
                         " bottleneck (1.87 s at 16 ranks vs 0.63 s on one GPU).  PIN this"
                         " across runs: the reported number is not comparable between values.")
    ap.add_argument("--grad-ckpt", type=int, default=1)
    ap.add_argument("--parity-tol", type=float, default=5e-3, help="bf16 group-vs-anchor tolerance")
    ap.add_argument("--parity-tol32", type=float, default=1e-4, help="fp32 tolerance (real-bug test)")
    ap.add_argument("--select", choices=["ceiling", "tokens"], default="ceiling",
                    help="checkpoint criterion; 'tokens' uses the FROZEN original selector, which "
                         "is mis-calibrated for a changed backbone, so 'ceiling' is the right one")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-steps", type=int, default=0,
                    help="synchronise and report fwd+bwd vs gradient all-reduce seconds per step; the"
                         " syncs cost a little, so this is for a measurement run, not production")
    ap.add_argument("--save-every", type=int, default=0,
                    help="every N steps (and at the last step) write <out>/ckpt/stepNNNNNN/ with the"
                         " full draft (bf16, servable), the AdamW state, and every rank's RNG state, so"
                         " the run can be resumed exactly; 0 = off.  ~10.5 GB per checkpoint, all kept")
    ap.add_argument("--resume", default="",
                    help="a ckpt/stepNNNNNN dir to continue from, or 'auto' = the newest complete one"
                         " under <out>/ckpt (starts fresh if there is none).  Same --steps/--lr/--seed"
                         " as the original run, otherwise the lr schedule differs")
    args = ap.parse_args()

    dist_init()
    out = Path(args.out)
    if RANK == 0:
        out.mkdir(parents=True, exist_ok=True)
        # startup writes are retried too, so a run only has to catch a 2-minute window to GET GOING
        # rather than hit the exact second the share is open (11-24: three walls in one hour)
        _retry_enospc(lambda: (out / "args.json").write_text(json.dumps(vars(args), indent=1)), "args.json")
    if WORLD > 1:
        torch.distributed.barrier()
    # every rank keeps its own log; only rank 0 writes the run's artifacts
    logf = _retry_enospc(
        lambda: (out / (f"train.r{RANK:02d}.log" if WORLD > 1 else "train.log")).open("a"),
        "open train log")

    def log(msg):
        # A transient ENOSPC must NOT kill a multi-hour run.  On a shared filesystem with a quota that
        # df cannot see, writes can fail for minutes at a time while the training step itself is
        # fine (this killed three runs at logf.flush() before the guard existed).  A dropped log line
        # costs a line; dying costs hours of GPU time and a restart from the last checkpoint.
        if RANK == 0:                      # 64 ranks printing the same line would flood the job log
            try:
                print(msg, flush=True)
            except OSError:
                pass
        try:
            logf.write(msg + "\n")
            logf.flush()
        except OSError:

            pass
    log(f"[env] {json.dumps(C.env_report())} args {vars(args)}")
    # per-rank seeds: the ranks must draw DIFFERENT episodes and anchor groups, otherwise WORLD
    # ranks compute the identical gradient and the all-reduce buys nothing
    torch.manual_seed(args.seed + 1000 * RANK)
    gdn = "n/a (features precomputed)"
    C.setup_paths()
    from dflash.model import DFlash2DraftModel

    drafter, info = DFlash2DraftModel.from_pretrained(C.draft_dir(), dtype=torch.bfloat16, output_loading_info=True)
    bad = {k: v for k, v in info.items() if v and k in ("missing_keys", "unexpected_keys", "mismatched_keys")}
    if bad:
        raise RuntimeError(f"drafter load mismatch: {bad}")
    drafter = drafter.cuda()
    lm, embed_w = load_target_heads(log)
    n_slots = drafter.block_size - 1
    sel = drafter.candidate_selector
    for p_ in drafter.parameters():
        p_.requires_grad_(False)
    train_mods = [drafter.layers] + ([drafter.fc] if args.train == "layers_fc" else [])
    for m in train_mods:
        for p_ in m.parameters():
            p_.requires_grad_(True)
    params = [p_ for p_ in drafter.parameters() if p_.requires_grad]
    log(f"[model] draft {sum(p_.numel() for p_ in drafter.parameters()) / 1e9:.3f}B, "
        f"trainable {sum(p_.numel() for p_ in params) / 1e6:.0f}M ({args.train}), gdn {gdn}")

    shards = Shards(Path(args.data), log)
    # by (suite, task), not by task alone: LIBERO-90 has 90 tasks, so a task-id-only split would drop
    # its t10..t89 entirely.  On the four original suites this is the same split as before.
    tr = [i for i, m in enumerate(shards.meta) if not C.is_heldout(m["key"], m["task"])]
    ho = [i for i, m in enumerate(shards.meta) if C.is_heldout(m["key"], m["task"])]
    if args.eval_split != "all":
        ho = ho[0::2] if args.eval_split == "val" else ho[1::2]
    if args.eval_shards and len(ho) > args.eval_shards:
        # stride, not head: shards sort by mode__suite_tN_rM, so a stride keeps all four suites
        ho = ho[:: max(1, len(ho) // args.eval_shards)][: args.eval_shards]
    # Episodes are drawn one per --ep-every steps, so UNIFORM drawing weights every episode alike
    # however long it is.  That was harmless while every episode came from the same four suites, but
    # LIBERO-90's episodes are a few thousand tokens against libero_10's tens of thousands: mixing
    # them in would spend most steps on short contexts although they are a minority of the tokens,
    # and the measured AL falls with context, which is the regime that has to hold up.  --ep-sample
    # starts drawn in proportion to how many group-aligned anchor starts an episode actually offers,
    # i.e. to its trainable signal.  Default stays uniform so earlier runs reproduce exactly.
    tr_w = None
    if args.ep_sample != "uniform":
        tr_w = torch.tensor([float(C.group_starts(shards.meta[i]["spans"], n_slots, args.group)) for i in tr])
        if float(tr_w.sum()) <= 0:
            raise SystemExit("no episode offers a group-aligned anchor start; lower --group")
        prim = torch.tensor([C.shard_suite(shards.meta[i]["key"]) in C.HELDOUT_SUITES for i in tr])
        if args.ep_sample == "balanced":
            # Half the mass to the four suites test298 and production are measured on, half to the
            # rest.  Measured 11-21: a LIBERO-90 episode carries 59 K group starts against the older
            # suites' 36 K, and there are 4 500 of them against 1 393, so plain `starts` would leave
            # the deployment distribution 16 % of the steps -- a sixth of what B6 needed to converge
            # on it, which would lose the experiment for a reason that has nothing to do with the
            # new data being useful.
            for side in (prim, ~prim):
                s = float(tr_w[side].sum())
                if s <= 0:
                    raise SystemExit(f"--ep-sample balanced: one group has no trainable starts "
                                     f"({int(side.sum())} episodes); use --ep-sample starts")
                tr_w[side] = tr_w[side] / (2 * s)
        tot = float(tr_w.sum())
        top = max(range(len(tr)), key=lambda j: tr_w[j])
        log(f"[sample] {args.ep_sample}: {len(tr)} episodes, "
            f"deployment suites {int(prim.sum())} eps = {100 * float(tr_w[prim].sum()) / tot:.1f}% of the mass, "
            f"other {int((~prim).sum())} eps = {100 * float(tr_w[~prim].sum()) / tot:.1f}%, "
            f"max single share {100 * float(tr_w.max()) / tot:.3f}% ({shards.meta[tr[top]]['key']}), "
            f"{int((tr_w == 0).sum())} episodes unusable")
    log(f"[split] train shards {len(tr)}, held-out {len(ho)}"
        f"{' (subsampled from ' + str(sum(1 for m in shards.meta if C.is_heldout(m['key'], m['task']))) + ')' if args.eval_shards else ''}")
    if RANK == 0:
        _retry_enospc(lambda: (out / "eval_shards.txt").write_text("\n".join(shards.meta[i]["key"] for i in ho) + "\n"), "eval_shards.txt")
    if not tr or not ho:
        raise SystemExit("empty split")

    # ---- forward parity: group form vs the serving-equivalent anchor form.
    # The two forms attend with different (q_len, k_len) shapes, so bf16 kernels accumulate
    # differently; an fp32 rerun separates that from a real masking/rope bug.
    sh = shards.load(tr[0])
    t0 = shards.meta[tr[0]]["spans"][0][0] + 64
    n_par = 16
    with torch.no_grad():
        at = t0 + torch.arange(n_par, device="cuda")
        h_a = anchor_slots(drafter, sh["T"], embed_w, sh["ids"], at, bs=n_par)
        h_g = group_slots(drafter, sh["T"], embed_w, sh["ids"], t0, n_par)
        rel = ((h_g.float() - h_a.float()).norm() / h_a.float().norm()).item()
        rel32 = float("nan")
        if not rel < args.parity_tol:
            import copy

            d32 = copy.deepcopy(drafter).float()
            T32, e32 = sh["T"].float(), embed_w.float()
            a32 = anchor_slots(d32, T32, e32, sh["ids"], at, bs=n_par)
            g32 = group_slots(d32, T32, e32, sh["ids"], t0, n_par)
            rel32 = ((g32 - a32).norm() / a32.norm()).item()
            del d32, T32, e32, a32, g32
            torch.cuda.empty_cache()
    log(f"[parity] group vs anchor forward: rel err {rel:.2e} (bf16), {rel32:.2e} (fp32)")
    form = args.forward
    if form == "group" and not (rel < args.parity_tol or rel32 < args.parity_tol32):
        log("[parity] mismatch in fp32 too -> falling back to the anchor forward")
        form = "anchor"
    elif form == "group" and not rel < args.parity_tol:
        log("[parity] bf16 gap is kernel noise (fp32 agrees) -> keeping the group forward")

    def slots(sh, t0_, G):
        if form == "group":
            return group_slots(drafter, sh["T"], embed_w, sh["ids"], t0_, G)
        at_ = t0_ + torch.arange(G, device="cuda")
        return anchor_slots(drafter, sh["T"], embed_w, sh["ids"], at_, bs=args.eval_bs)

    base_rep = evaluate(drafter, ho, shards, sel, embed_w, lm, args, n_slots)
    log(f"[base] held-out: ceiling {base_rep['ceiling']:.4f}, tokens/step {base_rep['tokens']:.4f} (frozen orig "
        f"selector), coverage {[round(c, 3) for c in base_rep['coverage']]}, a {[round(a, 3) for a in base_rep['a']]} "
        f"over {base_rep['n']} anchors")
    if RANK == 0:
        _retry_enospc(lambda: (out / "baseline.json").write_text(json.dumps(base_rep, indent=1)), "baseline.json")
    if args.eval_only:
        return

    if args.grad_ckpt:
        GRAD_CKPT[0] = True
        drafter.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    rng = torch.Generator().manual_seed(args.seed + 1000 * RANK)
    metrics = _retry_enospc(lambda: (out / "metrics.jsonl").open("a"), "open metrics.jsonl") if RANK == 0 else None
    grad_buf = flat_buf(params)
    best = base_rep[args.select]
    start, cur_ep = 0, None
    rdir = find_resume(args.resume, out)
    if rdir is not None:
        start, best, cur_ep = load_ckpt(rdir, drafter, opt, rng)
        log(f"[resume] {rdir}: step {start}, best {args.select} {best:.4f}")
    elif RANK == 0:
        _retry_enospc(lambda: save_full(drafter, out / "draft_best.safetensors"), "draft_best.safetensors")
    log(f"[train] {form} forward, group {args.group} x accum {args.accum}, start step {start}")

    for step in range(start, args.steps + 1):
        if step > start and (step % args.eval_every == 0 or step == args.steps):
            drafter.eval()
            rep = evaluate(drafter, ho, shards, sel, embed_w, lm, args, n_slots)
            rec = {"step": step, "heldout": rep}
            if metrics is not None:
                # metrics.jsonl is a convenience record, not the run's state -- the checkpoints hold
                # that -- so a transient share wall must not end the run here either.
                try:
                    metrics.write(json.dumps(rec) + "\n")
                    metrics.flush()
                except OSError as exc:
                    print(f"[eval] metrics write failed ({exc}); continuing", flush=True)
            log(f"[eval] step {step}: held-out ceiling {rep['ceiling']:.4f} (base {base_rep['ceiling']:.4f}), "
                f"tokens/step {rep['tokens']:.4f} (base {base_rep['tokens']:.4f}), "
                f"coverage {[round(c, 3) for c in rep['coverage']]}")
            if rep[args.select] > best:
                best = rep[args.select]
                if RANK == 0:
                    # 3.85 GB, and draft_best is the artifact the eval and export paths actually
                    # consume, so this one is retried rather than dropped.
                    _retry_enospc(lambda: save_full(drafter, out / "draft_best.safetensors"),
                                  "draft_best.safetensors")
                log(f"[save] new best {best:.4f}")
            drafter.train()
        if args.save_every and step > start and (step % args.save_every == 0 or step == args.steps):
            t_s = time.time()
            path = save_ckpt(out, step, drafter, opt, rng, best, cur_ep)
            log(f"[ckpt] step {step} -> {path} ({time.time() - t_s:.0f}s)")
        if step == args.steps:
            break
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step, args)
        if args.time_steps:
            torch.cuda.synchronize(); t_step = time.time()
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        if step % args.ep_every == 0:
            cur_ep = tr[int(torch.multinomial(tr_w, 1, generator=rng)) if tr_w is not None
                        else int(torch.randint(len(tr), (1,), generator=rng))]
        sh = shards.load(cur_ep)
        # a group of G consecutive anchors must stay inside one span
        good = [(s_, e_ - 1 - n_slots - (args.group - 1)) for s_, e_ in sh["spans"]]
        good = [(s_, hi) for s_, hi in good if hi >= s_]
        if not good:
            continue
        for _ in range(args.accum):
            s_, hi = good[int(torch.randint(len(good), (1,), generator=rng))]
            t0_ = s_ + int(torch.randint(hi - s_ + 1, (1,), generator=rng))
            h = slots(sh, t0_, args.group)
            rows = (t0_ + torch.arange(args.group, device="cuda")[:, None]
                    + torch.arange(n_slots, device="cuda")).reshape(-1)
            pr = sh["prow"][rows].long()
            ids_p = sh["p_ids"][pr].long()
            val_p = sh["p_val"][pr].float()
            logits = drafter.compute_logits(h.reshape(-1, h.shape[-1]), lm).float()
            if args.loss == "soft_ce":
                lse = torch.logsumexp(logits, dim=-1, keepdim=True)
                logq = logits.gather(1, ids_p) - lse
                loss = -(val_p * logq).sum(-1).mean()
            else:
                # tv: maximise the expected accepted length the serving path actually gets.
                # The candidate SET is treated as fixed (topk indices carry no gradient) but the
                # selected logits do, and q is formed with the frozen selector exactly as at serve
                # time. Plain soft_ce raises coverage while degrading the unary calibration the
                # selector depends on (measured: ceiling +2.3 %, unary-only -6.1 %, net -0.7 %).
                K = sel.top_k
                unary, cand = torch.topk(logits, K, dim=-1, sorted=False)
                p_cand = (val_p[:, :, None] * (ids_p[:, :, None] == cand[:, None, :]).float()).sum(1)
                G_, S_ = args.group, n_slots
                tok_g = sh["ids"][(t0_ + torch.arange(G_, device="cuda"))[:, None]
                                  + torch.arange(S_ + 1, device="cuda")].long()
                scores = C.selector_scores(sel.hidden_projection.weight, sel.predecessor_codebook.weight,
                                           sel.successor_codebook.weight, h, cand.view(G_, S_, K),
                                           unary.view(G_, S_, K), tok_g[:, :-1])
                q = torch.softmax(scores, -1)
                a = torch.minimum(p_cand.view(G_, S_, K), q).sum(-1)
                loss = -(1.0 + torch.cumprod(a, -1).sum(-1)).mean()
            (loss / args.accum).backward()
            tot += loss.item() / args.accum
        if WORLD > 1:
            # tot is only this rank 1/WORLD of the batch; average it so the logged curve is
            # the real batch loss and not a 1/16-sized sample of it
            t_ = torch.tensor(tot, device="cuda")
            torch.distributed.all_reduce(t_, op=torch.distributed.ReduceOp.SUM)
            tot = t_.item() / WORLD
        if args.time_steps:
            torch.cuda.synchronize(); t_bwd = time.time()
        grad_allreduce(params, grad_buf)
        if args.time_steps:
            torch.cuda.synchronize(); t_ar = time.time()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 20 == 0:
            tm = ""
            if args.time_steps:          # t_* only exist when timing is on
                tm = (f" fwdbwd {t_bwd - t_step:.3f}s allreduce {t_ar - t_bwd:.3f}s"
                      f" ({100 * (t_ar - t_bwd) / max(t_ar - t_step, 1e-9):.0f}% comms)")
            log(f"[step] {step} loss {tot:.4f} gnorm {gn:.2f} lr {lr_at(step, args):.2e} "
                f"mem {torch.cuda.max_memory_allocated() / 2**30:.0f}G{tm}")

    rep = evaluate(drafter, ho, shards, sel, embed_w, lm, args, n_slots)
    tr_rep = evaluate(drafter, tr[:3], shards, sel, embed_w, lm, args, n_slots)
    fin = {"base_heldout": base_rep, "final_heldout": rep, f"best_heldout_{args.select}": best,
           "train_sample": tr_rep, "select": args.select}
    _retry_enospc(lambda: (out / "final.json").write_text(json.dumps(fin, indent=1)), "final.json")
    md = [f"# draft backbone fine-tune {out.name}", "", f"args: `{json.dumps(vars(args))}`", "",
          "| run | ceiling | tokens/step (frozen sel) | " + " | ".join(f"cov{e}" for e in range(n_slots)) + " |",
          "|---|---|---|" + "---|" * n_slots]
    for name, r in (("base (held-out)", base_rep), ("final (held-out)", rep), ("final (train sample)", tr_rep)):
        md.append(f"| {name} | {r['ceiling']:.3f} | {r['tokens']:.3f} | "
                  + " | ".join(f"{c:.3f}" for c in r["coverage"]) + " |")
    (out / "REPORT.md").write_text("\n".join(md) + "\n")
    log("\n".join(md))
    if WORLD > 1:
        torch.distributed.destroy_process_group()


def save_full(drafter, path):
    """bf16 state dict, written to a temp name and renamed so a kill mid-write never leaves a
    truncated file under the real name."""
    from safetensors.torch import save_file

    sd = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in drafter.state_dict().items()}
    tmp = Path(str(path) + ".tmp")
    save_file(sd, str(tmp))
    os.replace(tmp, path)


def _barrier():
    if WORLD > 1:
        torch.distributed.barrier()


def _retry_enospc(fn, what, tries=6, delay=20):
    """Retry one checkpoint write through a TRANSIENT share wall instead of losing the run.

    A shared filesystem's quota wall can open and close on a minute timescale (once it refused a 1 MB
    write and accepted a 2 GB one six minutes later), so a write that fails now very likely succeeds a
    minute from now.  Six tries at 20 s covers two minutes, well
    inside the 30-minute NCCL barrier timeout, because the barriers sit OUTSIDE these retries: a
    rank that is still retrying simply keeps the others waiting at the next barrier.

    Only OSError is retried.  Anything else (a real bug, a bad state_dict) still raises at once.
    """
    for i in range(tries):
        try:
            return fn()
        except OSError as exc:
            if i == tries - 1:
                raise
            try:
                print(f"[ckpt] rank {RANK}: {what} failed ({exc}); retry {i + 1}/{tries - 1} "
                      f"in {delay}s", flush=True)
            except OSError:
                pass          # reporting the retry must not be what ends the run
            time.sleep(delay)


def save_ckpt(out, step, drafter, opt, rng, best, cur_ep):
    """<out>/ckpt/stepNNNNNN/: draft.safetensors + optim.pt + state.json (rank 0) and
    rng.rNN.pt (every rank: its episode generator, torch CPU/CUDA RNG, current episode).
    Written into a .tmp dir and renamed once every rank is done, so a directory without the
    .tmp suffix is always complete.  Every write goes through _retry_enospc: the checkpoint is
    what makes --resume possible, so it is worth two minutes of retrying rather than ending the
    run, and the .tmp-then-rename above means a retry can never publish a half-written dir."""
    final = out / "ckpt" / f"step{step:06d}"
    tmp = out / "ckpt" / f"step{step:06d}.tmp"
    if RANK == 0:
        _retry_enospc(lambda: tmp.mkdir(parents=True, exist_ok=True), "ckpt mkdir")
    _barrier()
    _retry_enospc(lambda: torch.save(
        {"gen": rng.get_state(), "cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(),
         "cur_ep": cur_ep}, tmp / f"rng.r{RANK:02d}.pt"), f"rng.r{RANK:02d}.pt")
    if RANK == 0:
        _retry_enospc(lambda: save_full(drafter, tmp / "draft.safetensors"), "draft.safetensors")
        _retry_enospc(lambda: torch.save(opt.state_dict(), tmp / "optim.pt"), "optim.pt")
        _retry_enospc(lambda: (tmp / "state.json").write_text(
            json.dumps({"step": step, "best": best, "world": WORLD})), "state.json")
    _barrier()
    if RANK == 0:
        os.replace(tmp, final)
    _barrier()
    return final


def find_resume(spec, out):
    if not spec:
        return None
    if spec != "auto":
        return Path(spec)
    done = sorted(p for p in (out / "ckpt").glob("step[0-9]*") if not p.name.endswith(".tmp"))
    return done[-1] if done else None


def load_ckpt(rdir, drafter, opt, rng):
    from safetensors.torch import load_file

    st = json.loads((rdir / "state.json").read_text())
    if st["world"] != WORLD:
        raise SystemExit(f"checkpoint was written with {st['world']} ranks, this job has {WORLD}:"
                         " the per-rank episode streams would not line up")
    sd = load_file(str(rdir / "draft.safetensors"), device="cuda")
    missing, unexpected = drafter.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"resume weights mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
    opt.load_state_dict(torch.load(rdir / "optim.pt", map_location="cuda", weights_only=True))
    r = torch.load(rdir / f"rng.r{RANK:02d}.pt", weights_only=False)
    rng.set_state(r["gen"])
    torch.set_rng_state(r["cpu"])
    torch.cuda.set_rng_state(r["cuda"])
    return st["step"], st["best"], r["cur_ep"]


if __name__ == "__main__":
    main()
