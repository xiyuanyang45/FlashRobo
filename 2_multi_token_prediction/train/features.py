"""Target-side feature extraction shared by prep_backbone.py (and its kernel patch).

  * patch_gdn_kernel: swap HF's pure-torch chunked gated-delta-rule for SGLang's vendored fla kernel
    (the one serving uses), validated against the torch reference at startup;
  * load_models: the HF target (TARGET_MODEL), its processor / chat template, and the DFlash2 drafter
    (DRAFT_INIT, loaded through z-lab/dflash's DFlash2DraftModel);
  * target_forward: one teacher-forced pass over a whole episode, keeping the residual stream after
    the drafter's target layers [5,19,33,47,61] and the final normed hidden;
  * context_features: the drafter's attention context T = hidden_norm(fc(concat(target layers))).
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import common as C


GDN_SEG = 65536


def patch_gdn_kernel(log):
    """Swap HF's pure-torch chunked gated-delta-rule for SGLang's vendored fla kernel (the
    one serving uses).  Validated against the torch reference before use; falls back to
    torch if the check fails."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    ref = M.torch_chunk_gated_delta_rule
    try:
        from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule as sg_chunk
    except Exception as exc:  # noqa: BLE001
        log(f"[gdn] sglang fla import failed ({exc!r}); using torch reference")
        return "torch"

    def fla_chunk(query, key, value, g, beta, initial_state=None, output_final_state=False,
                  use_qk_l2norm_in_kernel=True, cu_seqlens=None, seg=GDN_SEG, **kw):
        """Sequential segments of `seg` tokens (multiple of the 64-token chunk, so chunk
        boundaries match the unsegmented call); the fp32 state is carried in place
        (inplace_update writes the final state back into `state`).  Needed because the
        kernel's chunk-state offset ((boh*H+i_h)*V*K) is int32 and overflows past ~174K
        tokens for H=48, K=V=128."""
        assert initial_state is None and not output_final_state, "prep only runs full prefill"
        assert seg % 64 == 0
        b, T, h, dk = key.shape
        state = torch.zeros(b, h, value.shape[-1], dk, dtype=torch.float32, device=key.device)
        idx = torch.arange(b, dtype=torch.int32, device=key.device)
        g = g.float()
        outs = []
        for s0 in range(0, T, seg):
            sl = slice(s0, min(T, s0 + seg))
            # sglang returns (o, None, final_state); final state is also written into `state`
            c = lambda x: x[:, sl].contiguous()  # noqa: E731
            outs.append(sg_chunk(c(query), c(key), c(value), c(g), c(beta),
                                 initial_state=state, initial_state_indices=idx,
                                 use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                                 inplace_update=True)[0])
        return (outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)), None

    torch.manual_seed(0)
    T, H, D = 1000, 48, 128
    q, k, v = (torch.randn(1, T, H, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    g = F.logsigmoid(torch.randn(1, T, H, device="cuda")) * 0.5
    beta = torch.rand(1, T, H, device="cuda", dtype=torch.bfloat16)
    want, _ = ref(q, k, v, g=g, beta=beta, initial_state=None, output_final_state=False,
                  use_qk_l2norm_in_kernel=True)
    try:
        got, _ = fla_chunk(q, k, v, g, beta)
        rel = ((got.float() - want.float()).norm() / want.float().norm()).item()
        got_seg, _ = fla_chunk(q, k, v, g, beta, seg=256)  # 4 segments: checks the state carry
        rel_seg = ((got_seg.float() - want.float()).norm() / want.float().norm()).item()
    except Exception as exc:  # noqa: BLE001
        log(f"[gdn] sglang fla call failed ({exc!r}); using torch reference")
        return "torch"
    log(f"[gdn] sglang fla vs torch reference: rel err {rel:.2e} (one segment), {rel_seg:.2e} (seg=256)")
    rel = max(rel, rel_seg)
    if not rel < 2e-2:
        log("[gdn] mismatch -> keep torch reference (slow but exact)")
        return "torch"
    M.torch_chunk_gated_delta_rule = fla_chunk
    return "sglang-fla"


def load_models(log):
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    C.setup_paths()
    from dflash.model import DFlash2DraftModel

    tgt, dft = C.target_dir(), C.draft_dir()
    t0 = time.time()
    target = Qwen3_5ForConditionalGeneration.from_pretrained(
        tgt, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()  # load on CPU, then .cuda() (no accelerate needed)
    processor = AutoProcessor.from_pretrained(tgt)
    chat_template = (tgt / "chat_template.jinja").read_text()
    drafter, info = DFlash2DraftModel.from_pretrained(dft, dtype=torch.bfloat16, output_loading_info=True)
    bad = {k: v for k, v in info.items() if v and k in ("missing_keys", "unexpected_keys", "mismatched_keys")}
    if bad:
        raise RuntimeError(f"drafter load mismatch: {bad}")
    drafter = drafter.cuda().eval()
    log(f"[load] target+drafter in {time.time() - t0:.0f}s; drafter block {drafter.block_size} "
        f"mask {drafter.mask_token_id} layers {drafter.target_layer_ids} window {drafter.config.sliding_window}")
    return target, processor, chat_template, drafter


@torch.inference_mode()
def target_forward(target, inputs, layer_ids):
    lm = target.model.language_model
    feats = {}
    hooks = [lm.layers[i].register_forward_hook(
        lambda mod, args, out, i=i: feats.__setitem__(i, out[0] if isinstance(out, tuple) else out))
        for i in layer_ids]
    try:
        kw = {k: v.cuda() for k, v in inputs.items() if k != "attention_mask" and torch.is_tensor(v)}
        # flash / mem-efficient only: a silent fallback to the math kernel would materialise N^2 scores
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            out = target.model(**kw, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return [feats[i][0] for i in layer_ids], out.last_hidden_state[0]


@torch.inference_mode()
def context_features(drafter, feats, chunk=8192):
    n = feats[0].shape[0]
    T = torch.empty(n, drafter.config.hidden_size, dtype=torch.bfloat16, device="cuda")
    for s in range(0, n, chunk):
        x = torch.cat([f[s:s + chunk] for f in feats], dim=-1)
        T[s:s + chunk] = drafter.hidden_norm(drafter.fc(x))
    return T
