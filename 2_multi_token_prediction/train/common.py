"""Shared pieces for training the DFlash2 drafter on a policy's own LIBERO rollouts.

Everything here mirrors what SGLang does at serving time (checked against
sglang @ 7224fce1 and z-lab/dflash @ 07ebd93):

* target features = residual stream after target layers [5,19,33,47,61]
  (SGLang captures at the input of layer id+1 == HF hidden_states[id+1]);
* drafter positions = plain token index (not mrope);
* drafter attention: non-causal, |q-k| < 2048 (sliding_window 2048, window_left 2047);
* block = [anchor, MASK x 7]; drafted slots = block positions 1..7;
* selector score[e, c] = unary[e, c] + <A[pred_e] * P h_e, B[c]>, pred_0 = anchor;
* verify target p = softmax(logits / T) with top-p 0.95 (T=1, top_k=-1 in our runs),
  per-slot accept = sum_c min(p(c), q(c)).

Paths come from the environment (see the README):
  TARGET_MODEL  the target policy (HF dir), e.g. Qwen3.8-27B-PEAR or FlashRobo-27B
  DRAFT_INIT    the drafter to start from / to evaluate against (servable DFlash2 dir)
  DFLASH_SRC    a checkout of z-lab/dflash (provides dflash.model.DFlash2DraftModel)
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path


def _env_dir(name: str) -> Path:
    v = os.environ.get(name, "")
    if not v:
        raise SystemExit(f"set {name} (see 2_multi_token_prediction/README.md)")
    p = Path(v).expanduser()
    if not p.is_dir():
        raise SystemExit(f"{name}={v} is not a directory")
    return p


def target_dir() -> Path:
    """The target model directory (TARGET_MODEL)."""
    return _env_dir("TARGET_MODEL")


def draft_dir() -> Path:
    """The initial / reference drafter directory (DRAFT_INIT)."""
    return _env_dir("DRAFT_INIT")


TOP_P = 0.95          # libero_driver.py default, used for every rollout
TEMPERATURE = 1.0
CHAT_KWARGS = {"enable_thinking": True, "preserve_thinking": True, "reasoning_effort": "xhigh"}
TRAIN_TASKS = set(range(0, 7))   # tasks 0..6 of the four standard suites
HELDOUT_TASKS = {7, 8, 9}        # never trained on
# The suites a shard's task id is split by.  Splitting on the task id ALONE breaks as soon as a suite
# has more than ten tasks: LIBERO-90 (added 11-21) has 90, so "task in TRAIN_TASKS" would train on
# t0..t6, hold out t7..t9 and silently drop t10..t89 -- 80 of its 90 tasks.  LIBERO-90 is therefore a
# training-only suite: holding three of its tasks out would also change the held-out set that every
# earlier run's `tokens` metric was measured on, and the cross-run metric is the 298-episode replay
# eval anyway (eval/replay_eval.py), which only ever uses these four suites' tasks 7-9.
HELDOUT_SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")


def shard_suite(key: str) -> str:
    """The suite of a prep shard key, "<mode>__<suite>_t<task>_r<trial>" -> "<suite>"."""
    return key.split("__", 1)[-1].rsplit("_t", 1)[0]


def group_starts(spans, n_slots: int, group: int) -> int:
    """How many group-aligned anchor starts an episode offers.

    train_backbone.py's step draws one start uniformly from
    ``[(s, e - 1 - n_slots - (group - 1)) for s, e in spans]``, keeping the ranges that are non-empty,
    so this count is exactly the trainable signal an episode carries -- the right weight for drawing
    episodes when they differ in length by an order of magnitude (LIBERO-90 vs libero_10)."""
    return sum(max(0, (e - 1 - n_slots - (group - 1)) - s + 1) for s, e in spans)


def is_heldout(key: str, task_id: int) -> bool:
    """Is this shard held out from training?  Only the four original suites' tasks 7-9 ever are, so on
    data that holds those suites alone this is exactly ``task_id in HELDOUT_TASKS``."""
    return shard_suite(key) in HELDOUT_SUITES and task_id in HELDOUT_TASKS

GEN_PROMPT = "<|im_start|>assistant\n<think>\n"   # chat_template.jinja generation prompt (enable_thinking)


@dataclass
class Episode:
    mode: str            # a label for the run the episode came from (part of the shard key)
    tag: str             # <suite>_t<task>_r<trial>, as libero_driver.episode_tag writes it
    task_id: int
    path: Path
    turns: list = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.mode}__{self.tag}"


def list_run_episodes(root: Path, mode: str) -> list[Episode]:
    """Every finished episode of a libero_driver.py run dir (<root>/episodes/<tag>/episode.json)."""
    return [_episode(mode, ep.parent) for ep in sorted(Path(root).glob("episodes/*/episode.json"))]


def _episode(mode: str, path: Path) -> Episode:
    env = json.loads((path / "episode.json").read_text())["env"]
    turns = [json.loads(l) for l in (path / "turns.jsonl").read_text().splitlines() if l.strip()]
    return Episode(mode=mode, tag=path.name, task_id=int(env["task_id"]), path=path, turns=turns)


def build_messages(ep: Episode):
    """Rebuild the exact chat the driver sent (libero_driver.run_episode).

    Returns (messages, images, tail): `messages` ends with the last user turn when the
    last generation was never appended as an assistant message (parse failure), in which
    case `tail` is that raw generation (to be appended after the generation prompt).
    """
    from PIL import Image

    sp = ep.path / "system_prompt.txt"
    messages = [{"role": "system", "content": sp.read_text()}] if sp.exists() else []
    images = []
    tail = None
    for k, rec in enumerate(ep.turns):
        content = [{"type": "text", "text": rec["user_text"]}]
        for f in rec["frames"]:
            name = Path(f).stem.split("_", 1)[1]          # turn00_agentview -> agentview
            content.append({"type": "text", "text": f"[{name}]"})
            content.append({"type": "image_url", "image_url": {"url": "x"}})
            images.append(Image.open(ep.path / f).convert("RGB"))
        messages.append({"role": "user", "content": content})
        raw = rec["raw_output"]
        if "sim" in rec:  # driver appended the assistant message only after a parsed action
            reasoning, sep, answer = raw.rpartition("</think>")
            if not sep:
                reasoning, answer = "", raw
            messages.append({"role": "assistant", "content": answer.strip(),
                             "reasoning_content": reasoning.strip()})
        else:
            assert k == len(ep.turns) - 1, f"{ep.key}: turn {k} has no sim but is not last"
            tail = raw + ("<|im_end|>" if rec.get("finish_reason") == "stop" else "")
    return messages, images, tail


def render(processor, chat_template: str, ep: Episode):
    """Token ids + vision inputs of the whole episode, plus per-turn completion spans.

    span k = [s, e): s = first generated token of turn k (== that turn's prompt length on
    the server), e = one past its <|im_end|> (or end of sequence for a truncated tail).
    """
    messages, images, tail = build_messages(ep)
    tok = processor.tokenizer
    text = tok.apply_chat_template(messages, tokenize=False, chat_template=chat_template,
                                   add_generation_prompt=tail is not None, **CHAT_KWARGS)
    if tail is not None:
        text += tail
    inputs = processor(text=[text], images=images or None, return_tensors="pt")
    ids = inputs["input_ids"][0]
    pat = tok.encode(GEN_PROMPT, add_special_tokens=False)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    ids_l = ids.tolist()
    starts = [i + len(pat) for i in range(len(ids_l) - len(pat) + 1) if ids_l[i:i + len(pat)] == pat]
    spans = []
    for s in starts:
        try:
            e = ids_l.index(im_end, s) + 1
        except ValueError:
            e = len(ids_l)
        spans.append((s, e))
    # A history turn whose generation was cut off inside the thinking (finish "length", no </think>) but still
    # yielded a parsable action is re-rendered by the template WITHOUT the "<think>\n" header, so it has no
    # generation-prompt marker and its in-context tokens differ from what was generated. It stays in the context
    # (exactly as the server saw it on later turns) but gets no span / anchors.
    last = len(ep.turns) - 1
    has_span = [k == last and tail is not None or "</think>" in rec["raw_output"] for k, rec in enumerate(ep.turns)]
    span_turn = [k for k, ok in enumerate(has_span) if ok]
    if len(spans) != len(span_turn):
        raise RuntimeError(f"{ep.key}: {len(spans)} assistant spans vs {len(span_turn)} turns with a span")
    by_turn = dict(zip(span_turn, spans))
    checks = []
    for k, rec in enumerate(ep.turns):
        s, e = by_turn.get(k, (None, None))
        checks.append({"turn": rec["turn"], "prompt_server": rec["prompt_tokens"], "prompt_ours": s,
                       "completion_server": rec["completion_tokens"], "completion_ours": None if s is None else e - s})
    return inputs, spans, span_turn, checks


def setup_paths():
    """Put the z-lab/dflash checkout (DFLASH_SRC) on sys.path for `from dflash.model import ...`."""
    p = str(_env_dir("DFLASH_SRC"))
    if p not in sys.path:
        sys.path.insert(0, p)


def selector_scores(P, A, B, h, cand, unary, pred):
    """Teacher-forced selector scores.  h [N,7,H], cand/unary [N,7,16], pred [N,7] -> [N,7,16].

    Same algebra as sglang _score_edges, but with the predecessor of slot e fixed to the
    given token instead of enumerating the 16 candidates of slot e-1.
    """
    import torch

    hp = torch.einsum("neh,rh->ner", h.float(), P.float())
    return unary.float() + torch.einsum("ner,nekr->nek", A[pred].float() * hp, B[cand].float())


def block_metrics(p_cand, q):
    """Per-slot accept a_e = sum_c min(p, q) and expected tokens per verify step.

    tokens = 1 + sum_{k=1..7} prod_{e<=k} a_e   (accepted drafts + the bonus token).
    """
    import torch

    a = torch.minimum(p_cand, q).sum(-1)
    reach = torch.cumprod(a, dim=-1)
    return a, 1.0 + reach.sum(-1)


def env_report() -> dict:
    import torch
    import transformers

    return {"torch": torch.__version__, "transformers": transformers.__version__,
            "cuda": torch.version.cuda, "host": os.uname().nodename}
