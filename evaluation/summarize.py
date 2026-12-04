"""Evaluation runs -> one table: success rate and generated tokens per episode at each generation budget.

A run is a directory <RESULTS_DIR>/<name>-r<repeat>_<benchmark>_<budget>k, as scripts/eval_<benchmark>.sh writes it,
with PEAR's records: val_dumps/eval_<step>.jsonl (one line per episode: score, output, the episode) and
sim/turns_*.jsonl, sim/actions_*.jsonl (the text of every model turn; the state after every simulator call).

Budget replay. PEAR's budget (MAX_RESPONSE) counts every token after the first prompt: the model's turns (reasoning +
the action's JSON block + the end-of-turn mark) and the observations PEAR appends after each action (state JSON, a
reminder, one frame per camera). Nothing leaves the context. The model never sees the budget (no budget text in the
prompt, no per-turn cap besides the remaining budget), so an episode under a budget B is its run at a larger budget
cut at B: success if it succeeded before reaching B, else ended by the budget. This rebuilds each episode's tokens
turn by turn with the model's tokenizer and chat template and replays every budget up to the run's own.

Metrics, per benchmark, budget and subset:
  success rate     successful episodes / episodes, with the Wilson 95% interval
  generated tokens mean tokens the model wrote per episode up to the budget, failures included (observations count
                   against the budget but not here)
Subsets: LIBERO held-out 976 (episodes/libero_heldout_976.json; FlashRobo-27B trained on the other 1,024), per suite;
LIBERO-Pro per perturbation (and the paper's four when "none" is present); RoboDojo per task and held-out 72 layouts
(episodes/robodojo_heldout_72.json; trained on the other 256). Repeats of one name and benchmark are pooled (their
interval treats the repeats as independent, slightly too narrow), and checked: two repeats must not share outputs.
A run with fewer episodes than its benchmark's set, or without PEAR's summary file, is marked PARTIAL: do not quote it.

    python summarize.py <RESULTS_DIR> --tokenizer <model dir or HF id> [--budgets 64000,128000,256000] [--out <prefix>]
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import itertools
import json
import math
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
EPISODES = os.path.join(HERE, "episodes")
FULL = {"libero": 2000, "libero_pro": 1600, "robodojo": 328, "robolab": 120}
KEY_FIELDS = {
    "libero": ("suite", "task_id", "trial_id"),
    "libero_pro": ("suite", "perturbation", "task_id", "trial_id"),
    "robodojo": ("task_name", "layout_set", "layout_id", "random_seed"),
    "robolab": ("task", "instruction_type"),
}
# per family: the cameras of an observation and the frame size (pear/envs/<family>/env.py)
CAMERAS = {
    "libero": (("agentview", "wrist"), (512, 512)),
    "libero_pro": (("agentview", "wrist"), (512, 512)),
    "robolab": (("over_shoulder", "wrist"), (640, 360)),
    "robodojo": (("head", "left_wrist", "right_wrist"), (640, 480)),
}
REMINDER = "The current camera frames follow. End your response with one json block containing the next action."
RUN_NAME = re.compile(r"^(?P<name>.+)-r(?P<rep>\d+)_(?P<bench>libero_pro|libero|robodojo|robolab)_(?P<budget>\d+)k$")


def image_tokens(width: int, height: int) -> int:
    """A frame in Qwen3.x-VL's tokens: 16 px patches merged 2 x 2, each side rounded to whole tokens (PEAR's
    model_image_tokens in examples/models/qwen3_8_27b_pear/qwen3_8_27b.sh)."""
    return ((width + 16) // 32) * ((height + 16) // 32)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def expand(path: str, fields: tuple[str, ...]) -> set[tuple[str, ...]]:
    """The episode keys of a PEAR episode file (per field: a list, a "0-9,12" range or a scalar)."""
    spec = json.load(open(path))
    keys = set()
    for env in spec["env"] if isinstance(spec["env"], list) else [spec["env"]]:
        values = []
        for f in fields:
            v = env.get(f)
            if isinstance(v, list):
                values.append(v)
            elif isinstance(v, str) and re.fullmatch(r"[\d,\- ]+", v):
                values.append([i for part in v.split(",") for i in
                               (range(int(part.split("-")[0]), int(part.split("-")[1]) + 1) if "-" in part
                                else [int(part)])])
            else:
                values.append([v])
        keys.update(tuple(str(x) for x in combo) for combo in itertools.product(*values))
    return keys


class Counter:
    """Token counts with the model's tokenizer and chat template."""

    def __init__(self, tokenizer_dir: str):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(tokenizer_dir)

    def counts(self, texts: list[str]) -> list[int]:
        return [len(ids) for ids in self.tok(texts, add_special_tokens=False)["input_ids"]] if texts else []

    def observation_text(self, cameras: tuple[str, ...], state_text: str) -> int:
        """An observation's user turn without its frames' pads: what the template puts between the end of one model
        turn and the start of the next."""
        content = [{"type": "text", "text": state_text}]
        for name in cameras:
            content += [{"type": "text", "text": f"[{name}]"}, {"type": "image"}]
        before = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]
        short = self.tok.apply_chat_template(before, add_generation_prompt=False, tokenize=False)
        full = self.tok.apply_chat_template(before + [{"role": "user", "content": content}],
                                            add_generation_prompt=True, tokenize=False)
        a, b = self.counts([full, short])
        return a - b - len(cameras)  # minus the template's one pad per frame


def family_of(env: dict) -> str:
    if "suite" in env:
        return "libero_pro" if "perturbation" in env else "libero"
    return "robodojo" if "task_name" in env else "robolab"


def load_run(run: str, bench: str, counter: Counter) -> tuple[list[dict], bool, int]:
    """The run's episodes of ``bench``, each with its turns' and observations' token counts; whether PEAR finished
    the run; and how many episodes of other families it holds (left out)."""
    dumps = sorted(glob.glob(f"{run}/val_dumps/eval_*.jsonl"))
    if not dumps:
        return [], False, 0
    finished = os.path.exists(dumps[-1][:-len(".jsonl")] + "_summary.json")
    turns, calls = collections.defaultdict(list), collections.defaultdict(list)
    for kind, store in (("turns", turns), ("actions", calls)):
        for path in glob.glob(f"{run}/sim/{kind}_*.jsonl"):
            for line in open(path):
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                store[record["uid"]].append(record)
    rows, other = {}, 0
    for line in open(dumps[-1]):
        if not line.strip():
            continue
        row = json.loads(line)
        episode = row["extra_fields"]["episode"]
        env, uid = episode["env"], episode["uid"]
        family = family_of(env)
        if family != bench:
            other += 1
            continue
        cameras, size = CAMERAS[family]
        texts = [t["text"] for t in sorted(turns.get(uid, []), key=lambda t: (t["time"], t["turn"]))]
        # the first call opens the episode (its observation is in the prompt); a step's observation follows unless
        # the step ended the episode
        ordered = sorted(calls.get(uid, []), key=lambda c: c["time"])
        key = tuple(str(env.get(f)) for f in KEY_FIELDS[bench])
        rows[key] = {  # a restarted episode keeps its last record
            "key": key, "env": env, "success": row["score"] > 0.5,
            "generated": [n + 1 for n in counter.counts(texts)],  # + the turn's end mark
            "observations": [counter.observation_text(cameras, json.dumps(c["state"]) + "\n\n" + REMINDER)
                             for c in ordered[1:] if not c["done"]],
            "frame_tokens": len(cameras) * image_tokens(*size),
            "has_sim": bool(texts),
            "output_hash": hashlib.sha1(row["output"].encode()).hexdigest(),
        }
    return list(rows.values()), finished, other


def replay(ep: dict, cap: int) -> tuple[bool, int, bool]:
    """(success, generated tokens, ended by the budget) of an episode under a budget of ``cap`` response tokens."""
    used = generated = 0
    for i, tokens in enumerate(ep["generated"]):
        if used + tokens >= cap:  # the turn fills the budget: cut there, its action never runs
            return False, generated + cap - used, True
        used, generated = used + tokens, generated + tokens
        if i < len(ep["observations"]):
            observation = ep["observations"][i] + ep["frame_tokens"]
            # an observation after the last turn is one the run's own budget had no room for
            if i + 1 >= len(ep["generated"]) or used + observation >= cap:
                return False, generated, True
            used += observation
    return ep["success"], generated, False


def stats(episodes: list[dict], cap: int) -> dict:
    results = [replay(ep, cap) for ep in episodes]
    n, k = len(results), sum(r[0] for r in results)
    lo, hi = wilson(k, n)
    return {"n": n, "succ": k, "rate": 100 * k / n, "ci": [round(lo, 1), round(hi, 1)],
            "tok_mean": statistics.mean(r[1] for r in results), "tok_median": statistics.median(r[1] for r in results),
            "ended_by_budget": sum(r[2] for r in results)}


def subsets(bench: str, episodes: list[dict]) -> list[tuple[str, list[dict]]]:
    groups = [("all", episodes)]
    if bench == "libero":
        held = expand(f"{EPISODES}/libero_heldout_976.json", KEY_FIELDS["libero"])
        groups.append(("held-out 976", [e for e in episodes if e["key"] in held]))
        for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
            groups.append((suite, [e for e in episodes if e["env"].get("suite") == suite]))
    elif bench == "libero_pro":
        perturbations = sorted({e["env"].get("perturbation") for e in episodes})
        if "none" in perturbations:
            groups.append(("four perturbations", [e for e in episodes if e["env"].get("perturbation") != "none"]))
        for p in perturbations:
            groups.append((f"perturbation {p}", [e for e in episodes if e["env"].get("perturbation") == p]))
    elif bench == "robodojo":
        held = expand(f"{EPISODES}/robodojo_heldout_72.json", KEY_FIELDS["robodojo"])
        groups.append(("held-out 72 layouts", [e for e in episodes if e["key"] in held]))
        for task in sorted({e["env"].get("task_name") for e in episodes}):
            groups.append((task, [e for e in episodes if e["env"].get("task_name") == task]))
    return [(label, group) for label, group in groups if group]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("results_dir")
    ap.add_argument("--tokenizer", required=True, help="the evaluated model's directory (its tokenizer)")
    ap.add_argument("--budgets", default="64000,128000,256000")
    ap.add_argument("--expected", default="", help="episodes of a full set, e.g. libero_pro=10000")
    ap.add_argument("--out", default=None, help="writes <out>.md and <out>.json")
    a = ap.parse_args()
    budgets = [int(b) for b in a.budgets.split(",")]
    full = dict(FULL)
    for item in filter(None, a.expected.split(",")):
        bench, n = item.split("=")
        full[bench] = int(n)
    counter = Counter(a.tokenizer)

    runs = collections.defaultdict(list)  # (name, bench) -> [(rep, run budget, episodes, finished)]
    lines, checks, table = [], [], []
    for run in sorted(glob.glob(os.path.join(a.results_dir, "*"))):
        m = RUN_NAME.match(os.path.basename(run))
        if not (m and os.path.isdir(run)):
            continue
        bench, own = m["bench"], int(m["budget"]) * 1000
        episodes, finished, other = load_run(run, bench, counter)
        if other:
            checks.append(f"{os.path.basename(run)}: {other} episodes of another benchmark, left out")
        if not episodes:
            checks.append(f"{os.path.basename(run)}: no records")
            continue
        missing = sum(not e["has_sim"] for e in episodes)
        if missing:
            checks.append(f"{os.path.basename(run)}: {missing} episodes without sim/ turn logs: no replay possible")
            continue
        runs[(m["name"], bench)].append((int(m["rep"]), own, episodes, finished))
        # the rebuilt counts against the run itself: at its own budget the replay keeps every recorded outcome
        changed = sum(replay(e, own)[0] != e["success"] for e in episodes)
        checks.append(f"{os.path.basename(run)}: {len(episodes)} episodes, replay at its own budget changes "
                      f"{changed} outcomes (expect 0)")

    head = " | ".join(f"{b // 1000}k success % [95% CI] · tokens" for b in budgets)
    lines += [f"| model | benchmark | repeat | subset | episodes | {head} |",
              "|---|---|---|---|---|" + "---|" * len(budgets)]
    for (name, bench), reps in sorted(runs.items()):
        reps.sort(key=lambda r: r[0])
        entries = [(str(rep), own, eps, done) for rep, own, eps, done in reps]
        if len(reps) > 1:
            entries.append(("pooled", min(r[1] for r in reps), [e for r in reps for e in r[2]], all(r[3] for r in reps)))
        for rep, own, eps, done in entries:
            expected = full[bench] * (len(reps) if rep == "pooled" else 1)
            for label, group in subsets(bench, eps):
                cells, row = [], {"model": name, "benchmark": bench, "repeat": rep, "subset": label}
                for b in budgets:
                    if b > own:
                        cells.append("-")
                        continue
                    s = stats(group, b)
                    row[str(b)] = s
                    cells.append(f"{s['rate']:.1f} [{s['ci'][0]}, {s['ci'][1]}] · {s['tok_mean'] / 1e3:.1f}k")
                partial = label == "all" and (len(group) < expected or not done)
                row["partial"] = partial
                table.append(row)
                count = f"{len(group)}/{expected}" if label == "all" else str(len(group))
                tag = " **PARTIAL, do not quote**" if partial else ""
                lines.append(f"| {name} | {bench} | {rep} | {label} | {count}{tag} | " + " | ".join(cells) + " |")
        # repeats are independent samples (temperature 1.0): shared outputs mean a repeat replayed another
        for (r1, _, e1, _), (r2, _, e2, _) in itertools.combinations(reps, 2):
            h1, h2 = {e["key"]: e for e in e1}, {e["key"]: e for e in e2}
            common = set(h1) & set(h2)
            same = sum(h1[k]["output_hash"] == h2[k]["output_hash"] for k in common)
            agree = sum(h1[k]["success"] == h2[k]["success"] for k in common)
            warn = "  **WARNING: the repeats share outputs**" if common and same > 0.05 * len(common) else ""
            checks.append(f"{name} {bench} repeats {r1} vs {r2}: {len(common)} common episodes, identical outputs "
                          f"{same}, same outcome {agree}{warn}")
    text = "\n".join(lines + [""] + ["- " + c for c in checks])
    print(text)
    if a.out:
        open(a.out + ".md", "w").write(text + "\n")
        json.dump(table, open(a.out + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
