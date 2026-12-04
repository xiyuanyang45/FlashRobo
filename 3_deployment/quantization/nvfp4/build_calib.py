"""build_calib.py: the NVFP4 calibration set of FlashRobo-27B-NVFP4, built from the policy's own robot-task trajectories.

The published checkpoint was calibrated on 640 samples (5.3M tokens), all text of FlashRobo-27B's own episodes on the
four benchmarks (LIBERO, LIBERO-Pro, RoboDojo, RoboLab):
  long     32 trajectories per benchmark from their start (system prompt + every turn), up to 65,536 tokens each
  windows  128 windows of 2,048 tokens per benchmark, one per trajectory, starting 384 tokens before a random
           assistant turn (observation + the model's own reasoning and action)
  mix      both sets concatenated and shuffled (seed 1): the --dataset of quantize_nvfp4.sh

Input: one JSONL file per benchmark, one trajectory per line as {"text": ...} in the model's chat markup
(<|im_start|>role ... <|im_end|>), images left out. --rebuild-markup converts plain dumps with bare "system" / "user" /
"assistant" header lines (decoded without special tokens) into that markup.

  python build_calib.py long    --tokenizer <FlashRobo-27B dir> --out long.jsonl    libero=a.jsonl libero_pro=b.jsonl robodojo=c.jsonl robolab=d.jsonl
  python build_calib.py windows --tokenizer <FlashRobo-27B dir> --out windows.jsonl libero=a.jsonl ...
  python build_calib.py mix     --out calib_mix.jsonl long.jsonl windows.jsonl
"""
import argparse, json, random, re

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["long", "windows", "mix"])
ap.add_argument("--out", required=True)
ap.add_argument("--tokenizer", help="the BF16 model dir (long / windows)")
ap.add_argument("--per-benchmark", type=int, default=None, help="samples per benchmark (long 32, windows 128)")
ap.add_argument("--win", type=int, default=None, help="tokens per sample (long 65536, windows 2048)")
ap.add_argument("--pre", type=int, default=384, help="windows: tokens of context before the chosen assistant turn")
ap.add_argument("--rebuild-markup", action="store_true")
ap.add_argument("inputs", nargs="+", help="benchmark=file.jsonl (long / windows) or the sets to mix (mix)")
a = ap.parse_args()

if a.mode == "mix":
    rows = []
    for f in a.inputs:
        tag = f.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        for line in open(f):
            r = json.loads(line)
            r["src"] = f"{tag}|{r.get('src', '')}"
            rows.append(r)
    random.Random(1).shuffle(rows)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("mixed", len(rows), "samples ->", a.out)
    raise SystemExit

from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.tokenizer)
rng = random.Random(0)
WIN = a.win or (65536 if a.mode == "long" else 2048)
NPER = a.per_benchmark or (32 if a.mode == "long" else 128)


def rebuild(text):
    """Plain dump -> chat markup: each bare role header line opens a turn, the previous turn is closed."""
    t = re.sub(r"(^|\n)(system|user|assistant)\n",
               lambda m: ("" if m.start() == 0 and m.group(1) == "" else "<|im_end|>\n") + f"<|im_start|>{m.group(2)}\n", text)
    return t + "<|im_end|>\n"


def window(text):
    """WIN tokens starting PRE tokens before a random assistant turn (the whole text if shorter)."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= WIN:
        return tok.decode(ids)
    marks = [m.start() for m in re.finditer(r"<\|im_start\|>assistant\n", text)]
    cut = rng.choice(marks) if marks else 0
    start = max(0, len(tok(text[:cut], add_special_tokens=False)["input_ids"]) - a.pre)
    start = min(start, len(ids) - WIN)
    return tok.decode(ids[start:start + WIN])


def prefix(text):
    """The trajectory from its start (system prompt + all earlier turns), its first WIN tokens."""
    return tok.decode(tok(text, add_special_tokens=False)["input_ids"][:WIN])


out = []
for spec in a.inputs:
    name, path = spec.split("=", 1)
    rows = []
    for i, line in enumerate(open(path)):
        r = json.loads(line)
        rows.append((f"{path}:{i}", rebuild(r["text"]) if a.rebuild_markup else r["text"]))
    rng.shuffle(rows)
    picked = rows[:NPER]
    if len(picked) < NPER and picked:  # fewer trajectories than samples: more windows of random ones
        picked += [rng.choice(picked) for _ in range(NPER - len(picked))]
    for src, text in picked:
        out.append({"text": prefix(text) if a.mode == "long" else window(text), "src": f"{name}:{src}"})
    print(f"{name}: available {len(rows)}, used {len(picked)}")
rng.shuffle(out)
with open(a.out, "w") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
n = [len(tok(r["text"], add_special_tokens=False)["input_ids"]) for r in out]
print("TOTAL", len(out), "samples, tokens/sample median", sorted(n)[len(n) // 2], "min", min(n), "max", max(n), "sum", sum(n))
