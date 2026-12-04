"""sglang_step_profile.py --port P --traces <infer-bench traces dir> --out <dir>: torch-profile ~30 decoding steps
(draft + verify) of ONE request on a running SGLang server (../sglang/serve.sh) and count its GPU kernels: Figure 7's
"about 1,300 GPU kernels per step, 83% shorter than 10 us (median 4.4 us)".

The request is a real LIBERO-Pro context (the recorded history of an episode up to --turn, the next turn forced to
3,000 output tokens with ignore_eos). Four seconds after it starts, SGLang's /start_profile records --steps steps
(CPU + GPU activities) into <out>/trace/. Per rank's trace the script prints
  - GPU kernels (trace events of category "kernel") per step = kernels / steps, the share shorter than 10 us and
    the median kernel duration;
  - the GPU-busy share of the window and the time per kernel family (name patterns).
The profiler itself slows the host (the window is far longer than an unprofiled step), so take step times from the
end-to-end replays, not from this trace."""
import argparse, base64, collections, glob, gzip, json, re, statistics, threading, time
from pathlib import Path

import requests

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=30000)
ap.add_argument("--traces", required=True, help="traces/ of the DCTR/ours-infer-bench dataset")
ap.add_argument("--out", required=True)
ap.add_argument("--episode", default=None, help="an episode dir (default: the first LIBERO-Pro one)")
ap.add_argument("--turn", type=int, default=8, help="the recorded turns before the generated one")
ap.add_argument("--steps", type=int, default=30)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
ep = Path(a.episode or sorted(glob.glob(f"{a.traces}/libero_pro/*/"))[0])
B = f"http://127.0.0.1:{a.port}"


def url(p):
    return ("data:image/jpeg;base64," if p.endswith(".jpg") else "data:image/png;base64,") + \
        base64.b64encode(Path(p).read_bytes()).decode()


turns = [json.loads(line) for line in open(ep / "turns.jsonl")][: a.turn + 1]
msgs = [{"role": "system", "content": (ep / "system_prompt.txt").read_text()}]
for i, t in enumerate(turns):
    c = [{"type": "text", "text": t["user_text"]}]
    for f in t["frames"]:
        c += [{"type": "text", "text": f"[{Path(f).stem.split('_', 1)[1]}]"}, {"type": "image_url", "image_url": {"url": url(str(ep / f))}}]
    msgs.append({"role": "user", "content": c if t["frames"] else t["user_text"]})
    if i < len(turns) - 1:
        r, _, ans = t["raw_output"].rpartition("</think>")
        msgs.append({"role": "assistant", "content": ans.strip(), "reasoning_content": r.replace("<think>", "").strip()})
model = requests.get(B + "/v1/models").json()["data"][0]["id"]
body = {"model": model, "messages": msgs, "max_tokens": 3000, "ignore_eos": True, "temperature": 1.0, "top_p": 0.95,
        "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True, "reasoning_effort": "xhigh"}}
res = {}


def go():
    t0 = time.time()
    res.update(r=requests.post(B + "/v1/chat/completions", json=body, timeout=600).json(), dt=time.time() - t0)


th = threading.Thread(target=go); th.start(); time.sleep(4.0)
pdir = out / "trace"; pdir.mkdir(exist_ok=True)
print("start_profile", requests.post(B + "/start_profile", json={"output_dir": str(pdir.resolve()), "num_steps": a.steps,
                                                                  "activities": ["CPU", "GPU"]}).text[:200], flush=True)
th.join()
u = res["r"].get("usage", {})
print("request:", u, "wall", round(res["dt"], 1), "s", flush=True)
time.sleep(5)

FAMILIES = [("allreduce", r"allreduce|all_reduce|nccl|lamport|oneshot|twoshot|ar_fusion|custom_ar"),
            ("attention", r"fmha|flash|attention|attn|trtllm_mha|xqa|paged|mla"),
            ("gdn/linear-attn", r"gdn|gated_delta|chunk_|recurrent|conv1d|causal_conv|fla_|delta"),
            ("gemm-fp4", r"fp4|nvfp4|e2m1|block_scale|mxf4|cutlass.*sm10|gemm.*fp4"),
            ("gemm-fp8", r"fp8|e4m3"), ("gemm-other", r"gemm|gemv|matmul|cublas|cutlass|sm90|sm100|nvjet"),
            ("norm/act", r"norm|silu|gelu|act_and_mul|rope|rotary"),
            ("sampling", r"sampl|topk|top_k|top_p|softmax|argmax|multinomial|verify|accept|tree"),
            ("copy/cast", r"copy|memcpy|memset|cast|convert|fill|index|gather|scatter|cat|elementwise|reduce")]
for f in sorted(pdir.rglob("*.trace.json*")):
    d = json.load(gzip.open(f) if str(f).endswith(".gz") else open(f))
    ev = [e for e in d.get("traceEvents", []) if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    kern = [e["dur"] for e in ev if e["cat"] == "kernel"]
    if not kern:
        continue
    print(f"\n== {f.name}: {len(kern)} GPU kernels in {a.steps} steps = {len(kern) / a.steps:.0f} per step; "
          f"{100 * sum(x < 10 for x in kern) / len(kern):.1f}% shorter than 10 us; median {statistics.median(kern):.1f} us")
    t0 = min(e["ts"] for e in ev); win = max(e["ts"] + e["dur"] for e in ev) - t0
    busy, last = 0, t0
    for e in sorted(ev, key=lambda e: e["ts"]):
        s, en = max(e["ts"], last), e["ts"] + e["dur"]
        if en > s:
            busy += en - s; last = en
    print(f"   window {win / 1e3:.1f} ms (profiled), GPU busy {100 * busy / win:.0f}%")
    fam = collections.Counter()
    for e in ev:
        fam[next((k for k, p in FAMILIES if re.search(p, e["name"], re.I)), "other")] += e["dur"]
    tot = sum(fam.values())
    for k, v in fam.most_common():
        print(f"   {k:<16} {v / 1e3:8.2f} ms  {100 * v / tot:5.1f}%")
