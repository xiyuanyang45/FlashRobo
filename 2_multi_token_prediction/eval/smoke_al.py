"""Quick check that multi-token prediction is active on a running SGLang server.

Sends a few text prompts with the rollout sampling settings (T=1, top-p 0.95, top-k -1, thinking on,
reasoning_effort xhigh) and reports AL = sum completion_tokens / sum spec_verify_ct.  AL ~ 1 means the
drafter is not running (flags not passed); generic text prompts give a lower AL than robot rounds
(~2.9 here vs ~4 on LIBERO rounds), so use summarize_al.py on rollouts for the real number.

Usage: smoke_al.py <base url, e.g. http://127.0.0.1:30000> <served model name> [n requests]
Standard library only.
"""
import json
import sys
import time
import urllib.request

PROMPTS = [
    "A robot arm must pick up a red mug from a cluttered table and place it in a basket 30 cm to the left. "
    "Think step by step about the grasp, the approach direction and the placement, then give the plan.",
    "Explain how a parallel-jaw gripper should approach a tall wine bottle lying on its side, and what can go wrong.",
    "Compute 37 * 43, then explain your method.",
]


def main():
    base, model = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    ct = vc = 0
    t_all = 0.0
    for i in range(n):
        body = {"model": model, "messages": [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}],
                "max_tokens": 2048, "temperature": 1.0, "top_p": 0.95, "top_k": -1, "return_meta_info": True,
                "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True, "reasoning_effort": "xhigh"}}
        req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t = time.time()
        out = json.loads(urllib.request.urlopen(req, timeout=600).read())
        dt = time.time() - t
        meta = out.get("meta_info") or out["choices"][0].get("meta_info") or {}
        c = out["usage"]["completion_tokens"]
        v = meta.get("spec_verify_ct") or 0
        ct += c
        vc += v
        t_all += dt
        print(f"req {i}: completion {c} tok, spec_verify_ct {v}, AL {c / v if v else float('nan'):.3f}, {c / dt:.1f} tok/s e2e")
    print(f"TOTAL AL {ct / vc if vc else float('nan'):.3f}  ({ct} tok / {vc} verify steps), {ct / t_all:.1f} tok/s e2e")


if __name__ == "__main__":
    main()
