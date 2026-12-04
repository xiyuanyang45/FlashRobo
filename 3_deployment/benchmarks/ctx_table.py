"""ctx_table.py <server log> <turns.jsonl> <out prefix>: single-request decoding speed of the TP2 megakernel by context
length, per benchmark, from one replay (run_replay.sh): Figure 9 of the page and its fit.

The PEAR deploy server logs one line per megakernel launch ("decode megakernel launch N: request R, T t, position p").
Consecutive launches of the same request give one verify step: its time (timestamp difference) and its accepted
tokens (position difference, 1..8). Steps are grouped by dataset and by 512-token context bucket; a bucket with at
least 50 steps is "measured" (tokens / time), the others come from a per-dataset fit
    step_ms = a + b * context_k      (least squares over buckets, weighted by steps)
    tok/s   = 1000 * tokens_per_step / step_ms.
This is decode speed inside the server (prefill and time to first token are not in it). Requests are mapped to the
replay's turns (turns.jsonl, in send order) by their first decode position = the turn's prompt length."""
import sys, re, json, datetime, collections, statistics as st
log, turns, out = sys.argv[1:4]
ts=[]; pos=[]; req=[]
for l in open(log, errors="ignore"):
    m = re.search(r"(\d+:\d+:\d+,\d+):decode megakernel launch (\d+): request (\S+), T (\d+), position (\d+)", l)
    if m and not m.group(3).startswith("_warmup"):
        ts.append(datetime.datetime.strptime(m.group(1), "%H:%M:%S,%f").timestamp()); pos.append(int(m.group(5))); req.append(m.group(3))
for i in range(1, len(ts)):  # (the log's clock has no date: a step past midnight)
    while ts[i] < ts[i - 1] - 3600:
        ts[i] += 86400
order = []
for r in req:
    if not order or order[-1] != r: order.append(r)
rows = [json.loads(l) for l in open(turns)]
rows.sort(key=lambda r: r["t_send"])
print("requests in log", len(order), "turns", len(rows))
# requests -> turns, in order: a turn takes the next request whose first decode position equals the turn's prompt length
# (requests of an aborted or later run in the same log are skipped instead of shifting every later label; a turn
# without such a request within the next few is left out)
first_pos = {}
for r, p in zip(req, pos):
    first_pos.setdefault(r, p)
ds_of, i = {}, 0
for row in rows:
    k = next((k for k in range(i, min(i + 8, len(order))) if first_pos[order[k]] == row["prompt_tokens"]), None)
    if k is not None:
        ds_of[order[k]] = row["dataset"]; i = k + 1
print("turns matched to requests", len(ds_of), "of", len(rows))
B = 512
agg = collections.defaultdict(lambda: [0.0, 0, 0])  # (dataset, bucket) -> time, tokens, steps
for i in range(1, len(ts)):
    if req[i] == req[i-1] and 0 < pos[i]-pos[i-1] <= 8 and ts[i] - ts[i-1] < 0.05 and req[i] in ds_of:
        a = agg[(ds_of[req[i]], pos[i] // B)]; a[0] += ts[i]-ts[i-1]; a[1] += pos[i]-pos[i-1]; a[2] += 1
dss = ["libero", "libero_pro", "robodojo", "robolab"]
# fit per dataset: step_ms = a + b * ctx_k (least squares over buckets weighted by steps); tokens/step = mean
fit = {}
for ds in dss:
    xs = [(b * B + B / 2) / 1000 for (d, b) in agg if d == ds]; pts = [(k[1], v) for k, v in agg.items() if k[0] == ds]
    W = sum(v[2] for _, v in pts)
    if not W: continue
    mx = sum(((b*B+B/2)/1000) * v[2] for b, v in pts) / W; my = sum(1000*v[0]/v[2] * v[2] for b, v in pts) / W
    sxx = sum((((b*B+B/2)/1000) - mx) ** 2 * v[2] for b, v in pts); sxy = sum((((b*B+B/2)/1000) - mx) * (1000*v[0]/v[2] - my) * v[2] for b, v in pts)
    bb = sxy / sxx if sxx else 0.0; aa = my - bb * mx
    al = sum(v[1] for _, v in pts) / W
    fit[ds] = (aa, bb, al, W, max(b for b, _ in pts) * B)
    print(f"{ds}: step_ms = {aa:.3f} + {bb*1000:.3f}e-3 * ctx_k ; tokens/step {al:.2f} ; steps {W} ; max context seen {fit[ds][4]}")
with open(out + ".csv", "w") as f:
    f.write("context_tokens," + ",".join(f"{d}_tok_s,{d}_source" for d in dss) + "\n")
    for b in range(0, 128 * 1024 // B + 1):
        cells = []
        for ds in dss:
            v = agg.get((ds, b))
            if v and v[2] >= 50: cells += [f"{v[1]/v[0]:.0f}", "measured"]
            elif ds in fit:
                aa, bb, al, W, mxc = fit[ds]; ms = aa + bb * (b * B / 1000); cells += [f"{al/ms*1000:.0f}", "fit"]
            else: cells += ["", ""]
        f.write(f"{b*B}," + ",".join(cells) + "\n")
print("wrote", out + ".csv")
