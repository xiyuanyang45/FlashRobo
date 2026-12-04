"""Is a persistent LIBERO scene bit-identical to PEAR's replay-every-call scene, and how much faster is it?

For each recorded episode (turns.jsonl of a driver run) the episode's protocol actions are fed, round by round, to two
simulator processes: PEAR's own env class (re-open + replay every call) and the persistent-scene one (scene kept
open) -- --replay-class / --persist-class, so any LIBERO family can be checked, the env_args coming from each
episode's own episode.json.  Each
process gets its OWN accumulated native-action history, so a divergence cannot be hidden by the persistent env's
fall-back replay.  Per round we compare the executed native actions, rewards, done, outcome, the state dict and both
camera frames (pixel-exact), and time both calls.  The replay arm is also checked against the recording (native steps
total, outcome) as a sanity check that the setup reproduces the original run.

Runs in the LIBERO python with PYTHONPATH=<pear checkout>:<this dir> (like libero_driver.py).
"""
from __future__ import annotations

import argparse
import json
import pickle
import pkgutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pear.sim.schemas import ServerContext


class Sim:
    def __init__(self, cls, log_dir: Path):
        log_dir.mkdir(parents=True, exist_ok=True)
        config = {"env_class": f"{cls.__module__}.{cls.__qualname__}", "log_dir": str(log_dir)}
        [self.p], _ = cls.setup_env(ServerContext(config, log_dir, [], print))
        self.rollout_timeout = cls.ROLLOUT_TIMEOUT_S   # the family's own, not the plain LIBERO one
        self.p.start()
        if not self.p.wait_ready(cls.START_TIMEOUT_S):
            raise RuntimeError(f"simulator did not start; see {self.p.log_path}")

    def call(self, env_args, history, action):
        t = time.time()
        r = pickle.loads(self.p.call({"env_args": env_args, "history": history, "action": action},
                                     self.rollout_timeout))
        if "error" in r:
            raise RuntimeError(r["error"])
        return r, time.time() - t


def compare(a, b):
    bad = []
    if len(a["actions"]) != len(b["actions"]) or not np.array_equal(np.asarray(a["actions"], dtype=np.float64),
                                                                    np.asarray(b["actions"], dtype=np.float64)):
        bad.append("actions")
    for k in ("rewards", "done", "outcome", "executed"):
        if a[k] != b[k]:
            bad.append(k)
    if json.dumps(a["state"], sort_keys=True, default=str) != json.dumps(b["state"], sort_keys=True, default=str):
        bad.append("state")
    ia, ib = a["images"], b["images"]
    if (ia is None) != (ib is None):
        bad.append("images_none")
    elif ia is not None:
        for j, (x, y) in enumerate(zip(ia, ib)):
            x, y = np.asarray(x), np.asarray(y)
            if x.shape != y.shape or not np.array_equal(x, y):
                bad.append(f"image{j}")
                bad.append(f"image{j}_maxdiff={int(np.abs(x.astype(int) - y.astype(int)).max())}")
    return bad


def run_episode(sims, ep_dir: Path):
    rep, per = sims
    summ = json.loads((ep_dir / "episode.json").read_text())
    env = summ["env"]
    recs = [json.loads(l) for l in (ep_dir / "turns.jsonl").read_text().splitlines() if l.strip()]
    acts = [r for r in recs if r.get("action") is not None]
    out = {"tag": ep_dir.name, "env": env, "rounds": [], "first_mismatch": None}
    a, ta = rep.call(env, [], None)
    b, tb = per.call(env, [], None)
    bad = compare(a, b)
    out["rounds"].append({"round": -1, "t_replay": ta, "t_persist": tb, "bad": bad, "steps": 0})
    if bad:
        out["first_mismatch"] = {"round": -1, "bad": bad}
    hr, hp = [], []
    for i, r in enumerate(acts):
        a, ta = rep.call(env, hr, r["action"])
        b, tb = per.call(env, hp, r["action"])
        hr += a["actions"]
        hp += b["actions"]
        bad = compare(a, b)
        rec_sim = r.get("sim") or {}
        out["rounds"].append({"round": i, "t_replay": ta, "t_persist": tb, "bad": bad, "steps": len(hr),
                              "steps_persist": len(hp), "rec_steps": rec_sim.get("native_steps_total"),
                              "rec_outcome": rec_sim.get("outcome"), "outcome": a["outcome"],
                              "persist_stats": b.get("persist")})
        if bad and out["first_mismatch"] is None:
            out["first_mismatch"] = {"round": i, "bad": bad}
        if a["done"] or a["images"] is None or b["done"] or b["images"] is None:
            break
    out["matches_recording"] = all(x.get("rec_steps") in (None, x["steps"]) for x in out["rounds"][1:])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes-dir", required=True, help="<driver run>/episodes")
    # which family to compare.  The env_args come from each episode's own episode.json, so a family with an
    # extra addressing dimension (LIBERO-PRO's perturbation) needs nothing else here.
    ap.add_argument("--replay-class", default="pear.envs.libero.env.LiberoEnv",
                    help="PEAR's re-open-and-replay env class, the reference arm")
    ap.add_argument("--persist-class", default="persist_libero_env.PersistentLiberoEnv",
                    help="the persistent-scene class to check against it")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    eps = sorted(p for p in Path(args.episodes_dir).iterdir() if (p / "episode.json").exists())
    eps = eps[:: max(1, len(eps) // args.n)][: args.n]
    replay_cls = pkgutil.resolve_name(args.replay_class)
    persist_cls = pkgutil.resolve_name(args.persist_class)
    print(f"[check] {len(eps)} episodes, {args.workers} workers, "
          f"replay={args.replay_class} persist={args.persist_class}", flush=True)
    lock = threading.Lock()
    f = (out / "episodes.jsonl").open("a")
    local = threading.local()

    def job(ep):
        if not hasattr(local, "sims"):
            wid = threading.get_ident() % 100000
            local.sims = (Sim(replay_cls, out / "simlogs" / f"rep{wid}"),
                          Sim(persist_cls, out / "simlogs" / f"per{wid}"))
        try:
            res = run_episode(local.sims, ep)
        except Exception as exc:  # noqa: BLE001
            res = {"tag": ep.name, "error": repr(exc)[:2000]}
        with lock:
            f.write(json.dumps(res) + "\n")
            f.flush()
            if "error" in res:
                print(f"[ep] {ep.name} ERROR {res['error'][:300]}", flush=True)
            else:
                tr = sum(x["t_replay"] for x in res["rounds"])
                tp = sum(x["t_persist"] for x in res["rounds"])
                print(f"[ep] {ep.name} rounds={len(res['rounds'])} mismatch={res['first_mismatch']} "
                      f"rec_ok={res['matches_recording']} t_replay={tr:.1f}s t_persist={tp:.1f}s", flush=True)
        return res

    with ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(job, eps))
    ok = [r for r in res if "error" not in r]
    n_round = sum(len(r["rounds"]) for r in ok)
    n_bad = sum(sum(1 for x in r["rounds"] if x["bad"]) for r in ok)
    tr = sum(x["t_replay"] for r in ok for x in r["rounds"])
    tp = sum(x["t_persist"] for r in ok for x in r["rounds"])
    summary = {"episodes": len(res), "errors": len(res) - len(ok), "rounds": n_round, "mismatched_rounds": n_bad,
               "episodes_with_mismatch": sum(1 for r in ok if r["first_mismatch"]),
               "replay_matches_recording": sum(1 for r in ok if r["matches_recording"]),
               "sim_s_per_round_replay": tr / max(1, n_round), "sim_s_per_round_persist": tp / max(1, n_round),
               "speedup": tr / max(1e-9, tp)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("SIMCHECK " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
