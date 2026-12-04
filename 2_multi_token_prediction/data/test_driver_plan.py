"""Does the driver's 4-field plan (LIBERO-PRO's perturbation) leave the 3-field one bit-identical?

libero_driver.plan_episodes used to accept only `suite:tasks:trials`, and episode_tag used only
(suite, task, trial).  LIBERO-PRO addresses a task as (suite, perturbation, task_id, trial_id), so
without the extra field the driver cannot build its env_args at all -- and without it in the tag, one
(task, trial)'s lan / object / swap / task episodes would all be `libero_spatial_t0_r0` and overwrite
each other, losing three quarters of a run with nothing in the log to say so.

Every rollout already generated (four suites, LIBERO-90) and every prep shard key depends on the 3-field names,
so the first check here is that they did not move.  CPU only.
"""
from __future__ import annotations

import sys

import libero_driver as D

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'ok ' if ok else 'FAIL'}] {name}{(': ' + detail) if detail else ''}", flush=True)
    if not ok:
        FAILS.append(name)


def main() -> None:
    # 1. the 3-field form: env_args and tags exactly as before
    eps = D.plan_episodes("libero_10:0-2:0,5+libero_goal:7-8:3")
    want = [{"suite": "libero_10", "task_id": 0, "trial_id": 0}, {"suite": "libero_10", "task_id": 1, "trial_id": 0},
            {"suite": "libero_10", "task_id": 2, "trial_id": 0}, {"suite": "libero_10", "task_id": 0, "trial_id": 5},
            {"suite": "libero_10", "task_id": 1, "trial_id": 5}, {"suite": "libero_10", "task_id": 2, "trial_id": 5},
            {"suite": "libero_goal", "task_id": 7, "trial_id": 3}, {"suite": "libero_goal", "task_id": 8, "trial_id": 3}]
    check("3-field plan: env_args unchanged", eps == want, f"{eps[:2]} vs {want[:2]}")
    tags = [D.episode_tag(e) for e in eps]
    check("3-field plan: tags unchanged (no extra key, so no extra text)",
          tags[:3] == ["libero_10_t0_r0", "libero_10_t1_r0", "libero_10_t2_r0"], str(tags[:3]))
    check("3-field plan: libero_90 names as generated 11-21",
          D.episode_tag({"suite": "libero_90", "task_id": 89, "trial_id": 49}) == "libero_90_t89_r49")
    check("3-field plan: key order in env_args does not change the tag",
          D.episode_tag({"trial_id": 7, "task_id": 3, "suite": "libero_goal"}) == "libero_goal_t3_r7")

    # 2. the 4-field form carries the perturbation into env_args AND the tag
    pro = D.plan_episodes("libero_spatial:lan:0-1:0,49")
    check("4-field plan: perturbation in env_args",
          all(e.get("perturbation") == "lan" for e in pro) and len(pro) == 4, str(pro[:1]))
    check("4-field plan: tag carries it",
          D.episode_tag(pro[0]) == "libero_spatial_lan_t0_r0", D.episode_tag(pro[0]))

    # 3. the collision the fix exists to prevent
    four = [D.episode_tag({"suite": "libero_spatial", "perturbation": p, "task_id": 0, "trial_id": 0})
            for p in ("none", "lan", "object", "swap", "task")]
    check("4 perturbations of one (task, trial) get 5 distinct tags", len(set(four)) == 5, str(four))
    old = [f"libero_spatial_t0_r0"] * 5
    check("the OLD tag would have collided all five into one", len(set(old)) == 1)

    # 4. mixing both forms in one plan, and the error cases
    mixed = D.plan_episodes("libero_10:0:0+libero_goal:swap:1:2")
    check("a plan may mix 3- and 4-field entries",
          [D.episode_tag(e) for e in mixed] == ["libero_10_t0_r0", "libero_goal_swap_t1_r2"],
          str([D.episode_tag(e) for e in mixed]))
    for bad, why in (("libero_10:0", "2 fields"), ("a:b:c:d:e", "5 fields"), ("libero_10:3:0:0", "numeric field 2")):
        try:
            D.plan_episodes(bad)
            check(f"rejects {why}", False, f"{bad!r} was accepted")
        except SystemExit:
            check(f"rejects {why}", True)

    # 5. --episode-file: the format PEAR's own eval scripts take, for a family the plan grammar cannot
    #    address.  RoboDojo's env is (task_name, config_name, layout_set, layout_id, random_seed) --
    #    no suite, no trial -- so episode_tag has to take its generic branch and must still be unique.
    import json
    import tempfile
    from pathlib import Path as _P
    spec = {"env_class": "pear.envs.robodojo.env.RoboDojoEnv", "data_source": "task_name",
            "env": [{"task_name": ["general_pickup"], "layout_set": [0], "layout_id": [2, 4],
                     "config_name": ["arx_x5"], "random_seed": [0, 1, 2]},
                    {"task_name": ["align_blocks"], "layout_set": [1], "layout_id": [7],
                     "config_name": ["arx_x5"], "random_seed": [0]}]}
    with tempfile.TemporaryDirectory() as td:
        f = _P(td) / "eps.json"
        f.write_text(json.dumps(spec))
        eps, cls = D.episode_file(str(f))
    check("episode-file: cross product sizes", len(eps) == 2 * 3 + 1, str(len(eps)))
    check("episode-file: env_class comes back", cls == "pear.envs.robodojo.env.RoboDojoEnv", cls)
    check("episode-file: env_args are RoboDojo's five keys",
          set(eps[0]) == {"task_name", "layout_set", "layout_id", "config_name", "random_seed"}, str(eps[0]))
    tags = [D.episode_tag(e) for e in eps]
    check("episode-file: every tag distinct", len(set(tags)) == len(tags), str(len(set(tags))))
    check("episode-file: tag has no t/r suffix and names every key",
          tags[0] == "config_name-arx_x5_layout_id-2_layout_set-0_random_seed-0_task_name-general_pickup", tags[0])

    # 6. the generic branch must NOT fire for any LIBERO family -- those names are load-bearing
    check("LIBERO 3-field tag unchanged by the new branch",
          D.episode_tag({"suite": "libero_10", "task_id": 3, "trial_id": 4}) == "libero_10_t3_r4")
    check("LIBERO-PRO 4-field tag unchanged by the new branch",
          D.episode_tag({"suite": "libero_goal", "perturbation": "swap", "task_id": 1, "trial_id": 2})
          == "libero_goal_swap_t1_r2")

    print("ALL_OK" if not FAILS else "FAILED: " + ", ".join(FAILS), flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
