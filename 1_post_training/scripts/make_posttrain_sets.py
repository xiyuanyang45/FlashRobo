"""The episode files of the LIBERO + RoboDojo post-training (seed 0, stratified, with held-out tests).

    make_posttrain_sets.py <PEAR repo> <configs dir>

configs/episodes/ holds the files this wrote for the released run (the same seed gives the same files).

Writes into <configs dir>:
  posttrain_libero_1024.json   1,024 LIBERO episodes: every one of the 40 tasks, 26 or 25 of its trials 5-49 (24 tasks
                               get 26, drawn at random); trials 0-4 of every task stay out (the held-out LIBERO test,
                               configs/libero_200.json)
  posttrain_robodojo_256.json  256 of PEAR's 328 RoboDojo episodes (pear/envs/robodojo/configs/pickup_align_all.json:
                               general_pickup and align_blocks, 3 layout sets each), stratified per (task, layout set)
                               by largest remainder: 42 or 43 layouts of each set
  test_robodojo_72.json        the 72 RoboDojo episodes left out (the held-out RoboDojo test)
  smoke_libero_1.json, smoke_robodojo_1.json   one training episode of each family, for the 2-group smoke test
The files have the loader's shape (pear/agent_loop/dataset.py): "env" is a list of products, one per task (LIBERO)
or per (task, layout set) (RoboDojo), each with an explicit list of trial / layout ids. Every id is checked against
PEAR's own files, and the episode counts are printed by enumerating the products as the loader does.
"""
import itertools
import json
import random
import sys
from pathlib import Path

SEED = 0
LIBERO_SUITES = ("libero_goal", "libero_spatial", "libero_object", "libero_10")
LIBERO_TRAIN_TRIALS = list(range(5, 50))  # 0-4 are the held-out test
LIBERO_TOTAL = 1024
ROBODOJO_TOTAL = 256


def parse_range(text):
    numbers = []
    for part in str(text).split(","):
        if "-" in part:
            first, last = part.split("-")
            numbers.extend(range(int(first), int(last) + 1))
        elif part.strip():
            numbers.append(int(part))
    return numbers


def count(spec) -> int:
    total = 0
    for product in spec["env"] if isinstance(spec["env"], list) else [spec["env"]]:
        values = [parse_range(v) if isinstance(v, str) else list(v) for v in product.values()]
        total += sum(1 for _ in itertools.product(*values))
    return total


def main() -> None:
    repo, out = Path(sys.argv[1]), Path(sys.argv[2])
    rng = random.Random(SEED)

    # ---- LIBERO: 1,024 of the 40 x 45 training trials
    tasks = [(suite, task) for suite in LIBERO_SUITES for task in range(10)]
    extra = LIBERO_TOTAL - 25 * len(tasks)  # 24 tasks get a 26th trial
    with_26 = set(rng.sample(range(len(tasks)), extra))
    libero_products = []
    for index, (suite, task) in enumerate(tasks):
        k = 26 if index in with_26 else 25
        trials = sorted(rng.sample(LIBERO_TRAIN_TRIALS, k))
        assert all(5 <= t <= 49 for t in trials)
        libero_products.append({"suite": [suite], "task_id": [task], "trial_id": trials})
    libero = {"env_class": "pear.envs.libero.env.LiberoEnv", "data_source": "suite", "env": libero_products}
    assert count(libero) == LIBERO_TOTAL, count(libero)

    # ---- RoboDojo: 256 of PEAR's 328, stratified per (task, layout set)
    pear_file = repo / "pear/envs/robodojo/configs/pickup_align_all.json"
    pear_spec = json.load(open(pear_file))
    groups = []  # (task, layout_set, [layout ids], config_name, random_seed)
    for product in pear_spec["env"]:
        layouts = parse_range(product["layout_id"]) if isinstance(product["layout_id"], str) else list(product["layout_id"])
        for task in product["task_name"]:
            for layout_set in product["layout_set"]:
                groups.append((task, int(layout_set), sorted(layouts), product["config_name"][0], product["random_seed"][0]))
    total = sum(len(g[2]) for g in groups)
    assert total == 328, total
    # quotas by largest remainder
    exact = [len(g[2]) * ROBODOJO_TOTAL / total for g in groups]
    quotas = [int(q) for q in exact]
    for index in sorted(range(len(groups)), key=lambda i: exact[i] - quotas[i], reverse=True)[: ROBODOJO_TOTAL - sum(quotas)]:
        quotas[index] += 1
    assert sum(quotas) == ROBODOJO_TOTAL
    train_products, test_products = [], []
    for (task, layout_set, layouts, config_name, seed), quota in zip(groups, quotas):
        chosen = sorted(rng.sample(layouts, quota))
        left = sorted(set(layouts) - set(chosen))
        assert set(chosen) <= set(layouts) and len(chosen) + len(left) == len(layouts)
        for products, ids in ((train_products, chosen), (test_products, left)):
            products.append({"task_name": [task], "layout_set": [layout_set], "layout_id": ids,
                             "config_name": [config_name], "random_seed": [seed]})
        print(f"  RoboDojo {task} layout set {layout_set}: {len(layouts)} layouts -> train {len(chosen)}, test {len(left)}")
    robodojo = {"env_class": "pear.envs.robodojo.env.RoboDojoEnv", "data_source": "task_name", "env": train_products}
    robodojo_test = {"env_class": "pear.envs.robodojo.env.RoboDojoEnv", "data_source": "task_name", "env": test_products}
    assert count(robodojo) == ROBODOJO_TOTAL and count(robodojo_test) == 328 - ROBODOJO_TOTAL

    # ---- the smoke test's episodes: one training episode of each family
    smoke_libero = {"env_class": "pear.envs.libero.env.LiberoEnv", "data_source": "suite",
                    "env": {"suite": ["libero_object"], "task_id": [0], "trial_id": [libero_products[20]["trial_id"][0]]}}
    first = train_products[3]  # align_blocks, layout set 0
    smoke_robodojo = {"env_class": "pear.envs.robodojo.env.RoboDojoEnv", "data_source": "task_name",
                      "env": {"task_name": first["task_name"], "layout_set": first["layout_set"], "layout_id": [first["layout_id"][0]],
                              "config_name": first["config_name"], "random_seed": first["random_seed"]}}

    out.mkdir(parents=True, exist_ok=True)
    for name, spec in (("posttrain_libero_1024.json", libero), ("posttrain_robodojo_256.json", robodojo),
                       ("test_robodojo_72.json", robodojo_test), ("smoke_libero_1.json", smoke_libero),
                       ("smoke_robodojo_1.json", smoke_robodojo)):
        json.dump(spec, open(out / name, "w"), indent=1)
        print(f"{name}: {count(spec)} episodes")
    libero_26 = sum(1 for p in libero_products if len(p["trial_id"]) == 26)
    print(f"LIBERO: {len(libero_products)} tasks, {libero_26} with 26 trials, {len(libero_products) - libero_26} with 25; "
          f"trials drawn from 5-49 only")


if __name__ == "__main__":
    main()
