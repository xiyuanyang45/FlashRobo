"""FlashRobo's success-gated length reward for PEAR's GRPO (PEAR as published rewards success only, 0 or 1; without
the variable below nothing changes).

For a group of N rollouts of one episode with success rate p, a failure gets 0 and a success i gets

    r_i = 1 - lambda(p) * (1 - max(f, L_min / L_i))

    L_i       the rollout's effective length: generated tokens + c x model turns (c: the family's turn cost)
    L_min     the shortest effective length among the group's successes
    f         the family's floor
    lambda(p) the gate: 0 for p <= t, (p - t) / (1 - t) above, so 1 at p = 1 (t: the family's threshold)

So the shortest success always gets 1, length counts only once most of the group succeeds (a rare, long success
keeps the full reward), and no success gets less than f. verl's group-relative advantage is then computed from r.
A failure whose scene broke (the env's end reason "unstable") gets the family's penalty (<= 0) instead of 0.

    PEAR_LENGTH_REWARD=<budget>:<floor>[:<turn cost>][;<key>=<value>...]
        <budget>                 only the scale of the trajectory's own reward (below); above every effective length
        <floor>, <turn cost>     the defaults of every family
        <family>=<turn cost>     a family's own turn cost c
        floor.<family>=<f>       a family's own floor
        unstable.<family>=<pen>  what a failure of the family that broke the scene earns (<= 0)
        adapt.<family>=<t>       the family's gate threshold t; a family without one is not gated (lambda = 1)
    the released run: 192000:0.6:900;robodojo=2500;floor.robodojo=0.75;unstable.robodojo=-0.25;adapt.libero=0.5;
                      adapt.robodojo=0.5
    PEAR_LENGTH_REWARD_LOG=<file>  optional: one JSON line per training batch with every group's numbers

A family is "libero" or "robodojo" (or "robolab"): named by the env class's module (pear.envs.robodojo.env) in the
agent loop, by the row's data_source (libero_goal, ..., general_pickup, align_blocks) in the trainer.

Why a turn cost: a model turn costs wall time besides its tokens (the observation's prefill, the simulator step, the
images). On 3,000 LIBERO episodes wall time was 13.3 s per 1k generated tokens + 12.3 s per turn, so one turn is
worth about 920 tokens; a reward on tokens alone cut tokens but added turns and saved no time.

It works in two places, because verl's group filter (DAPO's: a group whose rewards do not vary is replaced) runs on
the trajectory's own reward before the groups reach the trainer:

1. the agent loop (trajectory_reward, patched into pear/agent_loop/agent_loop.py): a success earns
   1 - 0.5 x min(L_i, budget) / budget, in [0.5, 1) and higher when shorter; a failure 0 or its penalty. A group
   whose rollouts all succeed then still has reward variance and stays in the batch, and L_i can be read back from
   the reward.
2. the trainer (this module wraps verl's GRPO advantage function when it is imported, as one of the run's external
   modules): within each group it turns the trajectory rewards into r_i above. The group's family comes from the
   batch's data_source (a hook on verl's v1 trainer, _compute_advantage).
"""
from __future__ import annotations

import json
import logging
import os
import time
from collections import defaultdict
from typing import Any

VARIABLE = "PEAR_LENGTH_REWARD"
SLOPE = 0.5  # of the trajectory's own reward: a success at the full budget earns 1 - SLOPE
UNSTABLE_REASONS = ("unstable", "physics_diverged")  # a broken scene: RoboDojo's env end reason, RoboLab's
# a family by a part of a data_source or of an env module: the first match wins
FAMILY_OF_NAME = (("libero", "libero"), ("general_pickup", "robodojo"), ("align_blocks", "robodojo"),
                  ("robodojo", "robodojo"), ("robolab", "robolab"))

logger = logging.getLogger(__name__)
_SOURCES: dict[str, str] = {}  # the trainer's current batch: uid -> data_source (set_sources)


def _parts() -> list[str] | None:
    spec = os.environ.get(VARIABLE)
    if not spec:
        return None
    return [part.strip() for part in spec.split(";")]


def parse() -> tuple[float, float, float] | None:
    """(budget, default floor, default turn cost) of PEAR_LENGTH_REWARD, or None without it."""
    parts = _parts()
    if parts is None:
        return None
    spec = os.environ.get(VARIABLE)
    head = parts[0].split(":")
    if len(head) not in (2, 3):
        raise ValueError(f"{VARIABLE} must be <budget>:<floor>[:<turn cost>][;...], not {spec!r}")
    budget, floor = float(head[0]), float(head[1])
    turn_cost = float(head[2]) if len(head) == 3 else 0.0
    if not (budget > 0 and 0 <= floor <= 1 and turn_cost >= 0):
        raise ValueError(f"{VARIABLE}: needs a positive budget, a floor in [0, 1] and a turn cost >= 0, not {spec!r}")
    for part in parts[1:]:
        if part and "=" not in part:
            raise ValueError(f"{VARIABLE}: a part must be <key>=<value>, not {part!r}")
        key = part.partition("=")[0].strip()
        if "." in key and key.split(".", 1)[0] not in ("floor", "unstable", "adapt"):
            raise ValueError(f"{VARIABLE}: unknown part {part!r} (floor., unstable., adapt. or <family>=<turn cost>)")

    return budget, floor, turn_cost


def settings() -> tuple[float, float] | None:
    """(budget, default floor) of PEAR_LENGTH_REWARD, or None without it."""
    parsed = parse()
    return None if parsed is None else parsed[:2]


def _table(prefix: str | None) -> dict[str, float]:
    """The parts "<prefix>.<family>=<value>" (prefix None: the parts "<family>=<value>" without a dot)."""
    table: dict[str, float] = {}
    for part in (_parts() or [])[1:]:
        if not part:
            continue
        key, _, value = part.partition("=")
        key = key.strip()
        if prefix is None:
            if "." not in key:
                table[key] = float(value)
        elif key.startswith(prefix + "."):
            table[key[len(prefix) + 1:]] = float(value)
    return table


def _checked(prefix: str | None, ok, rule: str) -> dict[str, float]:
    table = _table(prefix)
    for family, value in table.items():
        if not ok(value):
            raise ValueError(f"{VARIABLE}: {prefix + '.' if prefix else ''}{family}={value}: {rule}")
    return table


def family_turn_costs() -> dict[str, float]:
    return _checked(None, lambda v: v >= 0, "a turn cost must be >= 0")


def family_floors() -> dict[str, float]:
    return _checked("floor", lambda v: 0 <= v <= 1, "a floor must be in [0, 1]")


def family_penalties() -> dict[str, float]:
    return _checked("unstable", lambda v: v <= 0, "an unstable penalty must be <= 0")


def family_thresholds() -> dict[str, float]:
    return _checked("adapt", lambda v: 0 <= v < 1, "a gate threshold must be in [0, 1)")


def family_of(name: str | None) -> str | None:
    """The family of an env module (pear.envs.robodojo.env), a data_source (align_blocks, libero_goal) or a family
    name; None for None or an unknown name."""
    if not name:
        return None
    for part, family in FAMILY_OF_NAME:
        if part in name:
            return family
    return None


def _lookup(table: dict[str, float], name: str | None, default: float | None) -> float | None:
    found = family_of(name)
    for key, value in table.items():
        if found is not None and family_of(key) == found:
            return value
        if name and key in name:  # a family named by any part of the env module
            return value
    return default


def turn_cost_of(name: str | None) -> float:
    parsed = parse()
    return _lookup(family_turn_costs(), name, parsed[2] if parsed is not None else 0.0)


def floor_of(name: str | None) -> float:
    parsed = parse()
    return _lookup(family_floors(), name, parsed[1] if parsed is not None else 0.0)


def penalty_of(name: str | None) -> float:
    return _lookup(family_penalties(), name, 0.0)


def threshold_of(name: str | None) -> float | None:
    """The family's gate threshold t, or None (the family is not gated)."""
    return _lookup(family_thresholds(), name, None)


def gate(success_rate: float, threshold: float | None) -> float:
    """lambda(p): 0 for p <= t, rising linearly to 1 at p = 1; 1 without a threshold."""
    if threshold is None:
        return 1.0
    return min(1.0, max(0.0, (success_rate - threshold) / (1.0 - threshold)))


def effective_length(generated: int, turns: int = 0, family: str | None = None) -> float:
    """L = generated tokens + the family's turn cost x model turns."""
    return float(generated) + turn_cost_of(family) * float(turns)


def trajectory_reward(success: bool, generated: int, turns: int = 0, family: str | None = None,
                      end_reason: str | None = None) -> float | None:
    """The trajectory's own reward (the module's text, 1), or None without the variable."""
    parsed = parse()
    if parsed is None:
        return None
    budget = parsed[0]
    if not success:
        return penalty_of(family) if end_reason in UNSTABLE_REASONS else 0.0

    return 1.0 - SLOPE * min(effective_length(generated, turns, family), budget) / budget


def generated_of(reward: float, budget: float) -> float:
    """The effective length a success's own reward stands for."""
    return (1.0 - reward) * budget / SLOPE


def group_rewards(rewards: list[float], index: list[Any], budget: float, floor: float,
                  families: list[str | None] | None = None) -> tuple[list[float], list[dict]]:
    """The rewards r the advantage is computed from (the module's text), and one record per group. ``rewards``: the
    trajectories' own rewards; ``index``: each row's group (verl's uid); ``families``: each row's data_source or env
    module, for the family's floor, threshold and penalty (without it every group takes ``floor`` and no gate)."""
    members: dict[Any, list[int]] = defaultdict(list)
    for i, key in enumerate(index):
        members[key].append(i)
    shaped = [0.0] * len(rewards)
    records = []
    for key, rows in members.items():
        name = families[rows[0]] if families else None
        family = family_of(name)
        group_floor = floor_of(name) if family else floor
        threshold = threshold_of(name) if family else None
        lengths = {i: max(1.0, generated_of(rewards[i], budget)) for i in rows if rewards[i] > 0.0}
        success_rate = len(lengths) / len(rows)
        weight = gate(success_rate, threshold)
        shortest = min(lengths.values()) if lengths else None
        for i, length in lengths.items():
            shaped[i] = 1.0 - weight * (1.0 - max(group_floor, shortest / length))
        unstable = 0
        for i in rows:
            if rewards[i] < 0.0:  # a failure that broke the scene keeps its penalty
                shaped[i] = rewards[i]
                unstable += 1
        records.append({
            "group": str(key), "family": family, "rollouts": len(rows), "successes": len(lengths),
            "unstable": unstable, "floor": group_floor, "threshold": threshold, "gate": round(weight, 4),
            "generated": sorted(round(length) for length in lengths.values()),
            "rewards": [round(shaped[i], 3) for i in rows],
        })

    return shaped, records


def set_sources(mapping: dict[str, str]) -> None:
    """The trainer's current batch: uid -> data_source, read by the advantage hook for each group's family."""
    _SOURCES.clear()
    _SOURCES.update(mapping)


def _install() -> None:
    """Wraps verl's GRPO advantage function so that it sees the group rewards; verl's own function does the rest."""
    from verl.trainer.ppo import core_algos

    original = core_algos.compute_grpo_outcome_advantage
    if getattr(original, "_length_reward", False):
        return

    # verl's own parameter names: its callers pass them by keyword
    def compute_grpo_outcome_advantage(token_level_rewards, response_mask, index, *args, **kwargs):
        chosen = settings()
        if chosen is not None:
            budget, floor = chosen
            scores = token_level_rewards.sum(dim=-1)
            own = [float(score) for score in scores]
            uids = [str(uid) for uid in index]
            families = [_SOURCES.get(uid) for uid in uids] if _SOURCES else None
            shaped, records = group_rewards(own, uids, budget, floor, families)
            # each row's token rewards scaled so that they sum to its r (a failure's are all 0 already; a penalised
            # failure's stay as they are)
            factors = scores.new_tensor([new / old if old > 0.0 else 1.0 for new, old in zip(shaped, own)])
            token_level_rewards = token_level_rewards * factors.unsqueeze(-1)
            _log(records, own, shaped, [float(length) for length in response_mask.sum(dim=-1)],
                 families_known=families is not None)
            # the optional run guard may hold the step here, before the update (train_guard.py; off by default)
            from pear.trainer import train_guard

            train_guard.before_update()

        return original(token_level_rewards, response_mask, index, *args, **kwargs)

    compute_grpo_outcome_advantage._length_reward = True
    core_algos.compute_grpo_outcome_advantage = compute_grpo_outcome_advantage
    for name, function in list(core_algos.ADV_ESTIMATOR_REGISTRY.items()):
        if function is original:
            core_algos.ADV_ESTIMATOR_REGISTRY[name] = compute_grpo_outcome_advantage
    _install_sources()


def _install_sources() -> None:
    """Hooks verl's v1 trainer's _compute_advantage: before verl computes a batch's advantages, the batch's uid ->
    data_source map goes to set_sources (each group's family). Without the v1 trainer every group takes the default
    floor and no gate."""
    try:
        from verl.trainer.ppo.v1 import trainer_base
    except ImportError:
        return
    trainer = getattr(trainer_base, "PPOTrainer", None)
    original = getattr(trainer, "_compute_advantage", None)
    if original is None or getattr(original, "_length_reward", False):
        return

    def _compute_advantage(self, batch, metrics):
        if settings() is not None:
            try:
                data = trainer_base.tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id,
                                                    select_fields=["uid", "data_source"])
                set_sources({str(uid): str(source) for uid, source in zip(data["uid"], data["data_source"])})
            except Exception as exc:  # the families stay unknown: the default floor, no gate
                logger.warning("length_reward: no data_source for this batch (%r): default floor, no gate", exc)
                set_sources({})
        return original(self, batch, metrics)

    _compute_advantage._length_reward = True
    trainer._compute_advantage = _compute_advantage


def _log(records: list[dict], own: list[float], shaped: list[float], generated: list[float],
         families_known: bool = True) -> None:
    path = os.environ.get("PEAR_LENGTH_REWARD_LOG")
    if not path:
        return
    lengths = [length for record in records for length in record["generated"]]
    by_family: dict[str, dict[str, int]] = defaultdict(lambda: {"rollouts": 0, "successes": 0, "unstable": 0})
    for record in records:
        counts = by_family[record["family"] or "unknown"]
        for name in ("rollouts", "successes", "unstable"):
            counts[name] += record[name]
    line = {
        "time": round(time.time(), 1), "trajectories": len(own), "groups": len(records),
        "success_rate": round(sum(1 for reward in own if reward > 0.0) / max(1, len(own)), 4),
        "groups_with_a_success": sum(1 for record in records if record["successes"]),
        "generated_mean_of_successes": round(sum(lengths) / len(lengths)) if lengths else None,
        # every trajectory's generated tokens (the response mask), failures included
        "generated_mean_all": round(sum(generated) / len(generated)) if generated else None,
        "own_reward_mean": round(sum(own) / max(1, len(own)), 4),
        "group_reward_mean": round(sum(shaped) / max(1, len(shaped)), 4),
        "unstable": sum(record["unstable"] for record in records),
        "families_known": families_known,
        "by_family": dict(by_family),
        "records": records,
    }
    try:  # a diagnostic: it never stops a step
        with open(path, "a") as file:
            file.write(json.dumps(line) + "\n")
    except OSError:
        pass


if os.environ.get("PEAR_LENGTH_REWARD_NO_INSTALL") != "1":  # the unit tests import the module without verl
    try:
        _install()
    except ImportError:  # no verl here: the functions above still work (the agent loop, the tests)
        pass
