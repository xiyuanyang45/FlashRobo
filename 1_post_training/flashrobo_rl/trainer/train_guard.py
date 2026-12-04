"""Holds a length-reward training run before an update when the run's own numbers say that something is going wrong.

    PEAR_TRAIN_GUARD=<run directory>     switches it on (scripts/train.sh with GUARD=on); without it nothing happens

length_reward.py calls before_update() once per training step: after the step's batch was written to
<run>/length_reward.jsonl, before the advantages are computed and the actor is updated. The rules read that file (one
record per batch: the successes of every group and their generated tokens) and <run>/metrics_*.jsonl (verl's record
of every finished step). When a rule fires, <run>/HOLD is written (the reasons and the numbers behind them) and the
call waits until that file is gone. Nothing is killed: the rollouts in flight finish, the weights stay as they are.

    rm <run>/HOLD        the held step goes on; a rule that fired stays quiet for the next COOLDOWN batches
    touch <run>/HOLD     a pause by hand: the next step waits the same way
    (or stop the run and restart it from a checkpoint: it reads the same files, so it knows its history)

Every check is one line of <run>/guard.jsonl. The guard itself never fails a step: an error in it is written there.

The rules. The reference is the first BASELINE batches (rollouts of a policy that is still almost the base model);
only later batches are judged. A group (the 8 rollouts of one episode) is the unit of the success statistics: a
task is mostly solved or mostly not, so the groups' rates, not the single rollouts, carry the noise.

  success_crash    the last batch alone is below the reference by >= CRASH_DROP and CRASH_Z standard errors
  success_drop_3   the last 3 batches (at least 2) are below it by >= MIN_DROP and Z standard errors
  success_drop_6   the same over the last 6 batches (at least 4): a slow decline
  length_halved    the successes of the last 3 batches generate < LENGTH_LOW of the reference: shorter than the aim of
                   the run (-30%) within a few steps - read the trajectories before going on
  length_grew      ... > LENGTH_HIGH of the reference: the training goes the wrong way
  kl               the trainer's log-probs differ from the replicas' by > KL_ONCE in the last step, or > KL_TWICE in
                   the last two (the first steps: about 0.003): the policy moves too fast per step, or the replicas
                   did not get the weights
  entropy_low / entropy_high   the sampled tokens' mean -log p (at temperature 1 an estimate of the policy's entropy)
                   left [ENTROPY_LOW, ENTROPY_HIGH] x the reference in the last two steps: collapse, or noise
  grad_norm / not_finite       the last step's gradient norm > GRAD_NORM (the clip; the first steps: about 0.05), or
                   a loss or a norm that is not a number
  unstable_rate    the share of RoboDojo rollouts whose scene broke (length_reward.jsonl: a penalised failure)
                   over the last UNSTABLE_WINDOW batches is >= UNSTABLE_MIN and >= UNSTABLE_FACTOR x the first
                   UNSTABLE_WINDOW batches': the policy learnt to push recklessly (seen once: 6 -> 22 of 216)
"""
from __future__ import annotations

import glob
import json
import math
import os
import time

VARIABLE = "PEAR_TRAIN_GUARD"
BASELINE = 3  # the batches (and steps) that make the reference
COOLDOWN = 3  # batches a rule stays quiet after its hold was released
# per-family success rule (see check): the env classes of the two families, the window in steps and the drop that holds
FAMILY_KEYS = {"robodojo": "training/filter_groups/avg@n/pear.envs.robodojo.env.RoboDojoEnv",
               "libero": "training/filter_groups/avg@n/pear.envs.libero.env.LiberoEnv"}
FAMILY_WINDOW, FAMILY_DROP = 10, 0.15
UNSTABLE_WINDOW, UNSTABLE_MIN, UNSTABLE_FACTOR = 10, 0.10, 2.0  # the unstable_rate rule (RoboDojo rollouts)
Z, MIN_DROP = 2.5, 0.10  # a success drop over several batches: standard errors, and the least absolute drop
CRASH_Z, CRASH_DROP = 3.0, 0.30  # of one batch alone
LENGTH_LOW, LENGTH_HIGH = 0.5, 1.3  # the successes' generated tokens, relative to the reference
KL_TWICE, KL_ONCE = 0.02, 0.05
ENTROPY_LOW, ENTROPY_HIGH = 0.6, 1.5
GRAD_NORM = 1.0
POLL_S = 10.0

KL_KEY = "actor/rollout_corr/kl"
ENTROPY_KEY = "actor/rollout_corr/rollout_log_ppl"


def load_batches(run: str) -> list[dict]:
    batches = []
    try:
        with open(os.path.join(run, "length_reward.jsonl")) as file:
            for line in file:
                try:
                    record = json.loads(line)
                except ValueError:  # a line being written
                    continue
                if "records" in record:  # not a launch's marker line (scripts/train.sh)
                    batches.append(record)
    except OSError:
        pass

    return batches


def load_steps(run: str) -> list[dict]:
    """The finished training steps' metrics, in step order (a step a resumed run did again: its last record)."""
    steps: dict[int, dict] = {}
    for path in sorted(glob.glob(os.path.join(run, "metrics_*.jsonl"))):
        try:
            with open(path) as file:
                for line in file:
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    data = record.get("data", record)
                    if "actor/grad_norm" in data:
                        steps[int(record.get("step", data.get("training/global_step", 0)))] = data
        except OSError:
            pass

    return [steps[step] for step in sorted(steps)]


def group_rates(batches: list[dict]) -> list[float]:
    return [record["successes"] / record["rollouts"]
            for batch in batches for record in batch.get("records", []) if record.get("rollouts")]


def success_lengths(batches: list[dict]) -> list[float]:
    return [float(length) for batch in batches for record in batch.get("records", []) for length in record["generated"]]


def unstable_rates(batches: list[dict]) -> list[float]:
    """Per batch, the share of the RoboDojo rollouts that broke the scene (the records' "unstable" counts of the
    family robodojo); batches without a RoboDojo group are skipped, records without the unstable field count 0."""
    rates = []
    for batch in batches:
        records = [r for r in batch.get("records", []) if (r.get("family") or "") == "robodojo"]
        rollouts = sum(int(r.get("rollouts", 0)) for r in records)
        if rollouts:
            rates.append(sum(int(r.get("unstable", 0)) for r in records) / rollouts)
    return rates


def mean_se(values: list[float]) -> tuple[float, float]:
    """The mean and its standard error (infinite for fewer than two values)."""
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, math.inf
    variance = sum((value - mean) ** 2 for value in values) / (n - 1)

    return mean, math.sqrt(variance / n)


def finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def check(run: str) -> tuple[list[dict], dict]:
    """The rules that fire now ({"rule", "text"}), and the numbers they were judged on."""
    batches, steps = load_batches(run), load_steps(run)
    numbers: dict = {"batch": len(batches), "steps": len(steps)}
    reasons: list[dict] = []

    def fire(rule: str, text: str) -> None:
        reasons.append({"rule": rule, "text": text})

    reference, later = batches[:BASELINE], batches[BASELINE:]
    if later and group_rates(reference):
        base, base_se = mean_se(group_rates(reference))
        numbers["success_reference"] = round(base, 4)
        for rule, window, least, z, min_drop in (
            ("success_crash", 1, 1, CRASH_Z, CRASH_DROP),
            ("success_drop_3", 3, 2, Z, MIN_DROP),
            ("success_drop_6", 6, 4, Z, MIN_DROP),
        ):
            if len(later) < least:
                continue
            rates = group_rates(later[-window:])
            if not rates:
                continue
            mean, se = mean_se(rates)
            drop, se_diff = base - mean, math.sqrt(base_se**2 + se**2)
            numbers[rule] = {"success": round(mean, 4), "drop": round(drop, 4), "se": round(se_diff, 4)}
            if drop >= max(min_drop, z * se_diff):
                fire(rule, f"success {100 * mean:.1f}% over the last {min(window, len(later))} batch(es), reference "
                           f"{100 * base:.1f}%: a drop of {100 * drop:.1f} points = {drop / se_diff:.1f} standard errors")

        base_lengths = success_lengths(reference)
        recent_lengths = success_lengths(later[-3:])
        if len(later) >= 2 and base_lengths and recent_lengths:
            ratio = (sum(recent_lengths) / len(recent_lengths)) / (sum(base_lengths) / len(base_lengths))
            numbers["length_ratio"] = round(ratio, 4)
            if ratio < LENGTH_LOW:
                fire("length_halved", f"the successes generate {ratio:.2f} x the reference's tokens")
            elif ratio > LENGTH_HIGH:
                fire("length_grew", f"the successes generate {ratio:.2f} x the reference's tokens")

    # a family's success in the training batches (verl's filter_groups avg@n per env class): the mean of the last
    # FAMILY_WINDOW steps against the first FAMILY_WINDOW steps' (an earlier run's RoboDojo went 0.57-0.71 in steps
    # 1-20 to 0.42-0.48 in 41-60 while LIBERO held, and RoboDojo-72 fell 66.7 -> 58.3)
    for family, key in FAMILY_KEYS.items():
        values = [step.get(key) for step in steps if finite(step.get(key))]
        if len(values) >= 2 * FAMILY_WINDOW:
            first, recent = sum(values[:FAMILY_WINDOW]) / FAMILY_WINDOW, sum(values[-FAMILY_WINDOW:]) / FAMILY_WINDOW
            numbers[f"family_{family}"] = {"first": round(first, 4), "recent": round(recent, 4)}
            if first - recent >= FAMILY_DROP:
                fire(f"family_{family}", f"{family} success in the training batches {recent:.2f} over the last "
                                         f"{FAMILY_WINDOW} steps, {first:.2f} over the first {FAMILY_WINDOW}: a drop of "
                                         f"{first - recent:.2f} >= {FAMILY_DROP}")

    # the share of the RoboDojo rollouts whose scene broke (a penalised failure, length_reward.py's unstable
    # penalty), the last UNSTABLE_WINDOW batches against the first
    rates = unstable_rates(batches)
    if len(rates) >= 2 * UNSTABLE_WINDOW:
        first = sum(rates[:UNSTABLE_WINDOW]) / UNSTABLE_WINDOW
        recent = sum(rates[-UNSTABLE_WINDOW:]) / UNSTABLE_WINDOW
        numbers["unstable_rate"] = {"first": round(first, 4), "recent": round(recent, 4)}
        if recent >= UNSTABLE_MIN and recent >= UNSTABLE_FACTOR * first:
            fire("unstable_rate", f"{100 * recent:.1f}% of the RoboDojo rollouts broke the scene over the last "
                                  f"{UNSTABLE_WINDOW} batches, {100 * first:.1f}% over the first {UNSTABLE_WINDOW}")

    if steps:
        last = steps[-1]
        grad, loss = last.get("actor/grad_norm"), last.get("actor/pg_loss", last.get("actor/loss"))
        numbers["grad_norm"] = grad
        if not finite(grad) or not finite(loss):
            fire("not_finite", f"gradient norm {grad!r}, loss {loss!r}")
        elif grad > GRAD_NORM:
            fire("grad_norm", f"gradient norm {grad:.3f} > {GRAD_NORM}")

        kls = [step.get(KL_KEY) for step in steps[-2:]]
        numbers["kl"] = kls
        if finite(kls[-1]) and kls[-1] > KL_ONCE:
            fire("kl", f"trainer vs replicas KL {kls[-1]:.4f} > {KL_ONCE}")
        elif len(kls) == 2 and all(finite(kl) and kl > KL_TWICE for kl in kls):
            fire("kl", f"trainer vs replicas KL {kls[0]:.4f}, {kls[1]:.4f} > {KL_TWICE} twice")

        entropies = [step.get(ENTROPY_KEY) for step in steps]
        if len(steps) >= BASELINE + 2 and all(finite(value) for value in entropies[:BASELINE] + entropies[-2:]):
            base_entropy = sum(entropies[:BASELINE]) / BASELINE
            ratios = [value / base_entropy for value in entropies[-2:]]
            numbers["entropy_ratio"] = [round(ratio, 4) for ratio in ratios]
            if all(ratio < ENTROPY_LOW for ratio in ratios):
                fire("entropy_low", f"-log p of the sampled tokens at {ratios[0]:.2f}, {ratios[1]:.2f} x the reference")
            elif all(ratio > ENTROPY_HIGH for ratio in ratios):
                fire("entropy_high", f"-log p of the sampled tokens at {ratios[0]:.2f}, {ratios[1]:.2f} x the reference")

    return reasons, numbers


def _append(run: str, record: dict) -> None:
    with open(os.path.join(run, "guard.jsonl"), "a") as file:
        file.write(json.dumps({"time": round(time.time(), 1), **record}) + "\n")


def _load_state(run: str) -> dict:
    try:
        with open(os.path.join(run, "guard_state.json")) as file:
            return json.load(file)
    except (OSError, ValueError):
        return {}


def _save_state(run: str, state: dict) -> None:
    path = os.path.join(run, "guard_state.json")
    with open(path + ".new", "w") as file:
        json.dump(state, file)
    os.replace(path + ".new", path)


def before_update() -> None:
    """Checks the rules; holds the step while <run>/HOLD exists (written here when a rule fires, or by hand)."""
    run = os.environ.get(VARIABLE)
    if not run:
        return
    hold = os.path.join(run, "HOLD")
    fired: list[dict] = []
    batch = 0
    try:
        reasons, numbers = check(run)
        batch = numbers["batch"]
        muted = _load_state(run).get("muted", {})
        fired = [reason for reason in reasons if muted.get(reason["rule"], 0) < batch]
        _append(run, {"batch": batch, "numbers": numbers, "fired": [reason["rule"] for reason in fired],
                      "quiet": [reason["rule"] for reason in reasons if reason not in fired]})
        if fired:
            with open(hold + ".new", "w") as file:
                json.dump({"time": round(time.time(), 1), "batch": batch, "reasons": fired, "numbers": numbers,
                           "how": "rm this file: the step goes on and these rules stay quiet for "
                                  f"{COOLDOWN} batches; or stop the run and restart it from a checkpoint"}, file, indent=1)
            os.replace(hold + ".new", hold)
    except Exception as error:  # the guard never fails a step
        try:
            _append(run, {"error": repr(error)})
        except OSError:
            pass
    if not os.path.exists(hold):
        return

    started = time.time()
    while os.path.exists(hold):
        time.sleep(POLL_S)
    try:
        state = _load_state(run)
        for reason in fired:
            state.setdefault("muted", {})[reason["rule"]] = batch + COOLDOWN
        _save_state(run, state)
        _append(run, {"batch": batch, "released_after_s": round(time.time() - started, 1),
                      "rules": [reason["rule"] for reason in fired]})
    except Exception:
        pass
