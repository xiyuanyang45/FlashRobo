"""CPU checks of flashrobo_rl/trainer/length_reward.py against the reward as the README states it (no verl needed).
    python3 tests/test_length_reward.py      (or: pytest tests/)
"""
import importlib.util
import os
import sys
from pathlib import Path

os.environ["PEAR_LENGTH_REWARD_NO_INSTALL"] = "1"
os.environ["PEAR_LENGTH_REWARD"] = ("192000:0.6:900;robodojo=2500;floor.robodojo=0.75;unstable.robodojo=-0.25;"
                                    "adapt.libero=0.5;adapt.robodojo=0.5")
_PATH = Path(__file__).resolve().parents[1] / "flashrobo_rl" / "trainer" / "length_reward.py"
_SPEC = importlib.util.spec_from_file_location("length_reward", _PATH)
lr = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(lr)

BUDGET, FLOOR = lr.settings()


def group(successes, family, lengths, turns=10, unstable=0):
    """The r of one group: ``successes`` with these generated tokens, the rest failures (``unstable`` broke the scene)."""
    module = f"pear.envs.{family}.env"
    own = [lr.trajectory_reward(True, n, turns, module) for n in lengths[:successes]]
    own += [lr.trajectory_reward(False, 0, turns, module, "unstable") for _ in range(unstable)]
    own += [0.0] * (8 - len(own))
    source = {"libero": "libero_goal", "robodojo": "align_blocks"}[family]
    return lr.group_rewards(own, ["g"] * 8, BUDGET, FLOOR, [source] * 8)


def test_settings():
    assert (BUDGET, FLOOR) == (192000.0, 0.6)
    assert lr.turn_cost_of("pear.envs.libero.env") == 900 and lr.turn_cost_of("general_pickup") == 2500
    assert lr.floor_of("libero_10") == 0.6 and lr.floor_of("align_blocks") == 0.75
    assert lr.threshold_of("libero_spatial") == 0.5 and lr.threshold_of("general_pickup") == 0.5


def test_gate():
    assert lr.gate(0.5, 0.5) == 0.0 and lr.gate(0.25, 0.5) == 0.0
    assert abs(lr.gate(0.75, 0.5) - 0.5) < 1e-12 and lr.gate(1.0, 0.5) == 1.0
    assert lr.gate(0.1, None) == 1.0


def test_all_succeed_full_length_pressure():
    lengths = [10000, 20000, 40000, 10000, 15000, 30000, 12000, 11000]
    shaped, records = group(8, "libero", lengths)
    effective = [n + 900 * 10 for n in lengths]
    for r, length in zip(shaped, effective):
        assert abs(r - max(0.6, min(effective) / length)) < 1e-6, (r, length)
    assert max(shaped) == 1.0 and records[0]["gate"] == 1.0


def test_half_succeed_no_length_pressure():
    shaped, records = group(4, "libero", [10000, 50000, 20000, 30000])
    assert shaped[:4] == [1.0] * 4 and shaped[4:] == [0.0] * 4 and records[0]["gate"] == 0.0


def test_six_of_eight_half_pressure():
    lengths = [10000, 40000, 20000, 30000, 10000, 60000]
    shaped, _ = group(6, "robodojo", lengths)
    effective = [n + 2500 * 10 for n in lengths]
    for r, length in zip(shaped[:6], effective):
        assert abs(r - (1 - 0.5 * (1 - max(0.75, min(effective) / length)))) < 1e-6
    assert min(shaped[:6]) >= 0.75


def test_unstable_failure_keeps_penalty():
    shaped, records = group(7, "robodojo", [10000] * 7, unstable=1)
    assert shaped[7] == -0.25 and records[0]["unstable"] == 1


if __name__ == "__main__":
    for name, function in list(globals().items()):
        if name.startswith("test_"):
            function()
            print("ok", name)
    sys.exit(0)
