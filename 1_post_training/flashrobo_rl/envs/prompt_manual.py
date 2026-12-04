"""A manual for the model, as an experiment on what shortens its reasoning: facts it otherwise re-derives every turn
are stated once, and the quantities that follow from the robot's state are computed for it each turn. PEAR as
published gives none of this, and without the variable below nothing changes.

    PEAR_MANUAL=text        the ENVIRONMENT section also gets the family's manual (fixed facts, tested grasp recipes)
    PEAR_MANUAL=turn        every user turn also gets lines computed from the robot's state: VIEW, LAST, GRIP
    PEAR_MANUAL=text+turn   both (or text,turn)
    PEAR_MANUAL=recipes     a lighter manual instead of text: the GENERAL grasp cheat-sheet (every family: LIBERO,
                            LIBERO-PRO, RoboDojo, RoboLab), principles without one simulator's numbers
    PEAR_MANUAL=recipes_libero   a LIBERO-specific cheat-sheet of an earlier run of ours (LIBERO families only)
    PEAR_MANUAL=feedback    lighter lines instead of turn: LAST and GRIP only
    PEAR_MANUAL=drawer      one more ENVIRONMENT line: how to open and close a drawer

(The scene's object names are prompt_hints' PEAR_ASSET_HINTS=names.) Only the robot's own state, the cameras' and
the table's geometry enter the lines: nothing about where the task's objects are.

The simulator process computes the lines with the scene open (surface_height, before_action, turn_facts: the result's
key "manual_lines"); the tool puts them after the state's JSON (turn_text) and the manual into the system prompt
(manual_text). The numbers of the manuals come from replays of finished episodes.
"""
from __future__ import annotations

import math
import os
import sys
from typing import Any

PARTS = ("text", "turn", "recipes", "recipes_libero", "feedback", "drawer")  # recipes(_libero), feedback: lighter text, turn
WRIST_CAMERA = "robot0_eye_in_hand"
MAX_TILT_DEG = 30.0  # beyond this the wrist camera does not look down at the table: no scale
CLOSED_ON_NOTHING_CM = 0.5  # a close that ends at this or less caught nothing (0 of 51 such closes lifted anything)
EMPTY_CM = 0.25  # a closed gripper reading this or less holds nothing (failed grasps fall to 0.1-0.2)
THIN_CM = 0.55  # up to this a closed gripper holds a thin rim or nothing (a bowl's rim reads 0.3-0.8 in a carry)
USE_AS_GIVEN = "(VIEW, LAST, GRIP are exact: use them, do not re-derive them.)"

# LIBERO and LIBERO-PRO (the same robot, cameras and objects). Heights and offsets: medians of the closes that really
# lifted the object in 600 replayed episodes (truth_analysis.py)
LIBERO_MANUAL = """\
Manual: fixed facts and tested recipes. Use them as given: do not derive, check or restate them, and do not repeat an earlier conclusion that still holds. Reason only about what is new.
- Images are 512 x 512 px; a pixel is (column, row) from the top left.
- After the state come exact lines:
  VIEW: the table top's z; the wrist image's scale on the table; the pixel that shows the table point under the gripper; the arm axes that point up and right in the wrist image. Scale and pixel change only with z, the axes only with yaw. To centre the gripper over a thing on the table, move along "right" by (its column - that column) x scale and along "up" by (that row - its row) x scale. Aim at a tall thing's base, not its top.
  LAST: whether the last action reached its targets or contact stopped it, and how far it got.
  GRIP: what the gripper holds.
- wrist image: the fingers are the two dark blocks at its lower left and right; they close along its horizontal. Whatever stays put in it while the arm moves is held.
- z: the height of the point between the finger pads; the fingertips reach 1 lower.
- gripper: any negative width change closes it fully, any positive one opens it fully (8). After a close, width is the size of what was caught; 0.4 is nothing.
- grasps that work (gripper down at yaw 0, its fingers on its +y and -y side; z above the surface the thing stands on):
  box, can, carton, bottle: centred over it, close at half its height: flat box 1, can 4.5, bbq sauce 6.5, carton 10, ketchup or dressing 11.5. A can held near its top slips.
  bowl: its rim, 4.5 to the +y or -y side of its centre, z 3 (width then reads about 1). plate: its rim, 5 to the side, z 1.7. mug: its rim, 5 to the side (small white mug: 2), z 7.5.
  wine bottle: its neck, z 12.5. moka pot: its top, z 14.5."""

# the lighter manual (part "recipes"): what the gripper does and how to grasp, nothing about the images (run manual1:
# with the VIEW line's aim point the model ended 3.5 cm off in x from its first move on and thought longer)
LIBERO_RECIPES = "\n".join(
    line for line in LIBERO_MANUAL.split("\n")
    if line.startswith(("Manual:", "- z:", "- gripper:", "- grasps", "  box,", "  bowl:", "  wine bottle:"))
)
# one more ENVIRONMENT line (part "drawer"): how a drawer is opened and closed, tested by script in the simulator
# (probe_drawer.py: top and middle drawers of both cabinets open 13 cm; a hook or pinch from above cannot work)
LIBERO_DRAWER = (
    "- drawer: its handle is a bar in front of the drawer's front (the top drawer's is 19 above the table, the middle "
    "drawer's 11.5); it cannot be hooked or pinched from above. Turn the gripper to point at the drawer's front: from "
    "straight down, a roll change of -1.57 points it toward -y, +1.57 toward +y. Bring it in front of the handle at the "
    "handle's height, move in until the handle is between the fingers, close (width then reads about 1.8), pull 13 "
    "away from the cabinet, open. To close an open drawer, push its front in with the closed gripper."
)
# The general cheat-sheet (part "recipes"): what holds for any parallel gripper on any of the four families (LIBERO's
# Franka, LIBERO-PRO's, RoboDojo's two ARX arms, RoboLab's Franka with a Robotiq gripper) - where to grasp each kind of
# object, the one way to approach, how to read the gripper's width after a close, when a grasp is held, what to do
# after a miss. No simulator's centimetres: the only numbers are the width reading's bands, which transfer (a full
# close on nothing reads at the gripper's minimum, 0 to 0.5, on every family; a thin rim a little above it). Each
# family's own facts (open width, how a close is commanded, frames) stay in its ENVIRONMENT lines. The themes come from
# the rollouts of all four families (cot_efficiency/units: misses the model argued about for thousands of tokens,
# round objects that slipped when held near their top, closes beside the object, drags instead of re-grasps).
GENERAL_RECIPES = """\
Grasping, any arm: use these as given, do not derive, check or restate them, and do not repeat an earlier conclusion that still holds. Reason only about what is new.
- where: bowls, plates, cups and mugs by the rim at one side (never the centre), a mug also by its handle; cans, bottles, jars and fruit around the body at mid-height (held near the top they slip); a bottle with a neck by the neck; boxes, blocks and cartons from above at the centre, fingers across the shorter side; long thin things across the short axis near the middle.
- how: open, point the gripper down, centre the object between the fingers in the wrist image, descend to the grasp height (a rim: just below its top), close fully, lift a few cm, check once.
- the width after a close: at or near the gripper's minimum (about 0 to 0.5) means nothing caught; a thin rim or edge reads a little above it (about 0.5 to 1.5); a body reads about its thickness. A reading falling to the minimum while lifting or carrying means it slipped out.
- held means: the object stays put between the fingers in the wrist image while the arm moves and the reading holds. One test lift settles it; decide, then move on.
- after a miss or a slip: open, re-centre, approach again. Do not drag or push the object with a closed gripper unless the task is to push."""

TEXT_PARTS = ("text", "recipes", "recipes_libero", "drawer")  # the parts that add text to the ENVIRONMENT section
FEEDBACK_NOTE = "(LAST: how the last action ended. GRIP: what the gripper holds. Both are exact: use them.)"

FAMILIES = ("libero", "libero_pro", "robodojo", "robolab")  # pear.envs.<family>.env
MANUAL_BY_FAMILY = {"libero": LIBERO_MANUAL, "libero_pro": LIBERO_MANUAL}  # "text" and "drawer": LIBERO's numbers
RECIPES_LIBERO_BY_FAMILY = {"libero": LIBERO_RECIPES, "libero_pro": LIBERO_RECIPES}  # "recipes_libero"
RECIPES_BY_FAMILY = {family: GENERAL_RECIPES for family in FAMILIES}  # "recipes": the general cheat-sheet


def parts() -> set[str]:
    # "+" separates as well as ",": a comma inside a Hydra override needs quoting
    chosen = {part for part in os.environ.get("PEAR_MANUAL", "").replace("+", ",").split(",") if part}
    if chosen - set(PARTS):
        raise ValueError(f"PEAR_MANUAL takes {', '.join(PARTS)}, not {sorted(chosen - set(PARTS))}")

    return chosen


ASSET_MODES = ("names", "crops", "cards")


def arm_settings(env: Any = None) -> tuple[set[str], str]:
    """The manual's parts and the asset mode (prompt_hints) of an episode: those of its env's ``prompt_arm`` when
    the episode file gives one, so that one run can hold several arms in one queue ("base": nothing; else names
    joined by "+", e.g. "text+turn+cards"); without one, the process's variables."""
    arm = str(getattr(env, "prompt_arm", "") or "")
    if not arm:
        return parts(), os.environ.get("PEAR_ASSET_HINTS", "")
    names = set() if arm == "base" else {name for name in arm.split("+") if name}
    if names - set(PARTS) - set(ASSET_MODES):
        raise ValueError(f"prompt_arm {arm!r}: unknown {sorted(names - set(PARTS) - set(ASSET_MODES))}")
    modes = [mode for mode in ASSET_MODES if mode in names]
    if len(modes) > 1:
        raise ValueError(f"prompt_arm {arm!r}: one of {ASSET_MODES} at most")

    return names & set(PARTS), modes[0] if modes else ""


# ---- the tool's side ----


def manual_text(env_class: type, result: dict[str, Any] | None = None) -> str:
    """What the ENVIRONMENT section gets after the family's own lines: the manual when the episode's first result
    says so (its key "manual_text", set by the simulator's side) or, for a result that does not say, when the
    process's variable has the part "text"."""
    wanted = (result or {}).get("manual_text")
    if wanted is None:
        wanted = "+".join(part for part in TEXT_PARTS if part in parts())
    if wanted is True:  # a result of the first version
        wanted = "text"
    chosen = set(wanted.split("+")) if wanted else set()
    family = env_class.__module__.split(".")[-2]
    if family not in FAMILIES:
        return ""
    text = ""
    # one manual at most, the most specific that exists for the family: LIBERO's full text, LIBERO's recipes, the
    # general cheat-sheet (a LIBERO-only part asked of another family adds nothing)
    if "text" in chosen and family in MANUAL_BY_FAMILY:
        text += "\n\n" + MANUAL_BY_FAMILY[family]
    elif "recipes_libero" in chosen and family in RECIPES_LIBERO_BY_FAMILY:
        text += "\n\n" + RECIPES_LIBERO_BY_FAMILY[family]
    elif "recipes" in chosen:
        text += "\n\n" + RECIPES_BY_FAMILY[family]
    if "drawer" in chosen and family in MANUAL_BY_FAMILY:  # with a manual: its last line; alone: one more line
        text += "\n" + LIBERO_DRAWER

    return text


def turn_text(text: str, result: dict[str, Any]) -> str:
    """A user turn's text with the result's computed lines after the state's JSON (the text as it is without them)."""
    lines = result.get("manual_lines")
    if not lines:
        return text
    state, rest = text.split("\n\n", 1)

    return state + "\n" + "\n".join(lines) + "\n\n" + rest


# ---- the simulator's side (LIBERO, LIBERO-PRO: the scene is open) ----


def _controller(env: Any) -> Any:
    return sys.modules[type(env).__module__].MotionController


def surface_height(env: Any, observation: dict[str, Any]) -> float | None:
    """The z (arm frame, cm) of the surface below the gripper at the episode's start, the table top: the median of
    rays cast straight down around the tool point. None without the part "turn"."""
    if "turn" not in arm_settings(env)[0]:
        return None
    import mujoco
    import numpy as np

    scene = env.scene
    model, data = scene.sim.model, scene.sim.data
    base_pos, base_rot = _controller(env)._base(scene)
    tool = np.array(observation["robot0_eef_pos"], dtype=np.float64)
    heights = []
    for dx in (-0.12, -0.06, 0.06, 0.12):
        for dy in (-0.12, -0.06, 0.06, 0.12):
            origin = tool + np.array([dx, dy, -0.03])
            geom = np.zeros(1, dtype=np.int32)
            distance = mujoco.mj_ray(model._model, data._data, origin, np.array([0.0, 0.0, -1.0]), None, 1, -1, geom)
            if distance >= 0:
                heights.append(float((base_rot.T @ (origin - np.array([0.0, 0.0, distance]) - base_pos))[2]) * 100.0)

    return float(np.median(heights)) if heights else 0.0


def before_action(env: Any, observation: dict[str, Any]) -> dict[str, dict[str, float]] | None:
    """The state before an action, for the line LAST (None without the part "turn")."""
    if not {"turn", "feedback"} & arm_settings(env)[0]:
        return None

    return _controller(env).state(env.scene, observation)


def turn_facts(
    env: Any,
    observation: dict[str, Any],
    surface: float | None,
    before: dict[str, dict[str, float]] | None,
    action: dict[str, Any] | None,
    outcome: str | None,
) -> dict[str, Any]:
    """The result's extra keys for the turn that shows ``observation``: "manual_lines" with the part "turn", and
    "manual_text" (whether the system prompt gets the manual) whenever an arm or a part is set; none otherwise."""
    chosen = arm_settings(env)[0]
    extras: dict[str, Any] = {}
    if chosen or getattr(env, "prompt_arm", ""):
        extras["manual_text"] = "+".join(part for part in TEXT_PARTS if part in chosen) or False
    if not {"turn", "feedback"} & chosen:
        return extras
    state = _controller(env).state(env.scene, observation)
    if "turn" in chosen:
        lines = [
            view_line(env, observation, 0.0 if surface is None else surface),
            last_line(before, state, action, outcome),
            grip_line(env, state, action),
            USE_AS_GIVEN,
        ]
    else:  # "feedback": how the last action ended and what the gripper holds, nothing about the images
        lines = [last_line(before, state, action, outcome), grip_line(env, state, action), FEEDBACK_NOTE]
    extras["manual_lines"] = [line for line in lines if line]

    return extras


def view_line(env: Any, observation: dict[str, Any], surface: float) -> str:
    import numpy as np

    scene = env.scene
    model, data = scene.sim.model, scene.sim.data
    controller = _controller(env)
    base_pos, base_rot = controller._base(scene)
    camera = model.camera_name2id(WRIST_CAMERA)
    side = float(env.FRAME_SIZE)
    focal = side / 2 / math.tan(math.radians(float(model.cam_fovy[camera])) / 2)
    position = base_rot.T @ (data.cam_xpos[camera] - base_pos) * 100.0
    rotation = base_rot.T @ data.cam_xmat[camera].reshape(3, 3)  # columns: the true image's right, its up, backward
    table = f"VIEW: table z {surface + 0.0:.1f} | "
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(rotation[2, 2])))))
    if tilt > MAX_TILT_DEG or position[2] - surface < 2.0:
        return table + f"wrist camera tilted {tilt:.0f} degrees from straight down: no scale now"

    def pixel(point: Any) -> Any:
        offset = rotation.T @ (np.asarray(point, dtype=np.float64) - position)
        # the frame the model sees is the true image mirrored left-right (the raw render turned by 180 degrees)
        return np.array([side / 2 - focal * offset[0] / -offset[2], side / 2 - focal * offset[1] / -offset[2]])

    quantities = controller._measured_quantities(scene, observation)
    under = np.array([quantities["x"], quantities["y"], surface])
    here = pixel(under)
    pixels_per_cm = np.column_stack([pixel(under + [1.0, 0.0, 0.0]) - here, pixel(under + [0.0, 1.0, 0.0]) - here])
    cm_per_pixel = np.linalg.inv(pixels_per_cm)  # columns: one pixel to the right, one pixel down, in arm x, y
    scale = 1.0 / math.sqrt(abs(float(np.linalg.det(pixels_per_cm))))
    in_frame = 0 <= here[0] < side and 0 <= here[1] < side
    spot = f"({here[0]:.0f}, {here[1]:.0f})" if in_frame else "outside the image"

    return (
        table + f"wrist 1 px = {scale:.3f} cm | under-gripper pixel {spot} | "
        f"up {_axis(-cm_per_pixel[:, 1])}, right {_axis(cm_per_pixel[:, 0])}"
    )


def _axis(direction: Any) -> str:
    """A direction on the table in words: the arm axis it points along, or its two parts when it lies between."""
    x, y = (float(value) for value in direction)
    norm = math.hypot(x, y)
    x, y = x / norm, y / norm
    if abs(x) >= 0.985:
        return "+x" if x > 0 else "-x"
    if abs(y) >= 0.985:
        return "+y" if y > 0 else "-y"

    return f"{x:+.2f} x {y:+.2f} y"


def last_line(
    before: dict[str, dict[str, float]] | None,
    state: dict[str, dict[str, float]],
    action: dict[str, Any] | None,
    outcome: str | None,
) -> str | None:
    if action is None or before is None or outcome is None:
        return None
    if outcome == "reached":
        return "LAST: reached"
    if outcome != "stopped":
        return f"LAST: {outcome}"
    short = []
    for quantity, change in action["arm"].items():
        change = float(change)
        if change == 0.0:
            continue
        went = state["arm"][quantity] - before["arm"][quantity]
        is_angle = quantity in ("roll", "pitch", "yaw")
        if is_angle:
            went = math.remainder(went, 2 * math.pi)
        if abs(change - went) > (0.05 if is_angle else 0.5):
            digits = 2 if is_angle else 1
            short.append(f"{quantity} {went + 0.0:+.{digits}f} of {change:+.{digits}f}")

    return "LAST: stopped by contact" + (", " + ", ".join(short) if short else "")


def grip_line(env: Any, state: dict[str, dict[str, float]], action: dict[str, Any] | None) -> str:
    width = float(state["gripper"]["width"])
    change = float(action["gripper"]["width"]) if action else 0.0
    is_closed = float(env.scene.robots[0].gripper.current_action[0]) < 0.0  # the command: -1 closed .. 1 open
    if change < 0.0:
        if width <= CLOSED_ON_NOTHING_CM:
            return "GRIP: closed on nothing"
        return f"GRIP: closed on something {width:.1f} wide"
    if change > 0.0 or not is_closed:
        return "GRIP: open"
    if width <= EMPTY_CM:
        return "GRIP: closed, nothing held"
    if width <= THIN_CM:
        return f"GRIP: closed, width {width:.1f}: empty or only a thin rim held"

    return f"GRIP: holding something {width:.1f} wide"
