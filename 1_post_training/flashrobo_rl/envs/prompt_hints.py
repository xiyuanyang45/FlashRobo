"""Extra facts for the first prompt of a LIBERO or LIBERO-PRO episode: an experiment on what shortens the model's
reasoning. PEAR as published gives none of them, and without the variables below nothing changes.

    PEAR_ASSET_HINTS=names   the first user turn also lists the scene's objects by name
    PEAR_ASSET_HINTS=crops   ... and shows a close-up of each, cut from the first agentview frame
    PEAR_ASSET_HINTS=cards   ... and shows a card of each with two views: as agentview sees it, and from straight
                             above as the wrist camera will see it (asset_cards.py; changes the scene, so it runs last)
    PEAR_CAMERA_FACTS=1      the ENVIRONMENT section also gives the frames' size and the cameras' geometry
    PEAR_CAMERA_FACTS=wrist  ... the frames' size and the wrist camera's geometry only (not the fixed camera's pose)

The simulator process collects them with the episode's first observation (first_observation_extras: the result's
keys "assets" and "camera_facts"); the tool puts them into the prompt (asset_blocks, environment_lines).
"""
from __future__ import annotations

import math
import os
import re
from typing import Any

CROP_SIDE = 160  # a close-up's longer side, pixels (the model's processor gives any image up to 256 x 256 64 tokens)
CROP_MARGIN = 0.15  # of the object's larger side, around its box
MIN_VISIBLE_PIXELS = 40  # an object with fewer pixels in the frame counts as not in view
NOT_AN_OBJECT = re.compile(r"table|floor|wall")  # fixtures that are the scene's ground, not things to name
MJ_OBJ_GEOM = 5  # MuJoCo's object type of a geom in a segmentation render


def first_observation_extras(env: Any, observation: dict[str, Any]) -> dict[str, Any]:
    """The extra keys of the first observation's result, as the variables ask (none by default). Runs in the simulator
    process, with ``env.scene`` open."""
    extras: dict[str, Any] = {}
    from pear.envs import prompt_manual

    asset_mode = prompt_manual.arm_settings(env)[1]  # the episode's arm, else PEAR_ASSET_HINTS
    if asset_mode:
        extras["asset_mode"] = asset_mode
        if asset_mode not in ("names", "crops", "cards"):
            raise ValueError(f"PEAR_ASSET_HINTS must be names, crops or cards, not {asset_mode!r}")
    camera_mode = os.environ.get("PEAR_CAMERA_FACTS", "")
    if camera_mode:
        if camera_mode not in ("1", "wrist"):
            raise ValueError(f"PEAR_CAMERA_FACTS must be 1 or wrist, not {camera_mode!r}")
        extras["camera_facts"] = camera_facts(env)
    if asset_mode == "cards":  # last: the cards' top views move the arm and a camera of this (dropped) scene
        from pear.envs import asset_cards

        task = env.scene.env
        keys = [key for key in {**getattr(task, "objects_dict", {}), **getattr(task, "fixtures_dict", {})}
                if not NOT_AN_OBJECT.search(key)]
        extras["assets"] = asset_cards.scene_cards(env, observation, display_names(keys))
    elif asset_mode:
        extras["assets"] = scene_assets(env, observation, asset_mode == "crops")

    return extras


def robodojo_first_observation_extras(official_env: Any, observation: dict[str, Any] | None = None) -> dict[str, Any]:
    """The extra keys of a RoboDojo episode's first result, as PEAR_ASSET_HINTS asks (none by default). Runs in the
    App, with the official env open: names (the scene's objects by name) or cards: each object cut from the head
    camera's first frame (``observation``: the official observation, asset_cards.robodojo_live_cards; left where it
    stands, right a close-up), the library card (PEAR_ROBODOJO_CARDS, asset_cards.robodojo_cards) for an object out of
    view. PEAR_ASSET_DEBUG=1 adds "asset_debug": the frame with the boxes drawn. Never raises: a card problem must not
    end an episode."""
    asset_mode = os.environ.get("PEAR_ASSET_HINTS", "")
    if not asset_mode:
        return {}
    if asset_mode not in ("names", "cards"):
        raise ValueError(f"PEAR_ASSET_HINTS for RoboDojo takes names or cards, not {asset_mode!r}")
    from pear.envs import asset_cards

    extras: dict[str, Any] = {"asset_mode": asset_mode}
    try:
        objects = asset_cards.robodojo_scene_objects(official_env)
        if not objects:
            return extras
        if asset_mode != "cards":
            extras["assets"] = [{"name": card["name"], "image": None}
                                for card in asset_cards.robodojo_cards(objects, library="")]
            return extras
        frame = None
        try:
            frame = observation["vision"][asset_cards.HEAD_CAMERA_KEY]["color"]
        except (KeyError, TypeError):
            pass
        library = asset_cards.robodojo_cards(objects)  # the library's cards (images None without a library)
        if frame is not None:
            debug = asset_cards.robodojo_debug_begin() if os.environ.get("PEAR_ASSET_DEBUG") else None
            try:
                live, boxes = asset_cards.robodojo_live_cards(official_env, frame, objects)
            except Exception as error:  # noqa: BLE001
                print(f"prompt_hints: RoboDojo live cards failed, library cards instead: {error!r}", flush=True)
                live, boxes = None, {}
            if live is not None:
                by_name = {card["name"]: card for card in library}
                for card in live:
                    if card["image"] is None and by_name.get(card["name"], {}).get("image") is not None:
                        card["image"] = by_name[card["name"]]["image"]
                library = live
                extras["asset_views"] = ("left, the object where it stands as the head camera sees it, with its "
                                         "surroundings; right, a close-up of it")
                if os.environ.get("PEAR_ASSET_DEBUG"):
                    extras["asset_debug"] = asset_cards.robodojo_debug_overlay(frame, objects, boxes)
                    extras["asset_boxes"] = {item["instance"]: boxes.get(item["instance"]) for item in objects}
                    extras["asset_boxes_debug"] = debug
        extras["assets"] = library
        extras.setdefault("asset_views", ("left, as the head camera sees it; right, from straight above, as a wrist "
                                          "camera pointing down at yaw 1.57 sees it (+x up, +y left)"))
    except Exception as error:  # noqa: BLE001  (a diagnostic, in the App's log)
        print(f"prompt_hints: RoboDojo assets failed: {error!r}", flush=True)
        return {"asset_mode": asset_mode}

    return extras


def scene_assets(env: Any, observation: dict[str, Any], with_crops: bool) -> list[dict[str, Any]]:
    """The scene's objects and fixtures: {"name", "image"}; the image is a close-up cut from the agentview frame the
    model sees (None without crops, or when the object is not in view)."""
    import numpy as np
    from PIL import Image

    task, sim = env.scene.env, env.scene.sim
    model = sim.model
    things = {**getattr(task, "objects_dict", {}), **getattr(task, "fixtures_dict", {})}
    things = {key: thing for key, thing in things.items() if not NOT_AN_OBJECT.search(key)}
    names = display_names(list(things))
    if not with_crops:
        return [{"name": names[key], "image": None} for key in things]

    # each object's geoms: those of its root body and of the bodies below it
    children: dict[int, list[int]] = {}
    for body in range(model.nbody):
        children.setdefault(int(model.body_parentid[body]), []).append(body)
    owner_by_geom: dict[int, str] = {}
    for key, thing in things.items():
        pending, bodies = [model.body_name2id(thing.root_body)], set()
        while pending:
            body = pending.pop()
            if body not in bodies:
                bodies.add(body)
                pending += children.get(body, [])
        for geom in range(model.ngeom):
            if int(model.geom_bodyid[geom]) in bodies:
                owner_by_geom[geom] = key

    # the frame the model sees is the raw render turned by 180 degrees; the segmentation render likewise
    side = env.FRAME_SIZE
    frame = np.ascontiguousarray(observation[env.OBSERVATION_KEY_BY_CAMERA["agentview"]][::-1, ::-1], dtype=np.uint8)
    segmentation = np.asarray(sim.render(camera_name="agentview", width=side, height=side, segmentation=True))
    segmentation = segmentation[::-1, ::-1]
    geoms = np.where(segmentation[..., 0] == MJ_OBJ_GEOM, segmentation[..., 1], -1)

    assets = []
    for key in things:
        mask = np.isin(geoms, [geom for geom, owner in owner_by_geom.items() if owner == key])
        image = None
        if int(mask.sum()) >= MIN_VISIBLE_PIXELS:
            rows, columns = np.where(mask)
            left, top, right, bottom = int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1
            margin = int(CROP_MARGIN * max(right - left, bottom - top)) + 4
            box = (max(0, left - margin), max(0, top - margin), min(side, right + margin), min(side, bottom + margin))
            crop = Image.fromarray(frame).crop(box)
            scale = CROP_SIDE / max(crop.size)
            image = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.LANCZOS)
        assets.append({"name": names[key], "image": image})

    return assets


def display_names(keys: list[str]) -> dict[str, str]:
    """The scene's names of its objects in plain words: "akita_black_bowl_1" -> "akita black bowl", with its number
    kept only where the scene has several of the kind."""
    kinds = {key: re.sub(r"_\d+$", "", key) for key in keys}
    counts: dict[str, int] = {}
    for kind in kinds.values():
        counts[kind] = counts.get(kind, 0) + 1

    return {
        key: (key if counts[kind] > 1 else kind).replace("_", " ") for key, kind in kinds.items()
    }


def camera_facts(env: Any) -> dict[str, float]:
    """The cameras' geometry in the arm's frame (cm, degrees), read from the open scene: the frames' side, each
    camera's field of view, where the agentview camera sits and how far it looks down, and where the wrist camera
    sits relative to the point whose position the state gives (the gripper points straight down at an episode's
    start)."""
    import numpy as np

    scene = env.scene
    sim = scene.sim
    model, data = sim.model, sim.data
    base = model.body_name2id("robot0_base")  # the arm's frame is the robot base's (the controllers' _base)
    base_position, base_rotation = data.body_xpos[base].copy(), data.body_xmat[base].reshape(3, 3).copy()

    def in_arm_frame(point: Any) -> Any:
        return base_rotation.T @ (np.asarray(point) - base_position) * 100.0

    agentview, wrist = model.camera_name2id("agentview"), model.camera_name2id("robot0_eye_in_hand")
    agentview_position = in_arm_frame(data.cam_xpos[agentview])
    looks_along = base_rotation.T @ -data.cam_xmat[agentview].reshape(3, 3)[:, 2]  # a MuJoCo camera looks along -z
    tool_point = data.site_xpos[model.site_name2id(scene.robots[0].controller.eef_name)]
    wrist_offset = in_arm_frame(data.cam_xpos[wrist]) - in_arm_frame(tool_point)

    return {
        "frame_side": int(env.FRAME_SIZE),
        "agentview_fov": float(model.cam_fovy[agentview]),
        "agentview_x": float(agentview_position[0]),
        "agentview_y": float(agentview_position[1]),
        "agentview_z": float(agentview_position[2]),
        "agentview_down": float(math.degrees(math.asin(-looks_along[2]))),
        "wrist_fov": float(model.cam_fovy[wrist]),
        "wrist_ahead": float(wrist_offset[0]),
        "wrist_above": float(wrist_offset[2]),
    }


def asset_blocks(result: dict[str, Any]) -> list[dict[str, Any]]:
    """The content blocks that tell the scene's objects, for the first user turn (none without the result's assets)."""
    assets = result.get("assets")
    if not assets:
        return []
    if all(asset["image"] is None for asset in assets):
        return [{"type": "text", "text": "The objects in this scene: " + ", ".join(a["name"] for a in assets) + "."}]

    header = "The objects in this scene, each with a close-up cut from the agentview image above:"
    if result.get("asset_mode", os.environ.get("PEAR_ASSET_HINTS", "")) == "cards":
        views = result.get("asset_views") or ("left, as agentview sees it; right, from straight above, as the wrist "
                                              "camera sees it (+x up, +y right)")
        header = f"The objects in this scene. Each picture shows one twice: {views}:"
    blocks: list[dict[str, Any]] = [{"type": "text", "text": header}]
    for asset in assets:
        if asset["image"] is None:
            blocks.append({"type": "text", "text": f"[{asset['name']}] (not in view)"})
        else:
            blocks.append({"type": "text", "text": f"[{asset['name']}]"})
            blocks.append({"type": "image", "image": asset["image"]})

    return blocks


def environment_lines(result: dict[str, Any]) -> str:
    """The lines the ENVIRONMENT section gets after the family's own (empty without the result's camera facts)."""
    facts = result.get("camera_facts")
    if not facts:
        return ""

    side = facts["frame_side"]
    # pixels from the image centre per unit of tan(angle from the optical axis)
    wrist_focal = side / 2 / math.tan(math.radians(facts["wrist_fov"] / 2))
    # PEAR_CAMERA_FACTS=wrist (in the tool's process too): without the fixed camera's pose, which invites long
    # projective geometry; the frames' size and the wrist camera's scale only
    agentview = "" if os.environ.get("PEAR_CAMERA_FACTS", "") == "wrist" else (
        f"\n- agentview: its field of view is {facts['agentview_fov']:.0f} degrees; it sits at x = "
        f"{facts['agentview_x']:.0f}, y = {facts['agentview_y']:.0f}, z = {facts['agentview_z']:.0f} and looks back "
        f"toward the robot, {facts['agentview_down']:.0f} degrees below the horizontal."
    )
    return (
        f"\n- both images are {side} x {side} pixels."
        + agentview
        + f"\n- wrist: its field of view is {facts['wrist_fov']:.0f} degrees; with the gripper pointing straight down it "
        f"looks straight down from {facts['wrist_above']:.1f} above the arm's x, y, z point and "
        f"{facts['wrist_ahead']:.1f} further along +x. A point on a surface h below the camera that appears d pixels "
        f"from the image centre lies h * d / {wrist_focal:.0f} from the spot straight under the camera; the spot under "
        f"the arm's own x, y point therefore appears {facts['wrist_ahead']:.1f} * {wrist_focal:.0f} / h pixels below "
        f"the image centre, where the fingers show."
    )
