"""Picture cards of a LIBERO scene's objects for the first prompt: per object one small image with two views, how the
fixed camera sees it (cut from the agentview frame the model gets) and how it looks from straight above, as the
wrist camera will see it (rendered by a camera placed over the object, turned like the wrist camera at yaw 0, so
+x is up and +y is right in it).

The top views need the arm out of the way and a camera where there is none: the scene is changed for them (the arm
folded back, a camera's pose overwritten). Call scene_cards only on a scene that is dropped afterwards, after its
frames were taken: PEAR's LIBERO env classes open a fresh scene for every call, so the episode itself never sees it.
"""
from __future__ import annotations

import math
import re
from typing import Any

VIEW_SIDE = 124  # one view's longer side on the card, pixels
CARD_SIZE = (256, 128)  # the model's processor gives an image of up to 256 x 256 pixels 64 tokens
MARGIN = 0.18  # of the object's larger side, around its box
MIN_VISIBLE_PIXELS = 40
NOT_AN_OBJECT = re.compile(r"table|floor|wall")
MJ_OBJ_GEOM = 5
TOP_CAMERA = "robot0_eye_in_hand"  # the camera whose pose is overwritten for the top views (its field of view kept)
BACKGROUND = (128, 128, 128)


def _geoms_by_object(model: Any, things: dict[str, Any]) -> dict[str, list[int]]:
    children: dict[int, list[int]] = {}
    for body in range(model.nbody):
        children.setdefault(int(model.body_parentid[body]), []).append(body)
    geoms: dict[str, list[int]] = {}
    for key, thing in things.items():
        pending, bodies = [model.body_name2id(thing.root_body)], set()
        while pending:
            body = pending.pop()
            if body not in bodies:
                bodies.add(body)
                pending += children.get(body, [])
        geoms[key] = [geom for geom in range(model.ngeom) if int(model.geom_bodyid[geom]) in bodies]

    return geoms


def _crop(frame: Any, mask: Any, side: int) -> Any:
    """The part of ``frame`` around ``mask`` with a margin, its longer side scaled to ``side`` (None: not in view)."""
    import numpy as np
    from PIL import Image

    if int(mask.sum()) < MIN_VISIBLE_PIXELS:
        return None
    rows, columns = np.where(mask)
    left, top, right, bottom = int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1
    margin = int(MARGIN * max(right - left, bottom - top)) + 3
    height, width = mask.shape
    box = (max(0, left - margin), max(0, top - margin), min(width, right + margin), min(height, bottom + margin))
    crop = Image.fromarray(frame).crop(box)
    scale = side / max(crop.size)

    return crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.LANCZOS)


def scene_cards(env: Any, observation: dict[str, Any], names: dict[str, str]) -> list[dict[str, Any]]:
    """{"name", "image"} per object of the open scene (``names``: its key -> the name to show); the image is None
    when neither view shows the object. Changes the scene: see the module's text."""
    import numpy as np
    from PIL import Image

    scene = env.scene
    sim, task = scene.sim, scene.env
    model, data = sim.model, sim.data
    side = env.FRAME_SIZE
    things = {**getattr(task, "objects_dict", {}), **getattr(task, "fixtures_dict", {})}
    things = {key: thing for key, thing in things.items() if key in names}
    geoms_by_object = _geoms_by_object(model, things)

    def owners(segmentation: Any) -> Any:
        segmentation = np.asarray(segmentation)[::-1, ::-1]
        return np.where(segmentation[..., 0] == MJ_OBJ_GEOM, segmentation[..., 1], -1)

    # the side views: from the agentview frame the model sees
    agent_frame = np.ascontiguousarray(observation[env.OBSERVATION_KEY_BY_CAMERA["agentview"]][::-1, ::-1], dtype=np.uint8)
    agent_owner = owners(sim.render(camera_name="agentview", width=side, height=side, segmentation=True))
    side_views = {key: _crop(agent_frame, np.isin(agent_owner, geoms), VIEW_SIDE) for key, geoms in geoms_by_object.items()}

    # the arm out of the table's airspace: its first joint turned to point backward (the scene is dropped afterwards)
    robot = scene.robots[0]
    data.qpos[robot._ref_joint_pos_indexes[0]] = 2.8
    sim.forward()

    camera = model.camera_name2id(TOP_CAMERA)
    base = model.body_name2id("robot0_base")
    base_rot = data.body_xmat[base].reshape(3, 3).copy()
    # the wrist camera's orientation with the gripper straight down at yaw 0, in the arm's frame: the true image's
    # right is -y, its up +x, the camera looks down (the frame the model sees is that image mirrored: right is +y)
    looking_down = base_rot @ np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    half_angle = math.radians(float(model.cam_fovy[camera])) / 2
    top_views = {}
    for key, geoms in geoms_by_object.items():
        if not geoms:
            top_views[key] = None
            continue
        centres = np.array([data.geom_xpos[geom] for geom in geoms])
        radii = np.array([float(model.geom_rbound[geom]) for geom in geoms])
        low, high = (centres - radii[:, None]).min(axis=0), (centres + radii[:, None]).max(axis=0)
        centre = (low + high) / 2
        reach = max(0.03, float(max(high[0] - low[0], high[1] - low[1])) / 2)
        data.cam_xpos[camera] = [centre[0], centre[1], high[2] + 1.35 * reach / math.tan(half_angle)]
        data.cam_xmat[camera] = looking_down.reshape(-1)
        frame = np.ascontiguousarray(
            np.asarray(sim.render(camera_name=TOP_CAMERA, width=side, height=side))[::-1, ::-1], dtype=np.uint8
        )
        owner = owners(sim.render(camera_name=TOP_CAMERA, width=side, height=side, segmentation=True))
        top_views[key] = _crop(frame, np.isin(owner, geoms), VIEW_SIDE)

    cards = []
    for key in things:
        views = [side_views[key], top_views[key]]
        if all(view is None for view in views):
            cards.append({"name": names[key], "image": None})
            continue
        card = Image.new("RGB", CARD_SIZE, BACKGROUND)
        for index, view in enumerate(views):
            if view is not None:
                left = index * CARD_SIZE[0] // 2 + (CARD_SIZE[0] // 2 - view.width) // 2
                card.paste(view, (left, (CARD_SIZE[1] - view.height) // 2))
        cards.append({"name": names[key], "image": card})

    return cards


# ---- RoboDojo: cards from a library rendered once per asset (the Apps run on remote Isaac machines) ----
#
# A RoboDojo layout spawns its objects from the task config's categories (general_pickup: one target of ~74
# categories plus 10 clutter objects of Clutter/clutter.yml; align_blocks: one triangular_prism and three cubes),
# chosen at the official env's reset. The scene's objects are therefore known only inside the App, but every object
# is one asset of a finite library ({OBJECTS_PATH}/{type}/{category}/{index:05d}/object.usdz). So the cards are
# rendered ONCE per asset (build_robodojo_cards.py, in an App on a render machine: the asset alone on the table, as
# the head camera sees it and from straight above), kept as <library>/<type>/<category>/<index>.png in LIBERO's card
# format, and an episode's first result lists its scene's objects (robodojo_scene_objects, inside the App) so that
# the tool shows the cards of exactly those objects, each episode its own set.

ROBODOJO_CARDS_VARIABLE = "PEAR_ROBODOJO_CARDS"  # the library's directory; without it the names alone are shown


def robodojo_managers(official_env: Any) -> tuple[Any, Any]:
    """(layout manager, camera manager) of the open official env, found by their methods on the env, its unwrapped env
    and its scene manager (RoboDojo: TaskEnv.scene_manager.layout_manager, TaskEnv.camera_manager); None when absent."""
    layout = camera = None
    owners = [official_env, getattr(official_env, "unwrapped", None), getattr(official_env, "scene_manager", None),
              getattr(official_env, "scene", None)]
    for owner in owners:
        if owner is None:
            continue
        for attribute in dir(owner):
            if attribute.startswith("__"):
                continue
            try:
                candidate = getattr(owner, attribute)
            except Exception:  # noqa: BLE001  (a property that needs a state this env is not in)
                continue
            if layout is None and hasattr(candidate, "get_layout_records") and hasattr(candidate, "object_records_by_type"):
                layout = candidate
            if camera is None and hasattr(candidate, "get_camera_intrinsics") and hasattr(candidate, "cameras"):
                camera = candidate
    return layout, camera


def robodojo_scene_objects(official_env: Any) -> list[dict[str, Any]]:
    """The objects of the open RoboDojo scene: {"name", "asset", "label"} per spawned object, from the official env's
    layout manager (its records: config label, category, model index; instance names <category>_<index>_<id>).
    Rooms, tables, grounds and lights are not objects. Empty when the manager cannot be found."""
    manager, _ = robodojo_managers(official_env)
    if manager is None:
        return []
    objects: list[dict[str, Any]] = []
    for object_type, records in getattr(manager, "object_records_by_type", {}).items():
        per_env = getattr(records, "layout_records_by_env", None) or []
        env_records = per_env[0] if per_env else []
        for record in env_records or []:
            config = record.get("config", record) if isinstance(record, dict) else {}
            category = str(record.get("category") or config.get("category") or config.get("name") or "").strip()
            index = record.get("model_idx", record.get("index", config.get("index")))
            if isinstance(index, (list, tuple)):
                index = index[0] if index else None
            instance = str(record.get("inst_name") or record.get("instance_name") or "")
            parts = instance.rsplit("_", 2)  # the layout manager names an instance <category>_<model index>_<id>
            if not category and len(parts) == 3:
                category = parts[0]
            if not category:
                continue
            if index is None and len(parts) == 3 and parts[1].isdigit():
                index = int(parts[1])  # the record names no model index: the instance name carries it
            try:
                index = int(index)
            except (TypeError, ValueError):
                index = 0
            label = str(config.get("label") or record.get("label") or "")
            objects.append({"name": category.replace("_", " "), "asset": f"{object_type}/{category}/{index:05d}",
                            "label": label, "instance": instance,
                            "prim_path": str(record.get("prim_path") or config.get("prim_path") or "")})

    return objects


def robodojo_cards(scene_objects: list[dict[str, Any]], library: str | None = None) -> list[dict[str, Any]]:
    """{"name", "image"} per object of ``scene_objects`` (robodojo_scene_objects), the image from the library
    (<library>/<asset>.png, else <library>/<type>/<category>.png for any index), None when the library has no card.
    The target of a pickup is named first. Objects of one category appear once with a count."""
    import os

    from PIL import Image

    library = library or os.environ.get(ROBODOJO_CARDS_VARIABLE, "")
    ordered = sorted(scene_objects, key=lambda item: (item.get("label") != "target", item["name"]))
    cards: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for item in ordered:
        if item["name"] in seen:
            seen[item["name"]] += 1
            continue
        seen[item["name"]] = 1
        image = None
        if library:
            object_type, category, _ = item["asset"].split("/")
            for path in (f"{library}/{item['asset']}.png", f"{library}/{object_type}/{category}.png"):
                if os.path.exists(path):
                    image = Image.open(path).convert("RGB")
                    if image.size != CARD_SIZE:
                        image = image.resize(CARD_SIZE)
                    break
        cards.append({"name": item["name"], "image": image, "label": item.get("label", "")})
    for card in cards:
        if seen[card["name"]] > 1:
            card["name"] = f"{card['name']} (x{seen[card['name']]})"

    return cards


# ---- RoboDojo live cards: the scene's objects cut from the head camera's first frame (per episode, exactly the
# objects of this scene, like LIBERO's cards), from each object prim's world bounds projected into the camera.
HEAD_CAMERA_KEY = "cam_head"
LIVE_CONTEXT_MARGIN = 0.6  # of the object's larger side, around its box: the left view (the object where it stands)
LIVE_CLOSE_MARGIN = 0.1  # the right view (the close-up)
LIVE_MIN_SIDE = 6  # pixels: a smaller box is not a view


def robodojo_world_boxes(official_env: Any, objects: list[dict[str, Any]]) -> dict[str, Any]:
    """instance -> the world-aligned bounding box (min xyz, max xyz) of the object's prim from the USD stage, None when
    the prim is not there or has no extent. Runs in the App (pxr, omni.usd)."""
    import omni.usd
    from pxr import Usd, UsdGeom

    stage = omni.usd.get_context().get_stage()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
                              useExtentsHint=True)
    boxes: dict[str, Any] = {}
    debug = _DEBUG.get("world")
    for item in objects:
        boxes[item["instance"]] = None
        path = item.get("prim_path")
        if not path:
            if debug is not None:
                debug[item["instance"]] = "record has no prim_path"
            continue
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            if debug is not None:
                debug[item["instance"]] = f"no prim at {path}"
            continue
        extent = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if extent.IsEmpty():
            if debug is not None:
                debug[item["instance"]] = f"empty extent at {path} (type {prim.GetTypeName()}, children {len(prim.GetChildren())})"
            continue
        low, high = extent.GetMin(), extent.GetMax()
        boxes[item["instance"]] = ([float(low[i]) for i in range(3)], [float(high[i]) for i in range(3)])
    return boxes


def robodojo_projector(camera_manager: Any, camera_key: str = HEAD_CAMERA_KEY):
    """(project, resolution): project maps world points (N x 3) to pixels (N x 2) of the camera's own resolution
    (width, height), None for points behind it. Isaac's Camera does it itself when it can; else the manager's
    intrinsics and camera-to-world pose (Isaac's world convention: the camera looks along +x, +y left, +z up)."""
    import numpy as np

    names = list(camera_manager.camera_names[0])
    cam_id = names.index(camera_key)
    camera = camera_manager.cameras[0][cam_id]
    resolution = None
    for getter in ("get_resolution",):
        if callable(getattr(camera, getter, None)):
            try:
                resolution = tuple(int(v) for v in getattr(camera, getter)())
            except Exception:  # noqa: BLE001
                resolution = None
    intrinsics = np.asarray(camera_manager.get_camera_intrinsics(cam_id, 0), dtype=float)
    if resolution is None and intrinsics[0, 2] > 1:
        resolution = (int(round(intrinsics[0, 2] * 2)), int(round(intrinsics[1, 2] * 2)))
    method = getattr(camera, "get_image_coords_from_world_points", None)
    view_ros = getattr(camera, "get_view_matrix_ros", None)  # world -> camera, ROS axes (+z forward): the depth test
    if callable(method):
        def project(points, debug=None):
            points = np.asarray(points, dtype=np.float64)
            try:
                if callable(view_ros):
                    view = np.asarray(view_ros(), dtype=float)
                    depth = (view[:3, :3] @ points.T + view[:3, 3:4])[2]
                    if debug is not None:
                        debug["depth_ros"] = [round(float(d), 3) for d in depth]
                    if (depth <= 1e-3).any():  # a corner behind the camera: no box
                        if debug is not None:
                            debug["why"] = "behind the camera (ROS view matrix depth <= 0)"
                        return None
                # Isaac Sim 6.1's Camera wants a tensor here (its 5.x took arrays): tensor first, array as the fallback
                try:
                    import torch

                    raw = method(torch.as_tensor(points, dtype=torch.float32))
                except Exception:  # noqa: BLE001
                    raw = method(points)
                if hasattr(raw, "detach"):
                    raw = raw.detach().cpu().numpy()
                pixels = np.asarray(raw, dtype=float)
                if debug is not None:
                    debug["pixels_raw"] = [[round(float(v), 1) for v in row[:2]] for row in pixels[:8]]
            except Exception as error:  # noqa: BLE001
                if debug is not None:
                    debug["why"] = f"camera method failed: {error!r}"
                return None
            if pixels.ndim == 2 and pixels.shape[1] >= 2 and np.isfinite(pixels).all():
                return pixels[:, :2]
            if debug is not None:
                debug["why"] = f"pixels shape {pixels.shape} or non-finite"
            return None
        return project, resolution
    to_world = np.asarray(camera_manager.get_camera_extrinsics(cam_id, 0), dtype=float)
    to_camera = np.linalg.inv(to_world)

    def project(points, debug=None):
        local = (to_camera[:3, :3] @ np.asarray(points, dtype=float).T + to_camera[:3, 3:4]).T
        depth = local[:, 0]
        if debug is not None:
            debug["depth_world_x"] = [round(float(d), 3) for d in depth]
            debug["projector"] = "intrinsics/extrinsics fallback"
        if (depth <= 1e-3).any():
            if debug is not None:
                debug["why"] = "behind the camera (world +x depth <= 0)"
            return None
        u = intrinsics[0, 2] - intrinsics[0, 0] * local[:, 1] / depth
        v = intrinsics[1, 2] - intrinsics[1, 1] * local[:, 2] / depth
        return np.c_[u, v]

    return project, resolution


def robodojo_pixel_boxes(official_env: Any, objects: list[dict[str, Any]], frame_size: tuple[int, int],
                         world_boxes: dict[str, Any] | None = None) -> dict[str, Any]:
    """instance -> (x0, y0, x1, y1) in the head frame of ``frame_size`` (width, height), None when out of view."""
    import numpy as np

    _, camera_manager = robodojo_managers(official_env)
    if camera_manager is None:
        raise RuntimeError("no camera manager on the official env")
    project, resolution = robodojo_projector(camera_manager)
    world_boxes = robodojo_world_boxes(official_env, objects) if world_boxes is None else world_boxes
    width, height = frame_size
    scale = (width / resolution[0], height / resolution[1]) if resolution and resolution[0] and resolution[1] else (1.0, 1.0)
    pixel_boxes: dict[str, Any] = {}
    debug_all = _DEBUG.get("pixels")
    if debug_all is not None:
        debug_all["_camera"] = {"resolution": resolution, "frame": list(frame_size), "scale": [round(s, 3) for s in scale],
                                "camera_type": type(camera_manager.cameras[0][list(camera_manager.camera_names[0]).index(HEAD_CAMERA_KEY)]).__name__}
    for item in objects:
        pixel_boxes[item["instance"]] = None
        box = world_boxes.get(item["instance"])
        debug = {} if debug_all is not None else None
        if debug is not None:
            debug_all[item["instance"]] = debug
            debug["world_box"] = box
        if box is None:
            continue
        low, high = box
        corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
        pixels = project(corners, debug)
        if pixels is None:
            continue
        x0, y0 = pixels.min(axis=0) * scale
        x1, y1 = pixels.max(axis=0) * scale
        x0, x1 = max(0.0, x0), min(float(width), x1)
        y0, y1 = max(0.0, y0), min(float(height), y1)
        if x1 - x0 < LIVE_MIN_SIDE or y1 - y0 < LIVE_MIN_SIDE:
            if debug is not None:
                debug["why"] = f"box too small or outside after clipping: {[round(v, 1) for v in (x0, y0, x1, y1)]}"
            continue
        pixel_boxes[item["instance"]] = (int(x0), int(y0), int(round(x1)), int(round(y1)))
    return pixel_boxes


_DEBUG: dict[str, Any] = {}  # filled by robodojo_debug_begin() for the next pixel-box computation (PEAR_ASSET_DEBUG)


def robodojo_debug_begin() -> dict[str, Any]:
    """Starts collecting why each object got (or did not get) a box; returns the dict the next computation fills."""
    _DEBUG.clear()
    _DEBUG["world"] = {}
    _DEBUG["pixels"] = {}
    return _DEBUG


def _crop_box(frame: Any, box: tuple[int, int, int, int], margin: float, side: int) -> Any:
    """The frame's crop around ``box`` widened by ``margin`` of its larger side, its longer side ``side`` pixels."""
    from PIL import Image

    x0, y0, x1, y1 = box
    pad = margin * max(x1 - x0, y1 - y0)
    left, top = max(0, int(x0 - pad)), max(0, int(y0 - pad))
    right, bottom = min(frame.width, int(round(x1 + pad))), min(frame.height, int(round(y1 + pad)))
    view = frame.crop((left, top, right, bottom))
    scale = side / max(view.size)
    return view.resize((max(1, round(view.width * scale)), max(1, round(view.height * scale))), Image.LANCZOS)


def robodojo_live_cards(official_env: Any, head_frame: Any, objects: list[dict[str, Any]],
                        pixel_boxes: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """({"name", "image", "label"} per object category of ``objects``, instance -> pixel box): each card left the
    object where it stands in the head camera's frame (with its surroundings), right a close-up; the image None when
    no instance of the category is in view. The target of a pickup first; one card per category, with a count."""
    from PIL import Image

    frame = head_frame if isinstance(head_frame, Image.Image) else Image.fromarray(head_frame)
    frame = frame.convert("RGB")
    if pixel_boxes is None:
        pixel_boxes = robodojo_pixel_boxes(official_env, objects, frame.size)
    ordered = sorted(objects, key=lambda item: (item.get("label") != "target", item["name"]))
    cards: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    card_by_name: dict[str, dict[str, Any]] = {}
    for item in ordered:
        name = item["name"]
        if name in seen:
            seen[name] += 1
            card = card_by_name[name]
            box = pixel_boxes.get(item["instance"])
            if card["image"] is None and box is not None:  # the first instance in view gives the card
                card["image"] = _live_card(frame, box)
            continue
        seen[name] = 1
        box = pixel_boxes.get(item["instance"])
        card = {"name": name, "image": _live_card(frame, box) if box is not None else None, "label": item.get("label", "")}
        cards.append(card)
        card_by_name[name] = card
    for card in cards:
        if seen[card["name"]] > 1:
            card["name"] = f"{card['name']} (x{seen[card['name']]})"
    return cards, pixel_boxes


def _live_card(frame: Any, box: tuple[int, int, int, int]) -> Any:
    from PIL import Image

    card = Image.new("RGB", CARD_SIZE, BACKGROUND)
    for index, margin in enumerate((LIVE_CONTEXT_MARGIN, LIVE_CLOSE_MARGIN)):
        view = _crop_box(frame, box, margin, VIEW_SIDE)
        left = index * CARD_SIZE[0] // 2 + (CARD_SIZE[0] // 2 - view.width) // 2
        card.paste(view, (left, (CARD_SIZE[1] - view.height) // 2))
    return card


def robodojo_debug_overlay(head_frame: Any, objects: list[dict[str, Any]], pixel_boxes: dict[str, Any]) -> Any:
    """The head frame with every object's pixel box and name drawn: for checking the projection by eye."""
    from PIL import Image, ImageDraw

    frame = (head_frame if isinstance(head_frame, Image.Image) else Image.fromarray(head_frame)).convert("RGB")
    draw = ImageDraw.Draw(frame)
    for item in objects:
        box = pixel_boxes.get(item["instance"])
        if box is None:
            continue
        colour = (255, 64, 64) if item.get("label") == "target" else (64, 220, 64)
        draw.rectangle(box, outline=colour, width=2)
        draw.text((box[0] + 2, max(0, box[1] - 11)), item["name"], fill=colour)
    return frame

