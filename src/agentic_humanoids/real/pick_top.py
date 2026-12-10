"""Top grasp for ``pick_stand``: the hand comes down on the object palm down (``configs/real/pick_top.yaml``).

``real.pick_step.plan_pick_step`` asks :func:`top_variant` when the side grasp refuses an object; the rest of the pick
(bank motion, arm IK, lift, way back, dwell, checks, hand schedule) is the side pick's code run with
:func:`top_config`. Nothing here drives the robot, and no top grasp has been run on it.

* **Clips**: DreamControl's released ``Pick_Top_real1`` under the bank skill ``pick_top.bank_skill_id``
  (``scripts/real/build_dc_pick_bank.py``). At the contact frame the palm faces down and the fingers point forward.
* **Hand** (:func:`hand_geometry`, Unitree's URDF, not measured): the grasp's pre-shape puts the straight thumb across
  the palm, its tip 0.112 m below the wrist axis; the index and middle fingertips start 0.013 m below it and come down
  and back as they close, to at most 0.080 m. The thumb takes the object's near face, the fingers its far face.
* **Geometry** (:func:`top_grasp_geometry`): the wrist stops where the lowest hand point is
  ``gripper.table_clearance_m + pick.table_margin_m`` above the table and the open fingers are ``palm_gap_m`` above
  the object's top. The object is refused when the fingertips do not get ``min_finger_below_top_m`` below its top
  edge (too low) or when it does not fit between the thumb and the fingertips with ``min_x_tolerance_m`` on both
  sides (too wide). :func:`top_margins` gives the margins of any wrist pose; the plan records them.
* **Grasp type** (:func:`top_grasp_type`): what ``real.grasp_library.select_grasp`` chooses when that is one of
  ``grasp_types``, else the first of them; written on the schedule's grasp action.

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.real.config import load_real_config
    >>> g = top_grasp_geometry([0.45, -0.15, 0.95], 0.0, [0.10, 0.10, 0.10], 1.00, 0.90, PALM_DOWN, load_pick_top_config(), load_real_config())
    >>> g["error"], g["margins"]["tip_table_clearance_m"], g["margins"]["x_tolerance_m"], g["margins"]["finger_below_top_m"]
    (None, 0.025, 0.0052, 0.0087)
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

from agentic_humanoids.real.config import REPO_ROOT, RealConfig

__all__ = ["PALM_DOWN", "PickTopCfg", "load_pick_top_config", "hand_geometry", "footprint_chord", "top_margins",
           "top_grasp_geometry", "top_grasp_type", "top_config", "top_variant", "check_top_grasp"]

DEFAULT_CONFIG = REPO_ROOT / "configs" / "real" / "pick_top.yaml"
#: right wrist orientation of an exact top grasp: wrist x (fingers) = +x, wrist y (palm normal) = -z, wrist z = +y
PALM_DOWN = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
_MIRROR = np.array([1.0, -1.0, 1.0])


class PickTopCfg(BaseModel):
    """``configs/real/pick_top.yaml`` (units and where each number comes from: the comments there).

    Example:
        >>> t = load_pick_top_config()
        >>> t.enabled, t.bank_skill_id, t.grasp_types, len(t.finger_pad_path_m), t.closing_axis_wrist
        (True, 'pick_top_stand', ['tripod', 'pinch'], 12, [1.0, 0.0, 0.0])
    """

    model_config = ConfigDict(extra="forbid")

    config_version: int = 1
    enabled: bool
    after_side_refusals: list[str]
    bank_skill_id: str
    bank_max_distance_m: float = Field(gt=0.0)
    max_palm_tilt_deg: float = Field(gt=0.0)
    closing_axis_wrist: Annotated[list[float], Field(min_length=3, max_length=3)]
    finger_pad_path_m: list[Annotated[list[float], Field(min_length=3, max_length=3)]] = Field(min_length=2)
    thumb_pad_path_m: list[Annotated[list[float], Field(min_length=4, max_length=4)]] = Field(min_length=1)
    envelope_poses: list[str] = Field(min_length=1)
    palm_gap_m: float = Field(ge=0.0)
    min_x_tolerance_m: float = Field(ge=0.0)
    min_finger_below_top_m: float = Field(ge=0.0)
    descent_straight_m: float = Field(ge=0.0)
    descent_lead_frames: int = Field(ge=0)
    descent_rest_frames: int = Field(ge=0)
    approach_margin_m: float = Field(ge=0.0)
    approach_smooth_frames: int = Field(ge=0)
    approach_iters: int = Field(ge=1)
    approach_max_raise_m: float = Field(ge=0.0)
    shift_iters: int = Field(ge=1)
    shift_rot_weight_m: float = Field(gt=0.0)
    shift_max_pos_err_m: float = Field(gt=0.0)
    shift_max_rot_err_deg: float = Field(gt=0.0)
    grasp_tol_m: float = Field(gt=0.0)
    refine_iters: int = Field(ge=0)
    max_approach_raise_m: float = Field(ge=0.0)
    grasp_types: list[str] = Field(min_length=1)


@lru_cache(maxsize=4)
def _load(path: str) -> PickTopCfg:
    return PickTopCfg.model_validate(yaml.safe_load(Path(path).read_text()))


def load_pick_top_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> PickTopCfg:
    """Load and validate the top-grasp config (default ``configs/real/pick_top.yaml``); ``overrides`` replace keys.

    Example:
        >>> load_pick_top_config().min_x_tolerance_m, load_pick_top_config(overrides={"enabled": False}).enabled
        (0.003, False)
    """
    cfg = _load(str(path or DEFAULT_CONFIG))
    return PickTopCfg.model_validate({**cfg.model_dump(), **overrides}) if overrides else cfg


@lru_cache(maxsize=1)
def _right_hand() -> Any:
    from agentic_humanoids.real.hand_model import load_hand_model

    return load_hand_model().hands["right"]


def hand_geometry(top: PickTopCfg, side: str = "right") -> dict[str, np.ndarray]:
    """The hand's points for a top grasp in the ``<side>_wrist_yaw_link`` frame (the left hand is the mirror image):
    ``axis`` (closing axis, unit), ``thumb`` (tip of the straight thumb across the palm), ``path`` (index/middle
    fingertip midpoint while closing, up to its lowest point), ``palm`` (open fingertips and palm centre: what must
    stay above the object's top), ``points`` (envelope of the table check: fingertips of ``envelope_poses``, the
    finger path at each finger, the bending thumb's path, the palm centre) and ``origin`` (rubber-hand origin, what
    API-1 aims). Fingertips and palm are read from ``configs/real/inspire_hand_model.yaml``.

    Example:
        >>> h = hand_geometry(load_pick_top_config())
        >>> np.round(h["thumb"], 3).tolist(), h["path"].shape, h["points"].shape, round(float(h["points"][:, 1].max()), 4)
        ([0.167, 0.112, 0.04], (12, 3), (71, 3), 0.1123)
        >>> bool(hand_geometry(load_pick_top_config(), "left")["thumb"][1] < 0)
        True
    """
    from agentic_humanoids.adapter.fk import RUBBER_HAND_OFFSET

    hm = _right_hand()
    s = _MIRROR if side == "left" else np.ones(3)
    axis = np.asarray(top.closing_axis_wrist, float)
    op = hm.poses["open"].fingertips_m
    lat = 0.5 * (op["index"][2] + op["middle"][2])
    path = np.array([[x, y, lat] for _, x, y in top.finger_pad_path_m])
    path = path[: int(np.argmax(path[:, 1])) + 1]
    pts = [list(v) for p in top.envelope_poses for v in hm.poses[p].fingertips_m.values()] + [list(hm.palm_centre_m)]
    pts += [[x, y, op[f][2]] for f in ("index", "middle", "ring", "little") for _, x, y in top.finger_pad_path_m]
    pts += [row[1:] for row in top.thumb_pad_path_m]
    palm = [op["index"], op["middle"], op["ring"], op["little"], hm.palm_centre_m]
    return {"axis": axis / np.linalg.norm(axis) * s, "palm_normal": np.array([0.0, 1.0, 0.0]) * s, "thumb": np.asarray(hm.poses["open_opposed"].fingertips_m["thumb"]) * s,
            "path": path * s, "palm": np.asarray(palm, float) * s, "points": np.asarray(pts, float) * s,
            "origin": np.asarray(RUBBER_HAND_OFFSET[side], float)}  # fmt: skip


def footprint_chord(extents: Any, yaw_rad: float | None, direction: Any) -> float:
    """Thickness of a box's footprint along a horizontal ``direction``, through its centre: the distance between
    the two faces a thumb and a finger coming in along that direction meet.

    Example:
        >>> footprint_chord([0.10, 0.06, 0.05], 0.0, [1, 0]), footprint_chord([0.10, 0.06, 0.05], np.pi / 2, [1, 0])
        (0.1, 0.06)
        >>> round(footprint_chord([0.10, 0.10, 0.10], np.radians(2.0), [1, 0]), 5)
        0.10006
    """
    ex, ey = float(extents[0]), float(extents[1])
    yaw = 0.0 if yaw_rad is None else float(yaw_rad)
    d = np.asarray(direction, float)[:2]
    d = d / np.linalg.norm(d)
    c, s = abs(d @ [np.cos(yaw), np.sin(yaw)]), abs(d @ [-np.sin(yaw), np.cos(yaw)])
    return float(min(ex / max(c, 1e-9), ey / max(s, 1e-9)))


def _frame(R: np.ndarray, hg: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
    """Horizontal closing direction, horizontal direction across it, and the palm's tilt from straight down (deg)."""
    a = (R @ hg["axis"]) * [1.0, 1.0, 0.0]
    a = a / np.linalg.norm(a)
    tilt = float(np.degrees(np.arccos(np.clip(-(R @ hg["palm_normal"])[2], -1.0, 1.0))))
    return a, np.cross([0.0, 0.0, 1.0], a), tilt


def _coords(P: np.ndarray, R: np.ndarray, a: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wrist-frame points -> (along the closing direction, below the wrist origin, across) for wrist rotation ``R``."""
    v = np.atleast_2d(P) @ R.T
    return v @ a, -v[:, 2], v @ lat


def top_margins(wrist_pos: Any, R_wrist: Any, center: Any, yaw_rad: float | None, extents: Any, top_z: float,
                table_z: float | None, top: PickTopCfg, side: str = "right") -> dict[str, Any]:  # fmt: skip
    """Margins of a top grasp with the wrist (``<side>_wrist_yaw_link`` origin) at ``wrist_pos`` with rotation
    ``R_wrist``, for a box on a table (motion frame, metres):

    * ``thumb_gap_m``: the object's near face ahead of the straight thumb's tip;
    * ``finger_pass_gap_m``: the far face short of where the fingertips are when they come down to the level of its
      top edge; ``x_tolerance_m`` is the smaller of the two: how far the object may be nearer or farther than planned;
    * ``finger_below_top_m``: how far below the top edge the fingertips meet the far face;
    * ``palm_gap_m``: open fingers and palm above the top; ``tip_table_clearance_m``: lowest hand point above the
      table (None without a table); ``side_offset_m``: object centre off the thumb / finger line, across the hand;
    * ``palm_tilt_deg``, ``width_m`` (:func:`footprint_chord` along the hand) and ``wrist_above_top_m``.

    Example (the wrist 0.137 m above the table, the cube's centre 0.222 m ahead of it):
        >>> m = top_margins([0.228, -0.181, 1.037], PALM_DOWN, [0.45, -0.15, 0.95], 0.0, [0.1, 0.1, 0.1], 1.0, 0.9, load_pick_top_config())
        >>> m["thumb_gap_m"], m["finger_pass_gap_m"], m["finger_below_top_m"], m["tip_table_clearance_m"], m["palm_gap_m"]
        (0.0052, 0.0054, 0.009, 0.0247, 0.0232)
    """
    hg = hand_geometry(top, side)
    R, p, c = np.asarray(R_wrist, float), np.asarray(wrist_pos, float), np.asarray(center, float)
    a, lat, tilt = _frame(R, hg)
    w = footprint_chord(extents, yaw_rad, a)
    (ut,), _, (lt,) = _coords(hg["thumb"], R, a, lat)
    up, dp, lp = _coords(hg["path"], R, a, lat)
    depth_top = float(p[2] - top_z)
    near, far = float((c - p) @ a) - w / 2, float((c - p) @ a) + w / 2
    reach = float(np.interp(far, up[::-1], dp[::-1]))  # fingertip depth where it meets the far face
    out = {"width_m": w, "thumb_gap_m": near - ut, "finger_pass_gap_m": float(np.interp(depth_top, dp, up)) - far,
           "finger_below_top_m": reach - depth_top, "palm_gap_m": depth_top - float(_coords(hg["palm"], R, a, lat)[1].max()),
           "tip_table_clearance_m": None if table_z is None else float(p[2] - _coords(hg["points"], R, a, lat)[1].max() - table_z),
           "side_offset_m": float((c - p) @ lat) - 0.5 * (lt + float(lp.mean())), "palm_tilt_deg": tilt,
           "wrist_above_top_m": depth_top}  # fmt: skip
    out["x_tolerance_m"] = min(out["thumb_gap_m"], out["finger_pass_gap_m"])
    return {k: None if v is None else round(float(v), 4 if k != "palm_tilt_deg" else 2) for k, v in out.items()}


def top_grasp_geometry(center: Any, yaw_rad: float | None, extents: Any, top_z: float, table_z: float | None,
                       R_wrist: Any, top: PickTopCfg, cfg: RealConfig, side: str = "right") -> dict[str, Any]:  # fmt: skip
    """Grasp point and hand target of a top grasp, given the wrist orientation ``R_wrist`` at the contact frame.

    Same keys as ``real.pick.grasp_geometry``: ``grasp_point`` (the object's centre in xy, at the height where the
    fingertips meet its far face), ``hand_target`` (rubber-hand origin), ``width_m`` (:func:`footprint_chord` along
    the hand), ``min_grasp_z_m`` (grasp point height that keeps the hand clear of the table), ``raised_m`` (grasp
    point above the object's centre) and ``error``: None, or ``{"reason": "object_too_low" | "object_too_wide" |
    "wrist_not_palm_down", "message": ...}``. Also ``offset`` (the hand point put on the grasp point, right
    ``*_wrist_yaw_link`` frame: ``gripper.grasp_center_offset_m`` of :func:`top_config`), ``wrist`` (wrist origin) and
    ``margins`` (:func:`top_margins` of that wrist pose).

    Example (cubes on a table at 0.90 m; 0.10 m fits, 0.05 m is too low, 0.12 m too wide):
        >>> from agentic_humanoids.real.config import load_real_config
        >>> top, cfg = load_pick_top_config(), load_real_config()
        >>> g = top_grasp_geometry([0.45, -0.15, 0.95], 0.0, [0.10, 0.10, 0.10], 1.00, 0.90, PALM_DOWN, top, cfg)
        >>> np.round(g["grasp_point"], 3).tolist(), np.round(g["hand_target"], 3).tolist(), g["width_m"], g["error"]
        ([0.45, -0.15, 0.991], [0.27, -0.181, 1.04], 0.1, None)
        >>> [top_grasp_geometry([0.45, -0.15, 0.90 + s / 2], 0.0, [s, s, s], 0.90 + s, 0.90, PALM_DOWN, top, cfg)["error"]["reason"]
        ...  for s in (0.05, 0.12)]
        ['object_too_low', 'object_too_wide']
    """
    hg = hand_geometry(top, side)
    R, c = np.asarray(R_wrist, float), np.asarray(center, float)
    a, lat, tilt = _frame(R, hg)
    w = footprint_chord(extents, yaw_rad, a)
    (ut,), _, (lt,) = _coords(hg["thumb"], R, a, lat)
    up, dp, lp = _coords(hg["path"], R, a, lat)
    clear = cfg.gripper.table_clearance_m + cfg.pick.table_margin_m
    drop = float(_coords(hg["points"], R, a, lat)[1].max())  # lowest hand point below the wrist origin
    z_w = float(top_z) + float(_coords(hg["palm"], R, a, lat)[1].max()) + top.palm_gap_m
    if table_z is not None:
        z_w = max(z_w, float(table_z) + clear + drop)
    depth_top = z_w - float(top_z)
    deep = min(depth_top + top.min_finger_below_top_m, float(dp[-1]))
    # near face: same distance to the thumb as from the far face to the fingertips passing the top edge, but no
    # farther from the thumb than leaves the fingertips min_finger_below_top_m of the far face
    near = min(0.5 * (ut + float(np.interp(depth_top, dp, up)) - w), float(np.interp(deep, dp, up)) - w)
    reach = float(np.interp(near + w, up[::-1], dp[::-1]))
    v = (near + w / 2) * a - reach * np.array([0.0, 0.0, 1.0]) + 0.5 * (lt + float(lp.mean())) * lat
    gp = np.array([c[0], c[1], z_w - reach])
    wrist = gp - v
    m = top_margins(wrist, R, c, yaw_rad, extents, float(top_z), table_z, top, side)
    low = None if table_z is None else float(table_z) + clear + drop - reach
    out = {"grasp_point": gp, "hand_target": wrist + R @ hg["origin"], "width_m": round(w, 4),
           "min_grasp_z_m": None if low is None else round(low, 4), "raised_m": round(float(gp[2] - c[2]), 4),
           "offset": (R.T @ v) * (_MIRROR if side == "left" else 1.0), "wrist": wrist, "margins": m, "error": None}  # fmt: skip
    if tilt > top.max_palm_tilt_deg:
        out["error"] = {"reason": "wrist_not_palm_down", "message": f"the palm is {tilt:.1f} deg from straight down at the "
                        f"contact frame (pick_top.max_palm_tilt_deg {top.max_palm_tilt_deg})"}  # fmt: skip
    elif depth_top + top.min_finger_below_top_m > float(dp[-1]) or m["finger_below_top_m"] < top.min_finger_below_top_m - 1e-4:
        out["error"] = {"reason": "object_too_low", "message": f"object top {float(top_z):.3f} m is {depth_top:.3f} m below the "
                        f"wrist, which must stay {z_w - float(table_z if table_z is not None else top_z):.3f} m above the table at "
                        f"{float(table_z if table_z is not None else top_z):.3f} m to keep the thumb tip {clear:.3f} m off it; the "
                        f"fingertips reach {reach:.3f} m below the wrist there and must get {top.min_finger_below_top_m} m "
                        "below the top edge (pick_top.min_finger_below_top_m)"}  # fmt: skip
    elif m["x_tolerance_m"] < top.min_x_tolerance_m - 1e-4:
        out["error"] = {"reason": "object_too_wide", "message": f"object is {w:.3f} m along the hand; between the thumb and "
                        f"the fingertips coming down past its top edge that leaves {m['x_tolerance_m']:.3f} m on each side, "
                        f"needs {top.min_x_tolerance_m} m (pick_top.min_x_tolerance_m)"}  # fmt: skip
    return out


def top_grasp_type(object_class: str | None, extents: Any, top: PickTopCfg) -> dict[str, Any]:
    """Scripted grasp type of a top grasp: ``{"grasp_type", "why", "status", "width_range_m", "select_grasp"}``.

    ``real.grasp_library.select_grasp`` (one hand) is asked first; its choice is kept when it is one of
    ``top.grasp_types`` (the thumb is across the palm before the fingers close), else the first of them is used.
    ``status`` is the library's (``guess`` = never run on a real hand) and ``width_range_m`` its ``width_m``.

    Example:
        >>> top = load_pick_top_config()
        >>> g = top_grasp_type("box", [0.10, 0.10, 0.10], top); g["grasp_type"], g["status"], g["width_range_m"], g["select_grasp"]
        ('tripod', 'guess', [0.02, 0.06], 'NEEDS_BOTH_HANDS')
        >>> g = top_grasp_type("box", [0.05, 0.05, 0.12], top); g["grasp_type"], g["select_grasp"], g["why"][-62:]
        ('tripod', 'tripod', 'tripod is the first of [pinch, tripod, power, clamp] that fits')
    """
    from agentic_humanoids.real.grasp_library import load_grasp_library, select_grasp

    lib = load_grasp_library()
    c = select_grasp(object_class or "object", [float(v) for v in extents], both_hands=False, library=lib)
    chose = c.grasp_type if c.ok else c.error.detail.get("reason")
    if c.ok and c.grasp_type in top.grasp_types:
        name, why = c.grasp_type, f"select_grasp: {c.rule}"
    else:
        name = top.grasp_types[0]
        why = (f"select_grasp gives {chose} ({c.rule}); a top grasp needs the thumb across the palm before the fingers "
               f"close (pick_top.grasp_types {top.grasp_types}), so {name}")
    g = lib.grasps[name]
    return {"grasp_type": name, "why": why, "status": g.status, "width_range_m": list(g.width_m), "select_grasp": chose}


def top_config(cfg: RealConfig, top: PickTopCfg, offset: Any) -> RealConfig:
    """``cfg`` with the top grasp's geometry where the pick reads the side grasp's, so ``real.pick`` (grasp centre,
    export, table check) and the planning loop of ``real.pick_step`` run unchanged: grasp-centre ``offset`` (right
    ``*_wrist_yaw_link`` frame, from :func:`top_grasp_geometry`), closing axis, hand envelope
    (:func:`hand_geometry` ``points`` only), ``pick.top_margin_m`` = ``top.min_finger_below_top_m``, the planning
    numbers of ``pick_top.yaml`` and the bank distance for API-1. Everything else is ``cfg``'s.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> from agentic_humanoids.real.pick import hand_frame
        >>> cfg = load_real_config(); t = top_config(cfg, load_pick_top_config(), [0.222, 0.046, 0.031])
        >>> f = hand_frame(t, "right"); f["offset"].tolist(), f["axis"].tolist(), f["points"].shape, round(float(f["points"][:, 1].max()), 4)
        ([0.222, 0.046, 0.031], [1.0, 0.0, 0.0], (71, 3), 0.1123)
        >>> t.pick.grasp_tol_m, t.executor.motiongen_overrides["bank"], cfg.pick.grasp_tol_m
        (0.002, {'version': 'dc_real_v1', 'max_distance_m': 0.25}, 0.005)
    """
    over = dict(cfg.executor.motiongen_overrides)
    over["bank"] = {**over.get("bank", {}), "max_distance_m": top.bank_max_distance_m}
    return cfg.model_copy(update={
        "gripper": cfg.gripper.model_copy(update={"grasp_center_offset_m": [float(v) for v in offset], "points_open": [],
                                                  "grasp_axis_wrist": list(top.closing_axis_wrist), "points_closed": []}),
        "pick": cfg.pick.model_copy(update={"hand_points_open": hand_geometry(top)["points"].tolist(),
                                            "top_margin_m": top.min_finger_below_top_m, "grasp_tol_m": top.grasp_tol_m,
                                            "refine_iters": top.refine_iters, "max_approach_raise_m": top.max_approach_raise_m}),
        "executor": cfg.executor.model_copy(update={"motiongen_overrides": over})})  # fmt: skip


def top_variant(side_geo: dict[str, Any], center: Any, yaw_rad: float | None, extents: Any, top_z: float,
                table_z: float | None, side: str, cfg: RealConfig, object_class: str | None = None,
                box_face_x: float | None = None, top: PickTopCfg | None = None) -> dict[str, Any]:  # fmt: skip
    """Which grasp ``pick_stand`` uses for an object, after the side grasp's geometry ``side_geo``
    (``real.pick.grasp_geometry``); ``"record"`` goes into the plan (``plan.json`` ``grasp``). ``box_face_x``: the
    object's near face, where the table check starts (``real.executor.table_check_args``).

    * The side grasp fits, the top grasp is disabled, or the side refusal is not one of
      ``top.after_side_refusals``: ``{"variant": "side", "record": {"variant", "variant_why"}}``; the pick goes on
      as before.
    * The side grasp is refused and the top grasp fits: ``{"variant": "top", "cfg" (:func:`top_config`), "rot"
      (wrist rotation at contact and the bank entry it is from), "geo" (:func:`top_grasp_geometry`), "bank" (keyword
      arguments of ``real.pick_step.bank_pick_motion``), "grasp_type", "box", "top", "record"}``. The record's
      ``top`` holds the margins, the grasp type and why, and, once the motion is planned, ``ik`` (how far the clip
      was moved, how much the approach was raised, the worst pose error).
    * Both are refused, or the bank has no ``top.bank_skill_id`` clips: ``{"variant": None, "error": {"reason" (the
      side grasp's), "message" (both)}, "record"}``.

    Example (needs the top-grasp entries of the bank)::

        v = top_variant(grasp_geometry(c, 0.0, [0.1] * 3, 1.0, 0.9, R, cfg), c, 0.0, [0.1] * 3, 1.0, 0.9, "right", cfg, "box")
        v["variant"], v["grasp_type"], v["record"]["top"]["margins"]["x_tolerance_m"]      # ('top', 'tripod', 0.0042)

    Example (the side grasp fits: nothing else is looked at):
        >>> top_variant({"error": None}, [0.4, -0.1, 1.0], 0.0, [0.06, 0.06, 0.2], 1.1, 0.9, "right", None)
        {'variant': 'side', 'record': {'variant': 'side', 'variant_why': 'the side grasp fits'}}
    """
    err = side_geo["error"]
    if err is None:
        return {"variant": "side", "record": {"variant": "side", "variant_why": "the side grasp fits"}}
    top = top or load_pick_top_config()
    refused = f"side grasp refused ({err['reason']}: {err['message']})"
    if not top.enabled or err["reason"] not in top.after_side_refusals:
        why = "pick_top.enabled is false" if not top.enabled else f"not one of pick_top.after_side_refusals {top.after_side_refusals}"
        return {"variant": "side", "record": {"variant": "side", "variant_why": f"{refused}; top grasp not tried: {why}"}}
    from agentic_humanoids.real.pick_step import contact_rotation
    from agentic_humanoids.real.pick_top_motion import top_pick_ik

    def both(reason: str, message: str, margins: Any = None) -> dict[str, Any]:
        return {"variant": None, "error": {"reason": err["reason"], "message": f"{err['message']}; top grasp: {message}"},
                "record": {"variant": None, "variant_why": f"{refused}; top grasp refused ({reason})", "side_refusal": err,
                           "top_refusal": {"reason": reason, "message": message, "margins": margins}}}  # fmt: skip

    m = np.diag(_MIRROR)
    args = (center, yaw_rad, extents, float(top_z), table_z)
    geo = top_grasp_geometry(*args, m @ PALM_DOWN @ m if side == "left" else PALM_DOWN, top, cfg, side)
    rot = contact_rotation(geo["hand_target"], side, cfg, top.bank_skill_id)
    if rot is None:
        return both("bank_miss", f"the motion bank has no {top.bank_skill_id} entries (scripts/real/build_dc_pick_bank.py)")
    for _ in range(3):  # until the clip nearest to the hand target is the one the wrist rotation is from
        geo = top_grasp_geometry(*args, rot[0], top, cfg, side)
        nxt = contact_rotation(geo["hand_target"], side, cfg, top.bank_skill_id) or rot
        if nxt[1]["id"] == rot[1]["id"]:
            break
        rot = nxt
    geo = top_grasp_geometry(*args, rot[0], top, cfg, side)
    if geo["error"] is not None:
        return both(geo["error"]["reason"], geo["error"]["message"], geo["margins"])
    gt = top_grasp_type(object_class, extents, top)
    table = None
    if table_z is not None:  # for the approach (real.pick_top_motion), in the right-handed clip's frame
        from agentic_humanoids.real.executor import table_check_args

        yaw, c = float(yaw_rad or 0.0), np.asarray(center, float)
        ax, ay = np.array([np.cos(yaw), np.sin(yaw), 0.0]) * extents[0] / 2, np.array([-np.sin(yaw), np.cos(yaw), 0.0]) * extents[1] / 2
        bottom = np.array([[c[0], c[1], table_z] + sx * ax + sy * ay for sx in (-1, 1) for sy in (-1, 1)])
        table = {"z": float(table_z), "min_x": table_check_args(cfg, table_z, box_face_x)["table_check_min_x_m"],
                 "hand_points": hand_geometry(top)["points"], "hand_need_m": cfg.gripper.table_clearance_m + top.approach_margin_m,
                 "object_bottom": bottom * (_MIRROR if side == "left" else 1.0),
                 "object_need_m": cfg.pick.object_clearance_m + top.approach_margin_m,
                 "hold_lifted_s": cfg.pick.hold_lifted_s, "lift_settle_m": cfg.pick.lift_settle_m}  # fmt: skip
    rec = {"variant": "top", "variant_why": f"{refused}; the top grasp fits", "side_refusal": err,
           "top": {"margins": geo["margins"], "grasp_type": gt, "bank_skill_id": top.bank_skill_id,
                   "minimums": {"x_tolerance_m": top.min_x_tolerance_m, "finger_below_top_m": top.min_finger_below_top_m,
                                "palm_tilt_deg_max": top.max_palm_tilt_deg},
                   "hand_geometry": "Unitree URDF (configs/real/pick_top.yaml, inspire_hand_model.yaml); not measured"}}  # fmt: skip

    def ik_fn(motion: Any, target_pelvis: Any) -> Any:
        # straight down from where the travelling thumb's tip is descent_straight_m above the object's top
        straight = float(_coords(hand_geometry(top, side)["thumb"], rot[0], *_frame(rot[0], hand_geometry(top, side))[:2])[1][0])
        res = top_pick_ik(motion, target_pelvis, top, table, straight - geo["margins"]["wrist_above_top_m"] + top.descent_straight_m)
        # API-1 keeps four keys of the report: the rest goes here
        rec["top"]["ik"] = {k: round(float(v), 5) if isinstance(v, float) else v for k, v in (res.report.get("shift") or {}).items()}
        return res

    return {"variant": "top", "cfg": top_config(cfg, top, geo["offset"]), "rot": rot, "geo": geo, "top": top,
            "grasp_type": gt["grasp_type"], "box": (*args, side), "record": rec,
            "bank": {"bank_skill": top.bank_skill_id, "ik_fn": ik_fn}}  # fmt: skip


def check_top_grasp(var: dict[str, Any], q: Any, root_pos: Any, root_quat: Any, safety: dict[str, Any]) -> dict[str, Any]:
    """:func:`top_margins` of the exported pose the hand closes in, for the ``var`` of :func:`top_variant`; ``q``,
    ``root_pos``, ``root_quat`` are the exported frames up to that pose (the last one). Adds
    ``thumb_gap_on_the_way_in_m``: the smallest distance of the thumb tip (across the palm) in front of the object's
    near face in the frames in which it is below the object's top.

    Appends to ``safety["failures"]`` (and clears ``safety["passed"]``) when a margin is more than
    ``top.grasp_tol_m`` under its minimum, the open fingers are below the object's top, or the palm tilt is over
    ``top.max_palm_tilt_deg``.

    Example (needs the top-grasp entries of the bank)::

        check_top_grasp(var, q[:gf + 1], root_pos[:gf + 1], root_quat[:gf + 1], safety)["x_tolerance_m"]     # 0.005
    """
    from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies

    top, (center, yaw, ext, top_z, table_z, side) = var["top"], var["box"]
    pos, rot = fk_bodies(np.atleast_2d(q).astype(float), np.atleast_2d(root_pos).astype(float), np.atleast_2d(root_quat).astype(float))
    j = BODY_NAMES.index(f"{side}_wrist_yaw_link")
    p, R = pos[-1, j], rot[-1, j]
    m = top_margins(p, R, center, yaw, ext, top_z, table_z, top, side)
    hg = hand_geometry(top, side)
    a = _frame(R, hg)[0]
    tip = pos[:, j] + rot[:, j] @ hg["thumb"]
    gap = (np.asarray(center, float) @ a - m["width_m"] / 2) - tip @ a
    m["thumb_gap_on_the_way_in_m"] = round(float(gap[tip[:, 2] < top_z].min()), 4) if (tip[:, 2] < top_z).any() else None
    bad = [f"{k} {m[k]} < {lo} (pick_top.{name})" for k, lo, name in (
        ("x_tolerance_m", top.min_x_tolerance_m, "min_x_tolerance_m"),
        ("thumb_gap_on_the_way_in_m", top.min_x_tolerance_m, "min_x_tolerance_m"),
        ("finger_below_top_m", top.min_finger_below_top_m, "min_finger_below_top_m")) if m[k] is not None and m[k] < lo - top.grasp_tol_m]
    if m["palm_gap_m"] < 0.0:
        bad.append(f"open fingers {-m['palm_gap_m']} m below the object's top")
    if m["palm_tilt_deg"] > top.max_palm_tilt_deg:
        bad.append(f"palm {m['palm_tilt_deg']} deg from straight down (pick_top.max_palm_tilt_deg {top.max_palm_tilt_deg})")
    if bad:
        safety["failures"].extend(f"top grasp at the grasp frame: {b}" for b in bad)
        safety["passed"] = False
    return m
