"""Free objects in the gear_sonic MuJoCo sim (``scripts/real/sim/headless_sim.py --scene-objects``), and the chair push
scored from the simulator's true state (``scripts/real/push_sim.py``).

Module level is numpy + stdlib only: ``headless_sim.py`` loads this file by path inside upstream's sim Python, which
has no ``agentic_humanoids`` package. The planner-side functions (:func:`stance_frame`, :func:`seen_from_truth`,
:func:`score_push`) import the rest of ``real`` when called.

* :func:`chair_mjcf`: an office-chair **stand-in** on a free joint: a ring of caster spheres that slide on the floor
  with a low friction coefficient (casters are NOT modelled: no rolling, no swivel, the same resistance in every
  direction), a hub + column, a seat and a backrest slab whose rear face the hands push. Body origin = the centre of
  the caster ring on the floor; +x = the way the chair faces (the push direction).
* :func:`wrapper_scene`: MJCF that includes the upstream robot scene and appends the objects after the robot, so the
  robot's joint ids, qpos addresses and actuators are unchanged.
* ``headless_sim.py`` helpers: :func:`robot_joints` (the 29 motors, objects' joints left out),
  :func:`object_log_header` / :func:`object_log_row` (``--object-log``), :func:`apply_placement` (``--object-place``).
* :func:`load_object_log`, :func:`place_pose`, :func:`stance_frame`, :func:`seen_from_truth` (what
  ``push_chair.perceive`` would report, from the true chair pose), :func:`score_push`.

Example (a 12 kg chair 0.7 m ahead, its rear face 0.45 m from the robot, marker 2 m ahead):
    >>> from agentic_humanoids.real.config import load_real_config
    >>> cfg = load_real_config()
    >>> seen = seen_from_truth(place_pose([0.70, 0.0], 0.0), [2.0, 0.0], (np.zeros(3), 0.0), cfg)
    >>> seen["error"], seen["backrest_x_m"], seen["backrest_top_m"], seen["marker_center_m"]
    (None, 0.45, 0.97, [2.0, 0.0])
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["chair_mjcf", "wrapper_scene", "joint_name", "robot_joints", "object_log_header", "object_log_row",
           "apply_placement", "load_scene_objects", "load_object_log", "place_pose", "stance_frame", "seen_from_truth",
           "score_push", "summarize_pushes"]  # fmt: skip

#: upstream base_sim.py sorts joints into body / hand motors by these substrings: an object's name must have none
_RESERVED = ("hip", "knee", "ankle", "waist", "shoulder", "elbow", "wrist", "left_hand", "right_hand", "_hand_")
_IDENTITY = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)


def joint_name(name: str) -> str:
    """Name of an object's free joint.

    Example:
        >>> joint_name("chair")
        'chair_free'
    """
    return f"{name}_free"


def _check_name(name: str) -> str:
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or any(r in joint_name(name) for r in _RESERVED):
        raise ValueError(f"object name {name!r}: lower-case letters, digits and _ only, and none of {_RESERVED} "
                         "(upstream finds the robot's motors by these substrings)")  # fmt: skip
    return name


def _rot(quat_wxyz: Any) -> np.ndarray:
    """Rotation matrices ``(..., 3, 3)`` of wxyz quaternions ``(..., 4)``."""
    q = np.asarray(quat_wxyz, float)
    w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)  # fmt: skip


def _f(values: Iterable[float]) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def chair_mjcf(spec: dict[str, Any], name: str = "chair", pose: Sequence[float] = _IDENTITY) -> str:
    """``<body>`` MJCF of the chair stand-in (module doc) on the free joint ``<name>_free``.

    ``spec``: the fields of ``real.config.ChairSimCfg`` (``configs/real/g1_real.yaml`` ``push_chair.sim.chair``);
    ``pose``: ``[x, y, z, qw, qx, qy, qz]`` of the body origin (z = 0: standing on the floor). The caster spheres carry
    ``slide_friction`` with contact priority 1, so it holds against the upstream floor's friction of 1.0 (MuJoCo
    otherwise takes the larger of the two).

    Example:
        >>> from agentic_humanoids.real.config import ChairSimCfg
        >>> x = chair_mjcf(ChairSimCfg().model_dump(), "chair_a", [1.0, 0, 0, 1, 0, 0, 0])
        >>> x.count("<geom"), 'name="chair_a_free"' in x, 'name="chair_a_backrest"' in x
        (8, True, True)
    """
    _check_name(name)
    s = spec
    m_base, m_seat, m_back = (float(s["mass_kg"]) * float(v) / sum(s["mass_split"]) for v in s["mass_split"])
    n, r, ring = int(s["n_casters"]), float(s["caster_radius_m"]), float(s["base_radius_m"])
    sx, sy, sz = (float(v) for v in s["seat_size_m"])
    seat_z = float(s["seat_top_m"]) - sz / 2.0
    z0, z1 = (float(v) for v in s["backrest_z_m"])
    t, w, face = float(s["backrest_thickness_m"]), float(s["backrest_width_m"]), float(s["backrest_face_m"])
    col_z0, col_z1 = 2.0 * r, seat_z - sz / 2.0
    body_f = f'friction="{_f([s["body_friction"], 0.005, 0.0001])}"'
    g = [f'<body name="{name}" pos="{_f(pose[:3])}" quat="{_f(pose[3:7])}">', f'  <freejoint name="{joint_name(name)}"/>']
    for k in range(n):  # casters as sliders: half the base mass on the ring, half in the hub + column
        a = math.radians(float(s["caster_phase_deg"])) + 2.0 * math.pi * k / n
        g.append(f'  <geom name="{name}_caster{k}" type="sphere" size="{r:.6g}" pos="{_f([ring * math.cos(a), ring * math.sin(a), r])}" '
                 f'mass="{m_base / 2.0 / n:.6g}" friction="{_f([s["slide_friction"], 0.005, 0.0001])}" priority="1" '
                 'rgba="0.1 0.1 0.1 1"/>')  # fmt: skip
    g.append(f'  <geom name="{name}_column" type="cylinder" size="{_f([float(s["column_radius_m"]), (col_z1 - col_z0) / 2.0])}" '
             f'pos="{_f([0, 0, (col_z0 + col_z1) / 2.0])}" mass="{m_base / 2.0:.6g}" {body_f} rgba="0.3 0.3 0.3 1"/>')  # fmt: skip
    g.append(f'  <geom name="{name}_seat" type="box" size="{_f([sx / 2.0, sy / 2.0, sz / 2.0])}" pos="{_f([0, 0, seat_z])}" '
             f'mass="{m_seat:.6g}" {body_f} rgba="0.2 0.3 0.6 1"/>')  # fmt: skip
    g.append(f'  <geom name="{name}_backrest" type="box" size="{_f([t / 2.0, w / 2.0, (z1 - z0) / 2.0])}" '
             f'pos="{_f([-face + t / 2.0, 0, (z0 + z1) / 2.0])}" mass="{m_back:.6g}" {body_f} rgba="0.2 0.3 0.6 1"/>')  # fmt: skip
    g.append("</body>")
    return "\n".join(g)


def _object_mjcf(obj: dict[str, Any]) -> str:
    if obj.get("type", "chair") != "chair":
        raise ValueError(f"object type {obj.get('type')!r}: only 'chair' is built")
    return chair_mjcf(obj["spec"], obj["name"], obj.get("pose", _IDENTITY))


def wrapper_scene(upstream_scene_path: str | os.PathLike, objects: Sequence[dict[str, Any]], meshdir: str | os.PathLike | None = None) -> str:
    """MJCF text: the upstream scene (included by absolute path) + ``objects`` appended to the world after the robot.

    ``objects``: ``[{"name", "type": "chair", "spec": {...}, "pose": [x, y, z, qw, qx, qy, qz]}]``. ``meshdir``: where
    the robot's meshes are (default: ``meshes`` next to the upstream scene; the upstream ``meshdir`` is relative to the
    main file, which is now this wrapper).

    Example:
        >>> from agentic_humanoids.real.config import ChairSimCfg
        >>> x = wrapper_scene("/up/g1/scene_43dof.xml", [{"name": "chair", "type": "chair", "spec": ChairSimCfg().model_dump()}])
        >>> '<include file="/up/g1/scene_43dof.xml"/>' in x, '<compiler meshdir="/up/g1/meshes"/>' in x, x.count("<body ")
        (True, True, 1)
    """
    up = Path(upstream_scene_path)
    names = [_check_name(o["name"]) for o in objects]
    if len(set(names)) != len(names):
        raise ValueError(f"object names not unique: {names}")
    bodies = "\n".join("    " + line for o in objects for line in _object_mjcf(o).splitlines())
    return (f'<mujoco model="g1 scene with objects">\n  <include file="{up.as_posix()}"/>\n'
            f'  <compiler meshdir="{Path(meshdir or up.parent / "meshes").as_posix()}"/>\n'
            f"  <worldbody>\n{bodies}\n  </worldbody>\n</mujoco>\n")  # fmt: skip


def robot_joints(joints: Sequence[tuple[str, int]], object_joints: Iterable[str] = ()) -> list[tuple[str, int]]:
    """The robot's motor joints out of ``(name, qpos address)`` of every joint in the model: not the floating base
    (address < 7), not the finger joints (``_hand_``), not an object's free joint.

    Example:
        >>> robot_joints([("floating_base_joint", 0), ("left_hip_pitch_joint", 7), ("left_hand_index_0_joint", 8),
        ...               ("chair_free", 50)], ["chair_free"])
        [('left_hip_pitch_joint', 7)]
    """
    skip = set(object_joints)
    return [(n, adr) for n, adr in joints if adr >= 7 and "_hand_" not in n and n not in skip]


def object_log_header(names: Sequence[str]) -> str:
    """Header line of ``--object-log``.

    Example:
        >>> object_log_header(["chair"])
        'wall_s,sim_s,chair:px,chair:py,chair:pz,chair:qw,chair:qx,chair:qy,chair:qz'
    """
    return "wall_s,sim_s" + "".join(f",{n}:{c}" for n in names for c in ("px", "py", "pz", "qw", "qx", "qy", "qz"))


def object_log_row(wall_s: float, sim_s: float, qpos: Any, qpos_adrs: Sequence[int]) -> str:
    """One ``--object-log`` line: the free-joint pose (position, wxyz quaternion) at each address of ``qpos``.

    Example:
        >>> object_log_row(100.0, 2.5, np.r_[np.zeros(7), [1.0, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0]], [7])
        '100.0000,2.5000,1.00000,2.00000,0.00000,1.00000,0.00000,0.00000,0.00000'
    """
    return f"{wall_s:.4f},{sim_s:.4f}" + "".join(f",{float(qpos[a + i]):.5f}" for a in qpos_adrs for i in range(7))


def apply_placement(qpos: Any, qvel: Any, placement: dict[str, Sequence[float]], addresses: dict[str, tuple[int, int]]) -> list[str]:
    """Teleport objects (``--object-place``): write each ``placement[name]`` = ``[x, y, z, qw, qx, qy, qz]`` into
    ``qpos`` at the object's free joint and zero its 6 velocities, in place. ``addresses``: name -> (qpos address,
    dof address). Returns the names placed; an unknown name raises KeyError before anything is written.

    Example:
        >>> qpos, qvel = np.zeros(14), np.ones(12)
        >>> apply_placement(qpos, qvel, {"chair": [1, 2, 0, 1, 0, 0, 0]}, {"chair": (7, 6)}), qpos[7:].tolist(), qvel[6:].tolist()
        (['chair'], [1.0, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    """
    poses = {n: np.asarray(p, float).reshape(7) for n, p in placement.items()}
    missing = [n for n in poses if n not in addresses]
    if missing:
        raise KeyError(f"no such object(s): {missing}")
    for n, p in poses.items():
        qa, da = addresses[n]
        qpos[qa : qa + 3] = p[:3]
        qpos[qa + 3 : qa + 7] = p[3:] / np.linalg.norm(p[3:])
        qvel[da : da + 6] = 0.0
    return list(poses)


def load_object_log(path: str | os.PathLike, t0: float | None = None, t1: float | None = None) -> dict[str, Any]:
    """``headless_sim.py --object-log`` rows with wall time in ``[t0, t1]``: ``wall``, ``t`` (sim s) and per object
    ``objects[name]`` = ``{"pos" (T, 3), "quat" (T, 4, wxyz)}``. A partly written last line is dropped.

    Example:
        >>> import tempfile
        >>> p = os.path.join(tempfile.mkdtemp(), "o.csv")
        >>> _ = open(p, "w").write(object_log_header(["chair"]) + "\\n100.0,0.0,1,2,0,1,0,0,0\\n100.02,0.02,1.1,2,0,1,0,0,0\\n9,9")
        >>> o = load_object_log(p); list(o["objects"]), o["objects"]["chair"]["pos"][-1].tolist(), o["wall"].tolist()
        (['chair'], [1.1, 2.0, 0.0], [100.0, 100.02])
    """
    rows = []
    with open(path) as f:
        names = [c.split(":")[0] for c in next(f).strip().split(",")[2::7]]
        width = 2 + 7 * len(names)
        for line in f:
            v = line.strip().split(",")
            if len(v) != width:
                continue
            w = float(v[0])
            if (t0 is None or w >= t0) and (t1 is None or w <= t1):
                rows.append([float(x) for x in v])
    a = np.asarray(rows, float).reshape(-1, width)
    return {"wall": a[:, 0], "t": a[:, 1],
            "objects": {n: {"pos": a[:, 2 + 7 * k : 5 + 7 * k], "quat": a[:, 5 + 7 * k : 9 + 7 * k]} for k, n in enumerate(names)}}  # fmt: skip


def place_pose(xy: Sequence[float], yaw: float, frame: tuple[Any, float] | None = None, z: float = 0.0) -> list[float]:
    """World pose ``[x, y, z, qw, qx, qy, qz]`` of an object standing at ``xy`` with heading ``yaw`` in ``frame``
    (``(origin, yaw)``, e.g. :func:`stance_frame`; None = world). ``z`` is the world height of its origin (floor = 0).

    Example (1 m ahead of a robot that stands at (2, 0) facing +y):
        >>> [round(v, 3) + 0.0 for v in place_pose([1.0, 0.0], 0.0, (np.array([2.0, 0.0, 0.0]), np.pi / 2))]
        [2.0, 1.0, 0.0, 0.707, 0.0, 0.0, 0.707]
    """
    o, fy = (np.zeros(3), 0.0) if frame is None else (np.asarray(frame[0], float), float(frame[1]))
    c, s = math.cos(fy), math.sin(fy)
    h = (fy + float(yaw)) / 2.0
    return [float(o[0] + c * xy[0] - s * xy[1]), float(o[1] + s * xy[0] + c * xy[1]), float(z), math.cos(h), 0.0, 0.0, math.sin(h)]


def stance_frame(q29: Any, root_pos: Any, root_quat_wxyz: Any) -> tuple[np.ndarray, float]:
    """``(origin, yaw)`` of ``robot_base`` for a robot standing at this true pose: the frame ``push_chair.perceive``
    reports in (origin on the floor under the pelvis, x = pelvis heading). Heading and floor height come from
    ``touch_eval.motion_frame``; use the result with ``touch_eval.to_motion_frame``.

    Example:
        >>> from agentic_humanoids.real.capture import dc_stance_q29
        >>> o, yaw = stance_frame(dc_stance_q29(), [1.0, 2.0, 0.7784], [1.0, 0, 0, 0])
        >>> (np.round(o, 3) + 0.0).tolist(), round(yaw, 3)
        ([1.0, 2.0, 0.0], 0.0)
    """
    from agentic_humanoids.real.touch_eval import motion_frame

    o, yaw = motion_frame(q29, root_pos, root_quat_wxyz)
    return np.array([float(root_pos[0]), float(root_pos[1]), float(o[2])]), yaw


def _face_points(chair_pose: Any, chair: Any, z: float) -> np.ndarray:
    """World points along the backrest's rear face at chair-frame height ``z`` (101 across its width)."""
    p = np.asarray(chair_pose, float)
    y = np.linspace(-chair.backrest_width_m / 2.0, chair.backrest_width_m / 2.0, 101)
    local = np.stack([np.full_like(y, -chair.backrest_face_m), y, np.full_like(y, z)], 1)
    return local @ _rot(p[3:7]).T + p[:3]


def seen_from_truth(chair_pose: Any, marker_xy_world: Any, frame: tuple[Any, float], cfg: Any) -> dict[str, Any]:
    """The ``seen`` dict of ``push_chair.perceive`` from the sim's true chair pose (``[x, y, z, qw, qx, qy, qz]``,
    chair = ``cfg.push_chair.sim.chair``) and a marker centre (world xy), in ``frame`` (:func:`stance_frame`).

    Same conventions as ``perceive``: ``backrest_x_m`` = the backrest's near (rear) face at hand height (5th percentile
    of x over the face, as there), ``backrest_y_m`` = its [2nd, 98th] percentile in y, ``backrest_top_m``,
    ``marker_center_m``; the chair centre is ``push_chair.chair_depth_m`` beyond the face for the planner (the sim
    chair's own value is ``sim.chair.backrest_face_m``). The marker is a square of ``sim.marker_side_m``, fully seen.
    ``error``: None, or ``perceive``'s "no chair" / "no backrest at hand height" wording.

    Example (chair turned 10 deg: the near corner of the backrest is what is "seen"):
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config()
        >>> s = seen_from_truth(place_pose([0.70, 0.05], np.radians(10)), [2.0, 0.3], (np.zeros(3), 0.0), cfg)
        >>> s["backrest_x_m"], s["backrest_y_m"], s["marker_center_m"]
        (0.421, [-0.192, 0.205], [2.0, 0.3])
    """
    from agentic_humanoids.real.touch_eval import to_motion_frame

    pc, sim = cfg.push_chair, cfg.push_chair.sim
    ch = sim.chair
    o, yaw = np.asarray(frame[0], float), float(frame[1])
    out: dict[str, Any] = {"error": None, "source": "sim_truth"}
    z0, z1 = ch.backrest_z_m
    lo, hi = max(z0, 0.6), min(z1, 0.9)  # perceive's hand-height band
    face = to_motion_frame(_face_points(chair_pose, ch, (lo + hi) / 2.0), o, yaw)
    top = to_motion_frame(_face_points(chair_pose, ch, z1), o, yaw)
    bx = float(np.percentile(face[:, 0], 5))
    if not (0.15 < bx < pc.max_depth_m) or abs(float(face[:, 1].mean())) > pc.search_half_width_m:
        out["error"] = "no chair in front of the robot (sim truth: backrest face at " \
                       f"({bx:+.2f}, {float(face[:, 1].mean()):+.2f}) m)"  # fmt: skip
        return out
    if lo >= hi:
        out["error"] = "chair seen, but no backrest at hand height (0.6-0.9 m)"
        return out
    out.update(backrest_x_m=round(bx, 3),
               backrest_y_m=[round(float(np.percentile(face[:, 1], 2)), 3), round(float(np.percentile(face[:, 1], 98)), 3)],
               backrest_top_m=round(float(top[:, 2].max()), 3))  # fmt: skip
    m = to_motion_frame(np.array([float(marker_xy_world[0]), float(marker_xy_world[1]), o[2]]), o, yaw)
    h = sim.marker_side_m / 2.0
    out.update(marker_center_m=[round(float(m[0]), 3) + 0.0, round(float(m[1]), 3) + 0.0], marker_cut_off=False, marker_hidden=False,
               marker_extent_m={"x": [round(float(m[0] - h), 3), round(float(m[0] + h), 3)],
                                "y": [round(float(m[1] - h), 3), round(float(m[1] + h), 3)]})  # fmt: skip
    return out


def _yaw(quat_wxyz: Any) -> np.ndarray:
    R = _rot(quat_wxyz)
    return np.arctan2(R[..., 1, 0], R[..., 0, 0])


def score_push(object_log: dict[str, Any], state: dict[str, Any], marker_xy_world: Any, cfg: Any, name: str | None = None,
               frame_yaw: float = 0.0) -> dict[str, Any]:
    """Score one push from the sim's true logs: ``object_log`` (:func:`load_object_log`, cut to the trial), ``state``
    (``touch_bench.load_state``, the same window), the marker centre (world xy). ``name``: the chair pushed (default:
    the first object). Tolerances: ``cfg.push_chair.sim``.

    Returns ``marker_dist_m`` (chair centre to marker centre at the end; ``marker_dist_start_m`` before),
    ``chair_displacement_m`` / ``robot_displacement_m`` ([x, y] turned by ``-frame_yaw``: give the stance heading to
    read them as [forward, left]), ``chair_yaw_change_deg``, ``chair_max_tilt_deg`` and ``chair_tipped``,
    ``min_pelvis_z_m`` and ``robot_fell``, ``contact_fraction`` / ``contact_kept`` / ``hand_gap_m``, ``reached`` and
    ``ok`` = reached, chair not tipped, robot not fallen.

    Contact is geometric, from FK of the state log, not from the simulator's contact list: per tick, how far each
    hand point (``push_chair.hand_point_offset_m`` along the wrist) is short of the backrest's rear face (negative =
    past it), counted while the hand is over the face; a tick has contact when the nearer hand is within
    ``contact_max_gap_m`` of the face, either side. Only ticks of the walk count (pelvis more than ``contact_skip_m``
    from where it started and from where it ended); ``contact_kept`` is None without any. ``hand_gap_m``: median / max
    of the nearer hand's signed gap over those ticks.

    Example (robot and chair translate 1.2 m together; marker where the chair ends):
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config(); T = 100; x = np.linspace(0.0, 1.2, T)[:, None] * [1.0, 0, 0]
        >>> quat = np.tile([1.0, 0, 0, 0], (T, 1)); wall = np.arange(T) * 0.02
        >>> state = {"wall": wall, "root_pos": x + [0, 0, 0.757], "root_quat": quat,
        ...          "q": np.tile(cfg.export.controller_default_q_mj, (T, 1))}
        >>> log = {"wall": wall, "objects": {"chair": {"pos": x + [0.7, 0, 0], "quat": quat}}}
        >>> r = score_push(log, state, [1.9, 0.0], cfg)
        >>> r["ok"], r["marker_dist_m"], r["chair_displacement_m"], r["chair_tipped"], r["contact_kept"]   # arms down
        (True, 0.0, [1.2, 0.0], False, False)
    """
    from agentic_humanoids.real.push_chair import _hand_points

    sim = cfg.push_chair.sim
    ch = sim.chair
    name = name or next(iter(object_log["objects"]))
    pos, quat = object_log["objects"][name]["pos"], object_log["objects"][name]["quat"]
    if len(pos) == 0 or len(state["q"]) == 0:
        return {"ok": False, "error": f"no rows in the trial window ({len(pos)} object, {len(state['q'])} state)", "object": name}
    marker = np.asarray(marker_xy_world, float)[:2]
    c, s = math.cos(frame_yaw), math.sin(frame_yaw)
    turn = lambda d: [round(float(c * d[0] + s * d[1]), 3) + 0.0, round(float(-s * d[0] + c * d[1]), 3) + 0.0]  # noqa: E731
    R = _rot(quat)
    tilt = np.degrees(np.arccos(np.clip(R[:, 2, 2], -1.0, 1.0)))
    yaw = _yaw(quat)
    dyaw = math.degrees((yaw[-1] - yaw[0] + math.pi) % (2.0 * math.pi) - math.pi)
    rp = np.asarray(state["root_pos"], float)
    dist = float(np.linalg.norm(pos[-1, :2] - marker))
    out: dict[str, Any] = {
        "object": name, "error": None, "marker_dist_m": round(dist, 3),
        "marker_dist_start_m": round(float(np.linalg.norm(pos[0, :2] - marker)), 3),
        "chair_displacement_m": turn(pos[-1, :2] - pos[0, :2]), "chair_yaw_change_deg": round(dyaw, 1),
        "chair_max_tilt_deg": round(float(tilt.max()), 1), "chair_tipped": bool(tilt.max() > sim.tip_deg),
        "robot_displacement_m": turn(rp[-1, :2] - rp[0, :2]), "min_pelvis_z_m": round(float(rp[:, 2].min()), 3),
        "robot_fell": bool(rp[:, 2].min() < sim.robot_fell_z_m), "reached": bool(dist <= sim.pass_tolerance_m)}  # fmt: skip
    # hand points behind the rear face, in the chair frame at the same tick (nearest object row)
    walk = (np.linalg.norm(rp[:, :2] - rp[0, :2], axis=1) > sim.contact_skip_m) & (np.linalg.norm(rp[:, :2] - rp[-1, :2], axis=1) > sim.contact_skip_m)
    out.update(contact_fraction=None, contact_kept=None, hand_gap_m=None)
    if walk.any():
        k = np.clip(np.searchsorted(object_log["wall"], np.asarray(state["wall"], float)[walk]), 0, len(pos) - 1)
        hands = _hand_points(np.asarray(state["q"], float)[walk], rp[walk], np.asarray(state["root_quat"], float)[walk],
                             cfg.push_chair.hand_point_offset_m)  # fmt: skip
        gaps = []
        for h in hands.values():
            local = np.einsum("tji,tj->ti", R[k], h - pos[k])  # R^T (h - p)
            on = (np.abs(local[:, 1]) <= ch.backrest_width_m / 2.0) & (local[:, 2] >= ch.backrest_z_m[0]) & (local[:, 2] <= ch.backrest_z_m[1])
            gaps.append(np.where(on, -ch.backrest_face_m - local[:, 0], np.inf))  # > 0: short of the face
        gap = np.where(np.abs(gaps[0]) <= np.abs(gaps[1]), gaps[0], gaps[1])  # the hand nearer the face
        frac = float((np.abs(gap) <= sim.contact_max_gap_m).mean())
        fin = gap[np.isfinite(gap)]
        out.update(contact_fraction=round(frac, 3), contact_kept=bool(frac >= sim.contact_min_fraction),
                   hand_gap_m=None if len(fin) == 0 else {"median": round(float(np.median(fin)), 3), "max": round(float(fin.max()), 3)})  # fmt: skip
    out["ok"] = bool(out["reached"] and not out["chair_tipped"] and not out["robot_fell"])
    return out


def summarize_pushes(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Counts over the trial records of ``scripts/real/push_sim.py`` (:func:`score_push` fields + ``planned``), and the
    final chair-to-marker distance over the scored trials.

    Example:
        >>> summarize_pushes([{"planned": True, "ok": True, "reached": True, "marker_dist_m": 0.04, "contact_kept": True},
        ...                   {"planned": True, "ok": False, "reached": False, "marker_dist_m": 0.30, "robot_fell": True},
        ...                   {"planned": False}])
        {'n': 3, 'planned': 2, 'scored': 2, 'ok': 1, 'reached': 1, 'chair_tipped': 0, 'robot_fell': 1, 'contact_kept': 1, 'marker_dist_m': {'mean': 0.17, 'max': 0.3}}
    """
    scored = [r for r in results if r.get("planned") and r.get("marker_dist_m") is not None]
    dist = [float(r["marker_dist_m"]) for r in scored]
    count = lambda key: sum(1 for r in scored if r.get(key))  # noqa: E731
    return {"n": len(results), "planned": sum(1 for r in results if r.get("planned")), "scored": len(scored), "ok": count("ok"),
            "reached": count("reached"), "chair_tipped": count("chair_tipped"), "robot_fell": count("robot_fell"),
            "contact_kept": count("contact_kept"),
            "marker_dist_m": None if not dist else {"mean": round(float(np.mean(dist)), 3), "max": round(float(np.max(dist)), 3)}}  # fmt: skip


def load_scene_objects(path: str | os.PathLike) -> dict[str, Any]:
    """The ``--scene-objects`` JSON: ``{"objects": [...], "meshdir": null | path}`` (see :func:`wrapper_scene`).

    Example:
        >>> import tempfile
        >>> p = os.path.join(tempfile.mkdtemp(), "s.json"); _ = open(p, "w").write('{"objects": []}')
        >>> load_scene_objects(p)
        {'objects': [], 'meshdir': None}
    """
    d = json.loads(Path(path).read_text())
    return {"objects": list(d["objects"]), "meshdir": d.get("meshdir")}
