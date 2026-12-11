"""``press_point``: the scripted press of a point the head camera sees. No agent, no language: a fixed sequence.

    look      runtime.observe() -> PointObservation: the point's pixel and depth, the camera intrinsics, and the joint
              angles and IMU of the same moment
    locate    pixel + depth -> camera frame -> motion frame (pelvis pose from the feet and the IMU, camera pose from the
              waist joints and the head mount: ``real.capture``), the frame every press is planned in
    reach?    API-1's reach check of the hand target; out of reach (or the plan below is refused) -> walk (SONIC
              planner, ``orchestrator.walk``) and look again, at most ``press_point.max_walks`` times
    plan      ``real.executor.plan_press`` with the straight approach and the reach servo; a plan without a straight
              approach is refused (``press_point.require_approach``)
    play      runtime.play(reference folder, servo.json)

The runtime is the only thing that touches a robot or a simulator (:class:`PressPointRuntime`): the MuJoCo bench
(``scripts/real/press_point_sim.py``) implements it on the sim's true state, and :func:`plan_press_point_step` is the
plan-only form for one capture (``real.executor.RealPressExecutor``, nothing is driven). :func:`register_press_point`
makes the skill an API-2 skill: ``execute_skill(SkillRequest(skill_id="press_point"), runtime)``.

The point is a bare point: nothing is known about the surface around it except what the caller says (``yaw_rad`` of
the face, a table under it). ``press_point.button_extents_m`` is the volume assumed behind it.

Example (the robot in DreamControl's stance sees a point 0.33 m ahead, 0.15 m right, 0.95 m up):
    >>> from agentic_humanoids.real.config import load_real_config
    >>> cfg = load_real_config()
    >>> obs = synthetic_observation([0.33, -0.15, 0.95], cfg)
    >>> [round(v) for v in obs.pixel], round(obs.depth_m, 3)
    ([572, 241], 0.41)
    >>> np.round(locate(obs, cfg)["point"], 3).tolist()
    [0.33, -0.15, 0.95]
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from agentic_humanoids.real.config import RealConfig
from agentic_humanoids.schemas import ExecutionResult, Provenance, SkillRequest, Timings

__all__ = ["PointObservation", "PressPointRuntime", "camera_xyz", "observe_point", "synthetic_observation", "locate",
           "button_geometry", "hand_tool", "skill_config", "plan_point", "walk_goal", "press_point", "to_result", "register_press_point",
           "plan_press_point_step"]  # fmt: skip

_D435_K = ((607.1, 0.0, 323.7), (0.0, 607.6, 241.0), (0.0, 0.0, 1.0))  # the lab head camera's colour intrinsics
_D435_SHAPE = (480, 640)


@dataclass
class PointObservation:
    """One look at the point: ``pixel`` (u, v), ``depth_m`` (z along the optical axis, as a D435 reports it), the
    intrinsics ``K`` and image ``shape`` (rows, columns), and the robot's raw ``q29`` (``rt/lowstate`` order) and
    ``imu_quat_wxyz`` at that moment.

    Example:
        >>> o = PointObservation((320.0, 240.0), 0.5, np.eye(3), (480, 640), np.zeros(29), [1.0, 0, 0, 0])
        >>> o.depth_m
        0.5
    """

    pixel: tuple[float, float]
    depth_m: float
    K: Any
    shape: tuple[int, int]
    q29: Any
    imu_quat_wxyz: Any


class PressPointRuntime(Protocol):
    """What the skill needs from a robot or a simulator. ``observe`` returns None when the point is not in view;
    ``walk`` executes an ``orchestrator.walk.plan_walk`` plan and returns when the robot stands again; ``play`` plays
    a reference folder (with its ``servo.json`` when given) to the end and returns a record, whose ``metrics``
    (numbers / booleans) go into the skill's result."""

    def observe(self) -> PointObservation | None: ...

    def walk(self, plan: dict[str, Any], step_dir: Path) -> dict[str, Any]: ...

    def play(self, reference_dir: Path, servo_json: Path | None, step_dir: Path) -> dict[str, Any]: ...


def camera_xyz(pixel: Any, depth_m: float, K: Any) -> np.ndarray:
    """Pixel + z-depth -> point in the camera's optical frame (x right, y down, z forward).

    Example:
        >>> camera_xyz((423.7, 241.0), 0.5, [[600.0, 0, 323.7], [0, 600.0, 241.0], [0, 0, 1]]).round(4).tolist()
        [0.0833, 0.0, 0.5]
    """
    K = np.asarray(K, float)
    return float(depth_m) * np.array([(float(pixel[0]) - K[0, 2]) / K[0, 0], (float(pixel[1]) - K[1, 2]) / K[1, 1], 1.0])


def observe_point(point_world: Any, pelvis_world: Any, q29: Any, cfg: RealConfig, K: Any = _D435_K,
                  shape: tuple[int, int] = _D435_SHAPE, q_read: Any = None, pixel_noise_px: float = 0.0,
                  depth_noise_m: float = 0.0, rng: Any = None) -> PointObservation | None:  # fmt: skip
    """What the head camera of a robot at the TRUE pose ``pelvis_world`` (``frames.Pose``) with true joints ``q29``
    reports for ``point_world``: its pixel and depth, with optional Gaussian noise. None when the point is outside the
    image (``press_point.image_margin_px``) or the depth range. ``q_read``: the joint angles the robot reports
    (default: the true ones). Used by the sim bench and by tests in place of a detector on a real image.

    Example (a point above the camera's view):
        >>> from agentic_humanoids.frames import Pose
        >>> from agentic_humanoids.real.capture import dc_stance_q29
        >>> from agentic_humanoids.real.config import load_real_config
        >>> observe_point([1.5, 0.0, 1.2], Pose([0.0, 0.0, 0.7784]), dc_stance_q29(), load_real_config()) is None
        True
    """
    from agentic_humanoids.perception.camera import camera_pose_world
    from agentic_humanoids.real.capture import camera_config

    K = np.asarray(K, float)
    pc = cfg.press_point
    T = camera_pose_world(pelvis_world, np.asarray(q29, float), camera_config(K, shape, cfg)).matrix()
    c = np.linalg.inv(T) @ np.r_[np.asarray(point_world, float), 1.0]
    if not pc.min_depth_m <= c[2] <= pc.max_depth_m:
        return None
    u, v, d = K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2], float(c[2])
    if rng is not None:
        u, v, d = u + rng.normal(0.0, pixel_noise_px), v + rng.normal(0.0, pixel_noise_px), d + rng.normal(0.0, depth_noise_m)
    m = pc.image_margin_px
    if not (m <= u <= shape[1] - m and m <= v <= shape[0] - m):
        return None
    return PointObservation((float(u), float(v)), float(d), K, tuple(shape), np.asarray(q29 if q_read is None else q_read, float),
                            np.asarray(pelvis_world.quat, float))  # fmt: skip


def synthetic_observation(point: Any, cfg: RealConfig) -> PointObservation | None:
    """:func:`observe_point` for a robot standing in DreamControl's stance at the motion frame's origin (tests, dry
    runs): ``point`` is in the motion frame.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> synthetic_observation([0.33, -0.15, 0.95], load_real_config()).shape
        (480, 640)
    """
    from agentic_humanoids.real.capture import dc_stance_q29, pelvis_pose_from_state
    from agentic_humanoids.real.encoder_offsets import offsets_rad

    q = dc_stance_q29()
    pelvis, _ = pelvis_pose_from_state(q, [1.0, 0.0, 0.0, 0.0])
    return observe_point(point, pelvis, q, cfg, q_read=q + offsets_rad(cfg))


def locate(obs: PointObservation, cfg: RealConfig) -> dict[str, Any]:
    """The observed point in the motion frame (feet-anchored, x = pelvis heading, z = 0 at the soles), from the robot's
    own readings: ``point``, ``pelvis_xy_from_feet_m``, ``camera_xyz`` and the pose diagnostics of ``real.capture``.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config()
        >>> loc = locate(synthetic_observation([0.60, 0.10, 0.85], cfg), cfg)
        >>> np.round(loc["point"], 3).tolist(), loc["tilt_deg"]
        ([0.6, 0.1, 0.85], 0.0)
    """
    from agentic_humanoids.perception.camera import camera_pose_world
    from agentic_humanoids.real.capture import camera_config, pelvis_pose_from_state
    from agentic_humanoids.real.encoder_offsets import corrected

    q = corrected(np.asarray(obs.q29, float), cfg)  # raw rt/lowstate readings -> true angles (encoders.offsets_deg)
    pelvis, diag = pelvis_pose_from_state(q, obs.imu_quat_wxyz)
    T = camera_pose_world(pelvis, q, camera_config(np.asarray(obs.K, float), obs.shape, cfg)).matrix()
    c = camera_xyz(obs.pixel, obs.depth_m, obs.K)
    return {"point": (T @ np.r_[c, 1.0])[:3], "camera_xyz": c, **diag}


def button_geometry(point: Any, cfg: RealConfig, yaw_rad: float = 0.0, table_z: float | None = None,
                    table_edge_dx: float | None = None) -> dict[str, Any]:  # fmt: skip
    """``geo`` of ``real.executor.plan_press`` for a bare point: ``press_point.button_extents_m`` behind it, the point
    at the centre of the near face, whose outward normal is -x turned by ``yaw_rad``. Without a table (``table_z``
    None: a wall or panel button) the table checks get the floor, and nothing lies in front of the face. With one,
    ``table_edge_dx`` is how far its near edge is in front of the point (toward the robot); None = not known (the
    planner assumes ``executor.approach.table_edge_x_m``).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config(overrides={"gripper": {"enabled": False}})
        >>> g = button_geometry([0.33, -0.15, 0.95], cfg)
        >>> np.round(g["center"], 3).tolist(), np.round(g["hand_target"], 3).tolist(), g["table_z"], g["table_edge_x"]
        ([0.38, -0.15, 0.95], [0.315, -0.15, 0.95], 0.0, 0.33)
        >>> g = button_geometry([0.33, -0.15, 0.95], cfg, table_z=0.90, table_edge_dx=0.05); g["table_z"], round(g["table_edge_x"], 3)
        (0.9, 0.28)
    """
    from agentic_humanoids.real.executor import hand_target

    p = np.asarray(point, float)
    ext = [float(v) for v in cfg.press_point.button_extents_m]
    y = float(yaw_rad or 0.0)
    fwd = np.array([np.cos(y), np.sin(y), 0.0])
    if table_z is None:
        tz, edge = 0.0, float(p[0])
    else:
        tz, edge = float(table_z), None if table_edge_dx is None else float(p[0] - table_edge_dx)
    return {"center": p + 0.5 * ext[0] * fwd, "extents": ext, "press_point": p, "hand_target": hand_target(p, cfg, y),
            "yaw_rad": y, "top_z": float(p[2] + 0.5 * ext[2]), "table_z": tz, "object_id": "point", "table_edge_x": edge}  # fmt: skip


def hand_tool(cfg: RealConfig) -> dict[str, Any] | None:
    """The press tool taken from the hand model (``press_point.tool_hand_pose``; None when that is null): the front
    face of the right hand's box in that pose, as ``press_contact_offset_m`` (ahead of the rubber-hand origin),
    ``press_contact_side_m`` ([left, up] of the hand's axis) and ``fist_half_size_m`` ([y, z] half size of the face).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> hand_tool(load_real_config())
        {'press_contact_offset_m': 0.1645, 'press_contact_side_m': [0.0249, 0.0031], 'fist_half_size_m': [0.025, 0.0356]}
    """
    from agentic_humanoids.adapter.fk import RUBBER_HAND_OFFSET
    from agentic_humanoids.real.hand_model import load_hand_model

    pose = cfg.press_point.tool_hand_pose
    if pose is None:
        return None
    h = load_hand_model().hands["right"].poses[pose]
    lo, hi, o = np.asarray(h.box_min_m, float), np.asarray(h.box_max_m, float), RUBBER_HAND_OFFSET["right"]
    c = 0.5 * (lo + hi) - o
    return {"press_contact_offset_m": round(float(hi[0] - o[0]), 4), "press_contact_side_m": [round(float(c[1]), 4), round(float(c[2]), 4)],
            "fist_half_size_m": [round(float(0.5 * (hi[1] - lo[1])), 4), round(float(0.5 * (hi[2] - lo[2])), 4)]}  # fmt: skip


def skill_config(cfg: RealConfig, q_start: Any = None) -> RealConfig:
    """``cfg`` as this skill plans with it: the straight approach and the reach servo switched as
    ``press_point.approach`` / ``.servo`` say, the servo's hold distances ``press_point.standoff_m`` / ``.near_m``, the
    tool of :func:`hand_tool`, and (``q_start``: the robot's 29 joint angles now, ``press_point.start_from_measured_pose``)
    the clip's first and last pose.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> c = skill_config(load_real_config(), q_start=np.full(29, 0.1))
        >>> c.executor.approach.enabled, c.executor.servo.enabled, c.executor.approach.standoff_m, c.executor.servo.near_m
        (True, True, 0.1, 0.06)
        >>> c.gripper.press_contact_offset_m, c.export.controller_default_q_mj[:2], c.executor.press_depth_m, c.executor.approach.dwell_s
        (0.1645, [0.1, 0.1], 0.03, 0.6)
    """
    ex, pc = cfg.executor, cfg.press_point
    ap = {"enabled": bool(pc.approach)} | ({} if pc.standoff_m is None else {"standoff_m": float(pc.standoff_m)})
    sv = {"enabled": bool(pc.servo and pc.approach)} | ({} if pc.near_m is None else {"near_m": float(pc.near_m)})
    if pc.dwell_s is not None:
        ap["dwell_s"] = float(pc.dwell_s)
    exu = {"approach": ex.approach.model_copy(update=ap), "servo": ex.servo.model_copy(update=sv)}
    if pc.press_depth_m is not None:
        exu["press_depth_m"] = float(pc.press_depth_m)
    up: dict[str, Any] = {"executor": ex.model_copy(update=exu)}
    tool = hand_tool(cfg)
    if tool is not None:
        up["gripper"] = cfg.gripper.model_copy(update={k: tool[k] for k in ("press_contact_offset_m", "press_contact_side_m")})
        up["touch"] = cfg.touch.model_copy(update={"fist_half_size_m": tool["fist_half_size_m"]})
    if q_start is not None and pc.start_from_measured_pose:
        q0 = np.asarray(q_start, float).copy()
        q0[13:15] = 0.0  # waist roll / pitch: the adapter's contract wants exactly zero (the robot reads < 0.01 rad there)
        up["export"] = cfg.export.model_copy(update={"controller_default_q_mj": [round(float(v), 5) for v in q0]})
    return cfg.model_copy(update=up)


def plan_point(obs: PointObservation, cfg: RealConfig, step_dir: str | Path, writer: Any = None, yaw_rad: float = 0.0,
               table_z: float | None = None, table_edge_dx: float | None = None, request_id: str = "press_point",
               seed: int = 0, min_margin_m: float | None = None) -> dict[str, Any]:  # fmt: skip
    """Locate the observed point and plan its press. ``status``: ``SUCCEEDED`` (a checked reference is in
    ``reference_dir``), ``UNREACHABLE`` (API-1's reach margin is under ``press_point.min_reach_margin_m``, or
    under ``min_margin_m`` when given: nothing was planned), ``REFUSED`` (planned but not accepted: ``reason``) or ``FAILED`` (API-1 error). Also
    ``point``, ``hand_target``, ``geo``, ``reach``, and after planning ``plan``, ``arm``, ``duration_s``, ``servo_json``.

    Example (needs the bank ``runs/motiongen/bank/dc_real_v1``)::

        plan_point(synthetic_observation([0.33, -0.15, 0.95], cfg), cfg, "runs/real/x/look0")["status"]   # 'SUCCEEDED'
        plan_point(synthetic_observation([0.70, -0.15, 0.85], cfg), cfg, "runs/real/x/look0")["status"]   # 'UNREACHABLE'
    """
    from agentic_humanoids.real.executor import plan_press
    from agentic_humanoids.real.runtime import press_reachability

    from agentic_humanoids.real.encoder_offsets import corrected

    cfg = skill_config(cfg, q_start=corrected(np.asarray(obs.q29, float), cfg))
    loc = locate(obs, cfg)
    geo = button_geometry(loc["point"], cfg, yaw_rad, table_z, table_edge_dx)
    reach = press_reachability(geo["hand_target"], cfg)
    out: dict[str, Any] = {"status": "UNREACHABLE", "reason": None, "point": np.round(loc["point"], 4).tolist(),
                           "pixel": [round(float(v), 1) for v in obs.pixel], "depth_m": round(float(obs.depth_m), 4),
                           "hand_target": np.round(geo["hand_target"], 4).tolist(), "geo": geo,
                           "pelvis_xy_from_feet_m": loc["pelvis_xy_from_feet_m"],
                           "reach": {k: reach.get(k) for k in ("reachable", "reason", "margin_m")}}  # fmt: skip
    if geo["hand_target"][0] * np.cos(yaw_rad) + geo["hand_target"][1] * np.sin(yaw_rad) < cfg.press_point.min_hand_x_m:
        return out | {"status": "REFUSED", "too_close": True, "reason": f"the point is too close: the hand would be "
                      f"{geo['hand_target'][0]:.2f} m from the stance (< {cfg.press_point.min_hand_x_m:.2f} m)"}  # fmt: skip
    m = reach.get("margin_m")
    need = cfg.press_point.min_reach_margin_m if min_margin_m is None else float(min_margin_m)
    if isinstance(m, (int, float)):
        if m < need:
            return out | {"reason": f"out of reach by {-m:.3f} m" if m < 0 else f"in reach by {m:.3f} m only (< {need:.3f} m)"}
    elif reach.get("reachable") is False:
        return out | {"reason": f"out of reach ({reach.get('reason')})"}
    r = plan_press(geo, cfg, step_dir, writer, pelvis_xy=loc["pelvis_xy_from_feet_m"],
                   aim_from_pelvis=cfg.executor.aim_from_measured_pelvis, request_id=request_id, seed=seed)  # fmt: skip
    plan = r["plan"]
    out.update(plan=plan, arm=plan.get("api1", {}).get("arm") or "right")
    if r["status"] == "FAILED":
        err = plan.get("api1", {}).get("error") or {}
        return out | {"status": "FAILED", "reason": f"API-1: {err.get('message') or plan.get('api1', {}).get('state')}"}
    ap = plan.get("approach") or {}
    if cfg.press_point.require_approach and cfg.press_point.approach and not ap.get("ok"):
        return out | {"status": "REFUSED", "reason": f"no straight approach to this point ({ap.get('reason') or ap.get('error') or 'approach IK'})"}
    if r["status"] != "SUCCEEDED":
        why = r.get("reason") or "; ".join((plan.get("safety") or {}).get("failures") or [])
        return out | {"status": "REFUSED", "reason": why or "export checks failed"}
    ref = plan["export"].get("reference_dir")
    sj = None if ref is None else Path(ref) / cfg.export.motion_name / "servo.json"
    return out | {"status": "SUCCEEDED", "duration_s": float(r["info"]["duration_s"]), "reference_dir": ref,
                  "servo_json": str(sj) if sj is not None and sj.exists() and (plan.get("servo") or {}).get("enabled") else None}  # fmt: skip


def press_point(runtime: PressPointRuntime, cfg: RealConfig, out_dir: str | Path, writer: Any = None,
                yaw_rad: float = 0.0, table_z: float | None = None, table_edge_dx: float | None = None,
                request_id: str = "press_point", seed: int = 0) -> dict[str, Any]:  # fmt: skip
    """The skill (module doc): look, walk while the point cannot be pressed from here, plan, play. Returns the record
    it also writes to ``<out_dir>/press_point.json``: ``status`` (``SUCCEEDED`` = the press was played), ``error``
    (``code``, ``message``) or None, ``looks`` (one :func:`plan_point` summary per look), ``walks`` (commanded
    displacement per walk), ``play`` (the runtime's record), ``reference_dir``.

    Example (a runtime that sees the point in reach and plays nothing; needs the bank)::

        class Rt:
            def observe(self): return synthetic_observation([0.33, -0.15, 0.95], cfg)
            def walk(self, plan, d): return {}
            def play(self, ref, servo, d): return {"metrics": {}}
        press_point(Rt(), cfg, "runs/real/x")["status"]      # 'SUCCEEDED'
    """
    from agentic_humanoids.orchestrator.walk import load_walk_config, plan_walk

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pc = cfg.press_point
    rec: dict[str, Any] = {"skill_id": pc.skill_id, "request_id": request_id, "status": "ERROR", "error": None, "looks": [],
                           "walks": [], "play": None, "reference_dir": None}  # fmt: skip

    def done(code: str | None = None, msg: str = "") -> dict[str, Any]:
        rec["error"] = None if code is None else {"code": code, "message": msg}
        (out_dir / "press_point.json").write_text(json.dumps(rec, indent=1, default=_json))
        return rec

    stalled = 0
    for k in range(pc.max_walks + 1):
        obs = runtime.observe()
        if obs is None:
            return done("PERCEPTION_FAILED", f"look {k}: the point is not in the camera's view")
        p = plan_point(obs, cfg, out_dir / f"look{k}", writer, yaw_rad, table_z, table_edge_dx, f"{request_id}-{k}", seed)
        wcfg = load_walk_config(list(cfg.walk.overrides) + list(pc.walk_overrides))
        goal = wp = None
        if p["status"] in ("UNREACHABLE", "REFUSED") and k < pc.max_walks and not p.get("too_close"):
            goal = walk_goal(p, cfg, wcfg, out_dir / f"walk{k}" / "goal", yaw_rad, table_z, table_edge_dx, skip=stalled)
            wp = None if goal is None else plan_walk(p["hand_target"], wcfg.model_copy(update={"goal_xy_m": goal}))
        rec["looks"].append({key: p.get(key) for key in ("status", "reason", "point", "pixel", "depth_m", "hand_target",
                                                         "reach", "arm", "duration_s", "pelvis_xy_from_feet_m")})  # fmt: skip
        if p["status"] == "SUCCEEDED":
            rec.update(reference_dir=p["reference_dir"], step_dir=str(out_dir / f"look{k}"), arm=p["arm"], servo_json=p["servo_json"])
            if p["reference_dir"] is None:
                return done("INVALID_REQUEST", "planned, but no reference folder was written (no deploy writer)")
            rec["play"] = runtime.play(Path(p["reference_dir"]), None if p["servo_json"] is None else Path(p["servo_json"]),
                                       out_dir / f"look{k}")  # fmt: skip
            rec["status"] = "SUCCEEDED"
            return done()
        if p["status"] == "FAILED":
            return done("GENERATION_FAILED", p["reason"])
        if p.get("too_close"):
            return done("TARGET_UNREACHABLE", f"{p['reason']} after {len(rec['walks'])} walk(s); the robot cannot step back")
        if k == pc.max_walks:
            return done("TARGET_UNREACHABLE", f"{p['reason']} after {len(rec['walks'])} walk(s)")
        step = out_dir / f"walk{k}"
        if goal is None:
            return done("TARGET_UNREACHABLE", f"{p['reason']}; no stance in front of the point lets it be pressed "
                        f"(hand-target x tried: {pc.walk_goal_x_m})")  # fmt: skip
        if wp.get("error") or not wp.get("needed"):
            return done("TARGET_UNREACHABLE", f"{p['reason']}; walking does not help: "
                        f"{wp.get('error') or 'the point is already at the walk goal'}")  # fmt: skip
        step.mkdir(parents=True, exist_ok=True)
        (step / "walk.json").write_text(json.dumps(wp, indent=1, default=float))
        rec["walks"].append({"commanded_m": wp["displacement_m"], "why": p["reason"], **(runtime.walk(wp, step) or {})})
        moved = rec["walks"][-1].get("measured_m")
        if moved is not None and float(np.linalg.norm(moved)) < pc.walk_stall_m:
            stalled += 1  # the walker ignored it: ask for more next time
    return done("INTERNAL", "unreachable code")


def walk_goal(look: dict[str, Any], cfg: RealConfig, walk_cfg: Any, scratch: str | Path, yaw_rad: float = 0.0,
              table_z: float | None = None, table_edge_dx: float | None = None, skip: int = 0) -> list[float] | None:  # fmt: skip
    """Where a walk should bring the hand target of ``look`` (a :func:`plan_point` result) so that the point can be
    pressed from there: the first ``press_point.walk_goal_x_m`` (with the walk config's goal y) at which a dry plan of
    the point, as it will be seen after the walk, succeeds. The list starts with the farthest stance: SONIC's planner
    walks in whole steps and ends a short walk up to one step (0.12-0.15 m in the sim) past its target, which from the
    far edge of the reach is still in reach. Stances closer than the walk's ``min_distance_m`` are skipped (the robot
    is there, and cannot press), and so are the first ``skip`` stances (walks toward them did not move the robot).
    None = it cannot be pressed from any of them (too high, too low), so there is no reason to walk.

    Example (needs the bank ``runs/motiongen/bank/dc_real_v1``)::

        walk_goal(plan_point(synthetic_observation([0.75, -0.1, 0.85], cfg), cfg, d), cfg, load_walk_config(), d)  # [0.34, -0.1]
    """
    from agentic_humanoids.real.executor import plan_press

    c = skill_config(cfg)
    ht, pt = np.asarray(look["hand_target"], float), np.asarray(look["point"], float)
    for i, gx in enumerate(cfg.press_point.walk_goal_x_m[skip:]):
        d = np.array([ht[0] - float(gx), ht[1] - float(walk_cfg.goal_xy_m[1]) if walk_cfg.lateral else 0.0, 0.0])
        if float(np.linalg.norm(d)) < walk_cfg.min_distance_m:
            continue  # the robot stands there already, and the point is not pressable from here
        geo = button_geometry(pt - d, c, yaw_rad, table_z, table_edge_dx)
        r = plan_press(geo, c, Path(scratch) / f"dry{i}", None, request_id=f"dry{i}")
        if r["status"] == "SUCCEEDED" and (r["plan"].get("approach") or {}).get("ok"):
            return [float(gx), float(ht[1] - d[1])]
    return None


def _json(o: Any) -> Any:
    return o.tolist() if isinstance(o, np.ndarray) else float(o) if isinstance(o, (np.floating, np.integer)) else str(o)


def to_result(req: SkillRequest, rec: dict[str, Any], t0: float, run_dir: str | Path | None = None) -> ExecutionResult:
    """A :func:`press_point` record as an API-2 ``ExecutionResult``: metrics ``n_walks``, ``n_looks``, ``duration_s``
    plus the runtime's play metrics; the record itself under ``provenance.extra["press_point"]``.

    Example:
        >>> rec = {"status": "ERROR", "error": {"code": "PERCEPTION_FAILED", "message": "not in view"}, "looks": [], "walks": []}
        >>> r = to_result(SkillRequest(skill_id="press_point"), rec, 0.0); r.status.value, r.error.code.value
        ('ERROR', 'PERCEPTION_FAILED')
    """
    from agentic_humanoids.common.errors import make_error

    looks = rec.get("looks") or []
    met: dict[str, Any] = {"n_walks": float(len(rec.get("walks") or [])), "n_looks": float(len(looks)),
                           "duration_s": (looks[-1].get("duration_s") if looks else None)}  # fmt: skip
    met.update({k: v for k, v in ((rec.get("play") or {}).get("metrics") or {}).items() if isinstance(v, (int, float, bool)) or v is None})
    err = rec.get("error")
    return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status=rec["status"], metrics=met,
                           run_dir=None if run_dir is None else str(run_dir), timings=Timings(total_s=time.time() - t0),
                           error=None if err is None else make_error(err["code"], err["message"], stage="press_point"),
                           provenance=Provenance(skill_id=req.skill_id, extra={"press_point": json.loads(json.dumps(rec, default=_json))}))  # fmt: skip


def register_press_point(cfg: RealConfig, writer: Any = None, out_root: str | Path = "runs/real/press_point") -> None:
    """Make ``press_point`` an API-2 skill (``orchestrator.skill_executors``): after this,
    ``execute_skill(SkillRequest(skill_id="press_point", options={...}), runtime)`` runs :func:`press_point`.
    ``runtime`` is a :class:`PressPointRuntime`, or any object that carries one as ``runtime.press_point``. Request
    ``options``: ``yaw_rad`` (face direction, default 0), ``table_z`` and ``table_edge_dx_m`` (a table under the point: its height, and how far its near edge is in front of
    the point; :func:`button_geometry`).

    Example (a runtime that does not see the point):
        >>> from agentic_humanoids.orchestrator.execute_skill import execute_skill
        >>> from agentic_humanoids.orchestrator.skill_executors import unregister_skill_executor
        >>> from agentic_humanoids.real.config import load_real_config
        >>> import tempfile
        >>> class Blind:
        ...     extra = {}
        ...     def observe(self): return None
        >>> register_press_point(load_real_config(), out_root=tempfile.mkdtemp())
        >>> r = execute_skill(SkillRequest(skill_id="press_point"), Blind()); r.status.value, r.error.code.value
        ('ERROR', 'PERCEPTION_FAILED')
        >>> unregister_skill_executor("press_point")
    """
    from agentic_humanoids.common.errors import invalid_request
    from agentic_humanoids.orchestrator.skill_executors import register_skill_executor

    def run(req: SkillRequest, runtime: Any, *, run_dir: Any = None) -> ExecutionResult:
        t0 = time.time()
        o = req.options or {}
        d = Path(run_dir) if run_dir is not None else Path(out_root) / req.request_id
        rec = press_point(getattr(runtime, "press_point", runtime), cfg, d, writer, float(o.get("yaw_rad") or 0.0),
                          o.get("table_z"), o.get("table_edge_dx_m"), req.request_id, int(req.seed or 0))  # fmt: skip
        return to_result(req, rec, t0, d)

    def validate(req: SkillRequest) -> Any:
        o = req.options or {}
        bad = [k for k in ("yaw_rad", "table_z", "table_edge_dx_m") if o.get(k) is not None and not isinstance(o[k], (int, float))]
        return invalid_request(f"{req.skill_id}: options {bad} must be numbers", stage="request") if bad else None

    register_skill_executor(cfg.press_point.skill_id, run, validate)


def plan_press_point_step(executor: Any, req: SkillRequest, k: int, t0: float) -> ExecutionResult:
    """``press_point`` on one capture, plan only (``real.executor.RealPressExecutor`` calls this for
    ``press_point.skill_id``; nothing is driven). The point is ``req.options["pixel"]`` = [u, v] of the capture's
    image (its depth is the median of the valid depths in a 5 x 5 window), or ``req.target`` in the ``camera`` frame.
    A point that cannot be pressed from the capture's stance is an error here: the walk needs a runtime.

    Example (a capture and the bank are needed)::

        ex(SkillRequest(skill_id="press_point", options={"pixel": [459, 229]}), 0).status.value    # 'SUCCEEDED'
    """
    cfg, fr = executor.cfg, executor.perceiver.frame
    o = req.options or {}
    K, depth = np.asarray(fr.obs.K, float), np.asarray(fr.obs.depth, float)
    if o.get("pixel") is not None:
        u, v = (float(x) for x in o["pixel"])
        win = depth[max(0, int(v) - 2):int(v) + 3, max(0, int(u) - 2):int(u) + 3]
        win = win[np.isfinite(win) & (win > 0)]
        if win.size == 0:
            return executor._fail(req, "PERCEPTION_FAILED", f"no depth at pixel ({u:.0f}, {v:.0f})", t0)
        px, d = (u, v), float(np.median(win))
    elif req.target is not None and req.target.frame == "camera":
        c = np.asarray(req.target.position, float)
        px, d = (K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2]), float(c[2])
    else:
        return executor._fail(req, "INVALID_REQUEST", "press_point needs options.pixel or a target in the camera frame", t0)
    from agentic_humanoids.real.encoder_offsets import offsets_rad

    obs = PointObservation(px, d, K, depth.shape, np.asarray(fr.robot.q, float) + offsets_rad(cfg), fr.robot.pelvis_w.quat)
    step_dir = executor.out_dir / f"step{k}"
    p = plan_point(obs, cfg, step_dir, executor.writer, float(o.get("yaw_rad") or 0.0), o.get("table_z"), o.get("table_edge_dx_m"),
                   req.request_id, int(req.seed or 0))  # fmt: skip
    summ = {key: p.get(key) for key in ("status", "reason", "point", "pixel", "depth_m", "hand_target", "reach", "arm", "duration_s")}
    if p["status"] != "SUCCEEDED":
        code = {"UNREACHABLE": "TARGET_UNREACHABLE", "FAILED": "GENERATION_FAILED"}.get(p["status"], "NO_FEASIBLE_CANDIDATE")
        return executor._fail(req, code, p["reason"], t0, press_point=summ, step_dir=str(step_dir))
    executor.last = {"status": "SUCCEEDED", "step_dir": str(step_dir), **p["plan"]}
    extra = {"executed_on_robot": False, "press_point": summ, "plan": p["plan"], "step_dir": str(step_dir),
             "note": "planned + exported only; run it on the robot with scripts/real/g1_task.sh (docs/real_robot.md)"}  # fmt: skip
    return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="SUCCEEDED", run_dir=str(step_dir),
                           metrics={"duration_s": p["duration_s"]}, motion_path=p["plan"]["api1"].get("motion_path"),
                           timings=Timings(total_s=time.time() - t0), provenance=Provenance(skill_id=req.skill_id, extra=extra))  # fmt: skip
