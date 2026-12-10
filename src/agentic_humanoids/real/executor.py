"""The ``executor`` slot of API-3 for the real G1: grounded box -> press point -> API-1 -> SONIC folder.

API-1 runs ``bank_only`` in this process by default; ``executor.generation_mode: live`` sends the same request to the
API-1 service (DreamControl generates the clip for this target on a GPU) with the agent's ``motion_prompt``, if any.

Nothing is sent to the robot here. A ``SUCCEEDED`` step means "a checked reference folder is ready to play"; the
result says so (``provenance.extra.executed_on_robot = False``) and carries the folder path and the run command.

The hand target is computed in the motion frame = the feet-anchored world of ``real.capture`` (pelvis over the origin
in DreamControl's stance, z = 0 at the soles): with the gantry rope slack the feet carry the robot and stay planted, so
the box position relative to the feet is what does not change between capture and execution. API-1 gets it as a
``robot_base`` target with an identity frame pose, so the bank clip (written in that same frame) needs no placement.

Example:
    >>> import numpy as np
    >>> from agentic_humanoids.real.config import load_real_config
    >>> cfg = load_real_config()
    >>> np.round(press_point([0.37, -0.15, 0.95], 0.0, [0.1, 0.1, 0.1], 1.0, cfg), 3).tolist()
    [0.32, -0.15, 0.97]
    >>> np.round(hand_target([0.32, -0.15, 0.97], cfg), 3).tolist()
    [0.305, -0.15, 0.97]
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.real.config import REPO_ROOT, RealConfig
from agentic_humanoids.schemas import ExecutionResult, Provenance, SkillRequest, Timings

__all__ = ["aim_point", "press_point", "hand_target", "press_geometry", "export_checked", "plan_press", "RealPressExecutor"]


def press_point(center, yaw_rad: float | None, extents, top_z: float, cfg: RealConfig) -> np.ndarray:
    """Centre of the box face toward the robot (``-x`` side), ``press_below_top_m`` under the top edge.

    For a box turned by ``yaw`` the near face is ``ex/2 |cos| + ey/2 |sin|`` in front of the centre.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> np.round(press_point([0.4, 0.0, 0.9], np.pi / 2, [0.1, 0.2, 0.1], 0.95, load_real_config()), 3).tolist()
        [0.3, 0.0, 0.92]
    """
    c = np.asarray(center, float)
    ex, ey, ez = (float(v) for v in extents)
    y = 0.0 if yaw_rad is None else float(yaw_rad)
    half = 0.5 * ex * abs(np.cos(y)) + 0.5 * ey * abs(np.sin(y))
    drop = cfg.perception.press_below_top_m
    z = float(c[2]) if ez < 2.0 * drop else float(top_z) - drop  # an object shorter than 2 x drop: press its middle
    return np.array([c[0] - half, c[1], z])


def hand_target(press_p, cfg: RealConfig, yaw_rad: float | None = None) -> np.ndarray:
    """Rubber-hand origin target: the fist surface (``hand_contact_offset_m`` ahead of it; with ``gripper.enabled`` the
    closed Inspire hand's front, ``gripper.press_contact_offset_m``, which sits ``gripper.press_contact_side_m``
    [left, up] of the hand's axis: right hand for a press point right of centre, mirrored in y on the left)
    ``press_depth_m`` into the face. The hand's axis is along the face's inward normal: +x turned by the box's
    ``yaw_rad`` (None / 0: straight ahead), which is the line ``real.approach`` drives the hand along.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config(overrides={"gripper": {"enabled": False}})
        >>> hand_target([0.3, 0.0, 1.0], cfg).round(3).tolist()
        [0.285, 0.0, 1.0]
        >>> hand_target([0.3, 0.0, 1.0], cfg, yaw_rad=np.pi / 2).round(3).tolist()   # face toward -y: hand along +y
        [0.3, -0.015, 1.0]
    """
    e = cfg.executor
    off = cfg.gripper.press_contact_offset_m if cfg.gripper.enabled else e.hand_contact_offset_m  # Inspire hand closed
    p = np.asarray(press_p, float)
    side = np.array([0.0, 0.0])
    if cfg.gripper.enabled:  # the front point is beside the hand's axis: right hand as given, left hand mirrored in y
        side = np.asarray(cfg.gripper.press_contact_side_m, float) * np.array([1.0 if p[1] <= 0.0 else -1.0, 1.0])
    y = float(yaw_rad or 0.0)
    fwd, left = np.array([np.cos(y), np.sin(y), 0.0]), np.array([-np.sin(y), np.cos(y), 0.0])
    return p + (e.press_depth_m - off) * fwd - side[0] * left - np.array([0.0, 0.0, side[1]])


def aim_point(hand, pelvis_xy, cfg: RealConfig) -> np.ndarray:
    """Where the clip's hand is solved to so that the real hand ends at ``hand``: the clip has the pelvis over the feet
    as in DreamControl's stance, the robot has it at ``pelvis_xy`` (``real.capture``; None = unknown, e.g. after a
    walk), so with ``executor.aim_from_measured_pelvis`` the aim moves by ``-pelvis_xy``; ``executor.target_bias_m``
    and the fitted feed-forward correction ``executor.aim_model`` (``b + B (hand - t0)``) are added in any case.

    Example (pelvis 2 cm behind the stance: aim 2 cm further forward):
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config(overrides={"executor": {"aim_from_measured_pelvis": True, "target_bias_m": [0.0, 0.0, 0.01]}})
        >>> aim_point([0.30, -0.20, 0.90], [-0.02, -0.01], cfg).round(3).tolist()
        [0.32, -0.19, 0.91]
        >>> aim_point([0.30, -0.20, 0.90], [-0.02, -0.01], load_real_config()).round(3).tolist()
        [0.3, -0.2, 0.9]
    """
    e = cfg.executor
    am = e.aim_model
    hand = np.asarray(hand, float)
    aim = hand + np.asarray(e.target_bias_m, float) + np.asarray(am.b, float) + np.asarray(am.B, float) @ (hand - np.asarray(am.t0, float))
    if e.aim_from_measured_pelvis and pelvis_xy is not None:
        aim[:2] -= np.asarray(pelvis_xy, float)[:2]
    return aim


def press_geometry(perceiver: Any, tgt: Any, cfg: RealConfig, offset_xy=(0.0, 0.0)) -> dict[str, Any]:
    """Box centre / extents / press point / hand target (motion frame) for one tabletop target, after the robot has
    walked ``offset_xy`` (the box then sits ``offset_xy`` closer).

    Example (a perceiver after ``perceive()`` is needed)::

        press_geometry(perceiver, perceiver.last_result.targets["box_1"], cfg)["hand_target"]   # array([0.305, -0.15, 0.97])
    """
    meta = perceiver.pc.meta_for(tgt.object_id, tgt.class_name)
    ext = list(meta.extents) if meta is not None else list(cfg.perception.box_extents_m)
    if getattr(tgt, "support_z", None) is not None:  # resting on a stand: its measured height, not the configured box's
        ext = ext[:2] + [round(float(tgt.top_z) - float(tgt.support_z), 4)]
    center =np.asarray(tgt.center_w, float) - np.array([float(offset_xy[0]), float(offset_xy[1]), 0.0])
    press = press_point(center, tgt.yaw_rad, ext, float(tgt.top_z), cfg)
    return {"center": center, "extents": ext, "press_point": press, "hand_target": hand_target(press, cfg, tgt.yaw_rad)}


def table_check_args(cfg: RealConfig, table_z: float | None, box_face_x: float | None = None,
                     hand_closed: bool = True) -> dict[str, Any]:  # fmt: skip
    """``safety_check`` keyword arguments for the table check: the Inspire hand's open + closed envelopes when the
    gripper is mounted (``hand_closed``: only the closed envelope, as for a press, where ``g1_task.sh`` closes the hand
    before streaming; a grasp opens and closes, so it checks both), else the wrist and the rubber-fist front; "over the table" starts ``table_edge_margin_m`` in
    front of the box's near face (``box_face_x``), else at ``table_check_min_x_m``.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> a = table_check_args(load_real_config(), 0.7, 0.32); a["table_z"], len(a["hand_points"]), a["table_check_min_x_m"]
        (0.7, 2, 0.3)
    """
    g = cfg.gripper
    if g.enabled:
        pts = g.points_closed if hand_closed else g.points_open + g.points_closed
    else:
        pts = [[0.0, 0.0, 0.0], [0.0415 + cfg.executor.hand_contact_offset_m, 0.0, 0.0]]
    min_x = g.table_check_min_x_m if box_face_x is None else round(float(box_face_x) - g.table_edge_margin_m, 4)
    return {"table_z": table_z, "hand_points": pts, "table_clearance_m": g.table_clearance_m,
            "table_check_min_x_m": min_x, "table_check_arms": tuple(g.table_check_arms)}


def export_checked(motion: Any, cfg: RealConfig, table_z: float | None = None,
                   box_face_x: float | None = None) -> tuple[dict, dict, dict]:  # fmt: skip
    """``sonic_arrays`` + ``safety_check``; if joint speed is the only failure, re-export once with the slow-down that
    brings it under the limit (at most 3x, the API-1 bound). Returns ``(arrays, info, safety)``.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> from agentic_humanoids.schemas import CanonicalMotion
        >>> a, i, s = export_checked(CanonicalMotion.standing(40, fps=20.0), load_real_config())
        >>> s["passed"], i["slow_down_factor"]
        (True, 2.0)
    """
    from agentic_humanoids.real.export import safety_check, sonic_arrays

    arrays, info = sonic_arrays(motion, cfg.export)
    tk = table_check_args(cfg, table_z, box_face_x)
    safety = safety_check(arrays, info, cfg.safety, **tk)
    lim, v = cfg.safety.max_joint_speed_rad_s, safety["metrics"]["max_joint_speed_rad_s"]
    speed_only = safety["failures"] and all(f.startswith("joint speed") for f in safety["failures"])
    if speed_only and cfg.export.slow_down_factor < 3.0:
        f = min(3.0, round(cfg.export.slow_down_factor * v / lim * 1.05 + 0.05, 1))
        arrays, info = sonic_arrays(motion, cfg.export.model_copy(update={"slow_down_factor": f}))
        safety = safety_check(arrays, info, cfg.safety, **tk)
        safety["note"] = f"slow-down raised from {cfg.export.slow_down_factor} to {f} (peak joint speed {v:.2f} rad/s)"
    return arrays, info, safety


def plan_press(geo: dict[str, Any], cfg: RealConfig, step_dir: str | Path, writer: Any = None, pelvis_xy=None,
               aim_from_pelvis: bool = True, after_walk=None, request_id: str = "press", skill_id: str = "press_button_stand", seed: int = 0,
               prompt: str | None = None) -> dict[str, Any]:  # fmt: skip
    """Plan, export and check one press from box geometry in the motion frame (no perception needed): API-1 (bank or
    live) -> ``export_checked`` -> ``<step_dir>/{plan.json, sonic_arrays.npz, reference/}``.

    ``geo``: ``center``, ``extents``, ``press_point``, ``hand_target`` (as :func:`press_geometry`), plus ``yaw_rad``,
    ``top_z``, ``table_z`` and optionally ``object_id``. ``pelvis_xy``: the pelvis offset from the stance measured at
    capture (recorded; used by ``aim_point`` when ``aim_from_pelvis``); ``after_walk``: the walk planned before this step (recorded only). Returns ``status``
    (``SUCCEEDED`` / ``ABORTED`` = safety check failed / ``FAILED`` = API-1 failed), ``plan`` (as written),
    ``mres`` (API-1 result), ``info`` (export info), ``hand_plan`` (rubber-hand path of the export), ``generation_s``.

    Example (needs the bank ``runs/motiongen/bank/dc_real_v1``)::

        g = {"center": c, "extents": [0.1] * 3, "press_point": p, "hand_target": hand_target(p, cfg), "yaw_rad": 0.0,
             "top_z": 1.0, "table_z": 0.9}
        plan_press(g, cfg, "runs/real/x/step0")["status"]       # 'SUCCEEDED'
    """
    from agentic_humanoids.motiongen.api import generate_motion
    from agentic_humanoids.real.export import write_reference_folder
    from agentic_humanoids.schemas.motion import load_npz

    step_dir = Path(step_dir)
    center, ext, press, hand = (np.asarray(geo[k], float) if k != "extents" else list(geo[k])
                                for k in ("center", "extents", "press_point", "hand_target"))  # fmt: skip
    aim = aim_point(hand, pelvis_xy if aim_from_pelvis else None, cfg)  # where the clip is solved to (see aim_point)
    mreq = {"request_id": f"{request_id}-api1", "skill_id": skill_id, "seed": seed,
            "target": {"position": [float(v) for v in aim], "frame": "robot_base",
                       "frame_pose_world": {"pos": [0.0, 0.0, 0.0], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]}},
            "options": {"mode": "bank_only", "out_dir": str(step_dir / "api1")}}  # fmt: skip
    plan = {"frame": "motion (feet-anchored world, z = 0 at the soles)", "object_id": geo.get("object_id"),
            "box_center": center.round(4).tolist(), "box_yaw_rad": geo.get("yaw_rad"), "box_extents_m": ext,
            "box_top_z_m": round(float(geo["top_z"]), 4), "table_z_m": None if geo.get("table_z") is None else round(float(geo["table_z"]), 4),
            "pelvis_xy_from_feet_m": pelvis_xy,
            "press_point": press.round(4).tolist(), "hand_target": hand.round(4).tolist(),
            "aim": aim.round(4).tolist(), "aim_shift_m": (aim - hand).round(4).tolist(),
            "target_bias_m": [float(v) for v in cfg.executor.target_bias_m], "aim_from_pelvis": bool(aim_from_pelvis),
            "after_walk_m": None if after_walk is None else [round(float(v), 4) for v in after_walk]}  # fmt: skip
    t1 = time.time()
    ex = cfg.executor
    if ex.generation_mode == "live":  # generated for this target by the API-1 service (GPU), not taken from the bank
        from agentic_humanoids.motiongen.service.client import MotionGenClient

        mreq |= {"num_candidates": ex.api1_num_candidates, "options": {"mode": "live"} | ({"prompt": prompt} if prompt else {})}
        mres = MotionGenClient(base_url=ex.api1_url, download_dir=step_dir / "api1").generate_motion(mreq, timeout_s=ex.api1_timeout_s)
    else:
        mres = generate_motion(mreq, cfg=dict(ex.motiongen_overrides))
    gen_s = time.time() - t1
    sel = next((c for c in (mres.candidates or []) if c.index == mres.selected_index), None)
    plan["api1"] = {"state": mres.state.value, "motion_path": mres.motion_path, "mode": ex.generation_mode,
                    "source": mres.provenance.extra.get("source"), "prompt": mres.provenance.prompt if prompt else None,
                    "generation_s": round(gen_s, 1), "valid_candidates": sum(1 for c in (mres.candidates or []) if c.valid),
                    "pre_ik_error_mm": None if sel is None or sel.metrics.get("contact_error_pre_ik_m") is None
                    else round(1000.0 * float(sel.metrics["contact_error_pre_ik_m"]), 1),
                    "error": None if mres.error is None else mres.error.model_dump(mode="json"),
                    **{k_: mres.provenance.extra.get(k_) for k_ in ("bank_entry", "bank_distance_m", "ik", "arm")}}  # fmt: skip
    step_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {"status": "FAILED", "plan": plan, "mres": mres, "info": None, "hand_plan": None, "generation_s": gen_s}
    if mres.state.value != "SUCCEEDED":
        (step_dir / "plan.json").write_text(json.dumps(plan, indent=1, default=str))
        return out
    mp = Path(mres.motion_path)
    motion = load_npz(mp if mp.is_absolute() else REPO_ROOT / mp)
    if ex.lean_gain and motion.contact_frame is not None:  # the body's balance shift while the arm is out
        from agentic_humanoids.real.balance import com_shift_xy

        extra = cfg.safety.whole_body.wrist_extra_mass_kg if cfg.gripper.enabled else 0.0
        d = com_shift_xy(motion, int(motion.contact_frame), 0, extra)
        shift = np.r_[ex.lean_gain * d, 0.0]
        aim = aim + shift
        plan["lean"] = {"com_shift_xy_m": np.round(d, 4).tolist(), "gain": ex.lean_gain, "aim_shift_m": shift.round(4).tolist()}
        plan["aim"], plan["aim_shift_m"] = aim.round(4).tolist(), (aim - hand).round(4).tolist()
        if not cfg.executor.approach.enabled:  # nothing re-solves the arm later: ask API-1 again for the shifted aim
            if ex.generation_mode == "live":
                plan["lean"]["note"] = "live mode without executor.approach: the shift is recorded, not applied"
            else:
                mreq["target"]["position"] = [float(v) for v in aim]
                mreq["request_id"] += "-lean"
                m2 = generate_motion(mreq, cfg=dict(ex.motiongen_overrides))
                if m2.state.value == "SUCCEEDED":
                    mres, mp = m2, Path(m2.motion_path)
                    motion = load_npz(mp if mp.is_absolute() else REPO_ROOT / mp)
                    plan["api1"]["motion_path"] = m2.motion_path
                else:
                    plan["lean"]["error"] = None if m2.error is None else m2.error.message
                    aim = aim - shift
                    plan["aim"], plan["aim_shift_m"] = aim.round(4).tolist(), (aim - hand).round(4).tolist()
    if cfg.executor.approach.enabled:  # straight final approach along the face normal (real.approach)
        from agentic_humanoids.real.approach import shape_approach

        from agentic_humanoids.real.approach import standoff_for

        yaw = float(geo.get("yaw_rad") or 0.0)
        normal = np.array([-np.cos(yaw), -np.sin(yaw), 0.0])
        edge = geo.get("table_edge_x")
        plan["table_edge_x_m"] = round(float(ex.approach.table_edge_x_m if edge is None else edge), 4)
        plan["table_edge_perceived"] = edge is not None
        acfg = cfg
        if ex.servo.enabled:  # the holds (standoff, near the face) must fit the reach servo's correction cycles, and the
            from agentic_humanoids.real.reach_servo import hold_seconds  # first one must be clear of the table edge

            sv = ex.servo
            up = {"clear_back_m": max(ex.approach.clear_back_m, sv.clear_back_m),
                  "clear_lift_m": max(ex.approach.clear_lift_m, sv.clear_lift_m)}
            if sv.iterations_standoff:
                up["settle_s"] = max(ex.approach.settle_s, hold_seconds(sv, sv.iterations_standoff))
            if sv.iterations_near and sv.near_m > 0:
                up.update(near_m=sv.near_m, near_hold_s=hold_seconds(sv, sv.iterations_near))
            acfg = cfg.model_copy(update={"executor": ex.model_copy(update={"approach": ex.approach.model_copy(update=up)})})
        so = standoff_for(press, aim, normal, plan["table_edge_x_m"], acfg)
        shaped, rep = shape_approach(motion, aim, normal, acfg, side=plan["api1"].get("arm") or "right", standoff_m=so)
        plan["approach"] = rep
        if rep.get("ok"):
            motion = shaped
    if cfg.touch.plan_check != "off":  # the reference itself must not meet the table / box before the tool
        from agentic_humanoids.real.touch_bench import check_reference, scene_from_plan

        scene = scene_from_plan(plan, cfg)
        if scene is not None:
            chk = check_reference(motion, scene, aim - hand, cfg, side=plan["api1"].get("arm") or "right")
            plan["touch_check"] = {k_: chk.get(k_) for k_ in ("ok", "touched", "valid", "face", "collisions", "err_m", "press_depth_m", "min_table_clearance_m")}
            if not chk["ok"] and cfg.touch.plan_check == "refuse":
                (step_dir / "plan.json").write_text(json.dumps(plan, indent=1, default=str))
                return out | {"status": "ABORTED", "reason": f"reference meets {chk['collisions']} before the tool touches"}
    arrays, info, safety = export_checked(motion, cfg, plan.get("table_z_m"), float(press[0]))
    ref_dir = step_dir / "reference"
    np.savez(step_dir / "sonic_arrays.npz", **arrays)
    folder = write_reference_folder(arrays, ref_dir, cfg.export.motion_name, writer) if writer else None
    from agentic_humanoids.adapter.fk import effector_pos

    hand_plan = effector_pos(info["q_mj"], info["root_pos"], info["root_quat"], "right_rubber_hand"
                             if (plan["api1"].get("arm") or "right") == "right" else "left_rubber_hand")
    pf = info["press_frame"]
    plan["export"] = {k_: v for k_, v in info.items() if k_ not in ("q_mj", "root_pos", "root_quat")}
    plan["export"]["hand_at_press"] = None if pf is None else np.round(hand_plan[pf], 4).tolist()
    plan["export"]["reference_dir"] = None if folder is None else str(ref_dir)
    plan["safety"] = safety
    if folder is not None and ex.servo.enabled:  # the robot corrects the reach (real.reach_servo)
        from agentic_humanoids.real.reach_servo import servo_spec

        yaw = float(geo.get("yaw_rad") or 0.0)
        fr = (plan.get("approach") or {}).get("frames") if (plan.get("approach") or {}).get("ok") else None
        holds = None
        if fr and pf is not None:  # the holds in export frames (50 Hz, after the export's own slow-down)
            r = 50.0 * float(info["slow_down_factor"]) / float(motion.fps)
            c_ = fr["approach"][1]
            ef = lambda f: int(round(pf - (c_ - f) * r))
            holds = [(ef(fr["settle"][0]), ef(fr["settle"][1]), ex.servo.iterations_standoff)]
            if fr.get("near_hold"):
                holds.append((ef(fr["near_hold"][0]), ef(fr["near_hold"][1]), ex.servo.iterations_near))
        sv = servo_spec(arrays, pf, cfg, plan["api1"].get("arm") or "right", (-np.cos(yaw), -np.sin(yaw), 0.0), holds)
        (Path(folder) / "servo.json").write_text(json.dumps(sv, indent=1))
        plan["servo"] = {k_: sv.get(k_) for k_ in ("enabled", "reason", "holds", "checkpoints", "tool_at_hold")}
    (step_dir / "plan.json").write_text(json.dumps(plan, indent=1, default=str))
    out.update(status="SUCCEEDED" if safety["passed"] else "ABORTED", info=info, hand_plan=hand_plan)
    return out


class RealPressExecutor:
    """``(SkillRequest, k) -> ExecutionResult``: plan, export and check one press; never drives the robot.

    Args:
        perceiver: the :class:`~agentic_humanoids.real.runtime.RealTabletopPerceiver` that produced the scene graph.
        cfg: real config. out_dir: run folder (``<out_dir>/step<k>/`` gets ``motion.npz``, ``reference/``, ``plan.json``).
        writer: ``convert_single_motion`` (``real.export.load_writer``); None writes only the arrays (``.npz``).

    Example (needs the bank ``runs/motiongen/bank/dc_real_v1``, see ``scripts/real/build_dc_stand_bank.py``)::

        RealPressExecutor(perceiver, cfg, "runs/real/demo", writer)(req, 0).status.value      # 'SUCCEEDED'
    """

    def __init__(self, perceiver: Any, cfg: RealConfig, out_dir: str | Path, writer: Any = None) -> None:
        self.perceiver, self.cfg, self.out_dir, self.writer = perceiver, cfg, Path(out_dir), writer
        self.last: dict[str, Any] = {}
        self.walked_xy = np.zeros(2)          # planned walk so far: later steps plan from the predicted stance
        self.walks: list[dict[str, Any]] = []  # one record per walk_to step (walk.json contents + step dir)

    def _walk(self, req: SkillRequest, k: int, t0: float) -> ExecutionResult:
        """``walk_to``: SONIC planner commands that bring the press target to ``walk.goal_xy_m`` -> ``step<k>/walk.json``."""
        from agentic_humanoids.orchestrator.walk import load_walk_config, plan_walk

        res_tt = getattr(self.perceiver, "last_result", None)
        tgt = None if res_tt is None else res_tt.targets.get(req.object_id or "")
        if tgt is None:
            return self._fail(req, "PERCEPTION_FAILED", f"no tabletop target for object {req.object_id!r}", t0)
        geo = press_geometry(self.perceiver, tgt, self.cfg, self.walked_xy)
        plan = plan_walk(geo["hand_target"], load_walk_config(list(self.cfg.walk.overrides)))
        step_dir = self.out_dir / f"step{k}"
        step_dir.mkdir(parents=True, exist_ok=True)
        rec = {"skill_id": req.skill_id, "object_id": tgt.object_id, "frame": "robot at the previous stance (x fwd, y left)",
               "point": "hand target of the press", "step_dir": str(step_dir), **plan}  # fmt: skip
        (step_dir / "walk.json").write_text(json.dumps(rec, indent=1, default=float))
        extra = {"executed_on_robot": False, "walk": rec, "step_dir": str(step_dir),
                 "note": "planned only; the robot walks with scripts/real/g1_task.sh run (docs/real_robot.md Walking)"}  # fmt: skip
        if plan["error"]:
            self.last = {"status": "ERROR", "error": plan["error"], "walk": rec}
            from agentic_humanoids.common.errors import make_error

            return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="ERROR", run_dir=str(step_dir),
                                   error=make_error("TARGET_UNREACHABLE", plan["error"], stage="real"),
                                   timings=Timings(total_s=time.time() - t0), provenance=Provenance(skill_id=req.skill_id, extra=extra))  # fmt: skip
        self.walked_xy = self.walked_xy + np.asarray(plan["displacement_m"]) if plan["needed"] else self.walked_xy
        self.walks.append(rec)
        return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="SUCCEEDED", run_dir=str(step_dir),
                               metrics={"duration_s": plan["duration_s"]}, timings=Timings(total_s=time.time() - t0),
                               provenance=Provenance(skill_id=req.skill_id, extra=extra))  # fmt: skip

    def _fail(self, req: SkillRequest, code: str, msg: str, t0: float, **extra: Any) -> ExecutionResult:
        from agentic_humanoids.common.errors import make_error

        self.last = {"status": "ERROR", "error": msg, **extra}
        return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="ERROR",
                               error=make_error(code, msg, stage="real"), timings=Timings(total_s=time.time() - t0),
                               provenance=Provenance(skill_id=req.skill_id, extra={"executed_on_robot": False, **extra}))  # fmt: skip

    def __call__(self, req: SkillRequest, k: int) -> ExecutionResult:
        """Plan one press for ``req.object_id`` (see class docs).

        Example (bank needed)::

            res = ex(SkillRequest(skill_id="press_button_stand", object_id="box_1", target=...), 0)
        """
        t0 = time.time()
        if req.skill_id == self.cfg.walk.skill_id:
            return self._walk(req, k, t0)
        if req.skill_id == self.cfg.press_point.skill_id:  # scripted press of a camera point: real.press_point
            from agentic_humanoids.real.press_point import plan_press_point_step

            return plan_press_point_step(self, req, k, t0)
        if req.skill_id == self.cfg.pick.skill_id:  # pick with the Inspire hand: real.pick_step
            from agentic_humanoids.real.pick_step import plan_pick_step

            return plan_pick_step(self, req, k, t0)
        if self.cfg.gripper.enabled and self.cfg.gripper.hand_skills:  # close_hand / open_hand: real.hand_step
            from agentic_humanoids.real.hand_step import hand_action_of, plan_hand_step

            if hand_action_of(req.skill_id):
                return plan_hand_step(self, req, k, t0)
        if self.cfg.gripper.enabled and self.cfg.gripper.dc_policy_skills:  # DreamControl policy: real.dc_policy_step
            from agentic_humanoids.real.dc_policy_step import offered_ids, plan_dc_policy_step

            if req.skill_id in offered_ids():
                return plan_dc_policy_step(self, req, k, t0)
        res_tt = getattr(self.perceiver, "last_result", None)
        tgt = None if res_tt is None else res_tt.targets.get(req.object_id or "")
        if tgt is None:
            return self._fail(req, "PERCEPTION_FAILED", f"no tabletop target for object {req.object_id!r}", t0)
        # world = motion frame (heading = pelvis heading, yaw-free capture), shifted by any walk planned before this step
        geo = press_geometry(self.perceiver, tgt, self.cfg, self.walked_xy)
        geo.update(object_id=tgt.object_id, yaw_rad=tgt.yaw_rad, top_z=float(tgt.top_z), table_z=float(tgt.table_z))
        step_dir = self.out_dir / f"step{k}"
        pelvis_xy = self.perceiver.frame.extra.get("robot", {}).get("pelvis_xy_from_feet_m")
        prompt = (req.options or {}).get("motion_prompt") if self.cfg.executor.generation_mode == "live" else None
        r = plan_press(geo, self.cfg, step_dir, self.writer, pelvis_xy=pelvis_xy, aim_from_pelvis=not self.walks,
                       after_walk=self.walked_xy if self.walks else None, request_id=req.request_id,
                       skill_id=req.skill_id, seed=req.seed, prompt=prompt)  # fmt: skip
        plan, mres, gen_s = r["plan"], r["mres"], r["generation_s"]
        if r["status"] == "FAILED":
            code = mres.error.code.value if mres.error else "GENERATION_FAILED"
            return self._fail(req, code, f"API-1: {mres.error.message if mres.error else mres.state.value}", t0, plan=plan)
        if r.get("reason"):  # refused before export (touch.plan_check: the reference meets the table / box first)
            return self._fail(req, "NO_FEASIBLE_CANDIDATE", r["reason"], t0, plan=plan, step_dir=str(step_dir))
        info, safety, hand_plan, aim = r["info"], plan["safety"], r["hand_plan"], np.asarray(plan["aim"])
        pf = info["press_frame"]
        self.last = {"status": "SUCCEEDED" if safety["passed"] else "ABORTED", "step_dir": str(step_dir), **plan}
        extra = {"executed_on_robot": False, "plan": plan, "step_dir": str(step_dir),
                 "note": "planned + exported only; run it on the robot with scripts/real/g1_task.sh (docs/real_robot.md)"}  # fmt: skip
        met = {"duration_s": info["duration_s"], "max_joint_speed_rad_s": safety["metrics"]["max_joint_speed_rad_s"],
               "ee_err_plan_mm": None if pf is None else float(1000 * np.linalg.norm(hand_plan[pf] - aim))}  # fmt: skip
        tim = Timings(generation_s=gen_s, total_s=time.time() - t0)
        if not safety["passed"]:
            from agentic_humanoids.common.errors import make_error

            return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="ABORTED", metrics=met,
                                   motion_path=mres.motion_path, run_dir=str(step_dir), timings=tim,
                                   error=make_error("NO_FEASIBLE_CANDIDATE", "exported motion failed the gantry checks: " + "; ".join(safety["failures"])[:500], stage="real"),
                                   provenance=Provenance(skill_id=req.skill_id, extra=extra))  # fmt: skip
        return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="SUCCEEDED", metrics=met,
                               motion_path=mres.motion_path, run_dir=str(step_dir), timings=tim,
                               provenance=Provenance(skill_id=req.skill_id, extra=extra))  # fmt: skip
