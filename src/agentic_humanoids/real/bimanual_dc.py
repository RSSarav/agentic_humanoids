"""Two-hand box pick on the real G1 from DreamControl's released ``Bimanual_Pick_real`` clip, feet planted.

The clip (``bimanual_dc.clip_npz``, ``scripts/real/measure_dc_bimanual.py dump``) is a short squat to a 0.37 m wide box
on a 0.50 m platform: the open hands come in onto the box's two side faces, rest, and the legs lift it. Here:

* **Planted** (``real.planted.plant_feet`` with ``lift_hold_s``): both feet fixed at the controller's stance, the
  pelvis balanced over them, the clip played approach -> squeeze -> lift -> hold -> the same frames backwards (set down,
  back out), so the motion starts and ends standing with nothing held.
* **Where the hands go** (``real.pick_bimanual.clamp_geometry``): each paddle's pad point
  (``pick_bimanual.contact_offset_m``) ``pick_bimanual.squeeze_depth_m`` inside the face it presses on,
  ``thumb_below_top_m`` under the top, fingers along the box's depth, palms facing (as the clip's hands are).
* **Walk** (``orchestrator.walk.plan_walk``): brings the midpoint of the two contact points to the clip's.
* **Arms** (``real.pick_bimanual.pose_ik``, once per arm at the squeeze frame): each pad point onto its contact
  point with the box's wrist rotation; that joint change is blended in over ``arm_ramp_s``, held to the end of the
  set-down (the lift is the legs: the arms barely move relative to the pelvis) and blended out. Aimed at
  ``contact - bimanual_dc.tracking_offset_m`` (where the real pads stop relative to the plan; measure it first).
* ``ok``: geometry accepted, both IK solves within tolerance and ``max_ik_correction_m``, whole-body checks pass.

The squeeze is position-only: SONIC tracks joints, nothing measures the force (``pick_bimanual``'s estimate: a few N
per hand, a few hundred grams of box). Nothing here drives the robot.

Example (synthetic two-hand clip; a 0.30 m wide box where the clip's hands are, 0.4 m further: walk, then IK):
    >>> from agentic_humanoids.real.config import load_real_config
    >>> cfg = load_real_config(overrides={"bimanual_dc": {"clip_npz": "<demo>"}})
    >>> box = demo_box(cfg, dx=0.4)
    >>> p = plan_bimanual_dc(box, cfg)
    >>> p["walk"]["needed"], p["geometry"]["error"], p["ik"]["right"]["ok"], p["ik"]["left"]["ok"], p["ok"]
    (True, None, True, True, True)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.frames import quat_to_mat
from agentic_humanoids.real.config import REPO_ROOT, RealConfig
from agentic_humanoids.schemas import CanonicalMotion

__all__ = ["planted_bimanual_clip", "clip_pads", "plan_bimanual_dc", "demo_box", "look_motion", "box_in_view"]

SIDES = ("right", "left")
_CACHE: dict[tuple, CanonicalMotion] = {}


def _demo_source() -> CanonicalMotion:
    """A synthetic two-hand squat (tests): DreamControl-like hands beside a box, pelvis down 0.12 m and back."""
    from agentic_humanoids.real.planted import _demo_clip

    m = _demo_clip()
    q = m.q.astype(float).copy()
    # both arms forward, elbows bent, palms facing (MuJoCo order: left arm 15..21, right arm 22..28)
    for i0, s in ((15, 1.0), (22, -1.0)):
        q[:, i0 + 0] = -0.6  # shoulder pitch
        q[:, i0 + 1] = 0.25 * s  # shoulder roll (outward)
        q[:, i0 + 3] = 0.6  # elbow
        q[:, i0 + 4] = -1.4 * s  # wrist roll: palm towards the middle
    return m.copy(q=q.astype(np.float32), end_effector="right_rubber_hand")


def planted_bimanual_clip(cfg: RealConfig) -> CanonicalMotion:
    """DreamControl's two-hand clip, planted, with the lift and the way back (cached per config).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> m = planted_bimanual_clip(load_real_config(overrides={"bimanual_dc": {"clip_npz": "<demo>"}}))
        >>> m.provenance["planted"]["max_foot_error_m"] < 1e-3, [p.name for p in m.phases]
        (True, ['hold', 'reach', 'contact', 'retract'])
    """
    from agentic_humanoids.real.planted import plant_feet

    b = cfg.bimanual_dc
    key = (b.model_dump_json(), tuple(cfg.export.controller_default_q_mj), cfg.export.slow_down_factor,
           cfg.safety.whole_body.wrist_extra_mass_kg)  # fmt: skip
    if key not in _CACHE:
        if b.clip_npz == "<demo>":
            src = _demo_source()
        else:
            from agentic_humanoids.adapter.import_dc import import_dc_dict

            z = np.load(REPO_ROOT / b.clip_npz)
            d = {k: z[k] for k in z.files if k != "source"}
            if "grab_pos" not in d:  # the two-hand clip tags its box as squat_pos_real (measure_dc_bimanual.py)
                d["grab_pos"] = d["squat_pos_real"] if "squat_pos_real" in d else d["grab_pos_real"]
            src = import_dc_dict(d, b.dc_task, b.dc_kind, str(z["source"]), run_validation=False)
            c = min(int(src.contact_frame) + b.contact_shift_frames, len(src.q) - 2)
            src = src.copy(contact_frame=c)
        _CACHE[key] = plant_feet(src, b.plant, cfg.export.controller_default_q_mj, time_scale=cfg.export.slow_down_factor,
                                 wrist_extra_mass_kg=cfg.safety.whole_body.wrist_extra_mass_kg,
                                 lift_hold_s=b.lift_hold_s)  # fmt: skip
    return _CACHE[key]


def clip_pads(cfg: RealConfig, m: CanonicalMotion | None = None, frame: int | None = None) -> dict[str, np.ndarray]:
    """Pad points (``pick_bimanual.contact_offset_m`` on each wrist) of the planted clip at ``frame`` (default: its
    contact frame), motion frame; ``mid`` is their midpoint.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> p = clip_pads(load_real_config(overrides={"bimanual_dc": {"clip_npz": "<demo>"}}))
        >>> sorted(p), bool(p["left"][1] > p["right"][1])
        (['left', 'mid', 'right'], True)
    """
    from agentic_humanoids.real.pick import wrist_pose
    from agentic_humanoids.real.pick_bimanual import paddle_frame

    m = planted_bimanual_clip(cfg) if m is None else m
    c = int(m.contact_frame if frame is None else frame)
    out = {}
    for side in SIDES:
        p, R = wrist_pose(m.q[c], m.root_pos[c], m.root_quat[c], side)
        out[side] = np.asarray(p + R @ paddle_frame(cfg, side)["offset"], float)
    out["mid"] = (out["right"] + out["left"]) / 2.0
    return out


def _envelope(n: int, c: int, ce: int, ramp: int) -> np.ndarray:
    """0 .. min-jerk rise to 1 at ``c`` .. 1 through ``ce`` .. min-jerk fall over ``ramp`` frames .. 0.

    Example:
        >>> _envelope(12, 4, 6, 3).round(2).tolist()
        [0.0, 0.0, 0.21, 0.79, 1.0, 1.0, 1.0, 0.79, 0.21, 0.0, 0.0, 0.0]
    """
    t = np.arange(n, dtype=float)
    up = np.clip((t - (c - ramp)) / max(ramp, 1), 0.0, 1.0)
    dn = np.clip(1.0 - (t - ce) / max(ramp, 1), 0.0, 1.0)
    x = np.minimum(up, dn)
    return x**3 * (10 - 15 * x + 6 * x**2)


def demo_box(cfg: RealConfig, dx: float = 0.0, width: float = 0.30, depth: float = 0.25, height: float = 0.25) -> dict[str, Any]:
    """A box whose side faces sit where the planted clip's pads are, ``dx`` further ahead (tests and doctests).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> b = demo_box(load_real_config(overrides={"bimanual_dc": {"clip_npz": "<demo>"}}))
        >>> sorted(b)
        ['center', 'extents', 'table_z', 'top_z', 'yaw_rad']
    """
    mid = clip_pads(cfg)["mid"]
    top = float(mid[2]) + cfg.pick_bimanual.thumb_below_top_m
    return {"center": [float(mid[0]) + dx, float(mid[1]), top - height / 2], "extents": [depth, width, height],
            "top_z": top, "table_z": top - height, "yaw_rad": 0.0}  # fmt: skip


def plan_bimanual_dc(box: dict[str, Any], cfg: RealConfig, walk_overrides: list[str] | None = None, allow_walk: bool = True,
                     tracking_offset: bool = True, in_place: bool = False) -> dict[str, Any]:  # fmt: skip
    """Walk plan + planted two-hand clip with both arms on the box's faces, exported and checked (module doc).

    ``box``: ``center`` [x, y, z], ``extents`` [depth (x), width (y), height], ``top_z``, ``table_z`` (the support's
    top, or None) and ``yaw_rad``, robot frame now. ``in_place``: the clip as planted (no walk, no IK, no box): the
    test squat. ``allow_walk=False``: plan from where the robot stands (after a walk and a camera re-check).
    """
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.orchestrator.walk import load_walk_config, plan_walk
    from agentic_humanoids.real.export import safety_check, sonic_arrays
    from agentic_humanoids.real.pick_bimanual import clamp_geometry, paddle_frame, pose_ik

    b = cfg.bimanual_dc
    m = planted_bimanual_clip(cfg)
    c = int(m.contact_frame)
    pads = clip_pads(cfg, m)
    off = np.asarray(b.tracking_offset_m if tracking_offset else [0.0, 0.0, 0.0], float)
    out: dict[str, Any] = {"clip_pads_rb": {k: v.round(4).tolist() for k, v in pads.items()}, "tracking_offset_m": off.tolist(),
                           "in_place": bool(in_place), "box": box, "ik": {}, "walk": {"needed": False, "segments": [],
                           "displacement_m": [0.0, 0.0], "distance_m": 0.0, "error": None}}  # fmt: skip
    mc, ok_ik = m, True
    if in_place:
        out["geometry"] = {"error": None, "note": "test squat: no box"}
    else:
        geo = clamp_geometry(box["center"], box.get("yaw_rad", 0.0), box["extents"], box["top_z"], box.get("table_z"), cfg)
        out["geometry"] = {"error": geo["error"], "width_m": geo["width_m"], "depth_m": geo["depth_m"],
                           "contact_z_m": geo["contact_z_m"], "separation_m": geo["separation_m"],
                           "contacts_rb": {s: geo["hands"][s]["contact"].round(4).tolist() for s in SIDES}}  # fmt: skip
        if geo["error"]:
            ok_ik = False
        else:
            tgt = {s: np.asarray(geo["hands"][s]["contact"], float) - off for s in SIDES}
            mid = (tgt["right"] + tgt["left"]) / 2.0
            ov = list(walk_overrides if walk_overrides is not None else cfg.walk.overrides)
            walk = plan_walk(mid, load_walk_config(ov + [f"goal_xy_m=[{pads['mid'][0]:.4f},{pads['mid'][1]:.4f}]"]))
            if not allow_walk:
                walk = {**walk, "needed": False, "segments": [], "note": "walk not allowed (allow_walk=False)"}
            out["walk"] = walk
            shift = np.zeros(3)
            if walk["needed"]:
                shift[:2] = np.asarray(walk["point_after_m"], float)[:2] - mid[:2]
            Rc = quat_to_mat(np.asarray(m.root_quat[c], float))
            ce = int(m.provenance["planted"]["contact_end_frame"])
            env = _envelope(len(m.q), c, ce, int(round(b.arm_ramp_s * m.fps)))
            q = mc.q.astype(float).copy()
            for s in SIDES:
                t_after = tgt[s] + shift
                delta = float(np.linalg.norm(t_after - pads[s]))
                rec: dict[str, Any] = {"target_rb": t_after.round(4).tolist(), "delta_m": round(delta, 4)}
                if delta > b.max_ik_correction_m:
                    rec.update(ok=False, error=f"{s} pad point {delta:.3f} m from the clip's > bimanual_dc.max_ik_correction_m "
                                               f"{b.max_ik_correction_m}")  # fmt: skip
                else:  # one pose IK at the squeeze frame; the joint change is blended in, held to the set-down, out
                    ch = ArmChain(s, tuple(float(v) for v in paddle_frame(cfg, s)["offset"]))
                    pos_p = Rc.T @ (t_after - np.asarray(m.root_pos[c], float))
                    qn, e_pos, e_rot = pose_ik(ch, q[c], pos_p, Rc.T @ np.asarray(geo["rotation"], float), cfg)
                    dq = qn - q[c]
                    q += env[:, None] * dq[None, :]
                    rec.update(ok=bool(e_pos < b.ik_tol_m and e_rot < b.ik_rot_tol_deg), residual_m=round(e_pos, 5),
                               rot_err_deg=round(e_rot, 2), error=None if e_pos < b.ik_tol_m and e_rot < b.ik_rot_tol_deg
                               else f"{s} pose IK misses by {e_pos * 1000:.0f} mm / {e_rot:.1f} deg")  # fmt: skip
                out["ik"][s] = rec
                ok_ik = ok_ik and bool(rec["ok"])
            mc = mc.copy(q=q.astype(np.float32))
            sep = [float(np.linalg.norm(np.subtract(*[clip_pads(cfg, mc, f)[k] for k in SIDES]))) for f in range(c, ce)]
            out["separation_change_in_hold_m"] = round(max(sep) - min(sep), 4)
            got = clip_pads(cfg, mc)
            out["pads_after_ik_rb"] = {s: got[s].round(4).tolist() for s in SIDES}
            out["separation_after_ik_m"] = round(float(np.linalg.norm(got["left"] - got["right"])), 4)
    arrays, info = sonic_arrays(mc, cfg.export, whole_body=True)
    out.update({"motion": mc, "arrays": arrays, "info": info, "safety": safety_check(arrays, info, cfg.safety)})
    walk_ok = in_place or not out["walk"].get("error") or not allow_walk
    out["ok"] = bool(walk_ok and ok_ik and out["safety"]["passed"])
    out["grasp_time_s"] = info["press_time_s"]
    pl = mc.provenance.get("planted") or {}
    fps_out = len(arrays["joint_pos"]) / max(info["duration_s"], 1e-6)
    out["set_down_time_s"] = round(info["press_time_s"] + (int(pl.get("contact_end_frame", c)) - c) / mc.fps
                                   * cfg.export.slow_down_factor, 2) if fps_out else None  # fmt: skip
    return out


def look_motion(cfg: RealConfig) -> CanonicalMotion:
    """Bend down to look: the planted clip's descent (legs and pelvis, feet fixed) to ``look_depth_frac`` of the squat,
    arms and waist at the standing pose (out of the camera's view), held ``look_hold_s`` (robot seconds), the same way
    back. ``contact_frame`` is the first held frame. After a walk the box is below the head camera's view; bent, it is
    in view, and the capture's joint angles and IMU give the camera pose.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config(overrides={"bimanual_dc": {"clip_npz": "<demo>"}})
        >>> m = look_motion(cfg); q0 = np.asarray(cfg.export.controller_default_q_mj)
        >>> bool(np.allclose(m.q[:, 12:], q0[12:])), bool(m.root_pos[m.contact_frame, 2] <= m.root_pos[0, 2])
        (True, True)
    """
    from agentic_humanoids.schemas import Phase

    b = cfg.bimanual_dc
    m = planted_bimanual_clip(cfg)
    c = int(m.contact_frame)
    z = m.root_pos[: c + 1, 2].astype(float)
    target = z[0] - b.look_depth_frac * (z[0] - z.min())
    f = max(2, int(np.argmax(z <= target + 1e-9)))
    hold = int(round(b.look_hold_s * m.fps / max(cfg.export.slow_down_factor, 1e-6)))
    idx = np.concatenate([np.arange(0, f + 1), np.full(hold, f), np.arange(f, -1, -1)])
    q = m.q[idx].astype(float).copy()
    q[:, 12:] = np.asarray(cfg.export.controller_default_q_mj, float)[12:]
    n = len(idx)
    phases = [Phase("hold", 0, 1), Phase("reach", 1, max(2, f)), Phase("contact", f, f + hold + 1), Phase("retract", f + hold + 1, n)]
    return CanonicalMotion(q=q.astype(np.float32), root_pos=m.root_pos[idx].astype(float), root_quat=m.root_quat[idx].astype(float),
                           fps=float(m.fps), phases=phases, contact_frame=f, end_effector=m.end_effector,
                           provenance={"look": {"source_frame": f, "hold_frames": hold, "pelvis_z_m": round(float(m.root_pos[f, 2]), 4)}})  # fmt: skip


def box_in_view(m: CanonicalMotion, frame: int, box: dict[str, Any], cfg: RealConfig) -> float:
    """Fraction of the box's 8 corners (robot frame at the motion's stance) inside the head camera's image at
    ``frame``, the camera placed by FK from that frame's joints and pelvis orientation (as a capture would).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config(overrides={"bimanual_dc": {"clip_npz": "<demo>"}})
        >>> far = {"center": [1.2, 0.0, 0.5], "extents": [0.2, 0.3, 0.2], "yaw_rad": 0.0}
        >>> box_in_view(planted_bimanual_clip(cfg), 0, far, cfg)
        1.0
    """
    from agentic_humanoids.real.capture import Capture, frame_from_capture

    K = np.array([[607.0, 0.0, 323.7], [0.0, 607.6, 241.0], [0.0, 0.0, 1.0]])
    cap = Capture(rgb=np.zeros((480, 640, 3), np.uint8), depth_m=np.ones((480, 640)), K=K, q29=m.q[frame].astype(float),
                  imu_quat_wxyz=np.asarray(m.root_quat[frame], float), stamp="model", meta={})  # fmt: skip
    T = frame_from_capture(cap, cfg).obs.T_robot_base_cam
    R, t = quat_to_mat(np.asarray(T.quat, float)), np.asarray(T.pos, float)
    c, e = np.asarray(box["center"], float), np.asarray(box["extents"], float)
    corners = np.array([c + np.array([sx * e[0], sy * e[1], sz * e[2]]) / 2 for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    pc = (corners - t) @ R
    ok = pc[:, 2] > 0.2
    u = K[0, 0] * pc[:, 0] / np.where(ok, pc[:, 2], 1) + K[0, 2]
    v = K[1, 1] * pc[:, 1] / np.where(ok, pc[:, 2], 1) + K[1, 2]
    return float(np.mean(ok & (u >= 0) & (u < 640) & (v >= 0) & (v < 480)))
