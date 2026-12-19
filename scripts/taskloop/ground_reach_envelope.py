#!/usr/bin/env python3
"""Where can the planted, balanced DreamControl crouch put the Inspire pinch point? (taskloop/motion README "Ground reach")

For each DreamControl ``pick_ground`` clip given (``measure_ground_reach.py`` saves them as ``dc_*.npz``): plant +
balance it (``real.planted``), then at its grasp frame solve the right arm alone (7 joints inside the hard limits minus
``ik.joint_margin_rad``, legs / pelvis / waist as balanced) for the hand point ``--tip`` (wrist frame; default the grasp
planner's measured pinch centre) at each grid point with the wrist orientation of the approach in the grasp planner's
convention (``taskloop.motion.ground.wrist_rotation_rb``: ``side`` = fingers horizontal, ``top`` = fingers down), and
report the residual (position mm, orientation deg) and the CoM margin of that pose with the hands' extra mass. A point
is reachable when the residual is within ``ground_reach.ik_tol_m`` / ``rot_tol_deg`` and the CoM stays inside the feet
by ``safety.whole_body.min_com_support_margin_m``. The IK is started from the planted arm pose, the standing arm pose
and a forward reach; the best is kept (an unreachable point otherwise reports a local minimum).

Static (one frame): the full pipeline (``plan_ground_clip`` + export checks) is run by ``measure_ground_reach.py``.

``--min-pelvis-z`` is MEASUREMENT ONLY: it re-plants with another ``ground_pick.plant.min_pelvis_z_m`` (0.50 in
``configs/real/g1_real.yaml``) to show how much lower the hand would get at the hard crouch limit
(``safety.whole_body.min_pelvis_height_m`` 0.45); the pipeline itself always plants with the configured value.

    PYTHONPATH=src .envs/sonic/bin/python scripts/taskloop/ground_reach_envelope.py runs/taskloop/ground_reach_measure/m3/dc_*.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def pose_ik(q0: np.ndarray, hand: str, tip: np.ndarray, tgt_p: np.ndarray, tgt_R: np.ndarray, lo: np.ndarray, hi: np.ndarray,
            w_rot: float = 0.3, iters: int = 200) -> tuple[np.ndarray, float, float]:  # fmt: skip
    """Damped least squares on the arm's 7 joints for palm position ``tgt_p`` and wrist rotation ``tgt_R`` (pelvis
    frame); returns ``(q, position residual m, rotation residual deg)``.

    Example:
        >>> from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
        >>> ch = ArmChain("right", np.array([0.16, 0.0, 0.0])); q0 = np.zeros(29)
        >>> p, R = (x[0] for x in ch.tip_pos_rot(q0[None]))
        >>> q, ep, er = pose_ik(q0, "right", np.array([0.16, 0.0, 0.0]), p + [0.03, 0, -0.03], R, ch.lower, ch.upper)
        >>> ep < 1e-3, er < 1.0
        (True, True)
    """
    from scipy.spatial.transform import Rotation

    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    ch = ArmChain(hand, tip)
    idx = ch.free_idx
    q = np.array(q0, float)
    lam = 0.05

    def err(qq: np.ndarray) -> np.ndarray:
        p, R = (x[0] for x in ch.tip_pos_rot(qq[None]))
        rv = Rotation.from_matrix(tgt_R @ R.T).as_rotvec()  # angle x axis (a sin-based error has a false minimum at 180 deg)
        return np.concatenate([tgt_p - p, w_rot * rv])

    e = err(q)
    for _ in range(iters):
        J = np.zeros((6, len(idx)))
        for k, j in enumerate(idx):
            qq = q.copy()
            qq[j] += 1e-5
            J[:, k] = -(err(qq) - e) / 1e-5
        dx = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), e)
        qn = q.copy()
        qn[idx] = np.clip(q[idx] + dx, lo, hi)
        en = err(qn)
        if en @ en < e @ e:
            q, e, lam = qn, en, max(lam * 0.5, 1e-4)
        else:
            lam = min(lam * 4.0, 10.0)
        if e @ e < 1e-10:
            break
    p, R = (x[0] for x in ch.tip_pos_rot(q[None]))
    rot = float(np.degrees(np.arccos(np.clip((np.trace(tgt_R.T @ R) - 1) / 2, -1, 1))))
    return q, float(np.linalg.norm(tgt_p - p)), rot


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--x", type=float, nargs="+", default=[0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50])
    ap.add_argument("--y", type=float, nargs="+", default=[-0.25, -0.15, -0.05])
    ap.add_argument("--z", type=float, nargs="+", default=[0.03, 0.06, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35])
    ap.add_argument("--approach", nargs="+", default=["side", "top"], choices=["side", "top"])
    ap.add_argument("--palm-yaw", type=float, default=-1.5708, help="wrist y yaw (rad); the planner's pinch of a box ahead: -pi/2")
    ap.add_argument("--approach-yaw", type=float, default=0.0, help="side: fingers' yaw (rad)")
    ap.add_argument("--tip", type=float, nargs=3, default=[0.1953, 0.0486, 0.028],
                    help="hand point at the grasp, wrist frame (default: the planner's measured right-hand pinch centre)")
    ap.add_argument("--min-pelvis-z", type=float, default=None,
                    help="MEASUREMENT ONLY: plant with this ground_pick.plant.min_pelvis_z_m instead of the configured one")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies
    from agentic_humanoids.frames import quat_to_mat
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.real.config import load_real_config
    from agentic_humanoids.real.planted import plant_feet
    from agentic_humanoids.schemas import load_npz
    from agentic_humanoids.taskloop.motion.config import load_motion_config
    from agentic_humanoids.taskloop.motion.ground import com_margin, palm_pose_rb, wrist_rotation_rb

    rc, mc = load_real_config(), load_motion_config()
    g, w = mc.ground_reach, rc.safety.whole_body
    pc = rc.ground_pick.plant if a.min_pelvis_z is None else rc.ground_pick.plant.model_copy(update={"min_pelvis_z_m": a.min_pelvis_z})
    hand = g.arm
    tip = np.asarray(a.tip, float)
    ch = ArmChain(hand, tip)
    lo, hi = ch.lower + mc.ik.joint_margin_rad, ch.upper - mc.ik.joint_margin_rad
    qd = np.asarray(rc.export.controller_default_q_mj, float)
    fwd = qd.copy()
    fwd[ch.free_idx] = np.clip([-0.8, -0.1, 0.0, 0.3, 0.0, 0.0, 0.0], lo, hi)  # a forward reach (IK start only)
    knees = [BODY_NAMES.index("left_knee_link"), BODY_NAMES.index("right_knee_link")]
    rows, summary = [], []
    for cp in a.clips:
        m = load_npz(cp)
        P = plant_feet(m, pc, rc.export.controller_default_q_mj, time_scale=g.slow_down_factors[0],
                       wrist_extra_mass_kg=w.wrist_extra_mass_kg, wrist_extra_offset_m=w.wrist_extra_offset_m)  # fmt: skip
        c = int(P.contact_frame)
        q0 = np.asarray(P.q[c], float)
        rp, Rp = np.asarray(P.root_pos[c], float), quat_to_mat(np.asarray(P.root_quat[c], float))
        p0, _ = palm_pose_rb(P, c, hand, tip=tip)
        bal = P.provenance["planted"]["balance"]
        pos, _ = fk_bodies(q0[None], rp[None], np.asarray(P.root_quat[c : c + 1], float))
        kn = pos[0, knees]
        pitch = float(np.degrees(np.arctan2(Rp[0, 2], Rp[2, 2])))
        foot_err = float(P.provenance["planted"]["max_foot_error_m"])
        info = {"clip": Path(cp).name, "pelvis_z_m": round(float(rp[2]), 3), "pelvis_x_m": round(float(rp[0]), 3),
                "pelvis_pitch_deg": round(pitch, 1), "clip_min_pelvis_z_m": P.provenance["planted"]["clip_min_pelvis_z_m"],
                "knee_x_m": round(float(kn[:, 0].max()), 3), "knee_z_m": round(float(kn[:, 2].min()), 3),
                "max_foot_error_m": foot_err, "balance": {k: bal[k] for k in ("dx_m", "dz_m", "pitch_rad")},
                "clip_hand_point_rb": np.round(p0, 3).tolist()}  # fmt: skip
        summary.append(info)
        print(f"\n{json.dumps(info)}")
        if foot_err > 5e-3:
            print("  planting failed (feet not at the stance): skipped")
            continue
        starts = [q0, np.concatenate([q0[:15], qd[15:]]), np.concatenate([q0[:15], fwd[15:]])]
        for app in a.approach:
            Rt = wrist_rotation_rb(app, a.palm_yaw, a.approach_yaw)
            for z in a.z:
                line = []
                for x in a.x:
                    best = None
                    for y in a.y:
                        tgt = np.array([x, y, z])
                        sol = min((pose_ik(s, hand, tip, Rp.T @ (tgt - rp), Rp.T @ Rt, lo, hi) for s in starts),
                                  key=lambda r: (r[1] > g.ik_tol_m or r[2] > g.rot_tol_deg, r[1] + 0.002 * r[2]))  # fmt: skip
                        q, ep, er = sol
                        mm = P.copy(q=np.asarray(q, np.float32)[None], root_pos=rp[None], root_quat=np.asarray(P.root_quat[c:c + 1]),
                                    contact_frame=0, phases=[])  # fmt: skip
                        cm = float(com_margin(mm, hand=hand)[0])
                        ok = ep <= g.ik_tol_m and er <= g.rot_tol_deg and cm >= w.min_com_support_margin_m
                        r = {"clip": Path(cp).name, "approach": app, "x": x, "y": y, "z": z, "pos_res_mm": round(ep * 1000, 1),
                             "rot_res_deg": round(er, 1), "com_margin_m": round(cm, 4), "ok": bool(ok)}  # fmt: skip
                        rows.append(r)
                        if best is None or (r["ok"], -r["pos_res_mm"]) > (best["ok"], -best["pos_res_mm"]):
                            best = r
                    line.append(f"{'OK' if best['ok'] else '--'}{best['pos_res_mm']:4.0f}/{best['rot_res_deg']:3.0f}")
                print(f"  {app:4s} z={z:.2f}: " + "  ".join(f"x{x:.2f}:{s}" for x, s in zip(a.x, line)), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps({"min_pelvis_z_m": pc.min_pelvis_z_m, "tip": list(a.tip), "palm_yaw": a.palm_yaw,
                                           "clips": summary, "rows": rows}, indent=1))  # fmt: skip
        print(f"\nrows: {a.out}")


if __name__ == "__main__":
    main()
