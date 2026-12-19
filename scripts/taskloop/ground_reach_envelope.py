#!/usr/bin/env python3
"""Where can the planted, balanced DreamControl crouch put the Inspire pinch point? (taskloop/motion README "Ground reach")

For each DreamControl ``pick_ground`` clip given (``measure_ground_reach.py`` saves them as ``dc_*.npz``): plant +
balance it (``real.planted``), then at its grasp frame solve the right arm alone (7 joints inside the hard limits minus
``ground_reach.joint_margin_rad``, legs / pelvis / waist as balanced) for the hand point ``--tip`` (wrist frame; default the grasp
planner's measured pinch centre) at each grid point with the wrist orientation of the approach in the grasp planner's
convention (``taskloop.motion.ground.wrist_rotation_rb``: ``side`` = fingers horizontal, ``top`` = fingers down), and
report the residual (position mm, orientation deg) and the CoM margin of that pose with the hands' extra mass. A point
is reachable when the residual is within ``ground_reach.ik_tol_m`` / ``rot_tol_deg`` and the CoM stays inside the feet
by ``safety.whole_body.min_com_support_margin_m``. The IK is the pipeline's own (``taskloop.motion.pose_ik.arm_pose_ik``,
multi-start). Per (z, x) the table prints how many of the ``--y`` values are reachable and the smallest miss.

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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--x", type=float, nargs="+", default=[0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55])
    ap.add_argument("--y", type=float, nargs="+", default=[-0.35, -0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.0])
    ap.add_argument("--z", type=float, nargs="+", default=[0.03, 0.06, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40])
    ap.add_argument("--approach", nargs="+", default=["side"], choices=["side", "top"])
    ap.add_argument("--palm-yaw", type=float, default=-1.5708,
                    help="wrist y yaw (rad) RELATIVE to the fingers' yaw for side (the planner's right-hand pinch: -pi/2), absolute for top")
    ap.add_argument("--approach-yaw", type=float, nargs="+", default=[0.0], help="side: fingers' yaw (rad), one grid per value")
    ap.add_argument("--tip", type=float, nargs=3, default=[0.1953, 0.0486, 0.028],
                    help="hand point at the grasp, wrist frame (default: the planner's measured right-hand pinch centre)")
    ap.add_argument("--waist-yaw-max", type=float, default=None, help="IK waist yaw bound (default ground_reach.waist_yaw_max_rad; 0 = arm only)")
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
    from agentic_humanoids.taskloop.motion.pose_ik import arm_pose_ik

    rc, mc = load_real_config(), load_motion_config()
    g, w = mc.ground_reach, rc.safety.whole_body
    pc = rc.ground_pick.plant if a.min_pelvis_z is None else rc.ground_pick.plant.model_copy(update={"min_pelvis_z_m": a.min_pelvis_z})
    hand = g.arm
    tip = np.asarray(a.tip, float)
    idx = ArmChain(hand, tip).arm_idx
    wy_max = g.waist_yaw_max_rad if a.waist_yaw_max is None else a.waist_yaw_max
    qd = np.asarray(rc.export.controller_default_q_mj, float)
    knees = [BODY_NAMES.index("left_knee_link"), BODY_NAMES.index("right_knee_link")]
    rows, summary = [], []
    for cp in a.clips:
        m = load_npz(cp)
        P = plant_feet(m, pc, rc.export.controller_default_q_mj, time_scale=g.slow_down_factors[0],
                       wrist_extra_mass_kg=w.wrist_extra_mass_kg, wrist_extra_offset_m=w.wrist_extra_offset_m)  # fmt: skip
        c = int(P.contact_frame)
        q0 = np.asarray(P.q[c], float)
        rp, Rp = np.asarray(P.root_pos[c], float), quat_to_mat(np.asarray(P.root_quat[c], float))
        p0, R0 = palm_pose_rb(P, c, hand, tip=tip)
        bal = P.provenance["planted"]["balance"]
        pos, _ = fk_bodies(q0[None], rp[None], np.asarray(P.root_quat[c : c + 1], float))
        kn = pos[0, knees]
        foot_err = float(P.provenance["planted"]["max_foot_error_m"])
        info = {"clip": Path(cp).name, "pelvis_z_m": round(float(rp[2]), 3), "pelvis_x_m": round(float(rp[0]), 3),
                "pelvis_pitch_deg": round(float(np.degrees(np.arctan2(Rp[0, 2], Rp[2, 2]))), 1),
                "pelvis_yaw_deg": round(float(np.degrees(np.arctan2(Rp[1, 0], Rp[0, 0]))), 1),
                "clip_min_pelvis_z_m": P.provenance["planted"]["clip_min_pelvis_z_m"],
                "knee_x_m": round(float(kn[:, 0].max()), 3), "knee_z_m": round(float(kn[:, 2].min()), 3),
                "max_foot_error_m": foot_err, "balance": {k: bal[k] for k in ("dx_m", "dz_m", "pitch_rad")},
                "clip_hand_point_rb": np.round(p0, 3).tolist(), "planted": foot_err <= g.max_foot_error_m}  # fmt: skip
        summary.append(info)
        print(f"\n{json.dumps(info)}", flush=True)
        if foot_err > g.max_foot_error_m:
            print("  planting failed (feet not at the stance): skipped")
            continue
        stand = q0.copy()
        stand[idx] = qd[idx]
        for app in a.approach:
            for ayaw in a.approach_yaw if app == "side" else [0.0]:
                Rt = wrist_rotation_rb(app, a.palm_yaw + (ayaw if app == "side" else 0.0), ayaw)
                for z in a.z:
                    line = []
                    for x in a.x:
                        best = None
                        for y in a.y:
                            tgt = np.array([x, y, z])
                            sol = arm_pose_ik(q0, hand, tip, Rp.T @ (tgt - rp), Rp.T @ Rt, starts=[q0, stand], prefer=stand,
                                              joint_margin_rad=g.joint_margin_rad, w_rot=g.ik_w_rot, iters=g.ik_iters,
                                              n_random=g.ik_random_starts, pos_tol_m=g.ik_tol_m, rot_tol_deg=g.rot_tol_deg,
                                              waist_yaw_max_rad=wy_max)  # fmt: skip
                            mm = P.copy(q=np.asarray(sol.q, np.float32)[None], root_pos=rp[None], root_quat=np.asarray(P.root_quat[c:c + 1]),
                                        contact_frame=0, phases=[])  # fmt: skip
                            cm = float(com_margin(mm, hand=hand)[0])
                            ok = sol.ok and cm >= w.min_com_support_margin_m
                            r = {"clip": Path(cp).name, "approach": app, "approach_yaw": ayaw, "x": x, "y": y, "z": z,
                                 "waist_yaw_rad": round(float(sol.q[12] - q0[12]), 3),
                                 "pos_res_mm": round(sol.pos_res_m * 1000, 1), "rot_res_deg": round(sol.rot_res_deg, 1),
                                 "com_margin_m": round(cm, 4), "n_ok": sol.n_ok, "ok": bool(ok)}  # fmt: skip
                            rows.append(r)
                            if best is None or (r["ok"], -r["pos_res_mm"]) > (best["ok"], -best["pos_res_mm"]):
                                best = r
                        n_y = sum(1 for r in rows[-len(a.y):] if r["ok"])
                        line.append(f"{n_y}/{len(a.y)} {best['pos_res_mm']:3.0f}mm")
                    print(f"  {app:4s} yaw {np.degrees(ayaw):+4.0f} z={z:.2f}: " + "  ".join(f"x{x:.2f}:{s}" for x, s in zip(a.x, line)), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps({"min_pelvis_z_m": pc.min_pelvis_z_m, "tip": list(a.tip), "palm_yaw": a.palm_yaw,
                                           "waist_yaw_max_rad": wy_max,
                                           "grid": {"x": a.x, "y": a.y, "z": a.z}, "clips": summary, "rows": rows}, indent=1))  # fmt: skip
        print(f"\nrows: {a.out}")


if __name__ == "__main__":
    main()
