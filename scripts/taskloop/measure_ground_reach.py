#!/usr/bin/env python3
"""Measure the planted ground reach over grasp heights and forward distances (taskloop/motion README "Ground reach").

For each forward distance x and grasp height z (the grasp planner's pinch point, robot_base, each lateral --y; wrist orientation
of its side pinch by default), a LIVE DreamControl ``pick_ground`` clip is generated through API-1 (local server on
this computer's GPU, trajgen env) for the aim of that grasp (raised to ``ground_reach.dc_min_aim_z_m`` / moved out to
``dc_min_aim_x_m`` when inside them, so such points share one clip per seed), then planted + balanced, the arm solved
onto the grasp (``taskloop.motion.ground.plan_ground_clip``) and the reach and the rise exported with the hard
whole-body checks (``export_slowed``). One JSON line per (x, z, seed) and a summary table; ``results.json`` and the
clips (``dc_*.npz`` as generated, ``planted_*.npz`` the full planted clip) go to ``--out``. ``--scene`` adds the
kinematic MuJoCo floor / self-collision check of every planted clip that passes (``taskloop.motion.kincheck``).

Run (Legion, from the repository root; the API-1 server is started on ``--port`` if nothing answers there):
    PYTHONPATH=src .envs/sonic/bin/python scripts/taskloop/measure_ground_reach.py --port 8775 \\
        --heights 0.03 0.06 0.10 0.15 0.20 0.25 0.30 0.35 --forward 0.30 0.40 0.50 --seeds 0 1
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import numpy as np


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8775, help="API-1 port (not the UI's / another agent's)")
    ap.add_argument("--heights", type=float, nargs="+", default=[0.03, 0.06, 0.10, 0.15, 0.20, 0.25, 0.30])
    ap.add_argument("--forward", type=float, nargs="+", default=[0.25, 0.35, 0.45])
    ap.add_argument("--y", type=float, nargs="+", default=[-0.15], help="lateral grasp position(s) (right hand side: negative)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--approach", default="side", choices=["top", "side"], help="grasp planner convention (taskloop.grasp_plan)")
    ap.add_argument("--palm-yaw", type=float, default=-1.5708, help="wrist y yaw (rad); the planner's side pinch of a box ahead: -pi/2")
    ap.add_argument("--approach-yaw", type=float, default=0.0, help="side: fingers' yaw (rad)")
    ap.add_argument("--tip", type=float, nargs=3, default=[0.1953, 0.0486, 0.028],
                    help="hand point at the grasp, wrist frame (default: the planner's measured right-hand pinch centre, "
                         "configs/sim/inspire_grasp_geometry.yaml on wave9/fp-grasp)")
    ap.add_argument("--clips", nargs="*", default=[], help="directories of earlier runs whose dc_aim*.npz clips are reused")
    ap.add_argument("--clip-files", nargs="*", default=[],
                    help="OFFLINE: plant these DreamControl pick_ground clips (.npz) for every grid point instead of generating "
                         "(the aim only conditions DreamControl; the seed column is then the clip's index); no GPU, no API-1")
    ap.add_argument("--scene", default=None, help="sim robot scene.xml: kinematic floor / self-collision check of passing clips")
    ap.add_argument("--approach-m", type=float, default=None, help="final straight approach (default ground_reach.approach_m)")
    ap.add_argument("--no-collision", action="store_true", help="plan without the arms' self-collision check (to see what it costs)")
    ap.add_argument("--out", default=None, help="output dir (default runs/taskloop/ground_reach_measure/<time>)")
    a = ap.parse_args()

    from agentic_humanoids.common.runs import repo_root
    from agentic_humanoids.schemas import load_npz, save_npz
    from agentic_humanoids.schemas.api import MotionRequest
    from agentic_humanoids.taskloop.config import load_taskloop_config
    from agentic_humanoids.taskloop.motion.backends import make_backend
    from agentic_humanoids.taskloop.motion.config import load_motion_config
    from agentic_humanoids.taskloop.motion.export import PoseTracker
    from agentic_humanoids.taskloop.motion.ground import (dc_aim_rb, export_slowed, load_arm_collision, plan_ground_clip, reach_part,
                                                          rise_part, wrist_rotation_rb)  # fmt: skip

    cfg = load_taskloop_config()
    mc = load_motion_config()
    mc = mc.model_copy(update={"api1": mc.api1.model_copy(update={"port": a.port})})
    g = mc.ground_reach
    col = None if a.no_collision else load_arm_collision(g)
    print(f"arm collision model: {'none (arms unchecked)' if col is None else g.collision_scene}", flush=True)
    out = Path(a.out) if a.out else repo_root() / "runs/taskloop/ground_reach_measure" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    held = PoseTracker.controller_default().held
    offline = [load_npz(f) for f in a.clip_files]
    be = None if offline else make_backend(cfg, mc, {})
    if be is not None:
        await be.ensure()
    seeds = list(range(len(offline))) if offline else a.seeds
    R = wrist_rotation_rb(a.approach, a.palm_yaw, a.approach_yaw)
    tip = tuple(a.tip)
    clips: dict[tuple, object] = {}
    rows = []
    try:
        for x, y in [(x, y) for x in a.forward for y in a.y]:
            for z in a.heights:
                for seed in seeds:
                    grasp = np.array([x, y, z])
                    aim, notes = dc_aim_rb(grasp, g.arm, R, g, mc.reach.dc_tip_m, tip=tip)
                    key = (round(float(aim[0]), 3), round(float(aim[1]), 3), round(float(aim[2]), 3), seed)
                    row = {"x": x, "y": y, "z": z, "seed": seed, "aim_rb": [round(float(v), 3) for v in aim], "notes": notes}
                    name = f"dc_aim{aim[0]:.2f}_{aim[1]:.2f}_{aim[2]:.2f}_s{seed}.npz"
                    saved = out / name
                    have = next((Path(d) / name for d in [out, *a.clips] if (Path(d) / name).exists()), None)
                    if offline:
                        clips[key] = (offline[seed], None)
                        row["clip"] = Path(a.clip_files[seed]).name
                    elif key not in clips and have is not None:  # a re-run reuses the clips already generated
                        clips[key] = (load_npz(have), None)
                        if have != saved:
                            save_npz(clips[key][0], saved)
                    if key not in clips:
                        req = MotionRequest(skill_id=g.skill, end_effector=f"{g.arm}_rubber_hand", seed=seed,
                                            num_candidates=mc.api1.num_candidates, timeout_s=cfg.generation.timeout_s,
                                            options={"mode": "live", "variant": g.variant},
                                            target={"position": [float(v) for v in aim], "frame": "robot_base",
                                                    "frame_pose_world": {"pos": [0.0, 0.0, 0.0]}})  # fmt: skip
                        t0 = time.monotonic()
                        res = await be.generate(req, timeout_s=cfg.generation.timeout_s)
                        gen_s = round(time.monotonic() - t0, 1)
                        if res.state.value != "SUCCEEDED":
                            e = res.error
                            clips[key] = f"API-1 {res.state.value}: {e.code.value if e else '?'}: {(e.message if e else '')[:200]}"
                        else:
                            from agentic_humanoids.motiongen.service.client import local_motion_path

                            m = load_npz(local_motion_path(res))
                            save_npz(m, saved)
                            clips[key] = (m, gen_s)
                    c = clips[key]
                    if isinstance(c, str):
                        row.update({"ok": False, "stage": "generate", "error": c})
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                        continue
                    m, gen_s = c
                    row["gen_s"] = gen_s
                    row["dc_contact_frame"] = int(m.contact_frame) if m.contact_frame is not None else None
                    row["dc_min_pelvis_z_m"] = round(float(np.asarray(m.root_pos)[:, 2].min()), 3)
                    t0 = time.monotonic()
                    plan = await asyncio.to_thread(plan_ground_clip, m, grasp, g.arm, R, g, tip=tip, approach_m=a.approach_m, collision=col)
                    row["plan_s"] = round(time.monotonic() - t0, 2)
                    row["plan_ok"], row["plan_reasons"] = plan.ok, plan.reasons
                    row.update({k: plan.report.get(k) for k in ("ik_delta_m", "ik_residual_m", "rot_err_deg", "min_com_margin_m",
                                                                "com_margin_at_grasp_m", "min_pelvis_z_m", "max_foot_error_m",
                                                                "palm_before_ik_rb", "ik_static_residual_m", "ik_static_rot_deg",
                                                                "ik_starts_converged", "ik_at_joint_limit", "approach_residual_m",
                                                                "arm_limit_clip_rad", "waist_yaw_rad", "waist_yaw_clip_rad", "arm_collision",
                                                                "off_arm_collision", "grasp_poses_tried")})  # fmt: skip
                    row["balance_passes"] = len(plan.report.get("balance", []))
                    mid = f"x{x:.2f}_y{y:.2f}_z{z:.2f}_s{seed}"
                    ex, f, sn = await asyncio.to_thread(export_slowed, reach_part(plan), held, "ground_reach", out / "motions", mid, mc,
                                                        writer="builtin")  # fmt: skip
                    met = ex.meta["metrics"]
                    row.update({"export_ok": ex.checks.ok, "export_messages": ex.checks.messages, "slow_down": f, "slow_notes": sn,
                                "peak_joint_speed_rad_s": ex.checks.peak_joint_speed_rad_s, "reach_duration_s": ex.meta["duration_s"],
                                "export_metrics": {k: met.get(k) for k in met if isinstance(met.get(k), (int, float))}})  # fmt: skip
                    rise, rrep = rise_part(plan)
                    exr, fr, _ = await asyncio.to_thread(export_slowed, rise, PoseTracker(list(map(float, plan.motion.q[plan.hold_end]))).held,
                                                         "rise", out / "motions", mid + "_rise", mc, writer="builtin")  # fmt: skip
                    row.update({"rise_export_ok": exr.checks.ok, "rise_messages": exr.checks.messages, "rise_slow_down": fr,
                                "rise_peak_joint_speed_rad_s": exr.checks.peak_joint_speed_rad_s, "rise_duration_s": exr.meta["duration_s"]})
                    row["ok"] = bool(plan.ok and ex.checks.ok and exr.checks.ok)
                    save_npz(plan.motion, out / f"planted_{mid}.npz")
                    if a.scene and row["ok"]:
                        from agentic_humanoids.taskloop.motion.kincheck import check_motion_in_scene

                        kc = await asyncio.to_thread(check_motion_in_scene, a.scene, plan.motion)
                        row["kincheck"] = {mode: {c: {k: kc[mode][c][k] for k in ("frames", "max_penetration_m", "detail")}
                                                  for c in ("floor", "self")} for mode in ("as_simulated", "all_pairs")}  # fmt: skip
                    rows.append(row)
                    print(json.dumps(row, default=float), flush=True)
    finally:
        if be is not None:
            await be.close()
        (out / "results.json").write_text(json.dumps(rows, indent=1, default=float))
    print(f"\n{'x':>5} {'y':>5} {'z':>5} {'seed':>4} {'ok':>3} {'delta':>5} {'res_mm':>6} {'rot':>4} {'com_mm':>6} {'pelv_z':>6} {'speed':>5} {'slow':>4} "
          f"{'rise':>4} {'floor':>5} {'self':>5}  reasons")
    for r in rows:
        if r.get("stage") == "generate":
            print(f"{r['x']:5.2f} {r['y']:5.2f} {r['z']:5.2f} {r['seed']:4d}  -- {r['error'][:80]}")
            continue
        why = "; ".join(r["plan_reasons"] + r["export_messages"] + ([] if r["rise_export_ok"] else ["rise: " + "; ".join(r["rise_messages"])]))[:170]
        kc = (r.get("kincheck") or {}).get("all_pairs") or {}
        fl = f"{kc['floor']['max_penetration_m'] * 1000:5.0f}" if kc else "    -"
        sc = f"{kc['self']['max_penetration_m'] * 1000:5.0f}" if kc else "    -"
        print(f"{r['x']:5.2f} {r['y']:5.2f} {r['z']:5.2f} {r['seed']:4d} {'Y' if r['ok'] else 'n':>3} {r['ik_delta_m']:5.2f} {r['ik_residual_m'] * 1000:6.0f} "
              f"{r['rot_err_deg']:4.0f} {r['min_com_margin_m'] * 1000:6.0f} {r['min_pelvis_z_m']:6.3f} {r['peak_joint_speed_rad_s']:5.2f} "
              f"{r['slow_down']:4.1f} {r['rise_slow_down']:4.1f} {fl} {sc}  {why}")  # fmt: skip
    print(f"\nresults: {out / 'results.json'}")


if __name__ == "__main__":
    asyncio.run(main())
