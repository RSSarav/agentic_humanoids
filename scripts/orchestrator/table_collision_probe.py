#!/usr/bin/env python
"""Does the robot's hand collide with the table in Isaac? Push the right hand INTO the table top and measure.

The robot stands at the pick stance in front of the pick table (``configs/orchestrator_pick.yaml`` ``scenes.table``).
An IK reference (body fixed at the measured pelvis, side_palm hand orientation: fingers forward, plate vertical) moves
the right palm over a point on the table top, then commands the hand plate's lower edge ``--depth-m`` BELOW the top
surface, holds, and lifts again. A control trial commands the same depth in front of the table's front edge (no table
underneath). Every control step the measured ``right_wrist_yaw_link`` pose (simulator) places the hand collision
vertices (``configs/sim/hand_collision_vertices.npz``) in the world; the measured penetration is the table top minus the
lowest vertex inside the table's footprint. If Isaac collides hand and table, the table trial stops at ~0 mm while the
control trial reaches the commanded depth.

Writes ``<out>/result.json`` (per trial: commanded and measured lowest hand point, max penetration, palm tracking error,
pelvis displacement) and, with Isaac RTX (``AH_ISOLATE=bwrap``), ``<out>/<trial>/video/``.

Usage (GPU, sonic env, clifford):
    AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/table_probe.log env PYTHONPATH=src .envs/sonic/bin/python \
        scripts/orchestrator/table_collision_probe.py --out runs/orchestrator/pick/table_collision_probe_v1 --hard-exit

Example output (result.json, abridged):
    {"table": {"max_penetration_mm": 2.1, ...}, "control_in_front": {"lowest_below_top_mm": 55.0, ...}}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agentic_humanoids.frames import Pose, quat_from_yaw, quat_to_mat, quat_yaw  # noqa: E402
from agentic_humanoids.orchestrator.pick.config import load_pick_config  # noqa: E402


def hand_world(wpos, wquat, verts: np.ndarray) -> np.ndarray:
    """Hand vertices (wrist_yaw frame) in the world for a wrist pose.

    Example:
        >>> hand_world(np.zeros(3), np.array([1.0, 0, 0, 0]), np.array([[0.1, 0, 0]])).tolist()
        [[0.1, 0.0, 0.0]]
    """
    return verts @ quat_to_mat(np.asarray(wquat, dtype=np.float64)).T + np.asarray(wpos, dtype=np.float64)


def table_penetration(pts: np.ndarray, table: dict) -> tuple[float, float]:
    """(penetration below the top inside the footprint, lowest point inside the footprint - top), metres; 0 / nan
    when no vertex is over the table.

    Example:
        >>> t = {"center_xy": [0.85, 0.0], "top_size": [0.6, 1.0], "height_m": 0.86}
        >>> table_penetration(np.array([[0.7, 0.0, 0.84], [0.3, 0.0, 0.5]]), t)
        (0.02, -0.02)
    """
    cx, cy = table["center_xy"]
    sx, sy = table["top_size"]
    top = float(table["height_m"])
    m = (np.abs(pts[:, 0] - cx) <= sx / 2) & (np.abs(pts[:, 1] - cy) <= sy / 2)
    if not m.any():
        return 0.0, float("nan")
    zmin = float(pts[m, 2].min())
    return round(max(0.0, top - zmin), 6), round(zmin - top, 6)


def build_reference(rt, pcfg, palm_xy, plate_bottom_z: float, fps: float = 50.0):
    """Static-body arm reference: current pose -> above (plate bottom 0.12 m over ``plate_bottom_z``) -> down -> hold -> up."""
    from agentic_humanoids.orchestrator.pick.grasp import hand_axes_world, solve_hand_pose, to_pelvis_dir
    from agentic_humanoids.orchestrator.pick.reference import ARM_SLICE, min_jerk
    from agentic_humanoids.schemas import CanonicalMotion

    pel = rt.pelvis_pose()
    body = Pose(pel.pos.copy(), quat_from_yaw(float(quat_yaw(pel.quat))))
    q0 = np.asarray(rt.robot_state()["q"], dtype=np.float64)
    R = hand_axes_world([1.0, 0.0, 0.0])
    Rt = np.stack([to_pelvis_dir(body, c) for c in R.T], axis=1)
    half_plate = 0.044  # plate half width (vertices z +-0.044 m); with the plate vertical its lower edge is palm z - 0.044
    ik = pcfg.grasp.ik
    qs = [q0]
    wps = [plate_bottom_z + 0.12, plate_bottom_z, plate_bottom_z, plate_bottom_z + 0.12]
    info = []
    for z in wps:
        tgt = body.inverse().apply(np.array([palm_xy[0], palm_xy[1], z + half_plate]))
        q, inf = solve_hand_pose("right", qs[-1], tgt, Rt, w_finger=ik.w_finger, w_palm=ik.w_palm, iters=ik.iters, restarts=ik.restarts,
                                 margin=ik.joint_margin_rad, max_err_m=ik.max_err_m)  # fmt: skip
        qs.append(q)
        info.append({"plate_bottom_z": round(z, 4), "ik_err_mm": round(1000 * inf["pos_err_m"], 2)})
    durs = [2.0, 2.0, 2.0, 1.5]  # to above, down, hold, up
    arm = ARM_SLICE["right"]
    frames = []
    for (qa, qb), d in zip(zip(qs[:-1], qs[1:]), durs):
        n = int(round(d * fps))
        f = np.repeat(qa[None], n, 0)
        f[:, arm] = qa[arm] + min_jerk(n)[:, None] * (qb[arm] - qa[arm])
        frames.append(f)
    q = np.concatenate(frames + [np.repeat(qs[-1][None], int(fps), 0)])
    T = len(q)
    m = CanonicalMotion(q=q.astype(np.float32), root_pos=np.repeat(body.pos[None].astype(np.float32), T, 0),
                        root_quat=np.repeat(body.quat[None].astype(np.float32), T, 0), fps=fps,
                        provenance={"source": "table_collision_probe (IK, static body)"})  # fmt: skip
    return m, info, body


def _palm_cmd_z(ref) -> np.ndarray:
    """Commanded palm-point heights (world) of a static-body reference."""
    from agentic_humanoids.orchestrator.pick.reference import palm_pelvis

    body = Pose(np.asarray(ref.root_pos[0], dtype=np.float64), np.asarray(ref.root_quat[0], dtype=np.float64))
    return np.array([body.apply(palm_pelvis("right", np.asarray(q, dtype=np.float64)))[2] for q in ref.q])


def run_trial(rt, pcfg, name: str, palm_xy, depth_m: float, out: Path, verts: np.ndarray) -> dict:
    from agentic_humanoids.orchestrator.pick.grasp import hand_points

    t = pcfg.scenes.table
    top = float(t["height_m"])
    rt.reset(0, ARGS_SPAWN)
    rec = rt.start_video(out / name / "video", run=name) if hasattr(rt, "start_video") else None
    rt.hold(1.0, name="stand")
    ref, info, body = build_reference(rt, pcfg, palm_xy, top - depth_m)
    cmd_pts = hand_points(np.asarray(ref.q, dtype=np.float64), np.asarray(ref.root_pos), np.asarray(ref.root_quat), "right", 5)
    cmd_low = float(cmd_pts[:, :, 2].min())
    i_w = rt.body_names.index("right_wrist_yaw_link")
    n0 = len(rt.recorder)
    pel0 = rt.pelvis_pose().pos.copy()
    rt.set_video_label("phase", f"{name}: hand commanded {1000 * depth_m:.0f} mm below the table top") if rec is not None else None
    rt.execute(ref, name=name, align=True, max_s=12.0, extra_hold_s=0.2)
    a = rt.recorder.arrays()
    wp, wq = a["wrist_pos"][n0:, 1], a["wrist_quat"][n0:, 1]
    pen, low = [], []
    for k in range(len(wp)):
        pts = hand_world(wp[k], wq[k], verts)
        p, lo = table_penetration(pts, t)
        pen.append(p)
        low.append(float(pts[:, 2].min()) - top)
    pel1 = rt.pelvis_pose().pos.copy()
    rt.save_telemetry(str(out / name / "telemetry.npz"))
    palm_z = a["palm"][n0:, 1, 2]
    rt.stop_video(trial=name) if rec is not None else None
    del i_w
    return {"palm_xy": list(map(float, palm_xy)), "commanded_plate_bottom_below_top_mm": round(1000 * depth_m, 1),
            "commanded_lowest_point_rel_top_mm": round(1000 * (cmd_low - top), 1), "ik": info,
            "measured_lowest_point_rel_top_mm": round(1000 * float(np.nanmin(low)), 1),
            "max_penetration_into_table_mm": round(1000 * float(np.max(pen)), 1),
            "steps_with_penetration_gt_5mm": int(np.sum(np.asarray(pen) > 0.005)),
            "commanded_palm_min_z_rel_top_mm": round(1000 * (float(np.min(_palm_cmd_z(ref))) - top), 1),
            "measured_palm_min_z_rel_top_mm": round(1000 * (float(np.min(palm_z)) - top), 1),
            "first_step_lowest_point_rel_top_mm": round(1000 * float(low[0]), 1),
            "pelvis_moved_mm": round(1000 * float(np.linalg.norm(pel1[:2] - pel0[:2])), 1), "steps": int(len(wp)),
            "planning_body_w": np.round(body.pos, 4).tolist()}  # fmt: skip


ARGS_SPAWN = (0.25, 0.0, 0.0)


def main() -> None:
    global ARGS_SPAWN
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--depth-m", type=float, default=0.06, help="commanded hand-plate lower edge below the table top")
    ap.add_argument("--spawn", type=float, nargs=3, default=list(ARGS_SPAWN), help="pelvis x y yaw at reset (pick stance)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--hard-exit", action="store_true")
    a = ap.parse_args()
    ARGS_SPAWN = tuple(a.spawn)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from agentic_humanoids.orchestrator.config import load_orchestrator_config
    from agentic_humanoids.orchestrator.geometry import load_hand_vertices_cached
    from agentic_humanoids.orchestrator.pick.runtime import IsaacPickRuntime
    from agentic_humanoids.orchestrator.pick.scenes import task_scene
    from agentic_humanoids.orchestrator.video import make_video_session

    pcfg = load_pick_config()
    if os.environ.get("AH_ISOLATE") == "bwrap" or "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    video = None if a.no_video else make_video_session("table")
    spec = task_scene(pcfg, "t061", layout=0)
    spec = spec.model_copy(update={"objects": [o.model_copy(update={"pos": (o.pos[0], o.pos[1] + (2.0 if o.object_id != "table" else 0.0), o.pos[2])})
                                               for o in spec.objects]})  # objects moved out of the way  # fmt: skip
    rt = IsaacPickRuntime(load_orchestrator_config(), pcfg, spec, tracker_overrides={"gpu": 0}, video=video)
    verts = load_hand_vertices_cached("right")[::5]
    edge = float(pcfg.scenes.table["center_xy"][0]) - float(pcfg.scenes.table["top_size"][0]) / 2
    res = {"spawn": list(ARGS_SPAWN), "table": pcfg.scenes.table, "front_edge_x": edge, "video": None if video is None else video.describe()}
    # trial 1: palm over the table, plate (fingers forward, so the fingertips are 17.5 cm further in) pushed into the top
    res["table"] = run_trial(rt, pcfg, "table", (edge + 0.02, -0.18), a.depth_m, out, verts)
    print(json.dumps({"trial": "table", **res["table"]}), flush=True)
    # trial 2 (control): the same depth with the whole hand in front of the table (fingertips 4 cm short of the edge)
    res["control_in_front"] = run_trial(rt, pcfg, "control_in_front", (edge - 0.22, -0.18), a.depth_m, out, verts)
    print(json.dumps({"trial": "control_in_front", **res["control_in_front"]}), flush=True)
    t, c = res["table"], res["control_in_front"]
    res["verdict"] = ("hand and table COLLIDE (the table stops the hand)" if t["max_penetration_into_table_mm"] < 10.0
                      and c["measured_lowest_point_rel_top_mm"] < -0.5 * c["commanded_plate_bottom_below_top_mm"]
                      else "NO reliable hand-table collision measured (hand penetrates, or the control did not reach depth)")  # fmt: skip
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"verdict": res["verdict"]}), flush=True)
    rt.close()
    if a.hard_exit:
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
