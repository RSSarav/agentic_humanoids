#!/usr/bin/env python
"""Does the robot's hand collide with the table in Isaac? Push the right hand INTO the table and measure.

The robot stands at the pick stance in front of the pick table (``configs/orchestrator_pick.yaml`` ``scenes.table``).
An IK reference (body fixed at the measured pelvis, side_palm hand orientation: fingers forward, plate vertical) moves
the right palm to a point at the table's front edge (fingers over the top), then commands the hand plate's lower edge
``--depth-m`` BELOW the top surface, holds, and lifts again. Three trials:

* ``table`` (edge / underside): the arm swings up from the standing pose straight to that point, so the hand meets
  the slab's FRONT EDGE and UNDERSIDE (run v3: the palm never passed the front edge, max x 0.537 m < 0.55 m);
* ``table_top_down`` (top surface): the hand first rises in front of the table (plate 0.10 m above the top), moves
  over it, then descends onto the TOP surface (the case the pick clearance gate is about);
* ``control_in_front``: the same depth in front of the table's front edge (no table underneath).

Measured (``table_collision_probe_v4``): ``table`` max 0.8 mm into the slab, palm ended 173 mm from its command (control
49 mm): the slab's edge / underside stop the hand. ``table_top_down``: 450 steps over the top, commanded 118.6 mm below it,
lowest hand vertex over the table -0.4 mm: the top surface stops the hand. Every control step the measured ``right_wrist_yaw_link`` pose (simulator) places the hand collision
vertices (``configs/sim/hand_collision_vertices.npz``) in the world; the measured penetration is how deep any vertex is
inside the table-top SLAB (footprint x [top - thickness, top]; distance to the nearest slab face it can leave by). Space
under the slab is free (a hand below the slab is not a penetration). If Isaac collides hand and table, the table trial
stays at ~0 mm and its palm ends much further from its commanded point than the control's.

``--reanalyze <out>`` recomputes the measured numbers from the saved ``<out>/<trial>/telemetry.npz`` on the CPU.

Writes ``<out>/result.json`` (per trial: commanded and measured lowest hand point, max penetration, palm tracking error,
pelvis displacement) and, with Isaac RTX (``AH_ISOLATE=bwrap``), ``<out>/<trial>/video/``.

Usage (GPU, sonic env, clifford):
    AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/table_probe.log env PYTHONPATH=src .envs/sonic/bin/python \
        scripts/orchestrator/table_collision_probe.py --out runs/orchestrator/pick/table_collision_probe_v1 --hard-exit

Example output (result.json, abridged; run table_collision_probe_v2):
    {"table": {"max_slab_penetration_mm": 0.8, "palm_final_w": [0.533, -0.232, 0.803], ...}, "verdict": "hand and table COLLIDE: ..."}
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


def slab_penetration(pts: np.ndarray, table: dict) -> tuple[float, int]:
    """(deepest vertex inside the table-top slab, metres; number of vertices inside). A vertex is inside when it is over
    the footprint and between the slab's underside and its top; its depth is the distance to the nearest face it can
    leave by (front edge, top, underside, sides).

    Example:
        >>> t = {"center_xy": [0.85, 0.0], "top_size": [0.6, 1.0], "height_m": 0.86, "top_thickness_m": 0.04}
        >>> slab_penetration(np.array([[0.70, 0.0, 0.85], [0.70, 0.0, 0.70], [0.30, 0.0, 0.85]]), t)
        (0.01, 1)
    """
    cx, cy = table["center_xy"]
    sx, sy = table["top_size"]
    top = float(table["height_m"])
    bot = top - float(table.get("top_thickness_m", 0.04))
    d = np.stack([pts[:, 0] - (cx - sx / 2), (cx + sx / 2) - pts[:, 0], pts[:, 1] - (cy - sy / 2), (cy + sy / 2) - pts[:, 1],
                  top - pts[:, 2], pts[:, 2] - bot], axis=1).min(axis=1)  # fmt: skip
    m = d >= 0.0
    return (round(float(d[m].max()), 6) if m.any() else 0.0), int(m.sum())


def measured_contact(wrist_pos: np.ndarray, wrist_quat: np.ndarray, palm: np.ndarray, verts: np.ndarray, table: dict) -> dict:
    """Measured hand-table numbers from recorded wrist poses (wxyz) and palm points of one trial.

    Top-surface numbers: ``steps_over_top`` counts steps with a hand vertex over the table footprint and ABOVE the top
    (the hand came from above); ``lowest_vertex_over_footprint_rel_top_mm`` is the lowest hand vertex over the footprint
    relative to the top, over the steps from the first such step on (None if the hand never got over the top).

    Example:
        >>> t = {"center_xy": [0.85, 0.0], "top_size": [0.6, 1.0], "height_m": 0.86, "top_thickness_m": 0.04}
        >>> r = measured_contact(np.array([[0.4, 0.0, 0.84]]), np.array([[1.0, 0, 0, 0]]), np.array([[0.44, 0.0, 0.84]]),
        ...                      np.array([[0.2, 0.0, 0.0]]), t)
        >>> r["max_slab_penetration_mm"], r["steps_touching_slab"], r["steps_over_top"], r["lowest_vertex_over_footprint_rel_top_mm"]
        (20.0, 1, 0, None)
        >>> measured_contact(np.array([[0.4, 0.0, 0.90], [0.4, 0.0, 0.859]]), np.array([[1.0, 0, 0, 0]] * 2),
        ...                  np.array([[0.44, 0.0, 0.9]] * 2), np.array([[0.2, 0.0, 0.0]]), t)["lowest_vertex_over_footprint_rel_top_mm"]
        -1.0
    """
    cx, cy = table["center_xy"]
    sx, sy = table["top_size"]
    top = float(table["height_m"])
    pen, n_in, over_top, low = [], [], [], []
    for k in range(len(wrist_pos)):
        pts = hand_world(wrist_pos[k], wrist_quat[k], verts)
        pk, n = slab_penetration(pts, table)
        pen.append(pk)
        n_in.append(n)
        fp = (np.abs(pts[:, 0] - cx) <= sx / 2) & (np.abs(pts[:, 1] - cy) <= sy / 2)
        over_top.append(bool(np.any(fp & (pts[:, 2] > top))))
        low.append(float(pts[fp, 2].min()) if fp.any() else np.inf)
    first = next((k for k, v in enumerate(over_top) if v), None)
    lowest = None if first is None else round(1000 * (min(low[first:]) - top), 1)
    pen_a = np.asarray(pen)
    return {"max_slab_penetration_mm": round(1000 * float(pen_a.max()), 1), "steps_touching_slab": int(np.sum(np.asarray(n_in) > 0)),
            "steps_with_penetration_gt_5mm": int(np.sum(pen_a > 0.005)), "palm_final_w": np.round(palm[-1], 4).tolist(),
            "palm_max_x_w": round(float(palm[:, 0].max()), 4), "steps_over_top": int(sum(over_top)),
            "lowest_vertex_over_footprint_rel_top_mm": lowest,
            "measured_palm_min_z_rel_top_mm": round(1000 * (float(palm[:, 2].min()) - float(table["height_m"])), 1)}  # fmt: skip


def build_reference(rt, pcfg, palm_xy, plate_bottom_z: float, fps: float = 50.0, pre=None):
    """Static-body arm reference: current pose -> [``pre`` = (palm xy, plate bottom z)] -> above (plate bottom 0.12 m
    over ``plate_bottom_z``) -> down -> hold -> up."""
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
    wps = [(palm_xy, z) for z in (plate_bottom_z + 0.12, plate_bottom_z, plate_bottom_z, plate_bottom_z + 0.12)]
    durs = [2.0, 2.0, 2.0, 1.5]  # to above, down, hold, up
    if pre is not None:
        wps, durs = [pre] + wps, [2.0] + durs
    info = []
    for xy, z in wps:
        tgt = body.inverse().apply(np.array([xy[0], xy[1], z + half_plate]))
        q, inf = solve_hand_pose("right", qs[-1], tgt, Rt, w_finger=ik.w_finger, w_palm=ik.w_palm, iters=ik.iters, restarts=ik.restarts,
                                 margin=ik.joint_margin_rad, max_err_m=ik.max_err_m)  # fmt: skip
        qs.append(q)
        info.append({"palm_xy": [round(float(v), 4) for v in xy], "plate_bottom_z": round(z, 4),
                     "ik_err_mm": round(1000 * inf["pos_err_m"], 2)})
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


def _palm_cmd(ref) -> np.ndarray:
    """Commanded palm points (world, (T, 3)) of a static-body reference."""
    from agentic_humanoids.orchestrator.pick.reference import palm_pelvis

    body = Pose(np.asarray(ref.root_pos[0], dtype=np.float64), np.asarray(ref.root_quat[0], dtype=np.float64))
    return np.array([body.apply(palm_pelvis("right", np.asarray(q, dtype=np.float64))) for q in ref.q])


def run_trial(rt, pcfg, name: str, palm_xy, depth_m: float, out: Path, verts: np.ndarray, pre=None) -> dict:
    from agentic_humanoids.orchestrator.pick.grasp import hand_points

    t = pcfg.scenes.table
    top = float(t["height_m"])
    rt.reset(0, ARGS_SPAWN)
    rec = rt.start_video(out / name / "video", run=name) if hasattr(rt, "start_video") else None
    rt.hold(1.0, name="stand")
    ref, info, body = build_reference(rt, pcfg, palm_xy, top - depth_m, pre=pre)
    cmd_pts = hand_points(np.asarray(ref.q, dtype=np.float64), np.asarray(ref.root_pos), np.asarray(ref.root_quat), "right", 5)
    cmd_low = float(cmd_pts[:, :, 2].min())
    i_w = rt.body_names.index("right_wrist_yaw_link")
    n0 = len(rt.recorder)
    pel0 = rt.pelvis_pose().pos.copy()
    rt.set_video_label("phase", f"{name}: hand commanded {1000 * depth_m:.0f} mm below the table top") if rec is not None else None
    rt.execute(ref, name=name, align=True, max_s=12.0, extra_hold_s=0.2)
    a = rt.recorder.arrays()
    pel1 = rt.pelvis_pose().pos.copy()
    rt.save_telemetry(str(out / name / "telemetry.npz"))
    rt.stop_video(trial=name) if rec is not None else None
    del i_w
    cmd_palm = _palm_cmd(ref)
    meas = measured_contact(a["wrist_pos"][n0:, 1], a["wrist_quat"][n0:, 1], a["palm"][n0:, 1], verts, t)
    return {"palm_xy": list(map(float, palm_xy)), "commanded_plate_bottom_below_top_mm": round(1000 * depth_m, 1),
            "commanded_lowest_point_rel_top_mm": round(1000 * (cmd_low - top), 1), "ik": info,
            "commanded_palm_min_z_rel_top_mm": round(1000 * (float(cmd_palm[:, 2].min()) - top), 1),
            "commanded_palm_max_z_rel_top_mm": round(1000 * (float(cmd_palm[:, 2].max()) - top), 1),
            "commanded_palm_final_w": np.round(cmd_palm[-1], 4).tolist(), **meas,
            "measured_palm_max_z_rel_top_mm": round(1000 * (float(a["palm"][n0:, 1, 2].max()) - top), 1),
            "pelvis_moved_mm": round(1000 * float(np.linalg.norm(pel1[:2] - pel0[:2])), 1), "steps": int(len(a["palm"]) - n0),
            "planning_body_w": np.round(body.pos, 4).tolist()}  # fmt: skip


def reanalyze(out: Path, table: dict, verts: np.ndarray) -> dict:
    """Recompute the measured numbers of every ``<out>/<trial>/telemetry.npz`` (CPU), keyed by trial name.

    Example:
        >>> reanalyze(Path("/nonexistent"), {}, np.zeros((1, 3)))
        {}
    """
    res = {}
    for f in sorted(out.glob("*/telemetry.npz")):
        a = np.load(f, allow_pickle=True)
        seg = np.asarray(a["segment"]).astype(str)
        k = seg == f.parent.name
        k = k if k.any() else np.ones(len(seg), bool)
        res[f.parent.name] = measured_contact(a["wrist_pos"][k, 1], a["wrist_quat"][k, 1], a["palm"][k, 1], verts, table) | {
            "measured_palm_max_z_rel_top_mm": round(1000 * (float(a["palm"][k, 1, 2].max()) - float(table["height_m"])), 1)}
    return res


def verdict(tab: dict, ctl: dict, max_pen_mm: float = 10.0, excess_mm: float = 50.0) -> str:
    """Plain verdict: the table stops the hand if no vertex goes deeper than ``max_pen_mm`` into the slab while the
    table trial's palm ends more than ``excess_mm`` further from its commanded point than the control's (free space;
    the control's own error is SONIC's tracking error for the same arm motion).

    Example (numbers of run table_collision_probe_v3):
        >>> verdict({"max_slab_penetration_mm": 0.8, "palm_final_w": [0.5334, -0.2315, 0.8025], "commanded_palm_final_w": [0.57, -0.18, 0.964]},
        ...         {"max_slab_penetration_mm": 0.2, "palm_final_w": [0.3688, -0.1734, 0.9305], "commanded_palm_final_w": [0.3287, -0.1792, 0.9581]})
        'hand and table COLLIDE: max 0.8 mm into the slab, table palm 173 mm from command, control 49 mm'
    """
    e_t = 1000 * float(np.linalg.norm(np.subtract(tab["palm_final_w"], tab["commanded_palm_final_w"])))
    e_c = 1000 * float(np.linalg.norm(np.subtract(ctl["palm_final_w"], ctl["commanded_palm_final_w"])))
    tail = f"max {tab['max_slab_penetration_mm']} mm into the slab, table palm {e_t:.0f} mm from command, control {e_c:.0f} mm"
    if tab["max_slab_penetration_mm"] >= max_pen_mm:
        return "hand PENETRATES the table: " + tail
    if e_t - e_c > excess_mm:
        return "hand and table COLLIDE: " + tail
    return "INCONCLUSIVE (the table trial tracked as well as the control): " + tail


def verdict_top_down(td: dict, max_pen_mm: float = 10.0) -> str:
    """Top-surface verdict: the hand came over the top (``steps_over_top`` > 0) and, commanded ``commanded_lowest_point_rel_top_mm``
    below the top, its lowest vertex over the footprint stayed within ``max_pen_mm`` of the top surface.

    Example (numbers of run table_collision_probe_v4):
        >>> verdict_top_down({"steps_over_top": 450, "lowest_vertex_over_footprint_rel_top_mm": -0.4, "commanded_lowest_point_rel_top_mm": -118.6,
        ...                   "max_slab_penetration_mm": 0.4})
        'TOP SURFACE STOPS THE HAND: commanded 118.6 mm below the top, lowest hand vertex over the table -0.4 mm (max 0.4 mm into the slab)'
        >>> verdict_top_down({"steps_over_top": 0})
        'NOT TESTED: the hand never got over the table top'
    """
    if not td.get("steps_over_top"):
        return "NOT TESTED: the hand never got over the table top"
    low, cmd = float(td["lowest_vertex_over_footprint_rel_top_mm"]), float(td["commanded_lowest_point_rel_top_mm"])
    tail = (f"commanded {-cmd:.1f} mm below the top, lowest hand vertex over the table {low:.1f} mm "
            f"(max {td['max_slab_penetration_mm']} mm into the slab)")
    if low >= -max_pen_mm and cmd < -max_pen_mm:
        return "TOP SURFACE STOPS THE HAND: " + tail
    return ("hand PENETRATES the top: " if low < -max_pen_mm else "INCONCLUSIVE: ") + tail


ARGS_SPAWN = (0.25, 0.0, 0.0)


def main() -> None:
    global ARGS_SPAWN
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--depth-m", type=float, default=0.06, help="commanded hand-plate lower edge below the table top")
    ap.add_argument("--spawn", type=float, nargs=3, default=list(ARGS_SPAWN), help="pelvis x y yaw at reset (pick stance)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--hard-exit", action="store_true")
    ap.add_argument("--reanalyze", action="store_true", help="CPU: recompute measured numbers from <out>/<trial>/telemetry.npz")
    a = ap.parse_args()
    ARGS_SPAWN = tuple(a.spawn)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.reanalyze:
        from agentic_humanoids.orchestrator.geometry import load_hand_vertices_cached

        rf = out / "result.json"
        res = json.loads(rf.read_text()) if rf.exists() else {}
        for name, m in reanalyze(out, load_pick_config().scenes.table, load_hand_vertices_cached("right")[::5]).items():
            res[name] = {**res.get(name, {}), **m}
        if "table" in res and "control_in_front" in res:
            res["verdict"] = verdict(res["table"], res["control_in_front"])
        if "commanded_lowest_point_rel_top_mm" in res.get("table_top_down", {}):
            res["verdict_top_down"] = verdict_top_down(res["table_top_down"])
        rf.write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps(res, default=str))
        return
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
    # trial 1b: from ABOVE: rise in front of the table (plate 0.10 m over the top), move over it, push down onto the top
    res["table_top_down"] = run_trial(rt, pcfg, "table_top_down", (edge + 0.02, -0.18), a.depth_m, out, verts,
                                      pre=((edge - 0.15, -0.18), float(pcfg.scenes.table["height_m"]) + 0.10))
    print(json.dumps({"trial": "table_top_down", **res["table_top_down"]}), flush=True)
    # trial 2 (control): the same depth with the whole hand in front of the table (fingertips 4 cm short of the edge)
    res["control_in_front"] = run_trial(rt, pcfg, "control_in_front", (edge - 0.22, -0.18), a.depth_m, out, verts)
    print(json.dumps({"trial": "control_in_front", **res["control_in_front"]}), flush=True)
    t, c = res["table"], res["control_in_front"]
    res["verdict"] = verdict(t, c)
    res["verdict_top_down"] = verdict_top_down(res["table_top_down"])
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"verdict": res["verdict"]}), flush=True)
    rt.close()
    if a.hard_exit:
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
