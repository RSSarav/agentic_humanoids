#!/usr/bin/env python
"""PNG proof of what the UI's 3D view draws (``ui.sim3d.RobotModel``, rendered offscreen by MuJoCo EGL; no browser,
no robot): the Inspire-hand G1, and a recorded real ``rt/lowstate`` sample posed on it next to what the real page
drew before (SONIC's Dex3 G1 standing at ``q = 0``).

Usage (CPU; ``MUJOCO_GL=egl``; needs the SONIC checkout and ``scripts/setup/fetch_inspire_hand.sh``):
    PYTHONPATH=src .envs/sonic/bin/python scripts/ui/sim3d_snapshot.py --out runs/sim3d_snapshots \\
        [--lowstate runs/real/<run>/lowstate.npz] [--closing 0.6]

Writes ``<out>/inspire_model.png`` (front / side / right-hand close-up, fingers open and closed) and, with
``--lowstate``, ``<out>/lowstate_compare.png`` (before: Dex3 standing q = 0 | after: Inspire G1 posed from the
sample; full body and right arm close-up). Prints a JSON report (pelvis height, lowest foot body, joint spread).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
os.environ.setdefault("MUJOCO_GL", "egl")


def main(argv: list[str] | None = None) -> int:
    """Exit 0 when the images were written."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="runs/sim3d_snapshots", help="output folder (repo-relative or absolute)")
    ap.add_argument("--lowstate", default=None, help="a recorded lowstate.npz (q[29], imu_quat_wxyz[4])")
    ap.add_argument("--size", type=int, default=480, help="panel size (px)")
    ap.add_argument("--closing", type=float, default=0.7, help="finger closing (0..1) of the 'closed' hand panel")
    a = ap.parse_args(argv)

    import numpy as np
    from PIL import Image

    from agentic_humanoids.real.measured_state import closing_to_radians, measured_pose
    from agentic_humanoids.ui.config import load_ui_config
    from agentic_humanoids.ui.sim3d import RobotModel
    from agentic_humanoids.ui.sim3d_snapshot import label, snapshot

    out = Path(a.out) if Path(a.out).is_absolute() else REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    s3 = load_ui_config().sim3d
    kw = {"mesh_cell_m": s3.mesh_cell_m, "simplify_min_faces": s3.mesh_simplify_min_faces}
    ins, dex = RobotModel(hand_model="inspire", **kw), RobotModel(hand_model="dex3", **kw)
    si = ins.summary()
    rep: dict = {"inspire": {"hand_model": si["hand_model"], "note": si["note"], "nq": si["nq"], "bodies": len(si["bodies"]),
                             "faces_served": sum(x["nface"] for x in si["meshes"])}}  # fmt: skip
    if si["hand_model"] != "inspire":
        print(json.dumps(rep, indent=1))
        return 1
    S, h = a.size, s3.scene_view.standing_pelvis_height_m
    stand = {"root_pos": [0.0, 0.0, h], "root_quat_wxyz": [1.0, 0.0, 0.0, 0.0], "q": [0.0] * 29}
    closed = closing_to_radians([a.closing] * 4 + [a.closing, 1.0])

    def hand_cam(model, row, side="right"):
        from agentic_humanoids.ui.sim3d import _rotate_wxyz

        names = model.summary()["bodies"]
        w = model.body_poses(row)[names.index(f"{side}_wrist_yaw_link")]
        p = np.asarray(w[:3]) + _rotate_wxyz(w[3:7], [0.08, 0.0, 0.0])  # the palm: 8 cm along the hand
        return {"lookat": p, "distance": 0.5, "azimuth": 200.0, "elevation": -25.0}

    panels = [label(snapshot(ins, stand, width=S, height=S, azimuth=180.0), "Inspire G1 (3D view model), front"),
              label(snapshot(ins, stand, width=S, height=S, azimuth=120.0), "Inspire G1, three-quarter"),
              label(snapshot(ins, stand, width=S, height=S, **hand_cam(ins, stand)), "right hand: open (no reading)"),
              label(snapshot(ins, {**stand, "hand_q": {"right": closed}}, width=S, height=S, **hand_cam(ins, stand)),
                    f"right hand: closing {a.closing:g} (hand_q)")]  # fmt: skip
    Image.fromarray(np.concatenate(panels, axis=1)).save(out / "inspire_model.png")
    rep["inspire_model_png"] = str(out / "inspire_model.png")

    if a.lowstate:
        with np.load(a.lowstate) as z:
            q, imu = np.asarray(z["q"], float).reshape(29), np.asarray(z["imu_quat_wxyz"], float).reshape(4)
        pos, quat = measured_pose(q, imu)
        meas = {"root_pos": pos, "root_quat_wxyz": quat, "q": q.tolist()}
        names = si["bodies"]
        bp = np.asarray(ins.body_poses(meas))
        feet = [bp[names.index(n)][2] for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
        rep["lowstate"] = {"file": a.lowstate, "pelvis_height_m": pos[2], "root_quat_wxyz": quat,
                           "ankle_roll_link_z_m": [round(float(v), 4) for v in feet],
                           "q_abs_max_rad": round(float(np.abs(q).max()), 3),
                           "q_arms": [round(float(v), 3) for v in q[15:29]]}  # fmt: skip
        look = [0.0, 0.0, 0.6]
        cols = [
            [label(snapshot(dex, stand, width=S, height=S, lookat=look, azimuth=150.0), "BEFORE (real page): Dex3 G1, q = 0\n(not the robot's pose)"),
             label(snapshot(dex, stand, width=S, height=S, **hand_cam(dex, stand)), "BEFORE: right hand (Dex3), q = 0")],
            [label(snapshot(ins, meas, width=S, height=S, lookat=look, azimuth=150.0), "AFTER: Inspire G1 posed from\nrecorded rt/lowstate (measured)"),
             label(snapshot(ins, meas, width=S, height=S, **hand_cam(ins, meas)), "AFTER: right arm/hand, measured q\n(fingers open: no reading)")],
        ]  # fmt: skip
        grid = np.concatenate([np.concatenate(c, axis=0) for c in cols], axis=1)
        Image.fromarray(grid).save(out / "lowstate_compare.png")
        rep["lowstate_compare_png"] = str(out / "lowstate_compare.png")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
