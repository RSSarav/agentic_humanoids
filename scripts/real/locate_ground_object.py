#!/usr/bin/env python3
"""Locate the object to pick from the ground in a capture (``real.ground_object``); print its grasp point.

Usage (planning machine, sonic env; normally through ``scripts/real/g1_task.sh ground``):
    PYTHONPATH=src <python> scripts/real/locate_ground_object.py --run <capture run> [--near X Y]
    PYTHONPATH=src <python> scripts/real/locate_ground_object.py --rgbd snapshot.npz --out runs/real/look
``--check-shift`` (with ``--near``): refuse a point farther than ``ground_pick.locate.max_recheck_shift_m`` from it.
Writes ``<run>/locate.json`` and ``<run>/locate.png`` (object outline, grasp point). The last stdout line is
``GRASP x y z`` then ``BOX cx cy top depth width support_z`` (robot frame now, m; support nan if not
seen), or ``NOT FOUND <why>``; exit code 0 / 1.
Sample output:
    top 0.358 m, top x 0.561..0.827 y -0.069..+0.061 (8120 points)
    GRASP 0.631 -0.004 0.358
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def _frame(run: str | None, rgbd: str | None, cfg):
    from agentic_humanoids.real.capture import Capture, frame_from_capture, load_capture

    if run:
        d = REPO / "runs/real" / run
        return frame_from_capture(load_capture(d / "rgbd.npz", d / "lowstate.npz"), cfg)
    z = np.load(rgbd)  # camera snapshot only: robot taken as standing level at the default pose
    cap = Capture(rgb=z["rgb"], depth_m=z["depth_m"], K=z["K"], q29=np.asarray(cfg.export.controller_default_q_mj, float),
                  imu_quat_wxyz=np.array([1.0, 0, 0, 0]), stamp="snapshot", meta={})  # fmt: skip
    return frame_from_capture(cap, cfg)


def _draw(frame, r: dict, path: Path) -> None:
    import cv2

    from agentic_humanoids.frames import quat_to_mat

    o = frame.obs
    img = cv2.cvtColor(np.asarray(o.rgb, np.uint8), cv2.COLOR_RGB2BGR)
    if r.get("pixel_box"):
        u, v, w, h = r["pixel_box"]
        cv2.rectangle(img, (u, v), (u + w, v + h), (0, 200, 0), 2)
    if r.get("grasp_rb"):
        T = o.T_robot_base_cam
        R, t = quat_to_mat(np.asarray(T.quat, float)), np.asarray(T.pos, float)
        pc = R.T @ (np.asarray(r["grasp_rb"], float) - t)
        K = np.asarray(o.K, float)
        if pc[2] > 0:
            cv2.drawMarker(img, (int(K[0, 0] * pc[0] / pc[2] + K[0, 2]), int(K[1, 1] * pc[1] / pc[2] + K[1, 2])), (0, 255, 255),
                           cv2.MARKER_CROSS, 18, 2)  # fmt: skip
    cv2.putText(img, "grasp %s" % r.get("grasp_rb") if not r.get("error") else r["error"][:60], (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)  # fmt: skip
    cv2.imwrite(str(path), img)


def main(argv: list[str] | None = None) -> int:
    from agentic_humanoids.real.config import load_real_config
    from agentic_humanoids.real.ground_object import locate_object  # noqa: F401

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="capture run under runs/real (rgbd.npz + lowstate.npz)")
    g.add_argument("--rgbd", help="camera snapshot .npz (no lowstate)")
    ap.add_argument("--near", nargs=2, type=float, metavar=("X", "Y"), help="search near this point (robot frame now, m)")
    ap.add_argument("--out", help="output folder (default: the run folder)")
    ap.add_argument("--check-shift", action="store_true",
                    help="with --near: fail if the grasp point is more than ground_pick.locate.max_recheck_shift_m from it")
    a = ap.parse_args(argv)
    cfg = load_real_config()
    frame = _frame(a.run, a.rgbd, cfg)
    hands = None
    if a.run:  # the robot's own hands, from the capture's joint angles and IMU, are not the object
        from agentic_humanoids.real.capture import load_capture
        from agentic_humanoids.real.ground_object import own_hand_points

        d = REPO / "runs/real" / a.run
        cap = load_capture(d / "rgbd.npz", d / "lowstate.npz")
        from agentic_humanoids.real.encoder_offsets import corrected

        hands = own_hand_points(corrected(cap.q29, cfg), cap.imu_quat_wxyz, cfg)
    r = locate_object(frame, cfg, a.near, hands)
    out = Path(a.out) if a.out else REPO / "runs/real" / a.run
    out.mkdir(parents=True, exist_ok=True)
    (out / "locate.json").write_text(json.dumps(r, indent=1))
    _draw(frame, r, out / "locate.png")
    if r["error"]:
        print(f"NOT FOUND {r['error']}")
        return 1
    if a.check_shift and a.near:
        sh = float(np.hypot(r["grasp_rb"][0] - a.near[0], r["grasp_rb"][1] - a.near[1]))
        r["shift_from_near_m"] = round(sh, 3)
        (out / "locate.json").write_text(json.dumps(r, indent=1))
        if sh > cfg.ground_pick.locate.max_recheck_shift_m:
            print(f"NOT FOUND grasp point {sh:.3f} m from the expected one > ground_pick.locate.max_recheck_shift_m "
                  f"{cfg.ground_pick.locate.max_recheck_shift_m}: wrong object, or the walk went wrong")
            return 1
    e = r["top_extent_m"]
    print(f"top {r['top_z_m']:.3f} m, top x {e['x'][0]:.3f}..{e['x'][1]:.3f} y {e['y'][0]:+.3f}..{e['y'][1]:+.3f} ({r['points']} points)")
    print("GRASP %.3f %.3f %.3f" % tuple(r["grasp_rb"]))
    ex = r["top_extent_m"]  # for the two-hand pick: top centre, depth (x), width (y), support height (or nan)
    print("BOX %.3f %.3f %.3f %.3f %.3f %s" % (*r["top_center_rb"], ex["x"][1] - ex["x"][0], ex["y"][1] - ex["y"][0],
                                            "nan" if r.get("platform_z_m") is None else "%.3f" % r["platform_z_m"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
