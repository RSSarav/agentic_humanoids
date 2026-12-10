#!/usr/bin/env python3
"""Plan a chair push from one capture (``runs/real/<run>/rgbd.npz`` + ``lowstate.npz``, from ``g1_task.sh capture``).

Writes ``runs/real/<run>/push/``: ``plan.json`` (what was seen, hand targets, walk, checks), ``walk.json`` (for
``sonic_planner.py walk``), ``upper_body.json`` (start / push arm poses for ``--upper-body``) and ``seen.png``
(the capture with the chair backrest and the marker drawn). ``real.push_chair`` has the method.
Usage (planning machine, sonic env; normally through ``scripts/real/g1_task.sh chair plan``):
    PYTHONPATH=src <python> scripts/real/plan_push_chair.py --run <run>
    PYTHONPATH=src <python> scripts/real/plan_push_chair.py --rgbd snap.npz --out runs/real/chair_test   # no lowstate
Sample output:
    backrest 0.43 m ahead (y -0.15..+0.27, top 0.97 m); marker centre (2.62, +0.37) m (cut off: taken as a square)
    chair moves (+1.94, +0.31) m; robot walks 1.97 m; arms residual 0.000 m; CoM margin 0.061 m -> OK
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _frame(rgbd: str, lowstate: str | None, cfg):
    from agentic_humanoids.real.capture import Capture, frame_from_capture, load_capture

    if lowstate:
        return frame_from_capture(load_capture(rgbd, lowstate), cfg)
    z = np.load(rgbd)  # camera snapshot only (cam_stream.py /snapshot): robot taken as standing level at the default pose
    cap = Capture(rgb=z["rgb"], depth_m=z["depth_m"], K=z["K"], q29=np.asarray(cfg.export.controller_default_q_mj, float),
                  imu_quat_wxyz=np.array([1.0, 0, 0, 0]), stamp="snapshot", meta={})  # fmt: skip
    return frame_from_capture(cap, cfg)


def _draw(frame, plan: dict, path: Path) -> None:
    import cv2

    from agentic_humanoids.frames import quat_to_mat

    o = frame.obs
    img = cv2.cvtColor(np.asarray(o.rgb, np.uint8), cv2.COLOR_RGB2BGR)
    T = o.T_robot_base_cam
    R, t = quat_to_mat(np.asarray(T.quat, float)), np.asarray(T.pos, float)
    K = np.asarray(o.K, float)

    def px(p):
        c = R.T @ (np.asarray(p, float) - t)
        return (int(K[0, 0] * c[0] / c[2] + K[0, 2]), int(K[1, 1] * c[1] / c[2] + K[1, 2])) if c[2] > 0.05 else None

    s = plan["seen"]
    if "marker_center_m" in s:
        mx, my = s["marker_center_m"]
        for p in ([mx, my, 0.0],):
            q = px(p)
            q and cv2.drawMarker(img, q, (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
    for side, p in (plan.get("hand_targets_m") or {}).items():
        q = px(p)
        q and cv2.circle(img, q, 8, (0, 255, 0) if side == "left" else (255, 128, 0), 2)
    cv2.putText(img, "OK" if plan["ok"] else "REFUSED", (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 200, 0) if plan["ok"] else (0, 0, 255), 2)  # fmt: skip
    cv2.imwrite(str(path), img)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", help="runs/real/<run> with rgbd.npz + lowstate.npz")
    ap.add_argument("--rgbd", help="an RGB-D snapshot instead (robot assumed standing level)")
    ap.add_argument("--out", help="output folder (default runs/real/<run>/push)")
    a = ap.parse_args(argv)
    from agentic_humanoids.real.config import load_real_config
    from agentic_humanoids.real.push_chair import perceive, plan_push

    cfg = load_real_config()
    if a.run:
        rd = Path("runs/real") / a.run
        frame = _frame(str(rd / "rgbd.npz"), str(rd / "lowstate.npz"), cfg)
        out = Path(a.out or rd / "push")
    elif a.rgbd and a.out:
        frame, out = _frame(a.rgbd, None, cfg), Path(a.out)
    else:
        ap.error("give --run, or --rgbd with --out")
    out.mkdir(parents=True, exist_ok=True)
    p = plan_push(perceive(frame, cfg), cfg)
    (out / "plan.json").write_text(json.dumps(p, indent=1))
    if p.get("walk"):
        (out / "walk.json").write_text(json.dumps(p["walk"], indent=1))
    if p.get("upper_body"):
        (out / "upper_body.json").write_text(json.dumps(p["upper_body"]))
    _draw(frame, p, out / "seen.png")
    s = p["seen"]
    if "backrest_x_m" in s:
        print(f"backrest {s['backrest_x_m']:.2f} m ahead (y {s['backrest_y_m'][0]:+.2f}..{s['backrest_y_m'][1]:+.2f}, top "
              f"{s['backrest_top_m']:.2f} m)" + (f"; marker centre ({s['marker_center_m'][0]:.2f}, {s['marker_center_m'][1]:+.2f}) m"
              + (" (cut off: taken as a square)" if s.get("marker_cut_off") else "") if "marker_center_m" in s else ""))  # fmt: skip
    if p.get("walk"):
        d, w = p["chair_displacement_m"], p["walk"]
        print(f"chair moves ({d[0]:+.2f}, {d[1]:+.2f}) m; robot walks {w['distance_m']:.2f} m; arms residual "
              f"{max(p['ik_residual_m'].values()):.3f} m; CoM margin {p['com_support_margin_m']:.3f} m", end=" ")
    print(f"-> {'OK' if p['ok'] else 'REFUSED: ' + p['error']} ({out})")
    return 0 if p["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
