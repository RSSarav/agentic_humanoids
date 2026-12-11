#!/usr/bin/env python3
"""Video and still sheet of a press_point bench run (scripts/real/press_point_sim.py): the sim's own scene
(<run>/sim/press_scene.xml: the robot with the Inspire-sized hand boxes, the solid button and the table) replayed from
the sim's TRUE logs: robot state (state*.csv), where the button stood (result.json ``placement``) and how far its cap
was pushed in (sim/press_scene.csv). Nothing is drawn on top: what is seen is what collided.

Each frame is two views side by side: the whole robot, and a close-up of the button from the side.

Needs mujoco + EGL (the sim interpreter, AH_SIM_PY) and ffmpeg. Usage (planning machine, repo root):
  MUJOCO_GL=egl $AH_SIM_PY scripts/real/press_point_render.py runs/real/press_point/bench
Output: <run>/video/<suite>_<k>.mp4 (--speed x real time, default 1), <run>/video/<suite>.png (per trial: start, half
way to the touch, the touch, the deepest press; trials in which no press was played are skipped).
Sample output:
  heights_2: 1094 frames -> runs/real/press_point/bench/video/heights_2.mp4
  sheet runs/real/press_point/bench/video/heights.png (5 trials)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def load_rows(path: Path, t0: float, t1: float, ncol: int) -> np.ndarray:
    """Numeric rows of a sim CSV with ``t0 <= wall_s <= t1`` and ``ncol`` columns (text cells become nan)."""
    rows = []
    with open(path) as f:
        for ln in f:
            v = ln.rstrip("\n").split(",")
            if len(v) != ncol or not v[0][:1].isdigit() or not t0 <= float(v[0]) <= t1:
                continue
            rows.append([float(x) if x.replace(".", "", 1).replace("-", "", 1).replace("e", "", 1).isdigit() else np.nan for x in v])
    return np.asarray(rows, float).reshape(-1, ncol)


def ffmpeg(args: list[str], data: bytes) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], input=data, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--size", default="640x480", help="size of each of the two views")
    ap.add_argument("--only", default=None, help="comma-separated trial names, e.g. heights_2,table_0")
    a = ap.parse_args()
    import mujoco

    run = Path(a.run_dir)
    m = mujoco.MjModel.from_xml_path(str(run / "sim" / "press_scene.xml"))
    d = mujoco.MjData(m)
    W, H = (int(v) for v in a.size.split("x"))
    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
    ren = mujoco.Renderer(m, H, W)
    name_of = lambda j: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)  # noqa: E731
    qadr = [int(m.jnt_qposadr[j]) for j in range(m.njnt)
            if m.jnt_qposadr[j] >= 7 and "_hand_" not in name_of(j) and not name_of(j).startswith("press_")]  # as headless_sim.py logs
    cap = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "press_cap_slide")])
    mocap = {n: int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"press_{n}")]) for n in ("button", "table")}
    wide, close = mujoco.MjvCamera(), mujoco.MjvCamera()
    wide.type = close.type = mujoco.mjtCamera.mjCAMERA_FREE
    out = run / "video"
    out.mkdir(exist_ok=True)

    def frame(row: np.ndarray, travel: float, place: dict) -> np.ndarray:
        d.qpos[:] = 0.0
        d.qpos[:7] = row[2:9]
        d.qpos[qadr] = row[9:38]
        d.qpos[cap] = travel
        for n, k in mocap.items():
            p = place.get(n)
            d.mocap_pos[k] = [1000.0, 0.0, 0.0] if not p else p["pos"]
            y = 0.0 if not p else float(p.get("yaw", 0.0))
            d.mocap_quat[k] = [np.cos(0.5 * y), 0.0, 0.0, np.sin(0.5 * y)]
        mujoco.mj_forward(m, d)
        views = []
        for c in (wide, close):
            ren.update_scene(d, c)
            views.append(ren.render().copy())
        return np.concatenate(views, 1)

    only = None if a.only is None else set(a.only.split(","))
    sheets: dict[str, list[np.ndarray]] = {}
    for rj in sorted(run.glob("*/result.json")):
        rec = json.loads(rj.read_text())
        sc, place = rec.get("score"), rec.get("placement")
        name = f"{rec['suite']}_{rec['k']}"
        if not sc or not place or (only is not None and name not in only):
            continue
        rows = load_rows(Path(rec["state_csv"]), rec["t_start_wall"], rec["t_end_wall"], 38)
        press = load_rows(run / "sim" / "press_scene.csv", rec["t_start_wall"], rec["t_end_wall"], 15)
        if len(rows) < 10 or len(press) < 10:
            print(f"{name}: no log rows, skipped")
            continue
        travel = np.interp(rows[:, 0], press[:, 0], press[:, 2])
        point, yaw = np.asarray(place["button"]["pos"], float), float(place["button"]["yaw"])
        side = 1.0 if sc.get("arm") != "left" else -1.0
        mid = 0.5 * (rows[:, 2:5].mean(0) + point)
        wide.lookat[:] = [mid[0], mid[1], 0.85]
        wide.distance, wide.elevation = 1.7 + 0.9 * float(np.linalg.norm(rows[0, 2:4] - point[:2])), -15.0
        wide.azimuth = float(np.degrees(yaw)) + 60.0 * side  # from behind the pressing hand's shoulder
        close.lookat[:] = point - 0.05 * np.array([np.cos(yaw), np.sin(yaw), 0.0])
        close.distance, close.elevation, close.azimuth = 0.75, -8.0, float(np.degrees(yaw)) + 90.0 * side  # side on
        step = max(1, int(round(50.0 * a.speed / a.fps)))
        idx = range(0, len(rows), step)
        frames = [frame(rows[i], travel[i], place) for i in idx]
        ffmpeg(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * W}x{H}", "-r", str(a.fps), "-i", "-", "-pix_fmt", "yuv420p",
                "-vcodec", "libx264", "-crf", "26", str(out / f"{name}.mp4")], b"".join(f.tobytes() for f in frames))  # fmt: skip
        print(f"{name}: {len(frames)} frames -> {out / (name + '.mp4')}", flush=True)
        t, con = rows[:, 0], sc.get("contact") or {}
        tt = sc["t_send_wall"] + float(con["t_touch_s"]) if con.get("t_touch_s") is not None else t[-1]
        deep = t[int(np.argmax(travel))] if travel.max() > 1e-4 else t[-1]
        picks = [int(np.argmin(abs(t - x))) for x in (t[0], 0.5 * (sc["t_send_wall"] + tt), tt, deep)]
        sheets.setdefault(rec["suite"], []).append(np.concatenate([frame(rows[i], travel[i], place) for i in picks], 1))
    for suite, strips in sheets.items():
        img = np.concatenate(strips, 0)
        ffmpeg(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{img.shape[1]}x{img.shape[0]}", "-i", "-", "-frames:v", "1",
                str(out / f"{suite}.png")], img.tobytes())  # fmt: skip
        print(f"sheet {out / (suite + '.png')} ({len(strips)} trials)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
