#!/usr/bin/env python3
"""Video and still sheet of a press_point bench run (scripts/real/press_point_sim.py): the robot replayed from the
sim's TRUE state log, with the button (red box, green dot = the point to press) and its table drawn in. The hands
are drawn as the Inspire hand's bounding box (configs/real/inspire_hand_model.yaml) in place of the upstream model's
Dex3 hands; the sim itself has the Dex3 geometry with the Inspire hand's mass.

Needs mujoco + EGL (the sim interpreter, AH_SIM_PY) and ffmpeg; the robot MJCF comes from AH_GR00T_WBC_DIR.
Usage (planning machine, repo root):
  MUJOCO_GL=egl $AH_SIM_PY scripts/real/press_point_render.py runs/real/press_point/bench
Output: <run>/video/<suite>_<k>.mp4 (--speed x real time), <run>/video/<suite>.png (per trial: start, half way to the
touch, the touch, the end; trials that were not pressed are skipped).
Sample output:
  heights_2: 412 frames -> runs/real/press_point/bench/video/heights_2.mp4
  sheet runs/real/press_point/bench/video/heights.png (5 trials)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SCENE = "gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml"


def load_rows(path: Path, t0: float, t1: float) -> np.ndarray:
    """Rows of a ``headless_sim.py --state-log`` CSV with ``t0 <= wall_s <= t1`` (38 columns; other rows dropped)."""
    rows = []
    with open(path) as f:
        next(f)
        for ln in f:
            v = ln.split(",")
            if len(v) == 38:
                try:
                    r = [float(x) for x in v]
                except ValueError:
                    continue
                if t0 <= r[0] <= t1:
                    rows.append(r)
    return np.asarray(rows, float).reshape(-1, 38)


def world_box(score: dict) -> dict:
    """The scored scene (motion frame at the press) -> world: box centre / yaw, press point, table."""
    o, yaw = np.asarray(score["frame"]["origin"], float), float(score["frame"]["yaw"])
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    sc = score["scene"]
    return {"center": o + R @ np.asarray(sc["box_center"], float), "yaw": yaw + float(sc["box_yaw"]),
            "extents": sc["box_extents"], "press": o + R @ np.asarray(sc["press_point"], float),
            "table_z": o[2] + float(sc["table_z"]), "has_table": float(sc["table_z"]) > 0.05,
            "table_edge": o + R @ np.array([float(sc["table_near_x"]), float(sc["box_center"][1]), float(sc["table_z"])])}  # fmt: skip


def inspire_hands(m, pose: str | None = None):
    """Hide the upstream model's Dex3 hand geoms and return a function that draws the Inspire hand instead: its
    bounding box in the wrist-yaw frame for finger pose ``pose`` (default: ``sim.pose``) from
    ``configs/real/inspire_hand_model.yaml`` (the right hand is the left one mirrored in y). A box, not the hand's
    mesh: the repository has the hand's dimensions, not its geometry files."""
    import mujoco
    import yaml

    hm = yaml.safe_load((REPO / "configs/real/inspire_hand_model.yaml").read_text())
    p = hm["hands"]["left"]["poses"][pose or hm["sim"]["pose"]]
    lo, hi = np.asarray(p["box_min_m"], float), np.asarray(p["box_max_m"], float)
    for g in range(m.ngeom):
        if "_hand_" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""):
            m.geom_rgba[g, 3] = 0.0
    wrists = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_wrist_yaw_link") for s in ("left", "right")}

    def draw(scn, d) -> None:
        for side, b in wrists.items():
            c = 0.5 * (lo + hi) * np.array([1.0, 1.0 if side == "left" else -1.0, 1.0])
            R = d.xmat[b].reshape(3, 3)
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, 0.5 * (hi - lo), d.xpos[b] + R @ c, R.reshape(9),
                                np.array([0.15, 0.15, 0.17, 1.0], np.float32))  # fmt: skip
            scn.ngeom += 1

    return draw


def ffmpeg(args: list[str], data: bytes) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], input=data, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--speed", type=float, default=3.0)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--size", default="640x480")
    ap.add_argument("--scene", default=None, help=f"robot scene MJCF (default: $AH_GR00T_WBC_DIR/{SCENE})")
    a = ap.parse_args()
    import mujoco

    sys.path.insert(0, str(REPO / "src"))
    run = Path(a.run_dir)
    hosts = {}
    he = REPO / "configs/real/hosts.env"
    if he.exists():
        hosts = dict(ln.split("=", 1) for ln in he.read_text().splitlines() if "=" in ln and not ln.lstrip().startswith("#"))
    hosts.update({k: v for k, v in os.environ.items() if k.startswith("AH_")})
    scene = a.scene or str(Path(hosts["AH_GR00T_WBC_DIR"].strip().strip('"')) / SCENE)
    m = mujoco.MjModel.from_xml_path(scene)
    d = mujoco.MjData(m)
    W, H = (int(v) for v in a.size.split("x"))
    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
    ren = mujoco.Renderer(m, H, W)
    hands = inspire_hands(m)
    jn = [(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j), int(m.jnt_qposadr[j])) for j in range(m.njnt)]
    qadr = [adr for n, adr in jn if adr >= 7 and "_hand_" not in n]  # the 29 body joints, as headless_sim.py logs them
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    out = run / "video"
    out.mkdir(exist_ok=True)

    def add(scn, typ, size, pos, mat, rgba) -> None:
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, typ, np.asarray(size, float), np.asarray(pos, float), np.asarray(mat, float).reshape(9),
                            np.asarray(rgba, np.float32))  # fmt: skip
        scn.ngeom += 1

    def frame(row: np.ndarray, box: dict) -> np.ndarray:
        d.qpos[:] = 0.0
        d.qpos[:7] = row[2:9]
        d.qpos[qadr] = row[9:38]
        mujoco.mj_forward(m, d)
        ren.update_scene(d, cam)
        hands(ren.scene, d)
        c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        add(ren.scene, mujoco.mjtGeom.mjGEOM_BOX, 0.5 * np.asarray(box["extents"]), box["center"], R, [0.85, 0.15, 0.15, 1.0])
        add(ren.scene, mujoco.mjtGeom.mjGEOM_SPHERE, [0.012] * 3, box["press"], np.eye(3), [0.1, 0.9, 0.2, 1.0])
        if box["has_table"]:
            tc = box["table_edge"] + R @ np.array([0.30, 0.0, -0.02])
            add(ren.scene, mujoco.mjtGeom.mjGEOM_BOX, [0.30, 0.40, 0.02], tc, R, [0.55, 0.42, 0.30, 1.0])
        else:  # a post under a free-standing button, so its height reads in the picture
            pc = np.array([box["center"][0], box["center"][1], 0.5 * (box["center"][2] - 0.5 * box["extents"][2])])
            add(ren.scene, mujoco.mjtGeom.mjGEOM_BOX, [0.015, 0.015, pc[2]], pc, R, [0.6, 0.6, 0.6, 1.0])
        return ren.render().copy()

    sheets: dict[str, list[np.ndarray]] = {}
    for rj in sorted(run.glob("*/result.json")):
        rec = json.loads(rj.read_text())
        sc = rec.get("score")
        if not sc:
            continue
        name = f"{rec['suite']}_{rec['k']}"
        rows = load_rows(Path(rec["state_csv"]), rec["t_start_wall"], rec["t_end_wall"])
        if len(rows) < 10:
            print(f"{name}: no state rows, skipped")
            continue
        box = world_box(sc)
        mid = 0.5 * (rows[:, 2:5].mean(0) + box["press"])
        yaw = float(sc["frame"]["yaw"])
        cam.lookat[:] = [mid[0], mid[1], 0.85]
        cam.distance, cam.elevation = 1.7 + 0.9 * float(np.linalg.norm(rows[0, 2:4] - box["press"][:2])), -15.0
        # from behind the pressing hand's shoulder, so the button's near face (the green dot) is in view
        cam.azimuth = float(np.degrees(yaw)) + (60.0 if sc.get("arm") != "left" else -60.0)
        step = max(1, int(round(50.0 * a.speed / a.fps)))
        frames = [frame(r, box) for r in rows[::step]]
        ffmpeg(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(a.fps), "-i", "-", "-pix_fmt", "yuv420p",
                "-vcodec", "libx264", "-crf", "26", str(out / f"{name}.mp4")], b"".join(f.tobytes() for f in frames))  # fmt: skip
        print(f"{name}: {len(frames)} frames -> {out / (name + '.mp4')}", flush=True)
        t = rows[:, 0]
        tt = rec["score"]["t_send_wall"] + float(sc["t_touch_s"]) if sc.get("t_touch_s") is not None else t[-1]
        picks = [t[0], 0.5 * (rec["score"]["t_send_wall"] + tt), tt, t[-1]]
        sheets.setdefault(rec["suite"], []).append(np.concatenate([frame(rows[int(np.argmin(abs(t - x)))], box) for x in picks], 1))
    for suite, strips in sheets.items():
        img = np.concatenate(strips, 0)
        ffmpeg(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{img.shape[1]}x{img.shape[0]}", "-i", "-", "-frames:v", "1",
                str(out / f"{suite}.png")], img.tobytes())  # fmt: skip
        print(f"sheet {out / (suite + '.png')} ({len(strips)} trials)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
