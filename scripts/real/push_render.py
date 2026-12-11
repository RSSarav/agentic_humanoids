#!/usr/bin/env python3
"""Video and still strip of a chair-push bench run (scripts/real/push_sim.py): robot and chair replayed from the sim's
TRUE logs (state.csv, objects.csv) in the run's own scene (sim/scene_objects.xml), the marker drawn as a yellow disc.

Needs mujoco + EGL (the sim interpreter, AH_SIM_PY) and ffmpeg.
Usage (planning machine, repo root):
  MUJOCO_GL=egl $AH_SIM_PY scripts/real/push_render.py runs/real/push_sim/base
Output: <run>/video/trial_<k>.mp4 (--speed x real time) and <run>/video/trials.png (per trial: start, middle, end).
Sample output:
  trial_0: 180 frames -> runs/real/push_sim/base/video/trial_0.mp4
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def table(path: Path) -> tuple[list[str], np.ndarray]:
    """Header and float rows of a log CSV (rows of another width are dropped)."""
    with open(path) as f:
        head = f.readline().strip().split(",")
        rows = []
        for ln in f:
            v = ln.split(",")
            if len(v) == len(head):
                try:
                    rows.append([float(x) for x in v])
                except ValueError:
                    pass
    return head, np.asarray(rows, float).reshape(-1, len(head))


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--speed", type=float, default=2.0)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--size", default="640x480")
    ap.add_argument("--hand-pose", default="dex3", help="dex3: the hands the sim collided with (default); or a pose of "
                    "configs/real/inspire_hand_model.yaml (open, closed): the Inspire hand's box drawn instead")
    a = ap.parse_args()
    import mujoco

    run = Path(a.run_dir)
    m = mujoco.MjModel.from_xml_path(str(run / "sim" / "scene_objects.xml"))
    d = mujoco.MjData(m)
    W, H = (int(v) for v in a.size.split("x"))
    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
    ren = mujoco.Renderer(m, H, W)
    hands = inspire_hands(m, a.hand_pose) if a.hand_pose != "dex3" else (lambda scn, d: None)
    names = json.loads((run / "sim" / "state.csv.joints.json").read_text())
    qadr = [int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in names]
    _, st = table(run / "sim" / "state.csv")
    oh, ob = table(run / "sim" / "objects.csv")
    objs = {}
    for c, h in enumerate(oh):
        if h.endswith(":px"):
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, h[:-3])
            objs[h[:-3]] = (c, int(m.jnt_qposadr[m.body_jntadr[b]]))
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    out = run / "video"
    out.mkdir(exist_ok=True)

    def frame(t: float, marker) -> np.ndarray:
        r = st[int(np.argmin(abs(st[:, 0] - t)))]
        o = ob[int(np.argmin(abs(ob[:, 0] - t)))]
        d.qpos[:] = m.qpos0
        d.qpos[:7] = r[2:9]
        d.qpos[qadr] = r[9:38]
        for c, adr in objs.values():
            d.qpos[adr:adr + 7] = o[c:c + 7]
        mujoco.mj_forward(m, d)
        ren.update_scene(d, cam)
        hands(ren.scene, d)
        g = ren.scene.geoms[ren.scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([0.12, 0.004, 0.0]), np.array([marker[0], marker[1], 0.004]),
                            np.eye(3).reshape(9), np.array([1.0, 0.85, 0.1, 1.0], np.float32))  # fmt: skip
        ren.scene.ngeom += 1
        return ren.render().copy()

    strips = []
    for rj in sorted(run.glob("trial_*/result.json")):
        rec = json.loads(rj.read_text())
        if not rec.get("t_send_wall") or not rec.get("t_end_wall"):
            continue
        t0, t1, mk = rec["t_send_wall"] - 1.0, rec["t_end_wall"], rec["marker_xy_world"]
        s = st[int(np.argmin(abs(st[:, 0] - t0)))]
        yaw = float(np.radians(rec["stance"]["yaw_deg"]))
        mid = 0.5 * (s[2:4] + np.asarray(mk, float))
        cam.lookat[:] = [mid[0], mid[1], 0.6]
        cam.distance, cam.elevation, cam.azimuth = 3.2 + float(np.linalg.norm(s[2:4] - mk)), -18.0, float(np.degrees(yaw)) + 100.0
        ts = np.arange(t0, t1, a.speed / a.fps)
        frames = [frame(t, mk) for t in ts]
        name = f"trial_{rec['trial']}"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(a.fps),
                        "-i", "-", "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "26", str(out / f"{name}.mp4")],
                       input=b"".join(f.tobytes() for f in frames), check=True)  # fmt: skip
        print(f"{name}: {len(frames)} frames -> {out / (name + '.mp4')}", flush=True)
        strips.append(np.concatenate([frame(t, mk) for t in (t0, 0.5 * (t0 + t1), t1)], 1))
    if strips:
        img = np.concatenate(strips, 0)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{img.shape[1]}x{img.shape[0]}",
                        "-i", "-", "-frames:v", "1", str(out / "trials.png")], input=img.tobytes(), check=True)  # fmt: skip
        print(f"strip {out / 'trials.png'} ({len(strips)} trials)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
