#!/usr/bin/env python3
"""Watch a recorded SONIC sim probe in an interactive MuJoCo viewer, with what was asked drawn into the scene.

A probe run (scripts/real/sim_planner_probe.sh, sim_stream_probe.sh) records the sim's qpos at 30 Hz plus step marks
(``<out_dir>/qpos.npz``, written by headless_sim.py ``--record``). This replays it on any machine with a display.
The window shows:
  * the robot, the camera following the pelvis (drag to orbit, scroll to zoom: the normal MuJoCo viewer);
  * per walk step, a disc where the step was ASKED to end (green: the current step, grey: earlier ones) and an arrow
    from where the step started;
  * the pelvis trail (orange);
  * top-left text: the step, commanded vs measured displacement and the error; top-right: time and replay speed.
Measured = the sim's own pelvis (ground truth), 1.5 s after the step's end mark (settled).

Usage (on the Legion: DISPLAY=:0):
    python scripts/real/sim/replay_viewer.py <out_dir> [--scene <scene_43dof.xml>] [--speed 1.0] [--loop]
    python scripts/real/sim/replay_viewer.py <out_dir> --summary      # no window: the per-step table only
The scene defaults to $AH_GR00T_WBC_DIR/gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml (the probe's model).

Example (the summary of a step list, no MuJoCo needed):
    >>> import numpy as np
    >>> t = np.arange(0, 10, 0.5); q = np.zeros((len(t), 7)); q[:, 3] = 1; q[t >= 5, 0] = 0.12
    >>> steps = step_table(t, q, [(1.0, "start 0 walk:0.10"), (5.0, "end 0 walk:0.10")], {0: (0.10, 0.0)})
    >>> s = steps[0]; s["name"], s["asked"], [round(v, 3) for v in s["measured"]], round(s["error_m"], 3)
    ('walk:0.10', (0.1, 0.0), [0.12, 0.0], 0.02)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

SETTLE_S = 1.5


def yaw_of(qpos: np.ndarray) -> float:
    """Pelvis yaw (rad) from a free-joint qpos (wxyz at [3:7]).

    Example:
        >>> round(yaw_of(np.array([0, 0, 0.8, 1, 0, 0, 0.0])), 3)
        0.0
    """
    w, x, y, z = (float(v) for v in qpos[3:7])
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def asked_displacements(out_dir: Path) -> dict[int, tuple[float, float]]:
    """Step index -> asked (dx, dy) in the step's start frame, from ``step_<k>_*.json`` (walk plans) of a probe."""
    out: dict[int, tuple[float, float]] = {}
    for f in glob.glob(str(out_dir / "step_*_*.json")):
        name = os.path.basename(f)
        if name.endswith("_log.json"):
            continue
        try:
            k = int(name.split("_")[1])
            d = json.loads(Path(f).read_text())
        except (ValueError, OSError, json.JSONDecodeError):
            continue
        if isinstance(d.get("displacement_m"), list):
            out[k] = (float(d["displacement_m"][0]), float(d["displacement_m"][1]))
    return out


def step_table(t: np.ndarray, qpos: np.ndarray, marks: list[tuple[float, str]],
               asked: dict[int, tuple[float, float]]) -> list[dict[str, Any]]:
    """Per step: start / end time, start pose, asked and measured displacement (start frame), error. See the module
    docstring for an example."""
    starts: dict[int, tuple[float, str]] = {}
    steps = []
    for mt, text in marks:
        parts = text.split()
        if len(parts) < 3:
            continue
        kind, k, name = parts[0], int(parts[1]), parts[2]
        if kind == "start":
            starts[k] = (mt, name)
        elif kind == "end" and k in starts:
            t0, _ = starts[k]
            i0 = int(np.searchsorted(t, t0))
            i1 = min(int(np.searchsorted(t, mt + SETTLE_S)), len(t) - 1)
            p0, p1 = qpos[min(i0, len(t) - 1)], qpos[i1]
            yaw0 = yaw_of(p0)
            c, s = math.cos(-yaw0), math.sin(-yaw0)
            dxw, dyw = float(p1[0] - p0[0]), float(p1[1] - p0[1])
            meas = (c * dxw - s * dyw, s * dxw + c * dyw)
            row: dict[str, Any] = {"k": k, "name": name, "t0": t0, "t1": mt, "start_xy": (float(p0[0]), float(p0[1])),
                                   "yaw0": yaw0, "measured": meas, "turn_deg": math.degrees(yaw_of(p1) - yaw0),
                                   "min_pelvis_z": float(qpos[i0:i1 + 1, 2].min()) if i1 >= i0 else float(p0[2])}
            if k in asked:
                a = asked[k]
                row["asked"] = a
                row["error_m"] = math.hypot(meas[0] - a[0], meas[1] - a[1])
            steps.append(row)
    return steps


def load_run(out_dir: Path) -> tuple[np.ndarray, np.ndarray, list[tuple[float, str]]]:
    """``(t, qpos, marks)`` of a recorded probe run."""
    z = np.load(out_dir / "qpos.npz", allow_pickle=False)
    marks = [(float(a), str(b)) for a, b in zip(z["mark_t"], z["mark_text"])]
    return np.asarray(z["t"], float), np.asarray(z["qpos"], float), marks


def _text(s: dict[str, Any] | None) -> str:
    if s is None:
        return "standing"
    m = s["measured"]
    line = f"step {s['k']}: {s['name']}\nmeasured ({m[0]:+.3f}, {m[1]:+.3f}) m, turn {s['turn_deg']:+.1f} deg"
    if "asked" in s:
        a = s["asked"]
        line += f"\nasked    ({a[0]:+.3f}, {a[1]:+.3f}) m\nerror    {100 * s['error_m']:.1f} cm"
    if s["min_pelvis_z"] < 0.5:
        line += f"\nFELL? min pelvis z {s['min_pelvis_z']:.2f} m"
    return line


def _add(scn: Any, mujoco: Any, gtype: int, size: list[float], pos: list[float], rgba: list[float],
         mat: np.ndarray | None = None) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float),
                        (np.eye(3) if mat is None else mat).flatten(), np.asarray(rgba, np.float32))
    scn.ngeom += 1


def _arrow(scn: Any, mujoco: Any, a: list[float], b: list[float], rgba: list[float], width: float = 0.012) -> None:
    if scn.ngeom >= scn.maxgeom or math.dist(a, b) < 1e-3:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                        np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, np.asarray(a, float), np.asarray(b, float))
    scn.ngeom += 1


def draw(scn: Any, mujoco: Any, steps: list[dict[str, Any]], cur: dict[str, Any] | None, trail: np.ndarray) -> None:
    """User geoms: asked-end discs + arrows per walk step (current green, earlier grey), pelvis trail (orange)."""
    scn.ngeom = 0
    for s in steps:
        if "asked" not in s:
            continue
        c, sn = math.cos(s["yaw0"]), math.sin(s["yaw0"])
        a = s["asked"]
        x0, y0 = s["start_xy"]
        tx, ty = x0 + c * a[0] - sn * a[1], y0 + sn * a[0] + c * a[1]
        on = cur is not None and s["k"] == cur["k"]
        col = [0.1, 0.75, 0.2, 0.8] if on else [0.6, 0.6, 0.6, 0.35]
        _add(scn, mujoco, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.06, 0.002, 0], [tx, ty, 0.003], col)
        _arrow(scn, mujoco, [x0, y0, 0.02], [tx, ty, 0.02], col)
        if on:
            m = s["measured"]
            mx, my = x0 + c * m[0] - sn * m[1], y0 + sn * m[0] + c * m[1]
            _add(scn, mujoco, mujoco.mjtGeom.mjGEOM_SPHERE, [0.025, 0, 0], [mx, my, 0.03], [0.85, 0.15, 0.1, 0.9])
    for p in trail[::3]:
        _add(scn, mujoco, mujoco.mjtGeom.mjGEOM_SPHERE, [0.008, 0, 0], [p[0], p[1], 0.01], [1.0, 0.5, 0.0, 0.8])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out_dir")
    ap.add_argument("--scene", default=None)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--summary", action="store_true", help="print the step table and exit (no window)")
    a = ap.parse_args()
    out = Path(a.out_dir)
    t, qpos, marks = load_run(out)
    steps = step_table(t, qpos, marks, asked_displacements(out))
    for s in steps:
        print(_text(s).replace("\n", " | "), flush=True)
    (out / "replay_steps.json").write_text(json.dumps(steps, indent=1, default=float))
    if a.summary:
        return
    import mujoco
    import mujoco.viewer

    scene = a.scene or os.path.join(os.environ.get("AH_GR00T_WBC_DIR", "."),
                                    "gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml")
    m = mujoco.MjModel.from_xml_path(scene)
    d = mujoco.MjData(m)
    nq = min(m.nq, qpos.shape[1])
    pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.trackbodyid = max(pelvis, 1)
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 2.6, 135.0, -18.0
        while v.is_running():
            w0 = time.monotonic()
            for i in range(len(t)):
                if not v.is_running():
                    break
                while (time.monotonic() - w0) * a.speed < t[i] - t[0]:
                    time.sleep(0.002)
                d.qpos[:nq] = qpos[i, :nq]
                mujoco.mj_forward(m, d)
                cur = next((s for s in steps if s["t0"] <= t[i] <= s["t1"] + SETTLE_S), None)
                with v.lock():
                    draw(v.user_scn, mujoco, steps, cur, qpos[max(0, i - 900):i + 1, :2])
                    if hasattr(v, "set_texts"):
                        v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                      _text(cur), ""),
                                     (None, mujoco.mjtGridPos.mjGRID_TOPRIGHT, f"t {t[i] - t[0]:5.1f} s", f"x{a.speed:g}")])
                v.sync()
            if not a.loop:
                while v.is_running():
                    time.sleep(0.05)
                break


if __name__ == "__main__":
    main()
