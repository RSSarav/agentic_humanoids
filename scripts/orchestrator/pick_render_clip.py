#!/usr/bin/env python
"""Render executed pick / place runs side by side from their SONIC telemetry (sonic env, MuJoCo EGL, headless, small mp4).

    MUJOCO_GL=egl .envs/sonic/bin/python scripts/orchestrator/pick_render_clip.py OUT.mp4 RUN_DIR[:TITLE] [...] [--speed 2] [--size 320 240]

``RUN_DIR`` = a run directory written by scripts/orchestrator/pick_run.py (``telemetry.npz`` + ``result.json``; for API-3
runs the step directories ``step0_pick_side_table`` / ``step1_place`` are concatenated). The robot is the measured
SONIC state (not the reference); the props are the table / stand / basket of the run's layout and the graspable objects
at their measured simulator poses (position only). The label shows the outcome and the attachment state.
**ATTACHMENT GRASP**: SONIC's G1 has fixed Dex3 fingers; the object is welded to the palm point inside the grasp window.

Example:
    MUJOCO_GL=egl .envs/sonic/bin/python scripts/orchestrator/pick_render_clip.py internal/results/x.mp4 runs/orchestrator/pick/t061_v1/t061_L0_s0
    -> "wrote internal/results/x.mp4"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agentic_humanoids.orchestrator.pick.config import load_pick_config  # noqa: E402
from agentic_humanoids.orchestrator.pick.scenes import task_scene  # noqa: E402

RGB = {"red": (0.85, 0.1, 0.1), "green": (0.1, 0.7, 0.2), "blue": (0.15, 0.25, 0.85), "brown": (0.55, 0.4, 0.25),
       "gray": (0.5, 0.5, 0.5), "orange": (0.95, 0.55, 0.1)}  # fmt: skip


def spec_of(run_dir: Path, pcfg):
    rid = run_dir.name
    m = re.match(r"(t\d{3})_(L|P)(\d+)_s(\d+)", rid)
    if not m:
        raise SystemExit(f"cannot parse run id {rid!r} (expected tNNN_L<layout>_s<seed> / tNNN_P<pos>_s<seed>)")
    task, kind, k = m.group(1), m.group(2), int(m.group(3))
    if kind == "P":
        return task_scene(pcfg, task, position=pcfg.tasks[task].positions[k])
    return task_scene(pcfg, task, layout=k)


def telemetry_of(run_dir: Path) -> tuple[dict, list[dict]]:
    parts = sorted(run_dir.glob("step*_*/telemetry.npz")) or [run_dir / "telemetry.npz"]
    tels = [dict(np.load(p, allow_pickle=True)) for p in parts]
    res = []
    for p in parts:
        rj = p.parent / "result.json"
        res.append(json.loads(rj.read_text()) if rj.exists() else {})
    if len(tels) == 1:
        return tels[0], res
    # each step's recorder holds the whole episode since the reset: the last one is the full run
    return tels[-1], res


def panel(run_dir: Path, title: str, pcfg, speed: float, size) -> np.ndarray:
    from agentic_humanoids.render.config import load_config
    from agentic_humanoids.render.overlay import draw_overlay
    from agentic_humanoids.render.scene import Scene

    spec = spec_of(run_dir, pcfg)
    tel, res = telemetry_of(run_dir)
    ids = [str(x) for x in tel["object_ids"]]
    objs = []
    for o in spec.objects:
        for ps in o.prop_specs():
            name = ps.name
            if o.graspable:
                typ = {"box": "box", "sphere": "sphere", "cylinder": "cylinder"}[o.shape]
                s = o.size
                gsz = [s[0] / 2, s[1] / 2, s[2] / 2] if typ == "box" else ([s[0]] if typ == "sphere" else [s[0], s[1] / 2])
            else:
                typ, gsz = "box", [v / 2 for v in ps.size]
            objs.append({"name": name, "type": typ, "pos": list(ps.pos), "size": gsz, "quat": list(ps.quat),
                         "rgba": [*RGB.get(o.color_name or "gray", (0.6, 0.6, 0.6)), 1.0 if o.graspable else 0.55]})  # fmt: skip
    cfg = load_config({"size": list(size)})
    sc = Scene(cfg, objs)
    step = max(1, int(round(2 * speed)))  # 50 Hz telemetry -> 25 fps output at speed 1
    idx = np.arange(0, len(tel["step"]), step)
    rp, rq, q = tel["root_pos"], tel["root_quat"], tel["q"]
    ok = [r.get("status") for r in res]
    det = (res[-1].get("provenance", {}).get("extra", {}) or {}) if res else {}
    pdet = det.get("pick_detector") or det.get("basket_detector") or {}
    frames = []
    try:
        for i in idx:
            sc.set_robot(0, rp[i], rq[i], q[i])
            for k, oid in enumerate(ids):
                sc.set_object(oid, tel["obj_pos"][i][k])
            look = np.array([rp[i][0] + 0.35, rp[i][1], 0.85])
            img = sc.render(look)
            att = int(tel["attached"][i])
            lines = [f"t={tel['time_s'][i]:.1f}s  x{speed:g}", title, f"window {'open' if tel['window'][i] else 'closed'}"
                     f"  attached: {ids[att] if att >= 0 else '-'}", f"result: {'/'.join(s for s in ok if s)}"]  # fmt: skip
            if pdet.get("max_lift_m") is not None:
                lines.append(f"lift {100 * pdet['max_lift_m']:.1f} cm hold {pdet.get('hold_time_s', 0):.1f} s")
            frames.append(draw_overlay(img, lines, font_size=11))
    finally:
        sc.close()
    return np.stack(frames)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--speed", type=float, default=2.0)
    ap.add_argument("--size", type=int, nargs=2, default=[320, 240])
    a = ap.parse_args()
    from agentic_humanoids.render.core import side_by_side

    pcfg = load_pick_config()
    clips, titles = [], []
    for r in a.runs:
        path, _, title = r.partition(":")
        p = Path(path)
        clips.append(panel(p, title or p.name, pcfg, a.speed, a.size))
        titles.append(title or p.name)
        print(f"rendered {p} ({len(clips[-1])} frames)", flush=True)
    n = max(len(c) for c in clips)
    clips = [np.concatenate([c, np.repeat(c[-1:], n - len(c), 0)]) if len(c) < n else c for c in clips]
    print("wrote", side_by_side(clips, a.out, 25.0, titles=titles), flush=True)


if __name__ == "__main__":
    main()
