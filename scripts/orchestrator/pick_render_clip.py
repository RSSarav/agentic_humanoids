#!/usr/bin/env python
"""DEBUG ONLY: kinematic MuJoCo replay of executed pick / place runs, side by side (sonic env, MuJoCo EGL, headless).

**This is not the run's video.** Every Isaac pick run records its own video with the Isaac RTX cameras
(``<run>/video/world_camera.mp4``, ``closeup_camera.mp4``, ``composite.mp4``; ``scripts/orchestrator/pick_run.py``).
This script replays recorded poses with no physics and no collisions (a hand can appear to pass through the table here
while it does not in Isaac), so every frame carries a red ``KINEMATIC REPLAY - no physics`` label. Use it to compare
runs quickly or for runs recorded before the Isaac cameras.

    MUJOCO_GL=egl .envs/sonic/bin/python scripts/orchestrator/pick_render_clip.py OUT.mp4 RUN_DIR[:TITLE] [...] [--speed 2] [--size 640 360]

``RUN_DIR`` = a run directory written by scripts/orchestrator/pick_run.py for any task id (``t061_L0_s0``,
``t_sort_probe_L1_s2``, ``t062_P0_s1``): ``telemetry.npz`` + ``result.json``, or the ``pick/`` + ``place/``
sub-directories of a pick -> place cell (M0b), or the API-3 step directories ``step0_pick_side_table`` /
``step1_place``. The layout is rebuilt from the pick config of the run (``config_snapshot.json`` ``set`` overrides next
to the run, and ``pick_run.grid_cfg`` for pick -> place grids). The robot is the measured SONIC state (not the
reference); graspable objects are at their measured simulator poses (position only).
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agentic_humanoids.orchestrator.pick.config import load_pick_config  # noqa: E402
from agentic_humanoids.orchestrator.pick.scenes import task_scene  # noqa: E402

RGB = {"red": (0.85, 0.1, 0.1), "green": (0.1, 0.7, 0.2), "blue": (0.15, 0.25, 0.85), "brown": (0.55, 0.4, 0.25),
       "gray": (0.5, 0.5, 0.5), "orange": (0.95, 0.55, 0.1)}  # fmt: skip


def parse_run_id(rid: str) -> tuple[str, str, int, int]:
    """``<task>_<L|P><k>_s<seed>`` -> ``(task, kind, k, seed)`` for any task id.

    Example:
        >>> parse_run_id("t_sort_probe_L1_s2"), parse_run_id("t062_P0_s1")
        (('t_sort_probe', 'L', 1, 2), ('t062', 'P', 0, 1))
    """
    m = re.match(r"(t\w+?)_(L|P)(\d+)_s(\d+)$", rid)
    if not m:
        raise SystemExit(f"cannot parse run id {rid!r} (expected <task>_L<layout>_s<seed> / <task>_P<pos>_s<seed>)")
    return m.group(1), m.group(2), int(m.group(3)), int(m.group(4))


def run_pick_config(run_dir: Path):
    """Pick config of a run: ``config_snapshot.json`` (``set`` overrides) of its output directory, else the default.

    Example:
        >>> run_pick_config(Path("/nonexistent/t061_L0_s0")).tasks["t061"].scene
        'table'
    """
    snap = run_dir.parent / "config_snapshot.json"
    sets = (json.loads(snap.read_text()).get("set") or []) if snap.exists() else []
    return load_pick_config(sets)


def spec_of(run_dir: Path, pcfg):
    """Scene of a run directory (layout / position from the run id; pick -> place grids use ``pick_run.grid_cfg``).

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> [o.object_id for o in spec_of(Path("x/t_sort_probe_L0_s0"), load_pick_config()).objects][:2]
        ['table', 'cube_red']
    """
    from pick_run import grid_cfg

    task, kind, k, _ = parse_run_id(run_dir.name)
    if kind == "P":
        return task_scene(pcfg, task, position=pcfg.tasks[task].positions[k])
    return task_scene(grid_cfg(pcfg, task), task, layout=k)


def telemetry_parts(run_dir: Path) -> list[Path]:
    """Telemetry files of a run: API-3 steps, else ``pick/`` + ``place/`` (M0b cell), else ``telemetry.npz``.

    Example:
        >>> [p.name for p in telemetry_parts(Path("/nonexistent"))]
        ['telemetry.npz']
    """
    return (sorted(run_dir.glob("step*_*/telemetry.npz"))
            or [p for p in (run_dir / "pick" / "telemetry.npz", run_dir / "place" / "telemetry.npz") if p.exists()]
            or [run_dir / "telemetry.npz"])


def telemetry_of(run_dir: Path) -> tuple[dict, list[dict]]:
    parts = telemetry_parts(run_dir)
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
    from agentic_humanoids.render.overlay import REPLAY_LABEL, draw_overlay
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
            frames.append(draw_overlay(img, lines, font_size=max(11, size[1] // 30), kind_label=REPLAY_LABEL))
    finally:
        sc.close()
    return np.stack(frames)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--speed", type=float, default=2.0)
    ap.add_argument("--size", type=int, nargs=2, default=[640, 360])
    a = ap.parse_args()
    from agentic_humanoids.render.core import side_by_side

    clips, titles = [], []
    for r in a.runs:
        path, _, title = r.partition(":")
        p = Path(path)
        clips.append(panel(p, title or p.name, run_pick_config(p), a.speed, a.size))
        titles.append(title or p.name)
        print(f"rendered {p} ({len(clips[-1])} frames)", flush=True)
    n = max(len(c) for c in clips)
    clips = [np.concatenate([c, np.repeat(c[-1:], n - len(c), 0)]) if len(c) < n else c for c in clips]
    print("wrote", side_by_side(clips, a.out, 25.0, titles=titles, crf=18), flush=True)


if __name__ == "__main__":
    main()
