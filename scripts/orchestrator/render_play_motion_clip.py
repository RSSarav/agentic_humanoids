#!/usr/bin/env python3
"""DEBUG ONLY: render ``play_motion`` runs (``run_play_motion.py`` telemetry) side by side as a small MuJoCo EGL clip (sonic env, headless).

Not the run's video: ``run_play_motion.py`` records the Isaac RTX camera into ``<out>/video/<clip>_s<seed>/``. Every
frame here is labelled ``KINEMATIC REPLAY - no physics``.

Each panel is a kinematic replay of the *recorded* robot state of one SONIC/Isaac run (not a new simulation), with the
reference pose as a translucent ghost when the telemetry has it, labelled with the clip, the seed and the run's outcome
from ``rows.jsonl``. Panels: ``--panels CLIP:SEED ...`` from one ``run_play_motion.py`` output directory.

Run:
    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=8 .envs/sonic/bin/python scripts/orchestrator/render_play_motion_clip.py \
        --run-dir runs/orchestrator/play_motion/dr_on --panels squat_001__A359:0 macarena_001__A545:0 \
        --out runs/orchestrator/play_motion/phase2_M155_completed.mp4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def panel_label(row: dict | None, clip: str, seed: int) -> str:
    """Panel caption from a ``rows.jsonl`` row.

    Example:
        >>> panel_label({"success": True, "fell": False}, "squat_001__A359", 0)
        'squat_001__A359 s0: completed'
        >>> panel_label({"success": False, "fell": True}, "macarena_001__A545", 2)
        'macarena_001__A545 s2: FELL'
        >>> panel_label(None, "x", 1)
        'x s1: no row'
    """
    if row is None:
        return f"{clip} s{seed}: no row"
    outcome = (
        "completed"
        if row.get("success")
        else ("FELL" if row.get("fell") else str(row.get("status", "failed")))
    )
    return f"{clip} s{seed}: {outcome}"


def panel(npz: Path, label: str, size: tuple[int, int], fps_out: float) -> tuple[np.ndarray, float]:
    """Frames of one run's telemetry (``time_s``, ``q``, ``root_pos``, ``root_quat``; ``q_ref`` as ghost if present).

    Example (sonic env, EGL)::

        fr, fps = panel(Path("runs/orchestrator/play_motion/dr_on/telemetry/squat_001__A359_s0.npz"), "squat", (320, 240), 20.0)
        fr.shape     # (n_frames, 240, 320, 3)
    """
    from agentic_humanoids.render.core import MotionArrays, replay_frames as render_frames

    z = np.load(npz, allow_pickle=False)
    t = np.asarray(z["time_s"], dtype=float)
    t = t - t[0]
    ex = MotionArrays(z["q"], z["root_pos"], z["root_quat"], fps=0.0, t=t)
    gh = (
        MotionArrays(z["q_ref"], z["root_pos"], z["root_quat"], fps=0.0, t=t)
        if "q_ref" in z.files
        else None
    )
    return render_frames(ex, gh, label=label, size=size, fps_out=fps_out)


def main() -> None:
    """CLI (see module docstring).

    Example (sonic env, EGL)::

        main()   # writes --out and prints {"out": ..., "panels": N, "frames": F}
    """
    from agentic_humanoids.render.core import side_by_side

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True, help="a run_play_motion.py --out directory")
    ap.add_argument("--panels", nargs="+", required=True, help="CLIP:SEED")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", nargs=2, type=int, default=[320, 240])
    ap.add_argument("--fps", type=float, default=20.0)
    a = ap.parse_args()

    run_dir = Path(a.run_dir)
    rows = [json.loads(x) for x in (run_dir / "rows.jsonl").read_text().splitlines() if x.strip()]
    clips, fps = [], a.fps
    for spec in a.panels:
        clip, seed = spec.rsplit(":", 1)
        row = next((r for r in rows if r["clip"] == clip and r["seed"] == int(seed)), None)
        frames, fps = panel(
            run_dir / "telemetry" / f"{clip}_s{seed}.npz",
            panel_label(row, clip, int(seed)),
            tuple(a.size),
            a.fps,
        )
        clips.append(frames)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    side_by_side(clips, a.out, fps)  # shorter panels hold their last frame
    print(json.dumps({"out": a.out, "panels": len(clips), "frames": max(len(c) for c in clips)}))


if __name__ == "__main__":  # pragma: no cover
    main()
