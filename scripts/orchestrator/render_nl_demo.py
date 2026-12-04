#!/usr/bin/env python3
"""Render a ``run_nl_demo.py`` output directory as one demo mp4 (sonic env, MuJoCo EGL, headless).

Per case (in ``rows.jsonl`` order, one seed): a title card with the typed instruction, the replayed agent's plan and the
task status, then each executed step as a kinematic replay of the *recorded* SONIC/Isaac robot state (not a new
simulation) with the button wall and cap when the telemetry has them. Cases that execute nothing (clarification,
refusal) are a title card only.

Run:
    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=<gpu> .envs/sonic/bin/python scripts/orchestrator/render_nl_demo.py \
        --run-dir runs/orchestrator/nl_demo --out runs/orchestrator/nl_demo/e2e_skills_demo.mp4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def card_lines(row: dict, stages: str | None = None, who: str | None = None, width: int = 84) -> list[str]:
    """Title-card text for one ``rows.jsonl`` row (``stages``: optional line naming the perception / motion source;
    ``who``: agent label, default from ``agent_source``). Lines longer than ``width`` characters wrap.

    Example:
        >>> card_lines({"instruction": "Dance", "plan": ["play_motion(dance_in_da_party_001__A464)"], "status": "SUCCEEDED",
        ...             "steps": [{"skill_id": "play_motion", "clip": "dance_in_da_party_001__A464"}],
        ...             "clarification": None, "errors": [], "assumptions": []})
        ['"Dance"', 'agent (replayed): play_motion(dance_in_da_party_001__A464)', 'result: SUCCEEDED']
        >>> card_lines({"instruction": "Do some exercise", "plan": [], "status": "NEEDS_CLARIFICATION", "steps": [],
        ...             "clarification": "Which one do you mean?", "errors": ["AMBIGUOUS_INSTRUCTION"], "assumptions": []})[1:]
        ['agent (replayed): asks "Which one do you mean?"', 'result: NEEDS_CLARIFICATION']
    """
    plan = row["plan"]
    src = row.get("agent_source") or "replay"
    who = who or ("agent (replayed)" if src.startswith("replay") else f"agent ({src})")
    if plan:
        agent = f"{who}: " + " -> ".join(plan)
    elif row.get("clarification"):
        agent = f'{who}: asks "{row["clarification"]}"'
    else:
        agent = f"{who}: refuses (" + ", ".join(row["errors"]) + ")"
    out = [f'"{row["instruction"]}"', agent] + ([stages] if stages else [])
    out += [f"assumption: {a}" for a in row.get("assumptions") or []]
    out += [f"result: {row['status']}" + (f" ({', '.join(row['errors'])})" if row["status"] != "SUCCEEDED"
                                           and row["errors"] and row["plan"] else "")]  # fmt: skip
    return [w for line in out for w in (textwrap.wrap(line, width, subsequent_indent="    ") or [""])]


def agent_label(case_dir: Path, row: dict) -> str | None:
    """``agent (<model>, live)`` from the case's recorded LLM transcript; None for replayed / unrecorded runs.

    Example:
        >>> agent_label(Path("/nonexistent"), {"agent_source": "replay (pre-built outputs)"}) is None
        True
    """
    if (row.get("agent_source") or "replay").startswith("replay"):
        return None
    tr = case_dir / "llm_transcript.jsonl"
    model = json.loads(tr.read_text().splitlines()[0]).get("model") if tr.exists() and tr.read_text().strip() else None
    return f"agent ({model or row['agent_source'].split(' ')[0]}, live)"


def stages_line(pipeline: dict | None, row: dict) -> str | None:
    """One card line naming perception and the reach-motion source (None without a recorded pipeline).

    Example:
        >>> stages_line({"perception_backend": "oracle", "motion_source": "api1", "api1": {"k": 8}},
        ...             {"steps": [{"skill_id": "press_button", "motion_source": "api1"}]})
        'perception: oracle (live camera) | press motion: generated live by API-1 (DreamControl, best of 8)'
        >>> stages_line(None, {"steps": []}) is None
        True
    """
    if not pipeline:
        return None
    pb = pipeline.get("perception_backend", "gt")
    per = "gt (simulator state)" if pb == "gt" else f"{pb} (live camera)"
    srcs = [s.get("motion_source") for s in row.get("steps", []) if s.get("skill_id") != "play_motion"]
    src = srcs[-1] if srcs and srcs[-1] else pipeline.get("motion_source")
    live = str(src).startswith("api1") and pipeline.get("api1")
    mot = f"generated live by API-1 (DreamControl, best of {pipeline['api1']['k']})" if live else str(src)
    return f"perception: {per} | press motion: {mot}"


def card(lines: list[str], size: tuple[int, int], n: int, font_size: int = 14) -> np.ndarray:
    """``n`` identical frames of white text on black.

    Example:
        >>> card(["hello"], (64, 48), 3).shape
        (3, 48, 64, 3)
    """
    from agentic_humanoids.render.overlay import draw_overlay

    f = draw_overlay(np.zeros((size[1], size[0], 3), np.uint8), [""] + lines, font_size=font_size)
    return np.repeat(f[None], n, axis=0)


def step_frames(step_dir: Path, size: tuple[int, int], fps: float) -> np.ndarray:
    """Frames of one executed step (``sim_telemetry.npz`` + ``step_result.json``).

    Example (sonic env, EGL)::

        step_frames(Path("runs/orchestrator/nl_demo/play_001_s0/step0_play_motion"), (640, 360), 20.0).shape
    """
    from agentic_humanoids.render.core import MotionArrays, render_frames

    z = np.load(step_dir / "sim_telemetry.npz", allow_pickle=False)
    res = json.loads((step_dir / "step_result.json").read_text())
    t = np.asarray(z["time_s"], dtype=float)
    t = t - t[0]
    ex = MotionArrays(z["q"], z["root_pos"], z["root_quat"], fps=0.0, t=t)
    clip = (res.get("provenance", {}).get("extra") or {}).get("clip")
    label = f"{res['skill_id']}{'(' + clip + ')' if clip else ''}: {res['status']}"
    kw: dict = {}
    if "button_pos" in z.files and np.all(np.isfinite(z["button_pos"])) and res["skill_id"] != "play_motion":
        from render_press_clip import button_objects

        travel = np.asarray(z["button_travel"], dtype=float)
        kw = {"scene_objects": button_objects(np.asarray(z["button_pos"], dtype=float), float(z["button_yaw"])),
              "object_travel": {"button": travel}, "bar": (np.clip(travel / 0.01, 0, 1), "button travel (10 mm = full)")}  # fmt: skip
        label += f" (max travel {1000 * travel.max():.1f} mm)"
    cam = {"track": True, "distance": 3.0, "azimuth": 300.0, "elevation": -15.0, "lookat_z": 0.9, "smooth_s": 0.5}
    fr, _ = render_frames(ex, None, label=label, size=size, fps_out=fps, camera=cam, **kw)
    return fr


def main(argv: list[str] | None = None) -> int:
    """CLI (see module docstring). Returns 0.

    Example (sonic env, EGL)::

        main(["--run-dir", "runs/orchestrator/nl_demo", "--out", "runs/orchestrator/nl_demo/e2e_skills_demo.mp4"])
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", nargs=2, type=int, default=[640, 360])
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--card-s", type=float, default=2.5, help="minimum title-card time")
    ap.add_argument("--card-s-per-line", type=float, default=0.6, help="title-card time per text line")
    a = ap.parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "egl")
    from agentic_humanoids.render.video import write_video

    run = Path(a.run_dir)
    size = (a.size[0], a.size[1])
    rows = [json.loads(x) for x in (run / "rows.jsonl").read_text().splitlines() if x.strip()]
    pl = json.loads((run / "summary.json").read_text()).get("pipeline") if (run / "summary.json").exists() else None
    segs = []
    for r in (r for r in rows if r["seed"] == a.seed):
        lines = card_lines(r, stages_line(pl, r), agent_label(run / f"{r['case_id']}_s{r['seed']}", r))
        segs.append(card(lines, size, int(max(a.card_s, a.card_s_per_line * len(lines)) * a.fps)))
        for d in sorted((run / f"{r['case_id']}_s{r['seed']}").glob("step*_*/"), key=lambda p: int(p.name[4:].split("_")[0])):
            if (d / "sim_telemetry.npz").exists() and (d / "step_result.json").exists():
                segs.append(step_frames(d, size, a.fps))
    out = write_video(np.concatenate(segs, axis=0), a.out, a.fps)
    print(json.dumps({"out": out, "frames": int(sum(len(s) for s in segs)), "bytes": Path(out).stat().st_size}))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
