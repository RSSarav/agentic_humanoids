#!/usr/bin/env python3
"""``play_motion`` (issue 155) over SONIC example clips x seeds through API-2 ``execute_skill`` (sonic env, one GPU).

One Isaac launch plays every requested clip once per seed, open loop from a standing start, and records success = the
clip finished and SONIC never terminated (``orchestrator.play_motion``). The button wall is parked below the floor by
every reset, so the scene is ground only. ``--dr on|off`` sets the tracker's domain randomization (push events off).

``execute_skill`` dispatches ``play_motion`` before touching any press machinery, so the runtime here only carries
``sim`` and no press or walk banks are needed (``--fake`` uses the kinematic CPU runtime instead of Isaac).

Outputs in ``--out``: ``rows.jsonl`` (one JSON line per run, also printed), ``summary.json`` and ``summary.md``
(per-clip successes / falls), and per-run ``telemetry/<clip>_s<seed>.npz`` (for MuJoCo replay clips) unless
``--no-telemetry``. Per run ``video/<clip>_s<seed>/world_camera.mp4`` is the Isaac RTX world camera (``configs/ui.yaml``
preset ``button``; run under ``AH_ISOLATE=bwrap`` on clifford, else the MuJoCo replica labelled ``KINEMATIC REPLAY - no
physics``); ``--no-video`` turns it off. ``--resume`` skips (clip, seed) pairs already in ``rows.jsonl``; ``--run-timeout-s`` ends a stuck run
with exit code 75 after recording a ``TIMEOUT`` row (``common.watchdog``), so a relaunch with ``--resume`` finishes.

Run (GPU):
    scripts/remote/clifford/run_job.sh 5 logs/play_motion_dr_on.log .envs/sonic/bin/python \
        scripts/orchestrator/run_play_motion.py --seeds 0 1 2 --dr on --out runs/orchestrator/play_motion/dr_on
    # with the Isaac RTX video (clifford): AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/<name>.log \
    #     .envs/sonic/bin/python scripts/orchestrator/run_play_motion.py ... --hard-exit
Example (CPU, kinematic fake):
    .envs/sonic/bin/python scripts/orchestrator/run_play_motion.py --fake --clips squat_001__A359 --seeds 0 \
        --out runs/orchestrator/play_motion/fake
    # -> {"clip": "squat_001__A359", "seed": 0, "status": "SUCCEEDED", "success": true, "fell": false, ...}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any


class _SimOnly:
    """Runtime holder for ``execute_skill``'s ``play_motion`` branch, which only reads ``runtime.sim``.

    Example:
        >>> _SimOnly(sim="x").sim
        'x'
    """

    def __init__(self, sim: Any) -> None:
        self.sim = sim


def run_row(rt: Any, clip: str, seed: int, dr: str | None, telemetry_dir: Path | None) -> dict:
    """One ``play_motion`` run through ``execute_skill``; returns its row (status, success, fall, timing, guard).

    Example (CPU):
        >>> from agentic_humanoids.orchestrator.fakes import KinematicRuntime
        >>> r = run_row(_SimOnly(KinematicRuntime()), "squat_001__A359", 0, None, None)
        >>> r["status"], r["success"], r["fell"], r["duration_s"]
        ('SUCCEEDED', True, False, 8.48)
    """
    from agentic_humanoids.orchestrator.execute_skill import execute_skill
    from agentic_humanoids.schemas import SkillRequest

    t0 = time.time()
    res = execute_skill(SkillRequest(skill_id="play_motion", options={"clip": clip}, seed=seed), rt)
    seg = (res.provenance.extra or {}).get("segment") or {}
    row = {"clip": clip, "seed": seed, "dr": dr, "status": res.status.value, "error": res.error.code.value if res.error else None,
           "error_message": res.error.message[:200] if res.error else None, "success": res.metrics.get("success"),
           "fell": res.metrics.get("fell"), "duration_s": res.metrics.get("duration_s"), "steps": res.metrics.get("steps"),
           "guard": (seg.get("info") or {}).get("guard"), "wall_s": round(time.time() - t0, 1), "telemetry": None}  # fmt: skip
    if telemetry_dir is not None and hasattr(rt.sim, "save_telemetry"):
        row["telemetry"] = rt.sim.save_telemetry(str(telemetry_dir / f"{clip}_s{seed}.npz"))
    return row


def summarize(rows: list[dict]) -> dict:
    """Per-clip and overall counts: runs, successes, falls, other failures (errors, timeouts, unfinished clips).

    Example:
        >>> s = summarize([{"clip": "a", "success": True, "fell": False}, {"clip": "a", "success": False, "fell": True},
        ...                {"clip": "b", "success": False, "fell": None, "status": "TIMEOUT"}])
        >>> s["clips"]["a"], s["overall"]
        ({'runs': 2, 'successes': 1, 'falls': 1, 'other_failures': 0}, {'runs': 3, 'successes': 1, 'falls': 1, 'other_failures': 1})
    """

    def count(rs: list[dict]) -> dict:
        succ = sum(bool(r.get("success")) for r in rs)
        falls = sum(bool(r.get("fell")) for r in rs)
        return {
            "runs": len(rs),
            "successes": succ,
            "falls": falls,
            "other_failures": len(rs) - succ - falls,
        }

    clips = sorted({r["clip"] for r in rows})
    return {
        "clips": {c: count([r for r in rows if r["clip"] == c]) for c in clips},
        "overall": count(rows),
    }


def summary_md(summ: dict, dr: str | None) -> str:
    """Markdown table of :func:`summarize` output.

    Example:
        >>> print(summary_md({"clips": {"a": {"runs": 3, "successes": 3, "falls": 0, "other_failures": 0}},
        ...                   "overall": {"runs": 3, "successes": 3, "falls": 0, "other_failures": 0}}, "on"))
        | clip (DR on) | runs | success | falls | other failures |
        |---|---|---|---|---|
        | a | 3 | 3 | 0 | 0 |
        | **all** | 3 | 3 | 0 | 0 |
    """
    head = f"| clip (DR {dr or 'default'}) | runs | success | falls | other failures |\n|---|---|---|---|---|\n"
    line = "| {} | {runs} | {successes} | {falls} | {other_failures} |\n"
    body = "".join(line.format(c, **v) for c, v in summ["clips"].items())
    return head + body + line.format("**all**", **summ["overall"]).rstrip("\n")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI (see module docstring); returns 0 when every run was recorded (failures and falls included).

    Example (CPU):
        >>> import tempfile, contextlib, io
        >>> d = tempfile.mkdtemp()
        >>> with contextlib.redirect_stdout(io.StringIO()):
        ...     code = main(["--fake", "--clips", "squat_001__A359", "--seeds", "0", "1", "--no-telemetry", "--out", d])
        >>> code
        0
        >>> json.loads((Path(d) / "summary.json").read_text())["summary"]["overall"]
        {'runs': 2, 'successes': 2, 'falls': 0, 'other_failures': 0}
    """
    from agentic_humanoids.tracking.example_clips import list_example_clips

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--clips", nargs="*", default=None, help="clip names (default: every example clip)"
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument(
        "--dr",
        choices=["on", "off"],
        default=None,
        help="tracker domain randomization (default: tracker config)",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--fake", action="store_true", help="kinematic CPU runtime instead of Isaac (no GPU)"
    )
    ap.add_argument(
        "--resume", action="store_true", help="skip (clip, seed) pairs already in <out>/rows.jsonl"
    )
    ap.add_argument(
        "--run-timeout-s",
        type=float,
        default=0.0,
        help="per-run stall timeout; exit 75 after a TIMEOUT row",
    )
    ap.add_argument("--no-telemetry", action="store_true")
    ap.add_argument("--no-video", action="store_true",
                    help="do not record <out>/video/<clip>_s<seed>/ (Isaac RTX camera; MuJoCo replica without RTX)")
    ap.add_argument("--hard-exit", action="store_true",
                    help="end with os._exit(0) after the summary and close(): with the Isaac RTX camera under bwrap the process does "
                         "not exit after close() (wave2_play_video_v1 hung 10 min after done), and run_job.sh "
                         "writes EXIT_CODE only once it does")
    a = ap.parse_args(list(argv) if argv is not None else None)

    known = list_example_clips()
    clips = a.clips or known
    unknown = [c for c in clips if c not in known]
    if unknown:
        print(json.dumps({"event": "error", "unknown_clips": unknown, "known": known}), flush=True)
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tel = None if a.no_telemetry else out / "telemetry"
    if tel is not None:
        tel.mkdir(exist_ok=True)

    from agentic_humanoids.common.runs import read_jsonl
    from agentic_humanoids.common.watchdog import RunWatchdog

    rows = read_jsonl(out / "rows.jsonl") if a.resume and (out / "rows.jsonl").exists() else []
    done = {(r["clip"], r["seed"]) for r in rows}
    todo = [(c, s) for c in clips for s in a.seeds if (c, s) not in done]
    t0 = time.time()
    if a.fake:
        from agentic_humanoids.orchestrator.fakes import KinematicRuntime

        sim = KinematicRuntime()
    else:
        from agentic_humanoids.orchestrator.config import load_orchestrator_config
        from agentic_humanoids.orchestrator.isaac_runtime import IsaacButtonRuntime

        over = (
            None if a.dr is None else {"domain_randomization": a.dr == "on", "push_events": False}
        )
        sim = IsaacButtonRuntime(load_orchestrator_config(), tracker_overrides=over,
                                 video=None if a.no_video else "auto")
    rt = _SimOnly(sim)
    print(
        json.dumps(
            {"event": "launched", "s": round(time.time() - t0, 1), "runs": len(todo), "dr": a.dr}
        ),
        flush=True,
    )

    def record(row: dict) -> None:
        rows.append(row)
        print(json.dumps(row), flush=True)
        with (out / "rows.jsonl").open("a") as fh:
            fh.write(json.dumps(row) + "\n")

    def on_timeout(key: str, elapsed_s: float) -> None:
        clip_, seed_ = key.rsplit("|", 1)
        record({"clip": clip_, "seed": int(seed_), "dr": a.dr, "status": "TIMEOUT", "error": "TIMEOUT",
                "error_message": f"no progress for {elapsed_s:.0f} s", "success": False, "fell": None,
                "wall_s": round(elapsed_s, 1)})  # fmt: skip

    watchdog = RunWatchdog(a.run_timeout_s, on_timeout=on_timeout)
    for clip, seed in todo:
        with watchdog.guard(f"{clip}|{seed}"):
            start = getattr(sim, "start_video", None)  # orchestrator.video (Isaac runtime only)
            if start is not None:
                start(out / "video" / f"{clip}_s{seed}", skill=f"play_motion({clip})")
            row = run_row(rt, clip, seed, a.dr, tel)
            stop = getattr(sim, "stop_video", None)
            vid = stop(clip=clip, seed=seed) if stop is not None else None
            row["video"] = None if not vid else {"source": vid["source"], "mp4": {k: str(v) for k, v in vid["mp4"].items()}}
        record(row)
    if hasattr(sim, "close"):
        sim.close()
    summ = summarize([r for r in rows if r["clip"] in clips and r["seed"] in a.seeds])
    (out / "summary.json").write_text(json.dumps({"skill": "play_motion", "dr": a.dr, "seeds": a.seeds, "clips": clips,
                                                  "fake": a.fake, "summary": summ, "wall_s": round(time.time() - t0, 1)},
                                                 indent=1))  # fmt: skip
    (out / "summary.md").write_text(summary_md(summ, a.dr) + "\n")
    print(
        json.dumps({"event": "done", "overall": summ["overall"], "s": round(time.time() - t0, 1)}),
        flush=True,
    )
    if a.hard_exit:  # only after a normal finish
        import os

        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
