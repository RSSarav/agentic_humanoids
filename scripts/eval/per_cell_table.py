#!/usr/bin/env python3
"""Ticket P2: per-cell API-1 table (request -> refusal or valid reference -> SONIC tracking in Isaac -> contact outcome).

Stages (each its own process; settings in ``configs/experiments/per_cell_table.yaml``, library ``agentic_humanoids.eval.per_cell``):

  track-press (sonic env, one GPU)  every SUCCEEDED request of the press generation benchmark (``press.bench_dirs``) is
                                    tracked open loop in Isaac: nominal spawn, button face ``button_face_offset_m`` ahead
                                    of the requested palm point, reference handed to SONIC as API-1 returned it.
                                    -> <out>/press_track.jsonl (+ <out>/press/<request_id>/telemetry.npz). Resumable.
  gaps        (any env, CPU)        one API-1 request per gap skill (sit, reach, ...): refusal code + reason + seconds
                                    -> <out>/gaps.jsonl
  table       (any env, CPU)        joins press + pick (``pick.tracked_dirs`` rows of scripts/orchestrator/pick_run.py,
                                    ``pick.bench_rows``) + gaps -> <out>/records.jsonl, cells.json, timing.json, per_cell.md

The pick grids are tracked by ``scripts/orchestrator/pick_run.py --task t061|t062 --out <pick.tracked_dirs[t]> --no-video``.

    scripts/remote/clifford/run_job.sh <gpu> logs/p2_track_press.log env PYTHONPATH=src .envs/sonic/bin/python \
        scripts/eval/per_cell_table.py --stage track-press --out runs/eval/p2_per_cell
    .envs/sonic/bin/python scripts/eval/per_cell_table.py --stage gaps --out runs/eval/p2_per_cell
    .envs/sonic/bin/python scripts/eval/per_cell_table.py --stage table --out runs/eval/p2_per_cell

Sample ``track-press`` line: {"request_id": "main_x0.30_y-0.20_z1.00_s0", "status": "ok", "fell": false, "contact": true, ...}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))  # this checkout's code, even when the env's editable install points elsewhere

from agentic_humanoids.eval.per_cell import (  # noqa: E402
    gap_record, load_per_cell_config, markdown_report, pick_bench_records, pick_tracked_records, press_records, read_jsonl,
    track_press_reference,
)  # fmt: skip


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def press_gen_rows(cfg) -> list[dict]:
    """All rows of the press bench dirs (first occurrence of a request id wins)."""
    from agentic_humanoids.motiongen.bench import read_rows

    rows, seen = [], set()
    for d in cfg.press.bench_dirs:
        for r in read_rows(REPO / d / "results.csv"):
            if r["request_id"] not in seen:
                seen.add(r["request_id"])
                rows.append(r)
    return rows


def stage_track_press(cfg, out: Path, limit: int | None, fake: bool) -> None:
    """Track every valid press reference (see module docstring)."""
    from agentic_humanoids.common.watchdog import RunWatchdog
    from agentic_humanoids.schemas import load_npz

    path = out / "press_track.jsonl"
    done = {r["request_id"] for r in read_jsonl(path)}
    todo = [r for r in press_gen_rows(cfg) if r.get("state") == "SUCCEEDED" and r["request_id"] not in done]
    todo = todo[:limit] if limit else todo
    print(json.dumps({"event": "plan", "to_track": len(todo), "already": len(done)}), flush=True)
    if not todo:
        return
    t0 = time.time()
    if fake:
        from agentic_humanoids.orchestrator.fakes import KinematicRuntime

        sim = KinematicRuntime(walk_gain=1.0)
    else:
        from agentic_humanoids.orchestrator.config import load_orchestrator_config
        from agentic_humanoids.orchestrator.execute_skill import OrchestratorRuntime

        over = {"domain_randomization": cfg.press.domain_randomization, "push_events": False}
        sim = OrchestratorRuntime.from_config(load_orchestrator_config(), runs_dir=out / "press", tracker_overrides=over).sim
    print(json.dumps({"event": "launched", "s": round(time.time() - t0, 1), "fake": fake}), flush=True)

    def on_timeout(key: str, elapsed_s: float) -> None:
        _append(path, {"request_id": key, "status": "TIMEOUT", "wall_s": round(elapsed_s, 1)})

    wd = RunWatchdog(cfg.press.run_timeout_s, on_timeout=on_timeout)
    for r in todo:
        t1 = time.time()
        with wd.guard(r["request_id"]):
            row = {"request_id": r["request_id"], "cell_id": r["cell_id"], "seed": int(r["seed"]), "arm": r["arm"],
                   "skill_id": r["skill_id"], "spawn_seed": cfg.press.spawn_seed, "dr": cfg.press.domain_randomization}
            try:
                m = load_npz(REPO / r["motion_path"])
                res = track_press_reference(sim, m, [float(r[a]) for a in ("x", "y", "z")], r["arm"], cfg.press)
                row |= {"status": "ok"} | res
                if not fake and hasattr(sim, "save_telemetry"):
                    sim.save_telemetry(str(out / "press" / r["request_id"] / "telemetry.npz"))
            except Exception as e:  # noqa: BLE001 - a broken run is a row, not a crash of the whole grid
                row |= {"status": "error", "error": f"{type(e).__name__}: {e}"[:300]}
        row["wall_s"] = round(time.time() - t1, 1)
        _append(path, row)
    if hasattr(sim, "close"):
        sim.close()
    print(json.dumps({"event": "done", "s": round(time.time() - t0, 1)}), flush=True)


def stage_gaps(cfg, out: Path) -> None:
    """One API-1 request per gap skill; records the refusal (or the reference, if one comes back)."""
    from agentic_humanoids.motiongen.api import generate_motion

    path = out / "gaps.jsonl"
    path.unlink(missing_ok=True)
    tgt = list(cfg.gaps.target_robot_base)
    for sid in cfg.gaps.skills:
        req = {"request_id": f"p2_gap_{sid}", "skill_id": sid, "seed": 0, "num_candidates": 8, "options": {"mode": cfg.gaps.mode},
               "target": {"position": tgt, "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}}  # fmt: skip
        t = time.time()
        res = generate_motion(req, cfg={"generation": {"out_dir": str(out / "gaps")}})
        _append(path, gap_record(sid, res, time.time() - t, tgt))


def stage_table(cfg, out: Path) -> None:
    """Join every source into records + per-cell rows + timing split + markdown."""
    from agentic_humanoids.eval.per_cell import cell_summary, timing_split

    recs = press_records(press_gen_rows(cfg), read_jsonl(out / "press_track.jsonl"))
    for task, d in cfg.pick.tracked_dirs.items():
        recs += pick_tracked_records(task, read_jsonl(REPO / d / "rows.jsonl"), cfg.pick.lift_min_m)
    if cfg.pick.bench_rows:
        recs += pick_bench_records(read_jsonl(REPO / cfg.pick.bench_rows))
    recs += read_jsonl(out / "gaps.jsonl")
    out.mkdir(parents=True, exist_ok=True)
    (out / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (out / "cells.json").write_text(json.dumps(cell_summary(recs), indent=1))
    (out / "timing.json").write_text(json.dumps(timing_split(recs), indent=1))
    md = markdown_report(recs)
    (out / "per_cell.md").write_text(md)
    print(md)


def main(argv: list[str] | None = None) -> None:
    """CLI (see module docstring).

    Example:
        >>> main(["--stage", "table", "--out", "/tmp/p2_empty", "--set", "press.bench_dirs=[]", "pick.tracked_dirs={}",
        ...       "pick.bench_rows=null"])      # doctest: +ELLIPSIS +SKIP
        # Per-cell API-1 table...
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=["track-press", "gaps", "table"], required=True)
    ap.add_argument("--out", default="runs/eval/p2_per_cell")
    ap.add_argument("--config", default="experiments/per_cell_table")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides a.b=v")
    ap.add_argument("--limit", type=int, default=None, help="track-press: at most this many new references (smoke)")
    ap.add_argument("--fake", action="store_true", help="track-press on the kinematic fake runtime (CPU, no physics)")
    a = ap.parse_args(argv)
    cfg = load_per_cell_config(a.config, a.set)
    out = Path(a.out)
    out = out if out.is_absolute() else REPO / out
    if a.stage == "track-press":
        stage_track_press(cfg, out, a.limit, a.fake)
    elif a.stage == "gaps":
        stage_gaps(cfg, out)
    else:
        stage_table(cfg, out)


if __name__ == "__main__":
    main()
