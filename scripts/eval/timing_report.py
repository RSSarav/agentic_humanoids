#!/usr/bin/env python
"""Execution-time report (issue 155, part c) over analysed button experiments: robot time and compute time per arm and per
target cell, plus API-1's live single-tenant generation latency.

Reads ``runs/<exp>/_analysis/runs.csv`` (arm, cell, DR, contact-verified success) and each run's ``orchestrator/`` record
(:func:`agentic_humanoids.eval.timing_report.run_times`). Runs an experiment copied from another (``reused_from``) are
skipped, so each physical run is counted once (E3's and ABL's arm B appear under E1).

Writes into ``--out`` (default ``runs/timing_analysis``): ``run_times.csv`` (one row per distinct run), ``by_arm.csv``
(experiment / arm / DR), ``by_cell.csv`` (experiment / arm / DR / cell), ``api1_latency.csv`` and ``report.md``.

Usage (sonic env, CPU only):
    .envs/sonic/bin/python scripts/eval/timing_report.py build
    .envs/sonic/bin/python scripts/eval/timing_report.py build --exps E1W_m4hr --out runs/timing_analysis_E1W

Sample output (``build`` over E1-E4 and ABL):
    1700 distinct runs (240 copies skipped) -> runs/timing_analysis/
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from agentic_humanoids.common.runs import repo_root
from agentic_humanoids.eval.failure_report import read_runs_csv
from agentic_humanoids.eval.rundir import reused_from
from agentic_humanoids.eval.timing_report import WALL_STAGES, latency_table, run_times, time_table

DEFAULT_EXPS = ["E1_m4r5", "E2_m4hr", "E3_m4r5", "E4_m4hr", "ABL_m4r5"]
DEFAULT_LATENCY = "runs/gen_latency/*/latency.csv"
ROBOT = ["t_press_s", "t_contact_s", "t_episode_s"]
WALL = [f"wall_{s}_s" for s in WALL_STAGES]


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _abs(root: Path, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else root / p


def _fmt(d: dict, key: str) -> str:
    if d.get(f"{key}_median") is None:
        return "-"
    return f"{d[f'{key}_median']:.2f} [{d[f'{key}_p10']:.2f}, {d[f'{key}_p90']:.2f}]"


def build(args: argparse.Namespace) -> int:
    root = repo_root()
    runs, out = _abs(root, args.runs), _abs(root, args.out)
    rows, skipped = [], 0
    for e in args.exps:
        rs = read_runs_csv(runs / e / "_analysis" / "runs.csv", exp=e)
        if not rs:
            sys.exit(f"no runs.csv for {e} (run the experiment's analysis first)")
        for r in rs:
            rd = runs / e / str(r["run_id"])
            if reused_from(rd):
                skipped += 1
                continue
            rows.append({"exp": e, "run_id": r["run_id"], "arm": r.get("arm"), "dr": r.get("dr"), "cell": r.get("cell"),
                         "success": r.get("success"), **run_times(rd)})  # fmt: skip
    _write_csv(out / "run_times.csv", rows)
    by_arm = time_table(rows, ["exp", "arm", "dr"], ROBOT + WALL, only_success=["t_press_s"])
    _write_csv(out / "by_arm.csv", by_arm)
    by_cell = time_table(rows, ["exp", "arm", "dr", "cell"], ["t_press_s", "wall_execution_s"], only_success=["t_press_s"])
    _write_csv(out / "by_cell.csv", by_cell)
    found = sorted(root.glob(args.latency)) if not Path(args.latency).is_absolute() else sorted(Path("/").glob(args.latency[1:]))
    lat_files = [p for p in found if latency_table([p])]   # older study formats (no ``kind`` column) contribute nothing
    lat = latency_table(lat_files)
    _write_csv(out / "api1_latency.csv", lat)
    _report(out, args.exps, rows, skipped, by_arm, by_cell, lat, [str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
                                                                  for p in lat_files])  # fmt: skip
    print(f"{len(rows)} distinct runs ({skipped} copies skipped) -> {out.relative_to(root) if out.is_relative_to(root) else out}/")
    return 0


def _report(out: Path, exps: list[str], rows: list[dict], skipped: int, by_arm: list[dict], by_cell: list[dict],
            lat: list[dict], lat_files: list[str]) -> None:  # fmt: skip
    L = ["# Execution time over the button experiments", "",
         f"Experiments: {', '.join(exps)}; {len(rows)} distinct runs ({skipped} copied runs skipped).", "",
         "**Robot time** is simulated time (50 Hz recorder) from the start of the run: to the first live press (successful "
         "runs only), to API-2's \"at contact\" row, and the whole recording. Episode segments have fixed lengths, so the "
         "recording length barely varies within an arm.", "",
         "**Wall time** is API-2's own timing. The sweeps ran two jobs per GPU (each run about 1.4x slower than "
         "single-tenant), and generation replayed stored API-1 candidate sets, so `generation` is a cache read. The live "
         "generation cost is in the API-1 latency table below. Runs that stopped before executing a reach (a refused "
         "plan, no feasible candidate, a perception failure) have short wall times; they set the 10th percentile of "
         "several arms.", "",
         "## Per arm (median [10th, 90th percentile])", "",
         "| exp | arm | DR | runs | successes | time to press (s) | time to contact (s) | recording (s) | wall execution (s) | wall total (s) |",
         "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    L += [f"| {d['exp']} | {d['arm']} | {d['dr']} | {d['runs']} | {d['successes']} | {_fmt(d, 't_press_s')} | "
          f"{_fmt(d, 't_contact_s')} | {_fmt(d, 't_episode_s')} | {_fmt(d, 'wall_execution_s')} | {_fmt(d, 'wall_total_s')} |"
          for d in by_arm]  # fmt: skip
    L += ["", "## Across target cells", "",
          "Spread of the per-cell median time to press (cells with at least one success), per arm:", "",
          "| exp | arm | DR | cells with a success | per-cell median time to press: min / median / max (s) |", "|---|---|---|---|---|"]
    groups: dict[tuple, list[float]] = {}
    for d in by_cell:
        groups.setdefault((d["exp"], d["arm"], d["dr"]), [])
        if d["t_press_s_median"] is not None:
            groups[(d["exp"], d["arm"], d["dr"])].append(d["t_press_s_median"])
    for k, v in groups.items():
        cells = sum(1 for d in by_cell if (d["exp"], d["arm"], d["dr"]) == k)
        s = sorted(v)
        L.append(f"| {k[0]} | {k[1]} | {k[2]} | {len(s)}/{cells} | "
                 + (f"{s[0]:.2f} / {s[len(s) // 2]:.2f} / {s[-1]:.2f} |" if s else "- |"))  # fmt: skip
    L += ["", "## API-1 live generation latency (single-tenant, library entry point)", "",
          f"Sources: {', '.join(f'`{p}`' for p in lat_files) or 'none found'}.", "",
          "| schedule | K | requests | succeeded | total s, median [min, max] |", "|---|---|---|---|---|"]
    L += [f"| {d['schedule']} | {d['k']} | {d['requests']} | {d['succeeded']} | {d['total_s_median']} "
          f"[{d['total_s_min']}, {d['total_s_max']}] |" for d in lat]  # fmt: skip
    (out / "report.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps({"exps": exps, "runs": len(rows), "copies_skipped": skipped}, indent=1) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--exps", nargs="+", default=DEFAULT_EXPS)
    b.add_argument("--runs", default="runs", help="directory holding the experiment dirs")
    b.add_argument("--out", default="runs/timing_analysis")
    b.add_argument("--latency", default=DEFAULT_LATENCY, help="glob of latency-study latency.csv files")
    args = ap.parse_args(argv)
    return build(args)


if __name__ == "__main__":
    raise SystemExit(main())
