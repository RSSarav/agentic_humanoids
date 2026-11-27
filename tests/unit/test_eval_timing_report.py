"""Execution-time report (issue 155 c): per-run robot / wall times, per-group quantiles, API-1 latency table, and the
script end to end on a temporary runs tree (copied runs skipped)."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

from agentic_humanoids.common.runs import repo_root
from agentic_humanoids.eval.timing_report import latency_table, run_times, time_table


def _run(d: Path, contact: int | None, press_from: int | None, timings: dict | None = None) -> None:
    (d / "orchestrator").mkdir(parents=True)
    n = 100
    pressed = np.zeros(n, bool) if press_from is None else np.arange(n) >= press_from
    np.savez(d / "orchestrator/telemetry.npz", time_s=np.arange(n) * 0.02, pressed=pressed)
    res = {"metrics": {"contact_step": contact} if contact is not None else {}, "timings": timings or {"execution_s": 12.0}}
    (d / "orchestrator/result.json").write_text(json.dumps(res))


def test_run_times_robot_and_wall(tmp_path: Path) -> None:
    _run(tmp_path / "r", contact=50, press_from=60, timings={"execution_s": 12.0, "generation_s": 0.5, "total_s": 13.0})
    t = run_times(tmp_path / "r")
    assert (t["t_contact_s"], t["t_press_s"], t["t_episode_s"]) == (1.0, 1.2, 1.98)
    assert (t["wall_execution_s"], t["wall_generation_s"], t["wall_total_s"], t["wall_perception_s"]) == (12.0, 0.5, 13.0, None)


def test_run_times_missing_or_unpressed(tmp_path: Path) -> None:
    assert run_times(tmp_path / "none")["t_episode_s"] is None
    _run(tmp_path / "r", contact=None, press_from=None)
    t = run_times(tmp_path / "r")
    assert t["t_press_s"] is None and t["t_contact_s"] is None and t["t_episode_s"] == 1.98


def test_time_table_press_uses_successes_only() -> None:
    rows = [{"arm": "B", "success": True, "t_press_s": 8.0, "wall_execution_s": 90.0},
            {"arm": "B", "success": False, "t_press_s": 3.0, "wall_execution_s": 10.0}]
    d = time_table(rows, ["arm"], ["t_press_s", "wall_execution_s"], only_success=["t_press_s"])[0]
    assert (d["runs"], d["successes"], d["t_press_s_n"], d["t_press_s_median"], d["wall_execution_s_n"]) == (2, 1, 1, 8.0, 2)


def test_latency_table_skips_non_latency_rows(tmp_path: Path) -> None:
    p = tmp_path / "latency.csv"
    p.write_text("config,kind,k,state,total_s\nx,targets,8,SUCCEEDED,1\nx,latency,4,SUCCEEDED,10\nx,latency,4,SUCCEEDED,30\n")
    assert latency_table([p]) == [{"schedule": "x", "k": 4, "requests": 2, "succeeded": 2, "total_s_median": 20.0,
                                   "total_s_min": 10.0, "total_s_max": 30.0}]


def test_script_build_end_to_end(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _run(runs / "EX" / "B__c1__g0__dron", contact=50, press_from=60)
    _run(runs / "EX" / "B__c1__g1__dron", contact=55, press_from=None)
    (runs / "EY" / "B__c1__g0__dron").mkdir(parents=True)
    (runs / "EY" / "B__c1__g0__dron" / "manifest.json").write_text(
        json.dumps({"reused_from": {"exp_dir": "runs/EX", "run_id": "B__c1__g0__dron"}}))
    for exp, ids in (("EX", ["B__c1__g0__dron", "B__c1__g1__dron"]), ("EY", ["B__c1__g0__dron"])):
        p = runs / exp / "_analysis" / "runs.csv"
        p.parent.mkdir(parents=True)
        with p.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["run_id", "arm", "dr", "cell", "success"])
            w.writeheader()
            for i in ids:
                w.writerow({"run_id": i, "arm": "B", "dr": "on", "cell": "c1", "success": i.endswith("g0__dron")})
    spec = importlib.util.spec_from_file_location("timing_script", repo_root() / "scripts/eval/timing_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    out = tmp_path / "ta"
    assert mod.main(["build", "--runs", str(runs), "--exps", "EX", "EY", "--out", str(out),
                     "--latency", str(tmp_path / "nolat" / "*.csv")]) == 0
    rows = list(csv.DictReader((out / "run_times.csv").open()))
    assert len(rows) == 2                                      # the copy in EY is skipped
    arm = list(csv.DictReader((out / "by_arm.csv").open()))[0]
    assert (arm["runs"], arm["successes"], arm["t_press_s_median"], arm["t_contact_s_n"]) == ("2", "1", "1.2", "2")
    assert "Execution time" in (out / "report.md").read_text()
