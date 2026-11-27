"""Tests for ``agentic_humanoids.common.watchdog`` and the stall/resume options of
``scripts/orchestrator/run_button_experiment.py`` (fake kinematic runtime, CPU).

Run:
    .envs/sonic/bin/python -m pytest -q tests/unit/test_common_watchdog.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import time
from pathlib import Path

from agentic_humanoids.common.watchdog import STALL_EXIT_CODE, RunWatchdog

ROOT = Path(__file__).resolve().parents[2]


def test_fires_once_with_key_then_exit_code():
    calls: list = []
    wd = RunWatchdog(0.05, poll_s=0.01, on_timeout=lambda k, s: calls.append((k, s > 0.05)), exit_fn=calls.append)
    with wd.guard("cond|target|1"):
        time.sleep(0.25)
    assert calls == [("cond|target|1", True), STALL_EXIT_CODE]


def test_fast_steps_and_disabled_watchdog_never_fire():
    calls: list = []
    wd = RunWatchdog(0.2, poll_s=0.01, exit_fn=calls.append)
    for i in range(5):
        with wd.guard(f"k{i}"):
            time.sleep(0.05)
    time.sleep(0.3)  # idle between steps is not watched
    off = RunWatchdog(0.0, exit_fn=calls.append)
    with off.guard("x"):
        time.sleep(0.05)
    assert calls == [] and not off.enabled


def test_exits_even_if_on_timeout_raises():
    calls: list = []

    def boom(_k: str, _s: float) -> None:
        raise RuntimeError("disk full")

    wd = RunWatchdog(0.02, poll_s=0.01, on_timeout=boom, exit_fn=calls.append)
    with wd.guard("k"):
        time.sleep(0.15)
    assert calls == [STALL_EXIT_CODE]


def test_ends_a_process_whose_main_thread_is_blocked_in_native_code(tmp_path: Path):
    """The failure it exists for: the main thread waits forever on a lock (no Python bytecode runs, so SIGALRM handlers
    never would); the watchdog thread still records the step and ends the process with the stall exit code."""
    marker = tmp_path / "timeout.txt"
    code = textwrap.dedent(f"""
        import threading
        from agentic_humanoids.common.watchdog import RunWatchdog
        wd = RunWatchdog(0.3, poll_s=0.05, on_timeout=lambda k, s: open({str(marker)!r}, "w").write(k))
        lock = threading.Lock(); lock.acquire()
        with wd.guard("stuck-run"):
            lock.acquire()  # blocks forever
    """)
    t0 = time.monotonic()
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert r.returncode == STALL_EXIT_CODE, r.stderr
    assert time.monotonic() - t0 < 20
    assert marker.read_text() == "stuck-run"
    assert "no progress" in r.stderr


def _run_fake(out: Path, *extra: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(ROOT / "scripts/orchestrator/run_button_experiment.py"), "--fake", "--scenario", "stand",
           "--conds", "closed", "--zs", "1.0", "--ys", "-0.15", "--out", str(out), *extra]  # fmt: skip
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=600)


def test_button_experiment_resume_skips_recorded_runs(tmp_path: Path):
    out = tmp_path / "exp"
    r1 = _run_fake(out, "--seeds", "0", "--run-timeout-s", "600")
    assert r1.returncode == 0, r1.stderr[-2000:]
    # a TIMEOUT row as the watchdog writes it: resume must skip that run too
    with (out / "rows.jsonl").open("a") as fh:
        fh.write(json.dumps({"cond": "closed", "target": "s_x0.50_y-0.15_z1.00", "seed": 1, "status": "TIMEOUT",
                             "error": "TIMEOUT", "success": False}) + "\n")  # fmt: skip
    r2 = _run_fake(out, "--seeds", "0", "1", "2", "--resume")
    assert r2.returncode == 0, r2.stderr[-2000:]
    ran = [json.loads(x) for x in r2.stdout.splitlines() if x.startswith('{"cond"')]
    assert [x["seed"] for x in ran] == [2]
    summ = json.loads((out / "summary.json").read_text())
    assert summ["summary"]["closed"]["n"] == 3 and "TIMEOUT" in summ["summary"]["closed"]["errors"]


def test_pick_run_resume_skips_recorded_and_timed_out_runs(tmp_path: Path):
    """``pick_run.py`` (kinematic fake, ground pick): rows are written as runs finish, so ``--resume`` skips them and a
    TIMEOUT row as the watchdog writes it; the summary counts the timeout as an unsuccessful run."""
    from agentic_humanoids.orchestrator.pick.config import load_pick_config

    tc = load_pick_config([]).tasks["t062"]
    ids = [f"t062_P{i}_s{s}" for i in range(len(tc.positions)) for s in tc.seeds][:3]
    out = tmp_path / "pick"
    cmd = [sys.executable, str(ROOT / "scripts/orchestrator/pick_run.py"), "--task", "t062", "--fake", "--out", str(out)]
    r1 = subprocess.run([*cmd, "--limit", "1", "--run-timeout-s", "600"], capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert r1.returncode == 0, r1.stderr[-2000:]
    with (out / "rows.jsonl").open("a") as fh:
        fh.write(json.dumps({"run_id": ids[1], "status": "TIMEOUT", "failure_mode": "timeout", "success": False}) + "\n")
    r2 = subprocess.run([*cmd, "--limit", "3", "--resume"], capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert r2.returncode == 0, r2.stderr[-2000:]
    ran = [json.loads(x)["run_id"] for x in r2.stdout.splitlines() if x.startswith('{"run_id"')]
    assert ran == [ids[2]]
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    assert [r["run_id"] for r in rows] == ids
    summ = json.loads((out / "summary.json").read_text())["summary"]
    assert summ["n"] == 3 and summ["failure_modes"].get("timeout") == 1
