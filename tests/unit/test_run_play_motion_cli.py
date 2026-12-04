"""``scripts/orchestrator/run_play_motion.py`` (issue 155) with the kinematic fake runtime: rows, summary, resume, falls."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json

import pytest

from agentic_humanoids.motiongen.config import repo_root
from agentic_humanoids.tracking.example_clips import list_example_clips


def _load():
    spec = importlib.util.spec_from_file_location(
        "run_play_motion", repo_root() / "scripts" / "orchestrator" / "run_play_motion.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def rpm():
    return _load()


def _main(rpm, args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = rpm.main(args)
    return code, [json.loads(x) for x in buf.getvalue().splitlines()]


def test_all_clips_two_seeds(rpm, tmp_path):
    code, lines = _main(
        rpm, ["--fake", "--seeds", "0", "1", "--no-telemetry", "--out", str(tmp_path)]
    )
    assert code == 0
    rows = [x for x in lines if "clip" in x]
    assert len(rows) == 2 * len(list_example_clips())
    assert all(r["status"] == "SUCCEEDED" and r["success"] and not r["fell"] for r in rows)
    summ = json.loads((tmp_path / "summary.json").read_text())["summary"]
    assert summ["overall"] == {
        "runs": len(rows),
        "successes": len(rows),
        "falls": 0,
        "other_failures": 0,
    }
    assert "| **all** |" in (tmp_path / "summary.md").read_text()


def test_resume_skips_recorded_runs(rpm, tmp_path):
    clip = "squat_001__A359"
    _main(
        rpm, ["--fake", "--clips", clip, "--seeds", "0", "--no-telemetry", "--out", str(tmp_path)]
    )
    code, lines = _main(
        rpm,
        [
            "--fake",
            "--clips",
            clip,
            "--seeds",
            "0",
            "1",
            "--resume",
            "--no-telemetry",
            "--out",
            str(tmp_path),
        ],
    )
    assert code == 0
    assert [(x["clip"], x["seed"]) for x in lines if "clip" in x] == [(clip, 1)]
    assert json.loads((tmp_path / "summary.json").read_text())["summary"]["overall"]["runs"] == 2


def test_fall_is_counted(rpm, tmp_path, monkeypatch):
    from agentic_humanoids.orchestrator import fakes

    orig = fakes.KinematicRuntime
    monkeypatch.setattr(fakes, "KinematicRuntime", lambda **kw: orig(fall_after_s=1.0, **kw))
    code, lines = _main(
        rpm,
        [
            "--fake",
            "--clips",
            "squat_001__A359",
            "--seeds",
            "0",
            "--no-telemetry",
            "--out",
            str(tmp_path),
        ],
    )
    row = next(x for x in lines if "clip" in x)
    assert (
        code == 0
        and row["status"] == "ABORTED"
        and row["error"] == "ROBOT_FELL"
        and row["fell"] is True
    )
    assert json.loads((tmp_path / "summary.json").read_text())["summary"]["overall"]["falls"] == 1


def test_unknown_clip_exits_2(rpm, tmp_path):
    code, lines = _main(rpm, ["--fake", "--clips", "moonwalk", "--out", str(tmp_path)])
    assert code == 2 and lines[0]["unknown_clips"] == ["moonwalk"]


def test_telemetry_written(rpm, tmp_path):
    code, lines = _main(
        rpm, ["--fake", "--clips", "squat_001__A359", "--seeds", "0", "--out", str(tmp_path)]
    )
    row = next(x for x in lines if "clip" in x)
    assert (
        code == 0
        and row["telemetry"]
        and (tmp_path / "telemetry" / "squat_001__A359_s0.npz").exists()
    )
