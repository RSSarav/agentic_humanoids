"""API-3 runs named-clip plans end to end (fake simulator): play_motion alone, chained, and after a button press."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json

from agentic_humanoids.motiongen.config import repo_root
from agentic_humanoids.orchestrator.execute_instruction import (
    InstructionRuntime,
    execute_instruction,
)
from agentic_humanoids.orchestrator.fakes import make_fake_runtime

DANCE, SQUAT = "dance_in_da_party_001__A464", "squat_001__A359"


def _run(case_id: str, instruction: str):
    orch = make_fake_runtime()
    orch.sim.place_button([0.47, -0.17, 0.97], 0.0)
    return execute_instruction(instruction, None, InstructionRuntime.from_orchestrator(orch), {"case_id": case_id})


def test_dance_runs_play_motion_and_records_the_clip():
    r = _run("play_001", "Dance")
    assert r.status.value == "SUCCEEDED" and not r.errors
    assert [(d.skill_id, d.motion) for d in r.decisions] == [("play_motion", DANCE)]
    assert r.grounded_targets == []  # a named clip has no target
    assert r.step_results[0].provenance.extra["clip"] == DANCE


def test_two_clips_in_sequence():
    r = _run("play_009", "Dance and then do a squat")
    assert r.status.value == "SUCCEEDED"
    assert [s.provenance.extra["clip"] for s in r.step_results] == [DANCE, SQUAT]


def test_press_then_dance_mixes_an_object_skill_and_a_clip():
    r = _run("play_010", "Press the button and then dance")
    assert r.status.value == "SUCCEEDED"
    assert [(d.skill_id, d.object_id, d.motion) for d in r.decisions] == [("press_button", "button_1", None),
                                                                           ("play_motion", None, DANCE)]  # fmt: skip
    assert [g.object_id for g in r.grounded_targets] == ["button_1"]
    assert [s.status.value for s in r.step_results] == ["SUCCEEDED", "SUCCEEDED"]


def test_run_nl_demo_cli_on_the_fake(tmp_path):
    spec = importlib.util.spec_from_file_location("run_nl_demo", repo_root() / "scripts" / "orchestrator" / "run_nl_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert mod.main(["--fake", "--cases", "play_001", "amb_009", "--out", str(tmp_path)]) == 0
    rows = [json.loads(x) for x in (tmp_path / "rows.jsonl").read_text().splitlines()]
    assert [(r["case_id"], r["status"]) for r in rows] == [("play_001", "SUCCEEDED"), ("amb_009", "NEEDS_CLARIFICATION")]
    assert rows[0]["plan"] == [f"play_motion({DANCE})"]
    step = tmp_path / "play_001_s0" / "step0_play_motion"
    assert (step / "sim_telemetry.npz").exists() and (step / "step_result.json").exists()
    assert "| play_001 | 0 | Dance |" in (tmp_path / "summary.md").read_text()
