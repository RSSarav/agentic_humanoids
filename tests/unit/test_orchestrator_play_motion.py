"""API-2 ``play_motion`` (issue 155) on the kinematic fake runtime: dispatch, success, fall, bad requests."""

from __future__ import annotations

import pytest

from agentic_humanoids.orchestrator.execute_skill import execute_skill, validate_request
from agentic_humanoids.orchestrator.fakes import KinematicRuntime, make_fake_runtime
from agentic_humanoids.schemas import SkillRequest
from agentic_humanoids.tracking.example_clips import clip_config, list_example_clips

pytestmark = pytest.mark.skipif(not clip_config()["clip_dir"].is_dir(), reason="SONIC submodule not cloned")


def _req(clip: str | None, seed: int = 0) -> SkillRequest:
    return SkillRequest(skill_id="play_motion", options={"clip": clip} if clip else {}, seed=seed)


@pytest.mark.parametrize("clip", list_example_clips())
def test_every_clip_plays_to_the_end_through_api2(clip: str) -> None:
    r = execute_skill(_req(clip), make_fake_runtime())
    assert r.status.value == "SUCCEEDED" and r.metrics["success"] is True and r.metrics["fell"] is False
    assert r.provenance.extra["clip"] == clip and r.provenance.extra["open_loop"] is True
    assert r.metrics["steps"] >= round(r.metrics["duration_s"] * 50)


def test_fall_is_aborted_with_robot_fell() -> None:
    rt = make_fake_runtime()
    rt.sim = KinematicRuntime(fall_after_s=2.0)
    r = execute_skill(_req("macarena_001__A545"), rt)
    assert r.status.value == "ABORTED" and r.error.code.value == "ROBOT_FELL"
    assert r.metrics["fell"] is True and r.metrics["success"] is False


@pytest.mark.parametrize(("clip", "reason"), [(None, "missing_clip"), ("moonwalk", "unknown_clip")])
def test_bad_requests_are_invalid_not_crashes(clip: str | None, reason: str) -> None:
    sid, err = validate_request(_req(clip))
    assert sid is None and err.code.value == "INVALID_REQUEST" and err.detail["reason"] == reason
    r = execute_skill(_req(clip), make_fake_runtime())
    assert r.status.value == "ERROR" and r.error.detail["reason"] == reason


def test_press_requests_are_unaffected() -> None:
    assert validate_request(SkillRequest(skill_id="press_button_stand", target={"position": [1, 0, 1]})) == ("press_button_stand", None)
