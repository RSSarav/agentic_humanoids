"""API-1 errors (issue 048): every API-1 ErrorCode is produced by a test, nothing raises across the boundary.

CPU only, any env (fake backend). Run: ``OPENBLAS_NUM_THREADS=1 <env>/bin/python -m pytest tests/unit/test_motiongen_api_validation.py``.
"""

from __future__ import annotations

import json
import random
import time

import pytest

from agentic_humanoids.common.errors import ErrorCode, ErrorInfo
from agentic_humanoids.motiongen.service.api import generate_motion, load_models
from agentic_humanoids.motiongen.service.client import MotionGenClient
from agentic_humanoids.motiongen.service.errors import API1_CODES, CancelToken, StageAbort, stage_error
from agentic_humanoids.motiongen.service.validation import check_request, parse_request
from agentic_humanoids.schemas.api import JobState, MotionRequest

STAND = [0.3, -0.2, 0.8]


def _req(**kw):
    base = {"skill_id": "press_button_stand", "seed": 0, "num_candidates": 2,
            "target": {"position": STAND, "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}}
    base.update(kw)
    return base


@pytest.fixture(scope="module")
def models():
    return load_models("fake")


@pytest.fixture()
def gen(models, tmp_path):
    def _g(req, **kw):
        return generate_motion(req, models=models, out_dir=tmp_path / "out", **kw)

    return _g


# ------------------------------------------------------------------ INVALID_REQUEST
@pytest.mark.parametrize("bad, loc", [
    ({"num_candidates": 33}, "num_candidates"),
    ({"num_candidates": 0}, "num_candidates"),
    ({"slow_down_factor": 0.5}, "slow_down_factor"),
    ({"slow_down_factor": 3.5}, "slow_down_factor"),
    ({"seed": -1}, "seed"),
    ({"request_id": "../../etc"}, "request_id"),
    ({"target": {"position": [1, 0, 1], "frame": "robot_base"}}, "target"),
    ({"target": {"position": [1, 0, 1], "frame": "mars"}}, "target.frame"),
    ({"target": {"position": [1, 0]}}, "target.position"),
    ({"options": {"robot_base_pose_world": {"pos": [0, 0]}}}, "options.robot_base_pose_world.pos"),
    ({"options": {"pelvis_pose_world": {"pos": [0, 0, 1], "quat_wxyz": [2, 0, 0, 0]}}}, "options.pelvis_pose_world.quat_wxyz"),
    ({"options": {"mode": "fastest"}}, "options.mode"),
    ({"options": {"save_candidates": 1}}, "options.save_candidates"),
    ({"options": {"fake": "yes"}}, "options.fake"),
    ({"options": {"typo_option": 1}}, "options"),
    ({"options": {"sampling": {"respacing": "ddim7"}}}, None),
    ({"options": {"sampling": {"seed": 3}}}, "options.sampling"),
    ({"options": {"ik_postpass": "yes"}}, "options.ik_postpass"),
    ({"end_effector": "left_foot"}, "end_effector"),
    ({"unknown_field": 1}, "unknown_field"),
])  # fmt: skip
def test_invalid_request_has_field_path(gen, bad, loc):
    res = gen(_req(**bad))
    assert res.state is JobState.FAILED and res.error.code is ErrorCode.INVALID_REQUEST
    assert res.error.retryable is False
    if loc is not None:
        assert res.error.detail["errors"][0]["loc"] == loc


@pytest.mark.parametrize("frame", ["world", "camera"])
def test_world_or_camera_target_needs_robot_pose(gen, frame):
    res = gen(_req(target={"position": [1, 0, 1], "frame": frame, "frame_pose_world": {"pos": [0, 0, 1]}}))
    assert res.error.code is ErrorCode.INVALID_REQUEST and res.error.detail["reason"] == "missing_robot_pose"


def test_out_dir_refused_from_remote_callers(models):
    res = generate_motion(_req(options={"out_dir": "/etc"}), models=models, remote=True)
    assert res.error.code is ErrorCode.INVALID_REQUEST and res.error.detail["errors"][0]["loc"] == "options.out_dir"


def test_non_generatable_skill_is_invalid_request(gen):
    res = gen(_req(skill_id="kick_ball"))
    assert res.error.code is ErrorCode.INVALID_REQUEST
    assert res.error.detail["reason"] == "skill_not_generatable"


@pytest.mark.parametrize("payload", [b"", b"{", b"null", b"[]", b'"x"', b"\xff\xfe", b'{"skill_id": 5}', "{}" * 3])
def test_malformed_json_is_invalid_request(payload):
    info = parse_request(payload)
    assert isinstance(info, ErrorInfo) and info.code is ErrorCode.INVALID_REQUEST


def test_random_malformed_payloads_never_raise():
    rng = random.Random(0)
    good = json.dumps(_req()).encode()
    for _ in range(400):
        kind = rng.randrange(4)
        if kind == 0:
            p = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 60)))
        elif kind == 1:
            p = good[: rng.randrange(len(good))]
        elif kind == 2:
            d = _req()
            key = rng.choice(list(d))
            d[key] = rng.choice([None, -1, 1e309, "x" * 100, [], {}, [1, 2], {"a": 1}, True])
            p = json.dumps(d).encode()
        else:
            p = json.dumps(rng.choice([1, "s", [_req()], {"target": None}])).encode()
        out = parse_request(p)
        if not isinstance(out, ErrorInfo):
            out = check_request(out, backend="fake")
        assert out is None or isinstance(out, ErrorInfo)


# ------------------------------------------------------------------ UNKNOWN_SKILL / TARGET_UNREACHABLE
def test_unknown_skill(gen):
    res = gen(_req(skill_id="fly_to_the_moon"))
    assert res.error.code is ErrorCode.UNKNOWN_SKILL and "known" in res.error.detail


def test_alias_resolves(gen):
    assert gen(_req(skill_id="press button standing")).state is JobState.SUCCEEDED


@pytest.mark.parametrize("skill, xyz, reason", [
    ("press_button", [3.0, 0.0, 1.2], "out_of_reach"),
    ("press_button", [1.6, 0.0, 1.7], "out_of_reach"),
    ("press_button_stand", [0.4, -0.15, 1.6], "out_of_reach"),
    ("press_button_stand", [1.2, -0.15, 1.1], "out_of_reach"),
    ("press_button_stand", [0.4, 0.15, 1.6], "out_of_reach"),  # y > 0: left arm (mirrored)
])  # fmt: skip
def test_target_unreachable_fast(gen, skill, xyz, reason):
    tgt = {"position": xyz, "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}
    gen(_req(skill_id=skill, target=tgt))  # warm the 037 map cache
    t0 = time.monotonic()
    res = gen(_req(skill_id=skill, target=tgt))
    assert time.monotonic() - t0 < 1.0
    assert res.error.code is ErrorCode.TARGET_UNREACHABLE and res.error.detail["reason"] == reason
    assert res.candidates == []  # no sampling happened


# ------------------------------------------------------------------ GENERATION_FAILED / NO_FEASIBLE_CANDIDATE
@pytest.mark.parametrize("stage", ["sample", "retarget", "refine"])
@pytest.mark.parametrize("exc", ["RuntimeError", "MemoryError", "KeyError", "ValueError"])
def test_generator_exception_is_generation_failed(gen, stage, exc):
    res = gen(_req(options={"fake": {"fail_stage": stage, "raise": exc}}))
    assert res.state is JobState.FAILED and res.error.code is ErrorCode.GENERATION_FAILED, res.error
    assert res.error.detail["substage"].startswith(stage) and "injected failure" in res.error.message
    assert res.error.retryable is True


def test_empty_generator_output_is_generation_failed(gen):
    assert gen(_req(options={"fake": {"empty": True}})).error.code is ErrorCode.GENERATION_FAILED


def test_all_rejected_is_no_feasible_candidate_with_reasons(gen):
    res = gen(_req(num_candidates=3, options={"fake": {"reject_all": True}}))
    assert res.error.code is ErrorCode.NO_FEASIBLE_CANDIDATE and res.error.retryable is True
    reasons = res.error.detail["reasons"]
    assert sorted(reasons) == ["0", "1", "2"] and all("fake_reject_all" in v for v in reasons.values())
    assert len(res.candidates) == 3 and not any(c.valid for c in res.candidates)


def test_corrupt_candidates_are_rejected_not_raised(gen):
    res = gen(_req(options={"fake": {"bad_shape": True}}))
    assert res.error.code is ErrorCode.NO_FEASIBLE_CANDIDATE
    assert all(r.startswith("import_failed") for v in res.error.detail["reasons"].values() for r in v)


# ------------------------------------------------------------------ TIMEOUT / CANCELLED
def test_deadline_fires_within_one_stage(gen):
    sleep = 0.3
    t0 = time.monotonic()
    res = gen(_req(timeout_s=0.5, options={"fake": {"sleep_s": sleep}}))
    took = time.monotonic() - t0
    assert res.state is JobState.TIMED_OUT and res.error.code is ErrorCode.TIMEOUT
    assert took < 0.5 + sleep + 0.5  # deadline + one stage boundary (+ slack for a loaded host)
    assert res.error.retryable is True and res.error.detail["substage"]


def test_cancelled_token_gives_cancelled(gen):
    tok = CancelToken(timeout_s=60)
    tok.cancel()
    res = gen(_req(), cancel=tok)
    assert res.state is JobState.CANCELLED and res.error is None


def test_stage_abort_escapes_except_exception():
    tok = CancelToken(deadline_s=0.0)
    try:
        try:
            tok.check("refine:0")
        except Exception:  # noqa: BLE001 - what the upstream refine loop does
            pytest.fail("StageAbort was swallowed by 'except Exception'")
    except StageAbort as ab:
        assert ab.state is JobState.TIMED_OUT


# ------------------------------------------------------------------ INTERNAL / SERVICE_UNAVAILABLE
class _BrokenBackend:
    kind = "fake"

    def load(self, warmup=False):
        return {}

    def generate(self, req, hook):
        return None  # not a MotionResult: a bug in the backend, not a generation failure

    def info(self):
        return {}


def test_internal_catch_all(tmp_path):
    res = generate_motion(_req(), models=load_models(backend_obj=_BrokenBackend()), out_dir=tmp_path)
    assert res.state is JobState.FAILED and res.error.code is ErrorCode.INTERNAL


def test_service_unavailable_within_connect_timeout():
    c = MotionGenClient("http://127.0.0.1:9", connect_timeout_s=1.0)
    t0 = time.monotonic()
    res = c.generate_motion(_req())
    assert time.monotonic() - t0 < 1.5
    assert res.error.code is ErrorCode.SERVICE_UNAVAILABLE and res.error.retryable is True


def test_every_api1_code_has_a_test():
    produced = {"INVALID_REQUEST", "UNKNOWN_SKILL", "TARGET_UNREACHABLE", "GENERATION_FAILED", "NO_FEASIBLE_CANDIDATE",
                "TIMEOUT", "SERVICE_UNAVAILABLE", "INTERNAL"}  # fmt: skip
    assert {c.value for c in API1_CODES} == produced


def test_retryable_only_for_transient_codes():
    rt = {c: stage_error(RuntimeError("x"), "sample").retryable for c in [ErrorCode.GENERATION_FAILED]}
    assert rt[ErrorCode.GENERATION_FAILED] is True
    assert stage_error(KeyError("x"), "save").retryable is False


def test_check_request_never_raises_on_odd_models():
    req = MotionRequest(skill_id="press_button", target={"position": [1.5, 0, 1.1]}, options={"sampling": {"cfg_scale": 99}})
    assert check_request(req).code is ErrorCode.INVALID_REQUEST
