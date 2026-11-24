"""API-1 in-process call (047.1 as wrapped by the service layer) with the CPU fake engine: stage boundaries, the motion
contract, timings / provenance, determinism, frames, cancellation hooks.

The generation post-processing is WS-motiongen's real library code (``motiongen.api``); only diffusion + retarget are
replaced. CPU only, any env.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from agentic_humanoids.adapter.fk import effector_pos
from agentic_humanoids.motiongen.service.api import generate_motion, load_models
from agentic_humanoids.motiongen.service.errors import CancelToken
from agentic_humanoids.motiongen.service.fake import FakeBackend
from agentic_humanoids.schemas import load_npz
from agentic_humanoids.schemas.api import JobState
from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES

STAND = [0.3, -0.2, 0.8]
APPROACH = [1.6, 0.0, 1.0]  # walk-up target inside the 037 approach set (the fake engine does not walk; fine here)
RB0 = {"pos": [0.0, 0.0, 0.0]}


def _req(**kw):
    base = {"request_id": "t1", "skill_id": "press_button_stand", "seed": 0, "num_candidates": 3,
            "target": {"position": STAND, "frame": "robot_base", "frame_pose_world": RB0}}
    base.update(kw)
    return base


@pytest.fixture(scope="module")
def models():
    return load_models("fake")


def _motion(res):
    from agentic_humanoids.motiongen.service.config import repo_path

    return load_npz(repo_path(res.motion_path))


def test_stage_boundaries_in_order(models, tmp_path):
    res = generate_motion(_req(), models=models, out_dir=tmp_path)
    assert res.state is JobState.SUCCEEDED
    st = res.provenance.extra["service"]["stages"]
    # stand variant: batched refine -> one "refine:start" boundary (as ButtonEngine.run(stage_hook=...) reports it)
    assert st == ["start", "generate:start", "sample:start", "sample:end", "retarget:start", "refine:start",
                  "generate:end", "finish"]  # fmt: skip


def test_stage_boundaries_approach_per_candidate(models, tmp_path):
    res = generate_motion(_req(skill_id="press_button", target={"position": APPROACH, "frame": "robot_base",
                                                                "frame_pose_world": RB0}), models=models, out_dir=tmp_path)  # fmt: skip
    st = res.provenance.extra["service"]["stages"]
    assert st[:7] == ["start", "generate:start", "sample:start", "sample:end", "retarget:start", "refine:0", "refine:1"]
    assert st[7:] == ["refine:2", "generate:end", "finish"]


def test_engine_without_stage_hook_has_coarse_boundaries(tmp_path):
    lm = load_models("fake", backend_obj=FakeBackend(stage_hook=False))
    assert lm.backend.info()["stage_hook_supported"] is False
    res = generate_motion(_req(), models=lm, out_dir=tmp_path)
    assert res.provenance.extra["service"]["stages"] == ["start", "generate:start", "sample:start", "sample:end",
                                                         "generate:end", "finish"]  # fmt: skip


class _StopAt(CancelToken):
    """Token that requests a stop (cancel or timeout) when the job reaches ``stage``."""

    def __init__(self, stage, reason="cancelled"):
        super().__init__(timeout_s=60)
        self.stage, self.why, self.seen = stage, reason, []

    def check(self, stage):
        self.seen.append(stage)
        if stage == self.stage:
            self.cancel(self.why)
        super().check(stage)


@pytest.mark.parametrize("skill, target, stage", [
    ("press_button_stand", STAND, "retarget:start"),
    ("press_button_stand", STAND, "refine:start"),
    ("press_button", APPROACH, "refine:1"),
])  # fmt: skip
@pytest.mark.parametrize("reason, state", [("cancelled", JobState.CANCELLED), ("timeout", JobState.TIMED_OUT)])
def test_stop_inside_engine_via_stage_hook(models, tmp_path, skill, target, stage, reason, state):
    tok = _StopAt(stage, reason)
    req = _req(request_id=f"stop-{stage.replace(':', '_')}-{reason}", skill_id=skill,
               target={"position": target, "frame": "robot_base", "frame_pose_world": RB0})  # fmt: skip
    res = generate_motion(req, models=models, out_dir=tmp_path, cancel=tok)
    assert res.state is state and tok.seen[-1] == stage  # stopped AT the boundary, nothing after it ran
    assert res.provenance.extra["service"]["stages"][-1] == stage
    assert not (tmp_path / req["request_id"] / "motion.npz").exists()
    if state is JobState.TIMED_OUT:
        assert res.error.code.value == "TIMEOUT" and res.error.detail["substage"] == stage


def test_success_motion_contract(models, tmp_path):
    res = generate_motion(_req(), models=models, out_dir=tmp_path)
    assert res.error is None and res.selected_index is not None and len(res.candidates) == 3
    assert res.motion_path.endswith("t1/motion.npz") and (tmp_path / "t1" / "result.json").exists()
    m = _motion(res)
    assert tuple(m.joint_names) == tuple(G1_JOINT_NAMES) and m.q.shape[1] == 29 and m.fps == 20.0
    assert np.allclose(np.linalg.norm(m.root_quat, axis=1), 1.0, atol=1e-5)
    assert np.all(m.q[:, 13] == 0) and np.all(m.q[:, 14] == 0)  # 27 -> 29 waist roll / pitch = 0
    assert m.validation.get("passed") is True
    c = m.contact_frame
    ee = effector_pos(m.q[c:c + 1].astype(float), m.root_pos[c:c + 1], m.root_quat[c:c + 1], m.end_effector)[0]
    assert np.allclose(m.target["world"], STAND)
    # IK post-pass is on by default in the library for the stand skill: the contact point is on the target
    assert np.linalg.norm(ee - STAND) < 0.01
    sel = next(ci for ci in res.candidates if ci.index == res.selected_index)
    assert sel.valid and sel.ee_error_mm < 10.0


def test_timings_and_provenance(models, tmp_path):
    res = generate_motion(_req(), models=models, out_dir=tmp_path, job_id="abcdefabcdef", queue_s=0.25)
    assert res.job_id == "abcdefabcdef" and res.timings.queue_s == 0.25
    assert res.timings.total_s is not None and res.timings.generation_s is not None
    p = res.provenance
    assert p.skill_id == "press_button_stand" and p.seed == 0 and p.prompt and p.config_hash
    svc = p.extra["service"]
    assert svc["backend"] == "fake" and svc["wall_s"] > 0
    assert p.extra["source"] == "live" and "stage_timings" in p.extra and "reachability" in p.extra


def test_same_seed_byte_identical_joints(models, tmp_path):
    a = generate_motion(_req(request_id="a"), models=models, out_dir=tmp_path)
    b = generate_motion(_req(request_id="b"), models=models, out_dir=tmp_path)
    c = generate_motion(_req(request_id="c", seed=1), models=models, out_dir=tmp_path)
    assert _motion(a).q.tobytes() == _motion(b).q.tobytes()
    assert _motion(a).q.tobytes() != _motion(c).q.tobytes()


def test_world_anchoring_from_frame_pose_world(models, tmp_path):
    pose = {"pos": [2.0, 1.0, 0.0], "quat_wxyz": [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]}  # yaw 90 deg
    res = generate_motion(_req(target={"position": STAND, "frame": "robot_base", "frame_pose_world": pose}),
                          models=models, out_dir=tmp_path)  # fmt: skip
    m = _motion(res)
    assert np.allclose(m.root_pos[0, :2], [2.0, 1.0], atol=1e-4)
    assert np.allclose(m.target["world"][:2], [2.2, 1.3], atol=1e-6)  # 0.3 ahead / 0.2 right of a +y-facing robot


def test_left_arm_for_positive_y(models, tmp_path):
    res = generate_motion(_req(target={"position": [0.3, 0.2, 0.8], "frame": "robot_base", "frame_pose_world": RB0}),
                          models=models, out_dir=tmp_path)  # fmt: skip
    assert res.state is JobState.SUCCEEDED and res.provenance.extra["arm"] == "left"
    assert _motion(res).end_effector.startswith("left")


def test_pelvis_and_world_frames(models, tmp_path):
    p = generate_motion(_req(target={"position": [0.3, -0.2, 0.0], "frame": "pelvis", "frame_pose_world": {"pos": [0, 0, 0.8]}}),
                        models=models, out_dir=tmp_path / "p")  # fmt: skip
    assert p.provenance.extra["target_robot_base"] == pytest.approx(STAND)
    w = generate_motion(_req(target={"position": [1.3, -0.2, 0.8]}, options={"robot_base_pose_world": {"pos": [1, 0, 0]}}),
                        models=models, out_dir=tmp_path / "w")  # fmt: skip
    assert w.provenance.extra["target_robot_base"] == pytest.approx(STAND)


def test_slow_down_factor(models, tmp_path):
    a = generate_motion(_req(request_id="s1"), models=models, out_dir=tmp_path)
    b = generate_motion(_req(request_id="s2", slow_down_factor=2.0), models=models, out_dir=tmp_path)
    assert _motion(b).num_frames > 1.8 * _motion(a).num_frames


def test_cancel_between_stages(models, tmp_path):
    tok = CancelToken(timeout_s=60)
    seen = []

    class Cancelling(CancelToken):
        def check(self, stage):
            seen.append(stage)
            if stage == "sample:end":
                tok.cancel()
            tok.check(stage)

    res = generate_motion(_req(), models=models, out_dir=tmp_path, cancel=Cancelling())
    assert res.state is JobState.CANCELLED and seen[-1] == "sample:end"
    assert not (tmp_path / "t1" / "motion.npz").exists()  # nothing after the boundary ran


def test_timeout_reports_stage_and_budget(models, tmp_path):
    t0 = time.monotonic()
    res = generate_motion(_req(timeout_s=0.4, options={"fake": {"sleep_s": 0.25}}), models=models, out_dir=tmp_path)
    assert res.state is JobState.TIMED_OUT and res.error.code.value == "TIMEOUT"
    assert res.error.detail["timeout_s"] == pytest.approx(0.4, abs=0.05) and res.error.detail["substage"]
    assert time.monotonic() - t0 < 0.4 + 0.25 + 0.5
