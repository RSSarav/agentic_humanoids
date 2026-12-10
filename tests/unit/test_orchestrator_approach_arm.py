"""Unit tests (CPU) for the approach-arm fix: walk-up approach segments keep the arms at a walking/standing pose
(``approach.arm_pose: walking``) and the reach starts at the measured arms (``execution.reach_arm_blend_s``).

The 86_n tests use the imported DreamControl walk clip (``runs/import_dc/Button_Press/86_n.npz``, git-ignored) and
skip when it is absent. 86_n stopped at frame 36 is the approach2 segment of the demo run 20261123T193008Z."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.orchestrator.approach import plan_approach, standoff_state
from agentic_humanoids.orchestrator.config import load_orchestrator_config
from agentic_humanoids.orchestrator.execute_skill import execute_skill
from agentic_humanoids.orchestrator.fakes import make_fake_runtime, synthetic_press_clip
from agentic_humanoids.orchestrator.motion_ops import (
    ARM_IDX, arm_raise_onset, blend_arms_from, phase_range, truncate_for_approach, wrist_rise,
)
from agentic_humanoids.adapter.fk import BODY_NAMES, fk_bodies
from agentic_humanoids.frames import Pose
from agentic_humanoids.schemas import CanonicalMotion, SkillRequest, load_npz

REPO = Path(__file__).resolve().parents[2]
CLIP_86 = REPO / "runs/import_dc/Button_Press/86_n.npz"
STOP_86 = 36  # stop frame the approach chose in the demo run (approach.json iteration 2)
needs_86 = pytest.mark.skipif(not CLIP_86.exists(), reason="imported DreamControl walk clip 86_n not present")


def _approach(mode: str) -> CanonicalMotion:
    return truncate_for_approach(load_npz(CLIP_86), STOP_86, 1.0, stand_blend_s=0.8, arm_pose=mode)


def _right_wrist_in_pelvis(m: CanonicalMotion, frame: int, q_arms=None) -> np.ndarray:
    q = np.array(m.q[frame], dtype=np.float64)
    if q_arms is not None:
        q[ARM_IDX] = q_arms
    pos, rot = fk_bodies(q, m.root_pos[frame], m.root_quat[frame])
    w = BODY_NAMES.index("right_wrist_yaw_link")
    return rot[0, 0].T @ (pos[0, w] - pos[0, 0])


@needs_86
def test_86n_arm_raise_onset_is_inside_the_labelled_approach_phase():
    m = load_npz(CLIP_86)
    on = arm_raise_onset(m)
    r = wrist_rise(m)[:, 1]
    assert on == 24                                  # rise starts at 24, exceeds 5 cm at 30 (peak 0.28 m at 41)
    assert on < STOP_86 < phase_range(m, "reach")[0]  # the "reach" label (79) is far after the stop: the label is not enough
    assert r[on] < 0.01 and r[30] > 0.05


@needs_86
def test_86n_walking_mode_holds_no_raised_arm():
    new, old = _approach("walking"), _approach("reach_freeze")
    assert new.num_frames == old.num_frames == STOP_86 + 1 + 20
    assert new.provenance["approach_prefix"]["arms_frozen_from"] == 24
    hold = slice(STOP_86 + 1, None)
    assert float(wrist_rise(new)[:, 1].max()) < 0.03     # only the walking arm swing (measured 0.016 m)
    assert float(wrist_rise(old)[hold, 1].min()) > 0.20   # pre-fix: right wrist held 0.21 m above its standing height
    np.testing.assert_allclose(new.q[hold][:, ARM_IDX], np.repeat(new.q[:1, ARM_IDX], 20, 0), atol=1e-6)  # standing arms
    np.testing.assert_array_equal(new.q[:, :15], old.q[:, :15])  # legs / waist / root untouched
    np.testing.assert_array_equal(new.root_pos, old.root_pos)


@needs_86
def test_86n_arm_trajectory_is_smooth_and_continuous_into_the_reach():
    m, new, old = load_npz(CLIP_86), _approach("walking"), _approach("reach_freeze")
    step = np.abs(np.diff(new.q[:, ARM_IDX], axis=0)).max()
    assert step < 0.05                                   # <= 1 rad/s at 20 fps (the clip's own walk swing: 0.039 rad/frame)
    # a DreamControl reach clip starts at the standing arm pose (= the walk clip's frame 0): wrist jump at the hand-over
    stand = np.asarray(m.q[0, ARM_IDX], dtype=np.float64)
    end_new, end_old = _right_wrist_in_pelvis(new, -1), _right_wrist_in_pelvis(old, -1)
    start = _right_wrist_in_pelvis(new, -1, stand)
    assert np.linalg.norm(end_new - start) < 1e-3
    assert np.linalg.norm(end_old - start) > 0.25 and end_old[2] - start[2] > 0.15  # pre-fix: arm ~0.19 m higher


def test_reach_freeze_is_the_pre_fix_behaviour():
    m = CanonicalMotion.standing(40).copy(contact_frame=30, phases=[])  # no "reach" label: freeze at the stop
    m.q[10:, 22] = np.linspace(0.0, -1.5, 30)        # arm rises from frame 10 on
    old = truncate_for_approach(m, 20, 0.5, arm_pose="reach_freeze")
    assert old.provenance["approach_prefix"]["arms_frozen_from"] == 20
    np.testing.assert_allclose(old.q[20:, 22], m.q[19, 22])  # frozen at the stop: raised arm held
    new = truncate_for_approach(m, 20, 0.5)
    assert new.provenance["approach_prefix"]["arms_frozen_from"] == 10 and float(new.q[-1, 22]) == 0.0
    with pytest.raises(ValueError):
        truncate_for_approach(m, 20, 0.5, arm_pose="raised")


def test_blend_arms_from_starts_at_the_measured_arms_and_keeps_the_reach():
    m = synthetic_press_clip()
    now = np.asarray(m.q[0, ARM_IDX], dtype=np.float64) + np.linspace(-0.3, 0.3, 14)
    b = blend_arms_from(m, now, 1.0)
    nb = b.provenance["arm_lead_in"]["frames"]
    assert nb == phase_range(m, "reach")[0] == 10       # capped at the reach start (1 s would be 20 frames)
    np.testing.assert_allclose(b.q[0, ARM_IDX], now, atol=1e-6)
    np.testing.assert_array_equal(b.q[nb:], m.q[nb:])   # reach, contact and retract unchanged
    np.testing.assert_array_equal(b.q[:, :15], m.q[:, :15])
    dev = np.abs(b.q[:nb, ARM_IDX] - m.q[:nb, ARM_IDX]).max(axis=1)
    assert np.all(np.diff(dev) <= 1e-7)                 # the offset only decays
    assert blend_arms_from(m, m.q[0, ARM_IDX], 1.0) is m  # nothing to blend
    assert blend_arms_from(m, now, 0.0) is m             # switched off


@pytest.mark.parametrize("blend_s, applied", [(1.0, True), (0.0, False)])
def test_execute_skill_reach_starts_at_measured_arms(blend_s, applied):
    from agentic_humanoids.orchestrator.fakes import StraightWalkBank

    bias = np.zeros(29)
    bias[15] = 0.2  # left shoulder pitch tracks 0.2 rad off during the walk (the right, pressing arm is untouched)
    # arm-only reach lead-in (the reach lead-in fix's whole-body default is tested in test_orchestrator_reach_leadin.py)
    rt = make_fake_runtime(load_orchestrator_config([f"execution.reach_arm_blend_s={blend_s}", "execution.reach_leadin=arms"]), q_bias=bias)
    rt.walk_bank = StraightWalkBank()
    req = SkillRequest(skill_id="press_button", target={"position": [1.4, -0.2, 1.0], "frame": "world", "approach_normal": [-1, 0, 0]},
                       seed=0)  # fmt: skip
    res = execute_skill(req, rt)
    info = res.provenance.extra["reach_arm_lead_in"]
    assert info["applied"] is applied and info["blend_s"] == blend_s
    if applied:
        assert info["max_offset_rad"] == pytest.approx(0.2, abs=1e-3)
    assert res.metrics["success"]


class _RecordingBank:
    """Walk bank double that records the arm keyword arguments plan_approach passes."""

    def __init__(self) -> None:
        self.arm: dict | None = None

    def best(self, displacement, w_yaw: float = 0.3, min_frac: float = 0.5):
        return "clip", 5, 0.0

    def motion(self, file: str, stop_frame: int, hold_s: float = 1.0, **arm):
        self.arm = arm
        m = CanonicalMotion.standing(10)
        m.root_pos[:, 0] = np.linspace(0.0, 1.0, 10)
        return m


@pytest.mark.parametrize("mode", ["walking", "reach_freeze"])
def test_plan_approach_forwards_the_arm_pose_switch(mode):
    cfg = load_orchestrator_config([f"approach.arm_pose={mode}"])
    bank = _RecordingBank()
    st = standoff_state(Pose([0, 0, 0.78]), [1.6, -0.2, 1.0], 0.0, cfg)
    m, info = plan_approach(bank, st, cfg)
    assert info["walk"] and bank.arm == {"arm_pose": mode, "arm_rise_m": 0.05, "arm_blend_s": 0.5, "stand_tilt": False}


def test_default_config_is_the_fix():
    cfg = load_orchestrator_config()
    assert cfg.approach.arm_pose == "walking" and cfg.execution.reach_arm_blend_s == 1.0
    legacy = load_orchestrator_config(["approach.arm_pose=reach_freeze", "execution.reach_arm_blend_s=0"])
    assert legacy.approach.arm_pose == "reach_freeze" and legacy.execution.reach_arm_blend_s == 0.0



def test_walk_bank_rebuilds_an_empty_cached_index_when_clips_exist(tmp_path, monkeypatch):
    """A cached version-2 index with no clips (written before the bank was linked in) is rebuilt, not trusted."""
    import json

    from agentic_humanoids.orchestrator.approach import WalkBank

    bank_dir, cache = tmp_path / "bank", tmp_path / "walk_index.json"
    bank_dir.mkdir()
    (bank_dir / "0_n.npz").write_bytes(b"")
    cache.write_text(json.dumps({"version": 2, "clips": []}))
    built = {"version": 2, "clips": [{"file": "0_n.npz", "disp": [[0.1, 0.0, 0.0, 20, 1]]}]}
    monkeypatch.setattr(WalkBank, "_build", lambda self: built)
    assert WalkBank(bank_dir, cache=cache).clips == built["clips"]
    assert json.loads(cache.read_text()) == built  # the cache is rewritten
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    cache.write_text(json.dumps({"version": 2, "clips": []}))
    assert WalkBank(empty_dir, cache=cache).clips == []  # nothing on disk: the empty index stands
