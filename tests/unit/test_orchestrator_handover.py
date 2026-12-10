"""Hand-over from any pose SONIC holds to a generated reach (execution.reach_leadin_gap_speed_rad_s): a pose far from
the clip's first frame gets the speed-capped whole-body pre-pose; SONIC's usual standing offsets do not. CPU only."""
import numpy as np
import pytest

from agentic_humanoids.adapter.config import load_adapter_config
from agentic_humanoids.orchestrator.config import load_orchestrator_config
from agentic_humanoids.orchestrator.execute_skill import execute_skill
from agentic_humanoids.orchestrator.fakes import make_fake_runtime, synthetic_press_clip
from agentic_humanoids.orchestrator.motion_ops import handover_gap
from agentic_humanoids.schemas import CanonicalMotion, SkillRequest

RB = {"pos": [0.0, 0.0, 0.0], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]}

#: joint offsets (MuJoCo order) from the standing pose: what SONIC may be holding when the reach is asked for
POSES = {
    "right_arm_raised": {22: -2.2, 25: -0.8},
    "both_arms_out": {16: 1.3, 23: -1.3, 18: 0.9, 25: 0.9},
    "crouched": {0: -0.6, 3: 1.2, 4: -0.6, 6: -0.6, 9: 1.2, 10: -0.6},
    "torso_twisted": {12: 0.9, 14: 0.3, 22: -0.9},
}


def _req():
    return SkillRequest(skill_id="press_button_stand", seed=0,
                        target={"position": [0.47, -0.17, 0.97], "frame": "robot_base", "frame_pose_world": RB})


def _hold_pose(rt, offsets):
    """Make the fake SONIC hold a pose: one executed segment whose reference is standing + ``offsets``."""
    m = CanonicalMotion.standing(20)
    q = np.array(m.q, dtype=np.float32)
    for j, v in offsets.items():
        q[:, j] += v
    rt.sim.execute(m.copy(q=q), name="held_pose", lead_in_s=0.0)
    return np.array(q[-1], dtype=np.float64)


def test_usual_standing_offsets_keep_the_short_lead_in():
    rt = make_fake_runtime()
    _hold_pose(rt, {3: 0.2, 9: 0.2})                                 # SONIC's standing knee offset
    res = execute_skill(_req(), rt)
    ex = res.provenance.extra
    assert res.status.value == "SUCCEEDED", res.error
    assert ex["reach_leadin_gap"]["needed"] is False and "reach_body_leadin" not in ex


@pytest.mark.parametrize("name", sorted(POSES))
def test_far_pose_gets_the_speed_capped_whole_body_hand_over(name):
    rt = make_fake_runtime()
    held = _hold_pose(rt, POSES[name])
    res = execute_skill(_req(), rt)
    ex = res.provenance.extra
    assert res.status.value == "SUCCEEDED", res.error
    assert ex["reach_leadin_gap"]["needed"] and ex["reach_leadin"].startswith("whole_body (pose far")
    pre = ex["reach_body_leadin"]["prepose"]
    cap = load_adapter_config().blend.max_joint_speed_rad_s
    gap = float(np.abs(held - synthetic_press_clip().q[0]).max())
    assert pre["max_joint_offset_rad"] == pytest.approx(gap, abs=1e-3)
    assert pre["blend_s"] >= 1.875 * gap / cap - 0.11                # stretched to the speed cap (20 Hz frames)
    arr = rt.sim.recorder.arrays()
    q, seg = np.asarray(arr["q"], dtype=np.float64), np.asarray(arr["segment"])
    rows = np.where(seg == seg[np.argmax(np.abs(q - held).max(axis=1) > 1e-6)])[0]   # the hand-over segment
    step = cap / 20.0 * 1.05                                         # one 20 Hz reference frame at the speed cap
    assert np.allclose(q[rows[0] - 1], held, atol=1e-6)              # it starts from the pose SONIC held
    assert np.abs(np.diff(q[rows[0] - 1:rows[-1] + 2], axis=0)).max() <= step   # incl. both junctions: no jump
    assert res.metrics["fell"] is False


def test_gap_switch_off_restores_the_previous_behaviour():
    rt = make_fake_runtime(load_orchestrator_config(["execution.reach_leadin_gap_speed_rad_s=0"]))
    _hold_pose(rt, POSES["right_arm_raised"])
    ex = execute_skill(_req(), rt).provenance.extra
    assert ex["reach_leadin_gap"]["needed"] is False and "reach_body_leadin" not in ex


def test_handover_gap_names_the_limiting_joint():
    m = synthetic_press_clip()
    now = np.array(m.q[0], dtype=np.float64)
    now[9] += 0.8                                                    # knee: closed by the 0.5 s tracker lead-in
    now[22] += 0.9                                                   # arm: closed by the 1.0 s arm blend
    g = handover_gap(m, now, 1.0, 0.5, 2.0)
    assert g["joint"] == 9 and g["peak_speed_rad_s"] == pytest.approx(3.0) and g["needed"]
