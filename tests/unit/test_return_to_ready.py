"""return_to_ready (orchestrator.executors.ready) on the kinematic pick fake: with ``pose: reference_start`` the ready
arms are frame 0 of the last PICK reference, not of whatever motion ran last (a return_to_ready while holding, a
shift_stance or a rotate_wrist also set ``PickRuntime.last_reference``)."""

from __future__ import annotations

import numpy as np

from agentic_humanoids.orchestrator.executors.ready import ARM_SLICES, execute_return_to_ready
from agentic_humanoids.schemas import CanonicalMotion, SkillRequest


def _rt():
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    from agentic_humanoids.orchestrator.pick.scenes import sort_scene

    pcfg = load_pick_config()
    sim = KinematicPickRuntime(pcfg, sort_scene(pcfg, 0))
    sim.reset(0, tuple(pcfg.sort.stance_xy_yaw))
    return PickRuntime.from_config(sim, pcfg=pcfg, walk=False)


def _ready(rt):
    return execute_return_to_ready(SkillRequest(skill_id="return_to_ready"), rt)


def test_ready_after_a_held_ready_returns_to_the_pick_clip_arms(monkeypatch):
    rt = _rt()
    sim = rt.sim
    pick = CanonicalMotion.standing(10)  # stand-in for the executed pick reference: standing arms (zeros)
    rt.last_reference = rt.last_pick_reference = pick
    sim.side = "right"
    sim.q[ARM_SLICES["right"]] = 0.6  # holding arm stretched toward a bucket
    sim.q[ARM_SLICES["left"]] = -0.4
    monkeypatch.setattr(sim, "attached", lambda: "cube_red")
    r1 = _ready(rt)
    assert r1.status.value == "SUCCEEDED" and r1.provenance.extra["kept_arms"] == ["right"]
    assert np.allclose(sim.q[ARM_SLICES["right"]], 0.6) and np.allclose(sim.q[ARM_SLICES["left"]], 0.0, atol=1e-6)
    assert rt.last_reference is not pick  # the place after it starts from the commanded ready pose
    monkeypatch.setattr(sim, "attached", lambda: None)  # released (a place that never touches last_reference)
    r2 = _ready(rt)
    assert r2.status.value == "SUCCEEDED" and r2.provenance.extra["ready_pose"] == "reference_start"
    # both arms back at the pick clip's standing arms, not at the arms measured before the first ready
    assert np.allclose(sim.q[ARM_SLICES["right"]], 0.0, atol=1e-6) and np.allclose(sim.q[ARM_SLICES["left"]], 0.0, atol=1e-6)


def test_ready_ignores_a_non_pick_last_reference():
    rt = _rt()
    sim = rt.sim
    rt.last_pick_reference = CanonicalMotion.standing(10)
    other = CanonicalMotion.standing(10)
    other.q[:, ARM_SLICES["right"]] = 0.3  # e.g. a rotate_wrist / shift_stance reference whose frame 0 is not ready
    rt.last_reference = other
    sim.q[ARM_SLICES["right"]] = 0.5
    r = _ready(rt)
    assert r.status.value == "SUCCEEDED" and np.allclose(sim.q[ARM_SLICES["right"]], 0.0, atol=1e-6)


def test_ready_without_a_pick_uses_the_standing_zeros():
    rt = _rt()
    other = CanonicalMotion.standing(10)
    other.q[:, ARM_SLICES["left"]] = 0.3
    rt.last_reference = other
    rt.sim.q[ARM_SLICES["left"]] = 0.5
    r = _ready(rt)
    assert r.provenance.extra["ready_pose"] == "standing (no pick reference)"
    assert np.allclose(rt.sim.q[ARM_SLICES["left"]], 0.0, atol=1e-6)


def test_tool_description_matches_keep_held_arm():
    """The description the model sees must not promise to move a holding arm while ``ready.keep_held_arm`` keeps it."""
    from pathlib import Path

    import yaml

    from agentic_humanoids.orchestrator.executors import load_executors_config

    cat = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs" / "skills.yaml").read_text())
    desc = cat["skills"]["return_to_ready"]["agent"]["description"]
    if load_executors_config().ready.keep_held_arm:
        assert "both arms" not in desc.lower() and "fresh arm pose" not in desc
        assert "holds an object stays where it is" in desc
