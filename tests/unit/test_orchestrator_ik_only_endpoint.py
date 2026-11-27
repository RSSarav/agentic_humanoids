"""Ticket 147 (E3 arm G, IK-only reach): endpoint accuracy and fail-closed behaviour over seeded random targets.

Targets are sampled in the pelvis frame and classified with issue 037 (`is_reachable`, right arm): "inside" = reachable
with >= 3 cm margin, "outside" = >= 10 cm beyond the reachable set (the boundary band is excluded on purpose: 037 tracks
the rubber-hand origin, the IK-only press puts the front contact patch ~0.21 m further out on the target).

Measured when this test was written (seed 147): 16/20 inside targets solved, endpoint error <= 0.12 mm; the 4 others
(three within 0.1 m of the pelvis in x, one missed by 9 mm) were refused with TARGET_UNREACHABLE; 10/10 outside refused.
The property tested: every target is either reached within 1 mm or refused -- never executed with a larger error."""
import numpy as np
import pytest

from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
from agentic_humanoids.motiongen.ik.workspace import is_reachable
from agentic_humanoids.orchestrator.config import load_orchestrator_config
from agentic_humanoids.orchestrator.ik_reach import IkReachSource, _patch_tip, ik_reach_motion

STAND_Z = 0.778


def _targets(seed=147, n_in=20, n_out=10):
    rng = np.random.default_rng(seed)
    ins, outs = [], []
    for _ in range(20000):
        p = np.array([rng.uniform(0.0, 0.8), rng.uniform(-0.6, 0.0), rng.uniform(-0.6, 0.7)])
        r = is_reachable(p, "pelvis", "right", 0.0)
        if r.reachable and r.margin_m >= 0.03 and len(ins) < n_in:
            ins.append(p)
        elif not r.reachable and r.margin_m <= -0.10 and len(outs) < n_out:
            outs.append(p)
        if len(ins) == n_in and len(outs) == n_out:
            break
    return ins, outs


@pytest.mark.slow
def test_ik_only_reach_is_accurate_or_refuses():
    cfg = load_orchestrator_config()
    ins, outs = _targets()
    assert len(ins) == 20 and len(outs) == 10
    src = IkReachSource(cfg)
    solved = 0
    for p in ins:
        m, info = ik_reach_motion(p, "right", np.zeros(29), STAND_Z, cfg.ik_reach)
        if m is None:  # refused: the API-2 source must report it as TARGET_UNREACHABLE, not execute anything
            t_pre = p + cfg.press.standoff_m * np.array([1.0, 0.0, 0.0])
            assert src.candidates(t_pre, "right", 1, press_dir=[1, 0, 0]) == []
            assert src.last_error.code.value == "TARGET_UNREACHABLE"
            continue
        q = np.asarray(m.q, dtype=np.float64)
        c = m.contact_frame
        tip = _patch_tip(q[c], "right", np.array([1.0, 0.0, 0.0]))
        err = np.linalg.norm(ArmChain("right", tuple(tip)).tip_pos(q[c : c + 1])[0] - p)
        assert err <= 1e-3, (p, err)
        solved += 1
    assert solved >= 1
    for p in outs:
        assert src.candidates(p, "right", 1, press_dir=[1, 0, 0]) == []
        assert src.last_error.code.value == "TARGET_UNREACHABLE"
