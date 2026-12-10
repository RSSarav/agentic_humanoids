"""shift_stance on the kinematic pick fake: pure turns count as steps, and a refused step tells the agent why and which
steps the walk bank can serve (error.detail, scalars only: the agent's tool result drops non-scalar detail values).

The forward-only bank below is a stand-in for the DreamControl walk-up bank (``runs/import_dc/Button_Press``): walks go
forward with a slight left drift, so a pure 0.15 m sideways step has no prefix within ``max_match_cost_m`` (measured on
the real bank: best cost 0.118 m > 0.10 m, ``scripts/orchestrator/stance_step_coverage.py``).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from agentic_humanoids.orchestrator.approach import WalkBank
from agentic_humanoids.orchestrator.config import load_orchestrator_config
from agentic_humanoids.orchestrator.fakes import StraightWalkBank
from agentic_humanoids.orchestrator.pick.config import load_pick_config
from agentic_humanoids.orchestrator.pick.shift_stance import execute_shift_stance
from agentic_humanoids.orchestrator.pick.stance import corrective_step, directions_summary, step_directions
from agentic_humanoids.schemas import SkillRequest


def forward_only_bank() -> WalkBank:
    """A walk index without clip files (only ``best`` is used on the refusal paths): one forward walk, 2 cm per frame,
    drifting left 0.2 m per m."""
    b = WalkBank.__new__(WalkBank)
    b.dir, b.cache = None, None
    b.clips = [{"file": "fwd.npz", "disp": [[0.02 * i, 0.004 * i, 0.0, i, 1] for i in range(1, 26)]}]
    return b


def _rt(bank, overrides=()):
    from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    from agentic_humanoids.orchestrator.pick.scenes import task_scene

    pcfg = load_pick_config(list(overrides))
    sim = KinematicPickRuntime(pcfg, task_scene(pcfg, "t_sort_probe"))
    sim.reset(0, (0.2, 0.0, 0.0))
    rt = PickRuntime.from_config(sim, pcfg=pcfg, walk=False)
    rt.walk_bank = bank
    return rt


def _shift(rt, dx, dy, dyaw):
    return execute_shift_stance(SkillRequest(skill_id="shift_stance", options={"dx_m": dx, "dy_m": dy, "dyaw_deg": dyaw}), rt)


def test_pure_turn_is_a_step_not_below_min_step():
    pc, oc = load_pick_config(), load_orchestrator_config()
    m, info = corrective_step(StraightWalkBank(), [0.0, 0.0, math.radians(25.0)], oc, pc)
    assert m is not None and info["walk"] and info["direction"] == "forward"
    assert info["commanded_dyaw_deg"] == pytest.approx(25.0, abs=0.5)
    # below the turn threshold (and the xy threshold) it is still no step
    assert corrective_step(StraightWalkBank(), [0.0, 0.0, math.radians(2.0)], oc, pc)[1]["reason"] == "below_min_step"
    # a turn with a tiny negative dx is matched as a turn, not refused as a backward step
    assert corrective_step(StraightWalkBank(), [-0.01, 0.0, math.radians(20.0)], oc, pc)[0] is not None


def test_pure_turn_executes_on_the_fake():
    r = _shift(_rt(StraightWalkBank()), 0.0, 0.0, 25.0)
    assert r.status.value == "SUCCEEDED"
    assert r.metrics["shift_measured_yaw_deg"] == pytest.approx(25.0, abs=1.0)


def test_sideways_refusal_tells_the_agent_why_and_what_is_available():
    r = _shift(_rt(forward_only_bank()), 0.0, 0.15, 0.0)
    assert r.status.value == "TASK_FAILED" and r.error.code.value == "TARGET_UNREACHABLE"
    d = r.error.detail
    assert d["reason"] == "no_matching_walk" and d["match_cost_m"] > d["max_match_cost_m"] == 0.10
    assert d["requested_dy_m"] == pytest.approx(0.15) and d["backward_enabled"] is False
    assert "forward up to 0.25 m" in d["available"] and "right none" in d["available"] and "backward none" in d["available"]
    assert "turn_right none" in d["available"]
    assert "forward" in d["available_directions"] and "right" not in d["available_directions"].split(", ")
    assert all(isinstance(v, (str, int, float, bool)) or v is None for v in d.values())  # the agent sees every field
    assert "no_matching_walk" in r.error.message and "nothing moved" in r.error.message


def test_pure_turn_with_the_forward_only_bank_is_no_matching_walk():
    r = _shift(_rt(forward_only_bank()), 0.0, 0.0, 25.0)
    assert r.status.value == "TASK_FAILED"
    assert r.error.detail["reason"] == "no_matching_walk"  # was below_min_step before the turn counted
    assert r.error.detail["requested_dyaw_deg"] == pytest.approx(25.0)


def test_backward_refusal_and_flag():
    r = _shift(_rt(forward_only_bank()), -0.15, 0.0, 0.0)
    assert r.error.detail["reason"] == "too_close_no_backward_step" and "disabled" in r.error.detail["why"]
    on = step_directions(forward_only_bank(), load_pick_config(["approach.corrective.backward=true"]))
    assert [p["size"] for p in on["backward"]] == [0.05, 0.1, 0.15, 0.2, 0.25]
    assert on["backward"][-1]["prefix_move"][0] < 0  # the time-reversed prefix moves back


def test_step_directions_of_the_forward_only_bank():
    d = step_directions(forward_only_bank(), load_pick_config())
    assert [p["size"] for p in d["forward"]] == [0.05, 0.1, 0.15, 0.2, 0.25]
    assert d["backward"] == [] and d["right"] == [] and d["turn_right"] == []
    # 0.05 m right (cost 0.058) and 10 deg turns (cost 0.073) match the first 2 cm forward frame, but that prefix does not
    # move right or turn: they are not reported as available
    assert d["left"] == [] and d["turn_left"] == []
    s = directions_summary(d)
    assert s.startswith("forward up to 0.25 m") and "turn_left" in s


def test_mirrored_bank_prefix_moves_are_mirrored():
    from agentic_humanoids.orchestrator.approach import MirroredWalkBank

    d = step_directions(MirroredWalkBank(forward_only_bank()), load_pick_config())
    assert d["left"] == [] and d["right"] == []  # mirrored drift is 0.004 m per 0.02 m: no sideways step either way
    assert d["forward"][-1]["prefix_move"][1] < 0 and np.isfinite(d["forward"][-1]["match_cost_m"])


def test_turn_rule_is_for_shift_stance_only_not_the_pick_approach(monkeypatch):
    """The pick approach keeps the dx, dy step rule measured on SONIC (a yaw-only residual is no step); only shift_stance
    counts a turn as a step (review: min_turn_deg had changed the pick approach unmeasured)."""
    from agentic_humanoids.orchestrator.pick import stance

    pc, oc = load_pick_config(), load_orchestrator_config()
    yaw_only = [0.01, 0.0, math.radians(15.0)]
    assert corrective_step(StraightWalkBank(), yaw_only, oc, pc)[0] is not None  # shift_stance (default)
    assert corrective_step(StraightWalkBank(), yaw_only, oc, pc, turn_is_step=False)[1]["reason"] == "below_min_step"

    seen = []

    def spy(bank, need, ocfg, cfg, **kw):
        seen.append(kw)
        return None, {"walk": False, "reason": "spy"}

    monkeypatch.setattr(stance, "corrective_step", spy)
    rt = _rt(StraightWalkBank(), ["approach.walk_select=reference"])
    p = rt.sim.pelvis_pose()
    extra: dict = {}
    stance.approach_corrective(rt, [float(p.pos[0]) + 0.45, float(p.pos[1]) - 0.10, 0.9], extra, None, 0.0)
    assert seen and seen[0].get("turn_is_step") is False, seen


def _real_walk_bank(tmp_path):
    oc = load_orchestrator_config()
    d = oc.path(oc.banks.walk_approach)
    if not d.is_dir() or not any(d.glob("*.npz")):
        pytest.skip(f"walk bank {oc.banks.walk_approach} not present")
    return WalkBank(d, cache=tmp_path / "walk_index.json")


def _description():
    from pathlib import Path

    import yaml

    cat = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs" / "skills.yaml").read_text())
    return cat["skills"]["shift_stance"]["agent"]["description"]


def test_description_does_not_rule_out_combined_right_moves_and_turns():
    """The tool description must separate pure (dx 0) limits from combined forward + side / turn requests (review:
    it said 'no sideways or turning clips exist' and 'NOT possible: right steps, right turns, turns of 25 deg or more')."""
    d = _description()
    assert "no sideways or turning clips" not in d
    nots = d.split("NOT possible:")[1].split(". ")[0]
    assert "right" not in nots and "turns of" not in nots and "sideways move of 0.15" in nots, nots
    assert "about 15 deg" not in d and "turn_left up to 20 deg" in d


@pytest.mark.parametrize("need, served", [
    ((0.15, -0.10, -30.0), True),   # right move + right turn
    ((0.20, -0.05, -15.0), True),
    ((0.10, -0.05, 0.0), True),     # right move with a forward part
    ((0.0, 0.05, 0.0), True),       # pure left ~4 cm
    ((0.0, 0.0, 15.0), True),       # pure left turn
    ((0.0, 0.05, 30.0), True),      # 30 deg left with a left step
    ((0.0, -0.10, 0.0), False),     # pure right
    ((0.0, 0.0, -15.0), False),     # pure right turn
    ((0.0, 0.0, 30.0), False),      # 30 deg on the spot
])
def test_description_examples_hold_on_the_shipped_bank(tmp_path, need, served):
    """The cases the shift_stance description states, on the shipped walk bank (skipped without it)."""
    bank = _real_walk_bank(tmp_path)
    m, info = corrective_step(bank, [need[0], need[1], math.radians(need[2])], load_orchestrator_config(), load_pick_config())
    assert (m is not None) is served, info
