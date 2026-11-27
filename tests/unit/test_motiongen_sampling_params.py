"""Effective API-1 sampling options (``motiongen.api._sampling_params``): a skill-level ``guide_steps`` schedule is tied to
the respacing it was validated with, so a request that changes only ``respacing`` falls back to the shared schedule.
Walk-up and pick requests are unchanged. CPU only, any env (no model is loaded)."""

from __future__ import annotations

import pytest

from agentic_humanoids.motiongen.api import _sampling_params
from agentic_humanoids.motiongen.config import load_config
from agentic_humanoids.motiongen.sampling import (
    GuideSteps,
    ddim_n_steps,
    total_guide_steps,
    validate_params,
)
from agentic_humanoids.schemas.api import MotionRequest

BURST = {"steps": 10, "final_steps": 100, "final_t_below": 1}      # stand short burst (validated with ddim100)
SHARED = {"steps": 10, "final_steps": 500, "final_t_below": 10}    # sampling.yaml recommended / upstream schedule
OWN = {"steps": 5, "final_steps": 50, "final_t_below": 5}


def _params(skill: str, sampling: dict | None = None, cfg: dict | None = None) -> dict:
    req = MotionRequest(skill_id=skill, target={"position": [0.3, -0.15, 1.0]}, options={"sampling": sampling} if sampling else {})
    return _sampling_params(req, cfg or load_config())


def _guide_total(p: dict) -> int:
    return total_guide_steps(ddim_n_steps(p["respacing"]), GuideSteps(**p["guide_steps"]))


def test_stand_default_uses_the_validated_burst():
    p = _params("press_button_stand")
    assert (p["respacing"], p["guide_steps"], p["guidance_scale"]) == ("ddim100", BURST, 0.5)
    assert _guide_total(p) == 1090 and validate_params({**p, "seed": 0}).respacing == "ddim100"


def test_stand_respacing_override_drops_the_skill_schedule():
    p = _params("press_button_stand", {"respacing": "ddim50"})
    assert (p["respacing"], p["guide_steps"], p["guidance_scale"]) == ("ddim50", SHARED, 0.5)
    assert _guide_total(p) == 5400                                    # not the rejected ddim50 + burst:
    assert total_guide_steps(50, GuideSteps(**BURST)) == 590          # 033.2 "infeasible"
    p1000 = _params("press_button_stand", {"respacing": None})       # explicit 1000 steps: another respacing too
    assert p1000["respacing"] is None and p1000["guide_steps"] == SHARED


def test_stand_request_guide_steps_always_win():
    p = _params("press_button_stand", {"respacing": "ddim50", "guide_steps": OWN})
    assert (p["respacing"], p["guide_steps"], p["guidance_scale"]) == ("ddim50", OWN, 0.5)
    assert _params("press_button_stand", {"guide_steps": OWN})["guide_steps"] == OWN


def test_stand_same_respacing_as_validated_keeps_the_burst():
    p = _params("press_button_stand", {"respacing": "ddim100"})
    assert (p["respacing"], p["guide_steps"], p["guidance_scale"]) == ("ddim100", BURST, 0.5)
    q = _params("press_button_stand", {"guidance_scale": 0.3})       # other keys: no effect on the schedule
    assert (q["guide_steps"], q["guidance_scale"]) == (BURST, 0.3)


def test_skill_block_respacing_is_the_validated_one():
    cfg = load_config({"generation": {"skill_sampling": {"press_button_stand": {"respacing": "ddim50", "guide_steps": OWN}}}})
    assert _params("press_button_stand", {"respacing": "ddim50"}, cfg)["guide_steps"] == OWN
    assert _params("press_button_stand", {"respacing": "ddim100"}, cfg)["guide_steps"] == SHARED


@pytest.mark.parametrize("sampling, respacing", [(None, "ddim100"), ({"respacing": "ddim50"}, "ddim50")])
def test_walk_up_unchanged(sampling, respacing):
    p = _params("press_button", sampling)
    assert (p["respacing"], p["guide_steps"]) == (respacing, SHARED) and "guidance_scale" not in p


def test_pick_skills_unchanged():
    from agentic_humanoids.motiongen.pick.api import pick_sampling_params
    from agentic_humanoids.motiongen.pick.config import load_pick_config

    cfg, pcfg = load_config(), load_pick_config()
    for skill, prof in (("pick_top_table", "top_stand"), ("pick_side_table", "side_stand"), ("pick_ground", "ground")):
        for sampling, respacing in ((None, "ddim100"), ({"respacing": "ddim50"}, "ddim50")):
            req = MotionRequest(skill_id=skill, target={"position": [0.3, -0.15, 0.9]},
                                options={"sampling": sampling} if sampling else {})  # fmt: skip
            p = pick_sampling_params(req, cfg, prof, pcfg)
            assert (p["respacing"], p["guide_steps"]) == (respacing, SHARED), (skill, sampling)
            assert _sampling_params(req, cfg)["guide_steps"] == SHARED   # no skill_sampling block for the picks
