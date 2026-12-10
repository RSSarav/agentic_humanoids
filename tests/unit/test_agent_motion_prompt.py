"""The agent's ``motion_prompt`` (text for the DreamControl sampler): tool schema, plan validation, grounding and the
API-2 source routing. CPU only."""
import numpy as np
import pytest

from agentic_humanoids.agent.config import load_agent_config
from agentic_humanoids.agent.grounding import ground
from agentic_humanoids.agent.models import Plan, Subgoal
from agentic_humanoids.agent.semantics import load_agent_registry
from agentic_humanoids.agent.tools import build_tools, validate_tool_schemas
from agentic_humanoids.agent.validation import validate_plan
from agentic_humanoids.orchestrator.left_hand import MirroredSource
from agentic_humanoids.orchestrator.regrounding import ListSource
from agentic_humanoids.orchestrator.sources import Api1Source, with_motion_prompt
from agentic_humanoids.schemas import CanonicalMotion, SceneGraph

PROMPT = "a person stands in place, gently touches a small object with the right hand"
ON = ["motion_prompt_skills=[press_button_stand]"]


def _scene():
    return SceneGraph.model_validate({"stamp_s": 0, "objects": [
        {"object_id": "button_1", "class": "button", "centroid": [0.4, -0.2, 1.0], "extents": [.04, .04, .02],
         "distance_m": 0.45, "bearing_deg": -27, "reachable": True}]})


def _step_props(cfg):
    tools = build_tools(load_agent_registry("p0"), _scene(), cfg=cfg)
    validate_tool_schemas(tools)
    return tools[0].parameters["properties"]["steps"]["items"]["properties"]


def test_schema_is_unchanged_until_a_skill_is_listed():
    assert "motion_prompt" not in _step_props(load_agent_config())
    prop = _step_props(load_agent_config(ON))["motion_prompt"]
    assert prop["type"] == ["string", "null"] and prop["maxLength"] == 200 and "press_button_stand" in prop["description"]
    assert "motion_prompt" not in _step_props(load_agent_config(["motion_prompt_skills=[sit]"]))   # skill not visible


def _validate(step, cfg):
    return validate_plan(Plan(steps=[step]), _scene(), "Press the button", load_agent_registry("p0"), cfg)


def test_validation_accepts_only_offered_skills_and_sane_text():
    cfg = load_agent_config(ON)
    assert _validate(Subgoal(step_id="s1", skill_id="press_button_stand", object_id="button_1", motion_prompt=PROMPT), cfg).ok
    assert _validate(Subgoal(step_id="s1", skill_id="press_button_stand", object_id="button_1"), cfg).ok
    for step, c, cause in [
        (Subgoal(step_id="s1", skill_id="press_button_stand", object_id="button_1", motion_prompt=PROMPT),
         load_agent_config(), "motion_prompt_not_applicable"),
        (Subgoal(step_id="s1", skill_id="press_button", object_id="button_1", motion_prompt=PROMPT), cfg,
         "motion_prompt_not_applicable"),
        (Subgoal(step_id="s1", skill_id="press_button_stand", object_id="button_1", motion_prompt="x" * 201), cfg,
         "bad_motion_prompt"),
        (Subgoal(step_id="s1", skill_id="press_button_stand", object_id="button_1", motion_prompt="  "), cfg,
         "bad_motion_prompt"),
    ]:
        r = _validate(step, c)
        assert not r.ok and r.errors[0].code.value == "AGENT_INVALID_OUTPUT" and r.errors[0].detail["cause"] == cause


def test_grounding_carries_the_prompt_and_never_a_coordinate_from_it():
    pose = {"pos": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]}
    step = Subgoal(step_id="s1", skill_id="press_button_stand", object_id="button_1", motion_prompt=f"  {PROMPT}\n")
    g = ground(step, _scene(), frame_pose_world=pose)
    assert g.error is None and g.request.options["motion_prompt"] == PROMPT
    assert list(g.request.target.position) == [0.4, -0.2, 1.0]                      # the target is perception's
    g0 = ground(Subgoal(step_id="s1", skill_id="press_button_stand", object_id="button_1"), _scene(), frame_pose_world=pose)
    assert "motion_prompt" not in g0.request.options


class _Client:
    def __init__(self):
        self.requests = []

    def generate_motion(self, req, timeout_s=None):
        from agentic_humanoids.schemas.api import MotionResult

        self.requests.append(req)
        return MotionResult(request_id="r", state="FAILED", error={"code": "SERVICE_UNAVAILABLE", "message": "stub"})


@pytest.mark.parametrize("wrap", [lambda s: s, MirroredSource])
def test_live_api1_source_sends_the_prompt(wrap):
    client = _Client()
    base = Api1Source(client, mode="live")
    src, fb, rec = with_motion_prompt(wrap(base), None, PROMPT)
    assert rec == {"prompt": PROMPT, "applied": True, "reason": "primary source generates live"} and base.prompt is None
    src.candidates(np.array([0.48, -0.16, 0.18]), "right", 1, seed=0)
    assert client.requests[-1]["options"] == {"mode": "live", "prompt": PROMPT}
    base.candidates(np.array([0.48, -0.16, 0.18]), "right", 1, seed=0)             # the shared source is untouched
    assert client.requests[-1]["options"] == {"mode": "live"}


def test_bank_sources_record_the_prompt_as_not_applied():
    bank = ListSource([CanonicalMotion.standing(3)])
    api1_bank = Api1Source(_Client(), mode="bank_only")
    for source, fallbacks in [(bank, None), (api1_bank, None), (bank, {"api1": api1_bank})]:
        s, fb, rec = with_motion_prompt(source, fallbacks, PROMPT)
        assert s is source and fb is fallbacks and rec["applied"] is False
    assert api1_bank.with_prompt(PROMPT).request_for([0.48, -0.16, 0.18], 0)["options"] == {"mode": "bank_only"}


def test_live_escalation_source_becomes_primary_for_a_prompt():
    client = _Client()
    s, fb, rec = with_motion_prompt(ListSource([CanonicalMotion.standing(3)]), {"api1": Api1Source(client, mode="live")}, PROMPT)
    assert isinstance(s, Api1Source) and s.prompt == PROMPT and fb is None and rec["applied"]
    assert with_motion_prompt(s, None, None) == (s, None, None)
