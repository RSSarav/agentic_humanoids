"""Unit tests for the skill registry (issue 030). No GPU. Run: .envs/trajgen/bin/python -m pytest tests/unit -q"""
import copy
import re
import shutil
import time
from pathlib import Path

import pytest
import yaml

from agentic_humanoids.common.errors import AHError, ErrorCode
from agentic_humanoids.motiongen.registry import SkillSpec, load_registry

REPO = Path(__file__).resolve().parents[2]
UPSTREAM = REPO / "submodules/DreamControl/TrajGen/utils/text_control_example.py"
# G1: place / return_to_ready / shift_stance (engineered, status planned) joined the catalogue, so the legacy view too
G1_IDS = {"place", "return_to_ready", "shift_stance"}
IDS = {"press_button", "press_button_stand", "reach", "kick_ball", "sit", "pick_side_table", "pick_top_table",
       "pick_ground", "play_motion", "walk_to", "rotate_wrist", "free_motion",
       "squat", "punch", "press_table", "place_generated"} | G1_IDS   # + the M14 data-only skills
# shipped clip (named_clip) / SONIC planner walk / mechanical wrist rotation (orchestrator.wrist) / the G1 engineered
# skills: nothing is generated
GENERATED = IDS - {"play_motion", "walk_to", "rotate_wrist"} - G1_IDS


def test_nine_skills_with_status_and_reason():
    reg = load_registry()
    assert set(reg.skills) == IDS
    for s in reg.skills.values():
        assert s.status in {"supported", "experimental", "unsupported"} or (s.skill_id in G1_IDS and s.status == "planned")
        assert s.status == "supported" or s.status_reason
    assert reg.get("press_button").status == "supported" and reg.get("pick_side_table").status == "experimental"


def test_unknown_skill_raises_structured_error():
    with pytest.raises(AHError) as e:
        load_registry().get("teleport")
    assert e.value.code is ErrorCode.UNKNOWN_SKILL


def test_alias_lookup():
    reg = load_registry()
    assert reg.get("kick").skill_id == "kick_ball" and reg.get("PRESS_BUTTON").skill_id == "press_button"


def test_agent_list_default_and_experimental():
    reg = load_registry()
    assert {s.skill_id for s in reg.list(for_agent=True)} == {"press_button", "press_button_stand"}
    # experimental skills are listed only on request and only when agent_enabled (play_motion is, the picks are not)
    assert {s.skill_id for s in reg.list(for_agent=True, include_experimental=True)} == {
        "press_button", "press_button_stand", "play_motion"}
    assert len(reg.list()) == len(IDS)


def test_prompts_match_upstream_verbatim():
    src = UPSTREAM.read_text()
    for s in load_registry().list():
        if not s.generates or s.skill_id == "free_motion":  # play_motion / walk_to / rotate_wrist; free_motion: text per request
            assert s.text_prompt is None
        elif s.status in ("supported", "experimental") or s.skill_id in ("kick_ball", "sit"):
            assert s.text_prompt and f"'{s.text_prompt}'" in src, (s.skill_id, s.text_prompt)


def test_prompts_only_in_yaml_not_in_python_sources():
    reg = load_registry()
    prompts = {s.text_prompt for s in reg.list() if s.text_prompt}
    bad = []
    for py in (REPO / "src/agentic_humanoids/motiongen").rglob("*.py"):
        text = py.read_text()
        bad += [(py.name, p) for p in prompts if p in text]
    assert not bad, bad


def test_validate_refs():
    r = load_registry().validate_refs()
    assert "kick_ball:pipeline=None" in r["unresolved"]
    assert not [u for u in r["unresolved"] if u.startswith("press_button")]


def test_named_clip_skill_has_no_generation_refs_and_nothing_else_may_omit_them():
    reg = load_registry()
    pm = reg.get("play_motion")
    assert (pm.target_kind, pm.hint_template, pm.pipeline, pm.text_prompt, pm.generates) == ("named_clip", None, None, None, False)
    assert pm.required_inputs == ["clip"] and pm.success_detector == "completed_without_fall"
    assert {s for s in reg.skills if not reg.get(s).generates} == {"play_motion", "walk_to", "rotate_wrist"} | G1_IDS
    # nothing generated => nothing unresolved to report; every other non-unsupported skill still needs a hint template
    assert not [u for u in reg.validate_refs()["unresolved"] if u.startswith("play_motion")]
    assert all(reg.get(s).hint_template for s in GENERATED - {"free_motion"} if reg.get(s).status != "unsupported")
    assert reg.get("free_motion").hint_template is None   # M3: text-only generation, no hint
    for alias in ("dance", "do a squat", "lunge", "jump", "macarena", "walk in a circle"):
        assert reg.get(alias).skill_id == "play_motion", alias
    assert reg.get("squat").skill_id == "squat"   # M14: the generated skill id wins over play_motion's bare alias
    assert reg.get("kick").skill_id == "kick_ball"  # the bare alias stays with the ball skill


def test_named_clip_must_not_set_generation_fields_and_others_need_a_hint_template(tmp_path):
    # catalogue v2: a named_clip skill must not have a motion section (prompt / preset / pipeline)
    doc = yaml.safe_load((REPO / "configs/skills.yaml").read_text())
    bad = tmp_path / "a.yaml"
    d = copy.deepcopy(doc)
    d["skills"]["play_motion"]["motion"] = {"preset": "wrist_press"}
    bad.write_text(yaml.safe_dump(d, sort_keys=False))
    with pytest.raises(Exception, match="named_clip"):
        load_registry(bad)
    # an ordinary skill with a null preset (hint template; the old loophole) is still rejected by validate_refs
    d = copy.deepcopy(doc)
    d["skills"]["press_button"]["motion"]["preset"] = None
    bad.write_text(yaml.safe_dump(d, sort_keys=False))
    with pytest.raises(ValueError, match="unresolved refs"):
        load_registry(bad).validate_refs()


def test_version_changes_with_yaml_byte(tmp_path):
    p = tmp_path / "skills.yaml"
    shutil.copy(REPO / "configs/skills.yaml", p)
    v1 = load_registry(p).version
    p.write_bytes(p.read_bytes() + b"\n# x\n")
    assert load_registry(p).version != v1 and len(v1) == 64


def test_load_time_under_100ms():
    load_registry()
    t = time.time()
    load_registry()
    assert time.time() - t < 0.1


def test_status_reason_validation(tmp_path):
    p = tmp_path / "s.yaml"
    txt = (REPO / "configs/skills.yaml").read_text()
    p.write_text(re.sub(r'    status_reason: "scene \+ detector only[^\n]*\n', "", txt, count=1))
    with pytest.raises(Exception):
        load_registry(p)


def test_sonic_planner_skill_is_not_generated_and_may_not_set_a_prompt():
    reg = load_registry()
    w = reg.get("walk_to")
    assert (w.pipeline, w.hint_template, w.text_prompt, w.generates, w.agent_enabled) == ("sonic_planner", None, None, False, False)
    assert not [u for u in reg.validate_refs()["unresolved"] if u.startswith("walk_to")]
    with pytest.raises(ValueError, match="sonic_planner"):
        SkillSpec.model_validate({**w.model_dump(), "text_prompt": "a person walks"})


def test_mechanical_skill_generates_nothing_and_must_not_set_generation_fields(tmp_path):
    rw = load_registry().get("rotate_wrist")
    assert (rw.pipeline, rw.target_kind, rw.hint_template, rw.text_prompt, rw.generates) == (
        "mechanical", "joint_command", None, None, False)
    assert rw.required_inputs == ["side", "axis"] and not rw.agent_enabled   # + exactly one of angle_deg / target_deg
    assert load_registry().get("turn the wrist").skill_id == "rotate_wrist"
    doc = yaml.safe_load((REPO / "configs/skills.yaml").read_text())
    doc["skills"]["rotate_wrist"]["motion"] = {"text": "a person turns a wrist"}
    bad = tmp_path / "a.yaml"
    bad.write_text(yaml.safe_dump(doc, sort_keys=False))
    with pytest.raises(Exception, match="mechanical skill is not generated"):
        load_registry(bad)
