"""Unit tests for the skill registry (issue 030). No GPU. Run: .envs/trajgen/bin/python -m pytest tests/unit -q"""
import re
import shutil
import time
from pathlib import Path

import pytest

from agentic_humanoids.common.errors import AHError, ErrorCode
from agentic_humanoids.motiongen.registry import load_registry

REPO = Path(__file__).resolve().parents[2]
UPSTREAM = REPO / "submodules/DreamControl/TrajGen/utils/text_control_example.py"
IDS = {"press_button", "press_button_stand", "reach", "kick_ball", "sit", "pick_side_table", "pick_top_table",
       "pick_ground"}


def test_eight_skills_with_status_and_reason():
    reg = load_registry()
    assert set(reg.skills) == IDS
    for s in reg.skills.values():
        assert s.status in {"supported", "experimental", "unsupported"}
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
    # experimental skills are agent_enabled=false, so they stay hidden even when asked for
    assert {s.skill_id for s in reg.list(for_agent=True, include_experimental=True)} == {"press_button",
                                                                                        "press_button_stand"}
    assert len(reg.list()) == 8


def test_prompts_match_upstream_verbatim():
    src = UPSTREAM.read_text()
    for s in load_registry().list():
        if s.status in ("supported", "experimental") or s.skill_id in ("kick_ball", "sit"):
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
