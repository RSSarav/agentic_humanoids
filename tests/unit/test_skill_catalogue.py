"""M1: skill catalogue v2 (configs/skills.yaml version 2) and its legacy registry view. CPU, pydantic + numpy only.

The oracle is the frozen version-1 file ``tests/fixtures/skills/skills_v1.yaml`` (main before the rewrite): every
skill's legacy view must equal its version-1 registry entry field for field, including ``rotate_wrist`` (mechanical),
``play_motion`` (named clip) and ``walk_to`` (SONIC planner).
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

from agentic_humanoids.motiongen import hints
from agentic_humanoids.motiongen.constraints import build_control
from agentic_humanoids.motiongen.pick.config import load_pick_config
from agentic_humanoids.motiongen.registry import load_registry
from agentic_humanoids.schemas.skill import SkillSpec
from agentic_humanoids.skills import Catalogue, legacy_view, load_catalogue, spec_hash

REPO = Path(__file__).resolve().parents[2]
V1 = REPO / "tests/fixtures/skills/skills_v1.yaml"
UPSTREAM = REPO / "submodules/DreamControl/TrajGen/utils/text_control_example.py"
IDS = ["press_button", "press_button_stand", "reach", "kick_ball", "sit", "pick_side_table", "pick_top_table",
       "pick_ground", "play_motion", "walk_to", "rotate_wrist"]   # the frozen version-1 skills
NEW_IDS = ["free_motion", "squat", "punch", "press_table", "place_generated"]   # added after the v1 freeze (M3, M14)
M14_PRESETS = {"pelvis_squat_fixed", "wrist_press_down", "wrist_place_stand"}    # no template function: no parity oracle


@pytest.fixture(scope="module")
def cat() -> Catalogue:
    return load_catalogue()


#: G1: the engineered skills that were only in configs/skill_semantics.yaml / orchestrator_executors.yaml (after M3's free_motion)
G1_IDS = ["place", "return_to_ready", "shift_stance"]


def test_catalogue_has_the_v1_skills_then_the_new_ones_in_order(cat):
    assert list(cat.skills) == IDS + NEW_IDS + G1_IDS
    assert yaml.safe_load((REPO / "configs/skills.yaml").read_text())["version"] == 2


@pytest.mark.parametrize("sid", IDS)
def test_legacy_view_equals_the_version1_registry_entry(cat, sid):
    old = load_registry(V1).get(sid)
    new = legacy_view(cat.get(sid), cat)
    assert new == old, {k: (getattr(new, k), getattr(old, k)) for k in old.model_fields if getattr(new, k) != getattr(old, k)}
    assert new.generates == old.generates


def test_registry_reads_through_the_legacy_view_and_refs_resolve_identically():
    new, old = load_registry(), load_registry(V1)
    assert list(new.skills) == list(old.skills) + NEW_IDS + G1_IDS   # M3 free_motion, then G1's engineered skills
    assert all(new.skills[k] == old.skills[k] for k in old.skills)
    assert all(new.skills[k].status == "planned" and not new.skills[k].generates for k in G1_IDS)
    added = NEW_IDS + G1_IDS
    v1_refs = {k: [u for u in v if u.split(":")[0] not in added] for k, v in new.validate_refs().items()}
    assert v1_refs == old.validate_refs()
    assert {k: v for k, v in new.dump()["skills"].items() if k not in added} == old.dump()["skills"]
    assert [s.skill_id for s in new.list(for_agent=True, include_experimental=True)] == [
        s.skill_id for s in old.list(for_agent=True, include_experimental=True)]
    for alias in ("kick", "turn the wrist", "dance", "walk up to", "grab the cup"):
        assert new.get(alias).skill_id == old.get(alias).skill_id


def test_not_generated_kinds(cat):
    rw, pm, wk = (legacy_view(cat.get(s), cat) for s in ("rotate_wrist", "play_motion", "walk_to"))
    assert (rw.pipeline, rw.target_kind, rw.required_inputs, rw.generates) == (
        "mechanical", "joint_command", ["side", "axis"], False)
    assert (pm.pipeline, pm.target_kind, pm.generates) == (None, "named_clip", False)
    assert (wk.pipeline, wk.success_detector, wk.generates) == ("sonic_planner", None, False)
    assert all(not cat.get(s).generates for s in ("rotate_wrist", "play_motion", "walk_to"))


def test_every_variant_preset_reproduces_its_template(cat):
    """Hint parity per skill and variant: the catalogue's preset == the version-1 template at a box target."""
    n = 0
    for spec in cat.skills.values():
        if spec.motion is None:
            continue
        for var in list(spec.motion.variants) or [None]:
            eff = spec.motion.resolve(var)
            preset = cat.presets.get(eff.preset)
            if eff.preset is None and spec.motion.text_mode == "free":
                continue   # free_motion (M3): text-only, no hint
            if preset is None:
                assert spec.status == "unsupported" and eff.preset not in hints.TEMPLATES   # sit: pelvis_sit
                continue
            if eff.preset in M14_PRESETS:   # checked in tests/unit/test_m14_skills.py
                continue
            box = eff.hint_box_hml
            tgt = np.array([0.0, 1.1, 1.1]) if box is None else (np.array(box.lo) + np.array(box.hi)) / 2.0
            want = hints.TEMPLATES[eff.preset](tgt, 196)
            got = build_control(preset, tgt, name=eff.preset)
            assert np.array_equal(got[0], want[0]) and got[1].tolist() == list(want[1]) and got[2] == want[2]
            n += 1
    assert n == 9   # 7 generated skills with a preset + the pick_side_table stand variant + punch (wrist_punch, M14)


def test_pick_variants_agree_with_pick_yaml(cat):
    """pick.yaml still drives the pick pipeline until M2; its variant -> profile map must match the catalogue."""
    pcfg = load_pick_config()
    for sid, sk in pcfg["skills"].items():
        m = cat.get(sid).motion
        assert set(sk["variants"]) == set(m.variants), sid
        for var, prof in sk["variants"].items():
            p, eff = pcfg["profiles"][prof], m.resolve(var)
            assert eff.preset == p["hint_template"], (sid, var)
            assert eff.text == (p.get("text_prompt") or m.text), (sid, var)
            pb = p.get("hint_box_hml")
            assert (None if eff.hint_box_hml is None else eff.hint_box_hml.model_dump()) == (
                None if pb is None else {"lo": tuple(pb["lo"]), "hi": tuple(pb["hi"])}), (sid, var)


def test_every_prompt_and_variant_prompt_is_verbatim_upstream(cat):
    if not UPSTREAM.exists():
        pytest.skip("DreamControl submodule absent")
    src = UPSTREAM.read_text()
    n = 0
    for spec in cat.skills.values():
        if spec.motion is None or spec.status == "planned" or spec.motion.text_mode == "free":
            continue   # free_motion: the text comes with each request
        for var in list(spec.motion.variants) or [None]:
            text = spec.motion.resolve(var).text
            assert text and f"'{text}'" in src, (spec.id, var, text)
            n += 1
    assert n == 13   # + squat, punch, press_table, place_generated (M14)


def test_spec_hash_ignores_formatting_but_not_content(cat, tmp_path):
    p = tmp_path / "skills.yaml"
    p.write_text((REPO / "configs/skills.yaml").read_text() + "\n# a comment\n")
    c2 = load_catalogue(p)
    assert c2.version != cat.version
    assert spec_hash(c2.get("press_button"), catalogue=c2) == spec_hash(cat.get("press_button"), catalogue=cat)
    doc = yaml.safe_load((REPO / "configs/skills.yaml").read_text())
    doc["skills"]["press_button"]["motion"]["preset"] = "wrist_reach_hold"
    p.write_text(yaml.safe_dump(doc, sort_keys=False))
    c3 = load_catalogue(p)
    assert spec_hash(c3.get("press_button"), catalogue=c3) != spec_hash(cat.get("press_button"), catalogue=cat)


def test_a_new_skill_is_one_catalogue_entry(tmp_path):
    """Adding a generated skill = data: an entry naming an existing preset shows up in the registry, hint-ready."""
    doc = yaml.safe_load((REPO / "configs/skills.yaml").read_text())
    new = copy.deepcopy(doc["skills"]["press_button"])
    new["motion"]["preset"] = "wrist_punch"
    new.update(status="experimental", status_reason="test entry", aliases=["jab"])
    new["agent"]["enabled"] = False
    doc["skills"]["punch"] = new
    p = tmp_path / "skills.yaml"
    p.write_text(yaml.safe_dump(doc, sort_keys=False))
    s = load_registry(p).get("jab")
    assert (s.skill_id, s.hint_template, s.controlled_joints, s.pipeline) == ("punch", "wrist_punch", [21], "button_approach")
    assert "punch:hint_template=wrist_punch" not in load_registry(p).validate_refs()["unresolved"]


def _with_extra_skill(tmp_path, sid, body):
    doc = yaml.safe_load((REPO / "configs/skills.yaml").read_text())
    doc["skills"][sid] = body
    p = tmp_path / "skills.yaml"
    p.write_text(yaml.safe_dump(doc, sort_keys=False))
    return p


def test_registry_accepts_a_planned_entry(tmp_path):
    """status 'planned' (v2 only) must load through the legacy view, stay hidden from the agent and not be generated."""
    p = _with_extra_skill(tmp_path, "wave", {
        "status": "planned", "status_reason": "described, not built", "target": {"kind": "none"},
        "motion": {"text": "a person waves", "preset": "wrist_wave_undefined", "pipeline": "button_approach"}})
    assert load_catalogue(p).get("wave").status == "planned"
    reg = load_registry(p)
    s = reg.get("wave")
    assert (s.status, s.agent_enabled, s.hint_template) == ("planned", False, "wrist_wave_undefined")
    assert "wave" not in [x.skill_id for x in reg.list(for_agent=True, include_experimental=True)]
    assert "wave:hint_template=wrist_wave_undefined" in reg.validate_refs()["unresolved"]   # tolerated, not raised


def test_planned_skill_is_refused_by_api1_validation(tmp_path):
    from agentic_humanoids.common.errors import AHError
    from agentic_humanoids.motiongen.service.validation import skill_variant

    p = _with_extra_skill(tmp_path, "wave", {
        "status": "planned", "status_reason": "idea", "target": {"kind": "none"},
        "motion": {"text": "a person waves", "preset": "wrist_press", "pipeline": "button_approach",
                   "default_variant": "stand", "variants": {"stand": {}}}})
    with pytest.raises(AHError) as ei:
        skill_variant(load_registry(p).get("wave"))
    assert ei.value.info.detail["reason"] == "skill_not_generatable"


def test_registry_accepts_a_new_variant_name(tmp_path):
    """The old 'stand | approach' Literal is gone: any variant name listed in the entry's variants loads."""
    body = copy.deepcopy(yaml.safe_load((REPO / "configs/skills.yaml").read_text())["skills"]["press_button_stand"])
    body["motion"]["default_variant"] = "seated"
    body["motion"]["variants"] = {"seated": {}}
    body.update(status="experimental", status_reason="test entry", aliases=[])
    body["agent"]["enabled"] = False
    p = _with_extra_skill(tmp_path, "press_seated", body)
    s = load_registry(p).get("press_seated")
    assert (s.variant, s.variants, s.hint_template) == ("seated", ["seated"], "wrist_press_stand")


def test_legacy_spec_variant_must_be_one_of_its_variants():
    from agentic_humanoids.motiongen.registry import SkillSpec as LegacySpec

    base = dict(skill_id="x", status="supported", effector={}, contact_semantics="none", target_kind="none")
    assert LegacySpec(**base, variant="kneel", variants=["kneel", "stand"]).variant == "kneel"
    assert LegacySpec(**base, variant="stand").variant == "stand"     # v1 entries without a variants list still load
    with pytest.raises(ValueError, match="is not one of variants"):
        LegacySpec(**base, variant="kneel", variants=["stand"])
    with pytest.raises(ValueError, match="cannot be agent_enabled"):
        LegacySpec(**{**base, "status": "planned"}, status_reason="idea", agent_enabled=True)


def test_schema_rejects_inconsistent_entries():
    base = {"id": "x", "status": "experimental", "status_reason": "r", "target": {"kind": "none"}}
    with pytest.raises(ValueError, match="not generated"):
        SkillSpec.model_validate({**base, "executor": {"kind": "mechanical"}, "motion": {"preset": "wrist_press"}})
    with pytest.raises(ValueError, match="status_reason"):
        SkillSpec.model_validate({**base, "status_reason": None})
    with pytest.raises(ValueError, match="agent-enabled"):
        SkillSpec.model_validate({**base, "status": "unsupported", "agent": {"enabled": True}})
    with pytest.raises(ValueError, match="default_variant"):
        SkillSpec.model_validate({**base, "motion": {"preset": "p", "default_variant": "stand"}})
    with pytest.raises(ValueError):
        SkillSpec.model_validate({**base, "surprise": 1})   # extra keys are rejected


def test_version1_file_is_not_a_catalogue():
    with pytest.raises(ValueError, match="version-2"):
        load_catalogue(V1)
