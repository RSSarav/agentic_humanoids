"""M2 contract: every skill goes through ONE ``generate_motion`` path, driven by its profile bundle, and any
``MotionGenerator`` can stand behind it.

``FakeGenerator`` (deterministic CPU motions, :mod:`agentic_humanoids.motiongen.generators.fake`) replaces the
DreamControl generator for a press skill and a pick skill (``LoadedModels.generators``), and a NEW constraint-only skill
is added with YAML alone (a catalogue entry naming an existing constraint preset + a ``profiles.yaml`` pipeline whose
bundle names the ``fake`` generator): no code change, no skill id in code. CPU, any env:

    CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python -m pytest -q tests/contract/test_generate_motion_generic.py
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import yaml

from agentic_humanoids.motiongen import api
from agentic_humanoids.motiongen.api import LoadedModels, generate_motion
from agentic_humanoids.motiongen.generators import GenerationJob
from agentic_humanoids.motiongen.generators.fake import FakeGenerator
from agentic_humanoids.motiongen.profiles import default_profiles_path
from agentic_humanoids.skills import load_catalogue
from agentic_humanoids.skills.catalogue import default_catalogue_path

FRAME = {"frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}


def _fake_hand(bundle: str, skill: str, variant: str) -> list[float]:
    """Where the fake clip's right hand is at contact (robot_base): a target the IK post-pass reaches exactly."""
    j = GenerationJob(skill_id=skill, variant=variant, bundle=bundle, seed=0, k=1, target_gen_rb=(0.3, -0.15, 1.0))
    return [round(float(v), 4) for v in FakeGenerator().generate(j)["candidates"][0]["hand_pos_robot_base"]]


def _req(skill, pos, tmp_path, rid, **opts):
    return {"request_id": rid, "skill_id": skill, "seed": 0, "num_candidates": 2,
            "target": {"position": list(pos), **FRAME}, "options": {"out_dir": str(tmp_path), **opts}}


def _check_live(res, gen: FakeGenerator, bundle: str, skill: str, variant: str):
    assert res.state.value == "SUCCEEDED", (res.error, [c.rejection_reasons for c in res.candidates])
    ex = res.provenance.extra
    assert ex["source"] == "live" and ex["bundle"] == bundle and ex["variant"] == variant
    assert ex["generator"]["name"] == "fake" and res.provenance.model_shas == {"fake": "fake"}
    eff = load_catalogue().get(skill).motion.resolve(variant)
    job = gen.calls[-1]
    assert (job.skill_id, job.bundle, job.variant, job.text, job.preset) == (skill, bundle, variant, eff.text, eff.preset)
    assert res.provenance.prompt == eff.text
    assert res.selected_index is not None and res.motion_path
    return ex


def test_press_skill_through_fake_generator(tmp_path):
    gen = FakeGenerator()
    tgt = _fake_hand("press_stand", "press_button_stand", "stand")
    res = generate_motion(_req("press_button_stand", tgt, tmp_path, "p1"),
                          models=LoadedModels(engine=None, generators={"dreamcontrol": gen}))
    ex = _check_live(res, gen, "press_stand", "press_button_stand", "stand")
    assert "profile" not in ex and ex["reachability"]["reachable"]
    sel = res.candidates[res.selected_index]
    assert sel.valid and sel.ee_error_mm < 20.0


def test_pick_skill_through_fake_generator(tmp_path):
    gen = FakeGenerator()
    tgt = [0.30, -0.15, 0.92]                     # stand-reachable side grasp (pick.reach doctest)
    res = generate_motion(_req("pick_side_table", tgt, tmp_path, "k1", variant="stand"),
                          models=LoadedModels(engine=None, generators={"dreamcontrol": gen}))
    if res.state.value != "SUCCEEDED":        # the fake clip is not a grasp: the gates may refuse it, but must run
        assert res.error.code.value == "NO_FEASIBLE_CANDIDATE", res.error
        assert all("grasp" in c.metrics for c in res.candidates)
        assert res.provenance.extra["bundle"] == "pick_side_stand"
        return
    ex = _check_live(res, gen, "pick_side_stand", "pick_side_table", "stand")
    assert (ex["profile"], ex["kind"], ex["grasp_mode"]) == ("side_stand", "side", "attach")
    assert "grasp" in res.candidates[res.selected_index].metrics


def test_bad_generator_output_is_a_structured_error(tmp_path):
    class Broken(FakeGenerator):
        def generate(self, job, *, stage_hook=None):
            run = super().generate(job, stage_hook=stage_hook)
            for c in run["candidates"]:
                del c["root_pos"]
            return run

    tgt = _fake_hand("press_stand", "press_button_stand", "stand")
    res = generate_motion(_req("press_button_stand", tgt, tmp_path, "b1"),
                          models=LoadedModels(engine=None, generators={"dreamcontrol": Broken()}))
    assert res.error.code.value == "GENERATION_FAILED" and res.error.detail["reason"] == "bad_candidates"


@pytest.fixture
def yaml_only_skill(tmp_path, monkeypatch):
    """configs/skills.yaml + ``tap_point`` (an existing constraint preset, ``wrist_punch``: right wrist at the target
    on frames [20, 40) of the clip; pipeline ``tap``) and configs/motiongen/profiles.yaml + pipeline ``tap`` -> bundle
    ``tap_fake`` (generator ``fake``). A walk-up preset (``wrist_press``, contact ~13 frames for a near target) would
    not do: the Button_Press importer's phase schedule needs ~20 frames before the contact."""
    cat = yaml.safe_load(default_catalogue_path().read_text())
    sk = copy.deepcopy(cat["skills"]["reach"])
    sk.update(status="experimental", status_reason="M2 contract test: a skill made of YAML only",
              aliases=["tap the point"])
    sk["motion"].update(text="a person stands in place and taps a point", preset="wrist_punch", pipeline="tap",
                        default_variant="stand", variants={"stand": {}})
    sk["agent"]["enabled"] = False
    cat["skills"]["tap_point"] = sk
    prof = yaml.safe_load(default_profiles_path().read_text())
    prof["pipelines"]["tap"] = {"reach": "none", "variants": {"stand": "tap_fake"}}
    prof["bundles"]["tap_fake"] = {"generator": "fake", "variant": "stand", "retarget": "stand", "contact_rule": "none",
                                   "refine": "none", "ik": "arm_target", "import_task": "Button_Press",
                                   "hint_map": "skill", "sampling": "skill", "extra": "none", "config": "motiongen",
                                   "bank": "button"}
    (tmp_path / "skills.yaml").write_text(yaml.safe_dump(cat, sort_keys=False))
    (tmp_path / "profiles.yaml").write_text(yaml.safe_dump(prof, sort_keys=False))
    import agentic_humanoids.motiongen.profiles as P
    import agentic_humanoids.motiongen.registry as R
    import agentic_humanoids.skills.catalogue as C

    monkeypatch.setattr(C, "default_catalogue_path", lambda: tmp_path / "skills.yaml")
    monkeypatch.setattr(R, "default_skills_path", lambda: tmp_path / "skills.yaml")
    monkeypatch.setattr(P, "default_profiles_path", lambda: tmp_path / "profiles.yaml")
    return tmp_path


def test_constraint_only_skill_needs_only_yaml(yaml_only_skill, tmp_path):
    assert "tap_point" in api.generatable_skills()
    tgt = _fake_hand("tap_fake", "tap_point", "stand")
    req = _req("tap_point", tgt, tmp_path / "out", "t1")
    assert api.request_reachability(api.MotionRequest.model_validate(req))["reason"] == "none"
    res = generate_motion(req)                         # models=None: the bundle's generator comes from the registry
    assert res.state.value == "SUCCEEDED", (res.error, [c.rejection_reasons for c in res.candidates])
    ex = res.provenance.extra
    assert (ex["bundle"], ex["generator"]["name"], ex["source"]) == ("tap_fake", "fake", "live")
    assert res.provenance.prompt == "a person stands in place and taps a point"
    assert res.provenance.config_hash == api.expected_config_hash(req)
    stored = json.loads((tmp_path / "out" / "t1" / "result.json").read_text())
    assert stored["provenance"]["extra"]["bundle"] == "tap_fake"


def test_cache_key_follows_the_skill_spec_not_the_whole_catalogue(yaml_only_skill, tmp_path, monkeypatch):
    """cache_first: a repeat hits; editing ANOTHER skill keeps the entry, editing this skill's text misses."""
    import agentic_humanoids.motiongen.registry as R
    import agentic_humanoids.skills.catalogue as C

    def use(name):
        monkeypatch.setattr(C, "default_catalogue_path", lambda: tmp_path / name)
        monkeypatch.setattr(R, "default_skills_path", lambda: tmp_path / name)

    cfg = {"cache": {"dir": str(tmp_path / "cache")}}
    tgt = _fake_hand("tap_fake", "tap_point", "stand")
    first = generate_motion(_req("tap_point", tgt, tmp_path / "o", "c1", mode="cache_first"), cfg=cfg)
    assert first.state.value == "SUCCEEDED" and first.provenance.extra["source"] == "live"
    again = generate_motion(_req("tap_point", tgt, tmp_path / "o", "c2", mode="cache_first"), cfg=cfg)
    assert again.provenance.extra["source"] == "cache"

    cat = yaml.safe_load((tmp_path / "skills.yaml").read_text())
    cat["skills"]["press_button"]["agent"]["description"] += " (edited)"          # another skill changes
    (tmp_path / "skills2.yaml").write_text(yaml.safe_dump(cat, sort_keys=False))
    use("skills2.yaml")
    other = generate_motion(_req("tap_point", tgt, tmp_path / "o", "c3", mode="cache_first"), cfg=cfg)
    assert other.provenance.extra["source"] == "cache"

    cat["skills"]["tap_point"]["motion"]["text"] = "a person stands still and taps a point"   # this skill changes
    (tmp_path / "skills3.yaml").write_text(yaml.safe_dump(cat, sort_keys=False))
    use("skills3.yaml")
    mine = generate_motion(_req("tap_point", tgt, tmp_path / "o", "c4", mode="cache_first"), cfg=cfg)
    assert mine.state.value == "SUCCEEDED" and mine.provenance.extra["source"] == "live"
    assert np.isfinite(mine.candidates[mine.selected_index].ee_error_mm)
