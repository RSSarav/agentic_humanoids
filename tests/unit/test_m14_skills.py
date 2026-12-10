"""M14: new skills as pure data (squat, punch, press_table, place_generated). CPU, any env.

Each skill is a catalogue entry + a constraint preset + a ``profiles.yaml`` bundle made of existing profile names: no
skill id appears in Python code, the presets build the windows they document, every new targeted bundle pins the
generic DreamControl implementation, and API-1 serves each skill end to end with the CPU ``FakeGenerator``.
The IK ``place`` (orchestrator.pick) is untouched: its catalogue entry (G1) still dispatches to ``engineered_place``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import yaml

from agentic_humanoids.common.errors import AHError
from agentic_humanoids.motiongen.api import LoadedModels, generate_motion
from agentic_humanoids.motiongen.constraints import build_control, load_presets
from agentic_humanoids.motiongen.generators import GenerationJob
from agentic_humanoids.motiongen.generators.dreamcontrol import DreamControlGenerator, absolute_preset_hint
from agentic_humanoids.motiongen.generators.fake import FakeGenerator
from agentic_humanoids.motiongen.profiles import Profiles, bundle_for, generatable_skills, load_profiles
from agentic_humanoids.motiongen.registry import load_registry
from agentic_humanoids.skills import load_catalogue

REPO = Path(__file__).resolve().parents[2]
M14 = ("squat", "punch", "press_table", "place_generated")
FRAME = {"frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}


def test_skills_are_catalogue_entries_with_existing_profiles():
    cat, prof = load_catalogue(), load_profiles()
    assert set(M14) <= generatable_skills()
    for sid in M14:
        spec = cat.get(sid)
        assert spec.status == "experimental" and spec.status_reason and not spec.agent.enabled, sid
        name, b = bundle_for(sid)
        assert name == sid
        assert b.import_task in ("Free", "Button_Press") and b.refine == "none", sid
    assert cat.get("squat").target.kind == "none" and bundle_for("squat")[1].hint_map == "none"
    # the targeted bundles run the generic path whatever generator_impl says (the legacy engines know press/pick only)
    assert [bundle_for(s)[1].impl for s in M14[1:]] == ["generic"] * 3 and bundle_for("squat")[1].impl is None
    assert all(prof.bundles[b].impl is None for b in ("press_approach", "press_stand", "pick_side_stand", "free"))
    assert cat.skills["place"].executor.kind == "engineered_place"   # the IK place stays the orchestrator's (not replaced)


def test_presets_build_the_documented_windows():
    p = load_presets()
    ctl, ids, t = build_control(p["pelvis_squat_fixed"], [0.0, 1.0, 0.0])
    on = np.flatnonzero(ctl[0].sum(-1) != 0)
    assert ids.tolist() == [0] and t == 40 and on.tolist() == list(range(36, 44))
    assert ctl[0, 40].tolist() == [0.0, 0.4, -0.1]
    tgt = [-0.15, 0.9, 0.4]                        # hml: x lateral, y up, z forward
    ctl, ids, t = build_control(p["wrist_press_down"], tgt)
    w = ctl[ids.tolist().index(21)]
    assert t == 30 and ids.tolist() == [21, 0]
    assert np.allclose(w[15:25, 1], 0.9 + 0.12) and np.allclose(w[30:40], tgt) and not w[40:50].any()
    assert np.all(np.diff(w[25:31, 1]) < 0)           # the descent ends on the point
    assert np.allclose(w[50:, 1], 0.9 + 0.15)
    assert np.allclose(ctl[ids.tolist().index(0)][:, 1], 0.95)
    ctl, ids, t = build_control(p["wrist_place_stand"], tgt)
    w = ctl[ids.tolist().index(21)]
    assert t == 30 and np.flatnonzero(w.sum(-1) != 0).tolist() == list(range(30, 50)) and np.allclose(w[30:50], tgt)


def test_absolute_preset_hint_refuses_a_preset_that_reads_the_target():
    r = absolute_preset_hint(load_registry().get("squat"))
    assert r.meta["t_contact"] == 40 and int(r.mask[:, 0].sum()) == 8
    with pytest.raises(AHError) as e:
        absolute_preset_hint(load_registry().get("press_table"))
    assert e.value.info.detail["reason"] == "preset_needs_target"


def test_bundle_impl_pin_routes_and_is_validated(monkeypatch):
    gen = DreamControlGenerator(impl="legacy")
    seen = []
    monkeypatch.setattr(gen, "_generic", lambda job, b, h: seen.append("generic") or {})
    monkeypatch.setattr(gen, "_legacy", lambda job, b, h: seen.append("legacy") or {})
    for b in ("punch", "press_stand"):
        gen.generate(GenerationJob(skill_id="x", variant="v", bundle=b, seed=0, k=1, target_gen_rb=(0.3, -0.15, 1.0)))
    assert seen == ["generic", "legacy"]
    doc = yaml.safe_load((REPO / "configs/motiongen/profiles.yaml").read_text())
    doc["bundles"]["punch"]["impl"] = "fast"
    with pytest.raises(ValueError, match="impl must be"):
        Profiles.model_validate(doc)


def _fake_hand(bundle: str, skill: str, variant: str) -> list[float]:
    j = GenerationJob(skill_id=skill, variant=variant, bundle=bundle, seed=0, k=1, target_gen_rb=(0.3, -0.15, 1.0))
    return [round(float(v), 4) for v in FakeGenerator().generate(j)["candidates"][0]["hand_pos_robot_base"]]


@pytest.mark.parametrize("sid", M14)
def test_api1_serves_each_skill_with_the_fake_generator(sid, tmp_path):
    gen = FakeGenerator()
    req = {"request_id": f"m14_{sid}", "skill_id": sid, "seed": 0, "num_candidates": 2,
           "options": {"out_dir": str(tmp_path)}}
    if sid != "squat":
        req["target"] = {"position": _fake_hand(sid, sid, load_catalogue().get(sid).motion.default_variant), **FRAME}
    res = generate_motion(req, models=LoadedModels(engine=None, generators={"dreamcontrol": gen}))
    assert res.state.value == "SUCCEEDED", (res.error, [c.rejection_reasons for c in res.candidates])
    job = gen.calls[-1]
    eff = load_catalogue().get(sid).motion.resolve()
    assert (job.bundle, job.text, job.preset) == (sid, eff.text, eff.preset)
    assert (job.target_gen_rb is None) == (sid == "squat")


def _runner():
    p = REPO / "scripts/orchestrator/m14_skills_run.py"
    spec = importlib.util.spec_from_file_location("m14_skills_run", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_runner_helpers():
    m = _runner()
    assert m.press_gap_y([(0.6, 0.0), (0.6, 0.3)], 0.6, -0.3, 0.3) == (-0.3, 0.3)
    palm = np.array([[0.4, 0.0, 1.10], [0.4, 0.0, 0.90], [0.45, 0.2, 0.88]])
    r = m.hand_contact(palm, 0.86, (0.42, 0.0), 0.05, 0.10)
    assert r["contact"] and r["contact_step"] == 1 and r["min_gap_m"] == 0.02 and r["xy_err_at_min_gap_m"] > 0.10
    s = m.summarize([{"skill": "punch", "k": 8, "adapter_valid": 5, "api1_state": "SUCCEEDED", "tracked": True,
                      "fell": False, "detector_success": False}])["punch"]
    assert s["adapter_valid"]["rate"] == 0.625 and s["survival"]["rate"] == 1.0 and s["detector"]["n"] == 0
    cfg = yaml.safe_load((REPO / "configs/orchestrator_m14_skills.yaml").read_text())
    assert set(cfg["skills"]) == set(M14) and cfg["seeds"] == [0, 1, 2]
