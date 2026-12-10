"""M12: a second generator plugs into API-1 through the registry and a profiles.yaml bundle, without touching
``api._post``; the registered ``kimodo`` stub fails with a structured ``not_implemented`` error (CPU, any env).

    CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python -m pytest -q -o addopts="" tests/unit/test_generator_registry.py
"""

from __future__ import annotations

import inspect
import re

import pytest
import yaml

from agentic_humanoids.common.errors import AHError
from agentic_humanoids.common.runs import repo_root
from agentic_humanoids.motiongen import api
from agentic_humanoids.motiongen.api import LoadedModels, generate_motion
from agentic_humanoids.motiongen.generators import (
    _GENERATORS,
    GenerationJob,
    MotionGenerator,
    get_generator,
    register_generator,
    registered_generators,
)
from agentic_humanoids.motiongen.generators.fake import FakeGenerator
from agentic_humanoids.motiongen.generators.kimodo import NEEDED, NOT_IMPLEMENTED, KimodoGenerator
from agentic_humanoids.motiongen.profiles import default_profiles_path

FRAME = {"frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}
SKILL, VARIANT, BUNDLE = "press_button_stand", "stand", "press_stand"


class Echo(FakeGenerator):
    """A second generator: the fake motions under another name."""

    name = "echo"


def _fake_hand() -> list[float]:
    """Where the fake clip's right hand is at contact (robot_base): a target the IK post-pass reaches exactly."""
    j = GenerationJob(skill_id=SKILL, variant=VARIANT, bundle=BUNDLE, seed=0, k=1, target_gen_rb=(0.3, -0.15, 1.0))
    return [round(float(v), 4) for v in FakeGenerator().generate(j)["candidates"][0]["hand_pos_robot_base"]]


def _req(tmp_path, rid: str) -> dict:
    return {"request_id": rid, "skill_id": SKILL, "seed": 0, "num_candidates": 2,
            "target": {"position": _fake_hand(), **FRAME}, "options": {"out_dir": str(tmp_path), "mode": "live"}}


@pytest.fixture
def bundle_generator(tmp_path, monkeypatch):
    """Point the press_stand bundle at another generator name by editing a copy of profiles.yaml (data only)."""
    import agentic_humanoids.motiongen.profiles as P

    def use(name: str) -> None:
        prof = yaml.safe_load(default_profiles_path().read_text())
        prof["bundles"][BUNDLE]["generator"] = name
        path = tmp_path / f"profiles_{name}.yaml"
        path.write_text(yaml.safe_dump(prof, sort_keys=False))
        monkeypatch.setattr(P, "default_profiles_path", lambda: path)

    return use


def test_kimodo_is_registered_and_is_a_motion_generator():
    assert {"dreamcontrol", "fake", "kimodo"} <= set(registered_generators())
    g = get_generator("kimodo")
    assert isinstance(g, KimodoGenerator) and isinstance(g, MotionGenerator) and g.name == "kimodo"
    caps = g.caps()
    assert (caps.max_frames, caps.fps, caps.text_only, caps.spatial_constraints, caps.joints) == (0, 0.0, False, False,
                                                                                                  "unknown")


@pytest.mark.parametrize("call", ["generate", "load"])
def test_kimodo_stub_raises_a_structured_not_implemented_error(call):
    g = KimodoGenerator()
    job = GenerationJob(skill_id=SKILL, variant=VARIANT, bundle=BUNDLE, seed=0, k=2, text="a person waves")
    with pytest.raises(AHError) as e:
        g.generate(job) if call == "generate" else g.load()
    info = e.value.info
    assert info.code.value == "GENERATION_FAILED" and info.retryable is False and info.stage == "generate"
    assert info.detail["reason"] == NOT_IMPLEMENTED and info.detail["generator"] == "kimodo"
    assert set(info.detail["needed"]) == {"repo_or_api", "output_layout", "retarget"}
    assert info.model_dump_json()                       # JSON-able: it can cross the API-1 service boundary
    if call == "generate":
        assert (info.detail["skill_id"], info.detail["bundle"]) == (SKILL, BUNDLE) and g.calls == [job]


def test_a_bundle_naming_kimodo_fails_cleanly_through_api1(bundle_generator, tmp_path):
    """generate_motion builds the stub from the registry (models has no generator override) and returns FAILED."""
    bundle_generator("kimodo")
    res = generate_motion(_req(tmp_path, "k1"), models=LoadedModels(engine=None))
    assert res.state.value == "FAILED" and res.error.code.value == "GENERATION_FAILED"
    assert res.error.detail["reason"] == NOT_IMPLEMENTED and res.error.retryable is False
    assert res.error.detail["bundle"] == BUNDLE and res.candidates == [] and res.motion_path is None


def test_a_second_generator_plugs_in_without_touching_api_post(bundle_generator, tmp_path):
    """register_generator + a bundle that names it: the whole API-1 post (import, IK, validation, ranking) runs on it."""
    register_generator("echo", lambda models=None, cfg=None: Echo())
    try:
        bundle_generator("echo")
        res = generate_motion(_req(tmp_path, "e1"), models=LoadedModels(engine=None))
    finally:
        _GENERATORS.pop("echo")
    assert res.state.value == "SUCCEEDED", (res.error, [c.rejection_reasons for c in res.candidates])
    ex = res.provenance.extra
    assert (ex["generator"]["name"], ex["bundle"], ex["source"]) == ("echo", BUNDLE, "live")
    assert res.provenance.model_shas == {"echo": "fake"}
    assert res.selected_index is not None and res.motion_path
    # nothing generator-specific in api: _post has no string naming a generator, and api.py never names the new ones
    names = "|".join(registered_generators() + ["echo"])
    assert not re.search(rf"[\"']({names})[\"']", inspect.getsource(api._post))
    assert not re.search(r"kimodo|echo", inspect.getsource(api), re.IGNORECASE)


def test_docs_list_exactly_what_is_needed_from_kimodo():
    """docs/modules/motiongen.md lists the same NEEDED keys as the stub's error detail."""
    doc = (repo_root() / "docs" / "modules" / "motiongen.md").read_text()
    sec = doc.split("## Kimodo generator (M12)", 1)[1].split("\n## ", 1)[0]
    assert set(re.findall(r"^\| `(\w+)` \|", sec, re.MULTILINE)) == set(NEEDED)
