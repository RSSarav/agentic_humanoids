"""M2 generator interface: registry, FakeGenerator, DreamControlGenerator request checks (CPU, any env)."""

from __future__ import annotations

import numpy as np
import pytest

from agentic_humanoids.common.errors import AHError
from agentic_humanoids.motiongen.generators import get_generator, register_generator, registered_generators
from agentic_humanoids.motiongen.generators import _GENERATORS
from agentic_humanoids.motiongen.generators.base import CANDIDATE_KEYS, GenerationJob, MotionGenerator, check_run
from agentic_humanoids.motiongen.generators.dreamcontrol import DreamControlGenerator
from agentic_humanoids.motiongen.generators.fake import FakeGenerator


def _job(**kw) -> GenerationJob:
    base = dict(skill_id="press_button_stand", variant="stand", bundle="press_stand", seed=0, k=3,
                text="a person stands in place, presses elevator button", preset="wrist_press_stand",
                target_gen_rb=(0.3, -0.15, 1.0))
    base.update(kw)
    return GenerationJob(**base)


def test_registry_builtins_and_a_second_generator_plugs_in():
    assert {"dreamcontrol", "fake"} <= set(registered_generators())

    class Echo(FakeGenerator):
        name = "echo"

    register_generator("echo", lambda models=None, cfg=None: Echo(num_frames=30))
    try:
        g = get_generator("echo")
        assert isinstance(g, MotionGenerator) and g.name == "echo" and g.caps().max_frames == 30
        with pytest.raises(ValueError, match="already registered"):
            register_generator("echo", Echo)
    finally:
        _GENERATORS.pop("echo")
    with pytest.raises(KeyError, match="not registered"):
        get_generator("echo")


@pytest.mark.parametrize("job", [
    _job(),
    _job(skill_id="pick_side_table", bundle="pick_side_stand", preset="wrist_lift_stand", target_gen_rb=(0.3, -0.15, 0.9)),
    _job(skill_id="pick_ground", variant="approach", bundle="pick_ground", preset="wrist_ground_pick",
         target_gen_rb=(0.7, -0.15, 0.3)),
])
def test_fake_generator_output_is_a_valid_run(job):
    seen: list[str] = []
    run = FakeGenerator().generate(job, stage_hook=seen.append)
    assert check_run(run) == [] and seen == ["sample:start", "retarget:start", "refine:start"]
    assert len(run["candidates"]) == job.k and all(set(CANDIDATE_KEYS) <= set(c) for c in run["candidates"])
    c0, c1 = run["candidates"][:2]
    assert not np.array_equal(c0["q27"], c1["q27"])                  # candidates differ
    assert c0["provenance"]["preset"] == job.preset and c0["provenance"]["bundle"] == job.bundle
    assert ("contact_end" in c0) == job.bundle.startswith("pick")     # pick bundles carry the pick fields


def test_fake_contact_frame_follows_the_preset():
    """The constraint preset's t_contact (generator frames) drives the fake contact frame."""
    g = FakeGenerator(num_frames=196)
    assert g.contact_frame(_job(preset="wrist_lift_stand"))[0] == 30                     # const 30
    near = g.contact_frame(_job(skill_id="pick_ground", bundle="pick_ground", preset="wrist_ground_pick",
                                target_gen_rb=(0.6, -0.15, 0.3)))
    far = g.contact_frame(_job(skill_id="pick_ground", bundle="pick_ground", preset="wrist_ground_pick",
                               target_gen_rb=(0.9, -0.15, 0.3)))
    assert far[1] > near[1]                                       # affine on the forward coordinate
    assert g.contact_frame(_job(preset=None))[1] is None
    assert FakeGenerator().num_frames == 196                      # default = the DreamControl clip (importer phases)


def test_dreamcontrol_generator_checks_before_models():
    gen = DreamControlGenerator()
    assert gen.impl == "legacy" and gen.caps().max_frames == 196
    with pytest.raises(AHError) as e:
        gen.generate(_job(bundle="nope"))
    assert e.value.code.value == "INVALID_REQUEST"
    with pytest.raises(AHError) as e:
        gen.generate(_job(target_gen_rb=None))
    assert e.value.info.detail["reason"] == "target_required"
    with pytest.raises(ValueError):
        DreamControlGenerator(impl="fast")
