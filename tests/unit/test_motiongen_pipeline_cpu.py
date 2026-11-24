"""CPU-only checks of the button pipeline's request validation (no model is loaded)."""
import pytest

pytest.importorskip("torch")
from agentic_humanoids.common.errors import AHError, ErrorCode  # noqa: E402


@pytest.fixture(scope="module")
def engine():
    from agentic_humanoids.motiongen.pipelines.button import ButtonEngine
    # lazy: neither sampler nor retargeter is built. Identity hint map for the walk-up skill, so the target
    # (1.0, -1.0, 0.0) below maps to a hint whose coordinates sum to 0 (upstream would silently drop it).
    return ButtonEngine({"hint_frame": {"per_skill": {"press_button": {"offset_xyz": [0.0, 0.0, 0.0]}}}})


@pytest.mark.parametrize("kw", [dict(variant="fly"), dict(num_candidates=33), dict(num_candidates=0),
                                dict(frame="mars"), dict(frame="world"), dict(params={"respacing": "bogus"}),
                                dict(target=(float("nan"), 0, 1)), dict(target=(1.0, -1.0, 0.0))])
def test_bad_requests_raise_invalid_request_before_any_model_load(engine, kw):
    args = dict(target=(1.2, -0.15, 1.15), frame="robot_base", variant="approach", num_candidates=8, params=None)
    args.update(kw)
    with pytest.raises(AHError) as e:
        engine.run(args["target"], args["frame"], args["variant"], 0, args["num_candidates"], params=args["params"])
    assert e.value.code is ErrorCode.INVALID_REQUEST
    assert engine._sampler is None and engine._retargeter is None


def test_pipeline_ids_resolve_to_callables():
    import importlib
    from agentic_humanoids.motiongen.pipelines import PIPELINE_IDS
    for mod, fn in PIPELINE_IDS.values():
        assert callable(getattr(importlib.import_module(mod), fn))


def test_stage_hook_can_cancel_before_sampling():
    from agentic_humanoids.motiongen.pipelines.button import ButtonEngine

    class Sampler:
        called = False

        def sample(self, *a, **k):
            Sampler.called = True
            raise AssertionError("must not sample")

    seen = []

    def hook(name):
        seen.append(name)
        raise RuntimeError("cancelled")

    eng = ButtonEngine(sampler=Sampler())
    with pytest.raises(RuntimeError, match="cancelled"):
        eng.run((0.3, -0.15, 1.0), "robot_base", "stand", 0, 2, stage_hook=hook)
    assert seen == ["sample:start"] and not Sampler.called
