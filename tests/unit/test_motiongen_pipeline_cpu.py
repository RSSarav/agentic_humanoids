"""CPU-only checks of the button pipeline's request validation (no model is loaded)."""
import pytest

pytest.importorskip("torch")
from agentic_humanoids.common.errors import AHError, ErrorCode  # noqa: E402


@pytest.fixture(scope="module")
def engine():
    from agentic_humanoids.motiongen.pipelines.button import ButtonEngine
    # lazy: neither sampler nor retargeter is built. Identity hint map for the walk-up skill, so the target
    # (1.0, -1.0, 0.0) below maps to a hint whose coordinates sum to 0 (upstream would silently drop it).
    return ButtonEngine({"hint_frame": {"per_skill": {"press_button": {"profile": "identity", "offset_xyz": [0.0, 0.0, 0.0]}}}})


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


def test_profile_pipelines_resolve_to_callables():
    """Every pipeline of profiles.yaml (the M2 routing table) names bundles whose profiles and generator resolve."""
    from agentic_humanoids.motiongen.generators import registered_generators
    from agentic_humanoids.motiongen.profiles import KINDS, load_profiles, registered, resolve

    prof = load_profiles()
    assert set(prof.pipelines) == {"button_approach", "button_stand", "pick_side", "pick_top", "pick_ground", "free",
                                   "squat", "punch", "press_table", "place_generated"}   # + M14 data-only skills
    for entry in prof.pipelines.values():
        for bname in entry.variants.values():
            b = prof.bundles[bname]
            assert b.generator in registered_generators()
            assert b.contact_rule in registered("contact_rule")      # the rules import JAX (trajgen env): name only
            for kind in KINDS:
                name = entry.reach if kind == "reach" else getattr(b, kind, None)
                if kind in ("filter", "contact_rule") or name is None:
                    continue
                assert callable(resolve(kind, name)), (bname, kind, name)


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


def _stub_module(name, **attrs):
    import types

    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    return m


def test_hint_meta_and_provenance_record_clipping(monkeypatch, tmp_path):
    """meta.hint and every candidate's provenance carry hint_frame's ``clipped`` flag. CPU: the sampler, the retargeter
    and the trajgen-only retarget/refine modules are stubbed, so the real ``ButtonEngine.run`` assembles both."""
    import sys

    import numpy as np

    from agentic_humanoids.motiongen.pipelines.button import ButtonEngine

    T, grab = 60, 30
    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"stub checkpoint")

    class Sampler:
        checkpoint = ckpt

        def sample(self, texts, hints, p, progress=False):
            return np.zeros((len(texts), 1)), {"load_s": 0.0}

    class Out:
        reject_reason, grab_idx, hit_pos = None, grab, np.zeros(3)
        joints, global_position = np.zeros((T, 27)), np.zeros((T, 3))
        global_orientation = np.tile([1.0, 0.0, 0.0, 0.0], (T, 1))

    class Retargeter:
        chain = None

        def retarget(self, motion, hints, variant):
            return [Out() for _ in range(len(motion))]

    def refine_approach(chain, pos, quat, joints, grab_idx, cfg):
        return {"joints": joints, "root_pos": pos, "root_quat": quat, "grab_idx": grab_idx, "press_end": grab_idx + 10,
                "n_iters": 0}

    pkg = "agentic_humanoids.motiongen.upstream_adapted"
    monkeypatch.setitem(sys.modules, f"{pkg}.button_refine", _stub_module(
        f"{pkg}.button_refine", refine_approach=refine_approach, refine_stand=None, refine_stand_batch=None))
    monkeypatch.setitem(sys.modules, f"{pkg}.button_retarget", _stub_module(
        f"{pkg}.button_retarget", JOINT_NAMES_27=[f"j{i}" for i in range(27)],
        right_hand_fk=lambda chain, q27, root_pos, root_quat: np.zeros((len(q27), 3))))
    eng = ButtonEngine(sampler=Sampler())          # default config: walk-up = the 031.2 set's map with hint_clip
    eng._retargeter = Retargeter()
    inside = eng.run((1.6, -0.15, 1.0), "robot_base", "approach", 0, 2)
    assert inside["meta"]["hint"]["clipped"] is False
    assert [c["provenance"]["clipped"] for c in inside["candidates"]] == [False, False]
    far = eng.run((2.0, -0.15, 1.0), "robot_base", "approach", 0, 2)          # hint beyond the measured range
    h = far["meta"]["hint"]
    assert h["clipped"] is True and [c["provenance"]["clipped"] for c in far["candidates"]] == [True, True]
    # in_box / extrapolation describe the clipped hint that was sent, so only `clipped` shows the move
    assert h["in_box"] is True and h["extrapolation"] is False and h["box_distance_m"] == 0.0
    assert np.allclose(h["hml3d"], [-0.183, 1.181, 1.72], atol=1e-3)
