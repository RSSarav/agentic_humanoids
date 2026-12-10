"""M2: DreamControlGenerator ``generic`` (profile-driven) == ``legacy`` (pre-M2 ButtonEngine / PickEngine), on CPU.

Both implementations run on the SAME warm-model stand-ins: a sampler that returns stored OmniControl samples
(``Pick_sim/results.npy``) and a retargeter whose JAX solve is replaced by stored solve outputs (the shipped DreamControl
retarget pickles); everything after the solve is real code (contact rules, walk-up and pick refines, FK, candidate
assembly), except the stand press refine, which needs a GPU Adam loop and is replaced by a deterministic CPU function
in BOTH paths. Every candidate field and the run meta must match exactly (timings excluded). The GPU twin with real
sampling and solving is ``tests/gpu/test_generator_parity.py``.

trajgen env only (torch, pytorch_kinematics, jax to unpickle); skipped elsewhere or without the DreamControl submodule.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pytorch_kinematics")
pytest.importorskip("jaxlie")

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "submodules" / "DreamControl" / "TrajGen" / "sample"
if not (SAMPLE / "Pick_sim1").is_dir():
    pytest.skip("DreamControl submodule (TrajGen/sample) not present", allow_module_level=True)

from agentic_humanoids.motiongen.config import load_config, resolve_path  # noqa: E402
from agentic_humanoids.motiongen.generators.base import GenerationJob, check_run  # noqa: E402
from agentic_humanoids.motiongen.generators.dreamcontrol import DreamControlGenerator  # noqa: E402
from agentic_humanoids.motiongen.profiles import load_profiles  # noqa: E402
from agentic_humanoids.skills import load_catalogue  # noqa: E402

K = 4
TIMING_KEYS = {"refine_s"}


def _pickles() -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    out = []
    for folder in ("Pick_sim1", "Button_Press_sim1", "Ground_Pick_sim1"):
        for p in sorted((SAMPLE / folder).glob("*.pkl"))[:2]:
            if not p.stem.isdigit():
                continue
            with open(p, "rb") as f:
                d = pickle.load(f)
            se3 = d["global_pose"]
            out.append((np.asarray(se3.translation(), np.float32), np.asarray(se3.rotation().wxyz, np.float32),
                        np.asarray(d["joints"], np.float32)))
    return out


class StoredSampler:
    """Returns stored OmniControl samples (first K of Pick_sim/results.npy) whatever the prompt / hint."""

    def __init__(self, ckpt: Path):
        self.checkpoint = ckpt
        self.motion = np.asarray(np.load(SAMPLE / "Pick_sim" / "results.npy", allow_pickle=True).item()["motion"])
        self.calls: list[int] = []

    def sample(self, texts, hints, p, progress=False):
        self.calls.append(len(texts))
        return self.motion[: len(texts)].copy(), {"load_s": 0.0}


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    import pytorch_kinematics as pk2

    from agentic_humanoids.motiongen.api import LoadedModels
    from agentic_humanoids.motiongen.pipelines.button import ButtonEngine
    from agentic_humanoids.motiongen.upstream_adapted.button_retarget import ButtonRetargeter

    ckpt = tmp_path_factory.mktemp("ckpt") / "model.pt"
    ckpt.write_bytes(b"stub checkpoint")
    cfg = load_config()
    stored = _pickles()

    rt = ButtonRetargeter.__new__(ButtonRetargeter)          # no URDF/JAX load: the solve is replaced below
    rt.cfg, rt.rc = cfg, cfg["retarget"]
    rt.chain = pk2.build_chain_from_urdf(open(resolve_path(cfg["paths"]["g1_urdf"])).read())

    def solve(motion_xyz, hint_abs, weights):
        for i in range(len(motion_xyz)):
            gp, go, jt = stored[i % len(stored)]
            yield i, torch.tensor(gp).float().clone(), torch.tensor(go).float().clone(), torch.tensor(jt).float(), 0.0

    rt.solve = solve
    eng = ButtonEngine(cfg, sampler=StoredSampler(ckpt))
    eng._retargeter = rt
    return LoadedModels(engine=eng)


@pytest.fixture(autouse=True)
def cpu_stand_refine(monkeypatch):
    """The stand press refine is a GPU Adam loop: replace it (in both paths) by a deterministic CPU function."""
    from agentic_humanoids.motiongen.upstream_adapted import button_refine as br

    def one(chain, joints, grab_idx, cfg, device="cpu", shift=(0.0, 0.0, 0.0)):
        j = np.asarray(joints, np.float32)
        jn = np.concatenate([np.repeat(j[:1], 20, axis=0), j * np.float32(0.5)], axis=0)
        T = len(jn)
        return {"joints": jn, "root_pos": np.zeros((T, 3), np.float32),
                "root_quat": np.tile(np.float32([1, 0, 0, 0]), (T, 1)), "grab_idx": int(grab_idx) + 20,
                "press_t": int(grab_idx) + 20, "press_end": min(int(grab_idx) + 30, T), "n_iters": 7}

    monkeypatch.setattr(br, "refine_stand", one)
    monkeypatch.setattr(br, "refine_stand_batch", lambda chain, jl, gl, cfg, device="cpu": [
        one(chain, j, g, cfg) if k % 3 else {"reject": "refine_cost_too_high"} for k, (j, g) in enumerate(zip(jl, gl))])


def _job(skill: str, variant: str, bundle: str, target) -> GenerationJob:
    eff = load_catalogue().get(skill).motion.resolve(variant)
    return GenerationJob(skill_id=skill, variant=variant, bundle=bundle, seed=3, k=K, text=eff.text, preset=eff.preset,
                         target_gen_rb=tuple(float(v) for v in target), sampling={"respacing": "ddim100"})


def _eq(a, b, path: str) -> None:
    if isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b), f"{path}: keys {list(a)} != {list(b)}"
        for k in a:
            if k not in TIMING_KEYS:
                _eq(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), f"{path}: {a!r} != {b!r}"
        for i, (x, y) in enumerate(zip(a, b)):
            _eq(x, y, f"{path}[{i}]")
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b), f"{path}: arrays differ"
    else:
        assert type(a) is type(b) and a == b, f"{path}: {a!r} != {b!r}"


CASES = [("press_button", "approach", "press_approach", (1.6, -0.15, 1.0)),
         ("press_button_stand", "stand", "press_stand", (0.30, -0.15, 1.0)),
         ("pick_side_table", "stand", "pick_side_stand", (0.30, -0.15, 0.92)),
         ("pick_side_table", "approach", "pick_side_approach", (1.0, -0.15, 0.92)),
         ("pick_top_table", "stand", "pick_top_stand", (0.30, -0.15, 0.92)),
         ("pick_ground", "approach", "pick_ground", (0.70, -0.15, 0.30))]


@pytest.mark.parametrize("skill,variant,bundle,target", CASES, ids=[c[2] for c in CASES])
def test_generic_equals_legacy(models, skill, variant, bundle, target):
    job = _job(skill, variant, bundle, target)
    assert load_profiles().bundles[bundle] is not None
    stages_l: list[str] = []
    stages_g: list[str] = []
    legacy = DreamControlGenerator(models=models, impl="legacy").generate(job, stage_hook=stages_l.append)
    generic = DreamControlGenerator(models=models, impl="generic").generate(job, stage_hook=stages_g.append)
    assert check_run(legacy) == [] and check_run(generic) == []
    assert stages_g == stages_l, (stages_l, stages_g)
    meta_g = {k: v for k, v in generic["meta"].items() if k != "generator"}
    _eq(legacy["meta"], meta_g, f"{bundle}.meta")
    assert generic["meta"]["generator"] == {"name": "dreamcontrol", "impl": "generic", "bundle": bundle}
    assert len(legacy["candidates"]) == K
    for i, (a, b) in enumerate(zip(legacy["candidates"], generic["candidates"])):
        _eq(a, b, f"{bundle}.cand[{i}]")
    # the comparison is not vacuous: real refines ran and at least one candidate carries reasons or a refine
    assert any(c["refined"] for c in legacy["candidates"]) or any(c["reject_reasons"] for c in legacy["candidates"])


def test_catalogue_variant_equals_pick_profile_spec():
    """The generic path takes prompt / preset / hint box from the catalogue variant; legacy from pick.yaml's profile
    (profile_spec). They must agree for every pick bundle."""
    from agentic_humanoids.motiongen.pick.config import profile_spec
    from agentic_humanoids.motiongen.registry import load_registry

    gen = DreamControlGenerator(impl="generic")
    for skill, variant, bundle, _ in CASES:
        b = load_profiles().bundles[bundle]
        if b.pick_profile is None:
            continue
        mine = gen._spec(_job(skill, variant, bundle, (0.3, -0.15, 0.9)), b)
        old = profile_spec(load_registry().get(skill), b.pick_profile)
        for k in ("text_prompt", "hint_template", "hint_box_hml", "variant"):
            assert getattr(mine, k) == getattr(old, k), (bundle, k, getattr(mine, k), getattr(old, k))
