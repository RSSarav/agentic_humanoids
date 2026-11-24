"""GPU tests for the in-process sampler (032.2) and sampling parameters (033.1). Run in .envs/trajgen.

    CUDA_VISIBLE_DEVICES=8 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1 \
      .envs/trajgen/bin/python -m pytest tests/gpu/test_motiongen_sampler.py -m gpu -x -q

The equivalence test compares against ``runs/motiongen/ref_n4_s10`` produced by the *unmodified* upstream
``sample.generate`` (``scripts/motiongen/ref_generate.py``); create it first (about 4 min).
"""
import json
import time
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = [pytest.mark.gpu, pytest.mark.slow]

REPO = Path(__file__).resolve().parents[2]
REF = REPO / "runs/motiongen/ref_n4_s10"
OUT = REPO / "runs/motiongen/sampler_tests"


@pytest.fixture(scope="module")
def sampler():
    from agentic_humanoids.motiongen.sampler import OmniControlSampler
    return OmniControlSampler()


@pytest.fixture(scope="module")
def ref():
    if not (REF / "results.npy").exists():
        pytest.skip("run scripts/motiongen/ref_generate.py first")
    d = np.load(REF / "results.npy", allow_pickle=True).item()
    return d, np.load(REF / "ref_hints.npy").astype(np.float32)


def test_equivalence_with_upstream_cli(sampler, ref):
    """Same seed/hints as the upstream CLI (N=4, 1000 steps): max |diff| <= 1e-5 m."""
    from agentic_humanoids.motiongen.sampling import SamplingParams
    d, hints = ref
    t0 = time.time()
    motion, tim = sampler.sample(d["text"], hints, SamplingParams(seed=10, num_candidates=4))
    wall = time.time() - t0
    diff = float(np.abs(motion - d["motion"]).max())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "equivalence.json").write_text(json.dumps({"max_abs_diff_m": diff, "wall_s": wall, **{
        k: v for k, v in tim.items() if k != "effective"}}, indent=1))
    assert motion.shape == d["motion"].shape == (4, 22, 3, 196)
    assert diff <= 1e-5, diff
    assert tim["load_s"] > 0.0          # first call reports the one-off load


def test_second_call_reuses_model_and_is_deterministic(sampler, ref):
    """ddim50: load_s == 0 on later calls, same seed -> identical, other seed -> different; checkpoint not re-read."""
    from agentic_humanoids.motiongen.sampling import SamplingParams
    d, hints = ref
    texts, h = d["text"][:2], hints[:2]
    p = SamplingParams(seed=1, respacing="ddim50")
    opened = []
    real_load = torch.load
    torch.load = lambda *a, **k: opened.append(a) or real_load(*a, **k)    # file-access spy
    try:
        a, ta = sampler.sample(texts, h, p)
        b, tb = sampler.sample(texts, h, p)
        c, _ = sampler.sample(texts, h, SamplingParams(seed=2, respacing="ddim50"))
    finally:
        torch.load = real_load
    assert ta["load_s"] == 0.0 and tb["load_s"] == 0.0 and not opened
    assert np.array_equal(a, b)
    assert np.abs(a - c).max() > 1e-3
    (OUT / "second_call.json").write_text(json.dumps({"sample_s_first": ta["sample_s"], "sample_s_second": tb["sample_s"]}))


def test_guidance_spy_and_respacing(sampler, ref):
    """guidance_scale=None -> scale 20/num_keyframes; 0.3 -> every guide call uses 0.3; ddim50 -> 50 steps."""
    from agentic_humanoids.motiongen.sampling import SamplingParams
    d, hints = ref
    texts, h = d["text"][:1], hints[:1]
    n_key = int((h[0].reshape(196, 22, 3).sum(-1) != 0).sum(0).max())
    tr0, tr1 = [], []
    sampler.sample(texts, h, SamplingParams(seed=0, respacing="ddim50"), trace=tr0)
    sampler.sample(texts, h, SamplingParams(seed=0, respacing="ddim50", guidance_scale=0.3), trace=tr1)
    assert len(tr0) == len(tr1) == 50
    assert all(abs(s - 20.0 / n_key) < 1e-6 for _, _, s in tr0)
    assert all(abs(s - 0.3) < 1e-6 for _, _, s in tr1)
    assert all(n == (500 if t < 10 else 10) for t, n, _ in tr0)
    (OUT / "effective_params.json").write_text(json.dumps({"n_keyframes": n_key, "scale_default": tr0[0][2],
                                                            "scale_override": tr1[0][2], "n_steps": len(tr0),
                                                            "guide_steps_by_t": {str(t): n for t, n, _ in tr0[:12]}}))
