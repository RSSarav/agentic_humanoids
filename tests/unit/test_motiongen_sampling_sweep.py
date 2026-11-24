"""033.2 sweep dry-run (CPU, any env): scripts/motiongen/exp_latency_sweep.py end to end with a mocked sampler.

The mock returns motions whose right wrist reaches the hint with a respacing-dependent error and a sampling time
proportional to the number of denoising steps, so the selection rule, report and summary are exercised without a GPU.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def _load_script():
    spec = importlib.util.spec_from_file_location("exp_latency_sweep", REPO / "scripts/motiongen/exp_latency_sweep.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _MockSampler:
    ERR = {None: 0.010, "ddim100": 0.012, "ddim50": 0.040}
    STEPS = {None: 1000, "ddim100": 100, "ddim50": 50}

    def __init__(self):
        self.calls = []

    def sample(self, texts, hints, p, **_kw):
        from agentic_humanoids.motiongen.hints import denormalize_hint

        n = len(texts)
        self.calls.append((n, p.respacing, p.seed))
        habs = denormalize_hint(np.asarray(hints))                  # (n, 196, 22, 3)
        motion = np.zeros((n, 22, 3, 196), dtype=np.float32)
        motion[:, 21, 2, :] = -1.0                                   # wrist far behind except at the press frame
        for i in range(n):
            mask = np.abs(habs[i, :, 21]).sum(-1) != 0
            tgt = habs[i, np.argmax(mask), 21]
            motion[i, 21, :, 100] = tgt + np.array([self.ERR[p.respacing], 0.0, 0.0])
        return motion, {"sample_s": n * self.STEPS[p.respacing] / 1000.0, "load_s": 0.0}


class _MockEngine:
    def __init__(self):
        self.sampler = _MockSampler()


def test_sweep_dry_run_one_target(tmp_path):
    mod = _load_script()
    eng = _MockEngine()
    out = tmp_path / "sweep"
    s = mod.main(["--out", str(out), "--n-targets", "1", "--k", "2", "--respacings", "none", "ddim100", "ddim50",
                  "--variants", "default", "--no-latency", "--no-profile"], engine=eng)
    assert [c[1] for c in eng.sampler.calls] == [None, "ddim100", "ddim50"]      # one batch per config, K x targets
    assert all(c[0] == 2 for c in eng.sampler.calls)
    for f in ("results.csv", "summary.json", "report.md", "targets.json"):
        assert (out / f).exists(), f
    by = {c["config"]: c for c in s["configs"]}
    # the mock's wrist error grows with fewer steps (measured against the hint target at the most-forward frame)
    assert by["default/default"]["err_m"] < by["ddim100/default"]["err_m"] < by["ddim50/default"]["err_m"]
    assert by["ddim50/default"]["latency_s"] < by["ddim100/default"]["latency_s"] < by["default/default"]["latency_s"]
    # ddim50 is the fastest and within +2 cm of the default; the rule picks it, the >= 5x hypothesis passes too
    assert s["selection"]["go"] and s["selection"]["choice"] == "ddim50/default"
    assert s["hypothesis_pass"]
    assert json.loads((out / "summary.json").read_text())["selection"]["choice"] == "ddim50/default"
    # resumable: a second call samples nothing new
    eng2 = _MockEngine()
    mod.main(["--out", str(out), "--n-targets", "1", "--k", "2", "--respacings", "none", "ddim100", "ddim50",
              "--variants", "default", "--no-latency", "--no-profile"], engine=eng2)
    assert eng2.sampler.calls == []
