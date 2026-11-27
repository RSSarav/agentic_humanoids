"""033.2 full latency study (CPU): pure helpers, the report / selection rule on synthetic CSVs, the latency phase with a
stub engine (any env), and the batched-replay quality phase end to end through the real ``ButtonEngine.run`` and
``generate_motion`` with fake sampler / retargeter / refine (trajgen env only: it imports jax / isaac_utils)."""
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from agentic_humanoids.motiongen.latency_study import (QUALITY_FIELDS, aggregate_quality, config_sampling, parse_config,
                                                       pick_targets, request_row, select_fastest)

REPO = Path(__file__).resolve().parents[2]
TOL = {"max_delta_err_m": 0.02, "max_delta_infeasible": 0.10, "max_delta_fail_rate": 0.05, "max_rel_accel": 0.2,
       "max_rel_speed": 0.2, "min_speedup": 2.0, "hypothesis_speedup": 5.0}


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _script():
    return _load(REPO / "scripts/motiongen/latency_study.py", "latency_study_script")


# ------------------------------------------------------------------------------------------------ pure helpers
def test_parse_and_sampling():
    assert parse_config("1000/scaled") == (None, "scaled")
    assert config_sampling("ddim10/default")["guide_steps"] == {"steps": 10, "final_steps": 500, "final_t_below": 10}
    with pytest.raises(ValueError):
        parse_config("ddim50")
    with pytest.raises(ValueError):
        parse_config("ddim50/fast")


def test_pick_targets_fixed_seed_and_gate():
    box = {"x": [0.25, 0.35], "y": [-0.4, 0.0], "z": [0.9, 1.3]}
    a = pick_targets(5, box, 7, lambda p: p[1] < -0.1)
    b = pick_targets(5, box, 7, lambda p: p[1] < -0.1)
    assert np.array_equal(a, b) and (a[:, 1] < -0.1).all()
    with pytest.raises(RuntimeError):
        pick_targets(2, box, 0, lambda p: False, max_draws=10)


def test_request_row_failed_request_has_no_selection():
    res = {"request_id": "r", "state": "FAILED", "selected_index": None, "error": {"code": "NO_FEASIBLE_CANDIDATE"},
           "candidates": [{"index": 0, "valid": False, "rejection_reasons": ["ik:residual_above_tol", "refine_failed:X:y"],
                           "metrics": {"contact_error_pre_ik_m": 0.2}}]}
    r = request_row(res, config="c", target_index=1, seed=2)
    assert r["selected"] == -1 and np.isnan(r["err_pre_sel_m"]) and r["err_pre_best_m"] == 0.2
    assert json.loads(r["reasons"]) == {"ik:residual_above_tol": 1, "refine_failed": 1}
    assert r["error_code"] == "NO_FEASIBLE_CANDIDATE" and set(QUALITY_FIELDS) <= set(r)


def _q(err, infeas=0.1, success=1.0, accel=100.0, speed=0.2):
    return {"err_sel_med_m": err, "infeasible": infeas, "success": success, "accel_sel_med": accel, "speed_sel_med": speed}


def test_select_fastest_rules():
    lat = {"ref": {"sample_s_med": 180.0, "total_s_med": 250.0}, "a": {"sample_s_med": 60.0, "total_s_med": 130.0},
           "b": {"sample_s_med": 100.0, "total_s_med": 170.0}, "c": {"sample_s_med": 3.0, "total_s_med": 72.0}}
    # c is fastest but +3 cm -> excluded; a is eligible and 3x -> go
    q = {"ref": _q(0.08), "a": _q(0.095), "b": _q(0.08), "c": _q(0.11)}
    s = select_fastest(q, lat, "ref", TOL)
    assert (s["choice"], s["go"], s["speedup"], s["speedup_total"]) == ("a", True, 3.0, 1.92)
    assert not s["checks"]["c"]["err"] and not s["hypothesis_pass"]
    # only a 1.8x config is eligible -> no-go, the reference stays
    q2 = {"ref": _q(0.08), "b": _q(0.08), "a": _q(0.08, infeas=0.25), "c": _q(0.08, success=0.9)}
    s2 = select_fastest(q2, lat, "ref", TOL)
    assert (s2["choice"], s2["go"], s2["fastest_eligible"]) == ("ref", False, "b")
    assert not s2["checks"]["a"]["infeasible"] and not s2["checks"]["c"]["success"]
    # a config without a latency measurement is never chosen
    s3 = select_fastest({"ref": _q(0.08), "x": _q(0.07)}, {"ref": lat["ref"]}, "ref", TOL)
    assert s3["choice"] == "ref" and not s3["checks"]["x"]["latency"]
    # hypothesis: >= 5x within +2 cm / +10 pp passes even when the smoothness guard fails
    s4 = select_fastest({"ref": _q(0.08), "c": _q(0.09, accel=400.0)}, lat, "ref", TOL)
    assert s4["hypothesis_pass"] and s4["choice"] == "ref"


def test_aggregate_quality_failures_and_reasons():
    rows = [{"config": "a", "target_index": 0, "seed": 0, "state": "SUCCEEDED", "k": 4, "feasible_share": 0.75,
             "err_pre_sel_m": 0.05, "reasons": json.dumps({"ik:out_of_workspace": 1})},
            {"config": "a", "target_index": 1, "seed": 0, "state": "FAILED", "k": 4, "feasible_share": 0.0,
             "err_pre_sel_m": "nan", "reasons": json.dumps({"ik:out_of_workspace": 4})}]
    q = aggregate_quality(rows)["a"]
    assert q["success"] == 0.5 and q["err_sel_med_m"] == 0.05 and abs(q["infeasible"] - 0.625) < 1e-12
    assert q["reason_share"] == {"ik:out_of_workspace": 5 / 8}


def _write(p: Path, rows, fields):
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def test_report_on_synthetic_csvs(tmp_path):
    mod = _script()
    sc = mod.load_study_config()
    configs = ["1000/default", "ddim100/default", "ddim10/noburst"]
    err = {"1000/default": 0.08, "ddim100/default": 0.085, "ddim10/noburst": 0.13}
    samp = {"1000/default": 180.0, "ddim100/default": 60.0, "ddim10/noburst": 2.0}
    rng = np.random.default_rng(0)
    q, lat, batch = [], [], []
    for c in configs:
        for t in range(6):
            for s in range(3):
                row = {k: "" for k in QUALITY_FIELDS}
                row.update(config=c, kind="quality", target_index=t, seed=s, state="SUCCEEDED", k=8, n_feasible=8,
                           feasible_share=1.0, err_pre_sel_m=err[c] + 0.01 * rng.standard_normal(), err_pre_best_m=0.05,
                           err_pre_med_m=0.1, ik_corr_sel_m=err[c], err_post_sel_m=1e-6, score_sel=0.1, speed_sel=0.15,
                           accel_sel=100.0, reasons="{}")
                q.append(row)
        for t in range(2):
            lat.append({"config": c, "target_index": t, "seed": 0, "sample_s": samp[c], "retarget_s": 10.0,
                        "refine_s": 50.0, "import_s": 0.2, "ik_s": 1.0, "validate_s": 0.1, "rank_ms": 5.0,
                        "total_s": samp[c] + 62.0})
        batch.append({"config": c, "seed": 0, "s_per_sample": samp[c] / 20, "refine_iters_med": 900,
                      "total_guide_steps": 100})
    _write(tmp_path / "quality.csv", q, QUALITY_FIELDS)
    _write(tmp_path / "latency.csv", lat, list(lat[0]))
    _write(tmp_path / "batch.csv", batch, list(batch[0]))
    s = mod.phase_report(sc, tmp_path, "press_button_stand", configs)
    sel = s["selection_vs_reference"]
    assert sel["choice"] == "ddim100/default" and sel["go"] and sel["speedup"] == 3.0
    assert not sel["checks"]["ddim10/noburst"]["err"]
    d = s["paired_deltas"]["1000/default"]["ddim10/noburst"]["err_pre_sel_m"]
    assert d["n"] == 18 and d["lo"] > 0.03
    txt = (tmp_path / "report.md").read_text()
    assert "**GO** -> `ddim100/default`" in txt and "fail: err" in txt
    # 3.0x on the sampling stage, (180 + 62) / (60 + 62) = 1.98x on the whole request: both below the 5x hypothesis
    assert sel["speedup_total"] == 1.98 and sel["hypothesis_pass_total"] is False
    assert "sampling stage: **FAIL**" in txt and "whole request (`ddim100/default`, 1.98x): **FAIL**" in txt
    assert json.loads((tmp_path / "summary.json").read_text())["selection_vs_reference"]["choice"] == "ddim100/default"


def test_paired_savings_lists_every_pair():
    mod = _script()
    rows = [{"config": "today", "target_index": t, "seed": 0, "sample_s": 66.0, "total_s": tot}
            for t, tot in enumerate([138.0, 114.0, 110.0, 128.0])]
    rows += [{"config": "fast", "target_index": t, "seed": 0, "sample_s": 16.0, "total_s": tot}
             for t, tot in enumerate([64.0, 86.0, 72.0, ""])]  # last fast request has no total: dropped from total_s
    s = mod.paired_savings(rows, "today", "fast")
    assert s["sample_s"]["per_pair"] == [50.0] * 4 and s["sample_s"]["n"] == 4
    assert s["total_s"]["per_pair"] == [74.0, 28.0, 38.0] and s["total_s"]["median"] == 38.0
    assert s["total_s"]["n"] == 3 and abs(s["total_s"]["median_rel"] - 38.0 / 110.0) < 1e-9


# ------------------------------------------------------------------------------------------------ latency phase (stub)
def test_latency_phase_with_stub_engine_is_resumable(tmp_path):
    mod = _script()
    stub_mod = _load(REPO / "tests/unit/test_motiongen_pipeline_api.py", "stub_api")
    from agentic_humanoids.motiongen.api import LoadedModels

    eng = stub_mod.StubEngine()
    out = tmp_path / "study"
    argv = ["--out", str(out), "--phase", "targets", "latency", "--configs", "1000/default", "ddim10/noburst",
            "--n-targets", "2", "--k", "2", "--latency-n", "2"]
    mod.main(argv, models=LoadedModels(engine=eng))
    rows = list(csv.DictReader(open(out / "latency.csv")))
    assert eng.calls == 4 and len(rows) == 4
    assert {(r["config"], r["target_index"]) for r in rows} == {(c, str(t)) for c in ("1000/default", "ddim10/noburst")
                                                               for t in (0, 1)}
    assert all(r["kind"] == "latency" and r["k"] == "2" for r in rows)
    mod.main(argv, models=LoadedModels(engine=eng))
    assert eng.calls == 4                      # resumable: nothing re-run
    assert len(json.loads((out / "targets.json").read_text())["targets_robot_base"]) == 2


# ------------------------------------------------------------------------------------------------ quality phase (trajgen)
def _trajgen_or_skip():
    try:
        import agentic_humanoids.motiongen.upstream_adapted.button_refine  # noqa: F401  (jax, isaac_utils)
        import pytorch_kinematics  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"trajgen env only ({type(exc).__name__})")


class _FakeSampler:
    def __init__(self, ckpt):
        self.checkpoint = ckpt
        self.calls = []

    def sample(self, texts, hints, p, **_kw):
        self.calls.append((len(texts), p.respacing, p.seed, p.guide_steps.final_steps))
        return np.zeros((len(texts), 22, 3, 196), np.float32), {"load_s": 0.0, "sample_s": 0.01 * len(texts),
                                                                 "chunk_size": len(texts), "n_chunks": 1}


class _FakeRetargeter:
    def __init__(self, chain):
        self.chain = chain

    def retarget(self, motion, hint_abs, variant, postprocess=None):
        from agentic_humanoids.motiongen.upstream_adapted.button_retarget import RetargetOut

        T = 195
        return [RetargetOut(np.zeros((T, 3)), np.tile([1.0, 0, 0, 0], (T, 1)), np.zeros((T, 27)), np.zeros(3), 60)
                for _ in range(len(motion))]


def test_quality_phase_batched_replay_end_to_end(tmp_path):
    _trajgen_or_skip()
    import pytorch_kinematics as pk2

    from agentic_humanoids.motiongen.config import load_config, resolve_path
    from agentic_humanoids.motiongen.registry import load_registry

    mod = _script()
    stub_mod = _load(REPO / "tests/unit/test_motiongen_pipeline_api.py", "stub_api")
    ck = tmp_path / "ckpt.pt"
    ck.write_bytes(b"stub")
    cfg_over = {"paths": {"checkpoint": str(ck)}}
    cfg = load_config(cfg_over)

    class Eng:
        pass

    eng = Eng()
    eng.cfg, eng.registry = cfg, load_registry()
    eng.sampler = _FakeSampler(ck)
    eng.retargeter = _FakeRetargeter(pk2.build_chain_from_urdf(open(resolve_path(cfg["paths"]["g1_urdf"])).read()))
    refine_calls = []

    def fake_refine(chain, joints_list, grab_list, cfg_, device="cuda:0"):
        refine_calls.append(len(joints_list))
        out = []
        for i, _ in enumerate(joints_list):
            c = stub_mod._synthetic(i % 2, 0)
            out.append({"joints": c["q27"], "root_pos": c["root_pos"], "root_quat": c["root_quat_wxyz"], "grab_idx": 70,
                        "press_t": 70, "press_end": 80, "n_iters": 100 + i, "final_cost": 0.01, "opt_s": 0.0})
        return out

    out = tmp_path / "study"
    argv = ["--out", str(out), "--phase", "targets", "quality", "report", "--configs", "1000/default", "ddim10/noburst",
            "--seeds", "0", "--n-targets", "2", "--k", "2"]
    mod.main(argv, engine=eng, refine_fn=fake_refine, cfg_override=cfg_over)
    # one sampler call and one batched refine per (config, seed), covering all targets x K
    assert eng.sampler.calls == [(4, None, 0, 500), (4, "ddim10", 0, 10)]
    assert refine_calls == [4, 4]
    rows = list(csv.DictReader(open(out / "quality.csv")))
    assert len(rows) == 4 and all(r["state"] == "SUCCEEDED" and r["k"] == "2" for r in rows), rows
    assert {r["n_denoise_steps"] for r in rows} == {"1000", "10"}
    assert all(float(r["err_post_sel_m"]) < 0.005 for r in rows)           # the 130 IK post-pass ran on the replay
    res = json.loads((out / "requests" / "ddim10-noburst_t01_s0" / "result.json").read_text())
    assert res["provenance"]["extra"]["sampling"]["respacing"] == "ddim10"
    b = list(csv.DictReader(open(out / "batch.csv")))
    assert [r["n_samples"] for r in b] == ["4", "4"] and [r["n_refined"] for r in b] == ["4", "4"]
    # resumable: a second call samples nothing
    eng.sampler.calls.clear()
    mod.main(argv, engine=eng, refine_fn=fake_refine, cfg_override=cfg_over)
    assert eng.sampler.calls == []
