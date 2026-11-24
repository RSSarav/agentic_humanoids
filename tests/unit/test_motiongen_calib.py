"""031.2 hint -> robot-hand calibration: fit code, grouped CV, calibration-set loader switch (031.1 round trip), and a CPU
dry run of scripts/motiongen/calib_study.py with a fake engine (no GPU, any env)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from agentic_humanoids.motiongen import calibration as cal
from agentic_humanoids.motiongen.config import load_config, repo_root
from agentic_humanoids.motiongen.hint_frame import ROT_MAT, from_hint_frame, to_hint_frame

A_TRUE = np.array([[0.95, 0.03, -0.02], [0.02, 1.04, 0.01], [-0.03, 0.02, 0.42]])
B_TRUE = np.array([-0.12, -0.03, 0.55])


def _synthetic(n_hints=400, per=25, noise=0.005, seed=0):
    rng = np.random.default_rng(seed)
    hints = rng.uniform([0.0, -0.6, 0.6], [1.0, 0.4, 2.2], size=(n_hints, 3))
    H = np.repeat(hints, per, axis=0)
    P = H @ A_TRUE.T + B_TRUE + rng.normal(0.0, noise, size=H.shape)
    groups = np.repeat(np.arange(n_hints), per)
    return H, P, groups


def test_affine_fit_recovers_parameters_and_noise_level():
    H, P, _ = _synthetic()
    m = cal.fit_map(H, P, "affine")
    assert np.abs(m.A - A_TRUE).max() < 1e-3 and np.abs(m.b - B_TRUE).max() < 1e-3
    sd = (P - m.predict(H)).std(0)
    assert np.all(np.abs(sd - 0.005) < 0.0005), sd          # per-axis residual RMS ~ the 5 mm noise
    t = np.array([0.3, -0.15, 1.0])
    assert np.allclose(m.predict(m.invert(t))[0], t, atol=1e-12)


def test_restricted_models_and_quadratic_diagnostic():
    rng = np.random.default_rng(1)
    H = rng.uniform([0.3, -0.3, 1.0], [0.5, 0.0, 2.0], size=(200, 3))
    P = H @ np.diag([1.0, 1.0, 0.4]).T + [-0.1, -0.03, 0.5]
    assert np.allclose(np.diag(cal.fit_map(H, P, "height_affine").A), [1, 1, 0.4])
    assert np.allclose(cal.fit_map(H, P, "offset").b[:2], [-0.1, -0.03])
    Pq = P.copy()
    Pq[:, 2] = 0.5 + 1.2 * H[:, 2] - 0.3 * H[:, 2] ** 2       # saturating height
    q = cal.fit_map(H, Pq, "height_quadratic")
    assert abs(q.c + 0.3) < 1e-9 and "not_affine" in cal.check_map(q)
    with pytest.raises(ValueError):
        q.invert([0.3, -0.1, 1.0])
    with pytest.raises(ValueError):
        cal.fit_map(H, P, "spline")


def test_group_cv_never_trains_on_the_held_out_hint(monkeypatch):
    H, P, groups = _synthetic(n_hints=6, per=5)
    seen = []
    real = cal.fit_map

    def spy(Ht, Pt, model):
        seen.append({tuple(np.round(h, 9)) for h in Ht})
        return real(Ht, Pt, model)

    monkeypatch.setattr(cal, "fit_map", spy)
    e = cal.group_cv_errors(H, P, groups, "affine")
    hints = [tuple(np.round(H[groups == g][0], 9)) for g in range(6)]
    assert len(seen) == 6
    for g, train in enumerate(seen):           # fold g is the hint g: never in its own training set
        assert hints[g] not in train and len(train) == 5
    assert np.isfinite(e["sample"]).all() and e["group_mean"].shape == (6,)
    # noise-free affine data: CV error ~ 0; a constant offset cannot fit the height slope
    Hc = H.copy()
    Pc = Hc @ A_TRUE.T + B_TRUE
    assert np.nanmax(real_cv(Hc, Pc, groups, "affine")) < 1e-9
    assert np.nanmean(real_cv(Hc, Pc, groups, "offset")) > 0.05


def real_cv(H, P, groups, model):
    return cal.group_cv_errors(H, P, groups, model)["sample"]


def test_check_and_select_model():
    assert cal.check_map(cal.CalibMap("height_affine", np.diag([1, 1, 0.37]), np.zeros(3))) == []
    assert any("slope_x" in r for r in cal.check_map(cal.CalibMap("affine", np.diag([0.15, 1, 1]), np.zeros(3))))
    assert cal.check_map(cal.CalibMap("affine", np.diag([1, -1, 1]), np.zeros(3)))[0].startswith("det")
    cv = {m: {"sample": {"mean": v}} for m, v in zip(cal.MODELS, (0.10, 0.06, 0.058, 0.04))}
    assert cal.select_model(cv, {m: [] for m in cal.MODELS}) == "affine"
    assert cal.select_model(cv, {**{m: [] for m in cal.MODELS}, "affine": ["bad"]}) == "height_affine"
    assert cal.select_model(cv, {m: ["bad"] for m in cal.MODELS}) is None


def test_hint_stats_seed_spread():
    H = np.zeros((8, 3))
    P = np.r_[np.zeros((4, 3)), np.tile([0.02, 0, 0], (4, 1))]
    s = cal.hint_stats(H, P, [0] * 8, [0, 0, 0, 0, 1, 1, 1, 1])
    assert s["seed_sd_3d_median_m"] == 0.01 and s["n_hints"] == 1


def _set(tmp_path, maps):
    p = tmp_path / "hint_calibration.yaml"
    cal.write_calibration_set(p, maps, header="unit test set")
    return p


def test_calibration_set_round_trip_through_hint_frame(tmp_path):
    A = np.array([[1.02, 0.0, -0.05], [0.01, 0.97, 0.02], [0.0, 0.0, 0.41]])
    b = np.array([-0.11, -0.02, 0.52])
    p = _set(tmp_path, {"press_button_stand": cal.CalibMap("affine", A, b),
                        "pick:side_stand": cal.CalibMap("height_affine", np.diag([1, 1, 0.6]), np.array([-0.1, 0, 0.2]))})
    assert cal.load_calibration_set(p)["maps"]["press_button_stand"]["model"] == "affine"
    ov = cal.calibration_overrides(p)
    cfg = load_config(ov["motiongen"])
    for t in ([0.30, -0.15, 1.00], [0.25, -0.30, 1.25], [0.33, 0.0, 0.90]):
        h = to_hint_frame(t, skill="press_button_stand", cfg=cfg)
        assert h.profile == "file"
        assert np.allclose(ROT_MAT @ h.hint, np.linalg.solve(A, np.asarray(t) - b), atol=1e-12)
        back = from_hint_frame(h.hint, skill="press_button_stand", cfg=cfg)
        assert np.abs(back - t).max() < 1e-9                       # 031.1 round trip with the flag on
    # other skills keep their maps; the pick profile goes through pick.config.hint_cfg
    assert np.allclose(to_hint_frame([1.6, -0.15, 1.0], skill="press_button", cfg=cfg).hint,
                       to_hint_frame([1.6, -0.15, 1.0], skill="press_button").hint)
    from agentic_humanoids.motiongen.pick.config import hint_cfg, load_pick_config, pick_motiongen_cfg

    pc = hint_cfg(pick_motiongen_cfg(None, load_pick_config(ov["pick"])), "side_stand")
    hp = to_hint_frame([0.3, -0.15, 0.92], cfg=pc)
    assert np.allclose(ROT_MAT @ hp.hint, [0.4, -0.15, (0.92 - 0.2) / 0.6])
    assert np.abs(from_hint_frame(hp.hint, cfg=pc) - [0.3, -0.15, 0.92]).max() < 1e-9


def test_hint_clip_keeps_the_inverse_inside_the_measured_hint_range(tmp_path):
    A, b = np.diag([0.5, 0.4, 0.3]), np.array([0.07, -0.15, 0.6])
    m = cal.CalibMap("per_axis", A, b, meta={"hint_clip": {"lo": [0.25, -0.40, 1.0], "hi": [0.65, 0.20, 2.0]}})
    cfg = load_config(cal.calibration_overrides(_set(tmp_path, {"press_button_stand": m}))["motiongen"])
    inside = to_hint_frame([0.25, -0.15, 1.0], skill="press_button_stand", cfg=cfg)
    assert not inside.clipped and np.abs(from_hint_frame(inside.hint, skill="press_button_stand", cfg=cfg)
                                          - [0.25, -0.15, 1.0]).max() < 1e-9
    high = to_hint_frame([0.25, -0.15, 1.3], skill="press_button_stand", cfg=cfg)   # unclipped hint z would be 2.33
    assert high.clipped and abs((ROT_MAT @ high.hint)[2] - 2.0) < 1e-12
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"maps": {"press_button": {"A": np.eye(3).tolist(), "b": [0, 0, 0],
                                                             "hint_clip": {"lo": [1, 0, 0], "hi": [0, 0, 0]}}}}))
    with pytest.raises(ValueError):
        cal.load_calibration_set(bad)


def test_defaults_unchanged_and_bad_sets_rejected(tmp_path):
    hf = load_config()["hint_frame"]
    assert "calibration_key" not in hf["per_skill"]["press_button_stand"]
    assert hf["per_skill"]["press_button_stand"]["calibration_file"] == "configs/motiongen/calib_press_button_stand.yaml"
    assert to_hint_frame([1.6, -0.15, 1.0], skill="press_button").hint.round(3).tolist() == [-0.163, 1.172, 1.52]
    assert not to_hint_frame([0.3, -0.15, 1.3], skill="press_button_stand").clipped      # provisional file: no clip
    shipped = cal.load_calibration_set(cal.DEFAULT_SET)            # the shipped set parses (maps may be empty)
    assert "study" in shipped and set(shipped["maps"] or {}) <= set(cal.SLOTS)
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"maps": {"kick": {"A": np.eye(3).tolist(), "b": [0, 0, 0]}}}))
    with pytest.raises(ValueError):
        cal.load_calibration_set(bad)
    bad.write_text(yaml.safe_dump({"maps": {"press_button": {"A": np.zeros((3, 3)).tolist(), "b": [0, 0, 0]}}}))
    with pytest.raises(ValueError):
        cal.load_calibration_set(bad)
    with pytest.raises(ValueError):
        cal.write_calibration_set(tmp_path / "x.yaml", {"kick": cal.CalibMap("offset", np.eye(3), np.zeros(3))})
    assert cal.calibration_overrides(_set(tmp_path, {}))["motiongen"] == {}


# --------------------------------------------------------------------------------- script dry run (fake engine, CPU)
def _script():
    spec = importlib.util.spec_from_file_location("calib_study", repo_root() / "scripts" / "motiongen" / "calib_study.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _AffineFake:
    """FakeEngine (real import/IK/ranking downstream) whose hint is the configured map's and whose refined hand is
    A_TRUE @ hint + B_TRUE (+ 5 mm noise)."""

    def __init__(self):
        from agentic_humanoids.motiongen.service.fake import FakeEngine

        self.fe = FakeEngine()
        self.cfg = load_config()

    def run(self, target_xyz, frame="robot_base", variant="stand", seed=0, num_candidates=8, **kw):
        skill = "press_button_stand" if variant == "stand" else "press_button"
        hp = to_hint_frame(target_xyz, skill=skill, cfg=self.cfg)
        out = self.fe.run(target_xyz, frame, variant, seed, num_candidates, **kw)
        out["meta"]["hint"]["hml3d"] = hp.hint.tolist()
        rng = np.random.default_rng(seed)
        for c in out["candidates"]:
            c["hand_pos_robot_base"] = A_TRUE @ (ROT_MAT @ hp.hint) + B_TRUE + rng.normal(0, 0.005, 3)
        return out


def test_calib_study_dry_run(tmp_path):
    from agentic_humanoids.motiongen.api import LoadedModels

    study = yaml.safe_load(open(repo_root() / cal.DEFAULT_SET))["study"]
    study["out"] = str(tmp_path / "run")
    study["grids"] = {"press_button_stand": {"skill": "press_button_stand", "x": [0.22, 0.33], "y": [-0.30, -0.03],
                                             "z": [0.90, 1.05]}}
    study["validate"]["targets"] = {"press_button_stand": study["validate"]["targets"]["press_button_stand"][:2]}
    study["wide"] = {"press_button_stand": {"x": [0.25, 0.55], "y": [-0.35, 0.15], "z": [1.0], "seeds": [0]}}
    sp = tmp_path / "set.yaml"
    cal.write_calibration_set(sp, {}, header="dry run", extra={"study": study})
    mod = _script()
    models = LoadedModels(engine=_AffineFake())
    r = mod.main(["--set", str(sp), "--stages", "sweep,fit", "--seeds", "0", "1", "--k", "2", "--max-cells", "8",
                  "--fit-target", "hand_refined", "--write"], models=models)
    p = r["fit"]["profiles"]["press_button_stand"]
    assert p["n_used"] == 8 * 2 * 2 and p["models"]["affine"]["loho"]["group_mean"]["n"] == 8
    assert p["new_err_main_loho"]["n"] == 32 and p["contact_vs_refined_max_m"] is not None
    # wide hint-space grid: identity map (the requested point IS the hint), joins the fit as 4 more hint points
    r2 = mod.main(["--set", str(sp), "--stages", "wide,fit", "--k", "2", "--fit-target", "hand_refined"], models=models)
    wide = mod.stage_rows(tmp_path / "run", "wide")
    assert len(wide) == 4 and sorted(tuple(np.round(w["hint_robot"], 3)) for w in wide)[0] == (0.25, -0.35, 1.0)
    assert all(c["contact_pre_ik"] is not None for w in wide for c in w["cands"])
    p2 = r2["fit"]["profiles"]["press_button_stand"]
    assert p2["n_wide_requests"] == 4 and p2["n_used"] == 32 + 8 and p2["n_used_main"] == 32
    rows = mod.stage_rows(tmp_path / "run", "sweep")
    assert len(rows) == 16 and all(c["pipeline_reasons"] == [] and c["contact_pre_ik"] for r in rows for c in r["cands"])
    # resumable: a second call generates nothing new
    mod.main(["--set", str(sp), "--stages", "sweep", "--seeds", "0", "1", "--k", "2", "--max-cells", "8"], models=models)
    assert len(mod.stage_rows(tmp_path / "run", "sweep")) == 16
    # the chosen map was written into the set and predicts the fake's hand within the noise
    m = cal.calibration_map("press_button_stand", sp)
    H = np.array([r["hint_robot"] for r in rows])
    assert np.abs(m.predict(H) - (H @ A_TRUE.T + B_TRUE)).max() < 0.01
    # validate (A/B through generate_motion with the switched calibration) + report
    mod.main(["--set", str(sp), "--stages", "validate,report"], models=models)
    v = json.loads((tmp_path / "run" / "validate_summary.json").read_text())["press_button_stand"]
    assert v["current"]["n_requests"] == 4 and v["new"]["n_requests"] == 4 and v["paired_n"] == 4   # 2 targets x 2 seeds
    assert v["paired_selected_ci95_median"] is not None and v["paired_all_median_new_minus_current"]["n"] == 4
    vr = mod.stage_rows(tmp_path / "run", "validate")
    hint_cur = [r["hint_robot"] for r in vr if r["arm"] == "current"][0]
    hint_new = [r["hint_robot"] for r in vr if r["arm"] == "new"][0]
    clip = cal.load_calibration_set(sp)["maps"]["press_button_stand"]["hint_clip"]     # measured hint range
    expect = np.clip(m.invert(vr[0]["target"]), clip["lo"], clip["hi"])
    assert np.allclose(hint_new, expect, atol=1e-4) and not np.allclose(hint_cur, hint_new)
    assert (tmp_path / "run" / "report.md").read_text().startswith("# 031.2")
    # results document (every number computed from the run dir)
    import sys

    sys.path.insert(0, str(repo_root() / "scripts" / "motiongen"))
    import calib_report

    md = calib_report.main(["--run", str(tmp_path / "run"), "--set", str(sp), "--out", str(tmp_path / "res.md")])
    assert "## Held-out A/B" in md and "press_button_stand (stand, main mode)" in md and (tmp_path / "res.md").exists()
    assert calib_report.decide({"chosen": None}, None)[0] == "keep"
