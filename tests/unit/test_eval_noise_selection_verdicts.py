"""Issues 095 (noise), 151 (selection replay) and 117 (pre-registered verdict rules) -- pure CPU."""

from __future__ import annotations

import math

import numpy as np
import pytest

from agentic_humanoids.eval.config import StatsCfg
from agentic_humanoids.eval.noise import NoiseSpec, apply_depth_noise, apply_extrinsic_noise, apply_target_noise, load_noise_spec, rng_for
from agentic_humanoids.eval.selection_replay import paired_selector_diff, replay, score_correlations, select, spearman
from agentic_humanoids.eval.verdicts import permutation_p_spearman, verdict_h1, verdict_h2, verdict_h3, verdict_h4

CFG = StatsCfg(bootstrap_resamples=1000)


# ---- 095 ----------------------------------------------------------------------------------------------------------------
def test_target_noise_std_within_5_percent():
    s = NoiseSpec(sigma_m=0.04, axis="iso")
    rng = np.random.default_rng(0)
    v = np.array([apply_target_noise([0.3, 0.0, 1.1], s, rng)[0] for _ in range(10000)]) - [0.3, 0.0, 1.1]
    assert np.all(np.abs(v.std(axis=0) - 0.04) < 0.04 * 0.05)


def test_noise_determinism_and_pairing():
    s = NoiseSpec(sigma_m=0.02)
    a = apply_target_noise([0.3, 0, 1], s, rng_for(s, 1, "cellX"))[0]
    assert a == apply_target_noise([0.3, 0, 1], s, rng_for(s, 1, "cellX"))[0]  # same draw in every arm
    assert a != apply_target_noise([0.3, 0, 1], s, rng_for(s, 2, "cellX"))[0]  # different generation seed -> different draw
    assert a != apply_target_noise([0.3, 0, 1], s, rng_for(s, 1, "cellY"))[0]


@pytest.mark.parametrize("axis,idx", [("x", 0), ("y", 1), ("z", 2), ("depth", 0)])
def test_single_axis_noise_has_zero_variance_elsewhere(axis, idx):
    s = NoiseSpec(sigma_m=0.05, axis=axis)
    rng = np.random.default_rng(1)
    v = np.array([apply_target_noise([0.3, 0.0, 1.1], s, rng)[0] for _ in range(2000)])
    others = [i for i in range(3) if i != idx]
    assert np.all(v[:, others].var(axis=0) < 1e-12) and v[:, idx].std() > 0.04


def test_depth_dropout_fraction_and_zero_sigma_identity():
    d = np.full((480, 640), 1.2, np.float32)
    s = NoiseSpec(layer="depth_image", sigma_depth_m=0.0, dropout_p=0.05)
    out = apply_depth_noise(d, s, rng_for(s, 0, "c"))
    assert abs((out == 0).mean() - 0.05) < 0.01
    ident = NoiseSpec(layer="target", sigma_m=0.0)
    assert apply_target_noise([0.3, -0.2, 1.0], ident, rng_for(ident, 0, "c"))[0] == [0.3, -0.2, 1.0]
    e = NoiseSpec(layer="extrinsics", rot_sigma_deg=1.0, trans_sigma_m=0.005)
    T = apply_extrinsic_noise(np.eye(4), e, rng_for(e, 0, "c"))
    assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-12) and not np.allclose(T, np.eye(4))


def test_noise_yaml_loads():
    assert load_noise_spec("experiments/noise/target_iso").layer == "target"
    assert load_noise_spec("experiments/noise/depth_image").dropout_p == 0.01


# ---- 151 ----------------------------------------------------------------------------------------------------------------
def _cands(outcomes, scores, feas=None):
    feas = feas or [True] * len(outcomes)
    return [{"cell": "c", "generation_seed": 0, "dr": "on", "candidate_index": i, "success": o, "score_s1": s, "cand_feasible": f,
             "ee_err_world_at_contact_mm": 10.0 if o else 80.0} for i, (o, s, f) in enumerate(zip(outcomes, scores, feas))]  # fmt: skip


def test_argmax_s0_expectation_and_nested_k():
    c = _cands([False, False, True, True], [0.1, 0.3, 0.9, 0.2], [True, False, True, True])
    assert select(c, "random_feasible", 4)["success"] == pytest.approx(2 / 3)
    assert select(c, "score_s1", 4) ["chosen"] == 2 and select(c, "score_s1", 2)["chosen"] == 0  # K=2 sees only the first two
    assert select(c, "random_feasible", 2)["success"] == 0.0
    assert select(_cands([True], [1.0], [False]), "score_s1", 1)["success"] == 0.0  # no feasible -> failure


def test_replay_skips_absent_score_columns_and_pairs():
    rows = _cands([False, True], [0.0, 1.0]) + [dict(r, cell="d") for r in _cands([True, False], [1.0, 0.0])]
    rep = replay(rows, {"S0": "random_feasible", "S1": "score_s1", "S3": "score_s3"}, [1, 2])
    assert {r["selector"] for r in rep} == {"S0", "S1"}
    d = paired_selector_diff(rep, "S0", "S1", 2, cfg=CFG)
    assert d["n_pairs"] == 2 and d["diff"] == 0.5


def test_spearman_matches_scipy_and_extremes():
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=50), rng.integers(0, 4, 50).astype(float)
    assert spearman(x, y) == pytest.approx(scipy_stats.spearmanr(x, y).statistic, abs=1e-12)
    assert spearman([1, 2, 3], [3, 4, 5]) == 1.0 and spearman([1, 2, 3], [5, 4, 3]) == -1.0
    assert math.isnan(spearman([1, 1, 1], [1, 2, 3]))


def test_score_correlation_sign():
    rows = [{"cell": f"c{i % 5}", "score_s1": -e, "ee_err_world_at_contact_mm": e, "success": e < 30} for i, e in enumerate(range(10, 60, 2))]
    r = score_correlations(rows, ["score_s1"], CFG)[0]
    assert r["rho_ee"] == -1.0 and r["rho_ee_hi"] <= -0.9


# ---- 117 verdict rules -----------------------------------------------------------------------------------------------
def _h1_rows(a_err, b_err, a_succ, b_succ, n=60):
    return [{"arm": arm, "cell": f"c{i}", "generation_seed": 0, "dr": "on", "run_status": "ok", "success": bool(s(i)),
             "ee_err_world_at_contact_mm": e + (i % 7)} for arm, e, s in (("A", a_err, a_succ), ("B", b_err, b_succ)) for i in range(n)]  # fmt: skip


def test_h1_supported_not_supported_inconclusive_insufficient():
    th = {"median_reduction_mm": 20.0}
    assert verdict_h1(_h1_rows(300, 25, lambda i: i % 10 == 0, lambda i: i % 10 != 0), th, CFG)["verdict"] == "supported"
    assert verdict_h1(_h1_rows(30, 30, lambda i: 0, lambda i: 1), th, CFG)["verdict"] == "not supported"
    assert verdict_h1(_h1_rows(40, 30, lambda i: 0, lambda i: 1), th, CFG)["verdict"] == "inconclusive"  # 10 mm < 20 mm
    assert verdict_h1(_h1_rows(300, 25, lambda i: 0, lambda i: i % 2), th, CFG)["verdict"] == "supported"
    small = _h1_rows(300, 25, lambda i: 0, lambda i: 1, n=20)
    assert verdict_h1(small, th, CFG)["verdict"] == "insufficient_n"


def test_h2_rule():
    rep = [{"cell": f"c{i}", "generation_seed": 0, "dr": "on", "selector": s, "k": 8, "success": v, "ee": 1.0}
           for i in range(60) for s, v in (("S0", 0.5), ("S2", 1.0 if i % 4 else 0.5))]  # fmt: skip
    assert verdict_h2(rep, {"min_success_gain": 0.10}, "on", CFG)["verdict"] == "supported"
    rep0 = [dict(r, success=0.5) for r in rep]
    assert verdict_h2(rep0, {"min_success_gain": 0.10}, "on", CFG)["verdict"] == "not supported"


def test_h3_noninferiority():
    rows = [{"arm": a, "cell": f"c{i}", "generation_seed": 0, "run_status": "ok", "success": bool(i % 5)} for a in ("G", "B") for i in range(60)]
    v = verdict_h3(rows, {"noninferiority_margin": 0.10}, CFG)
    assert v["verdict"] == "supported" and "matches or beats" in v["reason"]
    worse = [dict(r, success=(r["arm"] == "G") or (int(r["cell"][1:]) % 2 == 0)) for r in rows]
    assert verdict_h3(worse, {"noninferiority_margin": 0.10}, CFG)["verdict"] == "not supported"


def test_h4_rule_and_permutation_p():
    rows = []
    for arm, base in (("A", 0.5), ("B", 0.9)):
        for s in (0, 1, 2, 4, 8):
            p = base * (1 - s / 10)
            for i in range(60):
                rows.append({"arm": arm, "sigma_cm": s, "run_status": "ok", "success": (i / 60) < p})
    v = verdict_h4(rows, {"perm_p": 0.05, "permutations": 2000}, CFG)
    assert v["verdict"] == "supported" and v["spearman"]["A"]["rho"] < 0
    flipped = [dict(r, arm={"A": "B", "B": "A"}[r["arm"]]) for r in rows]
    assert verdict_h4(flipped, {"perm_p": 0.05, "permutations": 500}, CFG)["verdict"] == "not supported"
    rho, p = permutation_p_spearman([0, 1, 2, 3] * 10, [1, 1, 0, 0] * 10, n_perm=1000)
    assert rho < 0 and p < 0.01


def test_h1_without_paired_metric_values_is_insufficient_not_rejected():
    rows = _h1_rows(300, 25, lambda i: 0, lambda i: 0)
    for r in rows:
        if r["arm"] == "B":
            r["ee_err_world_at_contact_mm"] = None
    assert verdict_h1(rows, {"median_reduction_mm": 20.0}, CFG)["verdict"] == "insufficient_n"


# ---- fix pass: score direction per column (producer convention) + sanity check; 096 monotonicity / 037 boundary ----
def test_score_directions_match_the_producer_and_undeclared_scores_are_refused():
    from agentic_humanoids.eval.protocol import load_experiment_cfg
    from agentic_humanoids.eval.selection_replay import is_higher_better

    dirs = load_experiment_cfg("E2").analysis.selection["score_direction"]
    assert dirs["score_s1"] == dirs["score_s2"] == "higher" and dirs["score_131"] == "lower"   # API-1 negates the 131 score
    with pytest.raises(ValueError):
        is_higher_better("score_unknown")
    c = _cands([True, False], [1.0, 5.0])                                         # raw lower-is-better score
    assert replay(c, {"S": "score_s1"}, [2], directions={"score_s1": "lower"})[0]["chosen"] == 0
    assert replay(c, {"S": "score_s1"}, [2])[0]["chosen"] == 1


def test_inverted_score_direction_is_flagged():
    rows = [{"cell": c, "score_s1": e, "ee_err_world_at_contact_mm": e, "success": e < 30} for c, e in zip("aabbccdd", [10, 50, 20, 60, 15, 40, 12, 70])]
    good = score_correlations(rows, ["score_s1"], CFG, {"score_s1": "lower"})[0]
    bad = score_correlations(rows, ["score_s1"], CFG, {"score_s1": "higher"})[0]
    assert good["direction_check"] == "ok" and bad["direction_check"] == "inverted?"


def test_monotonicity_check_shares_the_baseline_and_flags_significant_increases():
    from agentic_humanoids.eval.noise_study import monotonicity

    rows = ([{"dr": "on", "arm": "B", "sigma_cm": 0, "noise_axis": "iso", "success": i < 18} for i in range(20)]
            + [{"dr": "on", "arm": "B", "sigma_cm": 8, "noise_axis": "iso", "success": i < 5} for i in range(20)]
            + [{"dr": "on", "arm": "B", "sigma_cm": 8, "noise_axis": "depth", "success": True} for _ in range(20)])  # fmt: skip
    m = {x["noise_axis"]: x for x in monotonicity(rows, "sigma_cm", ["noise_axis"], 0)}
    assert m["iso"]["levels"] == m["depth"]["levels"] == "0;8" and m["iso"]["n"] == "20;20"
    assert m["iso"]["monotone_point"] and m["iso"]["monotone_within_ci"]
    assert not m["depth"]["monotone_point"] and m["depth"]["monotone_within_ci"]   # 0.90 -> 1.00 is inside the CIs


def test_boundary_table_lists_reachable_cells_with_zero_successes():
    from agentic_humanoids.eval.noise_study import boundary_vs_037
    from agentic_humanoids.eval.protocol import load_cells

    cf = load_cells()
    rows = ([{"cell": "z1.10_y-0.20_d0.30", "dr": "on", "arm": "B", "sigma_cm": 0, "success": False}] * 4
            + [{"cell": "z1.00_y+0.00_d0.30", "dr": "on", "arm": "B", "sigma_cm": 0, "success": True}] * 4
            + [{"cell": "z1.00_y+0.00_d0.30", "dr": "on", "arm": "B", "sigma_cm": 8, "success": False}] * 4)  # fmt: skip
    b = {x["cell"]: x for x in boundary_vs_037(rows, cf, {"sigma_cm": 0})}
    assert b["z1.10_y-0.20_d0.30"]["zero_success"] and not b["z1.10_y-0.20_d0.30"]["near_boundary"]   # interior cell (margin 0.118 m)
    assert b["z1.00_y+0.00_d0.30"]["n"] == 4 and not b["z1.00_y+0.00_d0.30"]["zero_success"]          # sigma 8 rows not counted
