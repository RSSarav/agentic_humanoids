"""Unit tests for eval statistics (issue 098)."""

import numpy as np
import pytest

from agentic_humanoids.eval import stats as S
from agentic_humanoids.eval.config import StatsCfg

CFG = StatsCfg(bootstrap_resamples=2000)


@pytest.mark.parametrize("k,n", [(14, 14), (0, 10), (46, 50), (90, 100), (68, 100), (7, 30)])
def test_wilson_matches_scipy_exactly(k, n):
    from scipy.stats import binomtest

    ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    lo, hi = S.wilson_interval(k, n)
    assert lo == pytest.approx(ci.low, abs=1e-9) and hi == pytest.approx(ci.high, abs=1e-9)


def test_wilson_reference_values_from_r3():
    assert S.wilson_interval(14, 14)[0] == pytest.approx(
        0.785, abs=1e-3
    )  # R3: 14/14 -> [78.5, 100]
    assert S.wilson_interval(50, 50)[0] == pytest.approx(0.929, abs=1e-3)
    assert S.wilson_interval(100, 100)[0] == pytest.approx(0.963, abs=1e-3)
    lo, hi = S.wilson_interval(68, 100)
    assert (lo, hi) == (pytest.approx(0.583, abs=1e-3), pytest.approx(0.763, abs=1e-3))


def test_wilson_coverage_sanity():
    rng = np.random.default_rng(7)
    p, n, sims = 0.5, 30, 2000
    k = rng.binomial(n, p, size=sims)
    cover = np.mean(
        [S.wilson_interval(int(x), n)[0] <= p <= S.wilson_interval(int(x), n)[1] for x in k]
    )
    assert 0.93 <= cover <= 0.97


def test_rule_of_three():
    assert S.rule_of_three_upper(42) == pytest.approx(3 / 42)


def test_bootstrap_deterministic_and_covers_mean():
    x = np.random.default_rng(0).normal(10, 2, size=200)
    a, b = S.bootstrap_ci(x, "mean", cfg=CFG), S.bootstrap_ci(x, "mean", cfg=CFG)
    assert a == b and a[0] < x.mean() < a[1]
    assert S.bootstrap_ci(x, "mean", cfg=CFG, seed=1) != a
    lo, hi = S.bootstrap_ci(x, np.max, cfg=CFG)  # callable path
    assert lo <= x.max() <= hi + 1e-12


def test_default_resamples_are_10k_and_seed_is_config():
    from agentic_humanoids.eval.config import load_eval_config

    c = load_eval_config().stats
    assert c.bootstrap_resamples == 10000 and c.seed == 20261123 and c.confidence == 0.95


def test_bootstrap_ignores_nan_and_handles_empty():
    assert S.bootstrap_ci([1.0, float("nan"), 3.0], "mean", cfg=CFG)[0] >= 1.0
    lo, hi = S.bootstrap_ci([], "mean", cfg=CFG)
    assert np.isnan(lo) and np.isnan(hi)


def test_cluster_bootstrap_wider_than_naive_when_clusters_differ():
    rng = np.random.default_rng(3)
    clusters = np.repeat(np.arange(8), 5)
    vals = np.repeat(rng.normal(20, 5, size=8), 5) + rng.normal(0, 0.1, size=40)
    naive = S.bootstrap_ci(vals, "mean", cfg=CFG)
    clus = S.cluster_bootstrap_ci(vals, clusters, "mean", cfg=CFG)
    assert (clus[1] - clus[0]) > 2 * (naive[1] - naive[0])


def test_summarize_keys_and_nan_count():
    s = S.summarize([1, 2, 3, 4, float("nan"), 100], CFG)
    assert s["n"] == 5 and s["n_nan"] == 1 and s["median"] == 3 and s["max"] == 100
    assert s["median_ci"][0] <= 3 <= s["median_ci"][1]
    assert S.summarize([], CFG)["n"] == 0


def test_paired_compare_known_difference_and_pairing_with_missing():
    a = np.array([10, 12, 14, 16, 18, 20, 22, 24.0])
    b = a + 3.0
    b[2] = np.nan  # a missing partner
    r = S.paired_compare(a, b, CFG)
    assert (
        r["n_pairs"] == 7
        and r["n_dropped"] == 1
        and r["mean_diff"] == pytest.approx(3.0)
        and r["median_diff"] == 3.0
    )
    assert (
        r["mean_ci_excludes_zero"]
        and r["wilcoxon_p"] is not None
        and r["wilcoxon_p"] < 0.05
        and not r["low_n"]
    )
    assert S.paired_compare([1, 2, 3], [2, 3, 4], CFG)["low_n"]
    with pytest.raises(ValueError):
        S.paired_compare([1, 2], [1], CFG)


def test_paired_no_difference_ci_includes_zero():
    rng = np.random.default_rng(5)
    a = rng.normal(0, 1, 40)
    r = S.paired_compare(a, a + rng.normal(0, 0.5, 40), CFG)
    assert not r["mean_ci_excludes_zero"]


def test_paired_proportion():
    r = S.paired_proportion_diff([0] * 20 + [1] * 10, [1] * 20 + [1] * 10, CFG)
    assert r["diff"] == pytest.approx(20 / 30) and r["ci_excludes_zero"]


def test_percentile_matches_numpy():
    x = np.random.default_rng(2).normal(size=100)
    assert S.percentile(x, 90) == np.percentile(x, 90)
