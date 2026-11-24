"""Statistics for benchmark claims (issue 098, R3 section 5.3): Wilson intervals, bootstrap CIs, paired comparisons.

* Rates (press success, fall rate): :func:`wilson_interval` (never a bare percentage) and :func:`rule_of_three_upper`.
* Continuous errors: :func:`summarize` (median, IQR, mean, p90, max, percentile-bootstrap 95 % CIs, 10 000 resamples,
  fixed seed) and :func:`cluster_bootstrap_ci` (resample clips, not seeds, because seeds within a clip are correlated).
* A/B comparisons: :func:`paired_compare` (same cells, paired differences, bootstrap CIs of the mean and median
  difference, Wilcoxon signed-rank p) and :func:`paired_proportion_diff` for success rates.

Pure numpy; Wilcoxon uses scipy when installed (both envs have it), else ``None``. All randomness comes from
``numpy.random.default_rng(seed)`` with the seed in ``configs/eval_gates.yaml`` so results are byte-reproducible.

Example:
    >>> lo, hi = wilson_interval(14, 14); round(lo, 3), round(hi, 3)
    (0.785, 1.0)
    >>> round(rule_of_three_upper(42), 3)
    0.071
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from .config import StatsCfg, load_eval_config

__all__ = [
    "z_value",
    "wilson_interval",
    "rule_of_three_upper",
    "bootstrap_ci",
    "cluster_bootstrap_ci",
    "summarize",
    "paired_compare",
    "paired_proportion_diff",
    "percentile",
]


def z_value(confidence: float = 0.95) -> float:
    """Two-sided standard-normal quantile (``statistics.NormalDist``; 1.959964 for 0.95).

    Example:
        >>> round(z_value(0.95), 6)
        1.959964
    """
    from statistics import NormalDist

    return NormalDist().inv_cdf(0.5 + confidence / 2.0)


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (same formula as ``scipy.stats.binomtest(...).proportion_ci('wilson')``).

    Example:
        >>> [round(x, 3) for x in wilson_interval(90, 100)]
        [0.826, 0.945]
        >>> wilson_interval(0, 0)
        (nan, nan)
    """
    if n <= 0:
        return (float("nan"), float("nan"))
    z = z_value(confidence)
    p = successes / n
    d = 1.0 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))


def rule_of_three_upper(n: int) -> float:
    """Approximate 95 % upper bound on a rate after 0 events in ``n`` trials (``3/n``).

    Example:
        >>> round(rule_of_three_upper(100), 2)
        0.03
    """
    return 3.0 / n if n > 0 else float("nan")


def percentile(x: Sequence[float], q: float) -> float:
    """``numpy.percentile`` (linear interpolation) on the finite values; NaN when empty.

    Example:
        >>> percentile([1, 2, 3, 4, 5], 90)
        4.6
    """
    a = _finite(x)
    return float(np.percentile(a, q)) if len(a) else float("nan")


def _finite(x) -> np.ndarray:
    a = np.asarray(x, dtype=float).ravel()
    return a[np.isfinite(a)]


def _stat_fn(stat: str | Callable) -> Callable:
    if callable(stat):
        return stat
    return {"mean": np.mean, "median": np.median}[stat]


def bootstrap_ci(
    x: Sequence[float],
    stat: str | Callable = "mean",
    *,
    n_resamples: int | None = None,
    confidence: float | None = None,
    seed: int | None = None,
    cfg: StatsCfg | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap CI of ``stat`` ("mean", "median" or a callable on a 1-D array) over the finite values of ``x``.

    Defaults (10 000 resamples, 95 %, seed 20261123) come from ``configs/eval_gates.yaml``.

    Example:
        >>> lo, hi = bootstrap_ci(np.arange(1.0, 101.0), "mean", n_resamples=2000); round(lo, 0), round(hi, 0)      # true mean 50.5
        (45.0, 56.0)
    """
    cfg = cfg or load_eval_config().stats
    a = _finite(x)
    if len(a) == 0:
        return (float("nan"), float("nan"))
    nr = n_resamples or cfg.bootstrap_resamples
    conf = confidence or cfg.confidence
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    idx = rng.integers(0, len(a), size=(nr, len(a)))
    f = _stat_fn(stat)
    vals = f(a[idx], axis=1) if f in (np.mean, np.median) else np.array([f(a[i]) for i in idx])
    lo, hi = np.percentile(vals, [100 * (1 - conf) / 2, 100 * (1 + conf) / 2])
    return float(lo), float(hi)


def cluster_bootstrap_ci(
    values: Sequence[float],
    clusters: Sequence,
    stat: str = "mean",
    *,
    n_resamples: int | None = None,
    confidence: float | None = None,
    seed: int | None = None,
    cfg: StatsCfg | None = None,
) -> tuple[float, float]:
    """Cluster bootstrap: resample whole clusters (e.g. clips) with replacement, keep all their seeds, take ``stat`` of the pooled values.

    Example:
        >>> v = [1, 1, 1, 9, 9, 9]; c = ["a", "a", "a", "b", "b", "b"]
        >>> lo, hi = cluster_bootstrap_ci(v, c, "mean", n_resamples=500); (lo, hi)
        (1.0, 9.0)
    """
    cfg = cfg or load_eval_config().stats
    v = np.asarray(values, float)
    cl = np.asarray(clusters)
    keep = np.isfinite(v)
    v, cl = v[keep], cl[keep]
    uniq = sorted(set(cl.tolist()), key=str)
    if not uniq:
        return (float("nan"), float("nan"))
    groups = [v[cl == u] for u in uniq]
    nr = n_resamples or cfg.bootstrap_resamples
    conf = confidence or cfg.confidence
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    f = _stat_fn(stat)
    picks = rng.integers(0, len(groups), size=(nr, len(groups)))
    vals = np.array([f(np.concatenate([groups[j] for j in row])) for row in picks])
    lo, hi = np.percentile(vals, [100 * (1 - conf) / 2, 100 * (1 + conf) / 2])
    return float(lo), float(hi)


def summarize(x: Sequence[float], cfg: StatsCfg | None = None) -> dict:
    """n, median, IQR, mean, p90, max and bootstrap CIs of the median and mean (NaN values dropped, ``n_nan`` counted).

    Example:
        >>> s = summarize([10, 12, 11, 30, 13], cfg=StatsCfg(bootstrap_resamples=500)); s["n"], s["median"], s["mean"]
        (5, 12.0, 15.2)
    """
    cfg = cfg or load_eval_config().stats
    a = _finite(x)
    n_nan = int(np.asarray(x, float).size - len(a))
    if len(a) == 0:
        nan = float("nan")
        return {"n": 0, "n_nan": n_nan, "median": nan, "q25": nan, "q75": nan, "mean": nan, "p90": nan, "max": nan,
                "median_ci": (nan, nan), "mean_ci": (nan, nan)}  # fmt: skip
    return {
        "n": int(len(a)),
        "n_nan": n_nan,
        "median": float(np.median(a)),
        "q25": float(np.percentile(a, 25)),
        "q75": float(np.percentile(a, 75)),
        "mean": float(a.mean()),
        "p90": float(np.percentile(a, 90)),
        "max": float(a.max()),
        "median_ci": bootstrap_ci(a, "median", cfg=cfg),
        "mean_ci": bootstrap_ci(a, "mean", cfg=cfg),
    }


def paired_compare(a: Sequence[float], b: Sequence[float], cfg: StatsCfg | None = None) -> dict:
    """Paired comparison of condition ``b`` against ``a`` on the same cells (``a[i]`` and ``b[i]`` share a cell).

    Pairs where either value is non-finite are dropped (counted in ``n_dropped``). Returns the mean and median of ``b - a``
    with bootstrap CIs, ``ci_excludes_zero`` (mean and median), the Wilcoxon signed-rank p (None if scipy or the data
    do not allow it) and ``low_n`` when fewer than ``cfg.low_n_pairs`` pairs remain.

    Example:
        >>> r = paired_compare([10, 12, 14, 16, 18, 20], [8, 9, 12, 13, 15, 17], StatsCfg(bootstrap_resamples=500))
        >>> r["n_pairs"], r["mean_diff"], r["median_diff"], r["mean_ci_excludes_zero"]
        (6, -2.6666666666666665, -3.0, True)
    """
    cfg = cfg or load_eval_config().stats
    a_, b_ = np.asarray(a, float), np.asarray(b, float)
    if a_.shape != b_.shape:
        raise ValueError("paired_compare needs equally long arrays (one entry per shared cell)")
    ok = np.isfinite(a_) & np.isfinite(b_)
    d = b_[ok] - a_[ok]
    out = {
        "n_pairs": int(ok.sum()),
        "n_dropped": int((~ok).sum()),
        "low_n": bool(ok.sum() < cfg.low_n_pairs),
    }
    if ok.sum() == 0:
        nan = float("nan")
        return out | {"mean_diff": nan, "median_diff": nan, "mean_ci": (nan, nan), "median_ci": (nan, nan),
                      "mean_ci_excludes_zero": False, "median_ci_excludes_zero": False, "wilcoxon_p": None}  # fmt: skip
    mci, dci = bootstrap_ci(d, "mean", cfg=cfg), bootstrap_ci(d, "median", cfg=cfg)
    p = None
    if np.any(d != 0):
        try:
            from scipy.stats import wilcoxon

            p = float(wilcoxon(d).pvalue)
        except Exception:  # scipy missing or degenerate input
            p = None
    return out | {
        "mean_diff": float(d.mean()),
        "median_diff": float(np.median(d)),
        "mean_ci": mci,
        "median_ci": dci,
        "mean_ci_excludes_zero": bool(mci[0] > 0 or mci[1] < 0),
        "median_ci_excludes_zero": bool(dci[0] > 0 or dci[1] < 0),
        "wilcoxon_p": p,
    }


def paired_proportion_diff(
    a: Sequence[bool], b: Sequence[bool], cfg: StatsCfg | None = None
) -> dict:
    """Paired difference of success proportions (``b`` minus ``a``) with a bootstrap CI over pairs.

    Example:
        >>> r = paired_proportion_diff([0, 0, 1, 0, 1, 0, 0, 1], [1, 1, 1, 0, 1, 1, 0, 1], StatsCfg(bootstrap_resamples=500))
        >>> r["n_pairs"], r["diff"]
        (8, 0.375)
    """
    cfg = cfg or load_eval_config().stats
    a_, b_ = np.asarray(a, float), np.asarray(b, float)
    d = b_ - a_
    lo, hi = bootstrap_ci(d, "mean", cfg=cfg)
    return {
        "n_pairs": int(len(d)), "rate_a": float(a_.mean()), "rate_b": float(b_.mean()), "diff": float(d.mean()),
        "ci": (lo, hi), "ci_excludes_zero": bool(lo > 0 or hi < 0), "low_n": bool(len(d) < cfg.low_n_pairs),
    }  # fmt: skip
