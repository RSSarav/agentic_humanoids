"""Pre-registered decision rules (issue 117) applied mechanically to completed runs of the HEADLINE DR condition.

Verdicts: ``supported`` | ``not supported`` | ``inconclusive`` | ``insufficient_n`` (a task claim needs n >= 50 scored runs
per compared arm, R3) | ``exploratory`` (H5/H6: descriptive only, no pass/fail). Thresholds come from
``protocol_v1.yaml`` ``hypotheses.<H>.thresholds`` (all "proposed" until the user freezes the protocol).

* H1: paired (cell, seed) median difference B - A of ``ee_err_world_at_contact_mm``; supported iff its bootstrap 95 % CI
  excludes 0 on the reduction side AND the reduction >= ``median_reduction_mm`` AND success(B) >= success(A) with
  non-overlapping Wilson CIs; CI including 0 -> not supported; otherwise inconclusive.
* H2: paired success difference S2 - S0 at K = 8 (selection replay); supported iff >= ``min_success_gain`` with CI excluding 0;
  CI including 0 -> not supported.
* H3: paired success difference B - G; supported (non-inferior) iff the CI lower bound > -``noninferiority_margin``.
* H4: Spearman rho(sigma, success) < 0 with permutation p < ``perm_p`` for both arms AND success(B) >= success(A) at every
  sigma -> supported; B below A with non-overlapping Wilson CIs at any sigma -> not supported; else inconclusive.

Example:
    >>> rows = [{"arm": a, "cell": f"c{i}", "generation_seed": 0, "dr": "on", "run_status": "ok", "success": a == "B",
    ...          "ee_err_world_at_contact_mm": (300.0 if a == "A" else 20.0) + i} for a in "AB" for i in range(60)]
    >>> v = verdict_h1(rows, {"median_reduction_mm": 20.0}, StatsCfg(bootstrap_resamples=500)); v["verdict"], v["n_min"]
    ('supported', 60)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from .aggregate import paired_table
from .config import StatsCfg, load_eval_config
from .selection_replay import paired_selector_diff, rank_average, spearman
from .stats import wilson_interval

__all__ = ["verdict_h1", "verdict_h2", "verdict_h3", "verdict_h4", "permutation_p_spearman", "apply_verdict"]


def _scored(rows: Sequence[dict], arm: str, **eq: Any) -> list[dict]:
    return [r for r in rows if r.get("arm") == arm and r.get("run_status", "ok") == "ok" and isinstance(r.get("success"), bool)
            and all(r.get(k) == v for k, v in eq.items())]  # fmt: skip


def _rate(rs: Sequence[dict], conf: float = 0.95) -> tuple[int, int, float, float, float]:
    k, n = sum(1 for r in rs if r["success"]), len(rs)
    lo, hi = wilson_interval(k, n, conf)
    return k, n, (k / n if n else math.nan), lo, hi


def verdict_h1(rows: Sequence[dict], th: dict[str, float], cfg: StatsCfg | None = None, base: str = "A", treat: str = "B",
               metric: str = "ee_err_world_at_contact_mm", pair_keys: Sequence[str] = ("cell", "generation_seed")) -> dict[str, Any]:  # fmt: skip
    """H1 rule (see module doc). ``rows`` = one DR condition.

    Example:
        >>> verdict_h1([], {"median_reduction_mm": 20.0})["verdict"]
        'insufficient_n'
    """
    cfg = cfg or load_eval_config().stats
    A, B = _scored(rows, base), _scored(rows, treat)
    kA, nA, pA, loA, hiA = _rate(A, cfg.confidence)
    kB, nB, pB, loB, hiB = _rate(B, cfg.confidence)
    out: dict[str, Any] = {"hypothesis": "H1", "base": base, "treat": treat, "n_min": min(nA, nB), "success_base": [kA, nA, pA, loA, hiA],
                           "success_treat": [kB, nB, pB, loB, hiB]}  # fmt: skip
    if min(nA, nB) == 0:
        return {**out, "verdict": "insufficient_n", "reason": "no scored runs"}
    pt = [p for p in paired_table(A + B, base, treat, [metric], cfg, pair_keys=pair_keys) if p["metric"] == metric][0]
    med, (lo, hi) = pt["median_diff"], pt["median_ci"]
    out.update(n_pairs=pt["n_pairs"], median_diff=med, median_ci=[lo, hi])
    if pt["n_pairs"] == 0:
        return {**out, "verdict": "insufficient_n", "reason": f"no (unit, seed) pair has {metric} in both arms"}
    red = float(th.get("median_reduction_mm", 20.0))
    if not (math.isfinite(lo) and math.isfinite(hi)) or (lo <= 0 <= hi):
        v, why = "not supported", "bootstrap CI of the median paired difference includes 0"
    elif hi < 0 and -med >= red and pB >= pA and loB > hiA:
        v, why = "supported", f"CI excludes 0, reduction {-med:.1f} >= {red} mm, success CIs non-overlapping"
    elif lo > 0:
        v, why = "not supported", "treatment increases the error (CI above 0)"
    else:
        v, why = "inconclusive", "CI excludes 0 but the reduction threshold or the success-CI condition is not met"
    if min(nA, nB) < cfg.min_n_task_claim and v == "supported":
        v, why = "insufficient_n", f"rule met but n = {min(nA, nB)} < {cfg.min_n_task_claim} per arm"
    return {**out, "verdict": v, "reason": why}


def verdict_h2(replayed: Sequence[dict], th: dict[str, float], dr: str, cfg: StatsCfg | None = None, k: int = 8,
               base: str = "S0", treat: str = "S2") -> dict[str, Any]:  # fmt: skip
    """H2 rule on replayed selections.

    Example:
        >>> verdict_h2([], {"min_success_gain": 0.1}, "on")["verdict"]
        'insufficient_n'
    """
    cfg = cfg or load_eval_config().stats
    d = paired_selector_diff(replayed, base, treat, k, dr, cfg)
    out = {"hypothesis": "H2", "k": k, "base": base, "treat": treat, "n_pairs": d["n_pairs"], "diff": d["diff"], "ci": list(d["ci"])}
    if d["n_pairs"] == 0:
        return {**out, "verdict": "insufficient_n", "reason": "no paired units"}
    lo, hi = d["ci"]
    gain = float(th.get("min_success_gain", 0.10))
    if lo <= 0 <= hi:
        v, why = "not supported", "CI of the paired success difference includes 0"
    elif d["diff"] >= gain and lo > 0:
        v, why = "supported", f"gain {d['diff']:.3f} >= {gain} and CI excludes 0"
    else:
        v, why = "inconclusive", "CI excludes 0 but the gain threshold is not met (or the effect is negative)"
    if d["n_pairs"] < cfg.min_n_task_claim and v == "supported":
        v, why = "insufficient_n", f"rule met but n = {d['n_pairs']} < {cfg.min_n_task_claim} units"
    return {**out, "verdict": v, "reason": why}


def verdict_h3(rows: Sequence[dict], th: dict[str, float], cfg: StatsCfg | None = None, base: str = "G", treat: str = "B",
               pair_keys: Sequence[str] = ("cell", "generation_seed")) -> dict[str, Any]:  # fmt: skip
    """H3 non-inferiority rule (B = C3 vs G = C5).

    Example:
        >>> verdict_h3([], {"noninferiority_margin": 0.1})["verdict"]
        'insufficient_n'
    """
    cfg = cfg or load_eval_config().stats
    A, B = _scored(rows, base), _scored(rows, treat)
    out: dict[str, Any] = {"hypothesis": "H3", "base": base, "treat": treat, "n_min": min(len(A), len(B))}
    pts = [p for p in paired_table(A + B, base, treat, [], cfg, pair_keys=pair_keys) if p["metric"] == "success"]
    if not pts:
        return {**out, "verdict": "insufficient_n", "reason": "no paired runs"}
    p = pts[0]
    lo, hi = p["ci"]
    m = float(th.get("noninferiority_margin", 0.10))
    out.update(n_pairs=p["n_pairs"], diff=p["diff"], ci=[lo, hi], rate_base=p["rate_a"], rate_treat=p["rate_b"])
    if lo > -m:
        v, why = "supported", f"CI lower bound {lo:.3f} > -{m}"
    else:
        v, why = "not supported", f"CI lower bound {lo:.3f} <= -{m}"
    if p["diff"] <= 0:
        why += "; IK-only matches or beats DreamControl on success (report and reframe per 117)"
    if p["n_pairs"] < cfg.min_n_task_claim and v == "supported":
        v, why = "insufficient_n", f"rule met but n = {p['n_pairs']} < {cfg.min_n_task_claim} pairs"
    return {**out, "verdict": v, "reason": why}


def permutation_p_spearman(x: Sequence[float], y: Sequence[float], n_perm: int = 10000, seed: int = 20261123) -> tuple[float, float]:
    """``(rho, one-sided p)`` for rho < 0 by permuting ``y`` (p = (1 + #{rho_perm <= rho}) / (1 + n_perm)).

    Example:
        >>> rho, p = permutation_p_spearman([0, 0, 1, 1, 2, 2, 4, 4, 8, 8], [1, 1, 1, 1, 1, 0, 0, 0, 0, 0], n_perm=500); round(rho, 3), p < 0.05
        (-0.849, True)
    """
    rho = spearman(x, y)
    if not math.isfinite(rho):
        return rho, math.nan
    rx, ry = rank_average(x), rank_average(y)
    rx = (rx - rx.mean()) / rx.std()
    rng = np.random.default_rng(seed)
    cnt, done = 0, 0
    while done < n_perm:
        b = min(1000, n_perm - done)
        perm = ry[rng.permuted(np.tile(np.arange(len(ry)), (b, 1)), axis=1)]
        pz = (perm - perm.mean(axis=1, keepdims=True)) / perm.std(axis=1, keepdims=True)
        cnt += int(np.sum((pz @ rx) / len(rx) <= rho + 1e-12))
        done += b
    return rho, (1 + cnt) / (1 + n_perm)


def verdict_h4(rows: Sequence[dict], th: dict[str, float], cfg: StatsCfg | None = None, base: str = "A", treat: str = "B",
               factor: str = "sigma_cm") -> dict[str, Any]:  # fmt: skip
    """H4 rule over sigma levels.

    Example:
        >>> verdict_h4([], {"perm_p": 0.05, "permutations": 100})["verdict"]
        'insufficient_n'
    """
    cfg = cfg or load_eval_config().stats
    n_perm = int(th.get("permutations", 10000))
    alpha = float(th.get("perm_p", 0.05))
    sigmas = sorted({r.get(factor) for r in rows if r.get(factor) is not None})
    out: dict[str, Any] = {"hypothesis": "H4", "base": base, "treat": treat, "sigmas": sigmas, "per_sigma": [], "spearman": {}}
    if not sigmas or not _scored(rows, base) or not _scored(rows, treat):
        return {**out, "verdict": "insufficient_n", "reason": "no scored runs"}
    above_all, below_any = True, False
    for s in sigmas:
        _, nA, pA, loA, hiA = _rate(_scored(rows, base, **{factor: s}), cfg.confidence)
        _, nB, pB, loB, hiB = _rate(_scored(rows, treat, **{factor: s}), cfg.confidence)
        out["per_sigma"].append({"sigma": s, "base": [nA, pA, loA, hiA], "treat": [nB, pB, loB, hiB]})
        above_all &= bool(pB >= pA)
        below_any |= bool(hiB < loA)
    mono = True
    for arm in (base, treat):
        rs = _scored(rows, arm)
        rho, p = permutation_p_spearman([float(r[factor]) for r in rs], [1.0 if r["success"] else 0.0 for r in rs], n_perm, cfg.seed)
        out["spearman"][arm] = {"rho": rho, "p": p, "n": len(rs)}
        mono &= bool(math.isfinite(rho) and rho < 0 and p < alpha)
    n_min = min(min(x["base"][0], x["treat"][0]) for x in out["per_sigma"])
    out["n_min_per_sigma"] = n_min
    if below_any:
        v, why = "not supported", "treatment below baseline with non-overlapping Wilson CIs at some sigma"
    elif mono and above_all:
        v, why = "supported", "rho < 0 (perm p < alpha) for both arms and treatment >= baseline at every sigma"
    else:
        v, why = "inconclusive", "neither the support nor the reject condition holds"
    if n_min < cfg.min_n_task_claim and v == "supported":
        v, why = "insufficient_n", f"rule met but n = {n_min} < {cfg.min_n_task_claim} per (arm, sigma)"
    return {**out, "verdict": v, "reason": why}


def apply_verdict(hyp: str, status: str, rows: Sequence[dict], th: dict[str, float], *, replayed: Sequence[dict] | None = None,
                  dr: str = "on", cfg: StatsCfg | None = None) -> dict[str, Any]:  # fmt: skip
    """Dispatch on the hypothesis id; exploratory / context / none -> descriptive only.

    Example:
        >>> apply_verdict("H6", "exploratory", [], {})["verdict"]
        'exploratory (no pass/fail claim)'
    """
    if status != "confirmatory":
        return {"hypothesis": hyp, "verdict": "exploratory (no pass/fail claim)" if status == "exploratory" else "descriptive"}
    if hyp == "H1":
        return verdict_h1(rows, th, cfg)
    if hyp == "H2":
        return verdict_h2(replayed or [], th, dr, cfg)
    if hyp == "H3":
        return verdict_h3(rows, th, cfg)
    if hyp == "H4":
        return verdict_h4(rows, th, cfg)
    return {"hypothesis": hyp, "verdict": "descriptive"}
