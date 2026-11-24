"""Best-of-K selection replay (issue 151, E2 / H2): every candidate is executed once, selectors are evaluated by lookup.

Valid because candidates are independent and resets are deterministic (DR fixed per seed). For one unit (cell, generation
seed, DR) with candidates in generation order and their outcomes:

* ``S0`` (random feasible) = the EXACT expectation over the feasible candidates among the first K (mean success, mean EE error);
* ``S1`` / ``S2`` / ``S3`` = the outcome of the BEST-score feasible candidate among the first K (ties -> lowest index).
  Score direction is declared per column (``score_direction`` in ``E2.yaml``; defaults in :data:`DEFAULT_DIRECTIONS` match
  the producer, API-1 ``motiongen/api.py``: ``score_s1 = -(131 score)`` and ``score_s2 = -(pre-IK contact error)`` are
  HIGHER-is-better, the raw 131 score ``score_131`` is LOWER-is-better). A score column with no declared or default
  direction is an error, never a silent guess;
* no feasible candidate among the first K -> the request fails (``NO_FEASIBLE_CANDIDATE``): success 0, EE error NaN.

:func:`score_correlations` also checks the declared direction: a lower-is-better score must correlate POSITIVELY with the
per-candidate EE error; a clearly opposite sign is flagged ``inverted?`` (the selectors would be picking the worst candidate).

Example:
    >>> cands = [{"candidate_index": 0, "success": False, "score_s1": 0.1, "cand_feasible": True, "ee_err_world_at_contact_mm": 80.0},
    ...          {"candidate_index": 1, "success": True, "score_s1": 0.9, "cand_feasible": True, "ee_err_world_at_contact_mm": 20.0}]
    >>> select(cands, "random_feasible", 2)["success"], select(cands, "score_s1", 2)["success"], select(cands, "score_s1", 1)["success"]
    (0.5, 1.0, 0.0)
    >>> round(spearman([1, 2, 3, 4], [10, 20, 30, 40]), 6), round(spearman([1, 2, 3, 4], [4, 3, 2, 1]), 6)
    (1.0, -1.0)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from .config import StatsCfg, load_eval_config
from .stats import bootstrap_ci

__all__ = ["rank_average", "group_candidates", "select", "replay", "selection_summary", "paired_selector_diff", "spearman", "score_correlations",
           "is_higher_better", "DEFAULT_DIRECTIONS"]

EE = "ee_err_world_at_contact_mm"
DEFAULT_DIRECTIONS = {"score_s1": "higher", "score_s2": "higher", "score_s3": "higher", "score_131": "lower"}


def _f(v: Any) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return math.nan
    return x


def group_candidates(rows: Sequence[dict], unit_keys: Sequence[str] = ("cell", "generation_seed", "dr")) -> dict[tuple, list[dict]]:
    """Group completed candidate runs by unit, each list sorted by ``candidate_index`` (generation order).

    Example:
        >>> g = group_candidates([{"cell": "c", "generation_seed": 0, "dr": "on", "candidate_index": 1},
        ...                       {"cell": "c", "generation_seed": 0, "dr": "on", "candidate_index": 0}])
        >>> [r["candidate_index"] for r in g[("c", 0, "on")]]
        [0, 1]
    """
    out: dict[tuple, list[dict]] = {}
    for r in rows:
        if r.get("candidate_index") is None:
            continue
        out.setdefault(tuple(r.get(k) for k in unit_keys), []).append(r)
    for k in out:
        out[k].sort(key=lambda r: int(_f(r["candidate_index"])))
    return dict(sorted(out.items(), key=lambda kv: tuple(str(x) for x in kv[0])))


def is_higher_better(col: str, directions: dict[str, str] | None = None) -> bool:
    """Direction of a score column: ``directions[col]``, else :data:`DEFAULT_DIRECTIONS`; undeclared -> ``ValueError``.

    Example:
        >>> is_higher_better("score_s1"), is_higher_better("score_131"), is_higher_better("score_x", {"score_x": "higher"})
        (True, False, True)
    """
    d = (directions or {}).get(col) or DEFAULT_DIRECTIONS.get(col)
    if d not in ("higher", "lower"):
        raise ValueError(f"score direction of {col!r} must be declared 'higher' or 'lower' (E2.yaml score_direction), got {d!r}")
    return d == "higher"


def select(cands: Sequence[dict], selector: str, k: int, feasible_col: str = "cand_feasible", higher_is_better: bool = True) -> dict[str, Any]:
    """Outcome of ``selector`` (``random_feasible`` or a score column) on the first ``k`` candidates.

    Example:
        >>> select([{"candidate_index": 0, "success": True, "cand_feasible": False}], "random_feasible", 1)
        {'success': 0.0, 'ee': nan, 'chosen': None, 'n_feasible': 0}
        >>> c = [{"candidate_index": 0, "success": True, "s": 1.0}, {"candidate_index": 1, "success": False, "s": 5.0}]
        >>> select(c, "s", 2)["chosen"], select(c, "s", 2, higher_is_better=False)["chosen"]
        (1, 0)
    """
    first = list(cands)[:k]
    feas = [c for c in first if c.get(feasible_col, True) is not False]
    if not feas:
        return {"success": 0.0, "ee": math.nan, "chosen": None, "n_feasible": 0}
    if selector == "random_feasible":
        s = float(np.mean([1.0 if c.get("success") is True else 0.0 for c in feas]))
        ees = [_f(c.get(EE)) for c in feas]
        ees = [e for e in ees if math.isfinite(e)]
        return {"success": s, "ee": float(np.mean(ees)) if ees else math.nan, "chosen": "expectation", "n_feasible": len(feas)}
    scored = [c for c in feas if math.isfinite(_f(c.get(selector)))]
    if not scored:
        return {"success": math.nan, "ee": math.nan, "chosen": None, "n_feasible": len(feas)}
    sign = 1.0 if higher_is_better else -1.0
    best = max(scored, key=lambda c: (sign * _f(c[selector]), -int(_f(c["candidate_index"]))))
    return {"success": 1.0 if best.get("success") is True else 0.0, "ee": _f(best.get(EE)), "chosen": int(_f(best["candidate_index"])),
            "n_feasible": len(feas)}  # fmt: skip


def replay(rows: Sequence[dict], selectors: dict[str, str], ks: Sequence[int], *, feasible_col: str = "cand_feasible",
           directions: dict[str, str] | None = None, unit_keys: Sequence[str] = ("cell", "generation_seed", "dr")) -> list[dict]:  # fmt: skip
    """One record per (unit, selector name, K). Selectors whose score column is absent everywhere are skipped.
    ``directions``: score column -> ``higher`` | ``lower`` (else :data:`DEFAULT_DIRECTIONS`).

    Example:
        >>> rows = [{"cell": "c", "generation_seed": 0, "dr": "on", "candidate_index": i, "success": i == 1, "score_s1": float(i)}
        ...         for i in range(2)]
        >>> [(r["selector"], r["k"], r["success"]) for r in replay(rows, {"S0": "random_feasible", "S1": "score_s1"}, [1, 2])]
        [('S0', 1, 0.0), ('S0', 2, 0.5), ('S1', 1, 0.0), ('S1', 2, 1.0)]
    """
    groups = group_candidates(rows, unit_keys)
    present = {name for name, col in selectors.items() if col == "random_feasible" or any(col in r for r in rows)}
    out = []
    for unit, cands in groups.items():
        for name in sorted(present):
            for k in ks:
                col = selectors[name]
                hib = False if col == "random_feasible" else is_higher_better(col, directions)
                r = select(cands, col, k, feasible_col, hib)
                out.append({**dict(zip(unit_keys, unit, strict=True)), "selector": name, "k": int(k), **r})
    return out


def selection_summary(replayed: Sequence[dict], cfg: StatsCfg | None = None, by: Sequence[str] = ("dr", "selector", "k")) -> list[dict]:
    """Per (DR, selector, K): units, mean success with a bootstrap CI over units (S0 is an expectation, so not Wilson), median EE.

    Example:
        >>> s = selection_summary([{"dr": "on", "selector": "S1", "k": 8, "success": 1.0, "ee": 20.0}] * 4, StatsCfg(bootstrap_resamples=200))
        >>> s[0]["n_units"], s[0]["success_mean"], s[0]["ee_median"]
        (4, 1.0, 20.0)
    """
    cfg = cfg or load_eval_config().stats
    groups: dict[tuple, list[dict]] = {}
    for r in replayed:
        groups.setdefault(tuple(r.get(b) for b in by), []).append(r)
    out = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        g = groups[key]
        succ = [r["success"] for r in g if math.isfinite(_f(r["success"]))]
        ee = [r["ee"] for r in g if math.isfinite(_f(r["ee"]))]
        lo, hi = bootstrap_ci(succ, "mean", cfg=cfg)
        elo, ehi = bootstrap_ci(ee, "median", cfg=cfg)
        out.append({**dict(zip(by, key, strict=True)), "n_units": len(succ), "success_mean": float(np.mean(succ)) if succ else math.nan,
                    "success_lo": lo, "success_hi": hi, "ee_n": len(ee), "ee_median": float(np.median(ee)) if ee else math.nan,
                    "ee_median_lo": elo, "ee_median_hi": ehi, "low_n": len(succ) < cfg.low_n_pairs})  # fmt: skip
    return out


def paired_selector_diff(replayed: Sequence[dict], a: str, b: str, k: int, dr: str | None = None, cfg: StatsCfg | None = None,
                         unit_keys: Sequence[str] = ("cell", "generation_seed", "dr")) -> dict[str, Any]:  # fmt: skip
    """Paired success difference ``b - a`` at ``k`` over shared units, with a bootstrap CI (H2 statistic).

    Example:
        >>> rep = [{"cell": c, "generation_seed": 0, "dr": "on", "selector": s, "k": 8, "success": v, "ee": 1.0}
        ...        for c in "abcd" for s, v in (("S0", 0.5), ("S2", 1.0))]
        >>> d = paired_selector_diff(rep, "S0", "S2", 8, cfg=StatsCfg(bootstrap_resamples=200)); d["n_pairs"], d["diff"]
        (4, 0.5)
    """
    cfg = cfg or load_eval_config().stats

    def pick(s):
        return {tuple(r.get(u) for u in unit_keys): r for r in replayed if r["selector"] == s and r["k"] == k and (dr is None or r.get("dr") == dr)}

    A, B = pick(a), pick(b)
    keys = sorted(set(A) & set(B), key=lambda t: tuple(str(x) for x in t))
    d = [_f(B[x]["success"]) - _f(A[x]["success"]) for x in keys]
    d = [x for x in d if math.isfinite(x)]
    lo, hi = bootstrap_ci(d, "mean", cfg=cfg)
    return {"a": a, "b": b, "k": k, "dr": dr, "n_pairs": len(d), "diff": float(np.mean(d)) if d else math.nan, "ci": (lo, hi),
            "ci_excludes_zero": bool(lo > 0 or hi < 0), "low_n": len(d) < cfg.low_n_pairs}  # fmt: skip


def _rank(x: np.ndarray) -> np.ndarray:
    try:
        from scipy.stats import rankdata

        return rankdata(x, method="average") - 1.0
    except ImportError:  # pure-numpy fallback (same average-tie ranks)
        pass
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), float)
    r[order] = np.arange(len(x), dtype=float)
    # average ties
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[order[i : j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def rank_average(x: Sequence[float]) -> np.ndarray:
    """0-based ranks with ties averaged.

    Example:
        >>> rank_average([10, 20, 20, 5]).tolist()
        [1.0, 2.5, 2.5, 0.0]
    """
    return _rank(np.asarray(x, float))


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation (average ranks for ties); NaN when undefined.

    Example:
        >>> round(spearman([1, 2, 2, 3], [1, 3, 2, 4]), 4)
        0.9487
    """
    a, b = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 2:
        return math.nan
    ra, rb = _rank(a), _rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return math.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def score_correlations(rows: Sequence[dict], score_cols: Sequence[str], cfg: StatsCfg | None = None,
                       directions: dict[str, str] | None = None) -> list[dict]:  # fmt: skip
    """Spearman rho of each score vs per-candidate EE error (and vs success), with a cluster bootstrap CI over cells, and
    a check of the declared score direction (``direction_check``: ``ok`` | ``inverted?`` | ``unclear``).

    Example:
        >>> rows = [{"cell": c, "score_s1": -e, "ee_err_world_at_contact_mm": e, "success": e < 30} for c, e in zip("aabbcc", [10, 50, 20, 60, 15, 40])]
        >>> r = score_correlations(rows, ["score_s1"], StatsCfg(bootstrap_resamples=100))[0]; r["rho_ee"], r["n"], r["direction_check"]
        (-1.0, 6, 'ok')
        >>> score_correlations(rows, ["score_s1"], StatsCfg(bootstrap_resamples=100), {"score_s1": "lower"})[0]["direction_check"]
        'inverted?'
    """
    cfg = cfg or load_eval_config().stats
    out = []
    for col in score_cols:
        rs = [r for r in rows if math.isfinite(_f(r.get(col)))]
        if not rs:
            continue
        s = np.array([_f(r[col]) for r in rs])
        e = np.array([_f(r.get(EE)) for r in rs])
        y = np.array([1.0 if r.get("success") is True else 0.0 for r in rs])
        cells = np.array([str(r.get("cell")) for r in rs])
        uniq = sorted(set(cells.tolist()))
        rng = np.random.default_rng(cfg.seed)
        boots = []
        for _ in range(min(cfg.bootstrap_resamples, 2000)):
            pick = rng.choice(len(uniq), size=len(uniq), replace=True)
            idx = np.concatenate([np.where(cells == uniq[j])[0] for j in pick])
            v = spearman(s[idx], e[idx])
            if math.isfinite(v):
                boots.append(v)
        lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots else (math.nan, math.nan)
        rho = spearman(s, e)
        hib = is_higher_better(col, directions)
        want = -1.0 if hib else 1.0  # a good score: lower-is-better -> rises with EE error; higher-is-better -> falls
        if math.isfinite(lo) and math.isfinite(hi) and (lo > 0 or hi < 0):
            check = "ok" if (lo > 0) == (want > 0) else "inverted?"
        elif math.isfinite(rho) and len(rs) >= 3 and abs(rho) == 1.0:
            check = "ok" if (rho > 0) == (want > 0) else "inverted?"
        else:
            check = "unclear"
        out.append({"score": col, "direction": "higher" if hib else "lower", "n": len(rs), "rho_ee": rho, "rho_ee_lo": lo,
                    "rho_ee_hi": hi, "rho_success": spearman(s, y), "direction_check": check})  # fmt: skip
    return out
