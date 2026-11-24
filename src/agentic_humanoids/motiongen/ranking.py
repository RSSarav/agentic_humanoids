"""Candidate filtering & best-of-K ranking (issue 131).

Hard gates first (pipeline/IK reject reasons, 043/044 validation errors, contact error above a bound); then a weighted
sum of normalised terms, lower is better: ``score = sum_i w_i * min(raw_i / sat_i, 1)``. Weights and saturation
constants live in ``configs/motiongen/ranking.yaml``. A term that is unavailable for every candidate (e.g. no motion
array, no 044 report) is skipped and listed in ``skipped_terms``, never scored as zero; a term missing for only some
candidates scores 1 (worst) for those. Ties break on ``(seed, index)``.

Scorers are pluggable by name (:func:`register_scorer`), so experiment 151 can add a rollout-based "trackability" term
by registering it and giving it a weight in the YAML, without editing this module.

Pure numpy; any env. Ranking K=8 takes about a millisecond (the arrays are already in memory).

Example:
    >>> from agentic_humanoids.schemas import CanonicalMotion
    >>> cands = [RankCandidate(0, 0, None, [], {"contact_error_m": 0.04}),
    ...          RankCandidate(1, 0, None, [], {"contact_error_m": 0.01}),
    ...          RankCandidate(2, 0, None, ["heading_too_large"], {"contact_error_m": 0.0})]
    >>> r = rank(cands)
    >>> r.order, r.selected_index, r.table[2]["gate_reasons"]
    ([1, 0, 2], 1, ['heading_too_large'])
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import yaml

from agentic_humanoids.common.errors import ErrorInfo, make_error
from agentic_humanoids.schemas import CanonicalMotion

from .config import repo_root

__all__ = ["RankCandidate", "RankedResult", "rank", "register_scorer", "SCORERS", "load_ranking_config"]

Scorer = Callable[["RankCandidate", dict], "float | None"]

#: name -> scorer returning the RAW value of the term (or None when unavailable for this candidate)
SCORERS: dict[str, Scorer] = {}


def register_scorer(name: str) -> Callable[[Scorer], Scorer]:
    """Decorator: register a scorer under ``name`` (its weight comes from ``ranking.yaml: weights.<name>``).

    Example:
        >>> @register_scorer("always_half")
        ... def _half(c, ctx): return 0.5
        >>> "always_half" in SCORERS
        True
    """

    def deco(fn: Scorer) -> Scorer:
        SCORERS[name] = fn
        return fn

    return deco


@dataclass
class RankCandidate:
    """One candidate as the ranker sees it.

    Attributes:
        index: candidate index within the request. seed: sampling seed.
        motion: the CanonicalMotion (after IK), or None (array terms are then unavailable).
        reject_reasons: reasons already found upstream (pipeline filters, IK errors); non-empty gates the candidate.
        metrics: precomputed numbers, e.g. ``contact_error_m``, ``contact_error_pre_ik_m``, ``ik_correction_m``.

    Example:
        >>> RankCandidate(3, 0, None, [], {"contact_error_m": 0.01}).index
        3
    """

    index: int
    seed: int
    motion: CanonicalMotion | None = None
    reject_reasons: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class RankedResult:
    """Ranking outcome. ``order`` lists candidate indices best first (gated ones last, in index order);
    ``table`` has one row per candidate (input order) with ``gated``, ``gate_reasons``, ``terms`` and ``score``;
    ``error`` is ``NO_FEASIBLE_CANDIDATE`` when every candidate is gated.

    Example:
        >>> r = rank([RankCandidate(0, 0, None, [], {"contact_error_m": 0.02})]); r.selected_index, r.skipped_terms[:2]
        (0, ['correction_magnitude', 'foot_skate'])
    """

    order: list[int]
    selected_index: int | None
    table: list[dict[str, Any]]
    skipped_terms: list[str]
    weights: dict[str, float]
    elapsed_ms: float
    error: ErrorInfo | None = None

    def row(self, index: int) -> dict[str, Any]:
        """Row of candidate ``index``.

        Example:
            >>> r = rank([RankCandidate(4, 0, None, [], {"contact_error_m": 0.0})]); r.row(4)["score"]
            0.0
        """
        return next(t for t in self.table if t["index"] == index)


def load_ranking_config(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """``configs/motiongen/ranking.yaml`` with ``overrides`` merged on top (one level deep per section).

    Example:
        >>> load_ranking_config({"weights": {"contact_error": 1.0}})["weights"]["contact_error"]
        1.0
    """
    with open(repo_root() / "configs" / "motiongen" / "ranking.yaml") as f:
        cfg = yaml.safe_load(f)
    for k, v in (overrides or {}).items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = copy.deepcopy(v)
    return cfg


# ----------------------------------------------------------------------------------------------- built-in scorers
@register_scorer("contact_error")
def _contact_error(c: RankCandidate, ctx: dict) -> float | None:
    v = c.metrics.get("contact_error_m")
    return None if v is None else float(v)


@register_scorer("correction_magnitude")
def _correction(c: RankCandidate, ctx: dict) -> float | None:
    v = c.metrics.get("ik_correction_m")
    return None if v is None else float(v)


@register_scorer("max_joint_speed")
def _max_speed(c: RankCandidate, ctx: dict) -> float | None:
    if c.motion is None or c.motion.num_frames < 2:
        return None
    from agentic_humanoids.adapter.validate import velocity_limits

    v = np.abs(np.diff(c.motion.q.astype(np.float64), axis=0)) * c.motion.fps
    return float((v / velocity_limits()[None]).max())


@register_scorer("max_joint_accel")
def _max_accel(c: RankCandidate, ctx: dict) -> float | None:
    if c.motion is None or c.motion.num_frames < 3:
        return None
    a = np.abs(np.diff(c.motion.q.astype(np.float64), n=2, axis=0)) * c.motion.fps**2
    return float(a.max())


@register_scorer("foot_skate")
def _foot_skate(c: RankCandidate, ctx: dict) -> float | None:
    if "foot_skate_m" in c.metrics:
        return float(c.metrics["foot_skate_m"])
    st = ((c.motion.validation if c.motion is not None else {}) or {}).get("stats", {}).get("contact")
    return None if not st or st.get("max_skate_m") is None else float(st["max_skate_m"])


@register_scorer("heading_deviation")
def _heading(c: RankCandidate, ctx: dict) -> float | None:
    if c.motion is None:
        return None
    q = c.motion.root_quat.astype(np.float64)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    d = np.angle(np.exp(1j * (yaw - yaw[0])))
    return float(np.degrees(np.abs(d).max()))


# ----------------------------------------------------------------------------------------------- ranking
def _gates(c: RankCandidate, g: dict) -> list[str]:
    reasons: list[str] = []
    if g.get("reject_reasons", True):
        reasons += [str(r) for r in c.reject_reasons]
    if g.get("validation_errors", True) and c.motion is not None:
        ignore = set(g.get("ignore_validation_codes") or [])
        for e in (c.motion.validation or {}).get("errors", []):
            code = e.get("code") if isinstance(e, dict) else str(e)
            if code not in ignore:
                reasons.append(f"validation:{code}")
    lim = g.get("max_contact_error_m")
    err = c.metrics.get("contact_error_m")
    if lim is not None and err is not None and float(err) > float(lim) and "hand_error_exceeds_max" not in reasons:
        reasons.append("contact_error_exceeds_max")
    return reasons


def rank(candidates: list[RankCandidate], cfg: dict[str, Any] | None = None, ctx: dict | None = None) -> RankedResult:
    """Gate, score and order K candidates (see module docs).

    Args:
        candidates: the K candidates (any order; indices must be unique).
        cfg: ranking config (default ``configs/motiongen/ranking.yaml``); ``weights`` may name any registered scorer.
        ctx: free-form context passed to every scorer (e.g. the request target).

    Returns:
        :class:`RankedResult` (``selected_index`` None and ``error`` NO_FEASIBLE_CANDIDATE when all are gated).

    Example:
        >>> cs = [RankCandidate(i, s, None, [], {"contact_error_m": e}) for i, s, e in [(0, 1, 0.02), (1, 0, 0.02)]]
        >>> rank(cs).order                      # equal scores -> lower seed first
        [1, 0]
        >>> rank([RankCandidate(0, 0, None, ["x"])]).error.code.value
        'NO_FEASIBLE_CANDIDATE'
    """
    t0 = time.perf_counter()
    cfg = cfg or load_ranking_config()
    ctx = ctx or {}
    weights = {k: float(v) for k, v in cfg.get("weights", {}).items() if float(v) != 0.0}
    sat = cfg.get("saturation", {})
    unknown = [k for k in weights if k not in SCORERS]
    raw: dict[str, list[float | None]] = {k: [SCORERS[k](c, ctx) for c in candidates] for k in weights if k in SCORERS}
    skipped = sorted(unknown + [k for k, vals in raw.items() if all(v is None for v in vals)])
    used = [k for k in raw if k not in skipped]
    table: list[dict[str, Any]] = []
    for i, c in enumerate(candidates):
        gates = _gates(c, cfg.get("gates", {}))
        terms: dict[str, dict[str, float | None]] = {}
        score = 0.0
        for k in used:
            r = raw[k][i]
            s = float(sat.get(k, 1.0))
            norm = 1.0 if r is None else float(min(max(r, 0.0) / s, 1.0)) if s > 0 else 0.0
            terms[k] = {"raw": r, "norm": norm, "weight": weights[k]}
            score += weights[k] * norm
        table.append({"index": int(c.index), "seed": int(c.seed), "gated": bool(gates), "gate_reasons": gates,
                      "terms": terms, "score": None if gates else round(score, 9)})  # fmt: skip
    ok = [t for t in table if not t["gated"]]
    tie = cfg.get("tie_break", ["seed", "index"])
    ok.sort(key=lambda t: (t["score"], *[t[k] for k in tie]))
    order = [t["index"] for t in ok] + sorted(t["index"] for t in table if t["gated"])
    err = None
    if not ok:
        err = make_error("NO_FEASIBLE_CANDIDATE", f"all {len(candidates)} candidates were rejected", stage="rank",
                         detail={"reasons": {str(t["index"]): t["gate_reasons"] for t in table}})  # fmt: skip
    return RankedResult(order=order, selected_index=ok[0]["index"] if ok else None, table=table, skipped_terms=skipped,
                        weights=weights, elapsed_ms=(time.perf_counter() - t0) * 1000.0, error=err)  # fmt: skip
