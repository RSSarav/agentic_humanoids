"""Three-tier acceptance gates (R3 section 3.4): T1 reference quality, T2 tracking quality, T3 task success.

The thresholds live in ``configs/eval_gates.yaml`` (:class:`~agentic_humanoids.eval.config.GateSpec`); this module only
evaluates them against a list of per-run metric rows (see :func:`agentic_humanoids.eval.metrics.flatten_metrics`).

Semantics of one gate:

* the rows it looks at are those whose ``key`` matches ``applies`` (regex search) and not ``exclude``, and which satisfy
  ``requires`` (e.g. "commanded penetration >= 15 mm"); rows lacking the metric are skipped (``n`` counts evaluated rows);
* ``stat == "value"``: every evaluated run must pass; the reported value is the worst run;
  other stats (mean, median, p90, p95, max, min, rate, wilson_lower) reduce the runs first;
* fewer than ``min_n`` evaluated runs gives status ``insufficient_n`` (T3 needs n >= 50); no evaluable run gives
  ``not_evaluated`` with the reason. A gate is never silently skipped or counted as passed.

Example:
    >>> rows = [{"key": "a_Pick_1", "mpjpe_l_mm": 21.0, "fell_int": 0}, {"key": "a_Sit_0", "mpjpe_l_mm": 40.0, "fell_int": 0}]
    >>> res = {r.id: r for r in evaluate_gates(rows, tiers=("T2",))}
    >>> res["t2.mpjpe_l_mm"].status, res["t2.mpjpe_l_relaxed_mm"].status, res["t2.falls"].value
    ('pass', 'pass', 0.0)
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

from .config import EvalGatesConfig, GateSpec, load_eval_config
from .stats import wilson_interval

__all__ = ["GateResult", "evaluate_gates", "tier_verdicts", "check_op"]


@dataclass
class GateResult:
    """Outcome of one gate on a set of runs.

    ``status`` is one of ``pass``, ``fail``, ``not_evaluated``, ``insufficient_n``. ``goal_met`` is None when the gate has no
    goal or was not evaluated. ``failing`` lists up to five failing run keys for ``stat == "value"`` gates.

    Example:
        >>> GateResult("x", "T2", "m", "value", "<=", 30.0, None, 21.6, 14, 14, True, None, "pass").status
        'pass'
    """

    id: str
    tier: str
    metric: str
    stat: str
    op: str
    gate: float | list[float]
    goal: float | list[float] | None
    value: float | None
    n: int
    n_selected: int
    passed: bool | None
    goal_met: bool | None
    status: str
    provisional: bool = False
    reason: str = ""
    failing: list[str] = field(default_factory=list)
    basis: str = ""

    def to_dict(self) -> dict:
        """JSON-able dict of the result.

        Example:
            >>> GateResult("x", "T1", "m", "value", "<=", 1.0, None, 0.5, 1, 1, True, None, "pass").to_dict()["id"]
            'x'
        """
        return asdict(self)


def check_op(value: float, op: str, thr: float | Sequence[float]) -> bool:
    """Compare ``value`` against a threshold with ``<=``, ``>=``, ``==`` or ``in`` ([lo, hi]).

    Example:
        >>> check_op(12.0, "in", [10, 20]), check_op(25.0, "<=", 25.0), check_op(0.7, ">=", 0.8)
        (True, True, False)
    """
    if op == "<=":
        return value <= thr + 1e-12  # type: ignore[operator]
    if op == ">=":
        return value >= thr - 1e-12  # type: ignore[operator]
    if op == "==":
        return abs(value - thr) < 1e-9  # type: ignore[operator]
    if op == "in":
        return thr[0] - 1e-12 <= value <= thr[1] + 1e-12  # type: ignore[index]
    raise ValueError(f"unknown op {op!r}")


def _num(v) -> float | None:
    if v is None or isinstance(v, str):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _requires_ok(row: dict, req: dict | None) -> bool:
    if not req:
        return True
    v = _num(row.get(req["field"]))
    return v is not None and check_op(v, req["op"], req["value"])


def _worst(vals: np.ndarray, op: str, thr) -> float:
    if op == "<=":
        return float(vals.max())
    if op == ">=":
        return float(vals.min())
    if op == "in":
        dist = np.maximum(thr[0] - vals, vals - thr[1])
        return float(vals[int(np.argmax(dist))])
    return float(vals[int(np.argmax(np.abs(vals - thr)))])


def _reduce(vals: np.ndarray, stat: str) -> float:
    if stat == "mean" or stat == "rate":
        return float(vals.mean())
    if stat == "median":
        return float(np.median(vals))
    if stat == "p90":
        return float(np.percentile(vals, 90))
    if stat == "p95":
        return float(np.percentile(vals, 95))
    if stat == "max":
        return float(vals.max())
    if stat == "min":
        return float(vals.min())
    if stat == "wilson_lower":
        return float(wilson_interval(int(round(vals.sum())), len(vals))[0])
    raise ValueError(f"unknown stat {stat!r}")


def _evaluate_one(g: GateSpec, rows: list[dict]) -> GateResult:
    sel = [
        r
        for r in rows
        if re.search(g.applies, str(r.get("key", "")))
        and not (g.exclude and re.search(g.exclude, str(r.get("key", ""))))
    ]
    base = dict(id=g.id, tier=g.tier, metric=g.metric, stat=g.stat, op=g.op, gate=g.gate, goal=g.goal,
                provisional=g.provisional, basis=g.basis, n_selected=len(sel))  # fmt: skip
    if not sel:
        return GateResult(**base, value=None, n=0, passed=None, goal_met=None, status="not_evaluated",
                          reason=f"no run key matches applies={g.applies!r}")  # fmt: skip
    req = [r for r in sel if _requires_ok(r, g.requires)]
    if not req:
        return GateResult(**base, value=None, n=0, passed=None, goal_met=None, status="not_evaluated",
                          reason=f"precondition not met in any run: {g.requires}")  # fmt: skip
    pairs = [(r["key"], _num(r.get(g.metric))) for r in req]
    pairs = [(k, v) for k, v in pairs if v is not None]
    if not pairs:
        return GateResult(**base, value=None, n=0, passed=None, goal_met=None, status="not_evaluated",
                          reason=f"metric {g.metric!r} missing in all {len(req)} selected runs")  # fmt: skip
    keys = [k for k, _ in pairs]
    vals = np.array([v for _, v in pairs])
    n = len(vals)
    if g.stat == "value":
        ok = np.array([check_op(v, g.op, g.gate) for v in vals])
        value = _worst(vals, g.op, g.gate)
        passed = bool(ok.all())
        goal_met = None if g.goal is None else bool(all(check_op(v, g.op, g.goal) for v in vals))
        failing = [k for k, o in zip(keys, ok, strict=True) if not o][:5]
    else:
        value = _reduce(vals, g.stat)
        passed = check_op(value, g.op, g.gate)
        goal_met = None if g.goal is None else check_op(value, g.op, g.goal)
        failing = []
    status = "pass" if passed else "fail"
    reason = f"{n} of {len(sel)} selected runs had the metric" if n < len(sel) else ""
    if n < g.min_n:
        status, reason = "insufficient_n", f"n={n} < min_n={g.min_n}; value shown but no verdict"
        passed = goal_met = None
    return GateResult(
        **base,
        value=value,
        n=n,
        passed=passed,
        goal_met=goal_met,
        status=status,
        reason=reason,
        failing=failing,
    )


def evaluate_gates(
    rows: Sequence[dict],
    cfg: EvalGatesConfig | None = None,
    tiers: Sequence[str] = ("T1", "T2", "T3"),
) -> list[GateResult]:
    """Evaluate every configured gate of ``tiers`` on ``rows`` (one flat metric dict per run, each with a ``key``).

    Example:
        >>> rows = [{"key": f"r{i}", "pressed_int": int(i < 45), "fell_int": 0, "unintended_contacts": 0} for i in range(50)]
        >>> res = {r.id: r for r in evaluate_gates(rows, tiers=("T3",))}
        >>> res["t3.press_rate"].value, res["t3.press_rate"].status, round(res["t3.press_wilson_lower"].value, 3)
        (0.9, 'pass', 0.786)
    """
    cfg = cfg or load_eval_config()
    rows = list(rows)
    return [_evaluate_one(g, rows) for g in cfg.gates if g.tier in tiers]


def tier_verdicts(results: Sequence[GateResult]) -> dict[str, dict]:
    """Per tier: counts and a verdict. ``fail`` if any non-provisional gate failed; ``pass`` if all non-provisional gates passed;
    otherwise ``incomplete`` (some gates not evaluated or lacking n). Provisional gates are counted but never decide.

    Example:
        >>> rs = [GateResult("a", "T2", "m", "value", "<=", 1.0, None, 2.0, 3, 3, False, None, "fail"),
        ...       GateResult("b", "T2", "m", "value", "<=", 1.0, None, 0.5, 3, 3, True, None, "pass")]
        >>> tier_verdicts(rs)["T2"]["verdict"]
        'fail'
    """
    out: dict[str, dict] = {}
    for r in results:
        t = out.setdefault(
            r.tier,
            {
                "pass": 0,
                "fail": 0,
                "not_evaluated": 0,
                "insufficient_n": 0,
                "verdict": "pass",
                "goals_met": 0,
            },
        )
        t[r.status] += 1
        if r.goal_met:
            t["goals_met"] += 1
    for tier, t in out.items():
        decisive = [r for r in results if r.tier == tier and not r.provisional]
        if any(r.status == "fail" for r in decisive):
            t["verdict"] = "fail"
        elif any(r.status in ("not_evaluated", "insufficient_n") for r in decisive):
            t["verdict"] = "incomplete"
    return out
