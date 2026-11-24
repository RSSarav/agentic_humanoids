"""Latency-reduction experiment helpers (issue 033.2): guide-schedule variants, Pareto front and the go/no-go rule.

A configuration is ``(respacing, guide variant)``. Guide variants (033.1 ``guide_steps``):

* ``default``: 10 gradient steps per denoising step, 500 when the respaced step index ``t < 10`` (upstream);
* ``scaled``:  the 500-step burst is shortened to 100 steps and keyed on the last ``10 * N / 1000`` respaced steps;
* ``noburst``: 10 gradient steps everywhere.

Selection rule (spec 033.2): the fastest configuration with ``error <= baseline + 2 cm`` and
``rejection <= baseline + 10 pp`` and ``speedup >= 2x`` is adopted (go); otherwise keep the default (no-go).

Pure python; any env.

Example:
    >>> guide_variant("ddim100", "scaled")
    {'steps': 10, 'final_steps': 100, 'final_t_below': 1}
    >>> rows = [{"config": "default", "latency_s": 100, "err_m": 0.05, "reject": 0.1},
    ...         {"config": "fast", "latency_s": 20, "err_m": 0.06, "reject": 0.12},
    ...         {"config": "faster", "latency_s": 10, "err_m": 0.09, "reject": 0.1}]
    >>> select_config(rows, "default")["choice"], [r["config"] for r in pareto_front(rows)]
    ('fast', ['faster', 'fast', 'default'])
"""

from __future__ import annotations

from typing import Any

__all__ = ["RESPACINGS", "GUIDE_VARIANTS", "n_steps", "guide_variant", "total_guide_steps", "pareto_front", "select_config"]

RESPACINGS = (None, "ddim250", "ddim100", "ddim50")
GUIDE_VARIANTS = ("default", "scaled", "noburst")


def n_steps(respacing: str | None) -> int:
    """Number of denoising steps of a respacing string (``None`` = 1000).

    Example:
        >>> n_steps(None), n_steps("ddim50"), n_steps("10,20")
        (1000, 50, 30)
    """
    if not respacing:
        return 1000
    if respacing.startswith("ddim"):
        return int(respacing[4:])
    return sum(int(x) for x in respacing.split(","))


def guide_variant(respacing: str | None, variant: str) -> dict[str, int]:
    """``guide_steps`` dict for a variant at a respacing.

    Example:
        >>> guide_variant(None, "default"), guide_variant(None, "noburst")["final_steps"]
        ({'steps': 10, 'final_steps': 500, 'final_t_below': 10}, 10)
    """
    n = n_steps(respacing)
    if variant == "default":
        return {"steps": 10, "final_steps": 500, "final_t_below": 10}
    if variant == "scaled":
        return {"steps": 10, "final_steps": 100, "final_t_below": max(1, round(10 * n / 1000))}
    if variant == "noburst":
        return {"steps": 10, "final_steps": 10, "final_t_below": 10}
    raise ValueError(f"unknown guide variant {variant!r} (default|scaled|noburst)")


def total_guide_steps(respacing: str | None, variant: str) -> int:
    """Guide gradient steps per sample (computed).

    Example:
        >>> total_guide_steps(None, "default"), total_guide_steps("ddim100", "default"), total_guide_steps("ddim100", "scaled")
        (14900, 5900, 1090)
    """
    n = n_steps(respacing)
    g = guide_variant(respacing, variant)
    tb = min(g["final_t_below"], n)
    return (n - tb) * g["steps"] + tb * g["final_steps"]


def pareto_front(rows: list[dict[str, Any]], keys: tuple[str, ...] = ("latency_s", "err_m", "reject")) -> list[dict]:
    """Rows not dominated on all ``keys`` (lower is better), sorted by the first key.

    Example:
        >>> pareto_front([{"latency_s": 1, "err_m": 2, "reject": 0}, {"latency_s": 2, "err_m": 3, "reject": 0}])
        [{'latency_s': 1, 'err_m': 2, 'reject': 0}]
    """
    front = []
    for r in rows:
        dom = any(all(o[k] <= r[k] for k in keys) and any(o[k] < r[k] for k in keys) for o in rows if o is not r)
        if not dom:
            front.append(r)
    return sorted(front, key=lambda r: r[keys[0]])


def select_config(rows: list[dict[str, Any]], baseline: str, max_derr_m: float = 0.02, max_dreject: float = 0.10,
                  min_speedup: float = 2.0) -> dict[str, Any]:  # fmt: skip
    """Apply the 033.2 rule. Returns ``{"choice", "go", "speedup", "reason", "eligible"}``.

    Example:
        >>> rows = [{"config": "b", "latency_s": 10, "err_m": 0.05, "reject": 0.0},
        ...         {"config": "x", "latency_s": 6, "err_m": 0.05, "reject": 0.0}]
        >>> r = select_config(rows, "b"); r["go"], r["choice"], r["reason"]
        (False, 'b', 'fastest eligible speedup 1.67x < 2.0x')
    """
    base = next(r for r in rows if r["config"] == baseline)
    elig = [r for r in rows if r["err_m"] <= base["err_m"] + max_derr_m and r["reject"] <= base["reject"] + max_dreject]
    best = min(elig, key=lambda r: r["latency_s"])
    sp = base["latency_s"] / max(best["latency_s"], 1e-9)
    if best["config"] == baseline or sp < min_speedup:
        return {"choice": baseline, "go": False, "speedup": round(sp, 2), "eligible": [r["config"] for r in elig],
                "reason": f"fastest eligible speedup {sp:.2f}x < {min_speedup}x"}
    return {"choice": best["config"], "go": True, "speedup": round(sp, 2), "eligible": [r["config"] for r in elig],
            "reason": f"{best['config']} is {sp:.2f}x faster within +{100 * max_derr_m:.0f} cm / +{100 * max_dreject:.0f} pp"}
