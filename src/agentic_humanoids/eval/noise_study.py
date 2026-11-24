"""Issue 096 analysis checks: success-vs-sigma monotonicity and the empirical-vs-037 reachability boundary.

* :func:`monotonicity` -- per (DR, arm, noise series): success rate (Wilson CI) at each sigma, ascending. ``monotone_point``
  = the point estimates never increase; ``monotone_within_ci`` = no step where the next level's Wilson lower bound is above
  this level's upper bound (096: "success at sigma_i >= success at sigma_i+1 within CI overlap"). The baseline level
  (sigma 0) is axis-independent and shared by every series.
* :func:`boundary_vs_037` -- per reachable (037) cell, per (DR, arm): runs and successes at the baseline level; cells 037
  calls reachable but with 0 successes across all seeds are flagged ``zero_success``; ``near_boundary`` = 037 margin below
  ``margin_m`` or a grid neighbour (one z or y step, same depth) that is out of workspace.

Example:
    >>> rows = [{"dr": "on", "arm": "B", "sigma_cm": s, "noise_axis": "iso", "success": ok} for s, ok in
    ...         [(0, True), (0, True), (2, True), (2, False), (8, False), (8, False)]]
    >>> m = monotonicity(rows, "sigma_cm", ["noise_axis"], 0)[0]
    >>> m["levels"], m["success"], m["monotone_point"], m["monotone_within_ci"]
    ('0;2;8', '1.000;0.500;0.000', True, True)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from .stats import wilson_interval

__all__ = ["monotonicity", "boundary_vs_037", "grid_neighbours"]


def _num(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def _series_rows(rows: Sequence[dict], factor: str, series: Sequence[str], key: tuple, baseline: Any) -> list[dict]:
    out = []
    for r in rows:
        if r.get(factor) is None:
            continue
        is_base = baseline is not None and _num(r.get(factor)) == _num(baseline)
        if is_base or tuple(r.get(s) for s in series) == key:
            out.append(r)
    return out


def monotonicity(rows: Sequence[dict], factor: str, series: Sequence[str] = (), baseline_level: Any = None,
                 confidence: float = 0.95) -> list[dict[str, Any]]:  # fmt: skip
    """Monotonicity of success in ``factor`` per (dr, arm, series key); completed (``ok``) rows only should be passed.

    Example:
        >>> r = [{"dr": "on", "arm": "A", "sigma_cm": s, "success": ok} for s, ok in [(0, False)] * 20 + [(2, True)] * 20]
        >>> m = monotonicity(r, "sigma_cm")[0]; m["monotone_point"], m["monotone_within_ci"], m["violations"]
        (False, False, '0->2')
    """
    keys = sorted({(r.get("dr"), r.get("arm")) for r in rows if r.get(factor) is not None}, key=lambda t: tuple(str(x) for x in t))
    out = []
    for dr, arm in keys:
        sub = [r for r in rows if r.get("dr") == dr and r.get("arm") == arm]
        skeys = sorted({tuple(r.get(s) for s in series) for r in sub
                        if baseline_level is None or _num(r.get(factor)) != _num(baseline_level)}, key=str) or [tuple(None for _ in series)]  # fmt: skip
        for sk in skeys:
            rs = _series_rows(sub, factor, series, sk, baseline_level) if series else [r for r in sub if r.get(factor) is not None]
            levels = sorted({_num(r[factor]) for r in rs})
            stats = []
            for lv in levels:
                g = [r for r in rs if _num(r[factor]) == lv]
                k, n = sum(1 for r in g if r.get("success") is True), len(g)
                lo, hi = wilson_interval(k, n, confidence)
                stats.append((lv, k, n, k / n if n else math.nan, lo, hi))
            point = all(stats[i][3] >= stats[i + 1][3] for i in range(len(stats) - 1))
            viol = [f"{_lvl(stats[i][0])}->{_lvl(stats[i + 1][0])}" for i in range(len(stats) - 1) if stats[i + 1][4] > stats[i][5]]
            out.append({"dr": dr, "arm": arm, **dict(zip(series, sk, strict=True)), "levels": ";".join(_lvl(s[0]) for s in stats),
                        "n": ";".join(str(s[2]) for s in stats), "success": ";".join(f"{s[3]:.3f}" for s in stats),
                        "wilson_lo": ";".join(f"{s[4]:.3f}" for s in stats), "wilson_hi": ";".join(f"{s[5]:.3f}" for s in stats),
                        "monotone_point": point, "monotone_within_ci": not viol, "violations": ",".join(viol)})  # fmt: skip
    return out


def _lvl(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:g}"


def grid_neighbours(cell: Any, cells: Sequence[Any], axes: dict[str, Sequence[float]]) -> list[Any]:
    """Cells one grid step away in z or y at the same depth.

    Example:
        >>> from types import SimpleNamespace as C
        >>> cs = [C(id=f"{z}_{y}", z=z, y=y, depth=0.3) for z in (0.9, 1.0) for y in (-0.2, 0.0)]
        >>> sorted(c.id for c in grid_neighbours(cs[0], cs, {"z": [0.9, 1.0], "y": [-0.2, 0.0]}))
        ['0.9_0.0', '1.0_-0.2']
    """
    zs, ys = [float(v) for v in axes.get("z", [])], [float(v) for v in axes.get("y", [])]

    def idx(vals: list[float], v: float) -> int | None:
        for i, x in enumerate(vals):
            if abs(x - float(v)) < 1e-6:
                return i
        return None

    iz, iy = idx(zs, cell.z), idx(ys, cell.y)
    out = []
    for c in cells:
        if c is cell or abs(float(c.depth) - float(cell.depth)) > 1e-6:
            continue
        jz, jy = idx(zs, c.z), idx(ys, c.y)
        if None in (iz, iy, jz, jy):
            continue
        if abs(jz - iz) + abs(jy - iy) == 1:
            out.append(c)
    return out


def boundary_vs_037(rows: Sequence[dict], cells_file: Any, baseline: dict[str, Any] | None = None,
                    margin_m: float = 0.03) -> list[dict[str, Any]]:  # fmt: skip
    """One record per (reachable cell present in ``rows``, dr, arm) at the ``baseline`` factor levels (e.g. sigma 0).

    Example:
        >>> from agentic_humanoids.eval.protocol import load_cells
        >>> cf = load_cells()
        >>> rows = [{"cell": "z0.90_y-0.20_d0.30", "dr": "on", "arm": "B", "sigma_cm": 0, "success": False}] * 2
        >>> b = boundary_vs_037(rows, cf, {"sigma_cm": 0})[0]
        >>> b["zero_success"], b["near_boundary"], b["out_of_workspace_neighbours"]
        (True, True, 'z0.90_y-0.40_d0.30')
    """
    by_id = {c.id: c for c in cells_file.cells}
    base = baseline or {}
    sel = [r for r in rows if r.get("cell") in by_id and all(_num(r.get(k)) == _num(v) or r.get(k) == v for k, v in base.items())]
    keys = sorted({(r["cell"], r.get("dr"), r.get("arm")) for r in sel}, key=lambda t: tuple(str(x) for x in t))
    out = []
    for cid, dr, arm in keys:
        c = by_id[cid]
        g = [r for r in sel if r["cell"] == cid and r.get("dr") == dr and r.get("arm") == arm]
        k = sum(1 for r in g if r.get("success") is True)
        oow = [n.id for n in grid_neighbours(c, cells_file.cells, cells_file.axes) if not n.reachable]
        near = bool(oow) or float(c.margin_m) < float(margin_m)
        out.append({"cell": cid, "z": c.z, "y": c.y, "depth": c.depth, "hand": c.hand, "dr": dr, "arm": arm, "reachable_037": c.reachable,
                    "margin_m": c.margin_m, "n": len(g), "successes": k, "zero_success": k == 0 and len(g) > 0,
                    "near_boundary": near, "out_of_workspace_neighbours": ",".join(sorted(oow))})  # fmt: skip
    return out
