"""Execution-time report (issue 155, part c) for API-2 button runs: robot time (simulated seconds) and compute time
(wall-clock seconds), per run and summarised per arm and per target cell.

Per run (:func:`run_times`, from ``<run>/orchestrator/{telemetry.npz, result.json}``):

* ``t_contact_s``  simulated time from the first recorder row to API-2's "at contact" row (``metrics.contact_step``).
* ``t_press_s``    simulated time to the first row with the live press flag (``None`` if the button was never pressed).
* ``t_episode_s``  simulated length of the recording.
* ``wall_<stage>_s`` API-2's wall-clock ``timings`` (``generation``, ``execution``, ``total``, ``perception``); in the M4
  sweeps generation replays stored candidate sets, so ``wall_generation_s`` is a cache read, not API-1 latency, and two
  jobs shared each GPU (wall times about 1.4x a single-tenant run).

:func:`latency_table` reads API-1's single-tenant latency study (``latency.csv`` from ``scripts/motiongen/latency_study.py``)
for the live generation cost.

Example:
    >>> quantiles([1.0, 2.0, 3.0, 4.0, 5.0])
    {'n': 5, 'median': 3.0, 'p10': 1.4, 'p90': 4.6}
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["WALL_STAGES", "run_times", "quantiles", "time_table", "latency_table"]

WALL_STAGES = ("generation", "execution", "perception", "total")


def _read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def run_times(run_dir: str | Path) -> dict[str, Any]:
    """Robot and wall times of one API-2 run directory (keys always present; ``None`` when unavailable).

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()); (d / "orchestrator").mkdir()
        >>> np.savez(d / "orchestrator/telemetry.npz", time_s=np.arange(0, 10, 0.02), pressed=np.arange(500) >= 400)
        >>> _ = (d / "orchestrator/result.json").write_text(json.dumps({"metrics": {"contact_step": 350},
        ...                                                              "timings": {"execution_s": 40.0, "total_s": 41.0}}))
        >>> t = run_times(d); t["t_contact_s"], t["t_press_s"], t["t_episode_s"], t["wall_execution_s"], t["wall_perception_s"]
        (7.0, 8.0, 9.98, 40.0, None)
    """
    rd = Path(run_dir) / "orchestrator"
    res = _read_json(rd / "result.json")
    tim = res.get("timings") or {}
    out: dict[str, Any] = {f"wall_{s}_s": (float(tim[f"{s}_s"]) if tim.get(f"{s}_s") is not None else None) for s in WALL_STAGES}
    out.update({"t_contact_s": None, "t_press_s": None, "t_episode_s": None})
    tel = rd / "telemetry.npz"
    if not tel.is_file():
        return out
    z = np.load(tel, allow_pickle=False)
    t = np.asarray(z["time_s"], dtype=float)
    if t.size == 0:
        return out
    t0 = float(t[0])
    out["t_episode_s"] = round(float(t[-1]) - t0, 4)
    cs = (res.get("metrics") or {}).get("contact_step")
    if cs is not None and 0 <= int(cs) < t.size:
        out["t_contact_s"] = round(float(t[int(cs)]) - t0, 4)
    if "pressed" in z.files:
        idx = np.flatnonzero(np.asarray(z["pressed"], dtype=bool))
        if idx.size:
            out["t_press_s"] = round(float(t[idx[0]]) - t0, 4)
    return out


def quantiles(values: Sequence[float | None]) -> dict[str, Any]:
    """``n``, median, 10th and 90th percentile of the non-``None`` values (``None`` statistics when empty).

    Example:
        >>> quantiles([None, 2.0])
        {'n': 1, 'median': 2.0, 'p10': 2.0, 'p90': 2.0}
        >>> quantiles([])["median"] is None
        True
    """
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return {"n": 0, "median": None, "p10": None, "p90": None}
    p10, med, p90 = (round(float(x), 3) for x in np.percentile(v, [10, 50, 90]))
    return {"n": int(v.size), "median": med, "p10": p10, "p90": p90}


def time_table(rows: Sequence[dict], group: Sequence[str], keys: Sequence[str], only_success: Sequence[str] = ()) -> list[dict]:
    """Per group, :func:`quantiles` of each key (columns ``<key>_n/_median/_p10/_p90``); keys in ``only_success`` use
    successful runs only (``success is True``).

    Example:
        >>> rows = [{"arm": "B", "success": True, "t_press_s": 8.0}, {"arm": "B", "success": False, "t_press_s": None}]
        >>> time_table(rows, ["arm"], ["t_press_s"], only_success=["t_press_s"])[0]["t_press_s_median"]
        8.0
    """
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(tuple(r.get(g) for g in group), []).append(r)
    out = []
    for k in sorted(groups, key=lambda t: tuple(str(x) for x in t)):
        rs = groups[k]
        d: dict[str, Any] = {**dict(zip(group, k, strict=True)), "runs": len(rs), "successes": sum(r.get("success") is True for r in rs)}
        for key in keys:
            src = [r for r in rs if r.get("success") is True] if key in only_success else rs
            d.update({f"{key}_{s}": v for s, v in quantiles([r.get(key) for r in src]).items()})
        out.append(d)
    return out


def latency_table(paths: Sequence[str | Path]) -> list[dict]:
    """API-1 single-tenant latency per (schedule, K) from latency-study ``latency.csv`` files: requests, succeeded, and
    the median / min / max of ``total_s`` over all timed requests (rows with ``kind == "latency"``).

    Example:
        >>> import tempfile
        >>> p = Path(tempfile.mkdtemp()) / "latency.csv"
        >>> _ = p.write_text("config,kind,k,state,total_s\\nddim100/scaled,latency,8,SUCCEEDED,80\\nddim100/scaled,latency,8,FAILED,60\\n")
        >>> latency_table([p])
        [{'schedule': 'ddim100/scaled', 'k': 8, 'requests': 2, 'succeeded': 1, 'total_s_median': 70.0, 'total_s_min': 60.0, 'total_s_max': 80.0}]
    """
    acc: dict[tuple, list[tuple[str, float]]] = {}
    for p in paths:
        with Path(p).open(newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("kind") != "latency" or not r.get("total_s"):
                    continue
                acc.setdefault((r["config"], int(float(r["k"]))), []).append((r["state"], float(r["total_s"])))
    out = []
    for (cfg, k), v in sorted(acc.items()):
        tot = np.asarray([x for _, x in v])
        out.append({"schedule": cfg, "k": k, "requests": len(v), "succeeded": sum(s == "SUCCEEDED" for s, _ in v),
                    "total_s_median": round(float(np.median(tot)), 1), "total_s_min": round(float(tot.min()), 1),
                    "total_s_max": round(float(tot.max()), 1)})  # fmt: skip
    return out
