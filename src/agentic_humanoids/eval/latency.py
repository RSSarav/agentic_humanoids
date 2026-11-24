"""Per-stage latency tables from recorded timings (issue 092). This module times nothing: it only reads ``timings``.

Input: a list of result dicts (``ExecutionResult``/``TaskResult``/``MotionResult`` dumped with ``model_dump()``) each with a
``timings`` mapping and optionally ``motion_timings`` (the ``MotionResult.timings`` of its generation job: ``sample_s,
retarget_s, refine_s, ik_s``), ``exec_sim_s``, ``regrounding_wait_s``, ``cache_hit``, ``arm``.
Missing stages are NaN, never 0; cached and uncached runs are never pooled; medians and p90 are exactly ``numpy.percentile``.

Example:
    >>> res = [{"timings": {"generation_s": 60.0, "execution_s": 10.0, "total_s": 71.0}, "exec_sim_s": 10.0, "cache_hit": False}]
    >>> row = latency_rows(res)[0]; row["total_s"], row["real_time_factor"], round(row["residual_frac"], 4)
    (71.0, 1.0, 0.0141)
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

__all__ = ["STAGES", "latency_rows", "latency_summary"]

NAN = float("nan")
#: Columns reported per run (seconds unless noted).
STAGES = (
    "perception_s", "llm_s", "queue_s", "gen_sample_s", "gen_retarget_s", "gen_refine_s", "gen_ik_s",
    "generation_s", "adapt_s", "exec_wall_s", "exec_sim_s", "regrounding_wait_s", "total_s",
)  # fmt: skip
_TOP = ("perception_s", "llm_s", "queue_s", "generation_s", "adapt_s", "exec_wall_s")


def _f(d: dict, k: str) -> float:
    v = d.get(k)
    return NAN if v is None else float(v)


def latency_rows(results: Sequence[dict], residual_flag_frac: float = 0.05) -> list[dict]:
    """One flat row per result: stage columns, ``real_time_factor = exec_sim_s / exec_wall_s``, ``stage_sum_s``, ``residual_s``,
    ``residual_frac`` and ``residual_flag`` (True when un-instrumented time exceeds ``residual_flag_frac`` of ``total_s``).

    ``stage_sum_s`` adds the top-level stages that are present (generation sub-stages are used only when ``generation_s`` is
    absent). Rows keep ``arm`` and ``cache_hit`` (None if unknown).

    Example:
        >>> r = latency_rows([{"timings": {"llm_s": 1.0, "total_s": 2.0}, "arm": "A"}])[0]
        >>> r["stage_sum_s"], r["residual_flag"], math.isnan(r["perception_s"])
        (1.0, True, True)
    """
    rows = []
    for res in results:
        t, mt = res.get("timings") or {}, res.get("motion_timings") or {}
        row = {
            "arm": res.get("arm"),
            "cache_hit": res.get("cache_hit"),
            "perception_s": _f(t, "perception_s"),
            "llm_s": _f(t, "llm_s"),
            "queue_s": _f(t, "queue_s"),
            "gen_sample_s": _f(mt, "sample_s"),
            "gen_retarget_s": _f(mt, "retarget_s"),
            "gen_refine_s": _f(mt, "refine_s"),
            "gen_ik_s": _f(mt, "ik_s"),
            "generation_s": _f(t, "generation_s"),
            "adapt_s": _f(t, "adapt_s"),
            "exec_wall_s": _f(t, "execution_s"),
            "exec_sim_s": _f(res, "exec_sim_s"),
            "regrounding_wait_s": _f(res, "regrounding_wait_s"),
            "total_s": _f(t, "total_s"),
        }
        subs = [
            row[k]
            for k in ("gen_sample_s", "gen_retarget_s", "gen_refine_s", "gen_ik_s")
            if not math.isnan(row[k])
        ]
        top = {k: row[k] for k in _TOP}
        if math.isnan(top["generation_s"]) and subs:
            top["generation_s"] = float(sum(subs))
        present = [v for v in top.values() if not math.isnan(v)]
        row["stage_sum_s"] = float(sum(present)) if present else NAN
        row["real_time_factor"] = (
            row["exec_sim_s"] / row["exec_wall_s"] if row["exec_wall_s"] > 0 else NAN
        )
        row["residual_s"] = row["total_s"] - row["stage_sum_s"]
        row["residual_frac"] = row["residual_s"] / row["total_s"] if row["total_s"] > 0 else NAN
        row["residual_flag"] = (
            bool(abs(row["residual_frac"]) > residual_flag_frac)
            if not math.isnan(row["residual_frac"])
            else False
        )
        rows.append(row)
    return rows


def latency_summary(rows: Sequence[dict], by: Sequence[str] = ("arm", "cache_hit")) -> list[dict]:
    """Median, p90 and max per stage for each group (default: arm x cache_hit); NaN values are excluded per stage (``n_<stage>``).

    Example:
        >>> rows = latency_rows([{"timings": {"total_s": float(i)}} for i in range(1, 101)])
        >>> s = latency_summary(rows)[0]; s["total_s_median"], round(s["total_s_p90"], 6), s["n"]
        (50.5, 90.1, 100)
    """
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(tuple(r.get(k) for k in by), []).append(r)
    out = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        g = groups[key]
        rec = dict(zip(by, key, strict=True))
        rec["n"] = len(g)
        for st in STAGES + ("real_time_factor", "residual_frac"):
            v = np.array([x[st] for x in g], float)
            v = v[~np.isnan(v)]
            rec[f"n_{st}"] = int(len(v))
            rec[f"{st}_median"] = float(np.percentile(v, 50)) if len(v) else NAN
            rec[f"{st}_p90"] = float(np.percentile(v, 90)) if len(v) else NAN
            rec[f"{st}_max"] = float(v.max()) if len(v) else NAN
        rec["n_residual_flagged"] = int(sum(1 for x in g if x["residual_flag"]))
        out.append(rec)
    return out
