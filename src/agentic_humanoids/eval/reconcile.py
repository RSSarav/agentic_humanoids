"""Plan-vs-results reconciliation (protocol amendment 3): every run of ``<exp_dir>/_plan.json`` gets exactly one status.

* ``ok``: a final result exists (``run_status ok``: completed, success true or false) for the planned configuration;
* ``failed``: an infrastructure error (``run_status error``, not excluded by the 084 rule);
* ``excluded``: excluded by the 084 rule (``SIM_ERROR`` / ``SERVICE_UNAVAILABLE`` after the automatic re-run);
* ``missing``: no final result: no run directory, a run without a final status (pending / running / partial), or a
  result made with another configuration than planned (``config_hash`` differs: stale).

Run directories that the plan does not list are ``unplanned`` (counted and listed, still analysed). Missing runs are never
dropped silently: :func:`placeholder_rows` turns each into a row (``plan_status: missing``) that the summaries count, and
the analysis refuses the claim when the missing fraction exceeds ``stopping_rules.max_missing_fraction``.

Example:
    >>> plan = [{"run_id": "B__c__g0__dron", "arm": "B", "dr": "on"}, {"run_id": "B__c__g1__dron", "arm": "B", "dr": "on"}]
    >>> rec = reconcile(plan, [{"run_id": "B__c__g0__dron", "run_status": "ok"}, {"run_id": "x", "run_status": "ok"}])
    >>> rec["counts"], [m["run_id"] for m in rec["missing"]], rec["unplanned"]
    ({'planned': 2, 'ok': 1, 'failed': 0, 'excluded': 0, 'missing': 1, 'unplanned': 1}, ['B__c__g1__dron'], ['x'])
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

__all__ = ["STATUSES", "plan_status", "reconcile", "placeholder_rows", "reconciliation_table", "missing_fraction"]

STATUSES = ("ok", "failed", "excluded", "missing")
_PLAN_FIELDS = ("exp", "profile", "arm", "unit", "cell", "z", "y", "depth", "hand", "sample_id", "generation_seed", "sim_seed",
                "dr", "backend")  # fmt: skip


def plan_status(spec: dict[str, Any], row: dict[str, Any] | None) -> tuple[str, str]:
    """``(status, reason)`` of one planned run given its row (None = no run directory).

    Example:
        >>> plan_status({"run_id": "r"}, None), plan_status({"run_id": "r"}, {"run_status": "running"})[0]
        (('missing', 'no run directory'), 'missing')
        >>> plan_status({"config_hash": "a"}, {"run_status": "ok", "config_hash": "b"})
        ('missing', 'stale result: config hash b, planned a')
        >>> plan_status({}, {"run_status": "error", "excluded": True}), plan_status({}, {"run_status": "error"})
        (('excluded', 'excluded'), ('failed', 'failed'))
    """
    if row is None:
        return "missing", "no run directory"
    st = row.get("run_status")
    want, got = spec.get("config_hash"), row.get("config_hash")
    if st in ("ok", "error") and want and got and want != got:
        return "missing", f"stale result: config hash {got}, planned {want}"
    if st == "ok":
        return "ok", "ok"
    if st == "error":
        return ("excluded", "excluded") if row.get("excluded") else ("failed", "failed")
    return "missing", f"no final result (run status {st})"


def reconcile(plan_runs: Sequence[dict[str, Any]], rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """``{runs: [{run_id, plan_status, plan_reason, **plan fields}], counts, missing: [...], unplanned: [run ids]}``.

    Example:
        >>> reconcile([], [])["counts"]["planned"]
        0
    """
    by_id = {str(r["run_id"]): r for r in rows if r.get("run_id")}
    planned_ids: set[str] = set()
    runs = []
    for spec in plan_runs:
        rid = str(spec["run_id"])
        planned_ids.add(rid)
        st, why = plan_status(spec, by_id.get(rid))
        runs.append({**{k: spec.get(k) for k in _PLAN_FIELDS if k in spec}, **(spec.get("factors") or {}), "run_id": rid,
                     "plan_status": st, "plan_reason": why})  # fmt: skip
    counts = {"planned": len(runs), **{s: sum(1 for r in runs if r["plan_status"] == s) for s in STATUSES}}
    unplanned = sorted(i for i in by_id if i not in planned_ids)
    counts["unplanned"] = len(unplanned)
    return {"runs": runs, "counts": counts, "missing": [r for r in runs if r["plan_status"] == "missing"], "unplanned": unplanned}


def placeholder_rows(rec: dict[str, Any], rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """``rows`` with ``plan_status`` / ``plan_reason`` set, a stale row demoted (``run_status: stale``, original kept as
    ``run_status_raw``), plus one placeholder row per planned run that has no directory (``status: incomplete``).

    Example:
        >>> rec = reconcile([{"run_id": "r1", "arm": "B", "dr": "on"}], [])
        >>> placeholder_rows(rec, [])[0]["plan_status"], placeholder_rows(rec, [])[0]["status"]
        ('missing', 'incomplete')
    """
    st = {r["run_id"]: r for r in rec["runs"]}
    out = []
    seen = set()
    for r in rows:
        x = dict(r)
        p = st.get(str(r.get("run_id")))
        if p is None:
            x["plan_status"], x["plan_reason"] = "unplanned", "not in _plan.json"
        else:
            seen.add(p["run_id"])
            x["plan_status"], x["plan_reason"] = p["plan_status"], p["plan_reason"]
            if p["plan_reason"].startswith("stale"):
                x["run_status_raw"], x["run_status"] = r.get("run_status"), "stale"
        out.append(x)
    for rid, p in st.items():
        if rid not in seen:
            out.append({**p, "status": "incomplete", "run_status": None, "success": None})
    return out


def reconciliation_table(rows: Sequence[dict[str, Any]], group: Sequence[str]) -> list[dict[str, Any]]:
    """Per group: ``planned, ok, failed, excluded, missing, unplanned`` (rows carry ``plan_status``).

    Example:
        >>> reconciliation_table([{"arm": "B", "plan_status": "ok"}, {"arm": "B", "plan_status": "missing"}], ["arm"])
        [{'arm': 'B', 'planned': 2, 'ok': 1, 'failed': 0, 'excluded': 0, 'missing': 1, 'unplanned': 0}]
    """
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(tuple(r.get(g) for g in group), []).append(r)
    out = []
    for k in sorted(groups, key=lambda t: tuple(str(x) for x in t)):
        rs = groups[k]
        c = {s: sum(1 for r in rs if r.get("plan_status") == s) for s in (*STATUSES, "unplanned")}
        out.append({**dict(zip(group, k, strict=True)), "planned": sum(c[s] for s in STATUSES), **c})
    return out


def missing_fraction(rows: Sequence[dict[str, Any]]) -> tuple[int, int, float]:
    """``(missing, planned, fraction)`` over rows carrying ``plan_status`` (unplanned rows do not count).

    Example:
        >>> missing_fraction([{"plan_status": "ok"}, {"plan_status": "missing"}, {"plan_status": "unplanned"}])
        (1, 2, 0.5)
    """
    planned = [r for r in rows if r.get("plan_status") in STATUSES]
    k = sum(1 for r in planned if r["plan_status"] == "missing")
    return k, len(planned), (k / len(planned) if planned else 0.0)
