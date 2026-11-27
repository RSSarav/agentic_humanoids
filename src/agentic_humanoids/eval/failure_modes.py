"""First-pass failure-mode labels (issue 119 style) for API-2 button runs: one label per run, first matching rule wins.

Rules (thresholds and code lists in ``configs/experiments/failure_modes.yaml``; ``row`` = one row of
``aggregate.load_experiment``, i.e. ``metrics.json`` + manifest fields, incl. the API-2 fields eval adds per run:
``error_reason``, ``approach_in_reach``, ``predicted_error_mm``, ``drift_mm``, ``tracking_err_mm``):

1. ``success``            the button was pressed (``success``; with the contact check of :mod:`press_verify` this is the
                          contact-verified press) -- not a failure.
1b. ``unverified_press``  the legacy detector said pressed (``success_detector``) but the contact check did not.
2. ``infrastructure``     the run itself errored (``run_status == "error"``: INTERNAL / INVALID_REQUEST / excluded codes).
3. ``out_of_workspace``   API-2 refused before moving: ``TARGET_UNREACHABLE`` with ``error_reason == "out_of_workspace"``
                          (037 ``button_reachability`` of the commanded contact point from the request / standoff stance).
3b. ``perception``        a code in ``perception_codes`` (``PERCEPTION_FAILED``: the target was not perceived; rule table v2).
4. ``fall``               ``ROBOT_FELL`` or ``fell``.
5. ``timeout``            ``TIMEOUT`` (``TRACKING_FAULT`` goes to ``tracking``).
6. ``approach``           a closed-loop walk-up ended outside the reach box (``approach_in_reach is False``), whatever
                          happened next (open-loop conditions, ``open_loop_conditions``, never correct the walk: their
                          stop error is drift and goes to rule 9).
7. ``generation``         ``GENERATION_FAILED`` / ``NO_FEASIBLE_CANDIDATE`` (no usable clip / candidate).
8. ``ik``                 ``TARGET_UNREACHABLE`` with a reachable-set / IK / posture / predicted-error reason (``ik_reasons``;
                          plan rejected, nothing pressed).
9. executed, not pressed: ``contact`` if the world EE error < ``contact_mm`` (hand at the button, no press); otherwise the
   DOMINANT term of API-2's error split at contact -- ``generation`` (plan: ``predicted_error_mm``), ``tracking``
   (``tracking_err_mm``) or ``drift`` (``drift_mm``); the rule id says ``_small`` when that term is below its threshold;
   ``other`` when none of these metrics exists.

Example:
    >>> classify({"success": True})["label"]
    'success'
    >>> classify({"success": False, "error_code": "TARGET_UNREACHABLE", "error_reason": "out_of_workspace"})["label"]
    'out_of_workspace'
    >>> classify({"success": False, "error_code": "PERCEPTION_FAILED"})["label"]
    'perception'
    >>> classify({"success": False, "drift_mm": 420.0, "ee_err_pelvis_at_contact_mm": 30.0, "tracking_err_mm": 20.0})["label"]
    'drift'
    >>> classify({"success": False, "drift_mm": 354.0, "tracking_err_mm": 140.0, "ee_err_pelvis_at_contact_mm": 110.0})["label"]
    'drift'
    >>> classify({"success": False, "drift_mm": 20.0, "tracking_err_mm": 95.0, "predicted_error_mm": 5.0})["label"]
    'tracking'
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from agentic_humanoids.common.config import ConfigModel, load_config

__all__ = ["FailureRules", "load_failure_rules", "classify", "label_rows", "failure_table"]


class FailureRules(ConfigModel):
    """``configs/experiments/failure_modes.yaml`` (v2; the frozen v1 table is ``experiments/failure_modes_v1``).

    Example:
        >>> r = load_failure_rules(); r.rules_version, r.thresholds["drift_mm"], r.categories[0], r.perception_codes
        (2, 100.0, 'success', ['PERCEPTION_FAILED'])
        >>> v1 = load_failure_rules("experiments/failure_modes_v1"); v1.rules_version, v1.perception_codes
        (1, [])
    """

    rules_version: int = 1  # rule-table revision (v1 frozen in failure_modes_v1.yaml); config_version is the schema
    thresholds: dict[str, float]
    categories: list[str]
    ik_reasons: list[str]
    generation_codes: list[str]
    perception_codes: list[str] = []
    open_loop_conditions: list[str] = []


def load_failure_rules(name: str = "experiments/failure_modes", overrides: list[str] | None = None) -> FailureRules:
    """Load the rule table.

    Example:
        >>> load_failure_rules(overrides=["thresholds.drift_mm=80"]).thresholds["drift_mm"]
        80.0
    """
    return load_config(name, overrides, model=FailureRules)  # type: ignore[return-value]


def _f(row: dict, key: str) -> float | None:
    v = row.get(key)
    if v is None or isinstance(v, bool):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def classify(row: dict[str, Any], rules: FailureRules | None = None) -> dict[str, Any]:
    """``{label, rule, evidence}`` for one run row (see module doc for the rule order).

    Example:
        >>> classify({"success": False, "error_code": "TARGET_UNREACHABLE", "error_reason": "contorted_ik"})
        {'label': 'ik', 'rule': 'target_unreachable:contorted_ik', 'evidence': {'error_reason': 'contorted_ik'}}
        >>> classify({"success": False, "approach_in_reach": False, "drift_mm": 300.0})["label"]
        'approach'
        >>> classify({"success": False, "approach_in_reach": False, "drift_mm": 437.7, "api2_condition": "C1",
        ...           "ee_err_pelvis_at_contact_mm": 40.0})["label"]                       # open loop: the walk drifted
        'drift'
    """
    r = rules or load_failure_rules()
    th = r.thresholds
    code = row.get("error_code")
    reason = row.get("error_reason")
    if row.get("success") is True:
        return {"label": "success", "rule": "pressed", "evidence": {}}
    if row.get("success_detector") is True:
        return {"label": "unverified_press", "rule": "detector_only", "evidence": {"verify_reason": row.get("verify_reason"),
                                                                                     "press_tip_lateral_mm": _f(row, "press_tip_lateral_mm")}}
    if row.get("run_status") == "error":
        return {"label": "infrastructure", "rule": f"run_status=error:{code}", "evidence": {"error_code": code}}
    if code == "TARGET_UNREACHABLE" and reason == "out_of_workspace":
        return {"label": "out_of_workspace", "rule": "target_unreachable:out_of_workspace", "evidence": {"error_reason": reason}}
    if code in r.perception_codes:
        return {"label": "perception", "rule": f"code:{code}", "evidence": {"error_reason": reason}}
    if code == "ROBOT_FELL" or row.get("fell") is True or row.get("fell_int") in (1, 1.0):
        return {"label": "fall", "rule": "fell", "evidence": {"error_code": code}}
    if code == "TIMEOUT":
        return {"label": "timeout", "rule": "timeout", "evidence": {}}
    if code == "TRACKING_FAULT":
        return {"label": "tracking", "rule": "tracking_fault", "evidence": {"error_reason": reason}}
    if row.get("approach_in_reach") is False and row.get("api2_condition", row.get("condition")) not in r.open_loop_conditions:
        return {"label": "approach", "rule": "approach_not_in_reach", "evidence": {"approach_residual_m": _f(row, "approach_residual_m"),
                                                                                     "error_code": code}}  # fmt: skip
    if code in r.generation_codes:
        return {"label": "generation", "rule": f"code:{code}", "evidence": {"error_reason": reason}}
    if code == "TARGET_UNREACHABLE":
        lab = "ik" if (reason in r.ik_reasons or reason is None or str(reason).startswith(("ik_", "beyond_"))) else "other"
        return {"label": lab, "rule": f"target_unreachable:{reason}", "evidence": {"error_reason": reason}}
    if code is not None:
        return {"label": "other", "rule": f"code:{code}", "evidence": {"error_reason": reason}}
    pred, drift, trk = _f(row, "predicted_error_mm"), _f(row, "drift_mm"), _f(row, "tracking_err_mm")
    local = _f(row, "ee_err_pelvis_at_contact_mm")  # reported as evidence only
    world = _f(row, "ee_err_world_at_contact_mm")
    ev = {"predicted_error_mm": pred, "drift_mm": drift, "tracking_err_mm": trk, "ee_err_pelvis_at_contact_mm": local,
          "ee_err_world_at_contact_mm": world}  # fmt: skip
    if world is not None and world < th["contact_mm"]:
        return {"label": "contact", "rule": "near_but_not_pressed", "evidence": ev}
    comp = {k: v for k, v in (("drift", drift), ("tracking", trk), ("generation", pred)) if v is not None}
    if comp:
        lab = max(comp, key=lambda k: comp[k])
        small = comp[lab] < th[{"drift": "drift_mm", "tracking": "tracking_mm", "generation": "generation_mm"}[lab]]
        return {"label": lab, "rule": f"dominant_{lab}" + ("_small" if small else ""), "evidence": ev}
    return {"label": "other", "rule": "no_error_split", "evidence": ev}


def label_rows(rows: Sequence[dict], rules: FailureRules | None = None) -> list[dict]:
    """Copies of ``rows`` with ``failure_mode`` and ``failure_rule`` added (rows without a run status are left unlabelled).

    Example:
        >>> label_rows([{"run_status": "ok", "success": True}, {"run_status": None}])[0]["failure_mode"]
        'success'
    """
    r = rules or load_failure_rules()
    out = []
    for row in rows:
        x = dict(row)
        if row.get("run_status") in ("ok", "error"):
            c = classify(row, r)
            x["failure_mode"], x["failure_rule"] = c["label"], c["rule"]
        out.append(x)
    return out


def failure_table(rows: Sequence[dict], group: Sequence[str] = ("dr", "arm"), rules: FailureRules | None = None) -> list[dict]:
    """Counts of every category per group (``rows`` labelled by :func:`label_rows`), plus ``n`` and ``failures``.

    Example:
        >>> t = failure_table(label_rows([{"run_status": "ok", "arm": "A", "dr": "on", "success": True},
        ...                               {"run_status": "ok", "arm": "A", "dr": "on", "success": False, "fell": True}]))
        >>> t[0]["n"], t[0]["failures"], t[0]["fall"], t[0]["success"]
        (2, 1, 1, 1)
    """
    r = rules or load_failure_rules()
    groups: dict[tuple, dict[str, Any]] = {}
    for row in rows:
        if "failure_mode" not in row:
            continue
        k = tuple(row.get(g) for g in group)
        d = groups.setdefault(k, {**dict(zip(group, k, strict=True)), "n": 0, "failures": 0, **{c: 0 for c in r.categories}})
        d["n"] += 1
        d[row["failure_mode"]] = d.get(row["failure_mode"], 0) + 1
        if row["failure_mode"] != "success":
            d["failures"] += 1
    return [groups[k] for k in sorted(groups, key=lambda t: tuple(str(x) for x in t))]
