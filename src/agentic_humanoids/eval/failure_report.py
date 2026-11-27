"""Pooled failure-mode report (issue 119) over several experiments' ``_analysis/runs.csv``.

Rows are re-labelled here with :func:`failure_modes.classify`, so a rule table can be varied (v1 vs v2, threshold
sensitivity) without re-running the analysis. Pieces:

* :func:`read_runs_csv` -- one row per run (CSV strings parsed back to bools / numbers / ``None``).
* :func:`named_share` -- failures per group and the share given a named label (119's bar: >= 95 %). Failures are labelled
  runs other than ``success`` and ``out_of_workspace`` (119: an API-2 refusal before moving is reported, not a failure).
* :func:`threshold_sensitivity` -- every threshold scaled by ``1 +- frac``; how many failures change label or rule id.
* :func:`spec_rule_label` / :func:`spec_rule_agreement` -- 119's original executed-miss rule next to the dominant-term rule.
* :func:`review_sample` / :func:`score_review` -- a seeded random sample of failures for a blind manual review, and its
  agreement with the rule labels.
* :func:`success_metric_correlation` -- point-biserial correlation of success with a per-run metric (e.g. API-2's
  ``mpjpe_l_mm``), with a seeded percentile-bootstrap interval.

Example:
    >>> rows = label_rows([{"run_status": "ok", "success": True}, {"run_status": "ok", "success": False, "fell": True},
    ...                    {"run_status": "ok", "success": False, "error_code": "SIM_ERROR"}])
    >>> named_share(rows, group=())[0]
    {'n': 3, 'failures': 2, 'named': 1, 'named_pct': 50.0, 'out_of_workspace': 0, 'unclassified_rules': {'code:SIM_ERROR': 1}}
"""

from __future__ import annotations

import csv
import math
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .failure_modes import FailureRules, classify, label_rows, load_failure_rules

__all__ = ["NOT_FAILURES", "parse_csv_value", "read_runs_csv", "is_failure", "named_share", "threshold_sensitivity",
           "spec_rule_label", "spec_rule_agreement", "review_sample", "score_review", "success_metric_correlation"]  # fmt: skip

NOT_FAILURES = ("success", "out_of_workspace")


def parse_csv_value(v: str | None) -> Any:
    """A ``runs.csv`` cell back to a Python value: ``""`` -> ``None``, ``True``/``False`` -> bool, numbers -> float.

    Example:
        >>> [parse_csv_value(x) for x in ("", "True", "False", "12.5", "TARGET_UNREACHABLE", None)]
        [None, True, False, 12.5, 'TARGET_UNREACHABLE', None]
    """
    if v is None or v == "":
        return None
    if v in ("True", "False"):
        return v == "True"
    try:
        return float(v)
    except ValueError:
        return v


_KEEP_STR = ("run_id", "cell", "arm", "dr", "exp", "error_code", "error_reason", "run_status", "api2_condition", "condition")


def read_runs_csv(path: str | Path, exp: str | None = None) -> list[dict]:
    """Rows of an ``_analysis/runs.csv``, parsed with :func:`parse_csv_value` (identifier columns stay strings); ``exp``
    overrides the ``exp`` column. A missing file gives ``[]``.

    Example:
        >>> read_runs_csv("/nonexistent/runs.csv")
        []
    """
    p = Path(path)
    if not p.is_file():
        return []
    with p.open(newline="") as fh:
        rows = [{k: (v if k in _KEEP_STR and v != "" else parse_csv_value(v)) for k, v in r.items()} for r in csv.DictReader(fh)]
    if exp is not None:
        for r in rows:
            r["exp"] = exp
    return rows


def is_failure(label: str | None) -> bool:
    """True for a labelled run that counts as a failure (not success, not an out-of-workspace refusal, not unlabelled).

    Example:
        >>> [is_failure(x) for x in ("success", "out_of_workspace", "drift", None)]
        [False, False, True, False]
    """
    return label is not None and label not in NOT_FAILURES


def named_share(rows: Sequence[dict], group: Sequence[str] = ("exp",), key: str = "failure_mode",
                rule_key: str = "failure_rule") -> list[dict]:  # fmt: skip
    """Per group: runs, failures, failures with a named label (not ``other``), the named share in percent, the
    out-of-workspace refusals (not failures) and the rule ids of the unclassified remainder.

    Example:
        >>> named_share([{"exp": "E", "failure_mode": "other", "failure_rule": "code:X"},
        ...              {"exp": "E", "failure_mode": "drift", "failure_rule": "dominant_drift"}])[0]["named_pct"]
        50.0
    """
    out: dict[tuple, dict[str, Any]] = {}
    for r in rows:
        lab = r.get(key)
        if lab is None:
            continue
        k = tuple(r.get(g) for g in group)
        d = out.setdefault(k, {**dict(zip(group, k, strict=True)), "n": 0, "failures": 0, "named": 0, "named_pct": None,
                               "out_of_workspace": 0, "unclassified_rules": Counter()})  # fmt: skip
        d["n"] += 1
        d["out_of_workspace"] += lab == "out_of_workspace"
        if is_failure(lab):
            d["failures"] += 1
            if lab == "other":
                d["unclassified_rules"][r.get(rule_key)] += 1
            else:
                d["named"] += 1
    for d in out.values():
        d["named_pct"] = round(100.0 * d["named"] / d["failures"], 1) if d["failures"] else None
        d["unclassified_rules"] = dict(sorted(d["unclassified_rules"].items(), key=lambda kv: str(kv[0])))
    return [out[k] for k in sorted(out, key=lambda t: tuple(str(x) for x in t))]


def threshold_sensitivity(rows: Sequence[dict], rules: FailureRules | None = None, frac: float = 0.25) -> list[dict]:
    """Scale each threshold by ``1 - frac`` and ``1 + frac`` (one at a time) and count, among the base-labelled failures,
    the runs whose label changes and whose rule id changes (the ``_small`` suffix), with the label transitions.

    Example:
        >>> rows = [{"success": False, "drift_mm": 120.0, "tracking_err_mm": 40.0, "ee_err_world_at_contact_mm": 35.0}]
        >>> s = threshold_sensitivity(rows)
        >>> [(x["threshold"], x["scale"], x["label_changes"], x["rule_changes"]) for x in s if x["threshold"] == "contact_mm"]
        [('contact_mm', 0.75, 0, 0), ('contact_mm', 1.25, 1, 1)]
    """
    r = rules or load_failure_rules()
    base = [classify(x, r) for x in rows]
    out = []
    for name, val in r.thresholds.items():
        for scale in (1.0 - frac, 1.0 + frac):
            rv = r.model_copy(update={"thresholds": {**r.thresholds, name: val * scale}})
            lab = rul = 0
            trans: Counter = Counter()
            for x, b in zip(rows, base, strict=True):
                if not is_failure(b["label"]):
                    continue
                c = classify(x, rv)
                lab += c["label"] != b["label"]
                rul += c["rule"] != b["rule"]
                if c["label"] != b["label"]:
                    trans[f"{b['label']}->{c['label']}"] += 1
            out.append({"threshold": name, "base": val, "scale": round(scale, 4), "value": round(val * scale, 4),
                        "label_changes": lab, "rule_changes": rul, "transitions": dict(sorted(trans.items()))})  # fmt: skip
    return out


def _num(row: dict, key: str) -> float | None:
    v = row.get(key)
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def spec_rule_label(row: dict, rules: FailureRules | None = None) -> str | None:
    """119's original executed-miss rule (before the dominant-term rule replaced it): hand within ``contact_mm`` ->
    ``contact``; ``drift_mm`` > drift threshold and pelvis-frame error < ``tracking_mm`` -> ``drift``; pelvis-frame error
    >= ``tracking_mm`` -> ``tracking``; otherwise ``unclassified``. ``None`` for a run without the pelvis-frame error.

    Example:
        >>> spec_rule_label({"drift_mm": 400.0, "ee_err_pelvis_at_contact_mm": 140.0, "ee_err_world_at_contact_mm": 300.0})
        'tracking'
        >>> spec_rule_label({"drift_mm": 400.0, "ee_err_pelvis_at_contact_mm": 20.0, "ee_err_world_at_contact_mm": 300.0})
        'drift'
    """
    th = (rules or load_failure_rules()).thresholds
    local, world, drift = (_num(row, k) for k in ("ee_err_pelvis_at_contact_mm", "ee_err_world_at_contact_mm", "drift_mm"))
    if world is not None and world < th["contact_mm"]:
        return "contact"
    if local is None:
        return None
    if drift is not None and drift > th["drift_mm"] and local < th["tracking_mm"]:
        return "drift"
    if local >= th["tracking_mm"]:
        return "tracking"
    return "unclassified"


def spec_rule_agreement(rows: Sequence[dict], rules: FailureRules | None = None) -> dict[str, Any]:
    """Executed misses (rule ids ``dominant_*`` / ``near_but_not_pressed``): confusion of the dominant-term label (rows)
    against :func:`spec_rule_label` (columns), with the agreement over runs both rules label.

    Example:
        >>> a = spec_rule_agreement([{"success": False, "drift_mm": 400.0, "tracking_err_mm": 140.0,
        ...                           "ee_err_pelvis_at_contact_mm": 140.0, "ee_err_world_at_contact_mm": 300.0}])
        >>> a["confusion"], a["n"], a["agree"]
        ({'drift': {'tracking': 1}}, 1, 0)
    """
    r = rules or load_failure_rules()
    conf: dict[str, Counter] = {}
    n = agree = 0
    for x in rows:
        c = classify(x, r)
        if not (c["rule"].startswith("dominant_") or c["rule"] == "near_but_not_pressed"):
            continue
        s = spec_rule_label(x, r)
        if s is None:
            continue
        conf.setdefault(c["label"], Counter())[s] += 1
        n += 1
        agree += s == c["label"]
    return {"n": n, "agree": agree, "agreement_pct": round(100.0 * agree / n, 1) if n else None,
            "confusion": {k: dict(sorted(v.items())) for k, v in sorted(conf.items())}}  # fmt: skip


def review_sample(rows: Sequence[dict], n: int = 24, seed: int = 0, key: str = "failure_mode") -> list[dict]:
    """``n`` failures drawn uniformly without replacement (``random.Random(seed)``, rows in their given order), each with a
    ``review_id`` (``R01``...). The caller hides the labels from the reviewer.

    Example:
        >>> rows = [{"run_id": f"r{i}", "failure_mode": "drift" if i % 2 else "success"} for i in range(10)]
        >>> [x["review_id"] + ":" + x["run_id"] for x in review_sample(rows, n=3, seed=0)]
        ['R01:r7', 'R02:r9', 'R03:r1']
    """
    pool = [x for x in rows if is_failure(x.get(key))]
    pick = random.Random(seed).sample(range(len(pool)), min(n, len(pool)))
    return [{"review_id": f"R{i + 1:02d}", **pool[j]} for i, j in enumerate(pick)]


def score_review(key: Sequence[dict], answers: Sequence[dict]) -> dict[str, Any]:
    """Agreement of a reviewer's labels (``answers``: ``review_id``, ``label``) with the rule labels (``key``:
    ``review_id``, ``label``), and the confusion matrix (rule label -> reviewer label). Unanswered items are listed.

    Example:
        >>> score_review([{"review_id": "R01", "label": "drift"}, {"review_id": "R02", "label": "tracking"}],
        ...              [{"review_id": "R01", "label": "drift"}, {"review_id": "R02", "label": "drift"}])
        {'n': 2, 'agree': 1, 'agreement_pct': 50.0, 'missing': [], 'confusion': {'drift': {'drift': 1}, 'tracking': {'drift': 1}}}
    """
    ans = {a["review_id"]: (a.get("label") or "").strip() for a in answers}
    conf: dict[str, Counter] = {}
    n = agree = 0
    missing = []
    for k in key:
        a = ans.get(k["review_id"], "")
        if not a:
            missing.append(k["review_id"])
            continue
        n += 1
        agree += a == k["label"]
        conf.setdefault(k["label"], Counter())[a] += 1
    return {"n": n, "agree": agree, "agreement_pct": round(100.0 * agree / n, 1) if n else None, "missing": missing,
            "confusion": {k: dict(sorted(v.items())) for k, v in sorted(conf.items())}}  # fmt: skip


def success_metric_correlation(rows: Sequence[dict], metric: str, n_boot: int = 2000, seed: int = 0,
                               ci: float = 0.95) -> dict[str, Any]:  # fmt: skip
    """Point-biserial correlation (Pearson r of ``success`` as 0/1 with ``metric``) over runs with a finite ``metric`` and a
    bool ``success``, a percentile bootstrap interval over runs (``numpy`` generator ``seed``), and the metric's mean on
    successes and failures. ``r`` is ``None`` when either group is empty or the metric is constant.

    Example:
        >>> rows = [{"success": s, "m": m} for s, m in [(True, 10.0), (True, 12.0), (False, 30.0), (False, 28.0), (True, 11.0)]]
        >>> c = success_metric_correlation(rows, "m", n_boot=200)
        >>> c["n"], c["n_failure"], round(c["r"], 3), c["mean_success"], c["mean_failure"]
        (5, 2, -0.995, 11.0, 29.0)
    """
    import numpy as np

    pts = [(1.0 if r["success"] else 0.0, v) for r in rows
           if isinstance(r.get("success"), bool) and (v := _num(r, metric)) is not None]  # fmt: skip
    out: dict[str, Any] = {"metric": metric, "n": len(pts), "n_success": 0, "n_failure": 0, "r": None, "ci_lo": None,
                           "ci_hi": None, "mean_success": None, "mean_failure": None}  # fmt: skip
    if not pts:
        return out
    a = np.asarray(pts, dtype=float)
    s, m = a[:, 0], a[:, 1]
    out["n_success"], out["n_failure"] = int(s.sum()), int(len(s) - s.sum())
    if s.min() == s.max() or m.min() == m.max():
        return out
    out["mean_success"] = round(float(m[s == 1].mean()), 2)
    out["mean_failure"] = round(float(m[s == 0].mean()), 2)
    out["r"] = float(np.corrcoef(s, m)[0, 1])
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        if s[i].min() != s[i].max() and m[i].min() != m[i].max():
            boots.append(np.corrcoef(s[i], m[i])[0, 1])
    if boots:
        q = (1.0 - ci) / 2.0
        out["ci_lo"], out["ci_hi"] = (float(x) for x in np.quantile(boots, [q, 1.0 - q]))
    return out
