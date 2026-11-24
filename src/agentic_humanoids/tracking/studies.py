"""Aggregation of the E6 / R153 tracking studies (``scripts/tracking/run_retarget_studies.py``): per-arm tables and paired
comparisons from the per-run JSON records. Pure numpy (any env); statistics from :mod:`agentic_humanoids.eval.stats`
(Wilson 95 % CIs for falls, percentile-bootstrap 95 % CIs of medians and of paired median differences).

Run record keys used here: ``arm, sample_id, set, noise, dr, fell, mpjpe_l_mm, ee_err_world_at_contact_mm,
ee_err_pelvis_at_contact_mm, robot_hand_at_contact, ref_hand_at_contact, robot_waist_rp_max_abs_rad, status``.

Example:
    >>> recs = demo_records()
    >>> t = arm_table(recs, "on", "R27", "none"); t["n"], t["falls"], round(t["mpjpe_l_mm"]["median"], 1)
    (4, 0, 21.5)
    >>> c = paired(recs, "on", ("R27", "none"), ("R29", "none"), "mpjpe_l_mm"); c["n_pairs"], round(c["median_diff"], 1)
    (4, 1.0)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["load_runs", "arm_table", "paired", "cross_hand_error", "ref_aware_fall", "summarize", "demo_records", "METRICS"]

METRICS = ("mpjpe_l_mm", "ee_err_pelvis_at_contact_mm", "ee_err_world_at_contact_mm")


def _stats_cfg(cfg: dict | None):
    from agentic_humanoids.eval.config import StatsCfg

    c = cfg or {}
    return StatsCfg(bootstrap_resamples=int(c.get("bootstrap_resamples", 10000)), seed=int(c.get("bootstrap_seed", 20261123)))


def load_runs(out_dir: str | Path) -> list[dict]:
    """All run records under ``<out_dir>/runs/<dr>/<arm>/*.json``.

    Example:
        >>> import tempfile; load_runs(tempfile.mkdtemp())
        []
    """
    return [json.loads(p.read_text()) for p in sorted(Path(out_dir).glob("runs/*/*/*.json"))]


def _sel(recs, dr, arm, noise, sset=None):
    return [r for r in recs if r["dr"] == dr and r["arm"] == arm and r["noise"] == noise and (sset in (None, "all") or r["set"] == sset)]


def _f(v) -> float:
    return float("nan") if v is None else float(v)


def arm_table(recs: list[dict], dr: str, arm: str, noise: str = "none", sset: str | None = None,
              cfg: dict | None = None) -> dict[str, Any]:
    """n, falls (Wilson 95 % CI), infrastructure errors, and per-metric summaries (median + bootstrap CI over runs that
    reached the contact frame; falls included in the metric while they still reached it) for one arm / condition.

    Example:
        >>> t = arm_table(demo_records(), "on", "R29", "none"); t["fall_rate_ci"][0] >= 0, t["errors"]
        (True, 0)
    """
    from agentic_humanoids.eval.stats import summarize as s_sum
    from agentic_humanoids.eval.stats import wilson_interval

    sc = _stats_cfg(cfg)
    rs = _sel(recs, dr, arm, noise, sset)
    ok = [r for r in rs if r.get("status") != "error"]
    falls = sum(bool(r.get("fell")) for r in ok)
    falls_ra = sum(ref_aware_fall(r) for r in ok)
    out = {"dr": dr, "arm": arm, "noise": noise, "set": sset or "all", "n": len(ok), "errors": len(rs) - len(ok),
           "falls": falls, "fall_rate_ci": wilson_interval(falls, len(ok)),
           "falls_ref_aware": falls_ra, "fall_ref_aware_rate_ci": wilson_interval(falls_ra, len(ok))}
    for m in METRICS:
        out[m] = s_sum([_f(r.get(m)) for r in ok], cfg=sc)
    wr = [r["robot_waist_rp_max_abs_rad"] for r in ok if r.get("robot_waist_rp_max_abs_rad")]
    out["robot_waist_rp_max_abs_rad_median"] = np.median(np.asarray(wr), axis=0).tolist() if wr else None
    return out


def ref_aware_fall(r: dict) -> bool:
    """Fall by the tracker's reference-aware rule: SONIC termination or our fall guard (pelvis < 0.45 m AND 0.2 m below
    the reference, or tilt > 45 deg AND 30 deg beyond the reference, for 0.2 s). The protocol's issue-090 rule
    (``fell``: absolute 45 deg tilt) also flags kicks whose REFERENCE pelvis tilts beyond 45 deg.

    Example:
        >>> ref_aware_fall({"terminated": False, "status": "running"}), ref_aware_fall({"terminated": True})
        (False, True)
    """
    return bool(r.get("terminated")) or r.get("status") == "fell"


def paired(recs: list[dict], dr: str, a: tuple[str, str], b: tuple[str, str], metric: str, sset: str | None = None,
           cfg: dict | None = None) -> dict[str, Any]:
    """Paired difference ``b - a`` of ``metric`` over samples present in both (arm, noise) cells (eval.stats.paired_compare).

    Example:
        >>> c = paired(demo_records(), "on", ("R27", "none"), ("R29", "none"), "ee_err_world_at_contact_mm"); c["n_pairs"]
        4
    """
    from agentic_humanoids.eval.stats import paired_compare

    A = {r["sample_id"]: r for r in _sel(recs, dr, a[0], a[1], sset) if r.get("status") != "error"}
    B = {r["sample_id"]: r for r in _sel(recs, dr, b[0], b[1], sset) if r.get("status") != "error"}
    ids = sorted(set(A) & set(B))
    out = paired_compare([_f(A[i].get(metric)) for i in ids], [_f(B[i].get(metric)) for i in ids], _stats_cfg(cfg))
    return {"a": list(a), "b": list(b), "metric": metric, "dr": dr, "set": sset or "all", **out}


def cross_hand_error(recs: list[dict], dr: str, arm: str, noise: str = "none", sset: str | None = None,
                     ref_arm: str = "R27") -> list[float]:
    """Per sample: |robot hand of ``arm`` at contact - REFERENCE hand of ``ref_arm`` at contact| (mm, world). For R29 this
    scores the native reference's execution against the pipeline's contact point (the task target proxy).

    Example:
        >>> [round(v, 1) for v in cross_hand_error(demo_records(), "on", "R29")][:2]
        [30.0, 30.0]
    """
    A = {r["sample_id"]: r for r in _sel(recs, dr, ref_arm, "none", sset) if r.get("ref_hand_at_contact")}
    out = []
    for r in _sel(recs, dr, arm, noise, sset):
        if r.get("robot_hand_at_contact") and r["sample_id"] in A:
            out.append(float(np.linalg.norm(np.subtract(r["robot_hand_at_contact"], A[r["sample_id"]]["ref_hand_at_contact"])) * 1000))
    return out


def summarize(out_dir: str | Path, cfg: dict) -> dict[str, Any]:
    """Write ``<out_dir>/summary.json`` and ``summary.md`` (tables per DR condition and sample set) and return the dict.

    Example (needs run records)::

        summarize("runs/retarget_studies", load_config_dict("tracking_studies"))["headline"]["on"]["E6"]["T2"]["n"]
    """
    from agentic_humanoids.eval.stats import summarize as s_sum

    recs = load_runs(out_dir)
    sets = ("all", "dc14", "g2a")
    res: dict[str, Any] = {"n_records": len(recs), "tables": [], "paired": [], "cross": [], "headline": {}}
    for dr in cfg["dr"]:
        head = {"E6": {}, "R153": {}}
        for sset in sets:
            for arm in ("R27", "T2", "T2nt", "R29"):
                for lv in (cfg["noise_levels"] if arm in ("R27", "R29") else ["none"]):
                    t = arm_table(recs, dr, arm, lv, sset, cfg)
                    if t["n"] or t["errors"]:
                        res["tables"].append(t)
                        if sset == "all" and lv == "none":
                            (head["E6"] if arm in ("R27", "T2", "T2nt") else head["R153"])["T0" if arm == "R27" else arm] = t
                            if arm == "R27":
                                head["R153"]["R27"] = t
            for m in METRICS:
                res["paired"].append(paired(recs, dr, ("R27", "none"), ("T2", "none"), m, sset, cfg))
                res["paired"].append(paired(recs, dr, ("R27", "none"), ("T2nt", "none"), m, sset, cfg))
                res["paired"].append(paired(recs, dr, ("R27", "none"), ("R29", "none"), m, sset, cfg))
                for lv in cfg["noise_levels"][1:]:
                    for arm in ("R27", "R29"):
                        res["paired"].append(paired(recs, dr, (arm, "none"), (arm, lv), m, sset, cfg))
            for arm in ("R29", "T2", "T2nt", "R27"):
                v = cross_hand_error(recs, dr, arm, "none", sset)
                if v:
                    res["cross"].append({"dr": dr, "set": sset, "arm": arm, "metric": "hand_vs_R27_reference_at_contact_mm",
                                         **s_sum(v, cfg=_stats_cfg(cfg))})
        res["headline"][dr] = head
    # E6 feasibility rule of issue 148 (proposed, descriptive): >= 80 % complete without fall, median mpjpe_l(T2) <= 2 x T0
    feas = {}
    for dr in cfg["dr"]:
        h = res["headline"][dr]["E6"]
        for arm in ("T2", "T2nt"):
            if arm in h and "T0" in h and h[arm]["n"]:
                frac = 1 - h[arm]["falls_ref_aware"] / h[arm]["n"]
                frac090 = 1 - h[arm]["falls"] / h[arm]["n"]
                ratio = h[arm]["mpjpe_l_mm"]["median"] / h["T0"]["mpjpe_l_mm"]["median"]
                feas[f"{dr}:{arm}"] = {"complete_frac": frac, "complete_frac_090": frac090, "mpjpe_ratio_T2_over_T0": ratio,
                                       "works": bool(frac >= 0.8 and ratio <= 2.0)}
    res["e6_feasibility_rule_148"] = feas
    p = Path(out_dir)
    (p / "summary.json").write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    (p / "summary.md").write_text(render_md(res))
    return res


def _fmt(s: dict) -> str:
    if not s or not s.get("n"):
        return "-"
    lo, hi = s["median_ci"]
    return f"{s['median']:.1f} [{lo:.1f}, {hi:.1f}]"


def render_md(res: dict) -> str:
    """Markdown tables of :func:`summarize` output.

    Example:
        >>> render_md({"tables": [], "paired": [], "cross": [], "e6_feasibility_rule_148": {}}).splitlines()[0]
        '# Retarget studies (E6, R153): tracking-level results'
    """
    L = ["# Retarget studies (E6, R153): tracking-level results", "",
         "Median [bootstrap 95 % CI] over runs that reached the contact frame; falls with Wilson 95 % CI.", "",
         "| DR | set | arm | noise | n | falls ref-aware (95 % CI) | falls 090 rule | mpjpe_l mm | hand err pelvis-rel. mm | hand err world mm | robot waist r/p max (rad, median) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for t in res["tables"]:
        lo, hi = t["fall_ref_aware_rate_ci"]
        w = t.get("robot_waist_rp_max_abs_rad_median")
        L.append(f"| {t['dr']} | {t['set']} | {t['arm']} | {t['noise']} | {t['n']}{' (+%d err)' % t['errors'] if t['errors'] else ''} | "
                 f"{t['falls_ref_aware']}/{t['n']} ({100 * lo:.0f}-{100 * hi:.0f} %) | {t['falls']}/{t['n']} | {_fmt(t['mpjpe_l_mm'])} | "
                 f"{_fmt(t['ee_err_pelvis_at_contact_mm'])} | {_fmt(t['ee_err_world_at_contact_mm'])} | "
                 f"{'-' if not w else f'{w[0]:.3f} / {w[1]:.3f}'} |")  # fmt: skip
    L += ["", "## Paired differences (b - a), median [bootstrap 95 % CI], Wilcoxon p", "",
          "| DR | set | a | b | metric | n pairs | median diff | mean diff | p |", "|---|---|---|---|---|---|---|---|---|"]
    for c in res["paired"]:
        if not c.get("n_pairs"):
            continue
        lo, hi = c["median_ci"]
        pv = c.get("wilcoxon_p")
        L.append(f"| {c['dr']} | {c['set']} | {'/'.join(c['a'])} | {'/'.join(c['b'])} | {c['metric']} | {c['n_pairs']} | "
                 f"{c['median_diff']:.1f} [{lo:.1f}, {hi:.1f}] | {c['mean_diff']:.1f} | {'-' if pv is None else f'{pv:.3g}'} |")  # fmt: skip
    if res["cross"]:
        L += ["", "## Executed hand vs the PIPELINE (R27) reference hand at contact (world, mm)", "",
              "| DR | set | arm | n | median [95 % CI] | p90 | max |", "|---|---|---|---|---|---|---|"]
        for c in res["cross"]:
            L.append(f"| {c['dr']} | {c['set']} | {c['arm']} | {c['n']} | {_fmt(c)} | {c['p90']:.1f} | {c['max']:.1f} |")
    if res.get("e6_feasibility_rule_148"):
        L += ["", "## E6 feasibility rule (issue 148, proposed, descriptive)", ""]
        for dr, f in res["e6_feasibility_rule_148"].items():
            L.append(f"- {dr} (DR:arm): complete without fall {100 * f['complete_frac']:.0f} % (090 rule {100 * f['complete_frac_090']:.0f} %), median mpjpe_l T2/T0 = "
                     f"{f['mpjpe_ratio_T2_over_T0']:.2f} -> {'works' if f['works'] else 'does not work'} by the proposed rule")
    return "\n".join(L) + "\n"


def demo_records() -> list[dict]:
    """Synthetic run records (4 samples, arms R27/R29, DR on) for docs and tests.

    Example:
        >>> len(demo_records())
        8
    """
    out = []
    for i in range(4):
        for arm, d in (("R27", 0.0), ("R29", 1.0)):
            out.append({"arm": arm, "sample_id": f"s{i:03d}", "set": "dc14", "noise": "none", "dr": "on", "fell": False,
                        "status": "running", "mpjpe_l_mm": 20.0 + i + d, "ee_err_pelvis_at_contact_mm": 25.0 + d,
                        "ee_err_world_at_contact_mm": 150.0 + 10 * i + d, "robot_hand_at_contact": [0.03 * d, 0.0, 1.0],
                        "ref_hand_at_contact": [0.0, 0.0, 1.0], "robot_waist_rp_max_abs_rad": [0.04, 0.05]})  # fmt: skip
    return out
