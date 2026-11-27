"""Experiment analysis (issue 098 on top of :mod:`aggregate`, plus the 084/117 reporting rules) for one sweep directory.

Reads ``<exp_dir>/<run_id>/{manifest,result,metrics}.json`` and ``<exp_dir>/_plan.json``; writes ``<exp_dir>/_analysis/``:

* ``runs.csv`` (tidy long table, every run, nothing dropped), per DR condition ``dr_<on|off>/{summary.csv, summary.md,
  paired.csv, failures.csv}`` (headline DR first, both always reported);
* ``out_of_workspace.csv`` (unreachable cells: never run, never failures), ``not_run.csv`` (arms whose prerequisite is
  missing), ``excluded.csv`` (084 exclusion rule) and ``errors.csv`` (infrastructure errors);
* E2 only: ``selection.csv`` / ``selection_summary.csv`` / ``score_correlations.csv`` (selection replay, score direction
  from ``score_direction``; a score whose correlation with EE error has the wrong sign is flagged in the report and in
  ``verdict.json`` ``warnings``);
* experiments with ``analysis.monotonic`` (E4): ``monotonicity.csv`` (096 check per DR, arm and noise series);
* cell experiments: ``boundary_037.csv`` (empirical vs 037 reachability: reachable cells with 0 successes at the baseline
  level, near-boundary flags);
* press verification (:mod:`press_verify`, user requirement: only a hand push counts): every run keeps API-2's detector
  verdict as ``success_detector`` (the live 085 contact rule, ``detector_rule: contact``, from protocol amendment 2) and
  gets ``success_contact`` from an offline geometric check of its telemetry; ``success`` (rates, pairs, verdict, figures)
  is the column named by ``press_verify.yaml`` ``headline_success`` (amendment 2: ``detector``); ``success_definitions.csv``
  compares the two per DR / arm, ``verdict.json`` ``verdict_crosscheck`` holds the 117 rule on the other column
  (``crosscheck_column``), and runs recorded with the legacy proximity rule are counted in ``warnings``;
* ``failure_modes.csv`` (one 119-style label per run, :mod:`failure_modes`, counted per DR / arm / factor level; the
  label of every run is also in ``runs.csv`` column ``failure_mode``) and, for cell experiments, per DR
  ``summary_by_hand.csv`` (the cell's 037 hand: left-hand cells are pressed with the right hand by API-2 today);
* plan vs results (:mod:`reconcile`, amendment 3): every run of ``_plan.json`` is ``ok`` / ``failed`` / ``excluded`` /
  ``missing`` (column ``plan_status`` in ``runs.csv``; a missing run without a directory gets a placeholder row, so the
  summaries' ``n`` / ``n_planned`` / ``n_missing`` count it); ``reconciliation.csv`` (per DR / arm / factors) and
  ``missing.csv`` (every missing run and why); run directories the plan does not list are ``unplanned`` (counted, warned);
* telemetry metrics (:mod:`api2_telemetry`): runs recorded without the ``tel_*`` columns get them offline from
  ``<run>/orchestrator/telemetry.npz`` (088-091, press-contact stability, ``jitter_rms_jerk``);
* motion provenance (:mod:`motion_provenance`, amendment 3): each completed run's executed clip label (API-2's
  ``motion_source_api2``) is checked against its arm's effective motion (generated / bank / ik):
  ``motion_provenance.csv`` lists contradictions; runs of one (cell, seed, skill) must share one stored candidate set
  (``cand_set_sha16``), else a warning;
* ``verdict.json`` (117 rule on the headline DR, rows restricted by ``analysis.verdict_filter``; with ``reconciliation``
  and ``missing_runs``) and ``report.md``. Outputs are byte-deterministic (sorted rows, fixed seed).

Statistics settings come from the protocol's ``statistics`` block (part of the hashed bundle), not from
``configs/eval_gates.yaml``; ``analysis.json`` records the values used.

The 084 stopping rule is applied: if (errors + excluded) / runs > ``max_infra_crash_rate`` the verdict is replaced by
``STOP: infrastructure crash rate ...`` (fix and re-run, no analysis claim). Amendment 3 refusals (``stopping_rules``):
missing planned runs (overall or among the verdict's headline rows) above ``max_missing_fraction``, no ``_plan.json`` at
all, or motion-provenance contradictions above ``max_provenance_mismatch_fraction`` replace the verdict by ``REFUSED: ...``
(the rule's value is kept as ``verdict_unrefused``).

Post hoc experiments (:mod:`.post_hoc`, e.g. E1W; not in ``protocol_v1.yaml``): ``verdict.json`` gets
``post_hoc = {label, after, reason, files_hash}`` and ``report.md`` a POST HOC banner and the heading "Verdict (post hoc: no
pre-registered rule)"; the verdict is ``descriptive``. The outputs of pre-registered experiments do not change.

Example:
    >>> import tempfile
    >>> from agentic_humanoids.eval.sweep import run_sweep
    >>> d = tempfile.mkdtemp(); _ = run_sweep("E3", "tiny", backend="stub", launcher="inline", exp_dir=d, quiet=True)
    >>> res = analyze(d, cfg=StatsCfg(bootstrap_resamples=200))
    >>> res["counts"]["ok"], res["counts"]["missing"], res["verdict"]["hypothesis"], (Path(d) / "_analysis" / "report.md").exists()
    (16, 0, 'H3', True)
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .aggregate import _write_csv, failure_histogram, load_experiment, paired_table, summarize_rows
from .api2_telemetry import enrich_rows
from .arms import load_arms
from .config import StatsCfg
from .motion_provenance import effective_motion, provenance_mismatch
from .failure_modes import failure_table, label_rows, load_failure_rules
from .press_verify import load_press_verify_config, verify_rows
from .stats import wilson_interval
from .noise_study import boundary_vs_037, monotonicity
from .post_hoc import post_hoc_record
from .protocol import ExperimentCfg, Protocol, load_cells, load_experiment_cfg, load_protocol
from .reconcile import missing_fraction, placeholder_rows, reconcile, reconciliation_table
from .report import fmt, md_table, summary_md
from .rundir import read_json, write_json_atomic
from .selection_replay import replay, score_correlations, selection_summary
from .verdicts import apply_verdict

__all__ = ["analyze", "split_rows", "continuous_metrics", "dr_order", "success_definitions", "motion_provenance_rows",
           "candidate_set_conflicts"]


def continuous_metrics(ec: ExperimentCfg) -> list[str]:
    """Metric columns summarised with bootstrap CIs (``success`` is handled as a rate).

    Example:
        >>> continuous_metrics(load_experiment_cfg("E1"))[:2]
        ['ee_err_world_at_contact_mm', 'ee_err_pelvis_at_contact_mm']
    """
    m = ec.metrics
    names = [m.get("primary")] + list(m.get("secondary") or []) + list(m.get("report") or [])
    out = []
    for n in names:
        if n and n not in ("success",) and n not in out:
            out.append(n)
    return out


def split_rows(rows: Sequence[dict]) -> dict[str, list[dict]]:
    """``ok`` (completed), ``excluded``, ``error`` (infrastructure), ``other`` (running / no manifest).

    Example:
        >>> s = split_rows([{"run_status": "ok"}, {"run_status": "error", "excluded": True}, {"run_status": "error"}, {"run_status": None}])
        >>> {k: len(v) for k, v in s.items()}
        {'ok': 1, 'excluded': 1, 'error': 1, 'other': 1}
    """
    out: dict[str, list[dict]] = {"ok": [], "excluded": [], "error": [], "other": []}
    for r in rows:
        st = r.get("run_status")
        if st == "ok":
            out["ok"].append(r)
        elif st == "error":
            out["excluded" if r.get("excluded") else "error"].append(r)
        else:
            out["other"].append(r)
    return out


def dr_order(rows: Sequence[dict], headline: str) -> list[str]:
    """DR conditions present, headline first.

    Example:
        >>> dr_order([{"dr": "off"}, {"dr": "on"}], "on")
        ['on', 'off']
    """
    present = sorted({r.get("dr") for r in rows if r.get("dr") is not None})
    return ([headline] if headline in present else []) + [d for d in present if d != headline]


def _levels(rows: Sequence[dict], factors: Sequence[str]) -> list[dict]:
    if not factors:
        return [{}]
    vals = [sorted({r.get(f) for r in rows if r.get(f) is not None}, key=str) for f in factors]
    return [dict(zip(factors, c, strict=True)) for c in itertools.product(*vals)]


def _pairs(rows: Sequence[dict], ec: ExperimentCfg, metrics: list[str], cfg: StatsCfg, unit_key: str) -> list[dict]:
    out = []
    keys = [unit_key, "generation_seed"]
    for a, b in ec.analysis.pairs:
        for lvl in _levels(rows, ec.analysis.group_factors):
            sub = [r for r in rows if all(r.get(k) == v for k, v in lvl.items())]
            if not any(r.get("arm") == a for r in sub) or not any(r.get("arm") == b for r in sub):
                continue
            for p in paired_table(sub, a, b, metrics, cfg, pair_keys=keys):
                out.append({**lvl, **p})
    return out


def _pairs_md(pairs: Sequence[dict], factors: Sequence[str]) -> str:
    hdr = list(factors) + ["metric", "a", "b", "pairs", "unpaired a/b", "median diff (b-a)", "median 95% CI", "mean diff", "mean 95% CI", "low n"]
    rows = []
    for p in pairs:
        rows.append([p.get(f) for f in factors] + [p["metric"], p["arm_a"], p["arm_b"], p["n_pairs"], f"{p['unpaired_a']}/{p['unpaired_b']}",
                     p.get("median_diff"), p.get("median_ci"), p.get("mean_diff", p.get("diff")), p.get("mean_ci", p.get("ci")), p.get("low_n")])  # fmt: skip
    return md_table(hdr, rows, 3)


def analyze(exp_dir: str | Path, exp_id: str | None = None, *, out_dir: str | Path | None = None, protocol: Protocol | None = None,
            cfg: StatsCfg | None = None) -> dict[str, Any]:  # fmt: skip
    """Analyse one sweep directory (see module doc). Returns ``{counts, crash_rate, verdict, outputs}``.

    Example:
        >>> analyze("/nonexistent_dir_for_doc", "E1", out_dir=__import__("tempfile").mkdtemp())["counts"]["runs"]
        0
    """
    ed = Path(exp_dir)
    p = protocol or load_protocol()
    cfg = cfg or p.statistics.stats_cfg()  # the pre-registered (hashed) statistics, not configs/eval_gates.yaml
    plan = read_json(ed / "_plan.json") or {}
    exp = exp_id or plan.get("exp")
    if not exp:
        raise ValueError(f"{ed}: no _plan.json; pass exp_id")
    ec = load_experiment_cfg(exp, p)
    ph = None if exp in p.experiments else post_hoc_record(exp, p)   # post hoc (outside the pre-registration): labelled
    out = Path(out_dir) if out_dir else ed / "_analysis"
    out.mkdir(parents=True, exist_ok=True)
    rules = load_failure_rules()
    pv = load_press_verify_config()
    rows = label_rows(verify_rows(enrich_rows(load_experiment(ed), ed), ed, pv), rules)
    rec = reconcile(plan.get("runs") or [], rows) if plan else None
    n = len(rows)  # runs with a directory (084 crash-rate denominator, unchanged)
    real = split_rows(rows)
    crash = (len(real["error"]) + len(real["excluded"])) / n if n else 0.0
    if rec is not None:
        rows = placeholder_rows(rec, rows)
    prov = motion_provenance_rows(rows, ec)
    parts = split_rows(rows)
    unit_key = "sample_id" if ec.unit == "sample" else "cell"
    metrics = continuous_metrics(ec)
    group = ["arm"] + list(ec.analysis.group_factors)
    synthetic = any(r.get("synthetic") is True for r in rows)
    outputs: dict[str, str] = {}
    _write_csv(out / "runs.csv", sorted(rows, key=lambda r: str(r.get("run_id"))))
    per_dr: dict[str, dict] = {}
    for dr in dr_order(rows, p.dr.headline):
        sub = [r for r in rows if r.get("dr") == dr]
        ok = [r for r in sub if r.get("run_status") == "ok"]
        dd = out / f"dr_{dr}"
        dd.mkdir(exist_ok=True)
        summ = _with_plan_counts(summarize_rows(sub, group, metrics, cfg), sub, group)
        pairs = _pairs(ok, ec, metrics, cfg, unit_key) if ec.analysis.pairs else []
        _write_csv(dd / "summary.csv", summ)
        _write_csv(dd / "paired.csv", pairs)
        _write_csv(dd / "failures.csv", failure_histogram(sub, group))
        if ec.unit != "sample":
            _write_csv(dd / "summary_by_hand.csv", summarize_rows(sub, ["arm", "hand"] + list(ec.analysis.group_factors), metrics[:1], cfg))
        (dd / "summary.md").write_text(summary_md(summ, group, metrics, (), n_rows=len(sub)))
        per_dr[dr] = {"summary": summ, "pairs": pairs, "n": len(sub)}
    sel_md = ""
    warnings: list[str] = []
    replayed: list[dict] = []
    if ec.analysis.selection:
        s = ec.analysis.selection
        ok_all = parts["ok"]
        dirs = dict(s.get("score_direction") or {})
        warnings += [f"score {c} has no direction in {ec.id}.yaml score_direction; the default for that column was used"
                     for c in sorted(set(s["selectors"].values())) if c != "random_feasible" and c not in dirs and any(c in r for r in ok_all)]  # fmt: skip
        replayed = replay(ok_all, s["selectors"], s["ks"], feasible_col=s.get("feasible_column", "cand_feasible"), directions=dirs)
        ss = selection_summary(replayed, cfg)
        corr = score_correlations(ok_all, [c for c in s["selectors"].values() if c != "random_feasible"], cfg, dirs)
        warnings += [f"score {c['score']} declared {c['direction']}-is-better but rho(score, EE error) = {fmt(c['rho_ee'])} "
                     f"[{fmt(c['rho_ee_lo'])}, {fmt(c['rho_ee_hi'])}]: direction looks INVERTED (selectors would pick the worst candidate)"
                     for c in corr if c["direction_check"] == "inverted?"]  # fmt: skip
        _write_csv(out / "selection.csv", replayed)
        _write_csv(out / "selection_summary.csv", ss)
        _write_csv(out / "score_correlations.csv", corr)
        sel_md = "## Selection replay (mean success over units, bootstrap 95% CI; S0 = exact expectation)\n\n" + md_table(
            ["dr", "selector", "K", "units", "success", "95% CI", "median EE (mm)"],
            [[x["dr"], x["selector"], x["k"], x["n_units"], x["success_mean"], (x["success_lo"], x["success_hi"]), x["ee_median"]] for x in ss], 3)
        if corr:
            sel_md += "\n\n## Score vs outcome (Spearman, cluster bootstrap over cells)\n\n" + md_table(
                ["score", "better", "n", "rho vs EE error", "95% CI", "rho vs success", "direction check"],
                [[c["score"], c["direction"], c["n"], c["rho_ee"], (c["rho_ee_lo"], c["rho_ee_hi"]), c["rho_success"], c["direction_check"]]
                 for c in corr], 3)  # fmt: skip
    mono: list[dict] = []
    if ec.analysis.monotonic:
        mc = ec.analysis.monotonic
        mono = monotonicity(parts["ok"], mc["factor"], list(mc.get("series") or []), mc.get("baseline_level"), cfg.confidence)
        _write_csv(out / "monotonicity.csv", mono)
    bnd: list[dict] = []
    if ec.unit != "sample":
        base = {}
        if ec.analysis.monotonic and ec.analysis.monotonic.get("baseline_level") is not None:
            base = {ec.analysis.monotonic["factor"]: ec.analysis.monotonic["baseline_level"]}
        bnd = boundary_vs_037(parts["ok"], load_cells(p, plan.get("profile")), base, ec.analysis.boundary_margin_m)
        _write_csv(out / "boundary_037.csv", bnd)
    recon = reconciliation_table(rows, ["dr"] + group) if rec is not None else []
    _write_csv(out / "reconciliation.csv", recon)
    _write_csv(out / "missing.csv", [{k: m.get(k) for k in ("run_id", "arm", "dr", "cell", "sample_id", "generation_seed", *ec.analysis.group_factors,
                                                           "plan_reason")} for m in (rec or {}).get("missing", [])])  # fmt: skip
    if rec is not None and rec["unplanned"]:
        warnings.append(f"{len(rec['unplanned'])} run director(y/ies) not listed in _plan.json (unplanned; analysed, see runs.csv plan_status), "
                        f"e.g. {rec['unplanned'][0]}")  # fmt: skip
    mism = [r for r in prov if r["mismatch"]]
    _write_csv(out / "motion_provenance.csv", mism)
    if mism:
        warnings.append(f"{len(mism)} completed run(s) executed a clip that contradicts the arm's motion source (e.g. {mism[0]['run_id']}: "
                        f"expected {mism[0]['expected']}, API-2 clip {mism[0]['motion_source_api2']}); see motion_provenance.csv")  # fmt: skip
    conflicts = candidate_set_conflicts(parts["ok"])
    if conflicts:
        warnings.append(f"{len(conflicts)} (cell, seed, skill) unit(s) were served by more than one stored candidate set (regenerated "
                        f"mid-sweep?), e.g. {conflicts[0]}")  # fmt: skip
    fm = failure_table(rows, ["dr"] + group, rules)
    _write_csv(out / "failure_modes.csv", fm)
    sdef = success_definitions(rows, ["dr"] + group, cfg.confidence)
    _write_csv(out / "success_definitions.csv", sdef)
    req_ref = [r for r in parts["ok"] if r.get("ee_err_ref") == "request_target" and r.get("noise_sigma_m")]
    if req_ref:
        warnings.append(f"{len(req_ref)} noisy run(s) score EE error against the REQUEST (noisy) target: the true-target recompute "
                        "was unavailable (see ee_err_ref)")  # fmt: skip
    oow = plan.get("out_of_workspace") or []
    _write_csv(out / "out_of_workspace.csv", [{k: c.get(k) for k in ("id", "z", "y", "depth", "hand", "reason", "margin_m")} for c in oow])
    _write_csv(out / "not_run.csv", plan.get("not_run") or [])
    _write_csv(out / "excluded.csv", [{"run_id": r.get("run_id"), "arm": r.get("arm"), "error_code": r.get("error_code")} for r in parts["excluded"]])
    _write_csv(out / "errors.csv", [{"run_id": r.get("run_id"), "arm": r.get("arm"), "error_code": r.get("error_code")} for r in parts["error"]])
    hyp = ec.hypothesis
    h = p.hypotheses.get(hyp)
    vf = ec.analysis.verdict_filter
    head = [r for r in parts["ok"] if r.get("dr") == p.dr.headline and all(r.get(k) == v for k, v in vf.items())]
    if h is None:
        verdict = {"hypothesis": hyp, "verdict": "descriptive"}
    else:
        verdict = apply_verdict(hyp, h.status, head, h.thresholds, replayed=replayed, dr=p.dr.headline, cfg=cfg)
        alt = "success_detector" if pv.headline_success == "contact_verified" else "success_contact"
        if any(r.get(alt) is not None for r in head):

            def swap(rs: list[dict]) -> list[dict]:  # cross-check column; unverifiable rows keep the headline value
                return [{**r, "success": r.get(alt) if r.get(alt) is not None else r.get("success")} for r in rs]

            rep_d = replay(swap(parts["ok"]), ec.analysis.selection["selectors"], ec.analysis.selection["ks"],
                           feasible_col=ec.analysis.selection.get("feasible_column", "cand_feasible"),
                           directions=dict(ec.analysis.selection.get("score_direction") or {})) if ec.analysis.selection else []  # fmt: skip
            vd = apply_verdict(hyp, h.status, swap(head), h.thresholds, replayed=rep_d, dr=p.dr.headline, cfg=cfg)
            vx = {k: vd.get(k) for k in ("verdict", "reason", "success_base", "success_treat", "diff", "ci", "n_min", "n_pairs")}
            verdict = {**verdict, "success_column": pv.headline_success, "crosscheck_column": alt, "verdict_crosscheck": vx}
            if alt == "success_detector":
                verdict["verdict_detector"] = vx
        else:
            verdict = {**verdict, "success_column": pv.headline_success}
    if pv.headline_success == "detector":
        legacy = [r for r in parts["ok"] if r.get("detector_rule") not in (None, "contact")]
        if legacy:
            warnings.append(f"{len(legacy)} run(s) were scored by the legacy proximity detector (detector_rule "
                            f"{sorted({str(r.get('detector_rule')) for r in legacy})}), not the contact rule of the headline")  # fmt: skip
    stop = crash > p.stopping_rules.max_infra_crash_rate
    if stop:
        verdict = {**verdict, "verdict": f"STOP: infrastructure crash rate {crash:.1%} > {p.stopping_rules.max_infra_crash_rate:.0%} (fix and re-run)"}
    verdict = _refusals(verdict, rec, rows, prov, p, vf)
    verdict = {**verdict, "dr": p.dr.headline, "synthetic": synthetic, "protocol_hash": plan.get("protocol_hash")}
    if ph is not None:
        verdict["post_hoc"] = ph
    if vf:
        verdict["verdict_rows"] = vf
    if warnings:
        verdict["warnings"] = warnings
    write_json_atomic(out / "verdict.json", _clean(verdict))
    counts = {"runs": n, "ok": len(parts["ok"]), "excluded": len(parts["excluded"]), "error": len(parts["error"]), "other": len(parts["other"]),
              "out_of_workspace_cells": len(oow), "not_run_arms": len(plan.get("not_run") or []),
              **({f"plan_{k}": v for k, v in rec["counts"].items()} if rec is not None else {"plan_planned": None}),
              "missing": (rec or {}).get("counts", {}).get("missing", 0), "provenance_mismatch": len(mism)}  # fmt: skip
    extra_md = _extra_md(ec, mono, bnd, warnings) + _success_md(sdef, ["dr"] + group, pv.headline_success) + _failure_md(fm, ["dr"] + group, rules)
    extra_md = _plan_md(rec, recon, ["dr"] + group) + extra_md
    (out / "report.md").write_text(_report(exp, plan, ec, p, counts, crash, verdict, per_dr, group, metrics, sel_md + extra_md, oow, synthetic))
    for f in sorted(out.rglob("*")):
        if f.is_file():
            outputs[str(f.relative_to(out))] = f.name
    res = {"exp": exp, "counts": counts, "crash_rate": crash, "verdict": verdict, "outputs": sorted(outputs),
           "stats": cfg.model_dump(), "monotonicity": mono, "boundary_zero_success": [b for b in bnd if b["zero_success"]]}  # fmt: skip
    write_json_atomic(out / "analysis.json", _clean(res))
    return res


def _with_plan_counts(summ: list[dict], rows: Sequence[dict], group: Sequence[str]) -> list[dict]:
    """Summary rows + ``n_planned`` / ``n_missing`` of their group (None when the rows carry no ``plan_status``)."""
    tab = {tuple(t.get(g) for g in group): t for t in reconciliation_table(rows, group)} if any("plan_status" in r for r in rows) else {}
    out = []
    for srow in summ:
        t = tab.get(tuple(srow.get(g) for g in group))
        out.append({**srow, "n_planned": t["planned"] if t else None, "n_missing": t["missing"] if t else None})
    return out


def motion_provenance_rows(rows: Sequence[dict], ec: ExperimentCfg) -> list[dict]:
    """Per completed run: the arm's effective motion (``expected``: the run's own ``motion_source_eval``, else derived from
    the arm and experiment configs) vs API-2's clip label; ``mismatch`` per :func:`provenance_mismatch`.

    Example:
        >>> motion_provenance_rows([{"run_id": "r", "run_status": "ok", "arm": "B", "motion_source_api2": "bank:2_0_-33_-83"}],
        ...                        load_experiment_cfg("E1"))[0]["mismatch"]
        True
    """
    arms = load_arms()
    out = []
    for r in rows:
        if r.get("run_status") != "ok" or r.get("arm") not in arms or arms[r["arm"]].kind != "skill":
            continue
        exp = r.get("motion_source_eval") or effective_motion(arms[r["arm"]], ec)["source"]
        out.append({"run_id": r.get("run_id"), "arm": r.get("arm"), "dr": r.get("dr"), "expected": exp,
                    "motion_source_api2": r.get("motion_source_api2"), "mismatch": provenance_mismatch(exp, r.get("motion_source_api2"))})  # fmt: skip
    return sorted(out, key=lambda x: str(x["run_id"]))


def candidate_set_conflicts(rows: Sequence[dict]) -> list[str]:
    """``<cell>__g<seed>__<skill>`` units whose completed runs carry more than one ``cand_set_sha16``.

    Example:
        >>> candidate_set_conflicts([{"cell": "c", "generation_seed": 0, "cand_set_skill": "s", "cand_set_sha16": x} for x in "ab"])
        ['c__g0__s']
    """
    seen: dict[str, set] = {}
    for r in rows:
        if r.get("cand_set_sha16"):
            seen.setdefault(f"{r.get('cell')}__g{int(r.get('generation_seed') or 0)}__{r.get('cand_set_skill')}", set()).add(r["cand_set_sha16"])
    return sorted(k for k, v in seen.items() if len(v) > 1)


def _refusals(verdict: dict, rec: dict | None, rows: Sequence[dict], prov: Sequence[dict], p: Protocol, vf: dict) -> dict:
    """Amendment 3: refuse the claim on missing planned runs, a missing plan, or contradicting motion provenance."""
    sr = p.stopping_rules
    why: list[str] = []
    if rec is None:
        why.append("no _plan.json: the planned runs are unknown, so missing runs cannot be counted")
        info: dict[str, Any] = {"plan": "missing"}
    else:
        k, n_p, f = missing_fraction(rows)
        head = [r for r in rows if r.get("dr") == p.dr.headline and all(r.get(a) == b for a, b in vf.items())]
        kh, nh, fh = missing_fraction(head)
        info = {**rec["counts"], "missing_fraction": round(f, 6), "headline_missing": kh, "headline_planned": nh,
                "headline_missing_fraction": round(fh, 6), "max_missing_fraction": sr.max_missing_fraction}  # fmt: skip
        if max(f, fh) > sr.max_missing_fraction:
            why.append(f"{k} of {n_p} planned runs missing ({f:.1%}; headline rows {kh} of {nh}, {fh:.1%}) > "
                       f"{sr.max_missing_fraction:.0%} (finish the sweep; missing.csv lists them)")  # fmt: skip
    km = sum(1 for x in prov if x["mismatch"])
    fm = km / len(prov) if prov else 0.0
    info |= {"provenance_mismatch": km, "provenance_checked": len(prov), "max_provenance_mismatch_fraction": sr.max_provenance_mismatch_fraction}
    if fm > sr.max_provenance_mismatch_fraction:
        why.append(f"{km} of {len(prov)} completed runs executed a different motion source than their arm states (motion_provenance.csv)")
    out = {**verdict, "reconciliation": info, "missing_runs": [m["run_id"] for m in (rec or {}).get("missing", [])]}
    if why:
        out |= {"verdict_unrefused": verdict.get("verdict"), "verdict": "REFUSED: " + "; ".join(why), "refused": why}
    return out


def _plan_md(rec: dict | None, recon: list[dict], group: list[str]) -> str:
    if rec is None:
        return "\n## Plan vs results\n\nno `_plan.json`: planned runs unknown (claim refused).\n"
    c = rec["counts"]
    L = ["", "## Plan vs results (every planned run: ok / failed / excluded / missing)", "",
         md_table(["planned", "ok", "failed (infrastructure)", "excluded (084 rule)", "missing", "unplanned dirs"],
                  [[c["planned"], c["ok"], c["failed"], c["excluded"], c["missing"], c["unplanned"]]]), ""]  # fmt: skip
    if recon:
        L += [md_table(group + ["planned", "ok", "failed", "excluded", "missing", "unplanned"],
                       [[r.get(g) for g in group] + [r["planned"], r["ok"], r["failed"], r["excluded"], r["missing"], r["unplanned"]]
                        for r in recon], 3), ""]  # fmt: skip
    if rec["missing"]:
        L += [f"Missing runs ({len(rec['missing'])}; reason in missing.csv): " + ", ".join(m["run_id"] for m in rec["missing"]), ""]
    return "\n".join(L) + "\n"


def _extra_md(ec: ExperimentCfg, mono: list[dict], bnd: list[dict], warnings: list[str]) -> str:
    L: list[str] = []
    if warnings:
        L += ["", "## Warnings", ""] + [f"- {w}" for w in warnings]
    if mono:
        ser = list((ec.analysis.monotonic or {}).get("series") or [])
        L += ["", f"## Monotonicity in {ec.analysis.monotonic['factor']} (096; baseline level shared by every series)", "",
              md_table(["dr", "arm"] + ser + ["levels", "n", "success", "Wilson lo", "Wilson hi", "non-increasing (points)",
                                              "non-increasing (within CI)", "violations"],
                       [[m["dr"], m["arm"]] + [m.get(x) for x in ser] + [m["levels"], m["n"], m["success"], m["wilson_lo"], m["wilson_hi"],
                                                                        m["monotone_point"], m["monotone_within_ci"], m["violations"] or "-"]
                        for m in mono], 3)]  # fmt: skip
    if bnd:
        zero = [b for b in bnd if b["zero_success"]]
        near_fail = [b for b in bnd if b["near_boundary"] and b["successes"] < b["n"]]
        L += ["", "## Empirical vs 037 reachability boundary (baseline level)", "",
              f"{len({b['cell'] for b in bnd})} reachable cells run; cells 037 calls reachable with 0 successes across all seeds: "
              f"{len(zero)} (cell, dr, arm) groups; groups with failures near the 037 boundary: {len(near_fail)}.", ""]  # fmt: skip
        if zero:
            L += [md_table(["cell", "dr", "arm", "n", "037 margin (m)", "near boundary", "out-of-workspace neighbours"],
                           [[b["cell"], b["dr"], b["arm"], b["n"], b["margin_m"], b["near_boundary"], b["out_of_workspace_neighbours"] or "-"]
                            for b in zero], 4)]  # fmt: skip
    return ("\n".join(L) + "\n") if L else ""


def success_definitions(rows: Sequence[dict], group: Sequence[str], confidence: float = 0.95) -> list[dict]:
    """Per group: presses by the legacy detector vs contact-verified presses (Wilson CIs), and detector-only presses.

    Example:
        >>> success_definitions([{"run_status": "ok", "arm": "B", "success_detector": True, "success_contact": False},
        ...                      {"run_status": "ok", "arm": "B", "success_detector": True, "success_contact": True}], ["arm"])[0]["detector_only"]
        1
    """
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if r.get("run_status") == "ok" and "success_detector" in r:
            groups.setdefault(tuple(r.get(g) for g in group), []).append(r)
    out = []
    for k in sorted(groups, key=lambda t: tuple(str(x) for x in t)):
        rs = groups[k]
        n = len(rs)
        kd = sum(1 for r in rs if r.get("success_detector") is True)
        kc = sum(1 for r in rs if r.get("success_contact") is True)
        dl, dh = wilson_interval(kd, n, confidence)
        cl, ch = wilson_interval(kc, n, confidence)
        out.append({**dict(zip(group, k, strict=True)), "n": n, "detector": kd, "detector_rate": kd / n, "detector_lo": dl, "detector_hi": dh,
                    "contact_verified": kc, "contact_rate": kc / n, "contact_lo": cl, "contact_hi": ch,
                    "detector_only": sum(1 for r in rs if r.get("success_detector") is True and r.get("success_contact") is False),
                    "unverifiable": sum(1 for r in rs if r.get("success_detector") is True and r.get("success_contact") is None)})  # fmt: skip
    return out


def _success_md(sd: list[dict], group: list[str], headline: str) -> str:
    if not sd:
        return ""
    return ("\n## Success definitions (API-2 detector vs offline geometric press check; headline column: " + headline + ")\n\n"
            + md_table(group + ["n", "detector k", "detector Wilson 95%", "geometric k", "geometric Wilson 95%", "detector-only", "unverifiable"],
                       [[r.get(g) for g in group] + [r["n"], r["detector"], (r["detector_lo"], r["detector_hi"]), r["contact_verified"],
                                                     (r["contact_lo"], r["contact_hi"]), r["detector_only"], r["unverifiable"]] for r in sd], 3) + "\n")  # fmt: skip


def _failure_md(fm: list[dict], group: list[str], rules) -> str:
    if not fm:
        return ""
    cats = [c for c in rules.categories if any(r.get(c) for r in fm)]
    return ("\n## Failure modes (119-style first-pass labels, first matching rule; configs/experiments/failure_modes.yaml)\n\n"
            + md_table(group + ["n", "failures"] + cats, [[r.get(g) for g in group] + [r["n"], r["failures"]] + [r.get(c, 0) for c in cats]
                                                         for r in fm], 3) + "\n")  # fmt: skip


def _clean(o: Any) -> Any:
    if isinstance(o, float):
        return None if math.isnan(o) else o
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def _report(exp, plan, ec, p, counts, crash, verdict, per_dr, group, metrics, sel_md, oow, synthetic) -> str:
    L = [f"# {exp} ({plan.get('profile', '?')}) — {ec.title}", ""]
    ph = verdict.get("post_hoc")
    if ph:
        L += [f"> **{ph['label']}.** Never pooled with {ph['after']} and never used to revise its hypothesis. Post hoc files "
              f"hash `{ph['files_hash']}` (configs/experiments/post_hoc/, outside the protocol bundle).", ">",
              f"> Why: {ph['reason']}", ""]  # fmt: skip
    if synthetic:
        L += ["> **SYNTHETIC DATA (stub backend): these numbers exercise the pipeline only; they are not experimental results.**", ""]
    L += [f"Issue {ec.issue}; hypothesis {ec.hypothesis}; protocol bundle hash `{plan.get('protocol_hash')}`; unit `{ec.unit}`; "
          f"headline DR condition **{p.dr.headline}** (both conditions reported).", "",
          "## Runs", "", md_table(["planned", "run dirs", "completed (ok)", "excluded (084 rule)", "infrastructure errors", "running/missing",
                                   "crash rate", "stop rule"],
                                  [[counts.get("plan_planned"), counts["runs"], counts["ok"], counts["excluded"], counts["error"], counts["other"],
                                    f"{crash:.1%}", f"> {p.stopping_rules.max_infra_crash_rate:.0%} -> stop"]]), ""]  # fmt: skip
    v = verdict
    head = "## Verdict (post hoc: no pre-registered rule)" if ph else "## Pre-registered verdict (117 rule, headline DR)"
    L += [head, "", f"**{v.get('verdict')}**" + (f" — {v['reason']}" if v.get("reason") else ""), ""]
    keys = [k for k in ("n_min", "n_pairs", "median_diff", "median_ci", "diff", "ci", "success_base", "success_treat", "spearman") if k in v]
    if keys:
        L += [md_table(["quantity", "value"], [[k, v[k] if not isinstance(v[k], float) else fmt(v[k])] for k in keys], 3), ""]
    for dr, d in per_dr.items():
        tag = " (headline)" if dr == p.dr.headline else ""
        L += [f"## DR {dr}{tag}: {d['n']} runs", ""]
        body = summary_md(d["summary"], group, metrics[:1], ()).split("\n", 2)[2]
        L += [body.strip(), ""]
        if d["pairs"]:
            L += [f"### Paired comparisons (b - a on identical (unit, seed){', per ' + ', '.join(ec.analysis.group_factors) if ec.analysis.group_factors else ''})", "",
                  _pairs_md(d["pairs"], ec.analysis.group_factors), ""]  # fmt: skip
    if sel_md:
        L += [sel_md, ""]
    L += ["## Out of workspace (issue 037; never run, never counted as failures)", "",
          f"{len(oow)} cells: " + (", ".join(c.get("id", "?") for c in oow) if oow else "none"), ""]
    nr = plan.get("not_run") or []
    L += ["## Arms not run", "", "\n".join(f"- {x['arm']}: {x['reason']}" for x in nr) if nr else "none", ""]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m agentic_humanoids.eval.analysis <exp_dir> [--exp E1]``; prints the verdict line.

    Example:
        >>> import tempfile; main(["/nonexistent_x", "--exp", "E1", "--out", tempfile.mkdtemp()])
        E1: 0 runs (0 ok, 0 excluded, 0 errors, 0 missing); verdict: REFUSED: no _plan.json: the planned runs are unknown, so missing runs cannot be counted
        0
    """
    import argparse

    ap = argparse.ArgumentParser(description="issue 098 analysis of one sweep directory")
    ap.add_argument("exp_dir")
    ap.add_argument("--exp", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    r = analyze(a.exp_dir, a.exp, out_dir=a.out)
    c = r["counts"]
    print(f"{r['exp']}: {c['runs']} runs ({c['ok']} ok, {c['excluded']} excluded, {c['error']} errors, {c['missing']} missing); "
          f"verdict: {r['verdict'].get('verdict')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
