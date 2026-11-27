#!/usr/bin/env python
"""Pooled failure-mode report (issue 119) over the M4 experiments, plus the blind manual-review packet and its scoring.

Reads every experiment's ``runs/<exp>/_analysis/runs.csv`` (written by ``agentic_humanoids.eval.analysis``), re-labels each
run with the frozen v1 rule table (``configs/experiments/failure_modes_v1.yaml``) and the live v2 table
(``failure_modes.yaml``), and checks that v1 reproduces the labels already in ``runs.csv``. Runs an experiment copied from
another (``manifest.json`` ``reused_from``, e.g. E3's and ABL's arm B from E1) appear in their experiment's rows but are
counted once in the pooled rows.

Subcommands:
* ``build [--exps E1_m4r5 ...] [--runs runs] [--out runs/failure_analysis] [--review-n 24] [--seed 0]`` writes into ``--out``:
  ``labels.csv`` (one row per run: v1 and v2 label and rule), ``named_share.csv`` (per experiment and pooled, v1 and v2),
  ``histogram.csv`` (v2 label counts per experiment / arm / DR), ``categories.csv`` (v2 failure categories, pooled
  unique runs: runs and share), ``categories_by_arm.csv`` (the same per arm), ``unclassified.csv`` (v2 ``other`` runs),
  ``sensitivity.csv`` (every threshold +-25 %), ``spec_rule.json`` (119's original executed-miss rule vs the dominant-term
  rule), ``mpjpe_correlation.csv`` (success vs API-2's ``mpjpe_l_mm`` per experiment and per arm / DR), ``report.md``, the reviewer folder
  ``review/`` (``packet.csv``, ``categories.md``, ``answers_template.csv``, ``plots/R??.png``; no labels) and the answer key
  ``review_key.csv`` (kept OUTSIDE ``review/``: hand over only ``review/``).
* ``score --answers <csv> [--out runs/failure_analysis]``: agreement of a reviewer's ``answers.csv`` (``review_id``,
  ``label``) with ``review_key.csv``; writes ``review_score.json``.

Usage (sonic env, CPU only):
    .envs/sonic/bin/python scripts/eval/failure_report.py build
    .envs/sonic/bin/python scripts/eval/failure_report.py score --answers runs/failure_analysis/review/answers.csv

Sample output (``build``):
    v1 reproduces runs.csv labels: 1940/1940 rows
    named share v1 -> v2 (pooled, unique runs): 95.6 % -> 100.0 %  (1098 failures)
    review packet: 24 failures, seed 0 -> runs/failure_analysis/review/
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from agentic_humanoids.common.runs import repo_root
from agentic_humanoids.eval.failure_modes import failure_table, label_rows, load_failure_rules
from agentic_humanoids.eval.failure_report import (
    is_failure,
    named_share,
    read_runs_csv,
    review_sample,
    score_review,
    spec_rule_agreement,
    success_metric_correlation,
    threshold_sensitivity,
)
from agentic_humanoids.eval.figures.review import review_panel
from agentic_humanoids.eval.rundir import reused_from

DEFAULT_EXPS = ["E1_m4r5", "E2_m4hr", "E3_m4r5", "E4_m4hr", "ABL_m4r5"]
CONDITIONS = {  # arm -> plain description for the reviewer (configs/experiments/arms/)
    "A": "walk-up, open loop", "Ab": "stand, open loop", "B": "stand, re-grounding (ground-truth pose)",
    "BS": "stand, re-grounding + arm servo", "G": "stand, IK-only reach", "D": "stand, re-grounding (perceived pose)",
    "H": "stand, re-grounding, best of 8 generated candidates", "Bw": "walk-up, re-grounding",
    "BSw": "walk-up, re-grounding + arm servo",
}  # fmt: skip
CATEGORY_HELP = {
    "unverified_press": "the press detector fired but the hand was not on the depressed button face",
    "infrastructure": "the run itself crashed (simulator / service error)",
    "perception": "the target could not be perceived; nothing moved",
    "fall": "the robot fell",
    "timeout": "the run hit its time limit",
    "approach": "a closed-loop walk-up stopped outside the reach box",
    "generation": "no usable motion was generated, or the planned motion itself missed the button",
    "ik": "the plan was rejected before moving (target outside the reachable set / IK / posture / predicted-error gates)",
    "drift": "the arm motion was fine relative to the body, but the body (pelvis) ended up in the wrong place",
    "tracking": "the body was in place, but the joints did not follow the planned motion closely enough",
    "contact": "the hand reached the button but did not press it",
    "other": "none of the above",
}


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, dict | list) else v) for k, v in r.items()})


def _abs(root: Path, p: str) -> Path:
    return Path(p) if Path(p).is_absolute() else root / p


def _rel(p: Path, root: Path) -> str:
    try:
        return str(p.relative_to(root))
    except ValueError:
        return str(p)


def _load(runs: Path, exps: list[str]) -> list[dict]:
    rows = []
    for e in exps:
        rs = read_runs_csv(runs / e / "_analysis" / "runs.csv", exp=e)
        if not rs:
            sys.exit(f"no runs.csv for {e} (run the experiment's analysis first)")
        for r in rs:
            r["reused_from"] = reused_from(runs / e / str(r["run_id"]))
            r["stored_label"] = r.pop("failure_mode", None)
            r["stored_rule"] = r.pop("failure_rule", None)
        rows += rs
    return rows


def _share_rows(v1: list[dict], v2: list[dict], unique: list[bool]) -> list[dict]:
    out = []
    for tag, rows in (("v1", v1), ("v2", v2)):
        for d in named_share(rows, group=("exp",)):
            out.append({"rules": tag, "scope": d.pop("exp"), **d})
        pooled = named_share([r for r, u in zip(rows, unique, strict=True) if u], group=())
        out.append({"rules": tag, "scope": "pooled_unique", **pooled[0]})
    return out


def build(args: argparse.Namespace) -> int:
    root = repo_root()
    out, runs = _abs(root, args.out), _abs(root, args.runs)
    out.mkdir(parents=True, exist_ok=True)
    rules_v1, rules_v2 = load_failure_rules("experiments/failure_modes_v1"), load_failure_rules()
    base = _load(runs, args.exps)
    v1, v2 = label_rows(base, rules_v1), label_rows(base, rules_v2)
    unique = [r["reused_from"] is None for r in base]
    stored = [r for r in base if r["stored_label"] is not None]
    repro = sum(a.get("failure_mode") == r["stored_label"] for a, r in zip(v1, base, strict=True) if r["stored_label"] is not None)
    print(f"v1 reproduces runs.csv labels: {repro}/{len(stored)} rows")

    _write_csv(out / "labels.csv", [{"exp": r["exp"], "run_id": r["run_id"], "arm": r.get("arm"), "cell": r.get("cell"),
                                     "dr": r.get("dr"), "reused_from": r["reused_from"],
                                     "label_v1": a.get("failure_mode"), "rule_v1": a.get("failure_rule"),
                                     "label_v2": b.get("failure_mode"), "rule_v2": b.get("failure_rule")}
                                    for r, a, b in zip(base, v1, v2, strict=True)])  # fmt: skip
    share = _share_rows(v1, v2, unique)
    _write_csv(out / "named_share.csv", share)
    hist = failure_table(v2, group=("exp", "arm", "dr"), rules=rules_v2)
    _write_csv(out / "histogram.csv", hist)
    other = [{"exp": r["exp"], "run_id": r["run_id"], "rule": r.get("failure_rule"), "error_code": r.get("error_code"),
              "error_reason": r.get("error_reason")} for r in v2 if r.get("failure_mode") == "other"]  # fmt: skip
    _write_csv(out / "unclassified.csv", other)
    uniq_rows = [r for r, u in zip(v2, unique, strict=True) if u]
    sens = threshold_sensitivity(uniq_rows, rules_v2)
    _write_csv(out / "sensitivity.csv", sens)
    spec = spec_rule_agreement(uniq_rows, rules_v2)
    (out / "spec_rule.json").write_text(json.dumps(spec, indent=1) + "\n")
    corr = [{"exp": e, **success_metric_correlation([r for r in v2 if r["exp"] == e], "mpjpe_l_mm")} for e in args.exps]
    corr.append({"exp": "pooled_unique", **success_metric_correlation(uniq_rows, "mpjpe_l_mm")})
    keys = sorted({(r["exp"], str(r.get("arm")), str(r.get("dr"))) for r in v2})
    corr_arm = [{"exp": e, "arm": a, "dr": d, **success_metric_correlation(
        [r for r in v2 if (r["exp"], str(r.get("arm")), str(r.get("dr"))) == (e, a, d)], "mpjpe_l_mm")} for e, a, d in keys]
    _write_csv(out / "mpjpe_correlation.csv", [{"level": "experiment", **c} for c in corr]
               + [{"level": "arm_dr", **c} for c in corr_arm])  # fmt: skip

    sample = review_sample(uniq_rows, n=args.review_n, seed=args.seed)
    rev = out / "review"
    packet, key = [], []
    for s in sample:
        rid, rdir = s["review_id"], runs / s["exp"] / str(s["run_id"])
        png = review_panel(rdir / "orchestrator" / "telemetry.npz", rev / "plots" / f"{rid}.png", rid)
        packet.append({"review_id": rid, "condition": CONDITIONS.get(str(s.get("arm")), s.get("arm")),
                       "physics_randomization": s.get("dr"), "error_code": s.get("error_code"),
                       "error_reason": s.get("error_reason"), "moved": png is not None,
                       "plot": f"plots/{rid}.png" if png else "", "run_dir": _rel(rdir, root)})  # fmt: skip
        key.append({"review_id": rid, "exp": s["exp"], "run_id": s["run_id"], "label": s["failure_mode"],
                    "rule": s["failure_rule"]})  # fmt: skip
    _write_csv(rev / "packet.csv", packet)
    _write_csv(rev / "answers_template.csv", [{"review_id": p["review_id"], "label": "", "notes": ""} for p in packet])
    _write_csv(out / "review_key.csv", key)
    (rev / "categories.md").write_text(
        "# Failure categories for the blind review\n\nFor each row of `packet.csv`, look at the plot (and the run directory "
        "if needed) and write ONE category into `answers.csv` (copy `answers_template.csv`). Do not open `labels.csv`, "
        "`review_key.csv` or any `_analysis/` file before you finish.\n\n"
        + "".join(f"* `{k}`: {v}\n" for k, v in CATEGORY_HELP.items())
        + "\nPlots: hand-tip distance to the button, top view of the pelvis path, mean joint tracking error, button "
        "travel. Dotted lines mark phase changes (stand, walk, reach).\n")  # fmt: skip

    p1 = next(d for d in share if d["rules"] == "v1" and d["scope"] == "pooled_unique")
    p2 = next(d for d in share if d["rules"] == "v2" and d["scope"] == "pooled_unique")
    cats = Counter(r["failure_mode"] for r in uniq_rows if is_failure(r["failure_mode"]))
    _write_csv(out / "categories.csv", [{"category": k, "runs": v, "share_pct": round(100.0 * v / max(sum(cats.values()), 1), 1)}
                                        for k, v in cats.most_common()])  # fmt: skip
    by_arm = Counter((r["failure_mode"], str(r.get("arm"))) for r in uniq_rows if is_failure(r["failure_mode"]))
    _write_csv(out / "categories_by_arm.csv", [{"category": c, "arm": a, "runs": v} for (c, a), v in sorted(by_arm.items())])
    _report(out, args.exps, share, sens, spec, corr, corr_arm, other, repro, len(stored), cats)
    print(f"named share v1 -> v2 (pooled, unique runs): {p1['named_pct']} % -> {p2['named_pct']} %  ({p2['failures']} failures)")
    print(f"review packet: {len(packet)} failures, seed {args.seed} -> {_rel(rev, root)}/")
    return 0


def _report(out: Path, exps: list[str], share: list[dict], sens: list[dict], spec: dict, corr: list[dict],
            corr_arm: list[dict], other: list[dict], repro: int, n_stored: int, hist: Counter) -> None:  # fmt: skip
    L = ["# Failure modes over the M4 experiments", "",
         f"Experiments: {', '.join(exps)}. Rule tables: v1 (frozen, `configs/experiments/failure_modes_v1.yaml`) and v2 "
         "(`failure_modes.yaml`). Failures exclude successes and out-of-workspace refusals. Pooled rows count each run once "
         "(copied runs are dropped).", "",
         f"Check: v1 reproduces the labels stored in `runs.csv` for {repro}/{n_stored} runs.", "",
         "## Named share (target >= 95 %)", "", "| rules | scope | failures | named | named % | unclassified rules |",
         "|---|---|---|---|---|---|"]  # fmt: skip
    L += [f"| {d['rules']} | {d['scope']} | {d['failures']} | {d['named']} | {d['named_pct']} | "
          f"{', '.join(f'{k} ({v})' for k, v in d['unclassified_rules'].items()) or '-'} |" for d in share]  # fmt: skip
    L += ["", "## Failure categories (v2, pooled unique runs)", "", "| category | runs | share |", "|---|---|---|"]
    tot = sum(hist.values())
    L += [f"| {k} | {v} | {100.0 * v / tot:.1f} % |" for k, v in hist.most_common()]
    L += ["", "## Threshold sensitivity (v2, each threshold x0.75 and x1.25)", "",
          "| threshold | value | label changes | rule-id changes | transitions |", "|---|---|---|---|---|"]  # fmt: skip
    L += [f"| {s['threshold']} | {s['value']} | {s['label_changes']} | {s['rule_changes']} | "
          f"{', '.join(f'{k} ({v})' for k, v in s['transitions'].items()) or '-'} |" for s in sens]  # fmt: skip
    L += ["", "## 119's original executed-miss rule vs the dominant-term rule", "",
          f"Executed misses labelled by both: {spec['n']}; same label: {spec['agree']} ({spec['agreement_pct']} %).", "",
          "| dominant-term label | 119 rule labels |", "|---|---|"]  # fmt: skip
    L += [f"| {k} | {', '.join(f'{a} ({b})' for a, b in v.items())} |" for k, v in spec["confusion"].items()]
    L += ["", "## Success vs API-2 MPJPE-L (point-biserial r, 95 % bootstrap interval)", "",
          "| experiment | runs | successes / failures | r | interval | mean MPJPE-L success (mm) | failure (mm) |",
          "|---|---|---|---|---|---|---|"]  # fmt: skip
    f = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
    L += [f"| {c['exp']} | {c['n']} | {c['n_success']} / {c['n_failure']} | {f(c['r'])} | [{f(c['ci_lo'])}, {f(c['ci_hi'])}] | {c['mean_success']} | "
          f"{c['mean_failure']} |" for c in corr]  # fmt: skip
    L += ["", "Within one arm and DR setting (an arm with no success or no failure has no r):", "",
          "| experiment | arm | DR | runs | successes / failures | r | interval | mean success (mm) | failure (mm) |",
          "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    L += [f"| {c['exp']} | {c['arm']} | {c['dr']} | {c['n']} | {c['n_success']} / {c['n_failure']} | {f(c['r'])} | [{f(c['ci_lo'])}, {f(c['ci_hi'])}] | "
          f"{c['mean_success']} | {c['mean_failure']} |" for c in corr_arm if c["n"]]  # fmt: skip
    L += ["", f"## Unclassified (v2): {len(other)} runs (`unclassified.csv`)", ""]
    (out / "report.md").write_text("\n".join(L) + "\n")


def score(args: argparse.Namespace) -> int:
    out = _abs(repo_root(), args.out)
    with (out / "review_key.csv").open(newline="") as fh:
        key = list(csv.DictReader(fh))
    with Path(args.answers).open(newline="") as fh:
        answers = list(csv.DictReader(fh))
    res = score_review(key, answers)
    (out / "review_score.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"agreement {res['agree']}/{res['n']} = {res['agreement_pct']} %  (missing {len(res['missing'])})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--exps", nargs="+", default=DEFAULT_EXPS)
    b.add_argument("--out", default="runs/failure_analysis")
    b.add_argument("--runs", default="runs", help="directory holding the experiment dirs")
    b.add_argument("--review-n", type=int, default=24)
    b.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--answers", required=True)
    s.add_argument("--out", default="runs/failure_analysis")
    args = ap.parse_args(argv)
    return build(args) if args.cmd == "build" else score(args)


if __name__ == "__main__":
    raise SystemExit(main())
