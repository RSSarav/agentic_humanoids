#!/usr/bin/env python3
"""Compact markdown tables of one analysed sweep (``<exp_dir>/_analysis``) for the M4 results notes.

Prints, per DR condition (headline first): success per arm (+ factor level) under both success definitions with Wilson 95%
CIs, the median world EE error at contact with its bootstrap CI and API-2's error split (plan / tracking / drift medians),
the paired comparisons of the success column and the primary metric, the per-hand split and the failure-mode table.
Reads only the CSV/JSON files the analysis wrote (no simulation).

Run:
    .envs/sonic/bin/python scripts/eval/m4_tables.py runs/E1_m4 > /tmp/e1_tables.md
Example output (first lines):
    ## DR on (headline)
    | arm | n | success (contact-verified) k/n | Wilson 95% | detector k/n | Wilson 95% | median EE (mm) | 95% CI | ...
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def _csv(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def _f(v, nd=1) -> str:
    if v in (None, "", "nan"):
        return "-"
    try:
        x = float(v)
    except ValueError:
        return str(v)
    return f"{x:.{nd}f}"


def _ci(lo, hi, nd=2) -> str:
    return f"[{_f(lo, nd)}, {_f(hi, nd)}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("exp_dir")
    ap.add_argument("--pairs", default="", help="comma list a:b of pairs to print (default: all)")
    a = ap.parse_args()
    ad = Path(a.exp_dir) / "_analysis"
    an = json.loads((ad / "analysis.json").read_text())
    ver = json.loads((ad / "verdict.json").read_text())
    sdef = _csv(ad / "success_definitions.csv")
    fm = _csv(ad / "failure_modes.csv")
    print(f"# {an['exp']} ({a.exp_dir}): runs {an['counts']}; crash rate {an['crash_rate']:.3f}")
    print(f"\nVerdict ({ver.get('hypothesis')}, DR {ver.get('dr')}, success column {ver.get('success_column', 'detector')}): "
          f"**{ver.get('verdict')}** - {ver.get('reason')}")
    vd = ver.get("verdict_crosscheck") or ver.get("verdict_detector")
    if vd:
        col = ver.get("crosscheck_column", "success_detector")
        print(f"Cross-check verdict on {col}: **{vd.get('verdict')}** - {vd.get('reason')}")
    keys = [k for k in ("n_min", "n_pairs", "median_diff", "median_ci", "diff", "ci", "success_base", "success_treat", "spearman") if k in ver]
    for k in keys:
        print(f"- {k}: {ver[k]}")
    want = {tuple(x.split(":")) for x in a.pairs.split(",") if x}
    for dr in ("on", "off"):
        summ = _csv(ad / f"dr_{dr}" / "summary.csv")
        if not summ:
            continue
        print(f"\n## DR {dr}{' (headline)' if dr == ver.get('dr') else ''}\n")
        fac = [k for k in ("sigma_cm", "noise_axis", "candidate_index") if any(s.get(k) not in (None, "") for s in summ)]
        sd = {(r["arm"], *[r.get(k, "") for k in fac]): r for r in sdef if r["dr"] == dr}
        print("| arm | " + " | ".join(fac) + (" | " if fac else "") + "n | contact-verified k/n | Wilson 95% | detector k/n | Wilson 95% | "
              "median EE world (mm) | 95% CI | plan err | tracking err | drift |")
        print("|" + "---|" * (11 + len(fac)))
        for s in summ:
            key = (s["arm"], *[s.get(k, "") for k in fac])
            d = sd.get(key, {})
            print(f"| {s['arm']} | " + " | ".join(str(s.get(k)) for k in fac) + (" | " if fac else "")
                  + f"{s['n']} | {s['successes']}/{s['n_scored']} | {_ci(s['success_lo'], s['success_hi'])} | "
                  f"{d.get('detector', '-')}/{d.get('n', '-')} | {_ci(d.get('detector_lo'), d.get('detector_hi'))} | "
                  f"{_f(s.get('ee_err_world_at_contact_mm_median'))} (n {s.get('ee_err_world_at_contact_mm_n', '-')}) | "
                  f"{_ci(s.get('ee_err_world_at_contact_mm_median_lo'), s.get('ee_err_world_at_contact_mm_median_hi'), 1)} | "
                  f"{_f(s.get('predicted_error_mm_median'))} | {_f(s.get('tracking_err_mm_median'))} | {_f(s.get('drift_mm_median'))} |")
        pairs = _csv(ad / f"dr_{dr}" / "paired.csv")
        rows = [p for p in pairs if p["metric"] in ("success", "ee_err_world_at_contact_mm")
                and (not want or (p["arm_a"], p["arm_b"]) in want)]
        if rows:
            print("\n| " + " | ".join(fac) + (" | " if fac else "") + "a -> b | metric | pairs | median diff (b-a) | 95% CI | mean diff | 95% CI |")
            print("|" + "---|" * (7 + len(fac)))
            for p in rows:
                print("| " + " | ".join(str(p.get(k)) for k in fac) + (" | " if fac else "")
                      + f"{p['arm_a']} -> {p['arm_b']} | {p['metric']} | {p['n_pairs']} | {_f(p.get('median_diff'))} | "
                      f"{p.get('median_ci') or '-'} | {_f(p.get('mean_diff') or p.get('diff'), 3)} | {p.get('mean_ci') or p.get('ci') or '-'} |")
        hand = _csv(ad / f"dr_{dr}" / "summary_by_hand.csv")
        if hand:
            print("\nPer 037 hand of the cell (API-2 presses every cell with the right hand): "
                  + "; ".join(f"{h['arm']}{'/' + h['sigma_cm'] if h.get('sigma_cm') else ''} {h['hand']} {h['successes']}/{h['n_scored']}"
                              for h in hand))
        frs = [r for r in fm if r["dr"] == dr]
        if frs:
            cats = [c for c in ("success", "unverified_press", "infrastructure", "out_of_workspace", "fall", "timeout", "approach",
                                "generation", "ik", "drift", "tracking", "contact", "other") if any(int(r.get(c) or 0) for r in frs)]
            print("\n| arm | " + " | ".join(fac) + (" | " if fac else "") + "n | " + " | ".join(cats) + " |")
            print("|" + "---|" * (2 + len(fac) + len(cats)))
            for r in frs:
                print(f"| {r['arm']} | " + " | ".join(str(r.get(k)) for k in fac) + (" | " if fac else "") + f"{r['n']} | "
                      + " | ".join(str(r.get(c) or 0) for c in cats) + " |")


if __name__ == "__main__":
    main()
