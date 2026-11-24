#!/usr/bin/env python
"""E6 / R153 retarget-study records re-summarised on the subsets the protocol needs (CPU, read-only on the records).

The tracking-stream studies (``runs/retarget_studies/runs/<dr>/<arm>/<sid>[__<noise>].json``, one JSON per tracking run)
used 31 samples of mixed tasks. This script reports, with the protocol's statistics (median + percentile bootstrap,
paired median differences, Wilcoxon p; ``protocol_v1.yaml`` ``statistics``):

* ``all``: the 31 used samples (reproduces the study's own summary, a check that the method is the same);
* ``e6_prereg``: E6's pre-registered composition, 10 DreamControl BUTTON samples (``configs/experiments/E6.yaml``
  ``sample_ids.full``): T0 (= R27, g1 encoder) vs T2 / T2nt (SMPL encoder), with issue 148's rule (>= 80 % complete AND
  mpjpe_l ratio <= 2);
* ``hand_contact``: samples whose reference has a HAND contact (Kick and Sit clips removed: their "contact frame" is a foot /
  seat contact, so a hand error there is not a contact error), R29 vs R27 and the joint-noise levels.

Usage:
    .envs/sonic/bin/python scripts/eval/retarget_study_subsets.py [--records runs/retarget_studies] [--out runs/retarget_studies_eval/subsets.json]

Sample output (first lines):
    | dr | set | comparison | metric | n pairs | median diff (b - a) | 95% CI | Wilcoxon p |
    | on | all | R27 -> R29 | ee_err_pelvis_at_contact_mm | 31 | 1.9 | [-1.3, 6.3] | 0.43 |
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

EXCLUDED = ("s013", "s027")
NOISE = ("unused6_0.01", "unused6_0.03", "unused6_0.10", "waist_0.01", "waist_0.03", "waist_0.10")
METRICS = ("mpjpe_l_mm", "ee_err_pelvis_at_contact_mm")


def sets(manifest: dict, e6_ids: list[str]) -> dict[str, list[str]]:
    """Sample-id sets from the study manifest: ``all`` (used), ``e6_prereg``, ``hand_contact`` (+ ``dc_hand``: its DC clips),
    ``noise20`` (the first 20 used, the joint-noise sample) and ``noise20_hand``.

    Example:
        >>> m = {"samples": [{"sample_id": "s000", "source": "dc14:Pick:10"}, {"sample_id": "s001", "source": "dc14:Kick:0"}]}
        >>> sets(m, ["s000"])["hand_contact"]
        ['s000']
    """
    used = [s["sample_id"] for s in manifest["samples"] if s["sample_id"] not in EXCLUDED]
    src = {s["sample_id"]: s["source"] for s in manifest["samples"]}
    hand = [i for i in used if not any(t in src[i] for t in (":Kick:", ":Sit:"))]
    n20 = used[:20]
    return {"all": used, "e6_prereg": list(e6_ids), "hand_contact": hand, "dc_hand": [i for i in hand if src[i].startswith("dc14:")],
            "noise20": n20, "noise20_hand": [i for i in n20 if i in hand]}  # fmt: skip


def load(records: Path, dr: str, arm: str, sid: str, noise: str = "none") -> dict | None:
    """One tracking record, or None.

    Example:
        >>> load(Path("/nonexistent"), "on", "R27", "s000") is None
        True
    """
    f = records / "runs" / dr / arm / (f"{sid}.json" if noise == "none" else f"{sid}__{noise}.json")
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        return None


def _v(r: dict | None, k: str) -> float:
    x = None if r is None else r.get(k)
    return float("nan") if x is None else float(x)


def summarize(records: Path, ss: dict[str, list[str]], cfg) -> dict:
    """Per DR: E6 rows on ``e6_prereg`` / ``all``, R153 rows on ``hand_contact`` / ``all``, noise rows on ``noise20_hand``.

    Example:
        >>> from agentic_humanoids.eval.config import StatsCfg
        >>> r = summarize(Path("/nonexistent"), {"all": [], "e6_prereg": [], "hand_contact": [], "dc_hand": [], "noise20_hand": []},
        ...               StatsCfg(bootstrap_resamples=100))
        >>> {p["n_pairs"] for p in r["paired"]}, r["arms"]                  # no records: every comparison has 0 pairs
        ({0}, [])
    """
    from agentic_humanoids.eval.stats import paired_compare, summarize as summ

    out: dict = {"arms": [], "paired": [], "rule_148": []}
    for dr in ("on", "off"):
        for set_name in ("all", "e6_prereg", "hand_contact", "dc_hand"):
            ids = ss[set_name]
            for arm in ("R27", "R29", "T2", "T2nt"):
                rs = [load(records, dr, arm, i) for i in ids]
                if not any(rs):
                    continue
                row = {"dr": dr, "set": set_name, "arm": arm, "n": sum(1 for r in rs if r), "terminated": sum(1 for r in rs if r and r.get("terminated"))}
                for m in METRICS:
                    s = summ([_v(r, m) for r in rs], cfg)
                    row |= {f"{m}_median": s["median"], f"{m}_ci": list(s["median_ci"]), f"{m}_n": s["n"]}
                out["arms"].append(row)
            pairs = [("R27", "R29")] if set_name != "e6_prereg" else [("R27", "T2"), ("R27", "T2nt")]
            if set_name == "all":
                pairs += [("R27", "T2"), ("R27", "T2nt")]
            for a, b in pairs:
                ra, rb = [load(records, dr, a, i) for i in ids], [load(records, dr, b, i) for i in ids]
                for m in METRICS:
                    p = paired_compare([_v(r, m) for r in ra], [_v(r, m) for r in rb], cfg)
                    out["paired"].append({"dr": dr, "set": set_name, "a": a, "b": b, "noise": "none", "metric": m, "n_pairs": p["n_pairs"],
                                          "median_diff": p["median_diff"], "median_ci": list(p["median_ci"]), "wilcoxon_p": p["wilcoxon_p"]})  # fmt: skip
        for arm in ("R27", "R29"):
            ids = ss["noise20_hand"]
            base = [load(records, dr, arm, i) for i in ids]
            for lvl in NOISE:
                nz = [load(records, dr, arm, i, lvl) for i in ids]
                p = paired_compare([_v(r, "ee_err_pelvis_at_contact_mm") for r in base], [_v(r, "ee_err_pelvis_at_contact_mm") for r in nz], cfg)
                out["paired"].append({"dr": dr, "set": "noise20_hand", "a": arm, "b": arm, "noise": lvl, "metric": "ee_err_pelvis_at_contact_mm",
                                      "n_pairs": p["n_pairs"], "median_diff": p["median_diff"], "median_ci": list(p["median_ci"]),
                                      "wilcoxon_p": p["wilcoxon_p"]})  # fmt: skip
        for set_name in ("all", "e6_prereg"):
            ids = ss[set_name]
            t0 = [load(records, dr, "R27", i) for i in ids]
            for arm in ("T2", "T2nt"):
                tx = [load(records, dr, arm, i) for i in ids]
                if not any(tx):
                    continue
                import numpy as np

                done = sum(1 for r in tx if r and not r.get("terminated")) / max(1, sum(1 for r in tx if r))
                ratio = float(np.nanmedian([_v(r, "mpjpe_l_mm") for r in tx]) / np.nanmedian([_v(r, "mpjpe_l_mm") for r in t0]))
                out["rule_148"].append({"dr": dr, "set": set_name, "arm": arm, "complete_frac": done, "mpjpe_l_ratio": ratio,
                                        "works": bool(done >= 0.8 and ratio <= 2.0)})  # fmt: skip
    return out


def _f(x, nd=1):
    return "-" if x is None or x != x else f"{x:.{nd}f}"


def to_md(res: dict) -> str:
    """Markdown tables of :func:`summarize` output.

    Example:
        >>> to_md({"arms": [], "paired": [], "rule_148": []}).splitlines()[0]
        '| dr | set | comparison | metric | n pairs | median diff (b - a) | 95% CI | Wilcoxon p |'
    """
    L = ["| dr | set | comparison | metric | n pairs | median diff (b - a) | 95% CI | Wilcoxon p |", "|---|---|---|---|---|---|---|---|"]
    for p in res["paired"]:
        cmp_ = f"{p['a']} -> {p['b']}" + ("" if p["noise"] == "none" else f" + {p['noise']}")
        L.append(f"| {p['dr']} | {p['set']} | {cmp_} | {p['metric']} | {p['n_pairs']} | {_f(p['median_diff'])} | "
                 f"[{_f(p['median_ci'][0])}, {_f(p['median_ci'][1])}] | {_f(p['wilcoxon_p'], 2) if p['wilcoxon_p'] is not None else '-'} |")  # fmt: skip
    L += ["", "| dr | set | arm | n | SONIC terminations | mpjpe_l median [CI] | hand pelvis-rel. median [CI] |", "|---|---|---|---|---|---|---|"]
    for a in res["arms"]:
        L.append(f"| {a['dr']} | {a['set']} | {a['arm']} | {a['n']} | {a['terminated']} | {_f(a['mpjpe_l_mm_median'])} "
                 f"[{_f(a['mpjpe_l_mm_ci'][0])}, {_f(a['mpjpe_l_mm_ci'][1])}] | {_f(a['ee_err_pelvis_at_contact_mm_median'])} "
                 f"[{_f(a['ee_err_pelvis_at_contact_mm_ci'][0])}, {_f(a['ee_err_pelvis_at_contact_mm_ci'][1])}] |")  # fmt: skip
    L += ["", "| dr | set | arm | complete | mpjpe_l ratio vs T0 | 148 rule works |", "|---|---|---|---|---|---|"]
    L += [f"| {r['dr']} | {r['set']} | {r['arm']} | {r['complete_frac']:.2f} | {r['mpjpe_l_ratio']:.2f} | {r['works']} |" for r in res["rule_148"]]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    """CLI (see module doc).

    Example:
        >>> main(["--records", "/nonexistent"])                                     # doctest: +SKIP
        1
    """
    from agentic_humanoids.eval.protocol import load_experiment_cfg, load_protocol

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--records", default="runs/retarget_studies")
    ap.add_argument("--out", default="runs/retarget_studies_eval/subsets.json")
    a = ap.parse_args(argv)
    rec = ROOT / a.records if not Path(a.records).is_absolute() else Path(a.records)
    try:
        manifest = json.loads((rec / "inputs" / "manifest.json").read_text())
    except (OSError, ValueError):
        print(f"no study manifest under {rec}/inputs")
        return 1
    ss = sets(manifest, load_experiment_cfg("E6").sample_ids["full"])
    res = summarize(rec, ss, load_protocol().statistics.stats_cfg()) | {"sets": ss}
    out = ROOT / a.out if not Path(a.out).is_absolute() else Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(to_md(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
