"""Result aggregation (issue 098): run directories -> tidy rows -> per-condition summaries with uncertainty.

Pipeline: :func:`load_experiment` (one row per run dir, never dropping incomplete runs) -> :func:`summarize_rows`
(n, successes, Wilson CI; per metric median/IQR/mean + bootstrap CIs) -> :func:`paired_table` (same ``(cell,
generation_seed)`` under two arms) -> :func:`write_outputs` (``summary.csv``, ``summary.md``, ``paired.csv``,
``failures.csv``; deterministic bytes: sorted rows, fixed bootstrap seed, no timestamps).

A run directory (``RunContext`` layout) contributes ``manifest.json``, ``result.json`` and ``metrics.json``. Row fields are
taken from the first place they appear: top level of ``metrics.json`` / ``result.json`` / ``manifest.json``, then
``manifest["config"]``, ``manifest["extra"]``; seeds from ``manifest["seeds"]`` (``generation``, ``sim``). Needed names:
``arm, condition, cell, z, y, depth, generation_seed, sim_seed, success, error_code`` (any may be absent -> None).
A run missing one of the three files has ``status == "incomplete"``.

CLI: ``python -m agentic_humanoids.eval.aggregate <exp_dir> [--metrics a,b] [--by arm,condition]``.

Example:
    >>> rows = [{"arm": "A", "cell": i, "generation_seed": 0, "success": i < 8, "status": "ok", "mpjpe_l_mm": 20.0 + i} for i in range(10)]
    >>> s = summarize_rows(rows, ["arm"], ["mpjpe_l_mm"])[0]
    >>> s["n"], s["successes"], round(s["success_lo"], 3), round(s["mpjpe_l_mm_median"], 1)
    (10, 8, 0.49, 24.5)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Sequence
from pathlib import Path

from .config import StatsCfg, load_eval_config
from .stats import paired_compare, paired_proportion_diff, summarize, wilson_interval

__all__ = [
    "row_from_parts",
    "load_run_dir",
    "load_experiment",
    "summarize_rows",
    "paired_table",
    "failure_histogram",
    "write_outputs",
    "main",
]

_IDENT = (
    "arm",
    "condition",
    "cell",
    "z",
    "y",
    "depth",
    "generation_seed",
    "sim_seed",
    "success",
    "error_code",
    # sweep runner (094) fields: DR condition, factors, unit ids, provenance
    "dr",
    "sigma_cm",
    "noise_axis",
    "candidate_index",
    "joint_noise",
    "sample_id",
    "hand",
    "unit",
    "profile",
    "backend",
    "excluded",
    "synthetic",
    "ee_err_ref",
    # API-2 run fields (strings) added by the execute_skill backend: error reason, what ran, clip label (failure modes, 119)
    "error_reason",
    "api2_condition",
    "motion_source_api2",
    "online_correction",
    # motion provenance (fresh-generation arms replay a stored API-1 candidate set) and telemetry-metric provenance
    "motion_source_eval",
    "cand_set_sha16",
    "cand_set_skill",
    "tel_telemetry_layout",
    "tel_source",
    "tel_enrich_error",
    "config_hash",
)


def _lookup(name: str, *dicts: dict | None):
    for d in dicts:
        if d and name in d and not isinstance(d[name], (dict, list)):
            return d[name]
    return None


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "_"))
        elif isinstance(v, bool):
            out[key] = v
        elif isinstance(v, (int, float)):
            out[key] = float(v)
    return out


def row_from_parts(
    exp: str, run_id: str, manifest: dict | None, result: dict | None, metrics: dict | None
) -> dict:
    """Build one tidy row from the (possibly missing) three JSON documents of a run.

    Example:
        >>> r = row_from_parts("e", "r1", {"seeds": {"generation": 3, "sim": 4}, "config": {"arm": "A"}}, {"status": "SUCCEEDED"}, {"success": True, "mpjpe_l_mm": 21.0})
        >>> r["status"], r["arm"], r["generation_seed"], r["success"], r["mpjpe_l_mm"]
        ('ok', 'A', 3, True, 21.0)
    """
    cfg = (manifest or {}).get("config") or {}
    extra = (manifest or {}).get("extra") or {}
    seeds = (manifest or {}).get("seeds") or {}
    row: dict = {"exp": exp, "run_id": run_id}
    for k in _IDENT:
        row[k] = _lookup(k, metrics, result, manifest, cfg, extra)
    if row["generation_seed"] is None:
        row["generation_seed"] = seeds.get("generation")
    if row["sim_seed"] is None:
        row["sim_seed"] = seeds.get("sim")
    row["process_seed"] = seeds.get("process")
    if row["error_code"] is None and result and isinstance(result.get("error"), dict):
        row["error_code"] = result["error"].get("code")
    complete = manifest is not None and result is not None and metrics is not None
    row["status"] = "ok" if complete else "incomplete"
    row["run_status"] = (manifest or {}).get("status")
    if row["success"] is None and result and "status" in result:
        row["success"] = result["status"] == "SUCCEEDED"
    row["success"] = None if row["success"] is None else bool(row["success"])
    if metrics:
        for k, v in _flatten(metrics).items():
            if k not in row:
                row[k] = v
    return row


def _read(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def load_run_dir(run_dir: str | Path, exp: str | None = None) -> dict:
    """Read ``manifest.json``, ``result.json``, ``metrics.json`` of one run directory into a row.

    Example:
        >>> load_run_dir("/nonexistent/run_x")["status"]
        'incomplete'
    """
    p = Path(run_dir)
    return row_from_parts(
        exp or p.parent.name,
        p.name,
        _read(p / "manifest.json"),
        _read(p / "result.json"),
        _read(p / "metrics.json"),
    )


def load_experiment(exp_dir: str | Path) -> list[dict]:
    """One row per immediate sub-directory of ``exp_dir`` (sorted by name). Nothing is dropped: incomplete runs stay as rows.

    Directories starting with ``_`` or ``.`` (the sweep's ``_jobs/``, ``_analysis/``) are not runs and are skipped.

    Example:
        >>> load_experiment("/nonexistent_exp")
        []
    """
    p = Path(exp_dir)
    if not p.is_dir():
        return []
    return [load_run_dir(d, p.name) for d in sorted(x for x in p.iterdir() if x.is_dir() and not x.name.startswith(("_", ".")))]


def _num(v) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def summarize_rows(
    rows: Sequence[dict],
    groupby: Sequence[str],
    metrics: Sequence[str],
    cfg: StatsCfg | None = None,
) -> list[dict]:
    """Per group: ``n`` (all rows, incomplete included), ``n_incomplete``, ``successes`` / ``success_rate`` with Wilson 95 % CI
    (``success_lo``/``success_hi``; only runs with a boolean success count toward the rate's n, reported as ``n_scored``),
    and for each metric ``n/median/q25/q75/mean/p90/max`` plus bootstrap CIs (``*_median_lo/hi``, ``*_mean_lo/hi``).

    Example:
        >>> rows = [{"arm": "A", "success": True, "status": "ok"}] * 3 + [{"arm": "A", "success": None, "status": "incomplete"}]
        >>> s = summarize_rows(rows, ["arm"], [])[0]; s["n"], s["n_scored"], s["n_incomplete"], s["success_rate"]
        (4, 3, 1, 1.0)
    """
    cfg = cfg or load_eval_config().stats
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(tuple(r.get(k) for k in groupby), []).append(r)
    out = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        g = groups[key]
        scored = [r for r in g if isinstance(r.get("success"), bool)]
        k_ok = sum(1 for r in scored if r["success"])
        lo, hi = wilson_interval(k_ok, len(scored), cfg.confidence)
        rec = dict(zip(groupby, key, strict=True))
        rec.update(
            n=len(g), n_incomplete=sum(1 for r in g if r.get("status") != "ok"), n_scored=len(scored), successes=k_ok,
            success_rate=(k_ok / len(scored)) if scored else float("nan"), success_lo=lo, success_hi=hi,
            claim_ok=len(scored) >= cfg.min_n_task_claim,
        )  # fmt: skip
        for m in metrics:
            s = summarize(
                [_num(r.get(m)) if _num(r.get(m)) is not None else float("nan") for r in g], cfg
            )
            for stat in ("n", "median", "q25", "q75", "mean", "p90", "max"):
                rec[f"{m}_{stat}"] = s[stat]
            rec[f"{m}_median_lo"], rec[f"{m}_median_hi"] = s["median_ci"]
            rec[f"{m}_mean_lo"], rec[f"{m}_mean_hi"] = s["mean_ci"]
        out.append(rec)
    return out


def paired_table(
    rows: Sequence[dict], arm_a: str, arm_b: str, metrics: Sequence[str], cfg: StatsCfg | None = None,
    arm_key: str = "arm", pair_keys: Sequence[str] = ("cell", "generation_seed"),
) -> list[dict]:  # fmt: skip
    """Paired comparison of arm ``arm_b`` against ``arm_a`` on identical ``(cell, generation_seed)`` pairs.

    One record per metric plus one for ``success`` (paired difference of proportions). Each reports ``n_pairs``,
    ``unpaired_a`` and ``unpaired_b`` (runs of that arm without a partner) so nothing is silently dropped, and ``low_n``.

    Example:
        >>> rows = [{"arm": a, "cell": c, "generation_seed": 0, "m": v + (3 if a == "B" else 0), "success": (a == "B") or c < 2}
        ...         for a in "AB" for c, v in zip(range(6), [10, 11, 12, 13, 14, 15])]
        >>> t = paired_table(rows, "A", "B", ["m"]); t[0]["n_pairs"], t[0]["mean_diff"], t[0]["unpaired_a"], t[1]["diff"]
        (6, 3.0, 0, 0.6666666666666666)
    """
    cfg = cfg or load_eval_config().stats

    def pick(arm):
        return {tuple(r.get(k) for k in pair_keys): r for r in rows if r.get(arm_key) == arm}

    a, b = pick(arm_a), pick(arm_b)
    shared = sorted(set(a) & set(b), key=lambda k: tuple(str(x) for x in k))
    base = {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n_pairs": len(shared),
        "unpaired_a": len(set(a) - set(b)),
        "unpaired_b": len(set(b) - set(a)),
    }
    out = []
    for m in metrics:
        va = [_num(a[k].get(m)) if _num(a[k].get(m)) is not None else float("nan") for k in shared]
        vb = [_num(b[k].get(m)) if _num(b[k].get(m)) is not None else float("nan") for k in shared]
        r = paired_compare(va, vb, cfg)
        out.append(
            {
                **base,
                "metric": m,
                **{k: v for k, v in r.items() if k != "n_pairs"},
                "n_pairs": r["n_pairs"],
            }
        )
    ok = [
        k
        for k in shared
        if isinstance(a[k].get("success"), bool) and isinstance(b[k].get("success"), bool)
    ]
    if ok:
        r = paired_proportion_diff(
            [a[k]["success"] for k in ok], [b[k]["success"] for k in ok], cfg
        )
        out.append({**base, "metric": "success", **r, "n_pairs": r["n_pairs"]})
    return out


def failure_histogram(rows: Sequence[dict], groupby: Sequence[str] = ("arm",)) -> list[dict]:
    """Counts of ``error_code`` per group (``None`` code = no error); sorted.

    Example:
        >>> failure_histogram([{"arm": "A", "error_code": "ROBOT_FELL"}, {"arm": "A", "error_code": None}])
        [{'arm': 'A', 'error_code': 'NONE', 'count': 1}, {'arm': 'A', 'error_code': 'ROBOT_FELL', 'count': 1}]
    """
    c: dict[tuple, int] = {}
    for r in rows:
        k = tuple(r.get(g) for g in groupby) + (r.get("error_code") or "NONE",)
        c[k] = c.get(k, 0) + 1
    return [
        dict(zip(list(groupby) + ["error_code"], k, strict=True), count=n)
        for k, n in sorted(c.items(), key=lambda kv: tuple(str(x) for x in kv[0]))
    ]


def _write_csv(path: Path, recs: Sequence[dict]) -> None:
    cols = sorted({k for r in recs for k in r})
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        for r in recs:
            w.writerow([_fmt(r.get(c)) for c in cols])


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return "nan" if math.isnan(v) else repr(round(v, 9))
    if isinstance(v, (tuple, list)):
        return ";".join(_fmt(x) for x in v)
    return str(v)


def write_outputs(
    exp_dir: str | Path, rows: Sequence[dict], metrics: Sequence[str], groupby: Sequence[str] = ("arm", "condition"),
    pair_arms: tuple[str, str] | None = None, cfg: StatsCfg | None = None,
) -> dict[str, Path]:  # fmt: skip
    """Write ``summary.csv``, ``summary.md``, ``paired.csv`` (if ``pair_arms``) and ``failures.csv`` into ``exp_dir``; second call = identical bytes.

    Example:
        >>> import tempfile; d = tempfile.mkdtemp(); sorted(p.name for p in write_outputs(d, [{"arm": "A", "success": True, "status": "ok"}], []).values())
        ['failures.csv', 'summary.csv', 'summary.md']
    """
    from .report import summary_md

    d = Path(exp_dir)
    d.mkdir(parents=True, exist_ok=True)
    summ = summarize_rows(rows, groupby, metrics, cfg)
    paths = {
        "summary.csv": d / "summary.csv",
        "summary.md": d / "summary.md",
        "failures.csv": d / "failures.csv",
    }
    _write_csv(paths["summary.csv"], summ)
    _write_csv(paths["failures.csv"], failure_histogram(rows, groupby))
    pairs = paired_table(rows, pair_arms[0], pair_arms[1], metrics, cfg) if pair_arms else []
    if pair_arms:
        paths["paired.csv"] = d / "paired.csv"
        _write_csv(paths["paired.csv"], pairs)
    paths["summary.md"].write_text(summary_md(summ, groupby, metrics, pairs, n_rows=len(rows)))
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry: aggregate ``<exp_dir>`` and print the output paths.

    Example:
        >>> main(["/nonexistent_exp"])   # doctest: +SKIP
        0
    """
    ap = argparse.ArgumentParser(
        description="Aggregate run dirs into summary.{csv,md}, paired.csv, failures.csv"
    )
    ap.add_argument("exp_dir")
    ap.add_argument(
        "--metrics", default="mpjpe_l_mm,ee_err_world_at_contact_mm,ee_err_pelvis_at_contact_mm"
    )
    ap.add_argument("--by", default="arm,condition")
    ap.add_argument(
        "--pair", default=None, help="armA,armB for a paired comparison on (cell, generation_seed)"
    )
    a = ap.parse_args(argv)
    rows = load_experiment(a.exp_dir)
    pair = tuple(a.pair.split(",")) if a.pair else None
    paths = write_outputs(a.exp_dir, rows, a.metrics.split(","), a.by.split(","), pair)  # type: ignore[arg-type]
    print(f"{len(rows)} runs ->", ", ".join(str(p) for p in paths.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
