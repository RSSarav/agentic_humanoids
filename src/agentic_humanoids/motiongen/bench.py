"""Generation benchmark helpers (issue 049): target grid, one CSV row per (cell, seed), summary statistics.

The benchmark calls the API-1 library (:func:`agentic_humanoids.motiongen.api.generate_motion`) warm and in-process
(``scripts/motiongen/bench_generation.py``). Kinematic only: no physics, no task success (that is M4).

Rows carry per-stage latency, the feasible fraction of K, the contact-point error of the selected candidate before and
after the arm-IK post-pass (130), the best-of-K and single-candidate (index 0) errors before IK, joint-limit and
velocity margins of the selected motion, and the contact frame / position (for seed-to-seed variability).
Out-of-workspace cells (037) are listed separately and never count as failures.

Pure python + numpy; any env (the CLI that generates runs in trajgen).

Example:
    >>> cells = build_cells(load_bench_config())
    >>> len(cells), cells[0].cell_id, cells[0].skill_id
    (44, 'main_x0.30_y-0.40_z0.90', 'press_button_stand')
    >>> rows = [{"cell_id": "a", "group": "main", "seed": 0, "state": "SUCCEEDED", "error_code": "", "k": 8,
    ...          "n_valid": 6, "source": "live", "sample_s": 10.0, "retarget_s": 2.0, "refine_s": 3.0, "ik_s": 0.1,
    ...          "total_s": 15.5, "err_pre_ik_sel_m": 0.06, "err_post_ik_sel_m": 0.001, "err_pre_ik_best_m": 0.03,
    ...          "err_pre_ik_cand0_m": 0.09, "contact_frame": 40, "cx": 0.3, "cy": -0.2, "cz": 1.0}]
    >>> s = summarize(rows); s["n_requests"], s["latency"]["total_s"]["median"], s["success_rate_2cm"]
    (1, 15.5, 1.0)
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .config import repo_root

__all__ = ["BenchCell", "load_bench_config", "build_cells", "result_row", "summarize", "summary_markdown", "ROW_FIELDS",
           "LATENCY_KEYS", "effective_respacing", "read_rows", "rebuild_row"]

ROW_FIELDS = [
    "cell_id", "group", "skill_id", "x", "y", "z", "arm", "seed", "k", "reachable", "reach_reason", "reach_margin_m",
    "state", "error_code", "error_reason", "source", "selected_index", "n_valid", "feasible_rate",
    "err_pre_ik_sel_m", "err_post_ik_sel_m", "err_pre_ik_best_m", "err_pre_ik_median_m", "err_pre_ik_cand0_m",
    "ik_delta_sel_m", "contact_frame", "cx", "cy", "cz", "n_frames",
    "max_speed_frac_sel", "max_accel_sel", "min_limit_margin_rad_sel", "validation_passed_sel",
    "sample_s", "retarget_s", "refine_s", "import_s", "ik_s", "validate_s", "rank_ms", "save_s", "total_s", "wall_s",
    "respacing", "reject_reasons", "motion_path", "request_id",
]  # fmt: skip


#: per-stage latency columns summarised over live requests
LATENCY_KEYS = ("sample_s", "retarget_s", "refine_s", "import_s", "ik_s", "validate_s", "rank_ms", "total_s")


@dataclass
class BenchCell:
    """One benchmark target (robot_base).

    Example:
        >>> BenchCell("main_x0.30_y0.00_z1.10", "main", "press_button_stand", (0.3, 0.0, 1.1)).target[2]
        1.1
    """

    cell_id: str
    group: str
    skill_id: str
    target: tuple[float, float, float]


def load_bench_config(path: str | Path | None = None) -> dict[str, Any]:
    """``configs/motiongen/bench.yaml`` (or ``path``).

    Example:
        >>> load_bench_config()["k"]
        8
    """
    p = Path(path) if path else repo_root() / "configs" / "motiongen" / "bench.yaml"
    return yaml.safe_load(open(p))


def build_cells(cfg: dict[str, Any], groups: list[str] | None = None) -> list[BenchCell]:
    """All cells of the selected groups (default all), y <= 0 cells before their mirror images.

    Example:
        >>> [c.cell_id for c in build_cells(load_bench_config(), ["depth"])]
        ['depth_x0.25_y0.00_z1.10', 'depth_x0.35_y0.00_z1.10', 'depth_x0.40_y0.00_z1.10']
    """
    cells: list[BenchCell] = []
    for name, g in cfg["groups"].items():
        if groups and name not in groups:
            continue
        for x in g["x"]:
            for y in sorted(g["y"]):
                for z in g["z"]:
                    cid = f"{name}_x{x:.2f}_y{y:+.2f}_z{z:.2f}".replace("+0.00", "0.00")
                    cells.append(BenchCell(cid, name, g["skill_id"], (float(x), float(y), float(z))))
    return cells


def _motion_margins(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    from agentic_humanoids.adapter.validate import limits_table, velocity_limits
    from agentic_humanoids.schemas import load_npz

    p = Path(path)
    m = load_npz(p if p.is_absolute() else repo_root() / p)
    q = m.q.astype(np.float64)
    lo, hi = limits_table()
    v = np.abs(np.diff(q, axis=0)) * m.fps
    a = np.abs(np.diff(q, n=2, axis=0)) * m.fps**2
    return {"max_speed_frac_sel": float((v / velocity_limits()[None]).max()), "max_accel_sel": float(a.max()),
            "min_limit_margin_rad_sel": float(np.minimum(q - lo[None], hi[None] - q).min()), "n_frames": m.num_frames}


def effective_respacing(res: Any, requested: str | None = None) -> str:
    """The respacing the sampler actually used (``provenance.extra.sampling.respacing``; ``none`` = the full 1000-step
    schedule), else the requested override, else ``""`` (nothing was sampled, e.g. TARGET_UNREACHABLE).

    Example:
        >>> from agentic_humanoids.schemas.api import MotionResult, Provenance
        >>> r = MotionResult(request_id="x", state="SUCCEEDED", motion_path="m.npz",
        ...                  provenance=Provenance(extra={"sampling": {"respacing": "ddim100"}}))
        >>> effective_respacing(r), effective_respacing(MotionResult(request_id="y", state="SUCCEEDED", motion_path="m.npz"))
        ('ddim100', '')
    """
    samp = (res.provenance.extra or {}).get("sampling")
    if isinstance(samp, dict) and "respacing" in samp:
        return samp["respacing"] or "none"
    return requested or ""


def result_row(cell: BenchCell, seed: int, res: Any, wall_s: float, k: int, respacing: str | None = None) -> dict:
    """Flatten one :class:`MotionResult` into a CSV row (see :data:`ROW_FIELDS`). ``respacing`` is only a fallback:
    the row records the effective respacing from the result's provenance.

    Example:
        >>> from agentic_humanoids.schemas.api import MotionResult
        >>> from agentic_humanoids.common.errors import make_error
        >>> r = MotionResult(request_id="x", state="FAILED", error=make_error("TARGET_UNREACHABLE", "no",
        ...                  detail={"reason": "out_of_reach"}))
        >>> row = result_row(BenchCell("c", "main", "press_button_stand", (0.3, 0.0, 1.4)), 0, r, 0.01, 8)
        >>> row["reachable"], row["error_code"], row["error_reason"]
        (False, 'TARGET_UNREACHABLE', 'out_of_reach')
    """
    ex = res.provenance.extra or {}
    reach = ex.get("reachability", {})
    st = ex.get("stage_timings", {})
    row: dict[str, Any] = {f: "" for f in ROW_FIELDS}
    row.update(cell_id=cell.cell_id, group=cell.group, skill_id=cell.skill_id, x=cell.target[0], y=cell.target[1],
               z=cell.target[2], arm=ex.get("arm", ""), seed=seed, k=k, state=res.state.value,
               error_code=res.error.code.value if res.error else "",
               error_reason=(res.error.detail or {}).get("reason", "") if res.error else "",
               source=ex.get("source", ""), selected_index="" if res.selected_index is None else res.selected_index,
               wall_s=round(wall_s, 3), respacing=effective_respacing(res, respacing), request_id=res.request_id,
               motion_path=res.motion_path or "")  # fmt: skip
    unreach = res.error is not None and res.error.code.value == "TARGET_UNREACHABLE"
    row["reachable"] = False if unreach else reach.get("reachable", True)
    row["reach_reason"] = reach.get("reason", "")
    row["reach_margin_m"] = reach.get("margin_m", "")
    for kk in ("sample_s", "retarget_s", "refine_s", "import_s", "ik_s", "validate_s", "rank_ms", "save_s", "total_s"):
        if kk in st:
            row[kk] = round(float(st[kk]), 4)
    cands = res.candidates or []
    if cands:
        pre = [c.metrics.get("contact_error_pre_ik_m") for c in cands]
        pre = [p for p in pre if p is not None]
        row["n_valid"] = sum(c.valid for c in cands)
        row["feasible_rate"] = round(row["n_valid"] / max(len(cands), 1), 4)
        if pre:
            row["err_pre_ik_best_m"] = round(float(min(pre)), 5)
            row["err_pre_ik_median_m"] = round(float(np.median(pre)), 5)
        c0 = next((c for c in cands if c.index == 0), None)
        if c0 is not None and c0.metrics.get("contact_error_pre_ik_m") is not None:
            row["err_pre_ik_cand0_m"] = round(float(c0.metrics["contact_error_pre_ik_m"]), 5)
        row["reject_reasons"] = ";".join(sorted({r for c in cands for r in c.rejection_reasons}))
    if res.selected_index is not None and cands:
        sel = next(c for c in cands if c.index == res.selected_index)
        mt = sel.metrics
        row["err_pre_ik_sel_m"] = round(float(mt.get("contact_error_pre_ik_m", np.nan)), 5)
        row["err_post_ik_sel_m"] = round(float(mt.get("contact_error_m", np.nan)), 5)
        row["ik_delta_sel_m"] = round(float(mt.get("ik_correction_m", np.nan)), 5) if "ik_correction_m" in mt else ""
        row["contact_frame"] = mt.get("contact_frame", "")
        cp = mt.get("contact_point_pre_ik_rb")
        if cp:
            row["cx"], row["cy"], row["cz"] = cp
        row["validation_passed_sel"] = mt.get("validation_passed", "")
        row.update({k2: (round(v, 5) if isinstance(v, float) else v) for k2, v in _motion_margins(res.motion_path).items()})
    return row


def _stats(v: list[float]) -> dict[str, float | None]:
    a = np.asarray([x for x in v if x is not None and x != "" and np.isfinite(float(x))], dtype=float)
    if a.size == 0:
        return {"n": 0, "median": None, "p90": None, "mean": None}
    return {"n": int(a.size), "median": round(float(np.median(a)), 4), "p90": round(float(np.quantile(a, 0.9)), 4),
            "mean": round(float(a.mean()), 4)}


def summarize(rows: list[dict[str, Any]], tol_m: float = 0.02) -> dict[str, Any]:
    """Medians/p90 of per-stage latency (live rows only; pooled in ``latency`` and per skill in ``latency_by_skill``,
    because the stand refine dominates stand requests while walk-up refine is ~0.1 s), cache-hit latency, feasible
    rate per cell, errors before/after IK, best-of-K vs single candidate, seed-to-seed contact variability, and the
    out-of-workspace cells (reported separately).

    ``success_rate_2cm``: share of reachable requests that SUCCEEDED with a post-IK contact error <= ``tol_m``.

    Example:
        >>> s = summarize([{"cell_id": "a", "seed": 0, "state": "FAILED", "error_code": "TARGET_UNREACHABLE"}])
        >>> s["out_of_workspace_cells"], s["n_reachable_requests"]
        (['a'], 0)
    """
    def f(r, k):
        try:
            return float(r[k])
        except (KeyError, TypeError, ValueError):
            return None

    unreach = sorted({r["cell_id"] for r in rows if r.get("error_code") == "TARGET_UNREACHABLE"})
    reach_rows = [r for r in rows if r.get("error_code") != "TARGET_UNREACHABLE"]
    live = [r for r in reach_rows if r.get("source") == "live" and r.get("state") == "SUCCEEDED"]
    ok = [r for r in reach_rows if r.get("state") == "SUCCEEDED"]
    lat = {k: _stats([f(r, k) for r in live]) for k in LATENCY_KEYS}
    lat_skill = {sk: {k: _stats([f(r, k) for r in live if r.get("skill_id") == sk]) for k in LATENCY_KEYS}
                 for sk in sorted({str(r.get("skill_id")) for r in live})}  # fmt: skip
    cache_rows = [r for r in reach_rows if r.get("source") == "cache" and r.get("state") == "SUCCEEDED"]
    cells: dict[str, dict[str, Any]] = {}
    for r in reach_rows:
        c = cells.setdefault(r["cell_id"], {"group": r.get("group"), "xyz": [r.get("x"), r.get("y"), r.get("z")],
                                            "feasible": [], "post": [], "frames": [], "pts": [], "states": []})
        c["states"].append(r.get("state"))
        if f(r, "feasible_rate") is not None:
            c["feasible"].append(f(r, "feasible_rate"))
        if f(r, "err_post_ik_sel_m") is not None:
            c["post"].append(f(r, "err_post_ik_sel_m"))
        if f(r, "contact_frame") is not None:
            c["frames"].append(f(r, "contact_frame"))
        if all(f(r, k) is not None for k in ("cx", "cy", "cz")):
            c["pts"].append([f(r, "cx"), f(r, "cy"), f(r, "cz")])
    per_cell = {}
    for cid, c in cells.items():
        pts = np.asarray(c["pts"]) if c["pts"] else np.zeros((0, 3))
        per_cell[cid] = {"group": c["group"], "xyz": c["xyz"], "n": len(c["states"]),
                         "succeeded": sum(s == "SUCCEEDED" for s in c["states"]),
                         "feasible_rate_mean": None if not c["feasible"] else round(float(np.mean(c["feasible"])), 3),
                         "err_post_ik_max_m": None if not c["post"] else round(float(np.max(c["post"])), 4),
                         "contact_frame_sd": None if len(c["frames"]) < 2 else round(float(np.std(c["frames"])), 2),
                         "contact_pos_sd_m": None if len(pts) < 2 else round(float(np.linalg.norm(pts.std(0))), 4)}
    n_reach = len(reach_rows)
    succ2 = sum(1 for r in ok if f(r, "err_post_ik_sel_m") is not None and f(r, "err_post_ik_sel_m") <= tol_m)
    return {
        "n_requests": len(rows), "n_reachable_requests": n_reach, "n_succeeded": len(ok), "n_live_succeeded": len(live),
        "out_of_workspace_cells": unreach, "latency": lat, "latency_by_skill": lat_skill,
        "cache_hit_total_s": _stats([f(r, "total_s") for r in cache_rows]),
        "err_pre_ik_selected_m": _stats([f(r, "err_pre_ik_sel_m") for r in ok]),
        "err_post_ik_selected_m": _stats([f(r, "err_post_ik_sel_m") for r in ok]),
        "err_pre_ik_best_of_k_m": _stats([f(r, "err_pre_ik_best_m") for r in reach_rows]),
        "err_pre_ik_single_candidate_m": _stats([f(r, "err_pre_ik_cand0_m") for r in reach_rows]),
        "feasible_rate": _stats([f(r, "feasible_rate") for r in reach_rows]),
        "success_rate_2cm": round(succ2 / n_reach, 4) if n_reach else None,
        "failures": {r["cell_id"] + f"/s{r.get('seed')}": r.get("error_code") for r in reach_rows
                     if r.get("state") != "SUCCEEDED"},
        "max_speed_frac_sel": _stats([f(r, "max_speed_frac_sel") for r in ok]),
        "min_limit_margin_rad_sel": _stats([f(r, "min_limit_margin_rad_sel") for r in ok]),
        "per_cell": per_cell,
    }  # fmt: skip


def summary_markdown(s: dict[str, Any], title: str, run_dir: str) -> str:
    """Human-readable summary (``summary.md``).

    Example:
        >>> "Latency" in summary_markdown(summarize([]), "t", "runs/x")
        True
    """
    def cm(d):
        return "-" if not d or d.get("median") is None else f"{100 * d['median']:.1f} / {100 * d['p90']:.1f}"

    L = [f"# {title}", "", f"Run dir: `{run_dir}`. Requests: {s['n_requests']} ({s['n_reachable_requests']} reachable, "
         f"{s['n_succeeded']} succeeded, {s['n_live_succeeded']} live). Out-of-workspace cells (not generated, not "
         f"failures): {', '.join(s['out_of_workspace_cells']) or 'none'}.", "",
         "## Latency (live requests, s; per skill, median / p90, n)", ""]
    by = s.get("latency_by_skill") or {"all": s["latency"]}
    L += ["| stage | " + " | ".join(by) + " | all live |", "|---|" + "---|" * (len(by) + 1)]

    def mp(v):
        return "-" if v["median"] is None else f"{v['median']} / {v['p90']} ({v['n']})"

    for k, v in s["latency"].items():
        L.append(f"| {k} | " + " | ".join(mp(by[sk][k]) for sk in by) + f" | {mp(v)} |")
    ch = s.get("cache_hit_total_s") or {}
    if ch.get("n"):
        L.append(f"\nCache hits (mirror-image cells): total_s median {ch['median']} / p90 {ch['p90']} (n={ch['n']}).")
    L += ["", "## Kinematic contact error (cm, median / p90)", "",
          f"- selected candidate before IK: {cm(s['err_pre_ik_selected_m'])}",
          f"- selected candidate after IK: {cm(s['err_post_ik_selected_m'])}",
          f"- best of K before IK: {cm(s['err_pre_ik_best_of_k_m'])}",
          f"- single candidate (index 0) before IK: {cm(s['err_pre_ik_single_candidate_m'])}",
          f"- success (SUCCEEDED and post-IK error <= 2 cm) over reachable requests: {s['success_rate_2cm']}",
          f"- feasible fraction of K (median / p90): {s['feasible_rate']['median']} / {s['feasible_rate']['p90']}",
          f"- failures: {s['failures'] or 'none'}", "", "## Per cell", "",
          "| cell | n | ok | feasible | post-IK max (mm) | contact frame sd | contact pos sd (cm) |", "|---|---|---|---|---|---|---|"]
    for cid, c in s["per_cell"].items():
        L.append(f"| {cid} | {c['n']} | {c['succeeded']} | {c['feasible_rate_mean']} | "
                 f"{'-' if c['err_post_ik_max_m'] is None else round(1000 * c['err_post_ik_max_m'], 1)} | "
                 f"{c['contact_frame_sd']} | {'-' if c['contact_pos_sd_m'] is None else round(100 * c['contact_pos_sd_m'], 1)} |")
    return "\n".join(L) + "\n"


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    """Rows of a ``results.csv`` (strings).

    Example:
        >>> read_rows("does/not/exist.csv")
        []
    """
    p = Path(path)
    return list(csv.DictReader(open(p))) if p.exists() else []


def rebuild_row(old: dict[str, Any], run_dir: str | Path) -> tuple[dict[str, Any], str]:
    """Re-derive a CSV row from the request's saved ``result.json`` (fixes rows written by an older ``result_row``).

    Cache hits written before the mirrored-points fix get their contact-point metrics mirrored (and ``result.json`` is
    rewritten with ``provenance.extra.cache.points_mirrored = "repaired"``). Rows without a ``result.json`` (nothing
    generated, e.g. TARGET_UNREACHABLE) keep their values with ``source = none`` and an empty ``respacing``.
    Returns ``(row, action)`` with action ``rebuilt`` | ``repaired`` | ``kept``.

    Example:
        >>> row, act = rebuild_row({"cell_id": "c", "seed": "0", "request_id": "nope", "source": "", "respacing": "none"},
        ...                        "does/not/exist")
        >>> act, row["source"], row["respacing"]
        ('kept', 'none', '')
    """
    from agentic_humanoids.schemas.api import MotionResult

    from .cache import mirror_candidate_points

    p = Path(run_dir) / "requests" / str(old.get("request_id")) / "result.json"
    if not p.exists():
        row = {f: old.get(f, "") for f in ROW_FIELDS}
        row["source"] = row["source"] or "none"
        if row.get("respacing") == "none" and not row.get("sample_s"):
            row["respacing"] = ""
        return row, "kept"
    res = MotionResult.model_validate_json(p.read_text())
    ex = res.provenance.extra or {}
    c = ex.get("cache") or {}
    action = "rebuilt"
    if ex.get("source") == "cache" and not c.get("points_mirrored") and c.get("original_arm") not in (None, ex.get("arm")):
        res = res.model_copy(update={"candidates": [mirror_candidate_points(ci) for ci in res.candidates]})
        res.provenance.extra["cache"] = {**c, "points_mirrored": "repaired"}
        p.write_text(res.model_dump_json(indent=1))
        action = "repaired"
    g = str(old.get("group", ""))
    cell = BenchCell(str(old["cell_id"]), g, str(old.get("skill_id", "")),
                     (float(old["x"]), float(old["y"]), float(old["z"])))  # fmt: skip
    row = result_row(cell, int(old["seed"]), res, float(old.get("wall_s") or 0.0), int(old.get("k") or 0))
    return row, action
