"""Full 033.2 latency study helpers (pure python + numpy, any env): config names, targets, per-request rows from API-1
results, per-config aggregates, paired bootstrap deltas and the "fastest within tolerance" rule.

The GPU driver is ``scripts/motiongen/latency_study.py``; its experiment config is ``configs/motiongen/latency_study.yaml``
(nothing here is read by ``generate_motion``, so library defaults are unchanged).

A configuration name is ``"<respacing>/<guide variant>"`` with respacing ``1000`` (no respacing, upstream) or ``ddimN``
and the guide variants of :mod:`.latency` (``default`` | ``scaled`` | ``noburst``).

Example:
    >>> parse_config("1000/default"), parse_config("ddim25/noburst")
    ((None, 'default'), ('ddim25', 'noburst'))
    >>> config_sampling("ddim50/scaled")
    {'respacing': 'ddim50', 'guide_steps': {'steps': 10, 'final_steps': 100, 'final_t_below': 1}}
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from .latency import guide_variant, total_guide_steps

__all__ = ["load_study_config", "parse_config", "config_sampling", "config_slug", "pick_targets", "request_row",
           "aggregate_quality", "aggregate_latency", "paired_delta", "select_fastest", "QUALITY_FIELDS"]

STAGES = ("sample_s", "retarget_s", "refine_s", "import_s", "ik_s", "validate_s", "rank_ms", "total_s")

#: CSV column order of :func:`request_row` (``reasons`` is a JSON object string)
QUALITY_FIELDS = ["config", "kind", "target_index", "seed", "request_id", "state", "error_code", "k", "n_feasible",
                  "feasible_share", "selected", "err_pre_sel_m", "err_pre_best_m", "err_pre_med_m", "ik_corr_sel_m",
                  "ik_corr_med_m", "err_post_sel_m", "score_sel", "speed_sel", "accel_sel", "skate_sel", "heading_sel",
                  "n_denoise_steps", "total_guide_steps", "reasons", *STAGES]


def load_study_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read the experiment config (default ``configs/motiongen/latency_study.yaml``).

    Example:
        >>> c = load_study_config(); c["skill"], c["num_candidates"], c["reference"]
        ('press_button_stand', 8, '1000/default')
    """
    import yaml

    from .config import resolve_path

    p = resolve_path(path or "configs/motiongen/latency_study.yaml")
    with open(p) as f:
        return yaml.safe_load(f)


def parse_config(name: str) -> tuple[str | None, str]:
    """``"<respacing>/<variant>"`` -> ``(respacing or None, variant)``; ``1000`` (or ``none``/``default``) = no respacing.

    Example:
        >>> parse_config("ddim100/default")
        ('ddim100', 'default')
        >>> parse_config("1000/noburst")
        (None, 'noburst')
    """
    r, _, v = name.partition("/")
    if not v:
        raise ValueError(f"config name must be '<respacing>/<variant>', got {name!r}")
    resp = None if r in ("1000", "none", "default") else r
    guide_variant(resp, v)  # validates the variant
    return resp, v


def config_sampling(name: str) -> dict[str, Any]:
    """``options.sampling`` dict of a config (merged over the library's recommended + per-skill sampling).

    ``respacing`` is always present (``None`` explicitly overrides the library's ddim100 default).

    Example:
        >>> config_sampling("1000/default")
        {'respacing': None, 'guide_steps': {'steps': 10, 'final_steps': 500, 'final_t_below': 10}}
    """
    resp, v = parse_config(name)
    return {"respacing": resp, "guide_steps": guide_variant(resp, v)}


def config_slug(name: str) -> str:
    """Filesystem-safe config name.

    Example:
        >>> config_slug("ddim10/noburst")
        'ddim10-noburst'
    """
    return name.replace("/", "-")


def pick_targets(n: int, box: dict[str, list[float]], rng_seed: int, reachable: Callable[[np.ndarray], bool],
                 max_draws: int = 20000) -> np.ndarray:  # fmt: skip
    """``n`` targets drawn uniformly in ``box`` (robot_base ``{x: [lo, hi], y: ..., z: ...}``, rounded to mm) that pass
    ``reachable`` (e.g. the 037 gate), in draw order; fixed ``rng_seed``.

    Example:
        >>> t = pick_targets(3, {"x": [0.25, 0.35], "y": [-0.4, 0.0], "z": [0.9, 1.3]}, 0, lambda p: p[2] < 1.2)
        >>> t.shape, bool((t[:, 2] < 1.2).all())
        ((3, 3), True)
    """
    rng = np.random.default_rng(rng_seed)
    out: list[np.ndarray] = []
    for _ in range(max_draws):
        p = np.round([rng.uniform(*box["x"]), rng.uniform(*box["y"]), rng.uniform(*box["z"])], 3)
        if reachable(p):
            out.append(p)
            if len(out) == n:
                return np.array(out)
    raise RuntimeError(f"only {len(out)} of {n} reachable targets in {max_draws} draws")


def _norm_reason(r: str) -> str:
    parts = str(r).split(":")
    return ":".join(parts[:2]) if parts[0] in ("ik", "validation", "grasp") else parts[0]


def _f(x: Any) -> float:
    return float("nan") if x is None else float(x)


def request_row(res: dict[str, Any], *, config: str, target_index: int, seed: int, kind: str = "quality") -> dict:
    """Flatten one API-1 ``MotionResult`` (``model_dump(mode="json")`` or a saved ``result.json``) into a CSV row.

    Metrics: ``err_pre_*`` = FK contact error BEFORE the arm IK (selected / best / median candidate), ``ik_corr_*`` =
    IK correction distance, ``err_post_sel_m`` = contact error after IK, ``feasible_share`` = valid candidates / K,
    ``speed_sel`` (peak joint speed / URDF limit), ``accel_sel`` (rad/s^2), ``skate_sel`` (m), ``heading_sel`` (deg) of
    the selected motion (131 raw terms), ``reasons`` = gate-reason counts, stage timings from provenance.

    Example:
        >>> c = lambda i, v, e: {"index": i, "valid": v, "score": 0.1, "rejection_reasons": [] if v else ["ik:out_of_workspace"],
        ...                      "metrics": {"contact_error_pre_ik_m": e, "ik_correction_m": e, "contact_error_m": 0.0,
        ...                                  "terms": {"max_joint_accel": {"raw": 90.0}}}}
        >>> res = {"request_id": "r", "state": "SUCCEEDED", "selected_index": 0, "candidates": [c(0, True, 0.05), c(1, False, 0.4)],
        ...        "provenance": {"extra": {"stage_timings": {"sample_s": 3.0, "total_s": 70.0},
        ...                                 "sampling": {"n_denoise_steps": 100, "total_guide_steps": 5900}}}}
        >>> r = request_row(res, config="ddim100/default", target_index=0, seed=0)
        >>> r["feasible_share"], r["err_pre_sel_m"], r["err_pre_best_m"], r["accel_sel"], r["reasons"], r["sample_s"]
        (0.5, 0.05, 0.05, 90.0, '{"ik:out_of_workspace": 1}', 3.0)
    """
    cands = res.get("candidates") or []
    k = len(cands)

    def met(c: dict | None, key: str) -> Any:
        return None if c is None else (c.get("metrics") or {}).get(key)

    pre = [_f(met(c, "contact_error_pre_ik_m")) for c in cands if met(c, "contact_error_pre_ik_m") is not None]
    corr = [_f(met(c, "ik_correction_m")) for c in cands if c.get("valid") and met(c, "ik_correction_m") is not None]
    sel_i = res.get("selected_index")
    sel = next((c for c in cands if c.get("index") == sel_i), None) if sel_i is not None else None
    terms = met(sel, "terms") or {}

    def raw(name: str) -> float:
        return _f((terms.get(name) or {}).get("raw"))

    reasons = Counter(_norm_reason(r) for c in cands for r in (c.get("rejection_reasons") or []))
    extra = (res.get("provenance") or {}).get("extra") or {}
    st = extra.get("stage_timings") or {}
    samp = extra.get("sampling") or {}
    err = res.get("error") or {}
    n_feas = sum(bool(c.get("valid")) for c in cands)
    row = {"config": config, "kind": kind, "target_index": int(target_index), "seed": int(seed),
           "request_id": res.get("request_id"), "state": res.get("state"), "error_code": err.get("code") or "",
           "k": k, "n_feasible": n_feas, "feasible_share": n_feas / k if k else float("nan"),
           "selected": -1 if sel_i is None else int(sel_i),
           "err_pre_sel_m": _f(met(sel, "contact_error_pre_ik_m")),
           "err_pre_best_m": min(pre) if pre else float("nan"),
           "err_pre_med_m": float(np.median(pre)) if pre else float("nan"),
           "ik_corr_sel_m": _f(met(sel, "ik_correction_m")),
           "ik_corr_med_m": float(np.median(corr)) if corr else float("nan"),
           "err_post_sel_m": _f(met(sel, "contact_error_m")), "score_sel": _f(None if sel is None else sel.get("score")),
           "speed_sel": raw("max_joint_speed"), "accel_sel": raw("max_joint_accel"), "skate_sel": raw("foot_skate"),
           "heading_sel": raw("heading_deviation"), "n_denoise_steps": samp.get("n_denoise_steps"),
           "total_guide_steps": samp.get("total_guide_steps"), "reasons": json.dumps(dict(sorted(reasons.items())))}
    for s in STAGES:
        row[s] = _f(st.get(s))
    return row


def _num(rows: Iterable[dict], key: str) -> np.ndarray:
    v = np.array([_f(r.get(key)) if r.get(key) not in ("", None) else float("nan") for r in rows], dtype=float)
    return v[np.isfinite(v)]


def _med(v: np.ndarray) -> float:
    return float(np.median(v)) if len(v) else float("nan")


def aggregate_quality(rows: list[dict]) -> dict[str, dict[str, Any]]:
    """Per-config quality summary of :func:`request_row` rows (CSV strings accepted).

    ``err_sel_med_m`` / ``err_sel_p90_m``: pre-IK contact error of the selected candidate over succeeded requests;
    ``infeasible`` = 1 - mean feasible share of K; ``success`` = share of SUCCEEDED requests; ``seed_sd_med_m`` = median
    over targets of the across-seed sd of the selected pre-IK error; ``reason_share`` = gate reasons per candidate.

    Example:
        >>> rows = [{"config": "a", "target_index": t, "seed": s, "state": "SUCCEEDED", "k": 8, "feasible_share": 1.0,
        ...          "err_pre_sel_m": 0.05 + 0.01 * s, "reasons": "{}"} for t in range(2) for s in range(3)]
        >>> q = aggregate_quality(rows)["a"]
        >>> q["n"], q["success"], q["infeasible"], round(q["err_sel_med_m"], 3), round(q["seed_sd_med_m"], 4)
        (6, 1.0, 0.0, 0.06, 0.01)
    """
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["config"]].append(r)
    out: dict[str, dict[str, Any]] = {}
    for c, rs in by.items():
        ok = [r for r in rs if r.get("state") == "SUCCEEDED"]
        sel = _num(ok, "err_pre_sel_m")
        per_t: dict[int, list[float]] = defaultdict(list)
        for r in ok:
            v = _f(r.get("err_pre_sel_m"))
            if math.isfinite(v):
                per_t[int(r["target_index"])].append(v)
        sds = [float(np.std(v, ddof=1)) for v in per_t.values() if len(v) > 1]
        reasons: Counter = Counter()
        n_cand = 0
        for r in rs:
            reasons.update(json.loads(r.get("reasons") or "{}"))
            n_cand += int(_f(r.get("k")) or 0)
        fs = _num(rs, "feasible_share")
        out[c] = {"n": len(rs), "success": len(ok) / len(rs), "err_sel_med_m": _med(sel),
                  "err_sel_mean_m": float(sel.mean()) if len(sel) else float("nan"),
                  "err_sel_p90_m": float(np.quantile(sel, 0.9)) if len(sel) else float("nan"),
                  "err_best_med_m": _med(_num(rs, "err_pre_best_m")), "err_all_med_m": _med(_num(rs, "err_pre_med_m")),
                  "infeasible": 1.0 - float(fs.mean()) if len(fs) else float("nan"),
                  "ik_corr_sel_med_m": _med(_num(ok, "ik_corr_sel_m")),
                  "err_post_sel_max_m": float(_num(ok, "err_post_sel_m").max()) if len(_num(ok, "err_post_sel_m")) else float("nan"),
                  "speed_sel_med": _med(_num(ok, "speed_sel")), "accel_sel_med": _med(_num(ok, "accel_sel")),
                  "skate_sel_med": _med(_num(ok, "skate_sel")), "score_sel_med": _med(_num(ok, "score_sel")),
                  "seed_sd_med_m": _med(np.array(sds)) if sds else float("nan"),
                  "reason_share": {k: v / max(n_cand, 1) for k, v in sorted(reasons.items())}}
    return out


def aggregate_latency(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Per-config median and p90 of each stage over measured (live) requests.

    Example:
        >>> aggregate_latency([{"config": "a", "sample_s": 3.0, "total_s": 70.0}, {"config": "a", "sample_s": 5.0,
        ...                     "total_s": 80.0}])["a"]["sample_s_med"]
        4.0
    """
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["config"]].append(r)
    out: dict[str, dict[str, float]] = {}
    for c, rs in by.items():
        d: dict[str, float] = {"n": float(len(rs))}
        for s in STAGES:
            v = _num(rs, s)
            d[s + "_med"] = _med(v)
            d[s + "_p90"] = float(np.quantile(v, 0.9)) if len(v) else float("nan")
        out[c] = d
    return out


def paired_delta(rows: list[dict], a: str, b: str, key: str, *, n_boot: int = 2000, rng_seed: int = 0,
                 stat: str = "median") -> dict[str, float]:  # fmt: skip
    """``stat(b) - stat(a)`` of ``key`` over requests paired by ``(target_index, seed)`` where both are finite, with a
    95 % bootstrap interval (pairs resampled with replacement).

    Example:
        >>> rows = [{"config": c, "target_index": t, "seed": 0, "x": t + (0.5 if c == "b" else 0.0)}
        ...         for c in ("a", "b") for t in range(10)]
        >>> d = paired_delta(rows, "a", "b", "x"); d["delta"], d["n"], d["lo"] <= 0.5 <= d["hi"]
        (0.5, 10, True)
    """
    fa = {(int(r["target_index"]), int(r["seed"])): _f(r.get(key)) for r in rows if r["config"] == a}
    fb = {(int(r["target_index"]), int(r["seed"])): _f(r.get(key)) for r in rows if r["config"] == b}
    keys = sorted(k for k in fa if k in fb and math.isfinite(fa[k]) and math.isfinite(fb[k]))
    if not keys:
        return {"delta": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    va = np.array([fa[k] for k in keys])
    vb = np.array([fb[k] for k in keys])
    fn = np.median if stat == "median" else np.mean
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boots = fn(vb[idx], axis=1) - fn(va[idx], axis=1)
    return {"delta": float(fn(vb) - fn(va)), "lo": float(np.quantile(boots, 0.025)),
            "hi": float(np.quantile(boots, 0.975)), "n": len(keys)}


def select_fastest(quality: dict[str, dict], latency: dict[str, dict], reference: str, tol: dict[str, float],
                   latency_key: str = "sample_s_med") -> dict[str, Any]:  # fmt: skip
    """The 033.2 rule on robot-space metrics: the fastest config (``latency_key``) whose quality is within ``tol`` of
    ``reference``; ``go`` when it is not the reference and its speedup is >= ``tol["min_speedup"]``.

    Tolerances (keys of ``tol``): ``max_delta_err_m`` (median selected pre-IK contact error), ``max_delta_infeasible``
    (share of K gated), ``max_delta_fail_rate`` (requests without a feasible candidate), ``max_rel_accel`` /
    ``max_rel_speed`` (median selected peak joint accel / speed, relative), ``min_speedup``, ``hypothesis_speedup``.

    Example:
        >>> q = {"ref": {"err_sel_med_m": 0.08, "infeasible": 0.1, "success": 1.0, "accel_sel_med": 100, "speed_sel_med": 0.2},
        ...      "fast": {"err_sel_med_m": 0.09, "infeasible": 0.15, "success": 1.0, "accel_sel_med": 110, "speed_sel_med": 0.2},
        ...      "jerky": {"err_sel_med_m": 0.08, "infeasible": 0.1, "success": 1.0, "accel_sel_med": 300, "speed_sel_med": 0.2}}
        >>> lat = {"ref": {"sample_s_med": 180.0, "total_s_med": 250.0}, "fast": {"sample_s_med": 20.0, "total_s_med": 90.0},
        ...        "jerky": {"sample_s_med": 5.0, "total_s_med": 75.0}}
        >>> tol = {"max_delta_err_m": 0.02, "max_delta_infeasible": 0.1, "max_delta_fail_rate": 0.05, "max_rel_accel": 0.2,
        ...        "max_rel_speed": 0.2, "min_speedup": 2.0, "hypothesis_speedup": 5.0}
        >>> s = select_fastest(q, lat, "ref", tol); s["choice"], s["go"], s["speedup"], s["checks"]["jerky"]["accel"]
        ('fast', True, 9.0, False)
    """
    b = quality[reference]
    bl = latency.get(reference, {})
    checks: dict[str, dict[str, bool]] = {}
    for c, q in quality.items():
        checks[c] = {
            "err": q["err_sel_med_m"] <= b["err_sel_med_m"] + tol["max_delta_err_m"],
            "infeasible": q["infeasible"] <= b["infeasible"] + tol["max_delta_infeasible"],
            "success": q["success"] >= b["success"] - tol["max_delta_fail_rate"],
            "accel": q["accel_sel_med"] <= b["accel_sel_med"] * (1 + tol["max_rel_accel"]),
            "speed": q["speed_sel_med"] <= b["speed_sel_med"] * (1 + tol["max_rel_speed"]),
            "latency": math.isfinite(_f((latency.get(c) or {}).get(latency_key))),
        }
    elig = [c for c, ck in checks.items() if all(ck.values())]
    ref_lat = _f(bl.get(latency_key))
    best = min(elig, key=lambda c: latency[c][latency_key]) if elig else reference

    def sp(c: str, key: str = latency_key) -> float:
        v = _f((latency.get(c) or {}).get(key))
        return round(_f(bl.get(key)) / v, 2) if v and math.isfinite(v) else float("nan")

    speed = sp(best)
    go = best != reference and math.isfinite(speed) and speed >= tol["min_speedup"]
    hyp = [c for c, ck in checks.items() if ck["err"] and ck["infeasible"] and ck["latency"]
           and sp(c) >= tol["hypothesis_speedup"]]
    reason = (f"{best} is {speed:.2f}x faster ({latency_key}) within tolerance of {reference}" if go else
              f"fastest eligible {best} speedup {speed:.2f}x < {tol['min_speedup']}x" if best != reference else
              "no faster config within tolerance")  # fmt: skip
    return {"choice": best if go else reference, "fastest_eligible": best, "go": go, "speedup": speed,
            "speedup_total": sp(best, "total_s_med"), "reference_latency_s": ref_lat, "eligible": sorted(elig),
            "checks": checks, "hypothesis_configs": sorted(hyp), "hypothesis_pass": bool(hyp), "reason": reason}
