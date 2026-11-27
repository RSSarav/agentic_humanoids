#!/usr/bin/env python3
"""Segment hand-off diagnostics of button-press runs (``run_button_experiment.py`` directories: ``rows.jsonl`` +
``<run>/telemetry.npz``), compared across hand-off settings on identical (scenario, loop, target, seed).

Per run: the largest one-step change of the tracked reference ``q_ref`` (any joint, and the knees) at each segment
boundary and within ``--window-steps`` steps after it; the robot's knee speed over the run and within ``--knee-window-s``
of a boundary; joint jerk RMS of the robot and of the reference (eval ``jitter_metrics``, issue 091: all joints, legs,
right arm); success, hand error at contact and MPJPE-L from the row. Per (scenario, loop, setting): counts and medians;
per setting vs the baseline: paired differences (``eval.stats.paired_compare``) and the largest per-step ``q_ref``
difference between the two settings' runs (0 when a setting does not change a run). Telemetry row ``i`` is control
step ``i + 1`` (50 Hz).

Run (CPU, sonic env):
    .envs/sonic/bin/python scripts/orchestrator/analyze_handoff.py \
        --runs off=runs/handoff/off_{sc} ref=runs/handoff/ref_{sc} pad=runs/handoff/pad_{sc} \
        --scenarios stand walkup6 --baseline off --out runs/handoff/analysis.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agentic_humanoids.eval.metrics import jitter_metrics  # noqa: E402
from agentic_humanoids.eval.stats import paired_compare  # noqa: E402
from agentic_humanoids.eval.telemetry import load_telemetry  # noqa: E402
from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES  # noqa: E402

KNEES = [G1_JOINT_NAMES.index("left_knee_joint"), G1_JOINT_NAMES.index("right_knee_joint")]


def boundaries(segment: np.ndarray) -> np.ndarray:
    """Telemetry rows where a new segment starts (the first row is not a boundary).

    Example:
        >>> boundaries(np.array([0, 0, 1, 1, 1, 2])).tolist()
        [2, 5]
    """
    return np.flatnonzero(np.diff(np.asarray(segment)) != 0) + 1


def handoff_steps(segment: np.ndarray, q_ref: np.ndarray, window_steps: int = 30) -> dict[str, float]:
    """Largest one-step ``q_ref`` change (rad) at the segment boundaries (``at``), at the knees (``knee_at``) and within
    ``window_steps`` steps from each boundary (``window``); NaN when the run has no boundary.

    Example:
        >>> q = np.zeros((6, 29)); q[2:, 3] = 0.2; q[4:, 22] = 0.05
        >>> {k: round(v, 3) for k, v in handoff_steps(np.array([0, 0, 1, 1, 1, 1]), q, 3).items()}
        {'at': 0.2, 'knee_at': 0.2, 'window': 0.2, 'n_boundaries': 1}
    """
    b = boundaries(segment)
    if len(b) == 0:
        nan = float("nan")
        return {"at": nan, "knee_at": nan, "window": nan, "n_boundaries": 0}
    step = np.abs(np.diff(np.asarray(q_ref, float), axis=0))  # step[i] = |q_ref[i + 1] - q_ref[i]|
    at = max(float(step[i - 1].max()) for i in b)
    knee = max(float(step[i - 1, KNEES].max()) for i in b)
    win = max(float(step[i - 1 : i - 1 + window_steps].max()) for i in b)
    return {"at": at, "knee_at": knee, "window": win, "n_boundaries": int(len(b))}


def knee_speed(q: np.ndarray, segment: np.ndarray, dt: float, window_s: float = 0.5) -> dict[str, float]:
    """Robot knee speed (rad/s, finite difference): the run maximum and the maximum within ``window_s`` after a boundary.

    Example:
        >>> q = np.zeros((10, 29)); q[6, 9] = 0.1          # right knee moves 0.1 rad in one 0.02 s step
        >>> {k: round(v, 2) for k, v in knee_speed(q, np.array([0] * 5 + [1] * 5), 0.02, 0.06).items()}
        {'max': 5.0, 'handoff_max': 5.0}
    """
    v = np.abs(np.diff(np.asarray(q, float)[:, KNEES], axis=0)).max(1) / dt
    b = boundaries(segment)
    w = max(1, int(round(window_s / dt)))
    near = [float(v[i - 1 : i - 1 + w].max()) for i in b]
    return {"max": float(v.max()), "handoff_max": max(near) if near else float("nan")}


def run_metrics(run_dir: Path, row: dict, window_steps: int = 30, knee_window_s: float = 0.5) -> dict[str, Any]:
    """Hand-off, knee, jerk and outcome columns of one run (``None`` when the run has no telemetry, e.g. refused).

    Example:
        >>> run_metrics(Path("/nonexistent"), {"success": None}) is None
        True
    """
    f = Path(run_dir) / "telemetry.npz"
    if not f.is_file():
        return None
    with np.load(f, allow_pickle=False) as z:
        seg, q_ref, q, t = z["segment"], z["q_ref"].astype(float), z["q"].astype(float), z["time_s"]
    dt = float(np.median(np.diff(t)))
    tel = load_telemetry(f)
    jm = jitter_metrics(tel)["groups"]
    hs = handoff_steps(seg, q_ref, window_steps)
    ks = knee_speed(q, seg, dt, knee_window_s)
    return {
        "success": bool(row.get("success")), "status": row.get("status"),
        "ee_err_mm": row.get("ee_err_world_mm_at_contact"), "mpjpe_l_mm": row.get("mpjpe_l_mm"),
        "handoff_step_rad": hs["at"], "handoff_knee_step_rad": hs["knee_at"], "handoff_window_step_rad": hs["window"],
        "n_boundaries": hs["n_boundaries"], "knee_speed_max": ks["max"], "knee_speed_handoff_max": ks["handoff_max"],
        "jerk_rms_robot_all": jm["all"]["jerk_rms_robot"], "jerk_rms_robot_legs": jm["legs"]["jerk_rms_robot"],
        "jerk_rms_robot_right_arm": jm["right_arm"]["jerk_rms_robot"], "jerk_rms_ref_all": jm["all"]["jerk_rms_ref"],
        "_q_ref": q_ref,
    }  # fmt: skip


METRICS = ("handoff_step_rad", "handoff_knee_step_rad", "handoff_window_step_rad", "knee_speed_max",
           "knee_speed_handoff_max", "jerk_rms_robot_all", "jerk_rms_robot_legs", "jerk_rms_robot_right_arm",
           "jerk_rms_ref_all", "ee_err_mm", "mpjpe_l_mm")  # fmt: skip


def _med(xs: list) -> float | None:
    a = np.asarray([x for x in xs if x is not None], float)
    a = a[np.isfinite(a)]
    return None if a.size == 0 else round(float(np.median(a)), 4)


def load_arm(path: Path, window_steps: int, knee_window_s: float) -> dict[tuple, dict]:
    """Rows of one run directory keyed by (cond, target, seed), with telemetry metrics where a run executed.

    Example:
        >>> import tempfile; d = Path(tempfile.mkdtemp()); _ = (d / "rows.jsonl").write_text(
        ...     json.dumps({"cond": "closed", "target": "t", "seed": 0, "status": "ERROR", "success": None}) + "\\n")
        >>> load_arm(d, 30, 0.5)[("closed", "t", 0)]["m"] is None
        True
    """
    out: dict[tuple, dict] = {}
    for line in (Path(path) / "rows.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = (r["cond"], r["target"], int(r["seed"]))
        rd = Path(path) / f"{r['cond']}_{r['target']}_s{r['seed']}"
        out[key] = {"row": r, "m": run_metrics(rd, r, window_steps, knee_window_s)}
    return out


def summarize(arms: dict[str, dict[tuple, dict]], baseline: str) -> dict[str, Any]:
    """Per loop condition and setting: counts and medians; per non-baseline setting: paired differences vs ``baseline``.

    Example:
        >>> m = lambda s: {"success": True, "_q_ref": np.zeros((3, 29)), **{k: s for k in METRICS}}
        >>> arms = {"off": {("closed", "t", i): {"row": {}, "m": m(0.2)} for i in range(3)},
        ...         "ref": {("closed", "t", i): {"row": {}, "m": m(0.0)} for i in range(3)}}
        >>> s = summarize(arms, "off")["closed"]
        >>> s["arms"]["ref"]["success"], s["vs_baseline"]["ref"]["handoff_step_rad"]["median_diff"]
        ('3/3', -0.2)
    """
    out: dict[str, Any] = {}
    conds = sorted({k[0] for a in arms.values() for k in a})
    for cond in conds:
        keys = sorted(k for k in arms[baseline] if k[0] == cond)
        res: dict[str, Any] = {"arms": {}, "vs_baseline": {}}
        for name, runs in arms.items():
            ex = [runs[k]["m"] for k in keys if k in runs and runs[k]["m"] is not None]
            res["arms"][name] = {"n_planned": len(keys), "n_executed": len(ex),
                                 "success": f"{sum(m['success'] for m in ex)}/{len(ex)}",
                                 **{f"median_{k}": _med([m[k] for m in ex]) for k in METRICS}}  # fmt: skip
        for name, runs in arms.items():
            if name == baseline:
                continue
            both = [k for k in keys if k in runs and runs[k]["m"] is not None and arms[baseline][k]["m"] is not None]
            d: dict[str, Any] = {"n_pairs": len(both)}
            for met in METRICS:
                a = [np.nan if arms[baseline][k]["m"][met] is None else arms[baseline][k]["m"][met] for k in both]
                b = [np.nan if runs[k]["m"][met] is None else runs[k]["m"][met] for k in both]
                pc = paired_compare(a, b) if both else {}
                d[met] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in pc.items()
                          if k in ("n_pairs", "median_diff", "median_ci", "mean_diff", "wilcoxon_p")}  # fmt: skip
                if "median_ci" in d[met]:
                    d[met]["median_ci"] = [round(float(x), 4) for x in d[met]["median_ci"]]
            sb = [arms[baseline][k]["m"]["success"] for k in both]
            sa = [runs[k]["m"]["success"] for k in both]
            d["success_transitions"] = {"both": sum(x and y for x, y in zip(sb, sa)),
                                        "baseline_only": sum(x and not y for x, y in zip(sb, sa)),
                                        "setting_only": sum(y and not x for x, y in zip(sb, sa)),
                                        "neither": sum(not x and not y for x, y in zip(sb, sa))}  # fmt: skip
            diffs = []
            for k in both:
                qa, qb = arms[baseline][k]["m"]["_q_ref"], runs[k]["m"]["_q_ref"]
                n = min(len(qa), len(qb))
                diffs.append(float(np.abs(qa[:n] - qb[:n]).max()) if len(qa) == len(qb) else float("inf"))
            d["q_ref_max_abs_diff_rad"] = {"median": _med(diffs), "max": max(diffs) if diffs else None,
                                           "identical_runs": sum(x == 0.0 for x in diffs)}  # fmt: skip
            res["vs_baseline"][name] = d
        out[cond] = res
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", required=True, help="name=dir (dir may contain {sc} for the scenario)")
    ap.add_argument("--scenarios", nargs="+", default=["stand"])
    ap.add_argument("--baseline", default="off")
    ap.add_argument("--window-steps", type=int, default=30)
    ap.add_argument("--knee-window-s", type=float, default=0.5)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    spec = dict(x.split("=", 1) for x in a.runs)
    result: dict[str, Any] = {"settings": spec, "baseline": a.baseline, "window_steps": a.window_steps,
                              "knee_window_s": a.knee_window_s, "scenarios": {}}  # fmt: skip
    for sc in a.scenarios:
        arms = {n: load_arm(ROOT / d.format(sc=sc), a.window_steps, a.knee_window_s) for n, d in spec.items()}
        result["scenarios"][sc] = summarize(arms, a.baseline)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1, default=str))
    for sc, by_cond in result["scenarios"].items():
        for cond, r in by_cond.items():
            print(f"{sc} {cond}: " + "  ".join(f"{n} {v['success']}" for n, v in r["arms"].items()))
    print(f"wrote {a.out.relative_to(ROOT) if a.out.is_absolute() else a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
