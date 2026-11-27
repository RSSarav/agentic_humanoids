"""Telemetry metrics of one API-2 run directory (088 tracking, 089 hand at contact, 090 stability, 091 jitter, press-contact
stability), as ``tel_``-prefixed columns, plus the unprefixed columns the experiment configs name (:data:`UNPREFIXED`: H3's
``jitter_rms_jerk`` and ``ref_max_joint_speed_rad_s``).

API-2 writes ``<run>/orchestrator/telemetry.npz`` (:mod:`.telemetry` layout ``api2``). The execute-skill backend calls
:func:`run_telemetry_metrics` right after each run; the analysis calls :func:`enrich_rows`, which fills the same columns
offline (read-only) for runs recorded before the loader knew the layout (their ``tel_enrich_error`` is replaced and the
fix is recorded as ``tel_source: analysis``).

Contact step = API-2's ``metrics.contact_step`` (a recorder row index), hand = ``orchestrator/plan.json`` ``side``
(else the eval provenance's ``true_target_ee.side``, else ``right``). Press thresholds come from
``configs/experiments/press_verify.yaml`` (``press_threshold_m``, ``force_threshold_n``).

The tracking columns are pelvis-frame variants of 088. The recorder has no reference root, so the reference is posed at
the robot's measured pelvis pose (:func:`.metrics.telemetry_row`). As a result ``tel_mpjpe_l_mm`` leaves out the pelvis
orientation error and counts the tracker's lead-in / end-hold rows. API-2's own ``mpjpe_l_mm`` in the same row is SONIC's
``mpjpe_l`` and is the column the reports use; the eval README "Definitions" gives both definitions and their gap.

Example:
    >>> import tempfile, numpy as np
    >>> from agentic_humanoids.eval.telemetry import synthetic_api2_arrays
    >>> run = Path(tempfile.mkdtemp()) / "B__z1.00_y-0.20_d0.30__g0__dron"; (run / "orchestrator").mkdir(parents=True)
    >>> np.savez(run / "orchestrator" / "telemetry.npz", **synthetic_api2_arrays(T=60))
    >>> m = run_telemetry_metrics(run, contact_step=30)
    >>> m["tel_telemetry_layout"], m["tel_mpjpe_l_mm"], m["tel_press_episodes"], m["jitter_rms_jerk"] == m["tel_jitter_rms_jerk"]
    ('api2', 0.0, 1, True)
    >>> m["ref_max_joint_speed_rad_s"] == m["tel_ref_max_joint_speed_rad_s"] is not None
    True
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

__all__ = ["TELEMETRY_REL", "UNPREFIXED", "telemetry_file", "run_telemetry_metrics", "enrich_rows"]

#: Where API-2 writes its recorder inside a run directory.
TELEMETRY_REL = "orchestrator/telemetry.npz"
#: tel_ columns also exposed without the prefix when the run has no such column: every telemetry-only metric that an
#: experiment config (configs/experiments/E*.yaml metrics) names, so the analysis finds it under that name.
UNPREFIXED = ("jitter_rms_jerk", "ref_max_joint_speed_rad_s")


def telemetry_file(run_dir: str | Path) -> Path | None:
    """API-2's telemetry file of a run directory, or None.

    Example:
        >>> telemetry_file("/nonexistent_run") is None
        True
    """
    f = Path(run_dir) / TELEMETRY_REL
    return f if f.is_file() else None


def _read(p: Path) -> dict[str, Any]:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def _side(run_dir: Path) -> str:
    s = _read(run_dir / "orchestrator" / "plan.json").get("side")
    if s in ("left", "right"):
        return s
    s = ((_read(run_dir / "result.json").get("eval_provenance") or {}).get("true_target_ee") or {}).get("side")
    return s if s in ("left", "right") else "right"


def run_telemetry_metrics(run_dir: str | Path, *, contact_step: int | None = None, side: str | None = None,
                          telemetry_path: str | Path | None = None) -> dict[str, Any]:  # fmt: skip
    """``tel_*`` metrics of one run (see module doc); ``{"tel_enrich_error": ...}`` when there is no usable telemetry.

    ``contact_step`` / ``side`` default to the run's ``result.json`` metrics and ``orchestrator/plan.json``.

    Example:
        >>> run_telemetry_metrics("/nonexistent_run")
        {'tel_enrich_error': 'no orchestrator/telemetry.npz'}
    """
    rd = Path(run_dir)
    f = Path(telemetry_path) if telemetry_path else telemetry_file(rd)
    if f is None or not f.is_file():
        return {"tel_enrich_error": f"no {TELEMETRY_REL}"}
    try:
        from .metrics import telemetry_row
        from .press_verify import load_press_verify_config
        from .telemetry import load_telemetry

        if contact_step is None:
            cs = ((_read(rd / "result.json").get("metrics")) or {}).get("contact_step")
            contact_step = None if cs is None else int(cs)
        pv = load_press_verify_config()
        row = telemetry_row(load_telemetry(f), contact_step, side=side or _side(rd), press_threshold_m=pv.press_threshold_m,
                            force_threshold_n=pv.force_threshold_n)  # fmt: skip
    except Exception as e:  # noqa: BLE001 - enrichment is best-effort; API-2's own metrics stay authoritative
        return {"tel_enrich_error": f"{type(e).__name__}: {e}"[:300]}
    out: dict[str, Any] = {f"tel_{k}": v for k, v in row.items() if isinstance(v, (int, float, bool, str)) or v is None}
    for k in UNPREFIXED:
        out[k] = out.get(f"tel_{k}")
    return out


def enrich_rows(rows: list[dict], exp_dir: str | Path) -> list[dict]:
    """Fill the telemetry columns of every completed row that lacks them (``tel_telemetry_layout`` absent), read-only.

    Rows that already carry the columns keep them; only a missing :data:`UNPREFIXED` column is copied from its ``tel_`` twin
    (a run recorded before that name joined :data:`UNPREFIXED`). An unprefixed column a row already has (e.g. a stub's
    ``jitter_rms_jerk``) is never overwritten. ``tel_source`` = ``run`` (computed by the worker) or ``analysis``.

    Example:
        >>> enrich_rows([{"run_id": "x", "run_status": "ok"}], "/nonexistent")[0]["tel_enrich_error"]
        'no orchestrator/telemetry.npz'
        >>> enrich_rows([{"run_id": "x", "run_status": "ok", "tel_telemetry_layout": "api2",
        ...               "tel_ref_max_joint_speed_rad_s": 2.5}], "/nonexistent")[0]["ref_max_joint_speed_rad_s"]
        2.5
    """
    ed = Path(exp_dir)
    out = []
    for r in rows:
        x = dict(r)
        if r.get("run_status") in ("ok", "error") and r.get("run_id") and r.get("tel_telemetry_layout") is None:
            cs = r.get("contact_step")
            m = run_telemetry_metrics(ed / str(r["run_id"]), contact_step=None if cs is None else int(cs))
            if "tel_enrich_error" not in m:
                x.pop("tel_enrich_error", None)
                m["tel_source"] = "analysis"
            elif r.get("tel_enrich_error"):
                m = {"tel_enrich_error": r["tel_enrich_error"]}
            for k, v in m.items():
                if k in UNPREFIXED and x.get(k) is not None:
                    continue
                x[k] = v
        elif r.get("tel_telemetry_layout") is not None:
            x.setdefault("tel_source", "run")
            for k in UNPREFIXED:
                if x.get(k) is None and x.get(f"tel_{k}") is not None:
                    x[k] = x[f"tel_{k}"]
        out.append(x)
    return out
