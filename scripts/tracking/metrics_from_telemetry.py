#!/usr/bin/env python3
"""Issue 056 acceptance demo: compute the M4 metrics of 088 (tracking), 089 (end effector) and 090 (fall / stability)
from a tracker telemetry file ALONE (``telemetry.npz`` + its ``.meta.json`` sidecar; no simulator, CPU only).

The file is read by eval's own loader (``eval.telemetry.load_telemetry``, foundation ``telemetry/1`` layout) and scored
by ``eval.metrics.evaluate_run``.  Everything else the metrics need comes from the file: the contact row from the
segment table (``contact_lib_frame`` of the chosen segment), the button target and press direction from the meta
button pose, and the hand marker offset (``rubber_hand``) from the meta.

Usage (from the repo root, either env):

    .envs/sonic/bin/python scripts/tracking/metrics_from_telemetry.py runs/tracking/g2d/A/telemetry.npz --segment press
    .envs/sonic/bin/python scripts/tracking/metrics_from_telemetry.py runs/tracking/validation/guards_fall.npz

Prints one JSON object ``{file, segment, contact_row, tracking_088, ee_089, stability_090, telemetry_checks}``;
``--out`` also writes it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from agentic_humanoids.tracking.telemetry import load_telemetry as load_tracking  # noqa: E402
from agentic_humanoids.tracking.telemetry import validate_file  # noqa: E402

_TRACKING_KEYS = ("mpjpe_l_mm", "mpjpe_g_mm", "mpjpe_pa_mm", "n_frames")
_STABILITY_KEYS = ("fell", "fall_time_s", "min_pelvis_z_m", "max_tilt_deg", "tilt_available", "terminated_early",
                   "foot_slip_m", "unintended_steps")


def _round(v):
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_round(x) for x in v]
    if isinstance(v, np.generic):
        return _round(v.item())
    return v


def metrics_from_file(path: str, segment: str | None = None) -> dict:
    """088/089/090 metrics of one telemetry file (see module doc).

    Args:
        path: ``telemetry.npz`` written by ``SonicTracker.save_telemetry``.
        segment: segment name whose contact frame drives the 089 end-effector metrics (``None`` = the last segment
            that has a ``contact_lib_frame``; no such segment -> ``ee_089`` is ``None``).

    Example (CPU; files written by the tracker)::

        r = metrics_from_file("runs/tracking/g2d/A/telemetry.npz", "press")
        r["tracking_088"]["mpjpe_l_mm"] > 0, r["stability_090"]["fell"], r["ee_089"] is not None    # (True, False, True)
    """
    from agentic_humanoids.eval.metrics import evaluate_run
    from agentic_humanoids.eval.telemetry import load_telemetry as load_eval

    stem = path[:-4] if path.endswith(".npz") else path
    meta_p = Path(stem + ".meta.json")
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    raw = load_tracking(path)
    tel = load_eval(path)
    segs = [g for g in raw["segments"] if g.get("contact_lib_frame") is not None and not g.get("auto_hold")]
    if segment is not None:
        segs = [g for g in segs if g.get("name") == segment]
    seg = segs[-1] if segs else None
    row = None
    if seg is not None:
        hit = np.nonzero((raw["segment_id"] == seg["segment_id"]) & (raw["ref_idx"] >= seg["contact_lib_frame"]))[0]
        row = int(hit[0]) if len(hit) else None
    ee_kw: dict = {}
    side = "right"
    if seg is not None:
        side = "left" if str(seg.get("end_effector") or "right").startswith("left") else "right"
        off = (meta.get("rubber_hand_offset") or {}).get(side)
        if off is not None:
            ee_kw["hand_offset_wrist"] = off
        if meta.get("button"):
            yaw = float(meta["button"]["yaw"])
            ee_kw["target_world"] = meta["button"]["face_xyz"]
            ee_kw["press_normal"] = [float(np.cos(yaw)), float(np.sin(yaw)), 0.0]
    res = evaluate_run(tel, contact_frame=None if row is None else row + 1, side=side, **ee_kw)
    trk = res["tracking"]
    stab = res["stability"]
    return _round({
        "file": os.path.relpath(path, REPO) if os.path.isabs(path) else path,
        "segment": None if seg is None else seg.get("name"), "contact_row": row,
        "tracking_088": {k: trk[k] for k in _TRACKING_KEYS if k in trk} or trk,
        "ee_089": res["ee"],
        "stability_090": {k: stab[k] for k in _STABILITY_KEYS if k in stab} or stab,
        "telemetry_checks": validate_file(path),
    })


def main(argv: list[str] | None = None) -> dict:
    """CLI entry point (see module doc).

    Example::

        main(["runs/tracking/g2d/A/telemetry.npz", "--segment", "press"])["segment"]     # 'press'
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("telemetry")
    ap.add_argument("--segment", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    r = metrics_from_file(a.telemetry, a.segment)
    txt = json.dumps(r, indent=1, default=float)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt)
    print(txt)
    return r


if __name__ == "__main__":
    main()
