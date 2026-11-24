#!/usr/bin/env python3
"""Send ONE API-1 ``generate_motion`` request (stand-in-place button press) and print a compact JSON summary.

Transports: ``library`` = in-process ``motiongen.api.generate_motion`` (sonic env: ``bank_only`` / ``cache_first`` only,
CPU, well under a second); ``http`` = the localhost API-1 job service (``services/motiongen_server/start_server.sh``),
any mode incl. ``live`` DreamControl diffusion (best-of-K, minutes). No GPU is used by this process.

Run:
    .envs/sonic/bin/python scripts/demo_e2e/api1_request.py --transport library --mode bank_only --target 0.30 -0.20 1.0
    .envs/sonic/bin/python scripts/demo_e2e/api1_request.py --transport http --url http://127.0.0.1:8799 --mode live --k 8 \
        --target 0.30 -0.20 1.0 --json-out runs/demo/e2e/<stamp>/api1_warmup.json
Output (one JSON line), e.g.:
    {"state": "SUCCEEDED", "source": "bank", "selected_index": 0, "wall_s": 0.4, "n_candidates": 1, "valid": 1,
     "selected_err_mm": 3.1, "motion_path": "runs/motiongen/...", "error": null}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def summarize(res: Any, wall_s: float) -> dict:
    """Compact summary of a ``MotionResult`` (state, source, selected candidate, per-candidate errors, stage timings).

    >>> from agentic_humanoids.schemas.api import MotionResult
    >>> summarize(MotionResult(request_id="r", state="FAILED", error={"code": "TARGET_UNREACHABLE", "message": "x"}), 0.1)["error"]
    'TARGET_UNREACHABLE'
    """
    cands = list(getattr(res, "candidates", None) or [])
    sel = getattr(res, "selected_index", None)
    extra = (getattr(res, "provenance", None) and res.provenance.extra) or {}
    by = {int(c.index): c for c in cands}
    pre = [(c.metrics or {}).get("contact_error_pre_ik_m") for c in cands]
    return {"state": getattr(res.state, "value", str(res.state)), "source": extra.get("source"), "selected_index": sel,
            "wall_s": round(wall_s, 2), "n_candidates": len(cands), "valid": sum(1 for c in cands if c.valid),
            "selected_err_mm": by[sel].ee_error_mm if sel in by else None,
            "selected_pre_ik_err_mm": (round(1000 * pre[[int(c.index) for c in cands].index(sel)], 1)
                                       if sel in by and pre[[int(c.index) for c in cands].index(sel)] is not None else None),
            "candidates": [{"i": int(c.index), "valid": c.valid, "score": None if c.score is None else round(float(c.score), 4),
                            "err_mm": c.ee_error_mm, "pre_ik_mm": None if p is None else round(1000 * p, 1),
                            "reasons": list(c.rejection_reasons or [])} for c, p in zip(cands, pre)],
            "stage_timings_s": {k: round(float(v), 2) for k, v in (extra.get("stage_timings") or {}).items() if isinstance(v, (int, float))},
            "motion_path": getattr(res, "motion_path", None),
            "error": None if getattr(res, "error", None) is None else res.error.code.value}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--transport", choices=["library", "http"], default="http")
    ap.add_argument("--url", default="http://127.0.0.1:8799")
    ap.add_argument("--mode", default="live", choices=["live", "cache_first", "bank_only"])
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target", nargs=3, type=float, default=[0.30, -0.20, 1.0], help="hand hint, robot_base (m)")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args(argv)
    req = {"skill_id": "press_button_stand", "seed": a.seed, "num_candidates": a.k, "options": {"mode": a.mode},
           "target": {"position": list(a.target), "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]}}}  # fmt: skip
    if a.transport == "http":
        from agentic_humanoids.motiongen.service.client import MotionGenClient

        client: Any = MotionGenClient(a.url)
    else:
        from agentic_humanoids.orchestrator.sources import LibraryApi1Client

        client = LibraryApi1Client()
    t0 = time.time()
    res = client.generate_motion(req, timeout_s=1500.0)
    s = summarize(res, time.time() - t0)
    s |= {"transport": a.transport, "mode": a.mode, "k": a.k, "target": list(a.target)}
    if a.json_out:
        p = Path(a.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"summary": s, "result": res.model_dump(mode="json")}, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k != "candidates"}))
    return 0 if s["state"] == "SUCCEEDED" else 1


if __name__ == "__main__":
    sys.exit(main())
