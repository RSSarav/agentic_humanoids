#!/usr/bin/env python
"""M14 generation probe (API-1 only, no Isaac): the new data-only skills x seeds x hint maps through the library
``generate_motion`` with warm models, one JSON row per request.

Per request: state, error, number of candidates, adapter-valid candidates (``validation_passed``), API-1-valid
(not gated), rejection reasons, pre-IK and post-IK contact error of every candidate, the hint and the generation time.
The hint maps compared for the target skills are ``hint_frame.per_skill.<skill>`` overrides (``--maps``): ``identity``
(robot_base metres as HumanML3D metres) and ``s132`` (x 1.32 = SMPL 1.74 m / G1 1.32 m). Targets: ``probe`` section of
``configs/orchestrator_m14_skills.yaml`` (robot_base, nominal stances of the Isaac run).

Usage (trajgen env, one GPU):
    scripts/remote/clifford/run_job.sh 3 logs/m14_probe.log env PYTHONPATH=src .envs/trajgen/bin/python \\
        scripts/motiongen/m14_probe.py --out runs/motiongen/m14_probe/v1

Example output line:
    {"skill": "punch", "map": "s132", "seed": 0, "state": "SUCCEEDED", "n_valid": 5, "n_adapter_valid": 8, ...}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))

MAPS = {"identity": {"profile": "identity", "scale_xy": 1.0, "scale_z": 1.0, "offset_xyz": [0.0, 0.0, 0.0]},
        "s132": {"profile": "identity", "scale_xy": 1.32, "scale_z": 1.32, "offset_xyz": [0.0, 0.0, 0.0]}}


def row_of(skill: str, mp: str | None, seed: int, target, res, wall_s: float) -> dict:
    """One probe row from a MotionResult.

    Example:
        >>> from types import SimpleNamespace as N
        >>> r = N(state=N(value="FAILED"), error=N(code=N(value="NO_FEASIBLE_CANDIDATE")), candidates=[], selected_index=None,
        ...       provenance=N(extra={}))
        >>> row_of("squat", None, 0, None, r, 1.0)["n_valid"]
        0
    """
    cands = []
    for c in res.candidates:
        m = c.metrics or {}
        cands.append({"index": c.index, "valid": c.valid, "reasons": c.rejection_reasons,
                      "adapter_valid": m.get("validation_passed"), "validation_errors": m.get("validation_errors"),
                      "pre_ik_mm": None if m.get("contact_error_pre_ik_m") is None else round(1000 * m["contact_error_pre_ik_m"], 1),
                      "post_ik_mm": c.ee_error_mm, "ik": (m.get("ik") or {}).get("status")})  # fmt: skip
    ex = res.provenance.extra or {}
    return {"skill": skill, "map": mp, "seed": seed, "target_rb": target, "state": res.state.value,
            "error": None if res.error is None else res.error.code.value, "n": len(cands),
            "n_valid": sum(bool(c["valid"]) for c in cands), "n_adapter_valid": sum(bool(c["adapter_valid"]) for c in cands),
            "selected": res.selected_index, "hint": ex.get("hint"), "candidates": cands, "wall_s": round(wall_s, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--skills", nargs="*", default=["squat", "punch", "press_table", "place_generated"])
    ap.add_argument("--maps", nargs="*", default=list(MAPS))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args()
    os.chdir(REPO)
    import yaml

    from agentic_humanoids.motiongen.api import generate_motion, load_models

    probe = yaml.safe_load((REPO / "configs/orchestrator_m14_skills.yaml").read_text())["probe"]
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    models = load_models()
    print(json.dumps({"event": "loaded", "s": round(time.time() - t0, 1)}), flush=True)
    f = (out / "rows.jsonl").open("a")
    for sk in a.skills:
        tgt = probe["targets_rb"].get(sk)
        for mp in (a.maps if tgt is not None else [None]):
            cfg = {"hint_frame": {"per_skill": {sk: MAPS[mp]}}} if mp else None
            for s in a.seeds:
                req = {"request_id": f"m14p_{sk}_{mp}_s{s}", "skill_id": sk, "seed": s, "num_candidates": a.k,
                       "options": {"mode": "live", "out_dir": str(out / "requests")}}
                if tgt is not None:
                    req["target"] = {"position": tgt, "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}}
                t1 = time.time()
                res = generate_motion(req, models=models, cfg=cfg)
                row = row_of(sk, mp, s, tgt, res, time.time() - t1)
                f.write(json.dumps(row, default=str) + "\n")
                f.flush()
                print(json.dumps({k: v for k, v in row.items() if k != "candidates"}, default=str), flush=True)
    f.close()
    print(json.dumps({"event": "done", "s": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
