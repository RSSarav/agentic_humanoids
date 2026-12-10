#!/usr/bin/env python
"""Phase-1 check of the articulated Dex3 hands (tracking ``hand_model: dex3``) against SONIC's fixed-finger asset.

One Isaac process per hand model. The robot stands (``--stand-s``), then tracks every pick clip of the pick bank given
with ``--clips`` (chained, no reset), holding ``--hold-s`` after each; with ``dex3`` both hands close during the hold
after the first clip and open again after the second. Per phase it records SONIC's status, fall, MPJPE (14 tracked
bodies, mm), pelvis height range and, with dex3, the finger angles reached vs the PD targets (an empty hand closes
fully). Compare the two ``result.json`` files: the finger joints must not change body tracking.

Also the sim sanity check of the Inspire hands (``--hand-model inspire``: grafted asset, 24 PD finger joints, heavier
hands; needs ``scripts/setup/fetch_inspire_hand.sh`` once): compare against ``fixed`` the same way.

Usage (GPU, sonic env, clifford; one run per hand model):
    scripts/remote/clifford/run_job.sh 0 logs/dex3_probe_fixed.log env PYTHONPATH=src AH_ROOT=$PWD .envs/sonic/bin/python \
        scripts/sim/dex3_hand_probe.py --hand-model fixed --out runs/sim/dex3_probe/fixed
    scripts/remote/clifford/run_job.sh 1 logs/dex3_probe_dex3.log env PYTHONPATH=src AH_ROOT=$PWD .envs/sonic/bin/python \
        scripts/sim/dex3_hand_probe.py --hand-model dex3 --out runs/sim/dex3_probe/dex3

Example output (result.json, abridged):
    {"hand_model": "dex3", "n_joints": 43, "phases": [{"name": "stand", "status": "ok", "mpjpe_l_mm": 12.1, ...}, ...]}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def bank_clips(n: int) -> list[Path]:
    """First ``n`` stand-variant clips of the pick bank (``runs/motiongen/bank_pick/v1``).

    Example (needs the host-local bank)::

        bank_clips(2)[0].suffix      # '.npz'
    """
    root = REPO / "runs" / "motiongen" / "bank_pick" / "v1"
    ent = json.loads((root / "index.json").read_text())["entries"]
    ent = [e for e in ent if e.get("variant") == "stand"] or ent
    return [root / e["path"] for e in ent[:n]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hand-model", choices=["fixed", "dex3", "inspire"], default="dex3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clips", type=int, default=2)
    ap.add_argument("--stand-s", type=float, default=5.0)
    ap.add_argument("--hold-s", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from agentic_humanoids.schemas import load_npz
    from agentic_humanoids.tracking import SonicTracker, TrackerConfig

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tr = SonicTracker(TrackerConfig.load(overrides={"hand_model": args.hand_model}))
    res: dict = {"hand_model": args.hand_model, "n_joints": len(tr.joint_names_il), "joint_names_il": tr.joint_names_il,
                 "hand_patch": getattr(tr, "hand_patch", {}), "launch_s": round(tr.launch_seconds, 1), "phases": []}
    tr.reset(seed=args.seed)

    def record(name: str, summ: dict, z: list[float], extra: dict | None = None) -> None:
        row = {"name": name, "status": summ.get("status"), "mpjpe_l_mm": summ.get("mpjpe_l_mm"),
               "pelvis_drift_m": summ.get("pelvis_drift_m"), "steps": summ.get("steps"),
               "pelvis_z_min": round(float(min(z)), 4) if z else None, "pelvis_z_max": round(float(max(z)), 4) if z else None}
        res["phases"].append(row | (extra or {}))
        print(json.dumps(res["phases"][-1]), flush=True)

    z: list[float] = []
    tr.add_step_callback(lambda t, row: z.append(float(np.asarray(row["robot_root_pos"])[2])))
    from agentic_humanoids.schemas import CanonicalMotion

    s = tr.execute(CanonicalMotion.standing(int(args.stand_s * 20) + 1, fps=20.0), name="stand", extra_hold_s=0.0)
    record("stand", s, z)
    for i, p in enumerate(bank_clips(args.clips)):
        z.clear()
        s = tr.execute(load_npz(p), name=f"clip{i}", extra_hold_s=0.5)
        record(f"clip{i}:{p.stem}", s, z)
        if s.get("status") != "ok":
            break
        z.clear()
        extra = {}
        if tr.hands is not None:
            for side in ("left", "right"):
                tr.hands.set(side, 1.0 if i == 0 else 0.0)
        tr.step(int(args.hold_s * 50))
        if tr.hands is not None:
            extra = {f"{sd}_q": np.round(tr.hands.q(sd), 3).tolist() for sd in ("left", "right")}
            extra |= {f"{sd}_target": np.round(tr.hands.target(sd), 3).tolist() for sd in ("left", "right")}
            extra["max_abs_err_rad"] = round(float(max(np.abs(tr.hands.q(sd) - tr.hands.target(sd)).max() for sd in ("left", "right"))), 4)
        st = tr.robot_state()
        record(f"hold{i}_{'close' if i == 0 else 'open'}", {"status": "fell" if st["root_pos"][2] < 0.45 else "ok"}, z, extra)
    tr.save_telemetry(str(out / "telemetry.npz"))
    (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
    print(f"wrote {out / 'result.json'}", flush=True)
    tr.close()
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
