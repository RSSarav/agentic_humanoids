#!/usr/bin/env python3
"""Positive control for the SMPL-encoder path (E6 / issue 148): SONIC's OWN paired sample (robot clip + SMPL record,
``sample_data/{robot,smpl}_filtered/walk_forward_amateur_001__A001.pkl``), tracked through our tracker in three ways:

  * ``g1``          : g1 encoder (mode 0) on the robot clip                                  (baseline)
  * ``smpl_native`` : SMPL encoder fed SONIC's stored SMPL record                            (tests the tracker's SMPL injection)
  * ``smpl_conv``   : SMPL encoder fed our converter's output from the stored joint POSITIONS (tests adapter.smpl_converter in sim)

If ``smpl_native`` tracks like ``g1``, the tracker passes SMPL data the way SONIC expects; ``smpl_conv`` then isolates
what the converter loses (twist, thumb tips). One SONIC process per encoder; DR off; seed from configs/tracking_studies.yaml.

    scripts/remote/clifford/run_job.sh 1 logs/smpl_positive_control.log .envs/sonic/bin/python \
        scripts/tracking/smpl_positive_control.py --encoder g1
    scripts/remote/clifford/run_job.sh 1 logs/smpl_positive_control_smpl.log .envs/sonic/bin/python \
        scripts/tracking/smpl_positive_control.py --encoder smpl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
SAMPLE = "walk_forward_amateur_001__A001"


def inputs(seconds: float) -> tuple[dict, dict, dict]:
    import joblib

    from agentic_humanoids.adapter.smpl_converter import human_to_sonic_smpl
    from agentic_humanoids.tracking.native import load_motion
    from agentic_humanoids.tracking.reference import resample_reference

    base = REPO / "submodules/GR00T-WholeBodyControl/sample_data"
    m = load_motion(str(base / "robot_filtered/210531" / f"{SAMPLE}.pkl"), SAMPLE)
    r = resample_reference(m["q"], m["root_pos"], m["root_quat"], m["fps"])        # 30 -> 50 Hz (SMPL record is 50 Hz)
    n = int(round(seconds * 50)) + 1
    robot = {"q": r.q[:n], "root_pos": r.root_pos[:n], "root_quat": r.root_quat[:n], "fps": 50.0, "ground_fix_m": 0.0}
    d = joblib.load(str(base / "smpl_filtered" / f"{SAMPLE}.pkl"))
    native = {"pose_aa": np.asarray(d["pose_aa"][:n], np.float64), "smpl_joints": np.asarray(d["smpl_joints"][:n], np.float64),
              "transl": np.asarray(d["transl"][:n], np.float64), "fps": 50.0}
    conv = human_to_sonic_smpl(np.asarray(d["smpl_joints"][:n, :22], np.float64), 50.0)
    return robot, native, conv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--encoder", choices=["g1", "smpl"], required=True)
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--out", default="runs/retarget_studies/positive_control")
    a = ap.parse_args()
    from agentic_humanoids.common.config import load_config_dict
    from agentic_humanoids.eval.metrics import evaluate_run, flatten_metrics
    from agentic_humanoids.eval.telemetry import load_telemetry
    from agentic_humanoids.tracking.config import TrackerConfig
    from agentic_humanoids.tracking.sonic_tracker import SonicTracker

    seed = int(load_config_dict("tracking_studies")["sim_seed"])
    robot, native, conv = inputs(a.seconds)
    tr = SonicTracker(TrackerConfig.load(overrides={"domain_randomization": False, "use_encoder": a.encoder, "seed": seed}))
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    cases = {"g1": [("g1", None)], "smpl": [("smpl_native", native), ("smpl_conv", conv)]}[a.encoder]
    for name, smpl in cases:
        t0 = time.time()
        ref = dict(robot, name=name)
        if smpl is not None:
            ref["smpl"] = smpl
        tr.reset(seed=seed, reference=ref)
        st = tr.run_until_ref_done(max_s=a.seconds + 10.0)
        tel_p = out / f"{name}.npz"
        tr.save_telemetry(str(tel_p), meta={"study": "smpl_positive_control", "case": name})
        row = flatten_metrics(evaluate_run(load_telemetry(tel_p)))
        rec = {"case": name, "encoder": a.encoder, "sample": SAMPLE, "seconds": a.seconds, "status": st.get("status"),
               "terminated": bool(st.get("terminated")), "steps": int(st.get("steps", 0) or 0),
               "sim_time_s": float(st.get("time_s", 0.0) or 0.0), "mpjpe_l_mm": row.get("mpjpe_l_mm"),
               "mpjpe_g_mm": row.get("mpjpe_g_mm"), "fell_090": int(row.get("fell_int", 0)), "wall_s": time.time() - t0}  # fmt: skip
        (out / f"{name}.json").write_text(json.dumps(rec, indent=1))
        print(json.dumps(rec), flush=True)
    tr.close()


if __name__ == "__main__":
    main()
