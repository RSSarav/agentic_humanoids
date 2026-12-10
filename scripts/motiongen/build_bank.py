#!/usr/bin/env python3
"""Issue 135: build the precomputed motion bank from a 049 benchmark run (any env with numpy; no GPU).

  .envs/sonic/bin/python scripts/motiongen/build_bank.py --from-bench runs/bench/generation/v1 --version v1

For every reachable cell the best SUCCEEDED request over seeds (lowest post-IK contact error, then lowest score) is
stored right-handed in robot_base under runs/motiongen/bank/<version>/ (index.json + entries/*.npz). Left-arm (y > 0)
results are mirrored back, so the bank holds each mirror pair once. Requests then use options.mode = "bank_only".
Entries are keyed ``<skill>:<bundle>`` (M2; the skill's default bundle in configs/motiongen/profiles.yaml) with the
bundle's adapter variant; banks built before M2 (key ``<skill>``) are still read, or re-key them with
scripts/tools/rekey_bank.py.
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--from-bench", nargs="+", required=True, help="one or more 049 run dirs (seed shards)")
ap.add_argument("--version", default="v1")
ap.add_argument("--root", default=None, help="bank root (default: configs/motiongen/motiongen.yaml bank.dir)")
a = ap.parse_args()

import numpy as np  # noqa: E402

from agentic_humanoids.motiongen.bench import read_rows  # noqa: E402
from agentic_humanoids.motiongen.cache import MotionBank  # noqa: E402
from agentic_humanoids.motiongen.config import load_config, repo_root, resolve_path  # noqa: E402
from agentic_humanoids.motiongen.convert import place_motion  # noqa: E402
from agentic_humanoids.motiongen.mirror import mirror_motion, mirror_point  # noqa: E402
from agentic_humanoids.motiongen.profiles import bundle_for  # noqa: E402
from agentic_humanoids.schemas import load_npz  # noqa: E402

cfg = load_config()
root = Path(a.root) if a.root else resolve_path(cfg["bank"]["dir"])
bank = MotionBank(root / a.version)
rows = [r for d in a.from_bench for r in read_rows(Path(d) / "results.csv") if r["state"] == "SUCCEEDED" and r["motion_path"]]
best: dict[tuple, dict] = {}
for r in rows:
    tgt = np.array([float(r["x"]), float(r["y"]), float(r["z"])])
    gen = mirror_point(tgt) if r["arm"] == "left" else tgt
    key = (r["skill_id"], *np.round(gen, 3))
    err = float(r["err_post_ik_sel_m"])
    if key not in best or err < best[key]["err"]:
        best[key] = {"row": r, "err": err, "gen": gen}
n = 0
for (skill, *_), b in sorted(best.items()):
    r = b["row"]
    p = Path(r["motion_path"])
    m = load_npz(p if p.is_absolute() else repo_root() / p)
    fpw = m.target.get("frame_pose_world", {"pos": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]})
    from agentic_humanoids.frames.pose import Pose  # noqa: E402

    inv = Pose(fpw["pos"], fpw["quat_wxyz"]).inverse()
    m = place_motion(m, inv.pos, inv.quat)                       # world -> robot_base
    if r["arm"] == "left":
        m = mirror_motion(m)
    bname, bundle = bundle_for(skill)
    bank.add(m, f"{skill}:{bname}", bundle.variant, b["gen"],
             {"source_request": r["request_id"], "seed": int(r["seed"]), "contact_error_m": b["err"],
              "source_runs": [Path(d).as_posix() for d in a.from_bench]})
    n += 1
p = bank.save()
print(json.dumps({"bank": str(Path(p).relative_to(repo_root())) if str(p).startswith(str(repo_root())) else str(p),
                  "entries": n}))
