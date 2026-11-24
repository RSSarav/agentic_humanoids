#!/usr/bin/env python3
"""Run the 043 validator over shipped / regenerated DreamControl folders (issue 043, evidence for the spec table).

Uses a test-local loader (``load_dc_pkl`` + name-based 27->29 map) so it does not depend on the importer's
CanonicalMotion path; length-mismatched files are reported as SHAPE. Limits: the DC URDF (as in dreamcontrol.md
9.6) or the MJCF (``--limits mjcf``). Run in the trajgen env:

    JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/adapter/validate_shipped.py \\
        --root submodules/DreamControl/TrajGen/sample --out runs/validate_shipped/shipped
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agentic_humanoids.adapter.import_dc import load_dc_pkl  # noqa: E402
from agentic_humanoids.adapter.joint_map import map_27_to_29  # noqa: E402
from agentic_humanoids.adapter.validate import validate_arrays  # noqa: E402

DEFAULT = ["Button_Press_sim2", "Pick_sim2", "Kick_sim2", "Sit_sim2", "Ground_Pick_sim2", "Ground_Pick_Top_sim2",
           "Pick_Place_sim2", "Open_Drawer_sim2", "Open_Dishwasher_sim2", "Open_Door_sim2", "Punch_sim2",
           "Jump_sim2", "Bimanual_Pick_sim2", "Punch_real2"]  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folders", nargs="*", default=DEFAULT)
    ap.add_argument("--limits", default="urdf")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, per_joint, per_folder = [], defaultdict(lambda: [0, 0.0]), {}
    for fol in a.folders:
        d = Path(a.root) / fol
        if not d.is_dir():
            continue
        files = sorted(d.glob("*.pkl"))
        n_files = n_pass = n_shape = 0
        for f in files:
            try:
                raw = load_dc_pkl(f)
                gp, j27 = raw["global_pose"], raw["joints"]
                gpos = raw["global_position"]
                if not (len(gp) == len(j27) == len(gpos)):
                    n_files += 1
                    n_shape += 1
                    rows.append([fol, f.name, "SHAPE", "", f"len {len(gp)}/{len(j27)}/{len(gpos)}"])
                    # the kinematic checks are still meaningful on the common prefix
                    t = min(len(gp), len(j27))
                    gp, j27 = gp[:t], j27[:t]
                q29 = map_27_to_29(j27.astype(np.float32))
                rep = validate_arrays(q29, gp[:, 4:7], gp[:, :4], 20.0, limits=a.limits)
                n_files += 0 if n_shape and rows[-1][1] == f.name else 1
                n_pass += int(rep.passed)
                for i in rep.errors + rep.warnings:
                    if i.code == "JOINT_LIMIT" and i.severity == "error":
                        k = (fol, i.joints[0])
                        per_joint[k][0] += 1
                        per_joint[k][1] = max(per_joint[k][1], i.max_value)
                    if i.severity == "error":
                        rows.append([fol, f.name, i.code, ",".join(i.joints), f"{i.max_value}"])
            except Exception as e:  # noqa: BLE001
                rows.append([fol, f.name, "LOAD_ERROR", "", str(e)[:80]])
        per_folder[fol] = {
            "files": len(files),
            "pass_no_errors": n_pass,
            "length_mismatch": n_shape,
        }
        print(
            f"{fol}: {len(files)} files, {n_pass} without errors, {n_shape} length-mismatch",
            flush=True,
        )
    with open(out / "flags.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["folder", "file", "code", "joints", "value"])
        w.writerows(rows)
    lines = ["| Folder | Joint | Files | Max violation (rad) |", "|---|---|---|---|"]
    for (fol, j), (n, mx) in sorted(per_joint.items()):
        lines.append(f"| {fol} | {j} | {n} | {mx:.3f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(
        json.dumps(
            {
                "per_folder": per_folder,
                "joint_limit_errors": {f"{k[0]}|{k[1]}": v for k, v in per_joint.items()},
            },
            indent=1,
        )
    )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
