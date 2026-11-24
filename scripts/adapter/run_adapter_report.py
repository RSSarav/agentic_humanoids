#!/usr/bin/env python3
"""Phase-1 / M2B adapter measurements (trajgen env). Writes ``runs/adapter/report/metrics.json``.

    JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/adapter/run_adapter_report.py

Everything in the results document comes from this JSON (plus ``sonic_loader.json`` from the sonic-env script):
bulk import of the regenerated DreamControl motions (Pick, Button_Press, Kick, Sit ``_sim2``), Open_Drawer length
mismatch rejection, FK equivalence, grounding offsets, resample / time-scale / blend numbers, repair demo.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts/adapter"))

import fk_equivalence as fe  # noqa: E402

from agentic_humanoids.adapter.blend import blend_from_state  # noqa: E402
from agentic_humanoids.adapter.fk import foot_sole_height  # noqa: E402
from agentic_humanoids.adapter.import_dc import import_dc_folder  # noqa: E402
from agentic_humanoids.adapter.resample import output_length, resample  # noqa: E402
from agentic_humanoids.adapter.root import reground  # noqa: E402
from agentic_humanoids.adapter.timescale import time_scale  # noqa: E402
from agentic_humanoids.adapter.validate import repair, validate  # noqa: E402
from agentic_humanoids.frames import quat_from_yaw  # noqa: E402
from agentic_humanoids.schemas import load_npz  # noqa: E402

SAMPLE = REPO / "runs/trajgen/baseline/TrajGen/sample"
OUT = REPO / "runs/adapter/report"
IMP = REPO / "runs/import_dc"
TASKS = ["Button_Press", "Pick", "Kick", "Sit"]
KIN_CODES = {
    "NAN_INF",
    "SHAPE",
    "JOINT_LIMIT",
    "JOINT_VEL",
    "JOINT_ACC",
    "ROOT_SPEED",
    "JUMP",
    "QUAT_FLIP",
    "DURATION",
}


def pct(a, q=(0, 50, 100)):
    return [float(x) for x in np.percentile(a, q)] if len(a) else []


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    res: dict = {"tasks": {}}
    t0 = time.time()
    for task in TASKS:
        rows = import_dc_folder(SAMPLE / f"{task}_sim2", IMP / task, task=task)
        ok = [r for r in rows if r["status"] == "ok"]
        errs = np.array([r["tag_error_mm"] for r in ok])
        codes_e, codes_w, pen, f0, kin_pass, skate = Counter(), Counter(), [], [], 0, []
        offs = []
        for r in ok:
            m = load_npz(IMP / task / (Path(r["file"]).stem + ".npz"))
            v = m.validation
            ce = {e["code"] for e in v["errors"]}
            for c in ce:
                codes_e[c] += 1
            for c in {w["code"] for w in v["warnings"]}:
                codes_w[c] += 1
            kin_pass += int(not (ce & KIN_CODES))
            pen.append(v["stats"]["contact"]["penetration_m"])
            skate.append(v["stats"]["contact"]["max_skate_m"])
            h = foot_sole_height(m.q[:1], m.root_pos[:1], m.root_quat[:1])
            f0.append(float(min(h["left"][0], h["right"][0])))
            un = m.copy(root_pos=m.root_pos - np.array([0, 0, 0.035], np.float32), provenance={})
            offs.append([reground(un, "sole", frames=slice(0, 10)).provenance["grounded"]["offset_m"],
                         reground(un, "sole").provenance["grounded"]["offset_m"]])  # fmt: skip
        offs = np.array(offs)
        res["tasks"][task] = {
            "files": len(rows), "imported": len(ok), "failed": [r["file"] for r in rows if r["status"] != "ok"],
            "tag_error_mm": {"median": float(np.median(errs)), "max": float(errs.max()),
                             "n_le_1mm": int((errs <= 1.0).sum())},  # fmt: skip
            "suspect_contact_frame_files": [r["file"] for r in ok if r["grab_idx"] == 214 and task != "Sit"],
            "pass_full_no_errors": int(sum(bool(r["validation_passed"]) for r in ok)),
            "pass_kinematic_only": int(kin_pass),
            "error_codes": dict(codes_e), "warning_codes": dict(codes_w),
            "penetration_m": pct(pen), "max_skate_m": pct(skate), "frame0_min_sole_z_m": pct(f0),
            "sole_offset_hold_frames_m": pct(offs[:, 0]), "sole_offset_all_frames_m": pct(offs[:, 1]),
            "constant_offset_m": 0.035,
        }  # fmt: skip
        print(task, res["tasks"][task]["imported"], "/", len(rows), flush=True)

    od = SAMPLE / "Open_Drawer_sim2"
    rows = import_dc_folder(od, IMP / "Open_Drawer", task="Open_Drawer", pattern="*.pkl")
    res["open_drawer"] = {"files": len(rows), "length_mismatch_rejected": sum(r["status"] == "length_mismatch" for r in rows),
                          "imported": sum(r["status"] == "ok" for r in rows)}  # fmt: skip

    # FK equivalence (reuse the script's functions)
    import yourdfpy

    from agentic_humanoids.adapter.fk import fk_positions
    from agentic_humanoids.adapter.import_dc import load_dc_pkl
    from agentic_humanoids.adapter.joint_map import map_27_to_29

    urdf = yourdfpy.URDF.load(str(fe.URDF))
    worst = {n: 0.0 for n in fe.LINKS}
    nfiles = 0
    for fol in ["Button_Press_sim2", "Pick_sim2", "Kick_sim2", "Sit_sim2"]:
        for f in sorted((SAMPLE / fol).glob("*_n.pkl"), key=lambda p: (len(p.stem), p.stem))[:15]:
            d = load_dc_pkl(f)
            gp = d["global_pose"].astype(float)
            ref = fe.dc_fk(urdf, d["joints"].astype(np.float32), gp)
            ours = fk_positions(
                map_27_to_29(d["joints"].astype(np.float32)).astype(float),
                gp[:, 4:7],
                gp[:, :4],
                fe.LINKS,
            )
            e = 1000 * np.linalg.norm(ours - ref, axis=-1).max(axis=0)
            nfiles += 1
            for n, v in zip(fe.LINKS, e, strict=True):
                worst[n] = max(worst[n], float(v))
    res["fk_equivalence_mm"] = {"files": nfiles, "max_error_mm_per_link": worst}

    # resample / time-scale / blend on Button 0
    m = load_npz(IMP / "Button_Press" / "0_n.npz")
    lin, qd_l = resample(m, 50.0, "linear", return_qd=True)
    cub, qd_c = resample(m, 50.0, "cubic", return_qd=True)
    res["resample"] = {
        "frames_in": m.num_frames, "frames_linear": lin.num_frames, "frames_cubic": cub.num_frames,
        "count_matches_sonic_torch_arange": {str(t): output_length(t, 20.0, 50.0) for t in (3, 100, 215, 300)},
        "max_abs_dqd_linear": float(np.abs(np.diff(qd_l, axis=0)).max()), "max_abs_dqd_cubic": float(np.abs(np.diff(qd_c, axis=0)).max()),
        "max_speed_cubic_rad_s": float(np.abs(qd_c).max()), "clamped_cubic": cub.provenance["resampled"]["clamped"],
    }  # fmt: skip
    s2 = time_scale(m, 2.0)
    s15 = time_scale(m, {"reach": 1.5})
    v0 = float(np.abs(np.diff(m.q.astype(float), axis=0)).max() * m.fps)
    v2 = float(np.abs(np.diff(s2.q.astype(float), axis=0)).max() * s2.fps)
    d0 = {p.name: p.end - p.start for p in m.phases}
    d1 = {p.name: p.end - p.start for p in s15.phases}
    res["timescale"] = {"factor2_duration_ratio": s2.duration_s / m.duration_s, "factor2_max_speed_ratio": v2 / v0,
                        "factor2_contact_pose_err_rad": float(np.abs(s2.q[s2.contact_frame] - m.q[m.contact_frame]).max()),
                        "phase_only_reach1p5": {"src_durations": d0, "scaled_durations": d1}}  # fmt: skip
    q_now = np.zeros(29)
    q_now[[0, 3, 4, 6, 9, 10]] = [
        -0.31,
        0.67,
        -0.35,
        -0.31,
        0.67,
        -0.35,
    ]  # SONIC default stance (differs from DC's)
    pos_now = np.array([0.6, -0.4, 0.7919])
    out, qd = blend_from_state(m, q_now, (pos_now, quat_from_yaw(0.6)), return_qd=True)
    b = out.provenance["blend"]
    n, k = b["n_blend"], b["k"]
    v_ref = (m.q[k + 1].astype(float) - m.q[k - 1].astype(float)) * m.fps / 2
    res["blend"] = {"n_blend": n, "duration_s": b["duration_s"], "frame0_q_err_rad": float(np.abs(out.q[0] - q_now).max()),
                    "frame0_root_pos_err_m": float(np.abs(out.root_pos[0] - pos_now).max()),
                    "junction_dq_rad": float(np.abs(out.q[n] - m.q[k]).max()), "junction_dqd_rad_s": float(np.abs(qd[n] - v_ref).max()),
                    "peak_blend_speed_rad_s": b["peak_blend_speed_rad_s"], "overshoot_rad": b["max_limit_overshoot_rad"],
                    "frames_out": out.num_frames}  # fmt: skip

    # repair demo on Pick (files with JOINT_LIMIT errors)
    fixed = still = flagged = 0
    for f in sorted((IMP / "Pick").glob("*.npz")):
        mm = load_npz(f)
        if "JOINT_LIMIT" in {e["code"] for e in mm.validation["errors"]}:
            flagged += 1
            rep_m, log = repair(mm)
            ok2 = "JOINT_LIMIT" not in validate(rep_m).codes("error")
            fixed += int(ok2)
            still += int(not ok2)
    res["repair_demo_pick"] = {
        "files_with_joint_limit_error": flagged,
        "fixed_by_clamp": fixed,
        "not_fixable_overshoot_gt_0.1": still,
    }
    res["wall_s"] = time.time() - t0
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1))
    print("wrote", OUT / "metrics.json", f"({res['wall_s']:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
