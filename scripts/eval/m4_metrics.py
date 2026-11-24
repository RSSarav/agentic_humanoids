"""Phase-4 M4 regression: reproduce the known compat numbers with the eval module and gate the compat clips.

Reads only existing recordings (CPU, no GPU, no simulator):
  runs/compat_investigation/experiment/{run2_unlocked,run3_locked,run4_raw_fixheight}/traj.npz (+ metrics_eval.json)
  runs/compat_investigation/experiment/motions/{dc_full29,dc_g1_23}.pkl.meta.npz   (grab_idx per clip)
  runs/sim/open_loop_v1/<clip>/telemetry.npz + runs/sim/clips_v1/targets.json   (sim agent's open-loop button runs)

Writes runs/eval/m4/{results.json,jitter_replay/summary.csv} and internal/results/phase4_M4_metrics.md.

Run:  .envs/sonic/bin/python scripts/eval/m4_metrics.py        (also works in .envs/trajgen)
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agentic_humanoids.eval.config import load_eval_config  # noqa: E402
from agentic_humanoids.eval.gates import evaluate_gates  # noqa: E402
from agentic_humanoids.eval.metrics import (  # noqa: E402
    evaluate_run,
    flatten_metrics,
    tracking_per_frame,
)
from agentic_humanoids.eval.report import gate_table_md, md_table, regression_md  # noqa: E402
from agentic_humanoids.eval.telemetry import load_compat_traj, load_telemetry  # noqa: E402

EXP = ROOT / "runs/compat_investigation/experiment"
OUT = ROOT / "runs/eval/m4"
NOTE = ROOT / "internal/results/phase4_M4_metrics.md"


def grab_frame(meta, base: str) -> int:
    return int(round(2.5 * int(meta[f"{base}/grab_idx"])))


def load_group(run: str, group: str, meta_file: str):
    tels = {
        k: v
        for k, v in load_compat_traj(EXP / run / "traj.npz").items()
        if k.startswith(group + "__")
    }
    meta = np.load(EXP / "motions" / meta_file)
    rows = {}
    for k, t in tels.items():
        base = k.split("__", 1)[1]
        ev = evaluate_run(t, contact_frame=grab_frame(meta, base), estimate_normal=True)
        rows[k] = ev
    return tels, rows


def group_stats(rows: dict) -> dict:
    ee = [r["ee"] for r in rows.values() if r["ee"] and r["ee"].get("reached_contact")]
    return {
        "n": len(rows),
        "n_hand": len(ee),
        "mpjpe_l": float(np.mean([r["tracking"]["mpjpe_l_mm"] for r in rows.values()])),
        "mpjpe_g": float(np.mean([r["tracking"]["mpjpe_g_mm"] for r in rows.values()])),
        "hand_world": float(np.mean([e["ee_err_world_at_contact_mm"] for e in ee])),
        "hand_world_min": float(np.min([e["ee_err_world_at_contact_mm"] for e in ee])),
        "hand_world_max": float(np.max([e["ee_err_world_at_contact_mm"] for e in ee])),
        "pelvis_err": float(np.mean([e["root_drift_3d_at_contact_mm"] for e in ee])),
        "hand_local": float(np.mean([e["local_err_at_contact_mm"] for e in ee])),
        "hand_local_min": float(np.min([e["local_err_at_contact_mm"] for e in ee])),
        "hand_local_max": float(np.max([e["local_err_at_contact_mm"] for e in ee])),
    }


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    res: dict = {}
    cfg = load_eval_config()

    # ---- 1. per-motion agreement with SONIC's own eval json (all 54 motions of run2_unlocked) ---------------------------
    am = json.loads((EXP / "run2_unlocked/metrics_eval.json").read_text())["eval/all_metrics_dict"]
    tels54 = load_compat_traj(EXP / "run2_unlocked/traj.npz")
    pairs = {  # our per-frame key -> SONIC key
        "mpjpe_l": "mpjpe_l", "mpjpe_g": "mpjpe_g", "mpjpe_pa": "mpjpe_pa", "vel_dist": "vel_dist", "accel_dist": "accel_dist",
        "mpjpe_l_vr_3points": "mpjpe_l_vr_3points", "mpjpe_g_vr_3points": "mpjpe_g_vr_3points", "mpjpe_pa_vr_3points": "mpjpe_pa_vr_3points",
        "mpjpe_l_legs": "mpjpe_l_legs", "mpjpe_l_other_upper_bodies": "mpjpe_l_other_upper_bodies", "mpjpe_l_foot": "mpjpe_l_foot",
    }  # fmt: skip
    ours = {k: [] for k in pairs}
    sonic = {k: [] for k in pairs}
    nfr = []
    for i, key in enumerate(am["motion_keys"]):
        pf = tracking_per_frame(tels54[key])
        nfr.append(len(pf["mpjpe_l"]))
        for k, sk in pairs.items():
            ours[k].append(
                float(pf[k].sum() / len(pf["mpjpe_l"]))
                if k in ("vel_dist", "accel_dist")
                else float(pf[k].mean())
            )
            sonic[k].append(float(am[sk][i]))
    agree = {}
    for k in pairs:
        d = np.abs(np.array(ours[k]) - np.array(sonic[k]))
        agree[k] = {
            "max_abs_diff": float(d.max()),
            "mean_abs_diff": float(d.mean()),
            "sonic_mean": float(np.mean(sonic[k])),
        }
    res["per_motion_agreement"] = {"n_motions": len(nfr), **agree}
    # micro (frame-weighted) average vs SONIC's logged eval/success numbers
    ej = json.loads((EXP / "run2_unlocked/metrics_eval.json").read_text())
    w = np.array(nfr, float)
    micro = {}
    for k, ek in (
        ("mpjpe_l", "mpjpe_l"),
        ("mpjpe_g", "mpjpe_g"),
        ("mpjpe_l_vr_3points", "mpjpe_l_vr_3points"),
        ("vel_dist", "vel_dist"),
        ("accel_dist", "accel_dist"),
    ):
        o_micro = float(np.average(ours[k], weights=w))
        micro[k] = {
            "ours_micro": o_micro,
            "ours_macro": float(np.mean(ours[k])),
            "sonic_logged": float(ej[f"eval/success/{ek}"]),
        }
    res["micro_vs_logged_54"] = micro

    # ---- 2. the 14 DreamControl clips: F29 unlocked / locked, G23 unlocked, R4 raw fixheight ------------------------
    groups = {}
    tels14, rows14 = load_group("run2_unlocked", "F29", "dc_full29.pkl.meta.npz")
    groups["R2 F29 unlocked"] = group_stats(rows14)
    _, r = load_group("run2_unlocked", "G23", "dc_g1_23.pkl.meta.npz")
    groups["R2 G23 unlocked"] = group_stats(r)
    _, r = load_group("run3_locked", "F29", "dc_full29.pkl.meta.npz")
    groups["R3 F29 locked"] = group_stats(r)
    _, r = load_group("run3_locked", "G23", "dc_g1_23.pkl.meta.npz")
    groups["R3 G23 locked"] = group_stats(r)
    r4 = load_compat_traj(EXP / "run4_raw_fixheight/traj.npz")
    meta29 = np.load(EXP / "motions/dc_full29.pkl.meta.npz")
    rows_r4 = {
        k: evaluate_run(
            t, contact_frame=grab_frame(meta29, k.split("__", 1)[-1]), estimate_normal=True
        )
        for k, t in r4.items()
        if "dc_" in k and not k.startswith(("EX", "G23"))
    }
    groups["R4 raw z + fix_height"] = group_stats(rows_r4)
    res["groups"] = groups

    per_clip = {}
    for k, r in rows14.items():
        e = r["ee"] or {}
        per_clip[k] = {
            "mpjpe_l_mm": r["tracking"]["mpjpe_l_mm"], "world_mm": e.get("ee_err_world_at_contact_mm"),
            "pelvis_mm": e.get("root_drift_3d_at_contact_mm"), "pelvis_rel_mm": e.get("local_err_at_contact_mm"),
            "drift_xy_mm": e.get("root_drift_at_contact_mm"), "decomp_residual_mm": e.get("decomposition_residual_mm"),
        }  # fmt: skip
    res["per_clip_F29_unlocked"] = per_clip

    # ---- 3. R3 section 3.3: normal-direction split (PROXY normal) for Button_Press unlocked -------------------------------
    r3 = {}
    for k, r in rows14.items():
        if "Button_Press" in k or "Pick_" in k and "Ground" not in k:
            e = r["ee"]
            r3[k] = {
                "along_mm": e["local_along_normal_mm"],
                "lateral_mm": e["local_lateral_mm"],
                "worst_underreach_window_mm": e["local_along_min_window_mm"],
                "err3d_mm": e["local_err_at_contact_mm"],
            }
    bp = [v for k, v in r3.items() if "Button_Press" in k]
    res["r3_normal_split"] = {
        "per_clip": r3,
        "button_press_n": len(bp), "bp_err3d_mean": float(np.mean([v["err3d_mm"] for v in bp])),
        "bp_along_mean": float(np.mean([v["along_mm"] for v in bp])), "bp_along_std": float(np.std([v["along_mm"] for v in bp])),
        "bp_lateral_mean": float(np.mean([v["lateral_mm"] for v in bp])),
        "bp_worst_underreach": [v["worst_underreach_window_mm"] for v in bp],
    }  # fmt: skip

    # ---- 4. gates on the 14 compat clips ---------------------------------------------------------------------------------
    flat = [flatten_metrics(r) for r in rows14.values()]
    gates = evaluate_gates(flat, cfg)
    res["gates_F29_unlocked"] = [g.to_dict() for g in gates]

    # ---- 5. stability replay over all 54 motions (SONIC tracked every one to the end) -------------------------------------
    stab = {k: evaluate_run(t)["stability"] for k, t in tels54.items()}
    res["stability_54"] = {
        "n": len(stab), "fell": sum(s["fell"] for s in stab.values()), "terminated_early": sum(s["terminated_early"] for s in stab.values()),
        "min_pelvis_z_m": float(min(s["min_pelvis_z_m"] for s in stab.values())),
        "foot_slip_m_median": float(np.median([s["foot_slip_m"] for s in stab.values()])),
        "unintended_steps_total": int(sum(s["unintended_steps"] for s in stab.values())),
        "unintended_steps_F29_14": int(sum(s["unintended_steps"] for k, s in stab.items() if k.startswith("F29__"))),
        "foot_slip_m_median_F29_14": float(np.median([s["foot_slip_m"] for k, s in stab.items() if k.startswith("F29__")])),
    }  # fmt: skip

    # ---- 6. jitter replay 54 motions -> CSV -------------------------------------------------------------------------------
    jd = OUT / "jitter_replay"
    jd.mkdir(exist_ok=True)
    jrows = []
    for k, t in tels54.items():
        ev = evaluate_run(t)
        j = ev["jitter"]
        jrows.append({"motion": k, "ref_accel_vel_ratio_1ps": j["ref_accel_vel_ratio_1ps"], "robot_accel_vel_ratio_1ps": j["robot_accel_vel_ratio_1ps"],
                      "ref_max_joint_speed_rad_s": j["ref_max_joint_speed_rad_s"], "robot_max_joint_speed_rad_s": j["robot_max_joint_speed_rad_s"],
                      **{f"jitter_added_jerk_rms_{g}": j["groups"][g]["jitter_added_jerk_rms"] for g in j["groups"]},
                      **{f"hf_ratio_ref_{g}": j["groups"][g]["hf_ratio_ref"] for g in j["groups"]}})  # fmt: skip
    with open(jd / "summary.csv", "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(jrows[0]), lineterminator="\n")
        w_.writeheader()
        w_.writerows(jrows)
    allv = np.array([[v for kk, v in r.items() if kk != "motion"] for r in jrows], float)
    f14 = [r for r in jrows if r["motion"].startswith("F29__")]
    res["jitter_replay"] = {
        "n_motions": len(jrows), "all_finite": bool(np.isfinite(allv).all()),
        "F29_ref_accel_vel_ratio_mean": float(np.mean([r["ref_accel_vel_ratio_1ps"] for r in f14])),
        "F29_ref_max_joint_speed_max": float(max(r["ref_max_joint_speed_rad_s"] for r in f14)),
        "Kick_ref_max_joint_speed": {r["motion"]: r["ref_max_joint_speed_rad_s"] for r in f14 if "Kick" in r["motion"]},
    }  # fmt: skip

    # ---- 7. sim telemetry (sim layout) ----------------------------------------------------------------------------------
    targets = json.loads((ROOT / "runs/sim/clips_v1/targets.json").read_text())
    sim = {}
    for key, tg in targets.items():
        p = ROOT / "runs/sim/open_loop_v1" / key / "telemetry.npz"
        if not p.exists():
            continue
        tel = load_telemetry(p)
        from agentic_humanoids.frames import quat_to_mat

        c_wrist = quat_to_mat(np.asarray(tg["wrist_quat_wxyz"])).T @ (
            np.asarray(tg["contact_point"]) - np.asarray(tg["wrist_pos"])
        )
        ev = evaluate_run(
            tel,
            contact_frame=tg["contact_frame"],
            side=tg["side"],
            hand_offset_wrist=c_wrist.tolist(),
        )
        e = ev["ee"]
        sim[key] = {
            "n_frames": tel.num_frames, "mpjpe_l_mm": ev["tracking"]["mpjpe_l_mm"], "world_mm": e.get("ee_err_world_at_contact_mm"),
            "pelvis_rel_world_axes_mm": e.get("local_err_at_contact_mm"), "pelvis_rel_rotated_mm": e.get("ee_err_pelvis_at_contact_mm"),
            "drift_xy_mm": e.get("root_drift_at_contact_mm"), "max_button_travel_mm": float(np.nanmax(tel.button_travel)) * 1000.0,
            "fell": ev["stability"]["fell"], "terminated": ev["stability"]["terminated_early"], "max_tilt_deg": ev["stability"]["max_tilt_deg"],
        }  # fmt: skip
    res["sim_open_loop_v1"] = sim

    res["runtime_s"] = time.time() - t0
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    write_note(res, gates)
    print("done", round(res["runtime_s"], 1), "s ->", OUT / "results.json", NOTE)


def write_note(res: dict, gates) -> None:
    g = res["groups"]
    a = res["per_motion_agreement"]
    mic = res["micro_vs_logged_54"]
    ref_rows = [
        {"name": "mpjpe_l, 14 clips R2 F29 (experiment.md 3.1)", "reference": 21.6, "ours": g["R2 F29 unlocked"]["mpjpe_l"], "unit": "mm", "tolerance": 0.05},
        {"name": "mpjpe_g, 14 clips R2 F29", "reference": 311.0, "ours": g["R2 F29 unlocked"]["mpjpe_g"], "unit": "mm", "tolerance": 0.5},
        {"name": "R-hand world err @grab, mean (n=13)", "reference": 334.0, "ours": g["R2 F29 unlocked"]["hand_world"], "unit": "mm", "tolerance": 0.5},
        {"name": "pelvis err @grab, mean (3-D)", "reference": 327.0, "ours": g["R2 F29 unlocked"]["pelvis_err"], "unit": "mm", "tolerance": 0.5},
        {"name": "R-hand pelvis-relative err @grab, mean", "reference": 24.5, "ours": g["R2 F29 unlocked"]["hand_local"], "unit": "mm", "tolerance": 0.05},
        {"name": "R-hand world err, min over clips", "reference": 150.0, "ours": g["R2 F29 unlocked"]["hand_world_min"], "unit": "mm", "tolerance": 5.0},
        {"name": "R-hand world err, max over clips", "reference": 690.0, "ours": g["R2 F29 unlocked"]["hand_world_max"], "unit": "mm", "tolerance": 0.5},
        {"name": "R-hand pelvis-rel err, min over clips", "reference": 5.7, "ours": g["R2 F29 unlocked"]["hand_local_min"], "unit": "mm", "tolerance": 0.1},
        {"name": "R-hand pelvis-rel err, max over clips", "reference": 41.0, "ours": g["R2 F29 unlocked"]["hand_local_max"], "unit": "mm", "tolerance": 0.5},
        {"name": "mpjpe_l, R2 G23 unlocked", "reference": 21.4, "ours": g["R2 G23 unlocked"]["mpjpe_l"], "unit": "mm", "tolerance": 0.05},
        {"name": "R-hand pelvis-rel err, R2 G23", "reference": 21.2, "ours": g["R2 G23 unlocked"]["hand_local"], "unit": "mm", "tolerance": 0.05},
        {"name": "mpjpe_l, R3 F29 locked", "reference": 24.9, "ours": g["R3 F29 locked"]["mpjpe_l"], "unit": "mm", "tolerance": 0.05},
        {"name": "R-hand pelvis-rel err, R3 F29 locked", "reference": 27.1, "ours": g["R3 F29 locked"]["hand_local"], "unit": "mm", "tolerance": 0.05},
        {"name": "mpjpe_l, R3 G23 locked", "reference": 25.3, "ours": g["R3 G23 locked"]["mpjpe_l"], "unit": "mm", "tolerance": 0.05},
        {"name": "mpjpe_l, R4 raw z + fix_height", "reference": 21.9, "ours": g["R4 raw z + fix_height"]["mpjpe_l"], "unit": "mm", "tolerance": 0.05},
        {"name": "R-hand pelvis-rel err, R4", "reference": 23.6, "ours": g["R4 raw z + fix_height"]["hand_local"], "unit": "mm", "tolerance": 0.05},
        {"name": "mpjpe_l micro-avg, 54 motions vs logged eval/success", "reference": mic["mpjpe_l"]["sonic_logged"], "ours": mic["mpjpe_l"]["ours_micro"], "unit": "mm", "tolerance": 0.2},
        {"name": "mpjpe_g micro-avg, 54 motions vs logged", "reference": mic["mpjpe_g"]["sonic_logged"], "ours": mic["mpjpe_g"]["ours_micro"], "unit": "mm", "tolerance": 2.0},
        {"name": "mpjpe_l_vr_3points micro-avg, 54 vs logged (R3: 19.5)", "reference": mic["mpjpe_l_vr_3points"]["sonic_logged"], "ours": mic["mpjpe_l_vr_3points"]["ours_micro"], "unit": "mm", "tolerance": 0.2},
        {"name": "vel_dist micro-avg, 54 vs logged (R3: 3.15)", "reference": mic["vel_dist"]["sonic_logged"], "ours": mic["vel_dist"]["ours_micro"], "unit": "mm/frame", "tolerance": 0.05},
        {"name": "accel_dist micro-avg, 54 vs logged (R3: 1.12)", "reference": mic["accel_dist"]["sonic_logged"], "ours": mic["accel_dist"]["ours_micro"], "unit": "mm/frame^2", "tolerance": 0.05},
    ]  # fmt: skip
    pc = res["per_clip_F29_unlocked"]
    spot = [
        ("F29__dc_Pick_14_n", 155, 158, 5.7), ("F29__dc_Button_Press_0_n", 690, 691, 21.5), ("F29__dc_Kick_11_n", 154, 116, 41.1),
    ]  # fmt: skip
    spot_rows = []
    for k, w_, p_, l_ in spot:
        c = pc[k]
        spot_rows.append(
            [
                k.split("__")[1],
                f"{w_} / {p_} / {l_}",
                f"{c['world_mm']:.1f} / {c['pelvis_mm']:.1f} / {c['pelvis_rel_mm']:.1f}",
            ]
        )
    agree_rows = [
        [k, v["sonic_mean"], v["max_abs_diff"], v["mean_abs_diff"]]
        for k, v in a.items()
        if k != "n_motions"
    ]
    n3 = res["r3_normal_split"]
    sim_rows = [
        [
            k,
            v["n_frames"],
            v["world_mm"],
            v["pelvis_rel_world_axes_mm"],
            v["pelvis_rel_rotated_mm"],
            v["drift_xy_mm"],
            v["max_button_travel_mm"],
            v["fell"],
            v["terminated"],
        ]
        for k, v in res["sim_open_loop_v1"].items()
    ]
    lines = [
        "# phase4 M4 metrics: eval module reproduces the compat numbers",
        "",
        "Module `src/agentic_humanoids/eval/` (issues 088, 089, 090, 091, 092, 098 + three-tier gates). CPU only, no simulator run: every number below is",
        "computed by the eval code from existing recordings (`runs/compat_investigation/experiment/*/traj.npz`, `runs/sim/open_loop_v1/*/telemetry.npz`).",
        "",
        "Re-run (about 1 min, any env): `.envs/sonic/bin/python scripts/eval/m4_metrics.py`  (writes `runs/eval/m4/results.json`, `runs/eval/m4/jitter_replay/summary.csv`, and this note).",
        "Tests: `.envs/sonic/bin/python -m pytest tests/unit/test_eval_*.py tests/contract/test_eval_regression.py --doctest-modules src/agentic_humanoids/eval -q` (also in `.envs/trajgen`).",
        "",
        "## 1. Per-motion agreement with SONIC's own evaluation (all 54 motions of `run2_unlocked`)",
        "",
        "Our metric per motion (mean over all frames of the per-frame body-mean error) against `metrics_eval.json` (`eval/all_metrics_dict`, computed by SONIC's",
        "`compute_metrics_lite`). Columns: mean of SONIC's per-motion values; largest and mean absolute difference over the 54 motions.",
        "",
        md_table(["metric", "SONIC mean (mm)", "max |diff|", "mean |diff|"], agree_rows, 6),
        "",
        "mpjpe_l, mpjpe_g and the subset l/g metrics agree to float rounding (<= 5e-5 mm). `vel_dist`/`accel_dist` agree to 1e-6 once the sum is divided by the frame count N like SONIC does (averaging the N-1 / N-2 values instead differs by up to 0.03 / 0.02 per motion). `mpjpe_pa` differs by up to 1.0 mm (mean 0.16) per motion: our `p_mpjpe` is bit-identical to",
        "`smpl_sim`'s when both are given the same float32 `traj.npz` arrays (checked on two motions), so the residual comes from the logged run's own inputs, which we cannot recover; `mpjpe_pa` is",
        "report-only (no gate). Subset metrics use SONIC's convention that the first body of the subset is its root (`mpjpe_l_vr_3points` is torso-relative).",
        "",
        "## 2. Reproduction of the known numbers",
        "",
        "Reference column = the value quoted in `experiment.md` 3.1/3.4 or R3; tolerance = what we consider a match (the quoted values are rounded).",
        "Micro-average = frame-weighted over the 54 motions (SONIC's `eval/success/*` convention); macro = per-motion mean (used for the 14-clip numbers).",
        "",
        regression_md(ref_rows),
        "",
        "Spot checks (world / pelvis drift / pelvis-relative at the grab frame, mm; `experiment.md` 3.4 vs ours): "
        + "; ".join(f"{r[0]}: {r[1]} vs {r[2]}" for r in spot_rows)
        + ".",
        "",
        "Decomposition identity (`e_world = drift + local + gen`): largest residual over the 14 clips = "
        f"{max(c['decomp_residual_mm'] for c in pc.values() if c['decomp_residual_mm'] is not None):.2e} mm.",
        "",
        "Other group means (ours): "
        + "; ".join(
            f"{k}: mpjpe_l {v['mpjpe_l']:.1f}, mpjpe_g {v['mpjpe_g']:.0f}, hand world {v['hand_world']:.0f}, pelvis-rel {v['hand_local']:.1f} (n={v['n']}, hand n={v['n_hand']})"
            for k, v in g.items()
        )
        + ".",
        "",
        "## 3. Normal-direction split (R3 section 3.3), PROXY press direction",
        "",
        "No wall exists in the compat runs, so the press direction is estimated from the reference hand motion over the 15 frames before contact (same proxy as R3).",
        f"Button_Press x{n3['button_press_n']}: pelvis-relative error mean {n3['bp_err3d_mean']:.1f} mm; along-normal mean {n3['bp_along_mean']:.1f} / std {n3['bp_along_std']:.1f} mm (R3: +0.4 / 7.6, mean err 19.2); lateral mean {n3['bp_lateral_mean']:.1f} mm (R3: 17.4);",
        "worst under-reach within +-5 frames per clip: "
        + ", ".join(f"{x:.1f}" for x in n3["bp_worst_underreach"])
        + " mm (R3: -21.4, -3.4, -11.3, -0.3).",
        "",
        "## 4. Gate evaluation, 14 DreamControl compat clips (R2 F29 unlocked, DR on, open loop)",
        "",
        "Gates from `configs/eval_gates.yaml`. T1 is computed on the reference carried in the telemetry; items that need button geometry / a target normal / n >= 50 closed-loop trials are reported as `NOT_EVALUATED` / `INSUFFICIENT_N`, never as pass.",
        "",
        gate_table_md(gates),
        "",
        "## 5. Stability and jitter replays (54 motions of `run2_unlocked`)",
        "",
        f"Stability: fell = {res['stability_54']['fell']}/{res['stability_54']['n']} (SONIC terminated {res['stability_54']['terminated_early']}); min pelvis z = {res['stability_54']['min_pelvis_z_m']:.3f} m; median foot slip = {res['stability_54']['foot_slip_m_median']:.3f} m; unintended steps (sum over motions) = {res['stability_54']['unintended_steps_total']} (of which {res['stability_54']['unintended_steps_F29_14']} in the 14 DreamControl clips; the rest are in the G23 copies of the DreamControl clips and SONIC's own example clips). Stance rule is a proposal (see configs/eval_gates.yaml); the 0.45 m height guard sits only {res['stability_54']['min_pelvis_z_m'] - 0.45:.3f} m below the lowest pelvis of any clip (a crouch/ground-pick), so crouching clips are close to a false positive.",
        f"Jitter: all {res['jitter_replay']['n_motions']} motions finite = {res['jitter_replay']['all_finite']}; 14 DreamControl references: mean rms(accel)/rms(vel) = {res['jitter_replay']['F29_ref_accel_vel_ratio_mean']:.1f} 1/s (R3: 14.7, computed on the native 20 Hz clips; ours is on the 50 Hz resampled reference, so the 1/s value is rate-dependent and the T1 gate must be evaluated at one stated rate); max reference joint speed = {res['jitter_replay']['F29_ref_max_joint_speed_max']:.1f} rad/s. Table: `runs/eval/m4/jitter_replay/summary.csv`.",
        "",
        "## 6. Sim telemetry layout (`runs/sim/open_loop_v1`, button wall present)",
        "",
        "Hand marker = wrist link + the sim agent's rigid hand contact point (`targets.json`), contact frame from `targets.json`. Compare with `runs/sim/open_loop_v1/summary.md` (hand world 72.3 / pelvis-rel 19.8 / drift 63.3 for bp_0).",
        "",
        md_table(
            [
                "clip",
                "frames",
                "hand world (mm)",
                "pelvis-rel world axes (mm)",
                "pelvis-rel rotated (mm)",
                "root drift xy (mm)",
                "max button travel (mm)",
                "fell",
                "SONIC terminated",
            ],
            sim_rows,
            1,
        ),
        "",
        "## 7. Caveats",
        "",
        "* The compat recordings carry no quaternions: tilt is unavailable there (fall test uses pelvis height only) and the pelvis-relative error is in world axes (the `experiment.md` definition).",
        "* T1/T3 gates that need a button target, penetration, closed-loop trials or n >= 50 cannot be decided from these recordings and are marked as such.",
        "* Press normal in section 3 is a proxy (reference motion direction), not the button normal.",
        "",
    ]
    NOTE.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
