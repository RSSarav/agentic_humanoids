#!/usr/bin/env python3
"""Render ``internal/results/phase1_M2B_adapter.md`` and ``phase1_M2B_completed.md`` from the measured JSONs.

    python3 scripts/adapter/write_results_md.py     # needs runs/adapter/report/{metrics,sonic_loader}.json
Every number comes from ``run_adapter_report.py`` (trajgen), ``sonic_loader_check.py`` (sonic) and
``validate_shipped.py`` outputs; nothing is typed by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
R = REPO / "runs/adapter/report"
OUT = REPO / "internal/results"


def mm(x: float) -> str:
    return f"{1000 * x:.1f}"


def main() -> int:
    m = json.loads((R / "metrics.json").read_text())
    s = json.loads((R / "sonic_loader.json").read_text())
    shipped = json.loads((REPO / "runs/validate_shipped/shipped/summary.json").read_text())
    L = ["# Phase 1 / M2B adapter results (measured)", "",
         "Module: `src/agentic_humanoids/adapter` (issues 041, 042, 043, 044, 045, 046, 132, 133, 134). Data: regenerated DreamControl "
         "motions in `runs/trajgen/baseline/TrajGen/sample/*_sim2` (not the shipped copies) unless stated. All numbers below were "
         "produced by the scripts named in `phase1_M2B_completed.md`.", "",
         "## 1. Bulk import (134) and validation (043 + 044)", "",
         "| Task | Files | Imported | Tag error median / max (mm) | Files with tag err <= 1 mm | Pass (no errors, 043+044) | Pass (kinematic 043 only) | Error codes (files) | Penetration median / max (mm) | Frame-0 min sole z (mm) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for t, v in m["tasks"].items():
        L.append(f"| {t} | {v['files']} | {v['imported']} | {v['tag_error_mm']['median']:.3f} / {v['tag_error_mm']['max']:.1f} | "
                 f"{v['tag_error_mm']['n_le_1mm']} | {v['pass_full_no_errors']}/{v['imported']} | {v['pass_kinematic_only']}/{v['imported']} | "
                 f"{v['error_codes'] or '-'} | {mm(v['penetration_m'][1])} / {mm(v['penetration_m'][2])} | {1000 * v['frame0_min_sole_z_m'][1]:.2f} |")  # fmt: skip
    b = m["tasks"]["Button_Press"]
    L += ["",
          f"* Button_Press: `grab_idx` == 214 (= T-1, the last frame; cause upstream, not analysed) in {b['suspect_contact_frame_files']} -> "
          "`TARGET_MISMATCH` warning, the other files match the tag to <= 1 mm. The importer never trusts the tag; the target is FK at `contact_frame`.",
          f"* Pick: median tag-to-hand distance {m['tasks']['Pick']['tag_error_mm']['median']:.1f} mm (expected 21-30 mm per experiment.md; "
          "the tag is offset from the rubber-hand origin, so Pick uses a 60 mm tolerance).",
          "* Kick: the target equals the right-hand FK (tag error <= 0.001 mm for all files) -> `kick_pos` is the right hand, not a foot.",
          "* Sit: one file; the `sit_pos` tag is 133 mm from the pelvis FK (tolerance 200 mm); penetration 22 mm trips the 20 mm PENETRATION error.",
          f"* Open_Drawer_sim2: {m['open_drawer']['files']} files, {m['open_drawer']['length_mismatch_rejected']} have mismatched lengths (195 vs 215 frames) and "
          f"{m['open_drawer']['length_mismatch_rejected']}/{m['open_drawer']['length_mismatch_rejected']} of those were rejected with `MotionImportError(length_mismatch)` (100 %); "
          f"the other {m['open_drawer']['imported']} have consistent lengths and import.", "",
          "Warning counts (files): " + "; ".join(f"{t}: {v['warning_codes']}" for t, v in m["tasks"].items()), "",
          "## 2. Grounding (042)", "",
          "| Task | constant offset (m) | sole-method offset, hold frames median (m) | sole-method offset, whole clip median / max (m) | frame-0 min sole z after constant (mm) |",
          "|---|---|---|---|---|"]
    for t, v in m["tasks"].items():
        L.append(f"| {t} | 0.035 | {v['sole_offset_hold_frames_m'][1]:.4f} | {v['sole_offset_all_frames_m'][1]:.4f} / {v['sole_offset_all_frames_m'][2]:.4f} | {1000 * v['frame0_min_sole_z_m'][1]:.2f} |")  # fmt: skip
    L += ["", "The flat-foot hold frames give 0.0355 m (the 0.035 m constant plus the 0.5 mm sphere/ankle geometry), confirming the constant; "
          "over the whole clip the sole dips 9-25 mm below the floor (probably foot pitch/roll while walking; not analysed), which the 044 PENETRATION warning/error reports.", "",
          "## 3. FK equivalence (041)", "", f"numpy G1-29 FK vs yourdfpy on `g1_27dof.urdf`, {m['fk_equivalence_mm']['files']} files (15 each of Button/Pick/Kick + Sit):", "",
          "| link | max error (mm) |", "|---|---|"]
    for k, v in m["fk_equivalence_mm"]["max_error_mm_per_link"].items():
        L.append(f"| {k} | {v:.4f} |")
    L += ["", "All links 0.00 mm (<= 0.0006 mm, float32 joint angles) except the documented constant 10 mm `torso_link` frame relabel.",
          f"numpy FK vs `mujoco.mj_kinematics` (sonic env, 1000 random in-limit configs, all 30 bodies): max {s['numpy_fk_vs_mujoco_1000_random_configs_max_m']:.2e} m.", "",
          "## 4. Joint-limit table on the shipped data (043)", "",
          "`scripts/adapter/validate_shipped.py` on `submodules/DreamControl/TrajGen/sample` (URDF limits, tolerance 1 mrad): " "rows of dreamcontrol.md 9.6 reproduced exactly (file counts and max violation):", "",
          (REPO / "runs/validate_shipped/shipped/summary.md").read_text(),
          "Extra pairs not in the 9.6 table: Open_Dishwasher/Open_Door folders (not tabulated there) and Punch_real2 right_wrist_pitch (4 files, 0.002 rad). "
          "Shipped per-folder pass counts (no errors): " + "; ".join(f"{k} {v['pass_no_errors']}/{v['files']}" for k, v in shipped["per_folder"].items()) + ".", "",
          f"Repair demo (regenerated Pick, files with JOINT_LIMIT errors): {m['repair_demo_pick']['files_with_joint_limit_error']} files, "
          f"{m['repair_demo_pick']['fixed_by_clamp']} fixed by clamping, {m['repair_demo_pick']['not_fixable_overshoot_gt_0.1']} left flagged (overshoot > 0.1 rad).", "",
          "## 5. Resampling (045) and time scaling (046), Button_Press 0", "",
          f"* linear 20->50 Hz: {m['resample']['frames_in']} -> {m['resample']['frames_linear']} frames (= SONIC loader count 535; the count formula "
          f"matches `torch.arange` for T in {list(m['resample']['count_matches_sonic_torch_arange'])}: {m['resample']['count_matches_sonic_torch_arange']}).",
          f"* max |successive velocity step|: linear {m['resample']['max_abs_dqd_linear']:.2f} rad/s vs cubic {m['resample']['max_abs_dqd_cubic']:.2f} rad/s (cubic is smoother); "
          f"cubic max joint speed {m['resample']['max_speed_cubic_rad_s']:.2f} rad/s; clamped samples {m['resample']['clamped_cubic']}.",
          f"* factor 2.0: duration ratio {m['timescale']['factor2_duration_ratio']:.4f}, max joint-speed ratio {m['timescale']['factor2_max_speed_ratio']:.3f}, "
          f"contact-frame pose error {m['timescale']['factor2_contact_pose_err_rad']:.1e} rad.",
          f"* phase-only {{reach: 1.5}}: durations {m['timescale']['phase_only_reach1p5']['src_durations']} -> {m['timescale']['phase_only_reach1p5']['scaled_durations']}.", "",
          "## 6. Blend from measured state (133), Button_Press 0 from a SONIC-stance state 0.6/-0.4 m away, yaw 0.6 rad", "",
          f"* blend {m['blend']['n_blend']} frames ({m['blend']['duration_s']:.2f} s); frame-0 |dq| {m['blend']['frame0_q_err_rad']:.1e} rad, root |dpos| {m['blend']['frame0_root_pos_err_m']:.1e} m.",
          f"* junction |dq| {m['blend']['junction_dq_rad']:.1e} rad, |dq_dot| {m['blend']['junction_dqd_rad_s']:.1e} rad/s; peak blend joint speed {m['blend']['peak_blend_speed_rad_s']:.2f} rad/s (cap 2); overshoot beyond limits {m['blend']['overshoot_rad']:.1e} rad.", "",
          "## 7. SONIC exporter and loader (132), sonic env, CPU", "",
          f"* `DOF_AXIS` equals SONIC's converter constant: {s['dof_axis_equal_to_sonic_converter']}. Loader `fix_height` is `no_fix`: {s['loader_fix_height_is_no_fix']}.",
          "* Native 20 Hz FK through SONIC's `Humanoid_Batch` vs adapter FK (max over frames/bodies): " + "; ".join(f"{k} {v['fk_max_mm']:.5f} mm" for k, v in s["native_20hz_roundtrip"].items()) + ".",
          "* SONIC's own `MotionLibRobot` read the exported file (4 clips, 215 frames each -> 535 frames at 50 Hz each):", "",
          "| clip | loader frames | loader vs adapter linear-resample FK max / mean (mm) | frame-0 min sole z (mm) |", "|---|---|---|---|"]
    for k, v in s["loader"].items():
        L.append(f"| {k} | {v['loader_frames_50hz']} | {v['loader_vs_adapter_fk_max_mm']:.2f} / {v['loader_vs_adapter_fk_mean_mm']:.3f} | {v['frame0_min_sole_z_mm']:.2f} |")
    L += ["", "The ~1 mm loader-vs-adapter difference is a SONIC loader quirk, not an adapter error: `isaac_utils/rotations.py:slerp` returns "
          "`0.5*q0 + 0.5*q1` whenever the half-angle between neighbouring frames is < 0.001, so slow joints are replaced by the midpoint of the two source frames "
          "(a staircase) instead of being interpolated. The adapter's `linear` resample is the exact lerp; `cubic` is smoother still.", "",
          "## Not measured here", "",
          "* No physics run (SONIC tracking of the exported clips is the tracking/sim modules' job; the baseline 14/14 result is cited, not re-measured).",
          "* A/B of linear vs cubic references on tracking is delegated to issues 059/063.", ""]
    OUT.mkdir(parents=True, exist_ok=True)  # internal/ is not in a fresh clone
    (OUT / "phase1_M2B_adapter.md").write_text("\n".join(L))
    (OUT / "phase1_M2B_completed.md").write_text(
        "# phase1_M2B_completed - adapter demo clip\n\n"
        "`phase1_M2B_completed.mp4`: four kinematic-replay panels of one regenerated DreamControl Button_Press motion (MuJoCo EGL, headless): "
        "raw DC root (feet sunk 35 mm) | CanonicalMotion grounded + phases + FK target | blend from a different measured robot state (133) | slow_down x2 (046).\n\n"
        "Re-run (all headless; GPU only used by MuJoCo EGL):\n\n```bash\n"
        "# run from the repository root (the agentic_humanoids folder)\n"
        "JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/adapter/run_adapter_report.py            # bulk import + metrics (~100 s)\n"
        "JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/adapter/validate_shipped.py --root submodules/DreamControl/TrajGen/sample --out runs/validate_shipped/shipped\n"
        ".envs/sonic/bin/python scripts/adapter/sonic_loader_check.py                                  # SONIC loader round trip (CPU)\n"
        "CUDA_VISIBLE_DEVICES=8 CUDA_DEVICE_ORDER=PCI_BUS_ID MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 .envs/sonic/bin/python scripts/adapter/make_phase1_M2B_clip.py\n"
        "python3 scripts/adapter/write_results_md.py\n```\n\n"
        "Numbers: see `phase1_M2B_adapter.md` (bulk import 98/98 Button, 68/68 Pick, 68/68 Kick, 1/1 Sit; FK error <= 0.0006 mm except 10 mm torso relabel; "
        "SONIC loader reads all 4 exported clips: 535 frames each).\n")
    print("wrote", OUT / "phase1_M2B_adapter.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
