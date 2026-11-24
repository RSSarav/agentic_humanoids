#!/usr/bin/env python3
"""Issue 130 radius experiment: does SONIC still track an arm-IK-corrected reference, per correction size? (decides
``ik.max_correction_m``). Also tracks the G2A per-cell corrected references (best of K) and their uncorrected originals.

Stages (data crosses envs as a SONIC motion-lib pkl + JSON index):
  make   (trajgen env, CPU): N shipped stand clips (Button_Press_real2, evenly spread) x displacement {0..30} cm x
         directions {up, out, in} of the contact point, corrected with the radius guard OFF; plus, if present, the G2A
         per-cell motions (``--g2a-dirs``, radius 0.35 subfolder) and their uncorrected references -> motions.pkl + index.json
  run    (sonic env, GPU job): SONIC eval with the per-step recorder of the compat investigation (traj.npz).
  report (sonic env, CPU): per displacement: SONIC success (no fall/termination), mpjpe_l, pelvis-relative hand error at
         contact (eval.metrics.ee_metrics, wrist_yaw_link marker); for the G2A references also the world hand error, root
         drift and closest approach, per source and per cell -> report.md / report.json.

Generated G2A references only (19 generated + 19 bank cells, radius 0.30, no sweep; the phase1_M2A_ik result):
    .envs/trajgen/bin/python scripts/motiongen_ik/exp_radius_sonic.py make --out runs/ik/radius_sonic_c --no-sweep --g2a-radius 30
    scripts/remote/clifford/run_job.sh <gpu> logs/ik_radius_sonic_c.log internal/Investigations/Incompatibilty_test/scripts/run_sonic_eval_patched.sh \
        "$PWD/runs/ik/radius_sonic_c/motions.pkl" runs/ik/radius_sonic_c/eval 38 nolock \
        '++manager_env.commands.motion.motion_lib_cfg.smpl_motion_file=dummy' '++use_encoder=g1'
    .envs/sonic/bin/python scripts/motiongen_ik/exp_radius_sonic.py report --out runs/ik/radius_sonic_c > logs/ik/radius_sonic_c_report.log 2>&1

    .envs/trajgen/bin/python scripts/motiongen_ik/exp_radius_sonic.py make --out runs/ik/radius_sonic > logs/ik/radius_make.log 2>&1
    scripts/remote/clifford/run_job.sh 9 logs/ik_radius_sonic.log internal/Investigations/Incompatibilty_test/scripts/run_sonic_eval_patched.sh \
        runs/ik/radius_sonic/motions.pkl runs/ik/radius_sonic/eval <num_motions> nolock \
        '++manager_env.commands.motion.motion_lib_cfg.smpl_motion_file=dummy' '++use_encoder=g1'
    .envs/sonic/bin/python scripts/motiongen_ik/exp_radius_sonic.py report --out runs/ik/radius_sonic > logs/ik/radius_report.log 2>&1
"""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
MAGS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35)
DIRS = {"up": (0.0, 0.0, 1.0), "out": (0.0, -1.0, 0.0), "in": (0.0, 1.0, 0.0)}


def make(out: Path, n_refs: int, g2a_dirs: list[str], g2a_radius: int = 30, sweep: bool = True) -> None:
    from agentic_humanoids.adapter.export_sonic import export_motionlib
    from agentic_humanoids.adapter.import_dc import import_dc_dict, load_dc_pkl
    from agentic_humanoids.motiongen.ik.api import correct_to_target
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.schemas import load_npz

    out.mkdir(parents=True, exist_ok=True)
    fs = sorted(glob.glob(str(REPO / "submodules/DreamControl/TrajGen/sample/Button_Press_real2/*.pkl")))
    fs = fs[:: max(len(fs) // n_refs, 1)][:n_refs]
    ch = ArmChain("right")
    motions, index = {}, {}
    for f in fs if sweep else []:
        d = load_dc_pkl(f)
        d["hit_pos"] = d["hit_pos_real"]
        m = import_dc_dict(d, "Button_Press", "real", os.path.relpath(f, REPO), run_validation=False)
        ref = Path(f).stem
        p0 = ch.tip_pos(m.q)[m.contact_frame]
        for dname, dvec in DIRS.items():
            for mag in MAGS:
                if mag == 0.0 and dname != "up":
                    continue
                name = f"sweep__{ref}__{dname}__{int(round(100 * mag)):02d}"
                tgt = p0 + mag * np.asarray(dvec)
                res = correct_to_target(m, tgt, "pelvis", arm="right", max_correction_m=10.0)
                rp = res.report
                index[name] = dict(kind="sweep", ref=ref, dir=dname, mag_cm=int(round(100 * mag)), status=rp.get("status"),
                                   kin_err_mm=1000 * rp.get("kinematic_err_m", float("nan")), contact_frame=int(m.contact_frame),
                                   side="right", win_speed=rp.get("max_joint_speed_window_rad_s"),
                                   win_speed_orig=rp.get("max_joint_speed_window_orig_rad_s"))  # fmt: skip
                if rp.get("status") in ("corrected", "unchanged"):
                    motions[name] = res.motion
    for gd in g2a_dirs:
        src = Path(gd).name
        for f in sorted(glob.glob(str(REPO / gd / "motions" / f"r{g2a_radius:02d}" / "*.npz"))):
            m = load_npz(f)
            cell = Path(f).stem
            side = "left" if (m.end_effector or "").startswith("left") else "right"
            ik = m.provenance.get("ik_correction", {})
            name = f"{src}__{cell}__ik"
            index[name] = dict(kind=src, cell=cell, variant="ik", side=side, contact_frame=int(m.contact_frame),
                               mag_cm=round(100 * float(ik.get("delta_m", 0.0)), 1), status=ik.get("status"))  # fmt: skip
            motions[name] = m
    print(f"{len(motions)} motions (of {len(index)} requested)", flush=True)
    export_motionlib(motions, out / "motions.pkl")
    (out / "index.json").write_text(json.dumps(index, indent=1, default=float))


def report(out: Path) -> None:
    from agentic_humanoids.eval.metrics import ee_metrics, tracking_per_frame
    from agentic_humanoids.eval.telemetry import load_compat_traj

    index = json.loads((out / "index.json").read_text())
    met = json.loads((out / "eval" / "metrics_eval.json").read_text())
    failed = set(str(k) for k in met.get("failed_keys", []))
    tels = load_compat_traj(out / "eval" / "traj.npz")
    with np.load(out / "eval" / "traj.npz", allow_pickle=False) as z:
        ran = {str(k) for k in z["motion_keys"]}  # index entries not exported (e.g. out_of_workspace) were never run
    rows = {}
    for name, info in index.items():
        if name not in ran:
            continue
        if name not in tels:  # ran but terminated before 3 valid frames: a failure with no tracking numbers
            rows[name] = dict(info, failed=True, mpjpe_l_mm=None, hand_local_mm=None, hand_world_mm=None, drift_mm=None,
                              min_dist_mm=None, reached_contact=False)  # fmt: skip
            continue
        t = tels[name]
        cf50 = int(round(2.5 * info["contact_frame"]))
        ee = ee_metrics(t, cf50, side=info["side"])  # wrist_yaw_link marker (the recording has no body quaternions)
        pf = tracking_per_frame(t)
        hit = bool(ee.get("reached_contact"))
        rows[name] = dict(info, failed=name in failed, mpjpe_l_mm=float(pf["mpjpe_l"].mean()),
                          hand_local_mm=ee.get("local_err_at_contact_mm") if hit else None,
                          hand_world_mm=ee.get("ee_err_world_at_contact_mm") if hit else None,
                          drift_mm=ee.get("root_drift_at_contact_mm") if hit else None,
                          min_dist_mm=ee.get("min_dist_to_target_mm") if hit else None,
                          reached_contact=hit)  # fmt: skip
    L = ["# Issue 130 radius experiment: SONIC tracking of arm-IK-corrected stand references", "",
         f"SONIC eval (frozen policy, g1 encoder, DR off, physics-only) of {len(rows)} motions; success = not terminated "
         "(SONIC's height/tilt check); hand = wrist_yaw_link marker (4.2 cm behind the rubber-hand tip; the recorder has no body "
         "quaternions). At the contact frame (eval.ee_metrics): **local** = pelvis-relative hand error robot vs reference "
         "(``local_err_at_contact_mm``, world axes); **world** = robot hand vs the reference hand in the sim world "
         "(``ee_err_world_at_contact_mm`` = root drift + local; after the IK the reference rubber-hand tip is within 0.05 mm of "
         "the target, so this is the hand's world miss measured at the wrist marker; a hand-rotation difference adds up to "
         "4.2 cm x angle at the tip); **drift** = horizontal pelvis drift robot vs "
         "reference; **min** = closest world approach of the hand to the reference hand-at-contact within the interaction "
         "window (``min_dist_to_target_mm``).", ""]  # fmt: skip
    summ = {"sweep": {}, "g2a": {}}
    if any(r["kind"] == "sweep" for r in rows.values()):
        L += ["## Displacement sweep (shipped stand clips, guard off)", "",
              "| displacement (cm) | dir | n | SONIC success | mpjpe_l median (mm) | hand local err at contact median / p90 / max (mm) |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for dname in DIRS:
        for mag in MAGS:
            sel = [r for r in rows.values() if r["kind"] == "sweep" and r["mag_cm"] == int(round(100 * mag)) and (r["dir"] == dname or mag == 0)]
            if not sel:
                continue
            hl = [r["hand_local_mm"] for r in sel if r["hand_local_mm"] is not None]
            succ = sum(not r["failed"] for r in sel)
            key = f"{dname}_{int(round(100 * mag)):02d}"
            summ["sweep"][key] = dict(n=len(sel), success=succ, mpjpe_l_med=_med([r["mpjpe_l_mm"] for r in sel]),
                                      hand_local_med=_med(hl), hand_local_p90=float(np.percentile(hl, 90)) if hl else None,
                                      hand_local_max=float(max(hl)) if hl else None)  # fmt: skip
            s = summ["sweep"][key]
            L.append(f"| {int(round(100 * mag))} | {dname if mag else 'all'} | {len(sel)} | {succ}/{len(sel)} | {_f(s['mpjpe_l_med'])} | "
                     + (f"{s['hand_local_med']:.1f} / {s['hand_local_p90']:.1f} / {s['hand_local_max']:.1f} |" if hl else "- |"))  # fmt: skip
    srcs = sorted({r["kind"] for r in rows.values() if r["kind"] != "sweep"})
    if srcs:
        L += ["", "## G2A per-cell references after IK (best of K; radius subfolder as made)", "",
              "| source | n | SONIC success | correction median / max (cm) | mpjpe_l median (mm) | hand local err median / p90 / max (mm) "
              "| hand world err median / p90 / max (mm) | root drift median / max (mm) |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for src in srcs:
        sel = [r for r in rows.values() if r["kind"] == src]
        hl = [r["hand_local_mm"] for r in sel if r["hand_local_mm"] is not None]
        hw = [r["hand_world_mm"] for r in sel if r["hand_world_mm"] is not None]
        dr = [r["drift_mm"] for r in sel if r["drift_mm"] is not None]
        mags = [r["mag_cm"] for r in sel]
        succ = sum(not r["failed"] for r in sel)
        summ["g2a"][src] = dict(n=len(sel), success=succ, mpjpe_l_med=_med([r["mpjpe_l_mm"] for r in sel]),
                                hand_local_med=_med(hl), hand_local_p90=_pct(hl, 90), hand_local_max=_max(hl),
                                hand_world_med=_med(hw), hand_world_p90=_pct(hw, 90), hand_world_max=_max(hw),
                                drift_med=_med(dr), drift_max=_max(dr), mag_med_cm=_med(mags), mag_max_cm=_max(mags),
                                n_ik_corrected=sum(r.get("status") == "corrected" for r in sel))  # fmt: skip
        s = summ["g2a"][src]
        L.append(f"| {src} | {len(sel)} | {succ}/{len(sel)} | {_f(s['mag_med_cm'])} / {_f(s['mag_max_cm'])} | {_f(s['mpjpe_l_med'])} | "
                 f"{_f(s['hand_local_med'])} / {_f(s['hand_local_p90'])} / {_f(s['hand_local_max'])} | "
                 f"{_f(s['hand_world_med'])} / {_f(s['hand_world_p90'])} / {_f(s['hand_world_max'])} | "
                 f"{_f(s['drift_med'])} / {_f(s['drift_max'])} |")  # fmt: skip
    for src in srcs:
        L += ["", f"### Per cell: {src}", "",
              "| cell (robot_base x, y, z m) | arm | IK status | correction (cm) | SONIC success | mpjpe_l (mm) | hand local err (mm) "
              "| hand world err (mm) | root drift (mm) | min world dist in window (mm) |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for name, r in sorted(((n, r) for n, r in rows.items() if r["kind"] == src), key=lambda kv: _cell_key(kv[1]["cell"])):
            L.append(f"| {r['cell']} | {r['side']} | {r.get('status')} | {r['mag_cm']:.1f} | {'yes' if not r['failed'] else 'NO'} | "
                     f"{_f(r['mpjpe_l_mm'])} | {_f(r['hand_local_mm'])} | {_f(r['hand_world_mm'])} | {_f(r['drift_mm'])} | "
                     f"{_f(r['min_dist_mm'])} |")  # fmt: skip
    L.append("")
    (out / "report.md").write_text("\n".join(L))
    (out / "report.json").write_text(json.dumps({"summary": summ, "rows": rows}, indent=1, default=float))
    print("\n".join(L))


def _med(v: list) -> float | None:
    """Median of the non-None values, None if there are none. ``_med([1, None, 3])`` -> ``2.0``; ``_med([])`` -> ``None``."""
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def _pct(v: list, q: float) -> float | None:
    """Percentile ``q`` of the non-None values. ``_pct([1, 2, 3, 4, 5], 90)`` -> ``4.6``; ``_pct([], 90)`` -> ``None``."""
    v = [x for x in v if x is not None]
    return float(np.percentile(v, q)) if v else None


def _max(v: list) -> float | None:
    """Max of the non-None values. ``_max([1, None, 3])`` -> ``3.0``; ``_max([None])`` -> ``None``."""
    v = [x for x in v if x is not None]
    return float(max(v)) if v else None


def _f(x: float | None) -> str:
    """Table cell: one decimal or '-'. ``_f(12.345)`` -> ``'12.3'``; ``_f(None)`` -> ``'-'``."""
    return "-" if x is None else f"{x:.1f}"


def _cell_key(cell: str) -> tuple[float, float]:
    """Sort key (z, y) of a cell id. ``_cell_key('x0.30_y-0.20_z1.10')`` -> ``(1.1, -0.2)``."""
    y, z = (float(v) for v in cell.split("_y")[1].split("_z"))
    return z, y


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["make", "report"])
    ap.add_argument("--out", default="runs/ik/radius_sonic")
    ap.add_argument("--n-refs", type=int, default=10)
    ap.add_argument("--g2a-dirs", nargs="*", default=["runs/ik/g2a_generated", "runs/ik/g2a_bank"])
    ap.add_argument("--g2a-radius", type=int, default=30, help="radius subfolder (cm) of the G2A motions")
    ap.add_argument("--no-sweep", action="store_true", help="only the G2A per-cell motions")
    a = ap.parse_args()
    t0 = time.time()
    (make(REPO / a.out, a.n_refs, [d for d in a.g2a_dirs if (REPO / d).exists()], a.g2a_radius, not a.no_sweep)
     if a.stage == "make" else report(REPO / a.out))
    print(f"{a.stage} done in {time.time() - t0:.0f}s")
