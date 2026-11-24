#!/usr/bin/env python3
"""Displacement sweep of the target-correcting arm IK (issue 130) on real DreamControl button clips.

Clips (imported with agentic_humanoids.adapter.import_dc, trajgen env):
  * stand: Button_Press_real2 (stand-in-place, root fixed): N clips evenly spread over the 501 shifted variants (different hand targets);
  * walk : Button_Press_sim2 (walk-up-then-press, root moves): first N clips.
For each clip the contact-frame tip target is shifted by {1,3,5,10,15} cm (+25 cm = radius-guard check) along 6 axes + 6 random directions;
the solve is checked independently with the adapter FK (world frame) and the numbers are written to CSV + summary.

Run (CPU only):
    OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/motiongen_ik/exp_ik_correct.py --workers 8 \
        --max-correction 0.5 --out runs/ik/exp_ik_correct > logs/ik/exp_ik_correct.log 2>&1
"""
import argparse
import csv
import glob
import json
import os
import time
import multiprocessing as mp
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
MAGS = (0.01, 0.03, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45)
MAX_CORR = [None]  # set from --max-correction (None = config ik.max_correction_m)


def load_clips(n_stand: int, n_walk: int):
    from agentic_humanoids.adapter.import_dc import import_dc_dict, load_dc_pkl

    clips = []
    root = REPO / "submodules/DreamControl/TrajGen/sample"
    fs = sorted(glob.glob(str(root / "Button_Press_real2/*.pkl")))
    step = max(len(fs) // n_stand, 1)
    for f in fs[::step][:n_stand]:
        d = load_dc_pkl(f)
        d["hit_pos"] = d["hit_pos_real"]  # the importer's tag key; the target itself is recomputed from FK, never trusted
        clips.append(("stand", Path(f).stem, import_dc_dict(d, "Button_Press", "real", f, run_validation=False)))
    for f in sorted(glob.glob(str(root / "Button_Press_sim2/*.pkl")))[:n_walk]:
        d = load_dc_pkl(f)
        clips.append(("walk", Path(f).stem, import_dc_dict(d, "Button_Press", "sim", f, run_validation=False)))
    return clips


def directions(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rnd = rng.normal(size=(6, 3))
    rnd /= np.linalg.norm(rnd, axis=1, keepdims=True)
    return np.vstack([np.eye(3), -np.eye(3), rnd])


def run_clip(args):
    kind, name, m, seed = args[:4]
    from agentic_humanoids.adapter.fk import effector_pos
    from agentic_humanoids.frames import quat_to_mat
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain
    from agentic_humanoids.motiongen.ik.correct import correct_motion

    ch = ArmChain("right")
    cf = m.contact_frame
    p_old = ch.tip_pos(m.q)[cf]
    dirs = directions(seed)
    rows = []
    q0 = m.q.astype(np.float64)
    acc0 = np.abs(np.diff(q0, 2, axis=0)).max() * m.fps**2
    rc = quat_to_mat(m.root_quat[cf].astype(np.float64))
    for mag in MAGS:
        for di, dvec in enumerate(dirs):
            tgt = p_old + mag * dvec
            t = time.time()
            from agentic_humanoids.motiongen.ik.api import with_max_correction
            from agentic_humanoids.motiongen.ik.config import default_config

            cfg = with_max_correction(default_config(), mc) if (mc := args[4] if len(args) > 4 else None) else None
            r = correct_motion(m, tgt, cfg=cfg)
            rp = r.report
            row = dict(kind=kind, clip=name, mag_cm=round(mag * 100), dir=di, status=rp["status"],
                       reason=(r.error.detail.get("reason") if r.error else ""), solve_s=round(time.time() - t, 3))  # fmt: skip
            if rp["status"] in ("corrected", "residual_above_tol"):
                q1 = r.motion.q.astype(np.float64)
                ee = effector_pos(q1[cf : cf + 1], m.root_pos[cf : cf + 1], m.root_quat[cf : cf + 1], m.end_effector)[0]
                tw = rc @ tgt + m.root_pos[cf].astype(np.float64)
                p_new_ik = ch.tip_pos(q1)[cf]
                f0, f1 = rp["window"]
                acc1 = np.abs(np.diff(q1[:, ch.free_idx], 2, axis=0)).max() * m.fps**2
                v0 = np.abs(np.diff(q0[:, ch.free_idx], axis=0)).max() * m.fps
                v1w = rp["max_joint_speed_window_rad_s"]
                row.update(
                    resid_mm=1000 * rp["residual_m"], resid_indep_mm=1000 * float(np.linalg.norm(ee - tw)),
                    resid_window_max_mm=1000 * rp["residual_window_max_m"], achieved_cm=100 * float(np.linalg.norm(p_new_ik - p_old)),
                    vmax_win=v1w, vmax_win_orig=rp["max_joint_speed_window_orig_rad_s"], vmax_clip=rp["max_joint_speed_rad_s"],
                    vmax_orig=v0, speed_bound=rp["speed_bound_rad_s"], limit_viol=rp["limit_violations"],
                    limit_viol_orig=rp["limit_violations_original"], margin_viol=rp["margin_violations"],
                    max_corr_rad=rp["max_abs_correction_rad"], hand_axis_deg=rp["hand_x_axis_change_deg"], iters=rp["iters"],
                    acc_ratio=acc1 / max(acc0, 1e-9), restarted=int(bool(rp.get("restarted"))),
                    other_joints_changed=float(np.abs(np.delete(q1 - q0, ch.free_idx, axis=1)).max()),
                    outside_window_changed=float(np.abs(np.delete(q1 - q0, np.arange(f0, f1 + 1), axis=0)).max()),
                )  # fmt: skip
                if rp["status"] == "residual_above_tol":  # is the target actually reachable (global multi-start IK, same 0.05 rad box)?
                    rng = np.random.default_rng(0)
                    qs = np.repeat(q0[cf : cf + 1], 200, axis=0)  # the clip's own waist/torso pose (waist yaw is often non-zero)
                    qs[:, ch.free_idx] = rng.uniform(ch.lower + 0.05, ch.upper - 0.05, (200, ch.nv))
                    _, e = ch.ik_position(qs, np.tile(tgt, (200, 1)), ch.lower + 0.05, ch.upper - 0.05, iters=150)
                    row["multistart_reachable"] = int(e.min() < 0.003)
            elif rp["status"] == "out_of_workspace":
                row["resid_mm"] = ""
            rows.append(row)
    return rows


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def summarize(rows, out: Path) -> str:
    L = []
    summ = {}
    for kind in ("stand", "walk"):
        L += [f"### {kind} clips ({'Button_Press_real2, root fixed' if kind == 'stand' else 'Button_Press_sim2, walking root'})", "",
              "| shift (cm) | n requested | corrected | out of workspace | rejected (> radius) | residual_above_tol | resid median / p90 / max (mm) | indep. FK resid max (mm) "
              "| achieved-requested mean abs (mm) | max window joint speed (rad/s) | max orig window speed | speed <= 1.2x+0.5 ok | limit violations | max |corr| (rad) | hand-axis change p90 (deg) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for mag in sorted({r["mag_cm"] for r in rows}):
            sel = [r for r in rows if r["kind"] == kind and r["mag_cm"] == mag]
            solved = [r for r in sel if r["status"] in ("corrected", "residual_above_tol")]
            cnt = {s: sum(r["status"] == s for r in sel) for s in ("corrected", "out_of_workspace", "correction_rejected", "residual_above_tol")}
            res = [r["resid_mm"] for r in solved]
            ind = [r["resid_indep_mm"] for r in solved]
            ach = [abs(r["achieved_cm"] - mag) * 10 for r in solved]
            sp = [r["vmax_win"] for r in solved]
            sp0 = [r["vmax_win_orig"] for r in solved]
            okv = sum(r["vmax_win"] <= 1.2 * r["vmax_orig"] + 0.5 + 1e-6 for r in solved)
            lv = sum(max(r["limit_viol"] - r["limit_viol_orig"], 0) for r in solved)
            row = (f"| {mag} | {len(sel)} | {cnt['corrected']} | {cnt['out_of_workspace']} | {cnt['correction_rejected']} | {cnt['residual_above_tol']} | "
                   + (f"{pct(res, 50):.3f} / {pct(res, 90):.3f} / {max(res):.3f} | {max(ind):.3f} | {np.mean(ach):.3f} | {max(sp):.2f} | {max(sp0):.2f} | {okv}/{len(solved)} | {lv} | "
                      f"{max(r['max_corr_rad'] for r in solved):.2f} | {pct([r['hand_axis_deg'] for r in solved], 90):.1f} |" if solved else "- | - | - | - | - | - | - | - | - |"))  # fmt: skip
            L.append(row)
            summ[f"{kind}_{mag}cm"] = dict(n=len(sel), **cnt, resid_med_mm=pct(res, 50), resid_p90_mm=pct(res, 90), resid_max_mm=max(res) if res else None,
                                           indep_max_mm=max(ind) if ind else None, win_speed_max=max(sp) if sp else None, win_speed_orig_max=max(sp0) if sp0 else None,
                                           speed_ok=f"{okv}/{len(solved)}", limit_violations=lv,
                                           max_corr_rad=max((r["max_corr_rad"] for r in solved), default=None),
                                           hand_axis_p90_deg=pct([r["hand_axis_deg"] for r in solved], 90), solve_s_median=pct([r["solve_s"] for r in sel], 50))  # fmt: skip
        L.append("")
    allsolved = [r for r in rows if r["status"] in ("corrected", "residual_above_tol")]
    bad = [r for r in allsolved if r["status"] == "residual_above_tol"]
    L += [f"residual_above_tol cases: {len(bad)}; of these the target is reachable by a global multi-start IK of the arm (200 starts, same "
          f"limit margin, the clip's own waist pose): {sum(int(r.get('multistart_reachable', 0)) for r in bad)} (local-solver failures; the rest "
          f"are infeasible targets at the workspace boundary). Solves rescued by the static-IK restart: "
          f"{sum(int(r.get('restarted', 0) or 0) for r in allsolved)}.", ""]
    L += [f"Solve time median {pct([r['solve_s'] for r in rows], 50):.2f} s, p90 {pct([r['solve_s'] for r in rows], 90):.2f} s (single core, loaded host). "
          f"Other joints changed (max over all solves): {max(r['other_joints_changed'] for r in allsolved):.1e} rad; frames outside the window changed: "
          f"{max(r['outside_window_changed'] for r in allsolved):.1e} rad; peak joint-acceleration ratio corrected/original: median "
          f"{pct([r['acc_ratio'] for r in allsolved], 50):.2f}, max {max(r['acc_ratio'] for r in allsolved):.2f}.", ""]
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-stand", type=int, default=20)
    ap.add_argument("--n-walk", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="runs/ik/exp_ik_correct")
    ap.add_argument("--max-correction", type=float, default=None, help="override ik.max_correction_m (radius guard)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = load_clips(a.n_stand, a.n_walk)
    print(f"{len(clips)} clips", flush=True)
    t0 = time.time()
    jobs = [(k, n, m, 1000 + i, a.max_correction) for i, (k, n, m) in enumerate(clips)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(run_clip, jobs, chunksize=1)
    rows = [r for rr in res for r in rr]
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("kind", "clip", "mag_cm", "dir", "status", "reason"), k))
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    md = summarize(rows, out)
    (out / "summary.md").write_text(md)
    print(md)
    print(f"done in {time.time() - t0:.0f}s; {len(rows)} solves -> {out}")


if __name__ == "__main__":
    main()
