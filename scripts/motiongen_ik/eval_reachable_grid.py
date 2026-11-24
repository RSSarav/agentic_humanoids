#!/usr/bin/env python3
"""G2A check: kinematic target error after the 130 arm IK over the 037 reachable button set. CPU only (trajgen or sonic env).

For every cell of the reachable set (``configs/motiongen/ik.yaml`` ``benchmark``) take K stand-in-place references, run
``correct_to_target(ref, cell, "robot_base")`` (right hand for y <= 0, mirrored left hand for y > 0, pelvis/legs held) for each
correction radius in ``--radii``, and measure the kinematic error (adapter whole-body FK of the effector at the contact frame
vs the target). A cell passes G2A when its best-of-K error is <= ``benchmark.g2a_threshold_m`` (2 cm) with no new joint-limit
violation; G2A holds when >= ``benchmark.g2a_min_fraction`` (80 %) of reachable cells pass. Out-of-workspace cells are run
through the same call only to show they are reported separately (``out_of_workspace``), never counted.

Reference sources:
  * ``generated``: the 032.3 pipeline's stand candidates written by ``gen_reachable_grid.py`` (``--gen-dir``), K per cell.
  * ``bank``: the K shipped DreamControl stand clips (``Button_Press_real2``, 501 clips) whose contact tip is nearest the cell.

Run:
    .envs/trajgen/bin/python scripts/motiongen_ik/eval_reachable_grid.py --source generated --gen-dir runs/ik/gen \
        --out runs/ik/g2a_generated > logs/ik/eval_g2a_generated.log 2>&1
    .envs/trajgen/bin/python scripts/motiongen_ik/eval_reachable_grid.py --source bank --out runs/ik/g2a_bank \
        > logs/ik/eval_g2a_bank.log 2>&1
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
BANK_GLOB = "submodules/DreamControl/TrajGen/sample/Button_Press_real2/*.pkl"


def load_bank():
    """Import the 501 shipped stand clips; returns (names, motions, right-hand contact tips in the pelvis frame)."""
    from agentic_humanoids.adapter.import_dc import import_dc_dict, load_dc_pkl
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    ch = ArmChain("right")
    names, ms, tips = [], [], []
    for f in sorted(glob.glob(str(REPO / BANK_GLOB))):
        d = load_dc_pkl(f)
        d["hit_pos"] = d["hit_pos_real"]
        rel = os.path.relpath(f, REPO)
        m = import_dc_dict(d, "Button_Press", "real", rel, run_validation=False)
        names.append(Path(f).stem)
        ms.append(m)
        tips.append(ch.tip_pos(m.q)[m.contact_frame])
    return names, ms, np.array(tips)


def load_generated(gen_dir: Path, cell_id: str):
    from agentic_humanoids.schemas import load_npz

    files = sorted(glob.glob(str(gen_dir / cell_id / "cand_*.npz")))
    return [(Path(f).stem, load_npz(f)) for f in files]


def run_cell(job):
    """Correct every reference of one cell for every radius; returns per-reference rows."""
    from agentic_humanoids.motiongen.ik.api import correct_to_target, kinematic_target_error, target_to_pelvis
    from agentic_humanoids.motiongen.ik.mirror import mirror_motion

    cell, refs, radii, in_ws, save_dir = job
    rows, best = [], {}
    tgt = np.array([cell["x"], cell["y"], cell["z"]])
    for ref_name, ref in refs:
        tp = target_to_pelvis(ref, tgt, "robot_base")
        side = "left" if tp[1] > 1e-9 else "right"
        pre_ref = mirror_motion(ref) if side == "left" else ref
        pre = kinematic_target_error(pre_ref, tp)
        gen = ref.provenance.get("generator", {})
        for r in radii:
            t = time.time()
            res = correct_to_target(ref, tgt, "robot_base", max_correction_m=r)
            rp = res.report
            err = rp.get("kinematic_err_m", pre)
            limits_ok = bool(rp.get("limits_ok", True))
            row = dict(cell_id=cell["cell_id"], x=cell["x"], y=cell["y"], z=cell["z"], arm=side, in_workspace=in_ws, ref=ref_name,
                       radius_m=r, status=rp.get("status"), error_code=(res.error.code.value if res.error else ""),
                       error_reason=(res.error.detail.get("reason", "") if res.error else ""), pre_err_mm=1000 * pre,
                       post_err_mm=1000 * err, delta_mm=1000 * rp.get("delta_m", float("nan")), limits_ok=limits_ok,
                       residual_mm=1000 * rp["residual_m"] if rp.get("residual_m") is not None else "",
                       win_speed=rp.get("max_joint_speed_window_rad_s", ""), win_speed_orig=rp.get("max_joint_speed_window_orig_rad_s", ""),
                       speed_bound=rp.get("speed_bound_rad_s", ""), hand_rot_deg=rp.get("hand_rot_change_deg", ""),
                       max_corr_rad=rp.get("max_abs_correction_rad", ""), iters=rp.get("iters", ""), solve_s=round(time.time() - t, 3),
                       gen_accepted=gen.get("accepted", ""), gen_hand_err_mm=1000 * gen["hand_error_m"] if "hand_error_m" in gen else "")  # fmt: skip
            rows.append(row)
            key = r
            score = (err if limits_ok else 1e9, err)
            if key not in best or score < best[key][0]:
                best[key] = (score, row, res.motion, pre_ref)
    if save_dir is not None and in_ws:
        from agentic_humanoids.schemas import save_npz

        for r, (_, row, m, ref_m) in best.items():
            d = Path(save_dir) / f"r{int(round(100 * r)):02d}"
            d.mkdir(parents=True, exist_ok=True)
            save_npz(m, str(d / f"{cell['cell_id']}.npz"))
            (d / "refs").mkdir(exist_ok=True)
            save_npz(ref_m, str(d / "refs" / f"{cell['cell_id']}.npz"))  # the reference used (mirrored for the left hand)
    return rows


def summarize(rows, rs_json, radii, thr_m, min_frac, source, k):
    reach_ids = rs_json["reachable_ids"]
    L = [f"# G2A: kinematic target error after arm IK (130) over the reachable set (037) -- references: {source}, best of K={k}", ""]
    L += [f"Reachable cells: {len(reach_ids)} of {rs_json['counts']['cells']} (standoff x = {rs_json['meta']['standoff_m']} m, "
          f"z {rs_json['grid']['z']}, y {rs_json['grid']['y']}); out of workspace: {rs_json['counts']['out_of_workspace']} "
          f"(reported separately, not counted). Gate: error <= {1000 * thr_m:.0f} mm on >= {100 * min_frac:.0f} % of reachable cells.", ""]
    L += ["| correction radius (m) | cells passing | fraction | G2A | best-of-K error median / p90 / max (mm) | pre-IK best error median (mm) "
          "| IK status of the best reference (corrected / rejected >radius / residual>5mm / out_of_ws) |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    summ = {"source": source, "k": k, "n_reachable": len(reach_ids), "threshold_m": thr_m, "min_fraction": min_frac, "radii": {}}
    for r in radii:
        per_cell, pre_cell, stat = {}, {}, {}
        for row in rows:
            if row["radius_m"] != r or not row["in_workspace"]:
                continue
            c = row["cell_id"]
            ok_err = row["post_err_mm"] if row["limits_ok"] else 1e9
            if c not in per_cell or ok_err < per_cell[c]:
                per_cell[c] = ok_err
                stat[c] = row["status"]
            pre_cell[c] = min(pre_cell.get(c, 1e9), row["pre_err_mm"])
        errs = np.array([per_cell.get(c, np.inf) for c in reach_ids])
        npass = int(np.sum(errs <= 1000 * thr_m))
        frac = npass / max(len(reach_ids), 1)
        sc = {s: sum(stat.get(c) == s for c in reach_ids) for s in ("corrected", "correction_rejected", "residual_above_tol", "out_of_workspace")}
        fin = errs[np.isfinite(errs)] if np.isfinite(errs).any() else np.array([np.nan])
        L.append(f"| {r:.2f} | {npass}/{len(reach_ids)} | {100 * frac:.1f} % | {'PASS' if frac >= min_frac else 'FAIL'} | "
                 f"{np.median(fin):.2f} / {np.percentile(fin, 90):.2f} / {fin.max():.2f} | {np.median(list(pre_cell.values())) if pre_cell else float('nan'):.1f} | "
                 f"{sc['corrected']} / {sc['correction_rejected']} / {sc['residual_above_tol']} / {sc['out_of_workspace']} |")  # fmt: skip
        summ["radii"][f"{r:.2f}"] = dict(n_pass=npass, fraction=frac, g2a_pass=bool(frac >= min_frac), err_median_mm=float(np.median(fin)),
                                         err_p90_mm=float(np.percentile(fin, 90)), err_max_mm=float(fin.max()),
                                         pre_err_median_mm=float(np.median(list(pre_cell.values()))) if pre_cell else None, status_of_best=sc,
                                         per_cell_err_mm={c: float(per_cell.get(c, np.inf)) for c in reach_ids})  # fmt: skip
    L.append("")
    # per-cell table at every radius
    L += ["## Per reachable cell (best-of-K error after IK, mm; pre-IK best error in brackets)", "",
          "| cell (y, z) | arm | " + " | ".join(f"r={r:.2f}" for r in radii) + " |", "|---|---|" + "---|" * len(radii)]  # fmt: skip
    pre_all = {}
    for row in rows:
        if row["in_workspace"]:
            pre_all[row["cell_id"]] = min(pre_all.get(row["cell_id"], 1e9), row["pre_err_mm"])
    info = {c["cell_id"]: c for c in rs_json["cells"]}
    for c in reach_ids:
        arm, yz = info[c]["arm"], (info[c]["y"], info[c]["z"])
        vals = [summ["radii"][f"{r:.2f}"]["per_cell_err_mm"][c] for r in radii]
        pre = f" [{pre_all[c]:.0f}]" if c in pre_all else " [no reference]"
        L.append(f"| ({yz[0]:+.1f}, {yz[1]:.1f}) | {arm} | " + " | ".join(f"{v:.1f}" for v in vals) + f"{pre} |")
    L.append("")
    # out of workspace: show the reporting
    oow = [row for row in rows if not row["in_workspace"] and row["radius_m"] == radii[-1]]
    st = {}
    for row in oow:
        st[row["error_reason"] or row["status"]] = st.get(row["error_reason"] or row["status"], 0) + 1
    L += [f"Out-of-workspace cells ({rs_json['counts']['out_of_workspace']}): IK call outcome over their references at r={radii[-1]:.2f}: "
          + ", ".join(f"{k}: {v}" for k, v in sorted(st.items())) + " (not counted in G2A).", ""]  # fmt: skip
    # quality of the solved corrections
    ok = [row for row in rows if row["in_workspace"] and row["status"] == "corrected"]
    if ok:
        L += [f"Corrected solves (all references, all radii): n={len(ok)}; residual median {np.median([r['residual_mm'] for r in ok]):.3f} mm; "
              f"correction size median {np.median([r['delta_mm'] for r in ok]):.0f} mm, max {max(r['delta_mm'] for r in ok):.0f} mm; "
              f"max window joint speed {max(r['win_speed'] for r in ok):.2f} rad/s (original {max(r['win_speed_orig'] for r in ok):.2f}); "
              f"hand-orientation change p90 {np.percentile([r['hand_rot_deg'] for r in ok], 90):.1f} deg; "
              f"solve time median {np.median([r['solve_s'] for r in ok]):.2f} s.", ""]  # fmt: skip
        summ["corrected_quality"] = dict(n=len(ok), residual_median_mm=float(np.median([r["residual_mm"] for r in ok])),
                                         delta_median_mm=float(np.median([r["delta_mm"] for r in ok])),
                                         delta_max_mm=float(max(r["delta_mm"] for r in ok)),
                                         win_speed_max=float(max(r["win_speed"] for r in ok)),
                                         hand_rot_p90_deg=float(np.percentile([r["hand_rot_deg"] for r in ok], 90)),
                                         solve_s_median=float(np.median([r["solve_s"] for r in ok])))  # fmt: skip
    summ["out_of_workspace_outcomes"] = st
    return "\n".join(L), summ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["generated", "bank"], default="generated")
    ap.add_argument("--gen-dir", default="runs/ik/gen")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--radii", type=float, nargs="+", default=None, help="correction radii (m); default: config value and 0.35")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from agentic_humanoids.motiongen.ik.config import load_ik_config
    from agentic_humanoids.motiongen.ik.mirror import mirror_point
    from agentic_humanoids.motiongen.ik.reachable_set import compute_reachable_set

    cfg = load_ik_config()
    radii = a.radii or sorted({cfg.ik.max_correction_m, 0.35})
    out = REPO / (a.out or f"runs/ik/g2a_{a.source}")
    out.mkdir(parents=True, exist_ok=True)
    rs = compute_reachable_set(cfg)
    rs_json = rs.to_json()
    (out / "reachable_set.json").write_text(json.dumps(rs_json, indent=1))
    t0 = time.time()
    jobs = []
    if a.source == "bank":
        names, ms, tips = load_bank()
        h = float(ms[0].root_pos[0, 2])
        print(f"bank: {len(ms)} clips, pelvis {h:.3f} m ({time.time() - t0:.0f}s)", flush=True)
    for cell in rs.cells:
        cj = cell.to_json()
        if a.source == "bank":
            tp = cell.target_robot_base - np.array([0.0, 0.0, h])
            q = mirror_point(tp) if cell.arm == "left" else tp  # compare in the right-hand frame
            idx = np.argsort(np.linalg.norm(tips - q, axis=1))[: a.k]
            refs = [(names[i], ms[i]) for i in idx]
        else:
            refs = load_generated(REPO / a.gen_dir, cell.cell_id) if cell.reachable else []
            if not refs and not cell.reachable:
                # out-of-workspace cells were not generated: show the guard on any generated reference (nearest cell)
                any_dirs = sorted(glob.glob(str(REPO / a.gen_dir / "*" / "cand_0.npz")))
                if any_dirs:
                    from agentic_humanoids.schemas import load_npz

                    refs = [(Path(any_dirs[0]).parent.name + "/cand_0", load_npz(any_dirs[0]))]
            if cell.reachable and not refs:
                print(f"WARNING: no generated references for reachable cell {cell.cell_id}", flush=True)
        jobs.append((cj, refs, radii, cell.reachable, str(out / "motions")))
    with mp.get_context("spawn").Pool(a.workers) as pool:  # spawn: no fork of a JAX-threaded parent
        res = pool.map(run_cell, jobs, chunksize=1)
    rows = [r for rr in res for r in rr]
    keys = list(rows[0].keys())
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    md, summ = summarize(rows, rs_json, radii, cfg.benchmark.g2a_threshold_m, cfg.benchmark.g2a_min_fraction, a.source, a.k)
    summ["wall_s"] = round(time.time() - t0, 1)
    (out / "summary.md").write_text(md)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(md)
    print(f"done in {time.time() - t0:.0f}s; {len(rows)} solves -> {os.path.relpath(out, REPO)}")


if __name__ == "__main__":
    main()
