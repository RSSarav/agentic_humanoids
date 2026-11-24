#!/usr/bin/env python3
"""Reachability report for the button task (issue 037): which of the proposal's targets are reachable (G1-29, kinematic only).

Run (CPU, maps must exist: see build_workspace.py):
    OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu .envs/trajgen/bin/python scripts/motiongen_ik/workspace_report.py \
        --out runs/motiongen_ik/workspace/report.md
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from agentic_humanoids.motiongen.ik.config import load_ik_config
from agentic_humanoids.motiongen.ik.workspace import get_workspace, is_reachable, proposal_grid, reachable_box

STANDOFFS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55)
ZS = (1.0, 1.1, 1.2, 1.3, 1.4, 1.5)


def grid_md(g) -> str:
    ys = g["y"]
    lines = ["| z \\ y (m) | " + " | ".join(f"{y:+.1f}" for y in ys) + " |", "|---|" + "---|" * len(ys)]
    for j, z in reversed(list(enumerate(g["z"]))):
        lines.append(f"| {z:.1f} | " + " | ".join("Y" if g["reachable"][0, j, k] else "." for k in range(len(ys))) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/motiongen_ik/workspace/report.md")
    a = ap.parse_args()
    cfg = load_ik_config()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    L: list[str] = []
    res: dict = {"standoffs": STANDOFFS, "z": ZS}
    r, l = get_workspace("right"), get_workspace("left")
    rf, lf = get_workspace("right", "free"), get_workspace("left", "free")
    L += ["# Reachability of the G1-29 arms (issue 037)", "",
          "Kinematic only (no balance, no self/environment collision). Tip = `rubber_hand` origin (DC `hit_pos` frame, 41.6 mm from `wrist_yaw_link`). "
          "Pelvis upright, waist fixed at 0 unless stated. Joint-limit margin 0.05 rad (the brief's '5 cm joint-limit margin' read as 0.05 rad; "
          "a 5 cm *spatial* margin is also tabulated). Voxel 2 cm; boundary uncertainty about one voxel.", "",
          f"Maps: {r.meta['n_samples']:,} random in-limit configurations per map + IK boundary refinement "
          f"(refined voxels right: {r.meta['n_refined_voxels']}); limits from {r.meta['limits_source']}.", ""]
    # ---- map statistics
    v = cfg.workspace.voxel_m
    L += ["## Map statistics (pelvis frame)", "", "| map | reachable volume (m^3, 0.05 rad) | x range | y range | z range |", "|---|---|---|---|---|"]
    for name, ws in (("right arm, waist fixed", r), ("left arm, waist fixed", l), ("right arm + waist yaw", rf), ("left arm + waist yaw", lf)):
        occ = ws.occupancy(0.05)
        idx = np.argwhere(occ)
        lo, hi = ws.origin + idx.min(0) * v, ws.origin + (idx.max(0) + 1) * v
        L.append(f"| {name} | {occ.sum() * v**3:.3f} | {lo[0]:+.2f}..{hi[0]:+.2f} | {lo[1]:+.2f}..{hi[1]:+.2f} | {lo[2]:+.2f}..{hi[2]:+.2f} |")
        res[name] = dict(volume_m3=float(occ.sum() * v**3), lo=lo.tolist(), hi=hi.tolist())
    iou = np.logical_and(r.occupancy(0.05), l.occupancy(0.05)[:, ::-1]).sum() / np.logical_or(r.occupancy(0.05), l.occupancy(0.05)[:, ::-1]).sum()
    res["mirror_iou"] = float(iou)
    L += ["", f"Left map vs right map mirrored in y: IoU {iou:.3f} (the arms are kinematically mirror images; mirroring is justified).", ""]
    # ---- proposal grids
    h0 = cfg.workspace.pelvis_height_stand_m
    L += ["## Proposal grid z in [1.0,1.5] m x y in [-0.4,0.4] m x standoff 0.30-0.55 m (robot_base frame, z above the floor)", "",
          "Y = reachable. y < 0 right arm; y > 0 the left arm (mirror rule, user decision).", ""]
    summary_rows = []
    for h in cfg.workspace.pelvis_heights_m:
        for variant, kw in (("auto (mirror) 0.05 rad", dict(arms="auto")), ("right arm only 0.05 rad", dict(arms="right")),
                            ("auto + 5 cm spatial margin", dict(arms="auto", margin=0.05)), ("auto, no joint margin", dict(arms="auto", joint_margin_rad=0.0)),
                            ("auto, waist yaw free (upper bound)", dict(arms="auto", waist_yaw="free"))):
            if h != h0 and not variant.startswith("auto (mirror)"):
                continue
            tot = tot_main = 0
            per_x = {}
            for x in STANDOFFS:
                g = proposal_grid(standoffs=(x,), heights_z=ZS, pelvis_height_m=h, cfg=cfg, **kw)
                per_x[x] = g["n_reachable"]
                tot += g["n_reachable"]
                if 0.30 <= x <= 0.50 + 1e-9:
                    tot_main += g["n_reachable"]
                if variant.startswith("auto (mirror)") and h in (h0, 0.65) or (variant.startswith("auto + 5") and h == h0):
                    L += [f"### pelvis {h:.3f} m, {variant}, standoff x = {x:.2f} m ({g['n_reachable']}/{g['n']})", "", grid_md(g), ""]
            n_main = len([x for x in STANDOFFS if x <= 0.5 + 1e-9]) * len(ZS) * 9
            summary_rows.append((h, variant, tot_main, n_main, per_x))
            res.setdefault("summary", []).append(dict(pelvis_m=h, variant=variant, reachable_main=tot_main, total_main=n_main,
                                                      per_standoff={str(k): int(v_) for k, v_ in per_x.items()}))
    L += ["## Summary (reachable cells of the 6 z x 9 y grid per standoff; main set = standoffs 0.30-0.50, 5 depths x 54 = 270 cells)", "",
          "| pelvis (m) | variant | " + " | ".join(f"x={x:.2f}" for x in STANDOFFS) + " | main set 0.30-0.50 |", "|---|---|" + "---|" * (len(STANDOFFS) + 1)]
    for h, var, tm, nm, per_x in summary_rows:
        L.append(f"| {h:.3f} | {var} | " + " | ".join(f"{per_x[x]}/54" for x in STANDOFFS) + f" | {tm}/{nm} |")
    # ---- maximum height / lateral reach per standoff + boxes
    L += ["", "## Reachable box per standoff (stand, 0.778 m, right arm, 0.05 rad; largest fully-reachable y-z rectangle, robot_base frame)", "",
          "| standoff x (m) | y range (m) | z range (m) | area (m^2) | max reachable z at y=-0.1 | max reachable z at y=-0.3 |", "|---|---|---|---|---|---|"]
    for x in STANDOFFS:
        b = reachable_box("right", "robot_base", x, cfg=cfg)["rect"]
        zmax = {}
        for y in (-0.1, -0.3):
            zz = np.arange(0.6, 1.8, 0.01)
            ok = [is_reachable([x, y, z], "robot_base", "right", cfg=cfg).reachable for z in zz]
            zmax[y] = round(float(zz[ok].max()), 2) if any(ok) else None
        res.setdefault("boxes", {})[str(x)] = dict(rect=b, zmax=zmax)
        if b:
            L.append(f"| {x:.2f} | {b['y'][0]:+.2f}..{b['y'][1]:+.2f} | {b['z'][0]:.2f}..{b['z'][1]:.2f} | {b['area_m2']:.3f} | {zmax[-0.1]} | {zmax[-0.3]} |")
        else:
            L.append(f"| {x:.2f} | none | none | 0 | {zmax[-0.1]} | {zmax[-0.3]} |")
    bb = reachable_box("right", "robot_base", cfg=cfg)["bbox"]
    L += ["", f"Overall bounding box of the right-arm reachable set at stand height (robot_base): lo {bb['lo']}, hi {bb['hi']}.", ""]
    res["bbox_right_stand"] = bb
    # ---- independent check: multi-start IK per proposal cell (right arm, all 9 y) vs the map
    from agentic_humanoids.motiongen.ik.arm_chain import ArmChain

    ch = ArmChain("right")
    rng = np.random.default_rng(0)
    cells = [(x, y, z) for x in (0.30, 0.35, 0.40, 0.45, 0.50) for z in ZS for y in np.round(np.linspace(-0.4, 0.4, 9), 2)]
    nst = 120
    agree = fp = fn = 0
    fp_edge = fn_edge = 0
    for x, y, z in cells:
        tgt = np.array([x, y, z - h0])
        q0 = np.zeros((nst, 29))
        q0[:, ch.free_idx] = rng.uniform(ch.lower + 0.05, ch.upper - 0.05, (nst, ch.nv))
        _, err = ch.ik_position(q0, np.tile(tgt, (nst, 1)), ch.lower + 0.05, ch.upper - 0.05, iters=120)
        ik_ok = bool(err.min() < 0.003)
        rr = is_reachable([x, y, z], "robot_base", "right", pelvis_height_m=h0, cfg=cfg)
        if rr.reachable == ik_ok:
            agree += 1
        elif rr.reachable:
            fp += 1
            fp_edge += abs(rr.margin_m) < 0.03
        else:
            fn += 1
            fn_edge += abs(rr.margin_m) < 0.03
    res["multistart_check"] = dict(cells=len(cells), agree=agree, map_only=fp, ik_only=fn, map_only_within_3cm_of_boundary=int(fp_edge),
                                   ik_only_within_3cm_of_boundary=int(fn_edge))
    L += ["## Independent check: multi-start IK per cell vs the map (right arm, 0.05 rad box, 120 random starts, 3 mm)", "",
          f"{len(cells)} cells (x 0.30-0.50, z 1.0-1.5, y -0.4..0.4): agree {agree}; map says reachable but IK does not {fp} "
          f"({int(fp_edge)} within 3 cm of the map boundary); IK reaches but map says not {fn} ({int(fn_edge)} within 3 cm of the boundary).", ""]
    # ---- latency
    pts = np.random.default_rng(0).uniform([0.1, -0.5, 0.7], [0.7, 0.5, 1.6], (1000, 3))
    ts = []
    for p in pts:
        t = time.perf_counter()
        is_reachable(p, "robot_base", "auto", cfg=cfg)
        ts.append((time.perf_counter() - t) * 1000)
    res["latency_ms"] = dict(p50=float(np.percentile(ts, 50)), p99=float(np.percentile(ts, 99)), max=float(max(ts)))
    L += [f"`is_reachable` latency over 1000 queries: p50 {res['latency_ms']['p50']:.3f} ms, p99 {res['latency_ms']['p99']:.3f} ms, max {res['latency_ms']['max']:.3f} ms.", ""]
    out.write_text("\n".join(L))
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("wrote", out)


if __name__ == "__main__":
    main()
