#!/usr/bin/env python3
"""Reachable-set artifact (issue 037): JSON grid + small plot under runs/ik/. CPU only (trajgen or sonic env).

Writes
  runs/ik/reachable_set.json  benchmark cells (standoff 0.30 m) with arm / reachable / reason / margin, the extra
                              standoff slices of ``benchmark.standoffs_report_m``, the workspace bounding box and the largest
                              fully-reachable (y, z) rectangle per slice, plus the G2A per-cell IK error if a summary is given.
  runs/ik/reachable_set.png   one panel per correction radius: cell grid (z rows x y columns) coloured by state
                              (reachable + G2A pass, reachable + G2A fail, out of workspace) with the error after IK in mm.

    .envs/trajgen/bin/python scripts/motiongen_ik/reachable_set_report.py --g2a runs/ik/g2a_generated/summary.json \
        > logs/ik/reachable_set_report.log 2>&1
"""
import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
# reference palette (dataviz skill, light mode): status good / critical, neutral gray, ink + chrome
GOOD, CRIT, NEUTRAL = "#0ca30c", "#d03b3b", "#f0efec"
INK, INK2, MUTED, SURFACE, BASELINE = "#0b0b0b", "#52514e", "#898781", "#fcfcfb", "#c3c2b7"


def build_json(g2a: dict | None, radii: list[str] | None = None) -> dict:
    from agentic_humanoids.motiongen.ik.config import load_ik_config
    from agentic_humanoids.motiongen.ik.reachable_set import compute_reachable_set
    from agentic_humanoids.motiongen.ik.workspace import reachable_box

    cfg = load_ik_config()
    rs = compute_reachable_set(cfg)
    out = rs.to_json()
    out["slices"] = {}
    for x in cfg.benchmark.standoffs_report_m:
        s = compute_reachable_set(cfg, standoff_m=x)
        out["slices"][f"{x:.2f}"] = {"reachable_ids": [c.cell_id for c in s.reachable], "n_reachable": len(s.reachable),
                                     "rect_right": reachable_box("right", "robot_base", standoff_x=x)["rect"],
                                     "rect_left": reachable_box("left", "robot_base", standoff_x=x)["rect"]}  # fmt: skip
    out["bbox_right"] = reachable_box("right", "robot_base")["bbox"]
    out["bbox_left"] = reachable_box("left", "robot_base")["bbox"]
    if g2a:
        keep = {r: d for r, d in g2a["radii"].items() if not radii or r in radii}
        out["g2a"] = {"source": g2a["source"], "k": g2a["k"], "threshold_m": g2a["threshold_m"], "min_fraction": g2a["min_fraction"],
                      "configured_radius_m": cfg.ik.max_correction_m,
                      "radii": {r: {k: v for k, v in d.items() if k != "per_cell_err_mm"} for r, d in keep.items()},
                      "per_cell_err_mm": {r: d["per_cell_err_mm"] for r, d in keep.items()}}  # fmt: skip
    return out


def plot(js: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Patch

    ys, zs = js["grid"]["y"], js["grid"]["z"]
    cells = {c["cell_id"]: c for c in js["cells"]}
    g2a = js.get("g2a")
    radii = sorted(g2a["per_cell_err_mm"], key=float) if g2a else [None]
    thr = 1000 * g2a["threshold_m"] if g2a else None
    fig, axes = plt.subplots(1, len(radii), figsize=(3.3 * len(radii) + 0.4, 4.1), squeeze=False, facecolor=SURFACE)
    for ax, r in zip(axes[0], radii):
        ax.set_facecolor(SURFACE)
        errs = g2a["per_cell_err_mm"][r] if g2a else {}
        for c in cells.values():
            i, j = ys.index(c["y"]), zs.index(c["z"])
            if not c["reachable"]:
                fc, txt, tc = NEUTRAL, "out", MUTED
            elif c["cell_id"] in errs:
                e = errs[c["cell_id"]]
                ok = e <= thr
                fc, tc = (GOOD if ok else CRIT), "#ffffff"
                val = f"{e:.1f}" if e < 10 else f"{e:.0f}"
                txt = f"{c['arm'][0].upper()}\n{val}" if e < 1e4 else f"{c['arm'][0].upper()}\nno ref"
            else:
                fc, txt, tc = "#ffffff", f"{c['arm'][0].upper()}\nreachable", INK2
            # 2px surface gap between fills, 4px-ish rounded corners
            ax.add_patch(FancyBboxPatch((i + 0.06, j + 0.06), 0.88, 0.88, boxstyle="round,pad=0,rounding_size=0.06",
                                        facecolor=fc, edgecolor=BASELINE if fc == "#ffffff" else fc, linewidth=0.8))  # fmt: skip
            ax.text(i + 0.5, j + 0.5, txt, ha="center", va="center", fontsize=7, color=tc, linespacing=1.15,
                    fontweight="bold" if c["reachable"] else "normal")  # fmt: skip
        ax.set_xlim(0, len(ys))
        ax.set_ylim(0, len(zs))
        ax.set_xticks(np.arange(len(ys)) + 0.5, [f"{y:+.1f}" for y in ys], fontsize=7, color=INK2)
        ax.set_yticks(np.arange(len(zs)) + 0.5, [f"{z:.1f}" for z in zs], fontsize=7, color=INK2)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("y lateral (m)   right hand y <= 0 | left hand y > 0", fontsize=7, color=MUTED)
        ax.set_ylabel("z height above floor (m)", fontsize=7, color=MUTED)
        title = f"correction radius {float(r):.2f} m" if r else "reachable set"
        if r and g2a and abs(float(r) - g2a.get("configured_radius_m", -1)) < 1e-9:
            title += " (configured)"
        if g2a:
            d = g2a["radii"][r]
            title += f"\n{d['n_pass']}/{js['counts']['reachable']} reachable cells <= {thr:.0f} mm ({100 * d['fraction']:.0f} %)"
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_aspect("equal")
    legend = [Patch(facecolor=GOOD, label=f"reachable, error after IK <= {thr:.0f} mm" if g2a else "reachable"),
              Patch(facecolor=CRIT, label=f"reachable, error > {thr:.0f} mm" if g2a else "reachable"),
              Patch(facecolor=NEUTRAL, edgecolor=BASELINE, label="out = out of workspace (not counted)")]  # fmt: skip
    meta = js["meta"]
    fig.legend(handles=legend if g2a else [legend[0], legend[2]], loc="upper center", ncol=3, fontsize=7, frameon=False,
               labelcolor=INK2, bbox_to_anchor=(0.5, 1.0))  # fmt: skip
    src = f" | references: {g2a['source']} (032.3 stand pipeline), best of K={g2a['k']}" if g2a and g2a["source"] == "generated" else (
        f" | references: {g2a['source']}, best of K={g2a['k']}" if g2a else "")
    fig.text(0.01, 0.01, f"cell text: hand (R/L) and kinematic target error after IK (mm){src}\nG1-29 standing (pelvis {meta['pelvis_height_m']} m), tip x = {meta['standoff_m']} m (+{meta['press_depth_m']} m press "
             f"depth), joint margin {meta['joint_margin_rad']} rad", fontsize=6, color=MUTED, linespacing=1.4)  # fmt: skip
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g2a", default=None, help="summary.json of eval_reachable_grid.py (adds the per-cell IK error)")
    ap.add_argument("--out", default="runs/ik")
    ap.add_argument("--radii", nargs="*", default=None, help="radius keys to plot, e.g. 0.15 0.30 (default: all in the summary)")
    a = ap.parse_args()
    g2a = json.loads((REPO / a.g2a).read_text()) if a.g2a else None
    js = build_json(g2a, a.radii)
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "reachable_set.json").write_text(json.dumps(js, indent=1))
    plot(js, out / "reachable_set.png")
    c = js["counts"]
    print(f"reachable {c['reachable']}/{c['cells']}, out of workspace {c['out_of_workspace']} {c['out_of_workspace_by_reason']}")
    print("slices:", {k: v["n_reachable"] for k, v in js["slices"].items()})
    print(f"wrote {a.out}/reachable_set.json, {a.out}/reachable_set.png")


if __name__ == "__main__":
    main()
