#!/usr/bin/env python
"""M0a probe (kinematic, CPU): where can 3 buckets stand so the robot places a held 6 cm cube into each from ONE stance?

Sweeps bucket centres (``configs/sim/scenes/sort_bins.yaml``: arcs around the pelvis, on the floor and on 0.3 / 0.5 m
stands) for the right and the left hand through the 083 place planner (``orchestrator.pick.place_search.
closest_reachable_release``, numbers from ``configs/orchestrator_pick.yaml`` ``place``), starting from the kinematic held
pose after a standing side pick (``orchestrator.pick.sort_reach_ik.held_state``; **grasp = attachment abstraction**).
Then re-checks every usable (cell, hand) from perturbed stances (``stance.perturbations``: dx toward the table, dy
along it, dyaw), picks diverse 3-bucket layouts (``orchestrator.pick.sort_reach.select_layouts``) and records the decision: A (3/3 reachable from one stance, the layouts to
use) or B (walking needed). No SONIC, no physics, no collision of the arm with the bucket walls: kinematic only.

Outputs in ``<runs_dir>/<tag>/``: ``cells.jsonl`` (one row per cell), ``robustness.jsonl``, ``summary.json``
(decision, layouts, counts), ``table.md``, ``reach_map.png`` (predicted cube centre per cell, top view per stand x
hand) and ``layouts.png``.

Usage (sonic env, CPU):
    CUDA_VISIBLE_DEVICES= .envs/sonic/bin/python scripts/orchestrator/sort_reach_map.py --tag v1 --workers 16

Example output:
    decision A: 6 layouts with 3/3 buckets reachable (margin tier) from one stance
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agentic_humanoids.orchestrator.pick.config import load_pick_config  # noqa: E402
from agentic_humanoids.orchestrator.pick.sort_reach import (  # noqa: E402
    Cell, candidates_robust, load_sort_bins_config, perturbation_counts, perturbation_label, robust_of, select_layouts, sites_of, sweep_cells, table_rb_aabb)
from agentic_humanoids.orchestrator.pick.sort_reach_ik import evaluate_cell, held_state  # noqa: E402

_W: dict[str, Any] = {}


def _init(sort_set: list[str], pick_set: list[str], held: dict) -> None:
    _W.update(cfg=load_sort_bins_config(sort_set), pcfg=load_pick_config(pick_set), held=held)


def _job(a: tuple[dict, tuple[float, float, float]]) -> dict:
    cell, delta = Cell(**a[0]), a[1]
    return evaluate_cell(cell, _W["held"][cell.hand], _W["cfg"], _W["pcfg"], delta=delta)


def _counts(rows: list[dict]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        lab = r["status"] if r["status"] != "reachable" else f"reachable_{r['tier']}"
        out.setdefault(f"stand {r['stand_m']:.1f} m / {r['hand']}", Counter())[lab] += 1
    return {k: dict(v) for k, v in out.items()}


def _grid_table(rows: list[dict], cfg) -> list[str]:
    sym = {"blocked": "·", "unreachable": "x"}
    lines = []
    for h in cfg.sweep.stands_m:
        for hand in cfg.sweep.hands:
            lines += [f"\n**stand {h:.1f} m, {hand} hand** (M = margin tier, D = detector tier, x = unreachable, · = blocked; "
                      "number = predicted cube centre from the opening centre, mm)\n",
                      "| r \\ angle | " + " | ".join(f"{a:g}" for a in cfg.sweep.angles_deg) + " |",
                      "|---" * (len(cfg.sweep.angles_deg) + 1) + "|"]  # fmt: skip
            for rad in cfg.sweep.radii_m:
                cells = []
                for a in cfg.sweep.angles_deg:
                    r = next(x for x in rows if x["radius_m"] == rad and x["angle_deg"] == a and x["stand_m"] == h and x["hand"] == hand)
                    cells.append(sym.get(r["status"]) or f"{r['tier'][0].upper()}{r['from_centre_mm']:.0f}")
                lines.append(f"| {rad:.2f} | " + " | ".join(cells) + " |")
    return lines


STATUS = {"margin": ("#0aac23", "o", "reachable (margin)"), "detector": ("#fbb315", "^", "reachable (detector bound only)"),
          "unreachable": ("#dc3c3d", "x", "unreachable"), "blocked": ("#c8c8c8", "s", "blocked (robot / table)")}  # fmt: skip


def _draw_scene(ax, cfg, pcfg) -> None:
    from matplotlib.patches import Rectangle

    def box(lo, hi, **kw):  # robot_base (x, y) box -> plot (-y, x)
        ax.add_patch(Rectangle((-hi[1], lo[0]), hi[1] - lo[1], hi[0] - lo[0], zorder=0, **kw))

    lo, hi = table_rb_aabb(pcfg, cfg)
    box(lo, hi, fc="#e9dfd3", ec="#8a6d4b", lw=1)
    r = np.asarray(cfg.keepout.robot_rb)
    box(r[0], r[1], fc="#eeeeee", ec="#666666", lw=1, ls="--")
    ax.annotate("", xy=(0, 0.15), xytext=(0, 0), arrowprops={"arrowstyle": "->", "color": "#191919"})
    ax.text(0.0, 0.5 * (lo[0] + hi[0]), "table", ha="center", va="center", fontsize=7, color="#666666")
    ax.set_aspect("equal")
    ax.grid(color="#eeeeee", lw=0.5)
    ax.tick_params(labelsize=7, colors="#666666")


def plot_reach_map(rows: list[dict], cfg, pcfg, path: Path) -> None:
    """Top view (robot_base y to the left = plot x reversed) per stand x hand: bucket centre coloured by status, and
    for reachable cells a 2px line from the bucket centre to the predicted cube centre (scaled x3)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    S, H = cfg.sweep.stands_m, cfg.sweep.hands
    fig, axes = plt.subplots(len(S), len(H), figsize=(5.2 * len(H), 4.6 * len(S)), squeeze=False)
    for i, h in enumerate(S):
        for j, hand in enumerate(H):
            ax = axes[i, j]
            _draw_scene(ax, cfg, pcfg)
            for r in rows:
                if r["stand_m"] != h or r["hand"] != hand:
                    continue
                st = r["tier"] if r["status"] == "reachable" else r["status"]
                c, m, _ = STATUS[st]
                x, y = r["xy_rb"]
                ax.scatter(-y, x, c=c, marker=m, s=26 if st != "blocked" else 10, linewidths=1.2, zorder=3)
                if r["status"] == "reachable":
                    d = 3e-3 * np.asarray(r["pred_rel_mm"][:2])
                    ax.plot([-y, -y - d[1]], [x, x + d[0]], color="#191919", lw=1, zorder=4)
            ax.set_title(f"stand {h:.1f} m (rim {h + cfg.bucket.floor_thickness_m + cfg.bucket.inner_size[2]:.2f} m), {hand} hand",
                         fontsize=9, color="#191919")  # fmt: skip
            ax.set_xlabel("robot_base -y (m, robot's right is +)", fontsize=7, color="#666666")
            ax.set_ylabel("robot_base x (m, forward)", fontsize=7, color="#666666")
            ax.set_xlim(-0.8, 0.8)
            ax.set_ylim(-0.8, 0.95)
    handles = [plt.Line2D([], [], color=c, marker=m, ls="", label=lab) for c, m, lab in STATUS.values()]
    handles.append(plt.Line2D([], [], color="#191919", lw=1, label="offset of predicted cube centre (x3)"))
    fig.suptitle("M0a sort reach map (kinematic): bucket centres from one standing stance", fontsize=11, y=0.997)
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.985))
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_layouts(layouts: list[list[dict]], cfg, pcfg, path: Path) -> None:
    """One panel per chosen layout: bucket openings, the usable band (inside by r + opening_margin_m) and the predicted
    cube centre of each hand that reaches it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    n = max(1, len(layouts))
    cols = min(3, n)
    rws = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rws, cols, figsize=(4.6 * cols, 4.4 * rws), squeeze=False)
    ih = np.asarray(cfg.bucket.inner_size[:2]) / 2
    m = cfg.cube_size_m / 2 + pcfg.place.opening_margin_m
    hand_mark = {"right": ("o", "#191919"), "left": ("D", "#666666")}
    for k, ax in enumerate(axes.flat):
        if k >= len(layouts):
            ax.axis("off")
            continue
        _draw_scene(ax, cfg, pcfg)
        for b, col in zip(layouts[k], cfg.bucket.colors):
            x, y = b["xy_rb"]
            ax.add_patch(Rectangle((-y - ih[1], x - ih[0]), 2 * ih[1], 2 * ih[0], fc="none", ec=col, lw=2))
            ax.add_patch(Rectangle((-y - ih[1] + m, x - ih[0] + m), 2 * (ih[1] - m), 2 * (ih[0] - m), fc="none", ec=col, lw=0.8, ls=":"))
            for hand, v in b["by_hand"].items():
                d = np.asarray(v["pred_rel_mm"][:2]) / 1000
                mk, c = hand_mark[hand]
                ax.scatter(-y - d[1], x + d[0], marker=mk, c=c, s=22, zorder=4)
            ax.text(-y, x + ih[0] + 0.03, f"{col} {b['stand_m']:.1f} m", ha="center", fontsize=7, color="#191919")
        ax.set_title(f"layout {k}", fontsize=9)
        ax.set_xlabel("robot_base -y (m, robot's right is +)", fontsize=7, color="#666666")
        ax.set_ylabel("robot_base x (m, forward)", fontsize=7, color="#666666")
        ax.set_xlim(-0.8, 0.8)
        ax.set_ylim(-0.8, 0.95)
    handles = [plt.Line2D([], [], marker=mk, color=c, ls="", label=f"cube centre, {h} hand") for h, (mk, c) in hand_mark.items()]
    handles.append(plt.Line2D([], [], color="#666666", ls=":", label="usable band (r + opening margin)"))
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--set", action="append", default=[], help="sort_bins.yaml override a.b=value")
    ap.add_argument("--pick-set", action="append", default=[], help="orchestrator_pick.yaml override a.b=value")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="first N cells only (timing)")
    ap.add_argument("--reuse-cells", default="", help="tag of an earlier run whose cells.jsonl replaces the nominal sweep")
    a = ap.parse_args()
    cfg, pcfg = load_sort_bins_config(a.set), load_pick_config(a.pick_set)
    out = REPO / cfg.runs_dir / a.tag
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    held = {h: held_state(h, cfg, pcfg) for h in cfg.sweep.hands}
    for h, s in held.items():
        print(f"held {h}: cube {s['cube_w']} grasp IK {s['grasp_ik_err_mm']} mm, lift IK {s['lift_ik_err_mm']} mm, "
              f"cube lifted to {s['cube_lifted_w']}, relp {np.round(s['relp'], 4).tolist()}", flush=True)  # fmt: skip
    cells = sweep_cells(cfg)
    if a.limit:
        cells = cells[: a.limit]
    nl, lc = cfg.layouts.n_layouts, cfg.layouts
    with Pool(a.workers, initializer=_init, initargs=(a.set, a.pick_set, held)) as pool:
        if a.reuse_cells:  # nominal sweep from an earlier run (same sweep config)
            rows = [json.loads(x) for x in open(REPO / cfg.runs_dir / a.reuse_cells / "cells.jsonl")]
        else:
            rows = pool.map(_job, [(c.model_dump(), (0.0, 0.0, 0.0)) for c in cells], chunksize=1)
        with open(out / "cells.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(f"sweep: {len(rows)} cells in {time.time() - t0:.0f} s", flush=True)
        # robustness: every nominally usable (cell, hand) again from every perturbed stance
        cand = sites_of(rows, cfg)
        perts = [tuple(float(v) for v in d) for d in cfg.stance.perturbations]
        by_key = {(tuple(r["xy_rb"]), r["stand_m"], r["hand"]): r for r in rows}
        jobs = [(Cell(**{k: by_key[(tuple(s["xy_rb"]), s["stand_m"], hd)][k] for k in ("radius_m", "angle_deg", "stand_m", "hand")}).model_dump(), sh)
                for s in cand for hd in s["hands"] for sh in perts]  # fmt: skip
        rob = pool.map(_job, jobs, chunksize=1)
    with open(out / "robustness.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rob)
    print(f"robustness: {len(rob)} perturbed cells ({time.time() - t0:.0f} s)", flush=True)
    robust = robust_of(rob, cfg)
    plab = [perturbation_label(d) for d in perts]
    shift_status = {(r["key"], r["hand"], perturbation_label(r["stance_delta"])): r["status"] if r["status"] != "reachable" else r["tier"] for r in rob}
    per_pert = perturbation_counts(rob, cfg)
    by_axis = {}  # layouts if only the single-axis perturbations of one axis were required (which axis limits the decision)
    for i, ax_name in enumerate(("x", "y", "yaw")):
        labs = {perturbation_label(d) for d in perts if d[i] != 0 and sum(v != 0 for v in d) == 1}
        if labs:
            rob_ax = robust_of([r for r in rob if perturbation_label(r["stance_delta"]) in labs], cfg)
            by_axis[ax_name] = len(select_layouts(sites_of(rows, cfg, rob_ax), cfg))
    sites_nom, sites_rob = sites_of(rows, cfg), sites_of(rows, cfg, robust)
    lay_nom = select_layouts(sites_nom, cfg)
    lay_rob = select_layouts(sites_rob, cfg) if lc.require_robust else lay_nom
    layouts = lay_rob if lc.require_robust else lay_nom
    for lay in lay_nom + lay_rob:
        for b in lay:
            key = {hd: by_key[(tuple(b["xy_rb"]), b["stand_m"], hd)]["key"] for hd in b["hands"]}
            b["shifted"] = {hd: {lab: shift_status.get((key[hd], hd, lab)) for lab in plab} for hd in b["hands"]}
    if len(layouts) >= nl:
        decision = "A"
    elif layouts:
        decision = "A-partial"
    else:
        decision = "B"
    counts = _counts(rows)
    summary = {"decision": decision, "n_layouts_wanted": nl, "n_layouts_nominal": len(lay_nom), "n_layouts_robust": len(lay_rob),
               "n_sites_nominal": len(sites_nom), "n_sites_robust": len(sites_rob), "require_tier": lc.require_tier,
               "require_robust": lc.require_robust, "stance_perturbations": [list(d) for d in perts], "per_perturbation": per_pert,
               "n_layouts_robust_by_axis": by_axis, "counts": counts,
               "layouts": layouts, "layouts_nominal": lay_nom, "robust_cells": sum(robust.values()), "shift_checked_cells": len(robust),
               "held": {h: {k: v for k, v in s.items() if k not in ("q_from", "root_pos", "root_quat")} | {"relp": np.round(s["relp"], 4).tolist()}
                        for h, s in held.items()},
               "wall_s": round(time.time() - t0, 1), "cell_wall_s_median": float(np.median([r["wall_s"] for r in rows if "wall_s" in r] or [0])),
               "config": cfg.model_dump(mode="json")}  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    md = [f"# M0a sort reach map ({a.tag})\n",
          f"Decision: **{decision}**. Layouts with 3/3 buckets at tier `{lc.require_tier}` from the nominal stance: {len(lay_nom)} "
          f"({len(sites_nom)} sites); also from every perturbed stance {plab}: {len(lay_rob)} "
          f"({len(sites_rob)} sites; {sum(robust.values())} of {len(robust)} (cell, hand) pairs robust). Bearing range {list(lc.angle_range_deg)} deg.\n",
          f"Layouts robust to one perturbation axis only: {by_axis}.\n",
          "| perturbation | (cell, hand) pairs still reachable | of | blocked |", "|---|---|---|---|"]
    md += [f"| {k} | {v['reached']} | {v['of']} | {v['blocked']} |" for k, v in per_pert.items()]
    md += ["",
          "| stand / hand | counts |", "|---|---|"]  # fmt: skip
    md += [f"| {k} | {v} |" for k, v in counts.items()]
    sections = [("Layouts (used)", layouts)] + ([("Layouts from the nominal stance only", lay_nom)] if lc.require_robust else [])
    for name, lays in sections:
        md += [f"\n## {name}: robot_base xy (m), stand (m), hands, cube centre from opening centre (mm), status at perturbed stances\n",
               "| layout | bucket | xy_rb | stand | hands | from_centre_mm | perturbed stances |", "|---|---|---|---|---|---|---|"]  # fmt: skip
        for k, lay in enumerate(lays):
            for b, col in zip(lay, cfg.bucket.colors):
                fc = {h: v["from_centre_mm"] for h, v in b["by_hand"].items()}
                md.append(f"| {k} | {col} | {b['xy_rb']} | {b['stand_m']} | {','.join(b['hands'])} | {fc} | {b['shifted']} |")
    md += _grid_table(rows, cfg) if not a.limit else []
    (out / "table.md").write_text("\n".join(md) + "\n")
    plot_reach_map(rows, cfg, pcfg, out / "reach_map.png")
    plot_layouts(layouts or lay_nom, cfg, pcfg, out / "layouts.png")
    mine = [[(b["xy_rb"], b["stand_m"]) for b in lay] for lay in layouts]
    rec = [[(list(b["xy_rb"]), b["stand_m"]) for b in lay] for lay in lc.candidates]
    cand_ok = candidates_robust(lc.candidates, rows, robust)
    summary["recorded_candidates_robust"] = cand_ok
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"recorded layouts.candidates match this run: {mine == rec}; recorded layouts still 3/3 from every perturbed stance: "
          f"{sum(cand_ok)}/{len(cand_ok)}")  # fmt: skip
    print(f"counts: {json.dumps(counts)}")
    print(f"per perturbation (cell, hand) pairs still reachable: {json.dumps(per_pert)}")
    print(f"layouts robust to one axis only: {json.dumps(by_axis)}")
    print(f"decision {decision}: layouts with 3/3 buckets ({lc.require_tier} tier): nominal stance {len(lay_nom)}, robust to "
          f"{plab} {len(lay_rob)}; outputs in {out.relative_to(REPO)} ({time.time() - t0:.0f} s)")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
