"""Markdown tables of the 071 tabletop, 068 waist-yaw and C3p pelvis-estimator numbers (from the eval JSON files).

  .envs/sonic/bin/python scripts/perception/make_tabletop_report.py --tabletop runs/perception/tabletop \
      --c3p runs/perception/c3p > runs/perception/tabletop_c3p_numbers.md

Pure file reading (any env, CPU). The tables are pasted into internal/results/phase3_M3B_tabletop.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])


def _f(st: dict | None, key: str = "p95", nd: int = 1) -> str:
    if not st or not st.get("n"):
        return "-"
    return f"{st['median']:.{nd}f} / {st[key]:.{nd}f} / {st['max']:.{nd}f}"


def tabletop_table(rep: dict) -> str:
    """071 table: one row per variant (median / p95 / max).

    Example:
        >>> print(tabletop_table({}).splitlines()[0][:30])
        | variant | tier | detected | t
    """
    lines = ["| variant | tier | detected | table height err mm | side-grasp err mm | centre err mm | top-grasp err mm | "
             "height err mm | approach err deg | 037 agree | box face flips | wall s (20 frames) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in rep.items():
        a = v["aggregate"]
        lines.append(f"| {k} | {v.get('describe', '')} | {a['detection_rate']:.2f} ({a['n_objects']}) | "
                     f"{_f(a['table_err_mm'])} | {_f(a['grasp_err_mm'])} | {_f(a['center_err_mm'])} | "
                     f"{_f(a['top_grasp_err_mm'])} | {_f(a['height_err_mm'])} | {_f(a['approach_err_deg'])} | "
                     f"{a.get('reach_agreement')} | {a.get('approach_face_flips')} | {v.get('wall_s')} |")
    return "\n".join(lines)


def per_class_table(rep: dict) -> str:
    """Side-grasp error per class (median / p95 / max mm) and detection rate per variant.

    Example:
        >>> per_class_table({}).splitlines()[1]
        '|---|'
    """
    classes = sorted({c for v in rep.values() for c in v["aggregate"]["per_class"]})
    lines = ["| variant | " + " | ".join(f"{c}: det / grasp err mm" for c in classes) + " |",
             "|---|" + "---|" * len(classes)]
    for k, v in rep.items():
        pc = v["aggregate"]["per_class"]
        lines.append(f"| {k} | " + " | ".join(
            f"{pc[c]['detection_rate']:.2f} / {_f(pc[c]['grasp_err_mm'])}" if c in pc else "-" for c in classes) + " |")
    return "\n".join(lines)


def calib_table(cal: dict) -> str:
    """068 table: standing vs after the waist yaw.

    Example:
        >>> calib_table({}).splitlines()[0][:12]
        '| condition |'
    """
    lines = ["| condition | frames | waist yaw measured deg (mean) | FK vs Isaac camera max mm / deg | wall back-proj p95 mm "
             "(max over frames) | marker back-proj p95 mm | cap face within r | normals p95 deg | oracle button err mm "
             "(median / p95 / max) |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in cal.items():
        lines.append(f"| {k} | {v['frames']} | {v['waist_yaw_measured_deg'].get('mean')} | {v['extrinsics_pos_mm_max']} / "
                     f"{v['extrinsics_rot_deg_max']} | {v['wall_backproj_p95_mm'].get('max')} | "
                     f"{v['marker_backproj_p95_mm'].get('max')} | {v['cap_within_radius_frac_min']} | "
                     f"{v['normals_p95_deg_max']} | {_f(v['oracle_button_err_mm'])} |")
    return "\n".join(lines)


def pelvis_table(rep: dict) -> str:
    """C3p table: per variant x set.

    Example:
        >>> pelvis_table({}).splitlines()[0][:12]
        '| variant | s'
    """
    lines = ["| variant | set | estimated | landmark | pelvis pos err mm | yaw err deg | target-in-pelvis err mm |",
             "|---|---|---|---|---|---|---|"]
    for k, sets in rep.items():
        for s, v in sets.items():
            lines.append(f"| {k} | {s} | {v['ok']}/{v['n']} | {v['landmarks']} | {_f(v['pos_err_mm'])} | "
                         f"{_f(v['yaw_err_deg'], nd=3)} | {_f(v['target_in_pelvis_err_mm'])} |")
    return "\n".join(lines)


def main() -> int:
    """CLI (see module doc).

    Example:
        >>> # python scripts/perception/make_tabletop_report.py > runs/perception/tabletop_c3p_numbers.md
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tabletop", default="runs/perception/tabletop")
    ap.add_argument("--c3p", default="runs/perception/c3p")
    args = ap.parse_args()
    t, c = REPO / args.tabletop, REPO / args.c3p
    out = []
    if (t / "results" / "report.json").exists():
        rep = json.loads((t / "results" / "report.json").read_text())
        cap = json.loads((t / "rtx" / "capture_summary.json").read_text())
        out += ["## 071 tabletop (median / p95 / max)", f"capture: {json.dumps({k: cap[k] for k in ('frames', 'fell', 'fk_vs_isaac_camera_max', 'extrinsics_ok')})}",
                "", tabletop_table(rep), "", per_class_table(rep), ""]
    for name in ("results", "results_yaw22"):
        if (c / name / "calib_report.json").exists():
            out += [f"## 068 calibration ({name})", "", calib_table(json.loads((c / name / "calib_report.json").read_text())), ""]
        if (c / name / "pelvis_report.json").exists():
            out += [f"## C3p pelvis estimator ({name}; median / p95 / max)", "",
                    pelvis_table(json.loads((c / name / "pelvis_report.json").read_text())), ""]
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
