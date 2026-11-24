"""Collect the M3B numbers into ``<run>/m3b_numbers.json`` and ``<run>/m3b_numbers.md``. CPU only.

Per renderer (RTX, twin) and per capture set (``grid`` = reachable band, ``proposal`` = 070 proposal grid, ``cases`` =
069/154 cases): per-backend 3D button error vs ground truth; the case table (what each backend lists, errors,
visible fraction, warnings); gt-vs-oracle extents agreement in robot_base; 068 calibration incl. the per-frame guard
and normals; 018.2 twin agreement incl. appearance.

  .envs/sonic/bin/python scripts/perception/make_m3b_report.py --run runs/perception/m3b
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))

ORDER = ["gt", "oracle", "hybrid", "hybrid_box", "hybrid_gdino", "oracle_mask+mono_depth", "learned"]
WHAT = {"gt": "simulator poses (reference)", "oracle": "RTX/MuJoCo segmentation ids + sensor depth",
        "hybrid": "OWLv2 + SAM 2.1 mask + sensor depth", "hybrid_box": "OWLv2 box inner 50% + sensor depth (DC-style)",
        "hybrid_gdino": "Grounding DINO + SAM 2.1 + sensor depth", "oracle_mask+mono_depth": "oracle mask + Depth-Anything-V2 metric",
        "learned": "OWLv2 + SAM 2.1 + Depth-Anything-V2 metric (no sim depth)"}
SETS = {"grid": "f", "proposal": "p", "cases": "c_"}
CASE_VARIANTS = ["gt", "oracle", "hybrid", "hybrid_gdino", "learned"]


def frame_set(frame_id: str) -> str:
    """Capture set of a frame id.

    Example:
        >>> frame_set("f004"), frame_set("p012"), frame_set("c_visible")
        ('grid', 'proposal', 'cases')
    """
    return "cases" if frame_id.startswith("c_") else ("proposal" if frame_id.startswith("p") else "grid")


def _cell(s: dict, key: str) -> str:
    v = s.get(key, {})
    return "-" if not v or not v.get("n") else f"{v['median']:.1f} / {v['p95']:.1f} / {v['max']:.1f}"


def table(summaries: dict) -> list[str]:
    """Markdown rows for ``{variant: aggregate summary}``.

    Example:
        >>> table({"gt": {"detection_rate": 1.0, "n_objects": 1, "err_mm": {"n": 1, "median": 0, "p95": 0, "max": 0}}})[2][:6]
        '| gt |'
    """
    rows = ["| variant | mask + depth | detected | 3D err mm (med / p95 / max) | abs depth err mm | lateral err mm | "
            "normal err deg | latency ms (med) |", "|---|---|---|---|---|---|---|---|"]
    for k in ORDER:
        if k not in summaries:
            continue
        s = summaries[k]
        lat = s.get("latency_ms", {}).get("median", "-")
        det = f"{s['detection_rate'] * 100:.0f}% of {s['n_objects']}"
        rows.append(f"| {k} | {WHAT.get(k, '')} | {det} | {_cell(s, 'err_mm')} | "
                    f"{_cell(s, 'abs_depth_err_mm')} | {_cell(s, 'lateral_err_mm')} | {_cell(s, 'normal_err_deg')} | {lat} |")
    return rows


def _rows(res_dir: Path, variant: str) -> list[dict]:
    p = res_dir / variant / "errors.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def per_set(res_dir: Path) -> dict:
    """``{set: {variant: aggregate}}`` from every variant's ``errors.jsonl`` (button objects for grid/proposal).

    Example:
        >>> per_set(Path("/nonexistent"))
        {}
    """
    from agentic_humanoids.perception.evaluate import aggregate

    out: dict = {}
    for v in ORDER:
        rows = _rows(res_dir, v)
        for st in SETS:
            sel = [r for r in rows if frame_set(r["frame_id"]) == st and (st == "cases" or r["object_id"] == "button_1")]
            if sel:
                out.setdefault(st, {})[v] = aggregate(sel)
    return out


def case_table(res_dir: Path, frames: dict) -> tuple[list[str], dict]:
    """Per case frame and variant: listed ids, per-object 3D error (mm), button visible fraction, warning kinds.

    Example:
        >>> case_table(Path("/nonexistent"), {})
        ([], {})
    """
    from agentic_humanoids.perception.evaluate import object_errors
    from agentic_humanoids.perception.backends.base import PerceptionResult

    md, js = [], {}
    case_ids = sorted(fid for fid in frames if frame_set(fid) == "cases")
    if not case_ids:
        return md, js
    md = ["| case | variant | listed objects | 3D err mm per GT object | button visible_fraction | warnings / errors |",
          "|---|---|---|---|---|---|"]
    for fid in case_ids:
        for v in CASE_VARIANTS:
            p = res_dir / v / f"{fid}.json"
            if not p.exists():
                continue
            r = PerceptionResult.model_validate_json(p.read_text())
            errs = {row["object_id"]: (round(row["err_mm"], 1) if row["detected"] else "missed")
                    for row in object_errors(r, frames[fid])}
            b = r.objects.get("button_1", {})
            kinds = sorted({str(e.detail.get("kind", e.code.value)) for e in r.errors})
            js.setdefault(fid, {})[v] = {"ids": r.scene_graph.ids(), "err_mm": errs,
                                          "button_visible_fraction": b.get("visible_fraction"),
                                          "button_truncated": b.get("truncated"), "warnings": kinds}
            md.append(f"| {fid[2:]} | {v} | {', '.join(r.scene_graph.ids()) or '(none)'} | "
                      f"{', '.join(f'{k}: {e}' for k, e in errs.items())} | {b.get('visible_fraction', '-')} | "
                      f"{', '.join(kinds) or '-'} |")
    return md, js


def extents_agreement(res_dir: Path, min_visible: float = 0.7) -> dict:
    """Max |gt - oracle| scene-graph extents per axis (robot_base, mm) over frames, per object id; objects the oracle
    sees only partly (``visible_fraction < min_visible`` or cut by the image border) are counted separately.

    Example:
        >>> extents_agreement(Path("/nonexistent"))
        {}
    """
    out: dict = {}
    for p in sorted((res_dir / "gt").glob("*.json")) if (res_dir / "gt").exists() else []:
        if p.name in ("summary.json",):
            continue
        q = res_dir / "oracle" / p.name
        if not q.exists():
            continue
        g = {o["object_id"]: o["extents"] for o in json.loads(p.read_text())["scene_graph"]["objects"]}
        res = json.loads(q.read_text())
        o = {x["object_id"]: x["extents"] for x in res["scene_graph"]["objects"]}
        for oid in set(g) & set(o):
            est = res["objects"].get(oid, {})
            if est.get("visible_fraction", 1.0) < min_visible or est.get("truncated"):
                out.setdefault("_partly_visible_skipped", []).append(f"{p.stem}:{oid}")
                continue
            d = (1000.0 * np.abs(np.subtract(g[oid], o[oid]))).tolist()
            cur = out.setdefault(oid, {"frames": 0, "max_abs_diff_mm_xyz": [0.0, 0.0, 0.0]})
            cur["frames"] += 1
            cur["max_abs_diff_mm_xyz"] = [round(max(a, b), 1) for a, b in zip(cur["max_abs_diff_mm_xyz"], d)]
    return out


def main() -> int:
    """Write the numbers json + md.

    Example (shell, repo root)::

        .envs/sonic/bin/python scripts/perception/make_m3b_report.py --run runs/perception/m3b
        # -> runs/perception/m3b/m3b_numbers.{json,md}; prints the markdown tables
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default="runs/perception/m3b")
    args = ap.parse_args()
    os.chdir(REPO)
    from agentic_humanoids.perception.calibration import calibration_report
    from agentic_humanoids.perception.types import PerceptionFrame
    from agentic_humanoids.sim.config import ButtonSceneConfig

    run = Path(args.run)
    b = ButtonSceneConfig.from_yaml().button
    frames = {Path(p).stem: PerceptionFrame.load(p) for p in sorted(glob.glob(str(run / "rtx" / "frames" / "*.npz")))}
    counts = {st: sum(frame_set(f) == st for f in frames) for st in SETS}
    out: dict = {"frames": len(frames), "frames_per_set": counts,
                 "calibration_rtx": calibration_report(list(frames.values()), b.protrusion_m, b.radius_m)}
    tw = sorted(glob.glob(str(run / "twin" / "frames" / "*.npz")))
    if tw:
        out["calibration_twin"] = calibration_report([PerceptionFrame.load(p) for p in tw], b.protrusion_m, b.radius_m)
    agree = run / "twin" / "twin_vs_rtx.json"
    if agree.exists():
        out["twin_vs_rtx"] = {k: v for k, v in json.loads(agree.read_text()).items() if k != "rows"}
    cap = run / "rtx" / "capture_summary.json"
    if cap.exists():
        out["capture"] = {k: v for k, v in json.loads(cap.read_text()).items() if k != "camera"}
    md = [f"Frames: {len(frames)} Isaac RTX captures during a SONIC stand: {counts}", ""]
    for src in ("rtx", "twin"):
        res = run / "results" / src
        if not res.exists():
            continue
        sets = per_set(res)
        out[f"backends_{src}"] = sets
        for st in ("grid", "proposal"):
            if st in sets:
                md += [f"### {src.upper()} frames, set '{st}' (button)", ""] + table(sets[st]) + [""]
        src_frames = frames if src == "rtx" else {Path(p).stem: PerceptionFrame.load(p) for p in tw}
        ct_md, ct_js = case_table(res, src_frames)
        out[f"cases_{src}"] = ct_js
        if ct_md:
            md += [f"### {src.upper()} capture cases (069 / 154)", ""] + ct_md + [""]
        out[f"extents_gt_vs_oracle_{src}"] = extents_agreement(res)
    md += ["### Extents agreement gt vs oracle (robot_base AABB, max |diff| mm per axis x/y/z; fully visible objects)", "", "```",
           json.dumps({k: out[k] for k in out if k.startswith("extents_")}, indent=1), "```", "",
           "### Calibration (068, incl. normals and per-frame guard) and twin agreement (018.2)", "", "```",
           json.dumps({k: out[k] for k in out if k.startswith(("calibration", "twin_vs", "capture"))}, indent=1), "```"]
    (run / "m3b_numbers.json").write_text(json.dumps(out, indent=1))
    (run / "m3b_numbers.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
