"""068 waist-yaw calibration check + C3p pelvis-estimator errors on RTX frames (file-in/file-out).

  scripts/remote/clifford/run_job.sh 5 logs/perception/calib_pelvis_eval.log .envs/sonic/bin/python \
      scripts/perception/eval_calib_pelvis.py --frames runs/perception/c3p/rtx/frames runs/perception/m3b/rtx/frames \
      --out runs/perception/c3p/results

068 (sets ``calib_stand`` ``sNNN`` / ``calib_yaw`` ``yNNN``): FK camera vs Isaac's rendered camera, per-pixel back-projection
onto the known wall / marker planes, cap-face radial check, renderer normals, oracle button-centre error, measured waist
yaw -> ``<out>/calib_report.json``.
C3p: ``pelvis_pose.estimate_pelvis_pose`` per frame and variant (landmarks = the frame's GT marker / button poses, i.e.
the known world landmarks) vs the simulator pelvis -> ``<out>/pelvis_rows_<variant>.jsonl``, ``<out>/pelvis_report.json``
(per set x variant). Learned variants need the GPU. Last log line: ``CALIB_PELVIS_DONE``.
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

VARIANTS = {
    "oracle": ("oracle", []),
    "hybrid": ("hybrid", ["hybrid.mask_source=learned", "hybrid.depth_source=sensor"]),
    "learned": ("learned", []),
}


def _stats(v) -> dict:
    if not len(v):
        return {"n": 0}
    a = np.abs(np.asarray(v, float))
    return {"n": int(len(a)), "median": round(float(np.median(a)), 3), "p95": round(float(np.percentile(a, 95)), 3),
            "max": round(float(a.max()), 3)}


def frame_set(f) -> str:
    """Capture set of a frame (``cell.set``; ``grid`` for old frames without one).

    Example:
        >>> class F: extra = {"cell": {"set": "calib_yaw"}}
        >>> frame_set(F())
        'calib_yaw'
    """
    return (f.extra.get("cell") or {}).get("set") or "grid"


def calib_report(frames, cfg, button_cfg) -> dict:
    """068 numbers per calibration set (see module doc).

    Example:
        >>> # calib_report([PerceptionFrame.load(p) for p in paths], load_perception_config(), ButtonSceneConfig.from_yaml())
        >>> # -> {"calib_stand": {"frames": 10, "extrinsics_pos_mm_max": 0.01, ...}, "calib_yaw": {...}}
    """
    from agentic_humanoids.perception.backends import make_backend
    from agentic_humanoids.perception.calibration import calibration_report, extrinsics_check, plane_check
    from agentic_humanoids.perception.evaluate import object_errors

    oracle = make_backend(cfg, "oracle")
    out = {}
    for name in ("calib_stand", "calib_yaw"):
        fs = [f for f in frames if frame_set(f) == name]
        if not fs:
            continue
        b = button_cfg.button
        rep = calibration_report(fs, b.protrusion_m, b.radius_m)
        wall_p95, marker_p95, btn_err, ext = [], [], [], []
        for f in fs:
            g = f.gt_objects[0]
            wall_p95.append(plane_check(f, "wall_1", g.position_w, g.normal_w, -b.protrusion_m).get("abs_p95_mm", np.nan))
            mk = next((o for o in f.gt_objects if o.object_id == cfg.pelvis_estimator.marker.object_id), None)
            if mk is not None:
                marker_p95.append(plane_check(f, mk.object_id, mk.position_w, mk.normal_w, 0.0).get("abs_p95_mm", np.nan))
            rows = [r for r in object_errors(oracle.observe_detailed(f, "button"), f) if r["object_id"] == "button_1"]
            btn_err += [r["err_mm"] for r in rows if r.get("detected")]
            e = extrinsics_check(f)
            if e:
                ext.append(e)
        yaw = [f.extra.get("waist_yaw_measured_deg") for f in fs if f.extra.get("waist_yaw_measured_deg") is not None]
        rep.update({
            "waist_yaw_measured_deg": _stats(yaw) | {"mean": round(float(np.mean(yaw)), 3) if yaw else None},
            "wall_backproj_p95_mm": _stats(wall_p95), "marker_backproj_p95_mm": _stats(marker_p95),
            "oracle_button_err_mm": _stats(btn_err), "button_detected": f"{len(btn_err)}/{len(fs)}",
            "extrinsics_guard_flagged": sum(1 for f in fs if not (f.extra.get("extrinsics_dev") or {"ok": True})["ok"]),
        })
        out[name] = rep
    return out


def landmarks_of(f, cfg) -> list:
    """Known world landmarks of a frame = its GT marker / button faces, in ``pelvis_estimator.landmarks`` order.

    Example:
        >>> from agentic_humanoids.perception.types import PerceptionFrame
        >>> from agentic_humanoids.perception.config import load_perception_config
        >>> [l.object_id for l in landmarks_of(PerceptionFrame.synthetic_example(), load_perception_config())]
        ['button_1']
    """
    from agentic_humanoids.perception.pelvis_pose import Landmark

    by_id = {o.object_id: o for o in f.gt_objects}
    return [Landmark(k, np.asarray(by_id[k].position_w, float), np.asarray(by_id[k].normal_w, float))
            for k in cfg.pelvis_estimator.landmarks if k in by_id]


def pelvis_eval(frames, cfg_base: list[str], variants: list[str], out: Path) -> dict:
    """C3p estimator per frame x variant; writes rows and returns ``{variant: {set: stats}}``.

    Example:
        >>> # pelvis_eval(frames, [], ["oracle"], Path("runs/perception/c3p/results"))["oracle"]["press_stance"]
        >>> # -> {"n": 10, "ok": 10, "pos_err_mm": {...}, "yaw_err_deg": {...}, "target_in_pelvis_err_mm": {...}}
    """
    from agentic_humanoids.common.errors import AHError
    from agentic_humanoids.perception.backends import make_backend
    from agentic_humanoids.perception.config import load_perception_config
    from agentic_humanoids.perception.pelvis_pose import estimate_pelvis_pose, pelvis_errors

    rep, rows = {}, []
    for label in variants:
        backend, ov = VARIANTS[label]
        cfg = load_perception_config([*cfg_base, *ov])
        b = make_backend(cfg, backend)
        per: dict[str, list] = {}
        for f in frames:
            row = {"frame_id": f.frame_id, "set": frame_set(f), "variant": label, "ok": False}
            lms = landmarks_of(f, cfg)
            btn = next((o.position_w for o in f.gt_objects if o.object_id == "button_1"), None)
            try:
                est = estimate_pelvis_pose(f, lms, cfg, b)
                row.update(ok=True, landmark=est.landmark, n_points=est.n_points, tried=est.tried,
                           **pelvis_errors(est, f, btn))
            except AHError as exc:
                row.update(error=exc.info.message, tried=(exc.info.detail or {}).get("tried"))
            rows.append(row)
            per.setdefault(row["set"], []).append(row)
        with open(out / f"pelvis_rows_{label}.jsonl", "w") as fh:
            for r in rows:
                if r["variant"] == label:
                    fh.write(json.dumps(r) + "\n")
        rep[label] = {}
        for s, rr in sorted(per.items()):
            ok = [r for r in rr if r["ok"]]
            rep[label][s] = {"n": len(rr), "ok": len(ok),
                             "landmarks": {k: sum(1 for r in ok if r["landmark"] == k) for k in {r["landmark"] for r in ok}},
                             **{k: _stats([r[k] for r in ok]) for k in ("pos_err_mm", "xy_err_mm", "z_err_mm",
                                                                         "yaw_err_deg", "target_in_pelvis_err_mm")}}
        print(f"[eval_calib_pelvis] {label}: " + "; ".join(
            f"{s} ok {v['ok']}/{v['n']} pos p95 {v['pos_err_mm'].get('p95')}" for s, v in rep[label].items()), flush=True)
    return rep


def main() -> int:
    """CLI (see module doc).

    Example:
        >>> # python scripts/perception/eval_calib_pelvis.py --frames runs/perception/c3p/rtx/frames --variants oracle
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", nargs="+", default=["runs/perception/c3p/rtx/frames"])
    ap.add_argument("--out", default="runs/perception/c3p/results")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    os.chdir(REPO)
    from agentic_humanoids.perception.config import load_perception_config
    from agentic_humanoids.perception.types import PerceptionFrame
    from agentic_humanoids.sim.config import ButtonSceneConfig

    paths = sorted(p for d in args.frames for p in glob.glob(str(REPO / d / "*.npz")))
    frames = [PerceptionFrame.load(p) for p in paths]
    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    cal = calib_report(frames, load_perception_config(args.set), ButtonSceneConfig.from_yaml())
    (out / "calib_report.json").write_text(json.dumps(cal, indent=1))
    print(f"[eval_calib_pelvis] 068: {json.dumps(cal)[:600]}", flush=True)
    rep = pelvis_eval(frames, args.set, args.variants, out)
    old = json.loads((out / "pelvis_report.json").read_text()) if (out / "pelvis_report.json").exists() else {}
    old.update(rep)
    (out / "pelvis_report.json").write_text(json.dumps(old, indent=1))
    print(f"CALIB_PELVIS_DONE frames={len(frames)} variants={','.join(args.variants)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
