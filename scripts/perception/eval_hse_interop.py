"""Teammate-API interop measurements on EXISTING captured Isaac RTX frames (CPU only, file-in/file-out).

  .envs/sonic/bin/python scripts/perception/eval_hse_interop.py --out runs/perception/interop > logs/perception/interop_eval.log 2>&1

Sections (humanoid_skill_execution@c14f5de; ``docs/modules/perception.md``):

* ``planes``    table (tabletop set), floor (tabletop set) and wall (button sets): our current fit vs our RANSAC vs
                their ``RansacPlaneEstimator`` as written (loaded read-only by ``interop.hse_reference``), with and
                without a segmentation mask: normal angle error (deg), offset error along the GT normal (mm), runtime
                (ms, including back-projection), and which surface a mask-free fit locked onto.
* ``hsv``       ``HsvGrounder`` vs the oracle masks: detection rate, false positives, mask IoU, 3D error vs GT and vs the
                oracle estimate (button cap on the wall sets; mug / box / ball through the 071 tabletop rules).
* ``locator``   ``PipelineTargetLocator`` statuses on the frames (button_press bounds, pelvis base).
* ``frames``    their ``points_base`` vs our ``mask_points_w`` on the RTX frames, and the half-pixel bias without the shift.
* ``extrinsics`` their head-camera ``T_base_cam`` vs our FK camera (grid + on the frames' waist angles), and the button
                position error if their extrinsics were applied to our frames.

Writes ``<out>/report.json`` and ``<out>/summary.md`` (tables); no arrays or images. Last log line: ``HSE_INTEROP_DONE``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))


def _stats(v) -> dict:
    a = np.abs(np.asarray([x for x in v if x is not None and np.isfinite(x)], float))
    if not len(a):
        return {"n": 0}
    return {"n": int(len(a)), "median": round(float(np.median(a)), 3), "p95": round(float(np.percentile(a, 95)), 3),
            "max": round(float(a.max()), 3)}


def _plane_err(n, d, n_gt, p0) -> tuple[float, float]:
    """(angle deg between unoriented normals, signed offset mm along n_gt from p0 to the fitted plane)."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    ang = float(np.degrees(np.arccos(np.clip(abs(n @ n_gt), -1.0, 1.0))))
    t = -(n @ p0 + d) / (n @ n_gt)
    return ang, 1000.0 * float(t)


def _majority(labels: dict, ids: np.ndarray) -> str:
    if ids.size == 0:
        return "none"
    k = np.bincount(ids.astype(np.int64)).argmax()
    return labels.get(int(k), "background")


# ----------------------------------------------------------------------------- planes
def eval_planes(frames: dict, cfg, icfg, ref) -> dict:
    from agentic_humanoids.perception.interop.convert import to_rgbd_frame
    from agentic_humanoids.perception.interop.hse_schema import to_api
    from agentic_humanoids.perception.interop.planes import ransac_from_cfg
    from agentic_humanoids.perception.localize import fit_plane
    from agentic_humanoids.perception.localize_tabletop import fit_table_plane, gt_table_height, mask_points_w
    from agentic_humanoids.perception.plane_ransac import ransac_plane
    from agentic_humanoids.sim.config import ButtonSceneConfig

    rc = icfg.ransac
    lc = cfg.localize
    prot = float(ButtonSceneConfig.from_yaml().button.protrusion_m)
    rows = []
    hse_est = hse_wall = None
    if ref is not None:
        E = ref.plane_fitting.RansacPlaneEstimator
        hse_est, hse_wall = E(), E(max_tilt_deg=None)

    def run(name, surface, f, fn, n_gt, p0, valid_ids=None):
        t0 = time.perf_counter()
        try:
            out = fn()
        except Exception as exc:  # noqa: BLE001 - a failed fit is a measured outcome
            rows.append({"frame_id": f.frame_id, "surface": surface, "method": name, "ok": False,
                         "error": str(exc)[:120]})
            return
        ms = 1000.0 * (time.perf_counter() - t0)
        if out is None:
            rows.append({"frame_id": f.frame_id, "surface": surface, "method": name, "ok": False, "ms": round(ms, 1)})
            return
        n, d, locked = out
        ang, off = _plane_err(n, d, n_gt, p0)
        rows.append({"frame_id": f.frame_id, "surface": surface, "method": name, "ok": True, "ang_deg": round(ang, 4),
                     "off_mm": round(off, 3), "ms": round(ms, 1), "locked": locked})

    for set_name, fs in frames.items():
        for f in fs:
            o = f.obs
            valid = np.isfinite(o.depth) & (o.depth > 0)
            all_ids = o.instance_ids[valid]
            api_world = to_api(to_rgbd_frame(f, "world"), ref.api) if ref is not None else None

            def locked_on(inl, _all_ids=all_ids, _f=f):
                return _majority(_f.labels, _all_ids[inl])

            if set_name == "tabletop":
                sg = f.extra["sim_gt"]
                h = gt_table_height(sg, cfg)
                tab = next(x for x in sg["objects"] if x["object_id"] == cfg.tabletop.table_id)
                p0 = np.array([tab["pos_w"][0], tab["pos_w"][1], h])
                z = np.array([0.0, 0.0, 1.0])
                ti = f.label_index(cfg.tabletop.table_id)
                tmask = o.instance_ids == ti
                for gid in [k for k, v in f.labels.items() if v in cfg.objects]:
                    tmask &= o.instance_ids != gid

                def ours_t(_m=tmask, _o=o):
                    t = fit_table_plane(mask_points_w(_m, _o.depth, _o.K, _o.T_world_cam), cfg.tabletop, lc.plane_tol_m,
                                        lc.plane_iters)
                    return t.normal_w, float(-t.normal_w @ t.centroid_w), "table"

                def rs_t(_m=tmask, _o=o, band=True):
                    r = ransac_from_cfg(mask_points_w(_m, _o.depth, _o.K, _o.T_world_cam), rc, "world", band=band)
                    return r.normal, r.offset, "table"

                def rs_all(_o=o, _v=valid, band=True):
                    r = ransac_from_cfg(mask_points_w(_v, _o.depth, _o.K, _o.T_world_cam), rc, "world", band=band)
                    return r.normal, r.offset, locked_on(r.inliers)

                def ours_all(_o=o, _v=valid):
                    P = mask_points_w(_v, _o.depth, _o.K, _o.T_world_cam)
                    t = fit_table_plane(P, cfg.tabletop, lc.plane_tol_m, lc.plane_iters)
                    inl = np.abs((P - t.centroid_w) @ t.normal_w) <= 0.004
                    return t.normal_w, float(-t.normal_w @ t.centroid_w), locked_on(inl)

                run("ours_table_fit[mask]", "table", f, ours_t, z, p0)
                run("our_ransac[mask]", "table", f, rs_t, z, p0)
                run("ours_table_fit[no mask]", "table", f, ours_all, z, p0)
                run("our_ransac+band[no mask]", "table", f, rs_all, z, p0)
                run("our_ransac_no_band[no mask]", "table", f, lambda _o=o, _v=valid: rs_all(_o, _v, band=False), z, p0)
                if ref is not None:
                    def hse(_m, _f=api_world, _all=all_ids):
                        e = hse_est.estimate(_f, _m)
                        if e is None:
                            return None
                        P = _f.points_base(None)
                        inl = np.abs(P @ e.normal + e.offset) <= hse_est.threshold_m
                        return e.normal, e.offset, _majority(f.labels, _all[inl]) if _m is None else "table"
                    run("hse_ransac[mask]", "table", f, lambda _m=tmask: hse(_m), z, p0)
                    run("hse_ransac[no mask]", "table", f, lambda: hse(None), z, p0)
                # floor (ground label), GT z = 0
                gi = f.label_index("ground")
                if gi is not None and (o.instance_ids == gi).sum() > 1000:
                    gm = o.instance_ids == gi
                    pg = np.zeros(3)

                    def ours_g(_m=gm, _o=o):
                        c, n, _, _ = fit_plane(mask_points_w(_m, _o.depth, _o.K, _o.T_world_cam), lc.plane_tol_m,
                                               lc.plane_iters)
                        return n, float(-n @ c), "ground"

                    def rs_g(_m=gm, _o=o):
                        r = ransac_from_cfg(mask_points_w(_m, _o.depth, _o.K, _o.T_world_cam), rc, "world", band=False)
                        return r.normal, r.offset, "ground"

                    run("ours_fit_plane[mask]", "floor", f, ours_g, z, pg)
                    run("our_ransac[mask]", "floor", f, rs_g, z, pg)
                    if ref is not None:
                        run("hse_ransac[mask]", "floor", f,
                            lambda _m=gm, _f=api_world: (lambda e: None if e is None else (e.normal, e.offset, "ground"))(
                                hse_est.estimate(_f, _m)), z, pg)
            else:  # button wall
                g = f.gt_objects[0]
                n_gt = np.asarray(g.normal_w, float)
                p0 = np.asarray(g.position_w, float) - prot * n_gt
                wi = f.label_index("wall_1")
                wm = o.instance_ids == wi
                if wm.sum() < 1000:
                    continue
                cam = o.T_world_cam.pos

                def ours_w(_m=wm, _o=o):
                    c, n, _, _ = fit_plane(mask_points_w(_m, _o.depth, _o.K, _o.T_world_cam), lc.plane_tol_m,
                                           lc.plane_iters)
                    return n, float(-n @ c), "wall_1"

                def rs_w(_m, _o=o, _cam=cam):
                    P = mask_points_w(_m, _o.depth, _o.K, _o.T_world_cam)
                    r = ransac_plane(P, rc.threshold_m, rc.iterations, (0, 0, 1), rc.max_tilt_deg, "perpendicular", None,
                                     rc.max_points, rc.min_inliers, rc.seed, rc.refine_tol_m, viewpoint=_cam)
                    return r.normal, r.offset, ("wall_1" if _m is wm else locked_on(r.inliers))

                run("ours_fit_plane[mask]", "wall", f, ours_w, n_gt, p0)
                run("our_ransac_vertical[mask]", "wall", f, lambda _m=wm: rs_w(_m), n_gt, p0)
                run("our_ransac_vertical[no mask]", "wall", f, lambda _v=valid: rs_w(_v), n_gt, p0)
                if ref is not None:
                    def hse_w(_m, _f=api_world, _all=all_ids, _f2=f):
                        e = hse_wall.estimate(_f, _m)
                        if e is None:
                            return None
                        P = _f.points_base(None)
                        inl = np.abs(P @ e.normal + e.offset) <= hse_wall.threshold_m
                        return e.normal, e.offset, "wall_1" if _m is not None else _majority(_f2.labels, _all[inl])
                    run("hse_ransac_no_tilt[mask]", "wall", f, lambda _m=wm: hse_w(_m), n_gt, p0)
                    run("hse_ransac_no_tilt[no mask]", "wall", f, lambda: hse_w(None), n_gt, p0)
                    run("hse_ransac_tilt15[no mask]", "wall", f,
                        lambda _f=api_world, _all=all_ids, _f2=f: (lambda e: None if e is None else (
                            e.normal, e.offset, _majority(_f2.labels, _all[np.abs(_f.points_base(None) @ e.normal
                                                                                  + e.offset) <= 0.01])))(
                            hse_est.estimate(_f, None)), n_gt, p0)
    agg = {}
    for r in rows:
        k = f"{r['surface']}|{r['method']}"
        a = agg.setdefault(k, {"surface": r["surface"], "method": r["method"], "frames": 0, "ok": 0, "ang": [],
                               "off": [], "ms": [], "locked": {}})
        a["frames"] += 1
        if r.get("ok"):
            a["ok"] += 1
            a["ang"].append(r["ang_deg"])
            a["off"].append(r["off_mm"])
            a["ms"].append(r["ms"])
            a["locked"][r["locked"]] = a["locked"].get(r["locked"], 0) + 1
    out = {}
    for k, a in agg.items():
        offs = np.asarray(a["off"], float)
        out[k] = {"surface": a["surface"], "method": a["method"], "frames": a["frames"], "ok": a["ok"],
                  "ang_deg": _stats(a["ang"]), "off_mm_abs": _stats(a["off"]),
                  "off_mm_mean": round(float(offs.mean()), 3) if len(offs) else None,
                  "ms": _stats(a["ms"]), "locked": a["locked"]}
    return {"aggregate": out, "rows": rows}


# ----------------------------------------------------------------------------- HSV grounder
def _iou(a, b) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else float("nan")


def eval_hsv(frames: dict, cfg, icfg) -> dict:
    from agentic_humanoids.perception.backends import make_backend
    from agentic_humanoids.perception.interop.backend import make_grounder_backend
    from agentic_humanoids.perception.interop.grounders import HsvGrounder
    from agentic_humanoids.perception.localize_tabletop import aggregate_tabletop, localize_tabletop, tabletop_errors

    hsv = HsvGrounder.from_config(cfg, icfg)
    gb = make_grounder_backend(cfg, hsv, icfg)
    orc = make_backend(cfg, "oracle")
    out: dict = {}
    # --- button cap / marker on the wall sets
    for cls, oid, sets in (("button", "button_1", ("m3b", "c3p")), ("marker", "marker_1", ("c3p",))):
        rows = []
        for s in sets:
            for f in frames.get(s, []):
                ro = orc.observe_detailed(f, cls)
                t0 = time.perf_counter()
                rg = gb.observe_detailed(f, cls)
                ms = 1000.0 * (time.perf_counter() - t0)
                gt = next((g for g in f.gt_objects if g.object_id == oid), None)
                vis = oid in ro.objects
                det = f"{cls}_1" in rg.objects
                row = {"set": s, "frame_id": f.frame_id, "oracle_visible": vis, "hsv_detected": det, "ms": round(ms, 1)}
                dets = gb.last_detections.get(cls) or []
                idx = f.label_index(oid)
                if dets and idx is not None:
                    row["iou"] = round(_iou(dets[0].mask, f.obs.instance_ids == idx), 4)
                if det and gt is not None:
                    pe = np.asarray(rg.objects[f"{cls}_1"]["position_w"])
                    row["err_gt_mm"] = round(1000.0 * float(np.linalg.norm(pe - gt.position_w)), 3)
                    if vis:
                        po = np.asarray(ro.objects[oid]["position_w"])
                        row["err_oracle_mm"] = round(1000.0 * float(np.linalg.norm(pe - po)), 3)
                        row["oracle_err_gt_mm"] = round(1000.0 * float(np.linalg.norm(po - gt.position_w)), 3)
                rows.append(row)
        visible = [r for r in rows if r["oracle_visible"]]
        out[cls] = {"frames": len(rows), "oracle_visible": len(visible),
                    "detection_rate": round(sum(r["hsv_detected"] for r in visible) / max(1, len(visible)), 4),
                    "false_positives": sum(r["hsv_detected"] and not r["oracle_visible"] for r in rows),
                    "iou": _stats([r.get("iou") for r in visible]),
                    "hsv_err_gt_mm": _stats([r.get("err_gt_mm") for r in visible]),
                    "oracle_err_gt_mm": _stats([r.get("oracle_err_gt_mm") for r in visible]),
                    "hsv_vs_oracle_mm": _stats([r.get("err_oracle_mm") for r in visible]),
                    "ms": _stats([r["ms"] for r in rows]), "rows": rows}
    # --- tabletop objects through the 071 rules
    tab = {}
    ious: dict[str, list] = {}
    for label, b in (("oracle", orc), ("hsv", gb)):
        rows, t0 = [], time.perf_counter()
        for f in frames.get("tabletop", []):
            r = localize_tabletop(f, cfg, b)
            r.backend = label
            rows.extend(tabletop_errors(r, f, cfg))
            if label == "hsv":
                for cls, dets in gb.last_detections.items():
                    oid = next((g.object_id for g in f.gt_objects if g.class_name == cls), None)
                    idx = f.label_index(oid) if oid else None
                    if dets and idx is not None:
                        ious.setdefault(cls, []).append(_iou(dets[0].mask, f.obs.instance_ids == idx))
        agg = aggregate_tabletop(rows)
        agg["wall_s"] = round(time.perf_counter() - t0, 1)
        tab[label] = agg
    tab["hsv_mask_iou"] = {k: _stats(v) for k, v in ious.items()}
    out["tabletop"] = tab
    return out


# ----------------------------------------------------------------------------- locator statuses
def eval_locator(frames: dict, cfg, icfg) -> dict:
    from agentic_humanoids.perception.interop.backend import make_grounder_backend
    from agentic_humanoids.perception.interop.locator import PipelineTargetLocator

    out = {}
    skill_b, skill_any = icfg.skill_spec("button_press"), icfg.skill_spec("any")
    for bname in ("oracle", "hsv"):
        b = "oracle" if bname == "oracle" else make_grounder_backend(cfg, None, icfg)
        for s, query, skill in (("m3b", "button", skill_b), ("c3p", "button", skill_b), ("tabletop", "mug", skill_any),
                                ("tabletop", "ball", skill_any), ("tabletop", "box", skill_any)):
            fs = frames.get(s, [])
            it = iter(fs)
            loc = PipelineTargetLocator(b, lambda _it=it: next(_it), cfg, icfg)
            counts: dict[str, int] = {}
            axes: dict[str, int] = {}
            sample = None
            for _ in fs:
                r = loc.locate(query, skill)
                counts[r.status.value] = counts.get(r.status.value, 0) + 1
                if r.status.value == "out_of_distribution":
                    for i, ax in enumerate("xyz"):
                        lo, hi = skill.bounds[i]
                        if r.target_base[i] < lo:
                            axes[f"{ax}<{lo}"] = axes.get(f"{ax}<{lo}", 0) + 1
                        elif r.target_base[i] > hi:
                            axes[f"{ax}>{hi}"] = axes.get(f"{ax}>{hi}", 0) + 1
                if sample is None and r.target_base is not None:
                    sample = {"frame_id": r.debug["frame_id"], "status": r.status.value,
                              "target_loc": [round(v, 4) for v in r.to_target_loc(allow_out_of_distribution=True)]}
            out[f"{bname}|{s}|{query}|{skill.name}"] = {"frames": len(fs), "status": counts, "ood_axes": axes,
                                                         "sample": sample}
    return out


# ----------------------------------------------------------------------------- frames + extrinsics
def eval_frames_and_extrinsics(frames: dict, cfg, ref) -> dict:
    from agentic_humanoids.perception.camera import CameraModel
    from agentic_humanoids.perception.interop.convert import to_rgbd_frame
    from agentic_humanoids.perception.interop.extrinsics import compare_chains, hse_head_cam_in_pelvis, hse_mount_override
    from agentic_humanoids.perception.interop.hse_schema import CameraIntrinsics, RGBDFrame, to_api
    from agentic_humanoids.perception.kinematics import WAIST_IDX
    from agentic_humanoids.perception.localize import estimate_from_mask
    from agentic_humanoids.perception.localize_tabletop import mask_points_w
    from agentic_humanoids.frames import Pose
    from agentic_humanoids.perception.config import CameraConfig

    res: dict = {}
    pb_max, shift_mm = [], []
    for s, fs in frames.items():
        for f in fs[:5]:
            o = f.obs
            idx = f.label_index("button_1") or f.label_index("mug_red")
            m = o.instance_ids == idx
            if m.sum() < 30:
                continue
            ours = mask_points_w(m, o.depth, o.K, o.T_world_cam)
            fr = to_rgbd_frame(f, "world")
            if ref is not None:
                fr = to_api(fr, ref.api)
            pb_max.append(float(np.abs(fr.points_base(m) - ours).max()))
            k = CameraModel.from_K(o.K, o.width, o.height)
            noshift = RGBDFrame(fr.rgb, fr.depth_m, CameraIntrinsics(k.fx, k.fy, k.cx, k.cy, o.width, o.height),
                                fr.T_base_cam, fr.stamp)
            shift_mm.append(1000.0 * float(np.linalg.norm((noshift.points_base(m) - ours).mean(axis=0))))
    res["points_base_vs_mask_points_w_max_m"] = max(pb_max) if pb_max else None
    res["no_half_pixel_shift_centroid_bias_mm"] = _stats(shift_mm)
    cam, ovr = CameraConfig(**cfg.camera.model_dump()), CameraConfig(**{**cfg.camera.model_dump(), **hse_mount_override()})
    grid = {}
    for name, q in (("zero", (0, 0, 0)), ("yaw30", (np.radians(30), 0, 0)), ("roll0.2", (0, 0.2, 0)),
                    ("pitch0.3", (0, 0, 0.3)), ("mixed", (0.3, 0.15, 0.2))):
        grid[name] = {"ours_vs_hse": compare_chains(q, cam), "hse_mount_override_vs_hse": compare_chains(q, ovr)}
    res["chain_grid"] = grid
    # on the frames: waist angles of each frame; button error if their T_base_cam were applied to our frames
    errs_ours, errs_theirs, waist = [], [], []
    for s in ("c3p", "m3b"):
        for f in frames.get(s, []):
            o = f.obs
            idx = f.label_index("button_1")
            if idx is None or (o.instance_ids == idx).sum() < 30:
                continue
            q = f.robot.q[list(WAIST_IDX)]
            waist.append(float(np.degrees(abs(q[0]))))
            try:
                e = estimate_from_mask(o.instance_ids == idx, o.depth, o.K, Pose(), cfg.localize)
            except Exception:  # noqa: BLE001
                continue
            gt_p = f.robot.pelvis_w.inverse().apply(np.asarray(f.gt_objects[0].position_w))
            T_ours = (f.robot.pelvis_w.inverse() @ o.T_world_cam).matrix()
            T_hse = hse_head_cam_in_pelvis(q)
            for T, acc in ((T_ours, errs_ours), (T_hse, errs_theirs)):
                p = T[:3, :3] @ e.position_w + T[:3, 3]
                acc.append(1000.0 * float(np.linalg.norm(p - gt_p)))
    res["button_err_pelvis_mm"] = {"our_extrinsics": _stats(errs_ours), "their_T_base_cam": _stats(errs_theirs),
                                   "waist_yaw_deg_max": round(max(waist), 2) if waist else None}
    if ref is not None and ref.g1_camera is not None:
        qs = [(0, 0, 0), (0.5, -0.2, 0.3)]
        res["vendored_chain_vs_their_code_max"] = float(max(np.abs(ref.g1_camera.T_base_cam(q)
                                                                   - hse_head_cam_in_pelvis(q)).max() for q in qs))
    return res


# ----------------------------------------------------------------------------- report
def summary_md(rep: dict) -> str:
    L = ["# Teammate-API interop measurements (auto-generated by scripts/perception/eval_hse_interop.py)", ""]
    L += ["## Planes (median / p95 / max)", "",
          "| surface | method | ok / frames | normal err deg | |offset err| mm | mean offset mm | ms | locked on |",
          "|---|---|---|---|---|---|---|---|"]
    f = lambda s: "-" if not s.get("n") else f"{s['median']} / {s['p95']} / {s['max']}"  # noqa: E731
    for a in rep["planes"]["aggregate"].values():
        L.append(f"| {a['surface']} | {a['method']} | {a['ok']} / {a['frames']} | {f(a['ang_deg'])} | {f(a['off_mm_abs'])} "
                 f"| {a['off_mm_mean']} | {f(a['ms'])} | {a['locked']} |")
    h = rep["hsv"]
    L += ["", "## HSV grounder vs oracle (wall sets)", "",
          "| class | frames | oracle visible | detection rate | false pos | mask IoU | HSV err vs GT mm | oracle err vs GT mm "
          "| HSV vs oracle mm | ms |", "|---|---|---|---|---|---|---|---|---|---|"]
    for cls in ("button", "marker"):
        x = h[cls]
        L.append(f"| {cls} | {x['frames']} | {x['oracle_visible']} | {x['detection_rate']} | {x['false_positives']} | "
                 f"{f(x['iou'])} | {f(x['hsv_err_gt_mm'])} | {f(x['oracle_err_gt_mm'])} | {f(x['hsv_vs_oracle_mm'])} "
                 f"| {f(x['ms'])} |")
    L += ["", "## Tabletop (071 rules; 60 objects)", "",
          "| backend | detection | table err mm | side-grasp err mm | centre err mm | top-grasp err mm | wall s |",
          "|---|---|---|---|---|---|---|"]
    for k in ("oracle", "hsv"):
        a = h["tabletop"][k]
        g = lambda key, _a=a: f(_a.get(key, {}))  # noqa: E731
        L.append(f"| {k} | {a.get('detection_rate')} | {g('table_err_mm')} | {g('grasp_err_mm')} | {g('center_err_mm')} "
                 f"| {g('top_grasp_err_mm')} | {a.get('wall_s')} |")
    for k in ("oracle", "hsv"):
        pc = h["tabletop"][k].get("per_class", {})
        L.append(f"\n{k} per class: " + "; ".join(f"{c}: det {v.get('detection_rate')}, grasp {f(v.get('grasp_err_mm', {}))}"
                                                 for c, v in pc.items()))
    L.append(f"\nHSV mask IoU vs oracle (tabletop): {json.dumps(h['tabletop']['hsv_mask_iou'])}")
    variants = [k for k in rep if k.startswith("hsv[")]
    if variants:
        L += ["", "## HSV settings (sensitivity)", "", "| run | button IoU | button HSV vs oracle mm | ball IoU | ball grasp err mm "
              "| tabletop grasp err mm |", "|---|---|---|---|---|---|"]
        for k in ["hsv", *variants]:
            x = rep[k]
            t = x["tabletop"]
            L.append(f"| {k} | {f(x['button']['iou'])} | {f(x['button']['hsv_vs_oracle_mm'])} | "
                     f"{f(t['hsv_mask_iou'].get('ball', {}))} | {f(t['hsv']['per_class']['ball']['grasp_err_mm'])} | "
                     f"{f(t['hsv']['grasp_err_mm'])} |")
    L += ["", "## Locator statuses", "",
          "| backend / set / query / skill | frames | statuses | out-of-box axes | sample to_target_loc |", "|---|---|---|---|---|"]
    for k, v in rep["locator"].items():
        L.append(f"| {k.replace('|', ' / ')} | {v['frames']} | {v['status']} | {v.get('ood_axes')} | {v['sample']} |")
    L += ["", "## Frames and extrinsics", "", "```", json.dumps(rep["frames_extrinsics"], indent=1), "```"]
    return "\n".join(L) + "\n"


def main() -> int:
    """CLI (see module doc).

    Example:
        >>> # python scripts/perception/eval_hse_interop.py --out runs/perception/interop --sections planes hsv
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tabletop", default="runs/perception/tabletop/rtx/frames")
    ap.add_argument("--m3b", default="runs/perception/m3b/rtx/frames")
    ap.add_argument("--c3p", default="runs/perception/c3p/rtx/frames")
    ap.add_argument("--out", default="runs/perception/interop")
    ap.add_argument("--sections", nargs="*", default=["planes", "hsv", "locator", "frames_extrinsics"])
    ap.add_argument("--no-reference", action="store_true", help="skip their original code (hse_* plane rows)")
    ap.add_argument("--set", nargs="*", default=[], help="perception config overrides")
    ap.add_argument("--iset", nargs="*", default=[], help="interop config overrides (sections stored as '<name>[<overrides>]')")
    args = ap.parse_args()
    os.chdir(REPO)
    from agentic_humanoids.perception.config import load_perception_config
    from agentic_humanoids.perception.interop.config import load_interop_config
    from agentic_humanoids.perception.types import PerceptionFrame

    cfg = load_perception_config(args.set)
    icfg = load_interop_config(args.iset)
    ref = None
    if not args.no_reference:
        from agentic_humanoids.perception.interop.hse_reference import load_reference

        ref = load_reference(REPO / icfg.hse_path, icfg.hse_commit)
        print(f"[hse_interop] reference {icfg.hse_path} @ {str(ref.commit)[:7]}", flush=True)
    frames = {k: [PerceptionFrame.load(p) for p in sorted(glob.glob(str(REPO / d / "*.npz")))]
              for k, d in (("tabletop", args.tabletop), ("m3b", args.m3b), ("c3p", args.c3p))}
    print(f"[hse_interop] frames {{{', '.join(f'{k}: {len(v)}' for k, v in frames.items())}}}", flush=True)
    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    rep = json.loads((out / "report.json").read_text()) if (out / "report.json").exists() else {}
    fns = {"planes": lambda: eval_planes(frames, cfg, icfg, ref), "hsv": lambda: eval_hsv(frames, cfg, icfg),
           "locator": lambda: eval_locator(frames, cfg, icfg),
           "frames_extrinsics": lambda: eval_frames_and_extrinsics(frames, cfg, ref)}
    for s in args.sections:
        t0 = time.perf_counter()
        rep[s if not args.iset else f"{s}[{','.join(args.iset)}]"] = fns[s]()
        print(f"[hse_interop] {s} done in {time.perf_counter() - t0:.1f} s", flush=True)
    rep["meta"] = {"frames": {k: len(v) for k, v in frames.items()}, "hse_commit": None if ref is None else ref.commit,
                   "overrides": args.set}
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    if all(k in rep for k in ("planes", "hsv", "locator", "frames_extrinsics")):
        (out / "summary.md").write_text(summary_md(rep))
    print("HSE_INTEROP_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
