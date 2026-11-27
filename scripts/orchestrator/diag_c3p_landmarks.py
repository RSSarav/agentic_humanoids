#!/usr/bin/env python3
"""C3p landmark diagnostics: why does perception's pelvis estimator see no landmark (DR on, left-hand cells)?

One Isaac RTX process (sonic env, ``AH_ISOLATE=bwrap``) built exactly as API-2 builds C3p
(:func:`agentic_humanoids.orchestrator.live_perception.make_c3p_runtime`). For every reset and cell it records, per
torso-camera frame: pixels of each segmentation label (marker / button / wall / robot), the commanded and the
read-back marker prop pose, where the marker centre projects in the image (and whether it is inside the frame), the
rendered camera pose against the forward-kinematics camera (068 guard), the RGB mean, and the estimator's answer
(``landmark`` or ``tried``). Optional remedies (``--remedies``) are tried in the same state when the marker is not seen.

Run (one GPU, RTX under bwrap; ~5 min per process):
    AH_ISOLATE=bwrap OMP_NUM_THREADS=4 scripts/remote/clifford/run_job.sh <gpu> logs/diag_c3p_dron.log .envs/sonic/bin/python \\
        scripts/orchestrator/diag_c3p_landmarks.py --dr on --out runs/orchestrator/prefreeze/c3p_diag/dron

Output: ``<out>/rows.jsonl`` (one JSON row per frame) and ``<out>/<tag>.png`` (RGB of every frame, half size).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

#: depth-0.30 protocol cells (face = cell + 0.1545 m): right-hand z0.90 y-0.20 and left-hand z1.30 y+0.20 / z1.00 y+0.20
CELLS = {"right_z090": (0.4545, -0.20, 0.90), "left_z130": (0.4545, 0.20, 1.30), "left_z100": (0.4545, 0.20, 1.00)}


def frame_stats(frame, marker_w: np.ndarray, cam_model) -> dict:
    """Label pixel counts, marker projection and render health of one ``PerceptionFrame``.

    Example (needs a live frame)::

        frame_stats(cam.grab("x", gt=[]), np.array([0.47, 0.0, 1.2]), cam.model)["px"]     # {'marker_1': 3801, ...}
    """
    ids = np.asarray(frame.obs.instance_ids)
    px = {name: int(np.count_nonzero(ids == k)) for k, name in frame.labels.items()}
    T_cw = frame.obs.T_world_cam.inverse()
    p_c = T_cw.apply(np.asarray(marker_w, dtype=np.float64))
    uv = None
    inside = False
    if p_c[2] > 1e-3:
        uv = [float(cam_model.K[0, 0] * p_c[0] / p_c[2] + cam_model.K[0, 2]), float(cam_model.K[1, 1] * p_c[1] / p_c[2] + cam_model.K[1, 2])]
        inside = bool(0 <= uv[0] < cam_model.width and 0 <= uv[1] < cam_model.height)
    depth = np.asarray(frame.obs.depth)
    d_at = None
    if inside:
        d_at = float(depth[int(uv[1]), int(uv[0])])
    rgb = np.asarray(frame.obs.rgb)
    return {"px": px, "marker_cam": [round(float(x), 4) for x in p_c], "marker_uv": None if uv is None else [round(x, 1) for x in uv],
            "marker_in_image": inside, "depth_at_marker_m": None if d_at is None else round(d_at, 4),
            "rgb_mean": round(float(rgb.mean()), 2), "depth_valid_frac": round(float(np.mean(depth > 0)), 3),
            "extrinsics_dev": frame.extra.get("extrinsics_dev"), "sim_camera_w": frame.extra.get("sim_camera_w")}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dr", choices=["on", "off"], required=True)
    ap.add_argument("--resets", type=int, default=2)
    ap.add_argument("--cells", nargs="+", default=list(CELLS))
    ap.add_argument("--set", nargs="*", default=[], help="orchestrator config overrides a.b=v")
    ap.add_argument("--remedies", action="store_true", help="when the marker is not seen, try longer renders / re-writes")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.environ.get("AH_ISOLATE") == "bwrap" or "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # the bwrap namespace exposes one GPU (ordinal 0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from agentic_humanoids.orchestrator.config import load_orchestrator_config
    from agentic_humanoids.orchestrator.live_perception import make_c3p_runtime
    from agentic_humanoids.perception.pelvis_pose import button_landmarks

    t0 = time.time()
    cfg = load_orchestrator_config(a.set)
    over = {"domain_randomization": a.dr == "on", "push_events": False, "seed": 0}
    orch, pcfg = make_c3p_runtime(cfg, backend="oracle", tracker_overrides=over)
    sim, c3p = orch.sim, orch.extra["c3p"]
    cam, marker = c3p["camera"], c3p["marker"]
    obj = marker.props[pcfg.pelvis_estimator.marker.object_id]
    origin = np.asarray(sim.tr.origin, dtype=np.float64)
    print(json.dumps({"event": "launched", "s": round(time.time() - t0, 1), "dr": a.dr}), flush=True)

    def readback() -> list[float]:
        return [round(float(x), 4) for x in (obj.data.root_pos_w[0].detach().cpu().numpy() - origin)]

    def save_png(frame, tag: str) -> None:
        try:
            from PIL import Image

            Image.fromarray(np.asarray(frame.obs.rgb)[::2, ::2]).save(out / f"{tag}.png")
        except Exception:  # noqa: BLE001 - images are optional
            pass

    rows = []
    for r in range(a.resets):
        sim.reset(seed=r)
        sim.hold(cfg.regrounding.settle_s, name="settle")
        for cell in a.cells:
            face = np.asarray(CELLS[cell], dtype=np.float64)
            sim.place_button(face, 0.0)
            lms = button_landmarks(sim.button["face_world"], sim.button["yaw"], pcfg, **c3p.get("landmark_kw", lambda: {})())
            mk = lms[0]
            row = {"dr": a.dr, "reset": r, "cell": cell, "face": face.tolist(), "marker_cmd": [round(float(x), 4) for x in mk.prop_pose_w.pos],
                   "marker_readback": readback(), "dr_draw_hash": (sim.tr.dr_draw() or {}).get("draw_hash")}  # fmt: skip
            try:
                orch.perception_pose()
                est = orch.perception_pose.last
                row["estimate"] = {"landmark": est.landmark, "n_points": est.n_points, "tried": est.tried}
            except Exception as e:  # noqa: BLE001 - the failure is what we diagnose
                row["estimate"] = {"error": type(e).__name__, "detail": getattr(getattr(e, "info", None), "detail", None)}
            f = cam.grab(f"r{r}_{cell}", gt=[])
            row |= frame_stats(f, mk.position_w, cam.model)
            row["marker_readback_after"] = readback()
            save_png(f, f"r{r}_{cell}")
            if a.remedies and row["px"].get("marker_1", 0) == 0:
                rem = {}
                sim.hold(0.5, name="diag_hold")
                f2 = cam.grab("rem_hold", gt=[])
                rem["hold_0.5s"] = frame_stats(f2, mk.position_w, cam.model)["px"]
                sim.tr.isaac_scene.write_data_to_sim()
                sim.tr.mc._env.sim.render()
                f3 = cam.grab("rem_render", gt=[])
                rem["render"] = frame_stats(f3, mk.position_w, cam.model)["px"]
                row["remedies"] = rem
                save_png(f3, f"r{r}_{cell}_rem")
            rows.append(row)
            print(json.dumps(row, default=str), flush=True)
            with (out / "rows.jsonl").open("a") as fh:
                fh.write(json.dumps(row, default=str) + "\n")
    print(json.dumps({"event": "done", "n": len(rows), "s": round(time.time() - t0, 1)}), flush=True)
    sys.stdout.flush()
    os._exit(0)  # RTX kit under bwrap does not exit after close (known issue)


if __name__ == "__main__":
    main()
