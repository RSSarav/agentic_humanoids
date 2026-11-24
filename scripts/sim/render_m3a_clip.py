#!/usr/bin/env python3
"""Render internal/results/phase3_M3A_completed.mp4 from the M3A scene runs (MuJoCo EGL kinematic replay).

Sonic env, one GPU (EGL). Every frame is a replay of RECORDED Isaac states (robot q/root + prop poses at 50 Hz);
nothing is re-simulated. Segments and cameras: ``clip`` in configs/sim/m3a_smoke.yaml; captions carry the measured
numbers from runs/sim/scenes_m3a/summary.json (scripts/sim/analyze_m3a.py).

    scripts/remote/clifford/run_job.sh 7 logs/sim_m3a_clip.log .envs/sonic/bin/python scripts/sim/render_m3a_clip.py
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agentic_humanoids.render.config import load_config  # noqa: E402
from agentic_humanoids.render.overlay import draw_overlay  # noqa: E402
from agentic_humanoids.render.scene import Scene  # noqa: E402
from agentic_humanoids.render.video import write_video  # noqa: E402
from agentic_humanoids.sim.scenes.base import SceneSpec  # noqa: E402
from agentic_humanoids.sim.smoke_config import SmokeConfig  # noqa: E402

DT = 0.02


def caption(row: dict) -> str:
    """One-line measured result of an env (from analyze_env)."""
    if "pick" in row and row.get("expect") == "pick_success":
        p = row["pick"]
        return (f"pick success={p['success']} ({p['grasp_mode']} grasp) lift {p['max_lift_m']:.3f} m, "
                f"hold {p['hold_time_s']:.2f} s, follow err {1000 * (row['follow_err_m'] or 0):.1f} mm")
    if row.get("expect") == "no_attach":
        return f"attach events: {len([e for e in row['events'] if e[0] == 'attach'])} (min dist " \
               f"{row.get('pass_by_min_surface_dist_m', 0):.3f} m)"
    if "basket" in row:
        b = row["basket"]
        return (f"basket success={b['success']} release {b['release_time_s']} s, inside {b['in_basket_time_s']:.2f} s, "
                f"final speed {b['final_speed_mps']:.3f} m/s, stays 3 s={row['basket_stays_3s']}")
    if "demo" in row and "min_ankle_to_ball_surface_m" in row["demo"]:
        d = row["demo"]
        return (f"open loop: pelvis {d['pelvis_xy_err_at_kick_frame_m']:.2f} m off the reference at the kick frame; "
                f"ankle-ball gap {d['min_ankle_to_ball_surface_m']:.2f} m; kicked={row['kick']['kicked']}")
    if "demo" in row:
        d = row["demo"]
        return (f"open loop: pelvis {d['pelvis_xy_err_at_sit_frame_m']:.2f} m off the reference; lowest pelvis "
                f"{d['pelvis_to_seat_centre_xy_m']:.2f} m from the seat; seated={row['sit']['seated']}")
    if "kick" in row:
        k = row["kick"]
        return (f"kicked={k['kicked']} horizontal displacement {k['displacement_m']:.3f} m "
                f"(threshold {k['thresholds']['min_displacement_m']:.2f} m)")
    if "sit" in row:
        s = row["sit"]
        return (f"seated={s['seated']} ({s['source']}), seated {s['seat_time_s']:.2f} s "
                f"(pelvis <= {s['max_pelvis_above_seat_m']:.3f} m above the seat)")
    return ""


def render_segment(seg: dict, rows: dict, size, fps: float) -> list[np.ndarray]:
    d = REPO / "runs/sim/scenes_m3a" / seg["run"] / f"env{seg['env']}"
    tel = dict(np.load(d / "telemetry.npz", allow_pickle=False))
    plan = json.loads((d / "plan.json").read_text())
    spec = SceneSpec(**plan["spec"])
    objs = spec.render_objects()
    dyn = [o["name"] for o in objs if f"prop_{o['name']}_pos" in tel]
    sc = SmokeConfig.from_yaml().scripted                    # MuJoCo box sizes are half-extents
    objs.append({"name": "probe", "type": "box", "pos": [0, 0, -20], "size": [v / 2 for v in sc.probe_size_m],
                 "rgba": [0.95, 0.95, 0.95, 0.35]})
    if "prop_pelvis_proxy_pos" in tel:
        objs.append({"name": "pelvis_proxy", "type": "box", "pos": [0, 0, -20], "size": [v / 2 for v in sc.proxy_size_m],
                     "rgba": [0.2, 0.6, 0.9, 1.0]})
    cam = {"distance": seg["distance"], "azimuth": seg["azimuth"], "elevation": seg["elevation"]}
    sc = Scene(load_config({"size": list(size), "camera": cam}), objs)
    row = rows.get(f"env{seg['env']}", {})
    cap = caption(row)
    att = tel.get("attached")
    idx = {v: k for k, v in json.loads(str(tel["object_index_json"])).items()}
    t0, t1 = seg["t"]
    steps = np.arange(int(t0 / DT), min(int(t1 / DT), len(tel["t"]) - 1), int(round(1 / (fps * DT))))
    look = None
    frames = []
    try:
        for s in steps:
            sc.set_robot(0, tel["root_pos"][s], tel["root_quat"][s], tel["q"][s])
            for n in dyn:
                sc.set_object(n, tel[f"prop_{n}_pos"][s])
            sc.set_object("probe", tel["prop_probe_pos"][s])
            if "prop_pelvis_proxy_pos" in tel:
                sc.set_object("pelvis_proxy", tel["prop_pelvis_proxy_pos"][s])
            if seg.get("track"):
                tgt = np.array([*tel["root_pos"][s][:2], 0.7])
                look = tgt if look is None else 0.9 * look + 0.1 * tgt
            else:
                look = np.asarray(seg["lookat"], float)
            img = sc.render(look)
            status = ""
            if att is not None and int(att[s]) > 0:
                status = f"attached: {idx.get(int(att[s]), '?')} (attachment grasp)"
            lines = [f"t={(s + 1) * DT:.2f}s  [{seg['run']} env{seg['env']}]", status]
            frames.append(draw_overlay(img, [x for x in lines if x], title=seg["title"], font_size=13))
        if cap:
            last = draw_overlay(frames[-1] if frames else np.zeros((size[1], size[0], 3), np.uint8),
                                ["", "", *textwrap.wrap(cap, 58)], font_size=13, rgb=(255, 255, 0))
            frames.extend([last] * int(1.5 * fps))
    finally:
        sc.close()
    return frames


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/sim/m3a_smoke.yaml"))
    ap.add_argument("--summary", default=str(REPO / "runs/sim/scenes_m3a/summary.json"))
    ap.add_argument("--out", default=str(REPO / "internal/results/phase3_M3A_completed.mp4"))
    a = ap.parse_args()
    c = yaml.safe_load(open(a.config))["clip"]
    summ = json.loads(Path(a.summary).read_text())
    frames = []
    for seg in c["segments"]:
        if not (REPO / "runs/sim/scenes_m3a" / seg["run"] / f"env{seg['env']}" / "telemetry.npz").exists():
            print(f"skip {seg['run']} env{seg['env']}: no telemetry")
            continue
        rows = {r.get("env"): r for r in summ.get(seg["run"], [])}
        fr = render_segment(seg, rows, c["size"], c["fps"])
        print(f"{seg['run']} env{seg['env']}: {len(fr)} frames")
        frames.extend(fr)
    out = write_video(np.stack(frames), a.out, c["fps"], crf=30)
    print(f"wrote {out} ({Path(out).stat().st_size / 1e6:.2f} MB, {len(frames) / c['fps']:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
