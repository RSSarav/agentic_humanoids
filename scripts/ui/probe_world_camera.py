"""M0c probe: can a headless world-fixed RGB camera record the robot while SONIC tracks a ~30 s clip, and at what cost?

Tracks one SONIC example clip (``configs/ui.yaml`` ``video.probe.clip``) once per *condition* and round inside one Isaac
process and measures control steps per wall-clock second of ``SonicTracker.execute`` (lead-in + clip + hold):

* ``--mode off``: physics-only Kit, no camera (``enable_cameras: false``); conditions are plain repeats;
* ``--mode camera``: RTX Kit with ``scene["ui_world_camera"]`` (``sim.cameras.world_camera``); a condition
  ``<name>:<N>`` writes a JPEG every N control steps, ``<name>:0`` keeps the camera but never reads it, and a trailing
  ``g`` (``n5g:5g``) gates Kit rendering so it runs only on capture steps (``sim.cameras.recorder.RenderGate``);
  ``ref:0g`` (camera present, gated, never read: Kit never renders) is the in-process camera-off baseline; a trailing
  ``r`` (``vid:2r``) records the full **run video** instead (``sim.cameras.run_video.RunVideoRecorder``: every camera
  of ``--preset``, gated, banner burned in by writer threads, then ``finalize_run_video`` -> mp4s outside the timing).

Conditions run in ``--repeats`` rounds (``video.probe.repeats``), each round in a fresh seeded random order
(``sim.cameras.timing.condition_schedule``), so no condition always runs at the quietest time; each condition is then
compared with the baseline (``video.probe.baseline``) of the same round (``paired_costs``, ``M0C_PAIRED`` lines). Host
load (1-min load average) is logged at the start and end of every run.

Each run writes ``<out>/<name>_r<round>/{frames/*.jpg, index.jsonl, world_camera.mp4}``; ``--replica N`` also renders the
first run's telemetry with the MuJoCo EGL replica (``sim.cameras.replica``) every N steps. The summary goes to
``<out>/probe_result.json`` and one ``M0C_RESULT`` line per condition. Run on ONE GPU through the job runner; the camera
mode needs ``AH_ISOLATE=bwrap`` on clifford (driver 570.133.07):

  AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/m0c_camera.log env PYTHONPATH=src \\
      .envs/sonic/bin/python scripts/ui/probe_world_camera.py --mode camera --out runs/ui/m0c/camera_v4 \\
      --conditions ref:0g n5g:5g n10g:10g n5:5 --repeats 3

Run-video cost of the defaults (1280x720 world + close-up, every 2 steps = 25 fps, gated, banner, DLAA):

  AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/video_cost.log env PYTHONPATH=src \
      .envs/sonic/bin/python scripts/ui/probe_world_camera.py --mode camera --preset tabletop \
      --out runs/ui/video_cost/v1 --conditions ref:0g vid:2r --repeats 3
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))

STEP_HZ = 50.0


def parse_condition(spec: str) -> tuple[str, int, bool]:
    """``"name:N"`` / ``"name:Ng"`` / ``"name:Nr"`` -> ``(name, N, gated)`` (``r`` = run video, always gated).

    Example:
        >>> parse_condition("n5g:5g"), parse_condition("off:0"), parse_condition("vid:2r")
        (('n5g', 5, True), ('off', 0, False), ('vid', 2, True))
    """
    name, _, n = spec.partition(":")
    gated = n.endswith("g") or n.endswith("r")
    return name, int(n.rstrip("gr") or 0), gated


def is_run_video(spec: str) -> bool:
    """True for a run-video condition (``name:Nr``).

    Example:
        >>> is_run_video("vid:2r"), is_run_video("n5g:5g")
        (True, False)
    """
    return spec.partition(":")[2].endswith("r")


def driver_version() -> str | None:
    """NVIDIA driver version from ``nvidia-smi`` (None if unavailable).

    Example:
        >>> v = driver_version(); v is None or v.count(".") >= 1
        True
    """
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        return None


def log(msg: str) -> None:
    """Tagged progress line.

    Example:
        >>> log("hi")
        [m0c] hi
    """
    print(f"[m0c] {msg}", flush=True)


def main() -> int:  # noqa: C901, PLR0915  (one linear probe)
    """Launch SONIC (+ camera), run each condition, write the summary, then hard-exit (Kit may hang on close).

    Example:
        >>> # python scripts/ui/probe_world_camera.py --mode off --out runs/ui/m0c/off --conditions off1:0 off2:0
        >>> # -> "M0C_RESULT mode=off cond=off1 round=0 order=0 every_n=0 gated=False status=ok steps=1475 steps_per_s=..."
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["camera", "off"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", nargs="+", default=None)
    ap.add_argument("--repeats", type=int, default=None, help="rounds of all conditions (default video.probe.repeats)")
    ap.add_argument("--order", choices=["shuffled_rounds", "given"], default=None,
                    help="run order within each round (default video.probe.order)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-sim-s", type=float, default=0.0, help="cut each condition after this much sim time (0 = full)")
    ap.add_argument("--replica", type=int, default=0, help="MuJoCo EGL replica of the first condition every N steps")
    ap.add_argument("--place", choices=["runtime", "spawn"], default="runtime",
                    help="runtime: write the camera world pose after launch (eye + env origin); spawn: CameraCfg offset only")
    ap.add_argument("--set", nargs="*", default=[], help="configs/ui.yaml overrides, e.g. video.world_camera.hfov_deg=50")
    ap.add_argument("--preset", default=None, help="camera preset of configs/ui.yaml video.presets (adds its close-up)")
    args = ap.parse_args()
    os.chdir(REPO)

    from agentic_humanoids.sim.cameras import (
        CAMERA_KEY,
        CAMERA_KEYS,
        camera_set,
        cameras_app_hook,
        hide_debug_markers,
        load_video_config,
        place_world_camera,
        table_prop,
    )
    from agentic_humanoids.sim.cameras.recorder import RenderGate, WorldCameraRecorder, assemble_mp4
    from agentic_humanoids.sim.cameras.run_video import RunVideoRecorder, finalize_run_video
    from agentic_humanoids.sim.cameras.settings import apply_rtx_settings
    from agentic_humanoids.sim.cameras.timing import condition_schedule, paired_costs
    from agentic_humanoids.tracking.example_clips import load_example_clip

    vc = load_video_config(overrides=args.set)
    pc = vc.probe
    cams = camera_set(vc, args.preset)
    wc = cams["world"]
    camera = args.mode == "camera"
    specs = args.conditions or (["n5:5", "n10:10"] if camera else ["off:0"])
    conds = {c[0]: c for c in (parse_condition(x) for x in specs)}
    run_video = {parse_condition(x)[0] for x in specs if is_run_video(x)}
    repeats = args.repeats if args.repeats is not None else pc.repeats
    schedule = condition_schedule(list(conds), repeats, seed=pc.order_seed, order=args.order or pc.order)
    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    isolate = os.environ.get("AH_ISOLATE", "none")
    if isolate == "bwrap":
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # the bwrap namespace exposes exactly one GPU (ordinal 0)
    meta = {"mode": args.mode, "driver": driver_version(), "isolate": isolate, "clip": pc.clip, "seed": args.seed,
            "schedule": [f"{n}_r{r}" for r, n in schedule], "baseline": pc.baseline,
            "world_camera": wc.model_dump(), "cameras": sorted(cams), "preset": args.preset,
            "record": vc.record.model_dump(), "rtx": vc.rtx.model_dump(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    log(f"meta {json.dumps(meta)}")

    from agentic_humanoids.tracking.config import TrackerConfig
    from agentic_humanoids.tracking.sonic_tracker import SonicTracker

    ov = {"enable_cameras": camera, "props": [table_prop(pc.table)], "work_dir": f"{args.out}/_tracker",
          "log_dir": "logs/ui"}
    t0 = time.time()
    tr = SonicTracker(TrackerConfig.load(overrides=ov), app_hooks=[cameras_app_hook(cams)] if camera else [])
    meta["launch_s"] = round(time.time() - t0, 1)
    log(f"SONIC launched in {meta['launch_s']} s (camera={camera}); Kit log {tr._launch_log}")
    cam = tr.isaac_scene[CAMERA_KEY] if camera else None
    sensors = {n: tr.isaac_scene[CAMERA_KEYS[n][0]] for n in cams} if camera else {}
    gate = RenderGate(tr.mc._env.sim) if camera else None
    if camera:
        meta["rtx_settings"] = apply_rtx_settings(vc.rtx)
    tr.reset(seed=args.seed)
    root_w = tr.robot.data.root_pos_w[0].tolist()
    meta["origin_w"] = [round(float(v), 4) for v in tr.origin]
    meta["robot_root_w"] = [round(float(v), 4) for v in root_w]
    meta["debug_markers_hidden"] = hide_debug_markers(tr) if wc.hide_debug_markers else False
    if camera:
        meta["camera_pose"] = ({n: place_world_camera(sensors[n], cams[n], tr.origin) for n in cams} if args.place == "runtime" else
                               {"spawn": {"pos_w": cam.data.pos_w[0].tolist(), "quat_w_ros": cam.data.quat_w_ros[0].tolist()}})
        meta["camera_prim"] = cam.cfg.prim_path
    log(f"origin_w={meta['origin_w']} robot_root_w={meta['robot_root_w']} camera_pose={meta.get('camera_pose')}")
    motion = load_example_clip(pc.clip)
    budget = motion.q.shape[0] / motion.fps + pc.lead_in_s + pc.extra_hold_s + 5.0
    max_s = min(budget, args.max_sim_s) if args.max_sim_s > 0 else budget

    results = []
    for i, (rnd, cname) in enumerate(schedule):
        name, every_n, gated = conds[cname]
        run_dir = out / f"{name}_r{rnd}"
        tr.reset(seed=args.seed)
        tr.step(pc.settle_steps)
        rec = None
        if camera and every_n > 0 and name in run_video:
            rec = RunVideoRecorder(sensors, run_dir, every_n, vc.record, wc.jpeg_quality, gate=gate,
                                   renders_per_capture=wc.renders_per_capture, source="isaac_rtx")
            rec.labels["phase"] = f"probe {name} r{rnd}"
            tr.add_step_callback(rec)
        elif camera and every_n > 0:
            rec = WorldCameraRecorder(cam, run_dir, every_n, wc.jpeg_quality, gate=gate,
                                      renders_per_capture=wc.renders_per_capture)
            tr.add_step_callback(rec)
        if gated and gate is not None:
            gate.enable()
        load0 = os.getloadavg()[0]
        t1 = time.perf_counter()
        r = tr.execute(motion, name=f"m0c/{name}", align=True, lead_in_s=pc.lead_in_s, extra_hold_s=pc.extra_hold_s,
                       max_s=max_s)
        wall = time.perf_counter() - t1
        if gate is not None:
            gate.disable()
        row = {"cond": name, "round": rnd, "order": i, "every_n": every_n, "gated": gated, "status": r["status"],
               "steps": int(r["steps"]), "load1_start": round(load0, 2), "load1_end": round(os.getloadavg()[0], 2),
               "wall_s": round(wall, 3), "steps_per_s": round(r["steps"] / wall, 2),
               "realtime_factor": round(r["steps"] / STEP_HZ / wall, 3),
               "mpjpe_l_mm": round(float(r["mpjpe_l_mm"]), 2)}
        if isinstance(rec, RunVideoRecorder):
            t_close = time.perf_counter()
            rec.close()  # waits for the writer threads: part of the recording cost, reported separately
            row["writer_drain_s"] = round(time.perf_counter() - t_close, 3)
            row["steps_per_s_incl_drain"] = round(r["steps"] / (wall + row["writer_drain_s"]), 2)
            row.update({f"cam_{k}": v for k, v in rec.summary().items()})
            v = finalize_run_video(run_dir, rec, source="isaac_rtx", reason="probe", cameras=cams)
            row["mp4"] = {k: str(Path(x).relative_to(REPO)) for k, x in v["mp4"].items()}
            row["encode_errors"] = v["errors"]
        elif rec is not None:
            rec.close()
            row.update({f"cam_{k}": v for k, v in rec.summary().items()})
            if rec.rows:
                try:
                    row["mp4"] = str(Path(assemble_mp4(rec.frames_dir, run_dir / "world_camera.mp4",
                                                       STEP_HZ / every_n)).relative_to(REPO))
                except Exception as e:  # noqa: BLE001  (video is a by-product; the timing is the result)
                    row["mp4_error"] = repr(e)
        if i == 0 and args.replica > 0:
            try:
                from agentic_humanoids.sim.cameras.replica import render_replica

                rep = render_replica(tr.telemetry_arrays(), vc, out / "replica", args.replica, wc.jpeg_quality,
                                     pc.table)
                rep["mp4"] = str(Path(assemble_mp4(out / "replica" / "frames", out / "replica" / "replica.mp4",
                                                   STEP_HZ / args.replica)).relative_to(REPO))
                meta["replica"] = rep
                log(f"replica {json.dumps(rep)}")
            except Exception as e:  # noqa: BLE001
                meta["replica"] = {"error": repr(e)}
                log(f"replica FAILED {e!r}")
        results.append(row)
        log("M0C_RESULT mode=" + args.mode + " " + " ".join(f"{k}={v}" for k, v in row.items()))
        paired = paired_costs(results, pc.baseline) if any(x["cond"] == pc.baseline for x in results) else {}
        (out / "probe_result.json").write_text(json.dumps({"meta": meta, "results": results, "paired": paired},
                                                          indent=1))
    for cname, p in paired.items():
        log(f"M0C_PAIRED cond={cname} baseline={pc.baseline} " + " ".join(f"{k}={v}" for k, v in p.items()))
    log(f"done: {out.relative_to(REPO)}/probe_result.json")
    sys.stdout.flush()
    os._exit(0)  # Kit shutdown can hang under bwrap; everything is on disk


if __name__ == "__main__":
    sys.exit(main())
