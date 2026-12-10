#!/usr/bin/env python
"""Seeded pick / place runs through SONIC (061 tabletop side pick, 062 ground pick, 082 NL pick via API-3, 083 ball-to-basket,
M0b ``t_sort_probe``: API-2 pick -> place of each of 3 cubes into the basket).

One Isaac process per task (props fixed per process; layouts move them). Every run writes its run directory
(``<out>/<run_id>/``: result.json, plan.json, approach.json, motion_*.npz, telemetry.npz) and, when it finishes, one JSON
row in ``<out>/rows.jsonl``; ``<out>/summary.json`` has success with Wilson 95% CIs, failure modes and wall times.
Stall guard: ``--run-timeout-s 900`` ends the process with exit code 75 (after a TIMEOUT row, ``failure_mode: timeout``)
when one run makes no progress for 900 s; relaunch with ``--resume`` until the exit code is not 75.
**Grasp mode** stated in every row and summary: ``attach`` (attachment abstraction; SONIC's G1 has fixed Dex3 fingers) or,
with ``--set grasp.mode=physics``, the real finger grasp (articulated Dex3 fingers close at the grasp, friction-only hold).
**Video**: every cell is recorded into ``<out>/<run_id>/video/`` (``world_camera.mp4``, ``closeup_camera.mp4``,
``composite.mp4``, ``provenance.json``) by the Isaac RTX cameras of ``configs/ui.yaml`` ``video`` (preset from
``video.scene_presets[<task scene>]``), at 25 fps = sim real time, with a banner (sim time, skill, phase, and
``ATTACHED: <obj> (sim weld, not a physical grasp)``). RTX needs ``AH_ISOLATE=bwrap`` on clifford; without it (or on a
driver in ``video.rtx.blocked_driver_prefixes``) the video is the MuJoCo replica labelled ``KINEMATIC REPLAY - no
physics``. ``--no-video`` (or ``video.record.enabled: false``) turns it off; ``--vset`` overrides ``configs/ui.yaml``.

Usage (GPU, sonic env; one GPU through scripts/remote/clifford/run_job.sh):
    scripts/remote/clifford/run_job.sh 2 logs/pick_t061.log .envs/sonic/bin/python scripts/orchestrator/pick_run.py --task t061 --out runs/orchestrator/pick/t061_v1
    scripts/remote/clifford/run_job.sh 2 logs/pick_t062.log .envs/sonic/bin/python scripts/orchestrator/pick_run.py --task t062 --out runs/orchestrator/pick/t062_v1 --run-timeout-s 900 --resume
    AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh 2 logs/pick_t082.log .envs/sonic/bin/python scripts/orchestrator/pick_run.py --task t082 --out runs/orchestrator/pick/t082_v1 --hard-exit
    scripts/remote/clifford/run_job.sh 2 logs/pick_t083.log .envs/sonic/bin/python scripts/orchestrator/pick_run.py --task t083 --out runs/orchestrator/pick/t083_v1
    scripts/remote/clifford/run_job.sh 2 logs/pick_sort_probe.log .envs/sonic/bin/python scripts/orchestrator/pick_run.py --task t_sort_probe --out runs/orchestrator/pick/t_sort_probe_v1 --run-timeout-s 900 --resume
    AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh 2 logs/pick_sort_video.log env PYTHONPATH=src .envs/sonic/bin/python scripts/orchestrator/pick_run.py --task t_sort_probe --out runs/orchestrator/pick/t_sort_video --limit 2 --hard-exit
CPU dry run (kinematic fake, no physics):  .envs/sonic/bin/python scripts/orchestrator/pick_run.py --task t061 --fake --limit 2 --out runs/orchestrator/pick/fake_t061

Example output line (one per run):
    {"run_id": "t061_L0_s0", "status": "SUCCEEDED", "success": true, "failure_mode": null, "grasp_mode": "attach (...)", ...}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agentic_humanoids.orchestrator.metrics import wilson_ci  # noqa: E402
from agentic_humanoids.orchestrator.pick.config import load_pick_config  # noqa: E402
from agentic_humanoids.orchestrator.pick.execute import GRASP_MODE, PickRuntime, execute_pick_skill, grasp_mode_text  # noqa: E402
from agentic_humanoids.orchestrator.pick.scenes import spawn_for_seed, target_of, task_scene, task_spawn_xy_yaw  # noqa: E402
from agentic_humanoids.schemas import SkillRequest  # noqa: E402

ROW_METRICS = ("success", "executed", "fell", "attached", "dropped", "max_lift_m", "hold_time_s", "palm_obj_min_mm", "palm_err_at_contact_mm",
               "tracking_err_mm", "drift_mm", "obj_moved_before_attach_mm", "obj_tilt_before_attach_deg", "servo_updates",
               "plan_table_penetration_mm", "plan_object_contact_frames", "attach_step", "released", "place_xy_err_mm", "final_obj_in_aabb",
               "palm_grasp_mm_at_window_open", "palm_grasp_mm_at_grasp", "drift_mm_at_grasp", "servo_extra_dwell_s",
               "release_from_centre_mm", "release_height_above_rim_m", "attach_dist_mm", "attach_centre_mm", "snap_mm", "snap_deg", "snap_over_limit", "hand_yaw_deg",
               "attach_refused_region_steps", "attach_refused_speed_steps", "attach_refused_snap_steps", "clearance_replans",
               "release_err_xy_mm", "release_palm_err_mm", "release_measured_from_centre_mm", "release_clearance_above_rim_m",
               "planned_clearance_above_rim_m", "release_corrections", "release_gate_ok", "release_inside_opening",
               "basket_detector_success", "settle_time_s")  # fmt: skip


def log(**kw) -> None:
    print(json.dumps(kw, default=str), flush=True)


class Recorder:
    """``<out>/rows.jsonl`` written one row per finished run, ``--resume`` (skip recorded run ids, TIMEOUT rows included)
    and the per-run stall guard (``--run-timeout-s``: :class:`~agentic_humanoids.common.watchdog.RunWatchdog` writes a
    TIMEOUT row, ``failure_mode: timeout``, and ends the process with exit code 75; relaunch with ``--resume``).

    Example:
        >>> import tempfile; out = Path(tempfile.mkdtemp())
        >>> rec = Recorder(out, resume=False, timeout_s=0); rec.write({"run_id": "t_L0_s0", "success": True})
        >>> rec2 = Recorder(out, resume=True, timeout_s=0); rec2.done, len(rec2.rows)
        ({'t_L0_s0'}, 1)
        >>> rec2._timeout("t_L0_s1", 901.0)            # what the watchdog thread calls; the row is also logged  # doctest: +ELLIPSIS
        {"run_id": "t_L0_s1", ..., "status": "TIMEOUT", ..., "failure_mode": "timeout", ...}
        >>> Recorder(out, resume=True, timeout_s=0).done == {"t_L0_s0", "t_L0_s1"}
        True
    """

    def __init__(self, out: Path, resume: bool, timeout_s: float) -> None:
        from agentic_humanoids.common.runs import read_jsonl
        from agentic_humanoids.common.watchdog import RunWatchdog

        self.path = Path(out) / "rows.jsonl"
        self.rows: list[dict] = read_jsonl(self.path) if resume else []
        if not resume:
            self.path.write_text("")
        self.done = {r.get("run_id") for r in self.rows}
        self._cell: dict = {}
        self.watchdog = RunWatchdog(timeout_s, on_timeout=self._timeout)

    def write(self, row: dict) -> None:
        self.rows.append(row)
        with self.path.open("a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")

    def _timeout(self, run_id: str, elapsed_s: float) -> None:
        c = self._cell if self._cell.get("run_id") == run_id else {}
        row = {"run_id": run_id, "layout": c.get("layout"), "seed": c.get("seed"), "status": "TIMEOUT", "error": "TIMEOUT",
               "error_reason": f"no progress for {elapsed_s:.0f} s", "failure_mode": "timeout", "success": False,
               "executed": False, "grasp_mode": _GM["text"], "wall_s": round(elapsed_s, 1)}  # fmt: skip
        log(**row)
        self.write(row)

    @contextmanager
    def run(self, cell: dict) -> Iterator[None]:
        """Guard one run (no-op guard when the timeout is 0)."""
        self._cell = cell
        with self.watchdog.guard(cell["run_id"]):
            yield


def cells(pcfg, task: str, limit: int | None, layouts: list[int] | None = None) -> list[dict]:
    """Run cells of a task (``layouts`` keeps only those layouts: one grid split over several GPUs).

    Example:
        >>> [c["run_id"] for c in cells(load_pick_config(), "t_sort_probe", None, [1])]
        ['t_sort_probe_L1_s0', 't_sort_probe_L1_s1', 't_sort_probe_L1_s2']
    """
    tc = pcfg.tasks[task]
    out = []
    if tc.scene == "ground":
        for i, pos in enumerate(tc.positions):
            for s in tc.seeds:
                out.append({"run_id": f"{task}_P{i}_s{s}", "position": pos, "seed": s, "layout": i})
    else:
        for L in tc.layouts:
            if layouts and L not in layouts:
                continue
            for s in tc.seeds:
                out.append({"run_id": f"{task}_L{L}_s{s}", "layout": L, "seed": s})
    return out[:limit] if limit else out


def video_start(sim, out_dir: Path, **labels):
    """Start the run video of one cell if the runtime records video (the CPU fake does not).

    Example:
        >>> video_start(object(), Path("runs/x/video")) is None
        True
    """
    f = getattr(sim, "start_video", None)
    return None if f is None else f(out_dir, **labels)


def video_stop(sim, **extra) -> dict | None:
    """Finish the cell's video; returns ``{source, mp4: {name: path}, errors}`` for the row (None without video).

    Example:
        >>> video_stop(object()) is None
        True
    """
    f = getattr(sim, "stop_video", None)
    v = None if f is None else f(**extra)
    if not v:
        return None
    return {"source": v["source"], "fps": v["fps"], "mp4": {k: str(x) for k, x in v["mp4"].items()}, "errors": v["errors"]}


def make_runtime(a, pcfg, task: str, spec0):
    from agentic_humanoids.orchestrator.config import load_orchestrator_config

    ocfg = load_orchestrator_config(a.oset)
    walk = pcfg.tasks[task].scene != "ground"
    cam = None
    if a.fake:
        from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime

        sim = KinematicPickRuntime(pcfg, spec0, walk_gain=a.fake_walk_gain, settle_lean_m=getattr(a, "fake_settle_lean_m", None))
    else:
        from agentic_humanoids.orchestrator.pick.runtime import IsaacPickRuntime

        if a.perception not in (None, "gt"):
            from agentic_humanoids.orchestrator.pick.instruction import pick_perception_config

            cam = pick_perception_config(spec0, a.perception, getattr(a, "perception_set", None))  # sort: sort.perception.set
        if os.environ.get("AH_ISOLATE") == "bwrap" or "CUDA_VISIBLE_DEVICES" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # bwrap namespace: the one visible GPU is ordinal 0
        from agentic_humanoids.orchestrator.video import make_video_session

        video = make_video_session(pcfg.tasks[task].scene, record=False if a.no_video else None, overrides=a.vset,
                                   perception_camera=cam is not None)  # None with perception (video.record.with_perception)
        log(event="video", **(video.describe() if video is not None else {"source": "off", "reason": "perception camera"}))
        sim = IsaacPickRuntime(ocfg, pcfg, spec0, tracker_overrides={"gpu": 0}, camera=cam, video=video)
    _GM["text"] = grasp_mode_text(sim)  # attach | physics (--set grasp.mode=physics: articulated Dex3 finger grasp)
    return PickRuntime.from_config(sim, pcfg=pcfg, ocfg=ocfg, walk=walk), cam


_GM = {"text": GRASP_MODE}  # disclosure of the runtime's grasp mode (set once the runtime exists)


def row_of(cell: dict, res, extra: dict | None = None) -> dict:
    ex = res.provenance.extra or {}
    r = {"run_id": cell["run_id"], "layout": cell.get("layout"), "seed": cell["seed"], "skill_id": res.skill_id, "status": res.status.value,
         "failure_mode": ex.get("failure_mode"), "error": None if res.error is None else res.error.code.value,
         "error_reason": None if res.error is None else (res.error.detail or {}).get("reason"), "object_id": ex.get("object_id"),
         "side": (ex.get("grasp_plan") or {}).get("side"), "api1": {k: (ex.get("api1") or {}).get(k) for k in ("source", "profile", "bank_distance_m", "clip_start_offset_m")},
         "approach_walks": ex.get("approach_walks"), "approach_in_reach": ex.get("approach_in_reach"), "target_error_mm": ex.get("target_error_mm"),
         "transit": ((ex.get("pick_block") or {}).get("transit") or {}).get("variant"), "grasp_mode": _GM["text"],
         "approach_backward_steps": ex.get("approach_backward_steps"), "servo_mode": ex.get("servo_mode"), "grasp_moment": ex.get("grasp_moment"),
         "place_release_mode": ex.get("place_release_mode"), "plan_s": (ex.get("timings_extra_s") or {}).get("plan_s"),
         "hand_request": ex.get("hand_request"), "attach_rule": ex.get("attach_rule"), "attach_obj_in_palm_m": ex.get("attach_obj_in_palm_m"),
         "clearance_replan_log": ex.get("clearance_replans"), "release": ex.get("release"), "release_correction_log": ex.get("release_corrections"),
         "container_reason": (ex.get("container_detector") or {}).get("reason"),
         "timings": res.timings.model_dump(), "run_dir": res.run_dir}  # fmt: skip
    r |= {k: res.metrics.get(k) for k in ROW_METRICS if k in res.metrics}
    return r | (extra or {})


def summarize(rows: list[dict], key: str = "success") -> dict:
    scored = [r for r in rows if r.get("failure_mode") != "out_of_workspace"]
    n, k = len(scored), sum(1 for r in scored if r.get(key))
    modes: dict[str, int] = {}
    for r in scored:
        if not r.get(key):
            m = r.get("failure_mode") or "unknown"
            modes[m] = modes.get(m, 0) + 1
    walls = [r["wall_s"] for r in scored if r.get("wall_s") is not None]
    return {"n": n, "succeeded": k, "rate": round(k / max(n, 1), 3), "wilson95": [round(x, 3) for x in wilson_ci(k, n)],
            "failure_modes": modes, "out_of_workspace": len(rows) - n, "wall_s_median": None if not walls else round(float(np.median(walls)), 1),
            "wall_s_max": None if not walls else round(float(np.max(walls)), 1)}  # fmt: skip


def run_api2(a, pcfg, task: str, rt, out: Path, rec: Recorder) -> None:
    tc = pcfg.tasks[task]
    sid = "pick_ground" if tc.scene == "ground" else "pick_side_table"
    for cell in cells(pcfg, task, a.limit):
        if cell["run_id"] in rec.done:
            continue
        spec = task_scene(pcfg, task, layout=cell["layout"], position=cell.get("position"))
        oid = tc.ball if tc.scene == "ground" else target_of(pcfg, task, cell["layout"])[0]
        t0 = time.time()
        with rec.run(cell):
            rt.sim.set_layout(spec)
            rt.sim.reset(cell["seed"], spawn_for_seed(pcfg, task_spawn_xy_yaw(pcfg, task), cell["seed"]))
            video_start(rt.sim, out / cell["run_id"] / "video", run=cell["run_id"])
            rt.sim.hold(pcfg.execution.object_settle_s, name="object_settle")
            o = rt.sim.objects()[oid]
            req = SkillRequest(skill_id=sid, object_id=oid, target={"position": list(o["pos"]), "frame": "world"}, seed=cell["seed"],
                               request_id=cell["run_id"])  # fmt: skip
            res = execute_pick_skill(req, rt, run_dir=out / cell["run_id"])
            vid = video_stop(rt.sim, run_id=cell["run_id"], success=bool(res.metrics.get("success")))
        row = row_of(cell, res, {"wall_s": round(time.time() - t0, 1), "object_xy": [round(o["pos"][0], 3), round(o["pos"][1], 3)],
                                 "video": vid})  # fmt: skip
        rec.write(row)
        log(**row)
    if tc.floor_cells and not a.limit:  # ground-level balls: 037 gate of API-1 only (never executed)
        from agentic_humanoids.motiongen.api import generate_motion

        for i, xy in enumerate(tc.floor_cells):
            if f"{task}_floor{i}" in rec.done:
                continue
            p = [float(xy[0]), float(xy[1]) + 0.059, 0.04]
            r = generate_motion({"skill_id": "pick_ground", "target": {"position": p, "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}},
                                 "end_effector": "right_rubber_hand", "options": {"mode": pcfg.motion_source.mode}})  # fmt: skip
            row = {"run_id": f"{task}_floor{i}", "seed": None, "skill_id": "pick_ground", "status": "ERROR" if r.error else "NOT_EXECUTED",
                   "failure_mode": "out_of_workspace" if (r.error and r.error.code.value == "TARGET_UNREACHABLE") else "generation",
                   "error": None if r.error is None else r.error.code.value, "error_reason": None if r.error is None else (r.error.detail or {}).get("reason"),
                   "grasp_point_rb": p, "success": False, "executed": False, "grasp_mode": _GM["text"]}  # fmt: skip
            rec.write(row)
            log(**row)


def is_pick_place_grid(pcfg, task: str) -> bool:
    """A basket task without a replay case (M0b ``t_sort_probe``): API-2 ``pick_side_table`` then ``place`` per cell.

    Example:
        >>> c = load_pick_config(); is_pick_place_grid(c, "t_sort_probe"), is_pick_place_grid(c, "t083"), is_pick_place_grid(c, "t061")
        (True, False, False)
    """
    tc = pcfg.tasks[task]
    return tc.scene == "ball_basket" and tc.case_id is None


def grid_cfg(pcfg, task: str):
    """Pick config used to lay out a task. For a pick -> place grid every object is some cell's target, so every PAIR of
    objects keeps ``scenes.target_clear_m`` (the layout sampler enforces it only around the cell's own target): the surface
    gap ``min_gap_m`` is raised to ``target_clear_m`` minus the two largest footprint radii. Other tasks: unchanged.

    Example:
        >>> c = load_pick_config(); round(grid_cfg(c, "t_sort_probe").scenes.min_gap_m, 4), grid_cfg(c, "t061") is c
        (0.1452, True)
        >>> s = task_scene(grid_cfg(c, "t_sort_probe"), "t_sort_probe", layout=1); xy = [np.array(o.pos[:2]) for o in s.objects[1:4]]
        >>> min(np.linalg.norm(p - q) for i, p in enumerate(xy) for q in xy[i + 1:]) >= c.scenes.target_clear_m
        True
    """
    if not is_pick_place_grid(pcfg, task):
        return pcfg
    from agentic_humanoids.sim.scenes.base import primitive_extents

    sc = pcfg.scenes
    radii = sorted((float(np.linalg.norm(primitive_extents(sc.objects[o]["shape"], sc.objects[o]["size"])[:2]) / 2)
                    for o in pcfg.tasks[task].objects), reverse=True)  # fmt: skip
    gap = max(sc.min_gap_m, sc.target_clear_m - sum(radii[:2]) + 1e-4)
    return pcfg.model_copy(update={"scenes": sc.model_copy(update={"min_gap_m": gap})})


def pick_place_summary(rows: list[dict]) -> dict:
    """PickDetector / BasketDetector counts over all cells (x/n), place given a successful pick, pick failure modes,
    ``release_from_centre_mm`` and per-hand counts of a pick -> place grid.

    ``final_rest_in_container`` counts the cells whose held object ends (last telemetry step of ``place``) inside the
    container's inner walls in xy (``place.final_obj_in_aabb``), whatever the strict BasketDetector said: the detector
    also fails a cube released outside its shrunk box that then lands inside. ``place_detector`` (= ``basket_detector``,
    the older key) counts each row's ``place_success``: the container rest detector with ``place.mode: closed_loop``, the
    strict BasketDetector with ``open_loop``; ``basket_detector_087_alongside`` always counts the strict BasketDetector.

    Example:
        >>> rows = [{"pick_success": True, "place_success": True, "side": "right", "release_from_centre_mm": 12.0, "wall_s": 100.0,
        ...          "pick": {"failure_mode": None}, "place": {"failure_mode": None, "final_obj_in_aabb": True}},
        ...         {"pick_success": False, "place_success": False, "side": "left", "release_from_centre_mm": None, "wall_s": 80.0,
        ...          "pick": {"failure_mode": "grasp_window"}, "place": {"failure_mode": "not_holding"}}]
        >>> s = pick_place_summary(rows); s["pick_detector"], s["basket_detector"], s["place_given_pick"], s["pick_failure_modes"]
        ('1/2', '1/2', '1/1', {'grasp_window': 1})
        >>> s["by_side"]["left"], s["release_from_centre_mm"]["median"], s["wall_s_per_episode"]["median"]
        ({'n': 1, 'pick': 0, 'place': 0}, 12.0, 90.0)
        >>> s["final_rest_in_container"], s["final_rest_in_container_given_pick"], s["place_detector"]
        ('1/2', '1/1', '1/2')
    """
    n = len(rows)
    kp = sum(1 for r in rows if r.get("pick_success"))
    kb = sum(1 for r in rows if r.get("place_success"))
    kpb = sum(1 for r in rows if r.get("pick_success") and r.get("place_success"))
    kf = sum(1 for r in rows if (r.get("place") or {}).get("final_obj_in_aabb"))
    ko = sum(1 for r in rows if (r.get("place") or {}).get("basket_detector_success"))
    kpf = sum(1 for r in rows if r.get("pick_success") and (r.get("place") or {}).get("final_obj_in_aabb"))
    pmodes: dict[str, int] = {}
    lmodes: dict[str, int] = {}
    sides: dict[str, dict] = {}
    for r in rows:
        if not r.get("pick_success"):
            m = (r.get("pick") or {}).get("failure_mode") or r.get("failure_mode") or "unknown"
            pmodes[m] = pmodes.get(m, 0) + 1
        elif not r.get("place_success"):
            m = (r.get("place") or {}).get("failure_mode") or "unknown"
            lmodes[m] = lmodes.get(m, 0) + 1
        s = sides.setdefault(str(r.get("side")), {"n": 0, "pick": 0, "place": 0})
        s["n"] += 1
        s["pick"] += int(bool(r.get("pick_success")))
        s["place"] += int(bool(r.get("place_success")))
    rel = [float(r["release_from_centre_mm"]) for r in rows if r.get("release_from_centre_mm") is not None]
    walls = [float(r["wall_s"]) for r in rows if r.get("wall_s") is not None]

    def stats(v: list[float]) -> dict | None:
        return None if not v else {"n": len(v), "median": round(float(np.median(v)), 1), "min": round(min(v), 1), "max": round(max(v), 1)}

    return {"pick_detector": f"{kp}/{n}", "pick_wilson95": [round(x, 3) for x in wilson_ci(kp, n)], "basket_detector": f"{kb}/{n}",
            "basket_wilson95": [round(x, 3) for x in wilson_ci(kb, n)], "place_given_pick": f"{kpb}/{kp}",
            "final_rest_in_container": f"{kf}/{n}", "final_rest_in_container_given_pick": f"{kpf}/{kp}",
            "place_detector": f"{kb}/{n}", "basket_detector_087_alongside": f"{ko}/{n}",
            "release_err_xy_mm": stats([float(r["place"]["release_err_xy_mm"]) for r in rows if (r.get("place") or {}).get("release_err_xy_mm") is not None]),
            "release_clearance_above_rim_m": stats([float(r["place"]["release_clearance_above_rim_m"]) for r in rows
                                                    if (r.get("place") or {}).get("release_clearance_above_rim_m") is not None]),
            "snap_mm": stats([float(r["pick"]["snap_mm"]) for r in rows if (r.get("pick") or {}).get("snap_mm") is not None]),
            "snap_deg": stats([float(r["pick"]["snap_deg"]) for r in rows if (r.get("pick") or {}).get("snap_deg") is not None]),
            "attach_dist_mm": stats([float(r["pick"]["attach_dist_mm"]) for r in rows if (r.get("pick") or {}).get("attach_dist_mm") is not None]),
            "attach_centre_mm": stats([float(r["pick"]["attach_centre_mm"]) for r in rows if (r.get("pick") or {}).get("attach_centre_mm") is not None]),
            "pick_failure_modes": pmodes, "place_failure_modes_after_pick": lmodes, "by_side": sides,
            "release_from_centre_mm": stats(rel), "wall_s_per_episode": stats(walls)}  # fmt: skip


def container_hand(spec, spawn_xy_yaw, target: str | None = None, cross_body_max_m: float | None = None) -> str:
    """The hand on the container's side, seen from the spawn pose (M0a: place with the hand on the bucket's side). With
    ``target`` and ``cross_body_max_m``: the target's side instead when it lies further than that across the body.

    Example:
        >>> spec = task_scene(load_pick_config(), "t_sort_probe", layout=1)
        >>> container_hand(spec, (-0.5, 0.0, 0.0)), container_hand(spec, (-0.5, 0.0, 0.0), "cube_green", 0.05)
        ('right', 'left')
    """
    yaw = float(spawn_xy_yaw[2])

    def y_rb(xy) -> float:
        d = np.asarray(xy[:2], dtype=float) - np.asarray(spawn_xy_yaw[:2], dtype=float)
        return float(-np.sin(yaw) * d[0] + np.cos(yaw) * d[1])

    hand = "right" if y_rb(spec.get("basket").pos) <= 0 else "left"
    if target is not None and cross_body_max_m is not None:
        yo = y_rb(spec.get(target).pos)
        if (yo > cross_body_max_m and hand == "right") or (yo < -cross_body_max_m and hand == "left"):
            return "left" if yo > 0 else "right"
    return hand


def run_pick_place(a, pcfg, task: str, rt, out: Path, rec: Recorder) -> None:
    """M0b pick -> place grid: per cell reset the layout, API-2 ``pick_side_table`` on the cell's target (with the hand on
    the container's side when ``tasks.<task>.pick_hand: container``), then API-2 ``place`` into the scene's basket
    (attempted even after a failed pick: it reports ``not_holding``). One row per cell with the pick and place rows nested;
    ``success`` = the place's success (``place.mode: closed_loop``: the container rest detector)."""
    tc = pcfg.tasks[task]
    lcfg = grid_cfg(pcfg, task)
    for cell in cells(pcfg, task, a.limit, a.layouts):
        if cell["run_id"] in rec.done:
            continue
        spec = task_scene(lcfg, task, layout=cell["layout"])
        oid = target_of(pcfg, task, cell["layout"])[0]
        t0 = time.time()
        with rec.run(cell):
            rt.sim.set_layout(spec)
            rt.sim.reset(cell["seed"], spawn_for_seed(pcfg, task_spawn_xy_yaw(pcfg, task), cell["seed"]))
            recording = video_start(rt.sim, out / cell["run_id"] / "video", run=cell["run_id"]) is not None
            rt.sim.hold(pcfg.execution.object_settle_s, name="object_settle")
            o = rt.sim.objects()[oid]
            spawn = spawn_for_seed(pcfg, task_spawn_xy_yaw(pcfg, task), cell["seed"])
            opts = {"hand": container_hand(spec, spawn, oid, tc.cross_body_max_m)} if tc.pick_hand == "container" else {}
            req = SkillRequest(skill_id="pick_side_table", object_id=oid, target={"position": list(o["pos"]), "frame": "world"},
                               seed=cell["seed"], request_id=f"{cell['run_id']}_pick", options=opts)  # fmt: skip
            pick = execute_pick_skill(req, rt, run_dir=out / cell["run_id"] / "pick")
            t_pick = time.time() - t0
            basket = spec.get("basket")
            preq = SkillRequest(skill_id="place", object_id="basket", target={"position": list(basket.pos), "frame": "world"},
                                seed=cell["seed"], request_id=f"{cell['run_id']}_place")  # fmt: skip
            place = execute_pick_skill(preq, rt, run_dir=out / cell["run_id"] / "place")
            if recording:  # video only: show where the cube comes to rest (no detector reads these steps)
                rt.sim.hold(pcfg.execution.object_settle_s, name="after_place")
            vid = video_stop(rt.sim, run_id=cell["run_id"], pick_success=bool(pick.metrics.get("success")),
                             place_success=bool(place.metrics.get("success")))
        pr, plr = row_of(cell, pick), row_of(cell, place)
        ok_pick, ok_place = bool(pick.metrics.get("success")), bool(place.metrics.get("success"))
        mode = None if ok_place else (f"pick:{pr['failure_mode']}" if not ok_pick else f"place:{plr['failure_mode']}")
        row = {"run_id": cell["run_id"], "layout": cell["layout"], "seed": cell["seed"], "target": oid, "side": pr.get("side"),
               "object_xy": [round(o["pos"][0], 3), round(o["pos"][1], 3)], "status": place.status.value if ok_pick else pick.status.value,
               "success": ok_place, "pick_success": ok_pick, "place_success": ok_place, "failure_mode": mode,
               "release_from_centre_mm": place.metrics.get("release_from_centre_mm"), "place_release_mode": plr.get("place_release_mode"),
               "basket_detector_success": place.metrics.get("basket_detector_success"),
               "grasp_mode": _GM["text"], "wall_s": round(time.time() - t0, 1), "pick_wall_s": round(t_pick, 1), "video": vid,
               "pick": pr, "place": plr}  # fmt: skip
        rec.write(row)
        log(**{k: v for k, v in row.items() if k not in ("pick", "place")})


def run_api3(a, pcfg, task: str, rt, cam, out: Path, rec: Recorder) -> dict:
    from agentic_humanoids.orchestrator.execute_instruction import execute_instruction
    from agentic_humanoids.orchestrator.pick.instruction import GTPickPerceiver, LiveTabletopPerceiver, make_pick_instruction_runtime

    tc = pcfg.tasks[task]
    place = tc.scene == "ball_basket"
    extra: dict = {}
    po = out / "plan_only.json"
    if place and tc.plan_only_case and not a.limit and po.is_file() and rec.done:  # resumed: keep the recorded stage 1
        extra["plan_only"] = json.loads(po.read_text())
    elif place and tc.plan_only_case and not a.limit:  # 083 stage 1: the plan-only fixture (ball on a table, place planned)
        from agentic_humanoids.agent import GoldenSet

        gs = GoldenSet.load()
        c = gs.get(tc.plan_only_case)
        rt0 = make_pick_instruction_runtime(rt, GTPickPerceiver(rt.sim), place_executable=False, runs_dir=out / "plan_only")
        r0 = execute_instruction(c.instruction, gs.scene(c), rt0, {"case_id": c.case_id}, run_dir=out / "plan_only")
        extra["plan_only"] = {"case_id": c.case_id, "instruction": c.instruction, "status": r0.status.value,
                              "plan": [f"{d.skill_id}({d.object_id})" for d in r0.decisions], "plan_only": r0.provenance.extra.get("plan_only"),
                              "steps_executed": len(r0.step_results)}  # fmt: skip
        po.write_text(json.dumps(extra["plan_only"], default=str))
        log(event="plan_only", **extra["plan_only"])
    for cell in cells(pcfg, task, a.limit):
        if cell["run_id"] in rec.done:
            continue
        spec = task_scene(pcfg, task, layout=cell["layout"])
        oid = target_of(pcfg, task, cell["layout"])[0]
        t0 = time.time()
        with rec.run(cell):
            rt.sim.set_layout(spec)
            rt.sim.reset(cell["seed"], spawn_for_seed(pcfg, task_spawn_xy_yaw(pcfg, task), cell["seed"]))
            video_start(rt.sim, out / cell["run_id"] / "video", run=cell["run_id"])
            rt.sim.hold(pcfg.execution.object_settle_s, name="object_settle")
            perceiver = LiveTabletopPerceiver(rt.sim, cam) if cam is not None else GTPickPerceiver(rt.sim)
            irt = make_pick_instruction_runtime(rt, perceiver, place_executable=place, runs_dir=out / cell["run_id"])
            res = execute_instruction(tc.instruction, None, irt, {"case_id": tc.case_id}, run_dir=out / cell["run_id"], seed=cell["seed"])
            vid = video_stop(rt.sim, run_id=cell["run_id"], status=res.status.value)
        steps = res.step_results
        pick = next((s for s in steps if s.skill_id.startswith("pick")), None)
        plc = next((s for s in steps if s.skill_id == "place"), None)
        dec = [f"{d.skill_id}({d.object_id})" for d in res.decisions]
        row = {"run_id": cell["run_id"], "layout": cell["layout"], "seed": cell["seed"], "status": res.status.value, "decisions": dec,
               "correct_object": bool(res.decisions) and res.decisions[0].object_id == oid, "target": oid,
               "success": res.status.value == "SUCCEEDED", "pick_success": None if pick is None else bool(pick.metrics.get("success")),
               "place_success": None if plc is None else bool(plc.metrics.get("success")),
               "failure_mode": None if res.status.value == "SUCCEEDED" else _mode(res, steps),
               "errors": [e.code.value for e in res.errors], "perception_tier": res.provenance.extra.get("perception_tier"),
               "agent_source": res.provenance.extra.get("agent_source"), "grasp_mode": _GM["text"],
               "perceived_error_mm": perceiver.errors_mm().get(oid) if hasattr(perceiver, "errors_mm") else 0.0,
               "pick": None if pick is None else row_of(cell, pick), "place": None if plc is None else row_of(cell, plc),
               "timings": res.timings.model_dump(), "wall_s": round(time.time() - t0, 1), "video": vid}  # fmt: skip
        rec.write(row)
        log(**{k: v for k, v in row.items() if k not in ("pick", "place")})
    return extra


def _mode(res, steps) -> str:
    for s in steps:
        if s.status.value != "SUCCEEDED":
            fm = (s.provenance.extra or {}).get("failure_mode")
            return f"{s.skill_id}:{fm}" if fm else f"{s.skill_id}:{s.status.value}"
    return res.errors[-1].code.value if res.errors else res.status.value


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", required=True, help="a task of configs/orchestrator_pick.yaml (t061, t062, t062_stand26, t082, t083, t_sort_probe)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--layouts", type=int, nargs="*", default=None, help="only these layouts (split a grid over GPUs)")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--fake-walk-gain", type=float, default=0.8)
    ap.add_argument("--perception", default=None, help="082 backend (default: tasks.t082.perception_backend); gt = privileged")
    ap.add_argument("--set", nargs="*", default=[], help="pick config overrides a.b=v")
    ap.add_argument("--oset", nargs="*", default=[], help="orchestrator config overrides a.b=v")
    ap.add_argument("--hard-exit", action="store_true",
                    help="end with os._exit(0) after the summary and close(): with the Isaac RTX camera under bwrap (t082) "
                         "the process does not exit after close(), and run_job.sh writes EXIT_CODE only once it does")  # fmt: skip
    ap.add_argument("--run-timeout-s", type=float, default=0.0,
                    help="stall guard: a run without progress for this long gets a TIMEOUT row and the process exits with "
                         "code 75 (relaunch with --resume); 0 = off")  # fmt: skip
    ap.add_argument("--resume", action="store_true", help="keep <out>/rows.jsonl and skip the run ids already in it")
    ap.add_argument("--no-video", action="store_true", help="do not record <run>/video (configs/ui.yaml video.record)")
    ap.add_argument("--vset", nargs="*", default=[], help="configs/ui.yaml overrides, e.g. video.record.closeup=false")
    a = ap.parse_args()
    pcfg = load_pick_config(a.set)
    tc = pcfg.tasks[a.task]
    if a.task == "t082" and a.perception is None:
        a.perception = "gt" if a.fake else tc.perception_backend
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config_snapshot.json").write_text(json.dumps({"pick": pcfg.model_dump(mode="json"), "set": a.set, "oset": a.oset,
                                                          "vset": a.vset, "no_video": a.no_video, "task": a.task, "perception": a.perception, "fake": a.fake}, indent=1))  # fmt: skip
    first = cells(pcfg, a.task, a.limit, a.layouts)[0]
    spec0 = task_scene(grid_cfg(pcfg, a.task), a.task, layout=first.get("layout", 0), position=first.get("position"))
    t0 = time.time()
    rt, cam = make_runtime(a, pcfg, a.task, spec0)
    log(event="launched", s=round(time.time() - t0, 1), task=a.task, fake=a.fake, perception=a.perception)
    rec = Recorder(out, resume=a.resume, timeout_s=a.run_timeout_s)
    if rec.rows:
        log(event="resumed", recorded=len(rec.rows))
    extra: dict = {}
    try:
        if is_pick_place_grid(pcfg, a.task):  # M0b: API-2 pick -> place per cell
            run_pick_place(a, pcfg, a.task, rt, out, rec)
        elif tc.case_id is None:  # API-2 grids (061 / 062); tasks with a replay case go through API-3 (082 / 083)
            run_api2(a, pcfg, a.task, rt, out, rec)
        else:
            extra = run_api3(a, pcfg, a.task, rt, cam, out, rec)
    finally:
        rows = rec.rows  # rows.jsonl already holds every row (written as each run finished)
        summ = {"task": a.task, "grasp_mode": _GM["text"], "fake_sim": a.fake, "perception": a.perception,
                "agent_source": "replay (pre-built outputs)" if tc.case_id else None,
                "summary": summarize(rows), "wall_s_total": round(time.time() - t0, 1), **extra}  # fmt: skip
        if tc.case_id:
            summ["correct_object"] = sum(1 for r in rows if r.get("correct_object"))
            summ["pick_summary"] = summarize([{"success": r.get("pick_success"), "failure_mode": r.get("failure_mode"), "wall_s": r.get("wall_s")} for r in rows])
        elif is_pick_place_grid(pcfg, a.task):
            summ |= pick_place_summary(rows)
        (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
        log(event="done", **summ["summary"])
        if hasattr(rt.sim, "close") and not a.fake:
            rt.sim.close()
    if a.hard_exit:  # only after a normal finish: an exception above still propagates with a non-zero exit
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
