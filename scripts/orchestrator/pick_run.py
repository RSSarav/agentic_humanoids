#!/usr/bin/env python
"""Seeded pick / place runs through SONIC (061 tabletop side pick, 062 ground pick, 082 NL pick via API-3, 083 ball-to-basket).

One Isaac process per task (props fixed per process; layouts move them). Every run writes its run directory
(``<out>/<run_id>/``: result.json, plan.json, approach.json, motion_*.npz, telemetry.npz) and, when it finishes, one JSON
row in ``<out>/rows.jsonl``; ``<out>/summary.json`` has success with Wilson 95% CIs, failure modes and wall times.
Stall guard: ``--run-timeout-s 900`` ends the process with exit code 75 (after a TIMEOUT row, ``failure_mode: timeout``)
when one run makes no progress for 900 s; relaunch with ``--resume`` until the exit code is not 75.
**Grasp = attachment abstraction** (SONIC's G1 has fixed Dex3 fingers), stated in every row and summary.

Usage (GPU, sonic env; one GPU through scripts/remote/clifford/run_job.sh):
    scripts/remote/clifford/run_job.sh 2 logs/pick_t061.log .envs/sonic/bin/python scripts/orchestrator/pick_run.py --task t061 --out runs/orchestrator/pick/t061_v1
    scripts/remote/clifford/run_job.sh 2 logs/pick_t062.log .envs/sonic/bin/python scripts/orchestrator/pick_run.py --task t062 --out runs/orchestrator/pick/t062_v1 --run-timeout-s 900 --resume
    AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh 2 logs/pick_t082.log .envs/sonic/bin/python scripts/orchestrator/pick_run.py --task t082 --out runs/orchestrator/pick/t082_v1 --hard-exit
    scripts/remote/clifford/run_job.sh 2 logs/pick_t083.log .envs/sonic/bin/python scripts/orchestrator/pick_run.py --task t083 --out runs/orchestrator/pick/t083_v1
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
from agentic_humanoids.orchestrator.pick.execute import GRASP_MODE, PickRuntime, execute_pick_skill  # noqa: E402
from agentic_humanoids.orchestrator.pick.scenes import spawn_for_seed, target_of, task_scene  # noqa: E402
from agentic_humanoids.schemas import SkillRequest  # noqa: E402

ROW_METRICS = ("success", "executed", "fell", "attached", "dropped", "max_lift_m", "hold_time_s", "palm_obj_min_mm", "palm_err_at_contact_mm",
               "tracking_err_mm", "drift_mm", "obj_moved_before_attach_mm", "obj_tilt_before_attach_deg", "servo_updates",
               "plan_table_penetration_mm", "plan_object_contact_frames", "attach_step", "released", "place_xy_err_mm", "final_obj_in_aabb",
               "palm_grasp_mm_at_window_open", "palm_grasp_mm_at_grasp", "drift_mm_at_grasp", "servo_extra_dwell_s",
               "release_from_centre_mm", "release_height_above_rim_m")  # fmt: skip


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
               "executed": False, "grasp_mode": GRASP_MODE, "wall_s": round(elapsed_s, 1)}  # fmt: skip
        log(**row)
        self.write(row)

    @contextmanager
    def run(self, cell: dict) -> Iterator[None]:
        """Guard one run (no-op guard when the timeout is 0)."""
        self._cell = cell
        with self.watchdog.guard(cell["run_id"]):
            yield


def cells(pcfg, task: str, limit: int | None) -> list[dict]:
    tc = pcfg.tasks[task]
    out = []
    if tc.scene == "ground":
        for i, pos in enumerate(tc.positions):
            for s in tc.seeds:
                out.append({"run_id": f"{task}_P{i}_s{s}", "position": pos, "seed": s, "layout": i})
    else:
        for L in tc.layouts:
            for s in tc.seeds:
                out.append({"run_id": f"{task}_L{L}_s{s}", "layout": L, "seed": s})
    return out[:limit] if limit else out


def make_runtime(a, pcfg, task: str, spec0):
    from agentic_humanoids.orchestrator.config import load_orchestrator_config

    ocfg = load_orchestrator_config(a.oset)
    walk = pcfg.tasks[task].scene != "ground"
    cam = None
    if a.fake:
        from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime

        sim = KinematicPickRuntime(pcfg, spec0, walk_gain=a.fake_walk_gain)
    else:
        from agentic_humanoids.orchestrator.pick.runtime import IsaacPickRuntime

        if a.perception not in (None, "gt"):
            from agentic_humanoids.orchestrator.pick.instruction import pick_perception_config

            cam = pick_perception_config(spec0, a.perception)
        if os.environ.get("AH_ISOLATE") == "bwrap" or "CUDA_VISIBLE_DEVICES" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # bwrap namespace: the one visible GPU is ordinal 0
        sim = IsaacPickRuntime(ocfg, pcfg, spec0, tracker_overrides={"gpu": 0}, camera=cam)
    return PickRuntime.from_config(sim, pcfg=pcfg, ocfg=ocfg, walk=walk), cam


def row_of(cell: dict, res, extra: dict | None = None) -> dict:
    ex = res.provenance.extra or {}
    r = {"run_id": cell["run_id"], "layout": cell.get("layout"), "seed": cell["seed"], "skill_id": res.skill_id, "status": res.status.value,
         "failure_mode": ex.get("failure_mode"), "error": None if res.error is None else res.error.code.value,
         "error_reason": None if res.error is None else (res.error.detail or {}).get("reason"), "object_id": ex.get("object_id"),
         "side": (ex.get("grasp_plan") or {}).get("side"), "api1": {k: (ex.get("api1") or {}).get(k) for k in ("source", "profile", "bank_distance_m", "clip_start_offset_m")},
         "approach_walks": ex.get("approach_walks"), "approach_in_reach": ex.get("approach_in_reach"), "target_error_mm": ex.get("target_error_mm"),
         "transit": ((ex.get("pick_block") or {}).get("transit") or {}).get("variant"), "grasp_mode": GRASP_MODE,
         "approach_backward_steps": ex.get("approach_backward_steps"), "servo_mode": ex.get("servo_mode"), "grasp_moment": ex.get("grasp_moment"),
         "place_release_mode": ex.get("place_release_mode"), "plan_s": (ex.get("timings_extra_s") or {}).get("plan_s"),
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
            rt.sim.reset(cell["seed"], spawn_for_seed(pcfg, tc.spawn_xy_yaw, cell["seed"]))
            rt.sim.hold(pcfg.execution.object_settle_s, name="object_settle")
            o = rt.sim.objects()[oid]
            req = SkillRequest(skill_id=sid, object_id=oid, target={"position": list(o["pos"]), "frame": "world"}, seed=cell["seed"],
                               request_id=cell["run_id"])  # fmt: skip
            res = execute_pick_skill(req, rt, run_dir=out / cell["run_id"])
        row = row_of(cell, res, {"wall_s": round(time.time() - t0, 1), "object_xy": [round(o["pos"][0], 3), round(o["pos"][1], 3)]})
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
                   "grasp_point_rb": p, "success": False, "executed": False, "grasp_mode": GRASP_MODE}  # fmt: skip
            rec.write(row)
            log(**row)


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
            rt.sim.reset(cell["seed"], spawn_for_seed(pcfg, tc.spawn_xy_yaw, cell["seed"]))
            rt.sim.hold(pcfg.execution.object_settle_s, name="object_settle")
            perceiver = LiveTabletopPerceiver(rt.sim, cam) if cam is not None else GTPickPerceiver(rt.sim)
            irt = make_pick_instruction_runtime(rt, perceiver, place_executable=place, runs_dir=out / cell["run_id"])
            res = execute_instruction(tc.instruction, None, irt, {"case_id": tc.case_id}, run_dir=out / cell["run_id"], seed=cell["seed"])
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
               "agent_source": res.provenance.extra.get("agent_source"), "grasp_mode": GRASP_MODE,
               "perceived_error_mm": perceiver.errors_mm().get(oid) if hasattr(perceiver, "errors_mm") else 0.0,
               "pick": None if pick is None else row_of(cell, pick), "place": None if plc is None else row_of(cell, plc),
               "timings": res.timings.model_dump(), "wall_s": round(time.time() - t0, 1)}  # fmt: skip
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
    ap.add_argument("--task", required=True, help="a task of configs/orchestrator_pick.yaml (t061, t062, t062_stand26, t082, t083)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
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
    a = ap.parse_args()
    pcfg = load_pick_config(a.set)
    tc = pcfg.tasks[a.task]
    if a.task == "t082" and a.perception is None:
        a.perception = "gt" if a.fake else tc.perception_backend
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config_snapshot.json").write_text(json.dumps({"pick": pcfg.model_dump(mode="json"), "set": a.set, "oset": a.oset,
                                                          "task": a.task, "perception": a.perception, "fake": a.fake}, indent=1))  # fmt: skip
    first = cells(pcfg, a.task, a.limit)[0]
    spec0 = task_scene(pcfg, a.task, layout=first.get("layout", 0), position=first.get("position"))
    t0 = time.time()
    rt, cam = make_runtime(a, pcfg, a.task, spec0)
    log(event="launched", s=round(time.time() - t0, 1), task=a.task, fake=a.fake, perception=a.perception)
    rec = Recorder(out, resume=a.resume, timeout_s=a.run_timeout_s)
    if rec.rows:
        log(event="resumed", recorded=len(rec.rows))
    extra: dict = {}
    try:
        if tc.case_id is None:  # API-2 grids (061 / 062); tasks with a replay case go through API-3 (082 / 083)
            run_api2(a, pcfg, a.task, rt, out, rec)
        else:
            extra = run_api3(a, pcfg, a.task, rt, cam, out, rec)
    finally:
        rows = rec.rows  # rows.jsonl already holds every row (written as each run finished)
        summ = {"task": a.task, "grasp_mode": GRASP_MODE, "fake_sim": a.fake, "perception": a.perception,
                "agent_source": "replay (pre-built outputs)" if tc.case_id else None,
                "summary": summarize(rows), "wall_s_total": round(time.time() - t0, 1), **extra}  # fmt: skip
        if tc.case_id:
            summ["correct_object"] = sum(1 for r in rows if r.get("correct_object"))
            summ["pick_summary"] = summarize([{"success": r.get("pick_success"), "failure_mode": r.get("failure_mode"), "wall_s": r.get("wall_s")} for r in rows])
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
