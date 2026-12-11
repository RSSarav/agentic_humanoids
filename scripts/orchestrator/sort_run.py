#!/usr/bin/env python
"""Scripted colour sort (plan M5, no LLM): 3 cubes -> the bucket of their colour, through API-2 per cube
(``pick_side_table`` with the hand on the bucket's side -> ``place`` -> ``return_to_ready``), perception = simulator
ground truth (privileged, stated in every row). Scene: ``tasks.t200_sort`` of ``configs/orchestrator_pick.yaml``
(:func:`agentic_humanoids.orchestrator.pick.scenes.sort_scene`: buckets on stands at the M0a layouts of
``configs/sim/scenes/sort_bins.yaml``).

One Isaac process for the listed layouts (props fixed per process; layouts move them). Every episode writes
``<out>/<run_id>/`` (one sub-directory per skill) and one JSON row in ``<out>/rows.jsonl``; ``<out>/summary.json`` has
the full-sort success with its Wilson 95% CI, the mean cubes correct, the per-skill success, the failure histogram,
stance shifts, pelvis drift and wall times. **Grasp mode** is disclosed in every row: attachment abstraction by default;
``--set grasp.mode=physics`` = articulated Dex3 fingers, friction-only hold (``sim/README.md`` section 4b).
**Video**: as ``pick_run.py`` (``configs/ui.yaml`` preset ``sort``: world + overhead close-up + composite, RTX needs
``AH_ISOLATE=bwrap`` on clifford); ``--no-video`` turns it off. Stall guard and ``--resume`` as ``pick_run.py``.

Usage:
    AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh 0 logs/sort_L0.log env PYTHONPATH=src .envs/sonic/bin/python scripts/orchestrator/sort_run.py --out runs/orchestrator/sort/v1 --layouts 0 --hard-exit --run-timeout-s 900 --resume
    scripts/remote/clifford/run_job.sh 0 logs/sort_L0.log env PYTHONPATH=src .envs/sonic/bin/python scripts/orchestrator/sort_run.py --out runs/orchestrator/sort/v1_novideo --layouts 0 --no-video
    .envs/sonic/bin/python scripts/orchestrator/summarize_sort.py runs/orchestrator/sort/v1     # merge per-layout processes
Agent-driven sort (plan M6; Claude chooses every skill call, ``sort.agent`` in ``configs/orchestrator_pick.yaml``):
    AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh 0 logs/sort_agent_L0.log env PYTHONPATH=src .envs/sonic/bin/python scripts/orchestrator/sort_run.py --agent claude_cli --out runs/orchestrator/sort/agent_v1 --layouts 0 --hard-exit --run-timeout-s 900 --resume
Camera perception loop (wave6): an agent sort in Isaac perceives with ``sort.perception.backend`` (hsv_ransac) unless
``--perception`` says otherwise, writes a trace per perceive and a camera completion check after every place / per
``verify_placed`` / at episode end under ``<out>/<run_id>/perception/`` (with ``--events`` also the UI events to ``<out>/<run_id>/events.jsonl``):
    AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh 5 logs/w6_sort_L0.log env PYTHONPATH=src .envs/sonic/bin/python scripts/orchestrator/sort_run.py --agent claude_cli --vset video.record.with_perception=true --events --out runs/orchestrator/sort/w6_cam --layouts 0 --limit 1 --hard-exit --run-timeout-s 900 --resume
``--instruction "<text>"`` gives the agent another task text (default ``sort.agent.instruction``).
Camera grounding (P1; agent sort only): ``--perception oracle|learned|hybrid|hsv_ransac`` puts the sort's live camera on
the robot (``sort.perception.set``: the G1 head D435 preset) and the agent's ``perceive`` / skill targets come from it
(:class:`~agentic_humanoids.orchestrator.pick.instruction.SortCameraPerceiver`; buckets from the layout: out of view);
``locate`` / ``inspect`` are offered (``sort.agent.loop_set``), ``inspect`` through the claude CLI (``--no-vlm``: off).
Video with a perception camera needs ``--vset video.record.with_perception=true``:
    AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh 5 logs/p1_sort_hsv_L0.log env PYTHONPATH=src .envs/sonic/bin/python scripts/orchestrator/sort_run.py --agent claude_cli --perception hsv_ransac --vset video.record.with_perception=true --out runs/orchestrator/sort/p1_hsv --layouts 0 --limit 1 --hard-exit --run-timeout-s 900 --resume
Live DreamControl in the sort (wave6): the pick reach is generated now by the API-1 service instead of read from the pick
bank, and Claude's pick tool gains ``motion_prompt`` (its text for DreamControl; ``sort.agent.motion_prompt: auto``).
Start the service on an idle GPU first, then point the pick at it (``--events`` writes ``<out>/<run_id>/events.jsonl``):
    services/motiongen_server/start_server.sh 4 8790
    AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh 5 logs/sort_live_L0.log env PYTHONPATH=src .envs/sonic/bin/python scripts/orchestrator/sort_run.py --agent claude_cli --layouts 0 --limit 1 --events --no-video --out runs/orchestrator/sort/live_v1 --set motion_source.mode=live motion_source.transport=http motion_source.url=http://127.0.0.1:8790 --hard-exit --run-timeout-s 3600
``--set motion_source.fallback=bank_only`` adds the explicit bank fallback (recorded per pick; default none).
CPU dry run (kinematic fake, no physics):  .envs/sonic/bin/python scripts/orchestrator/sort_run.py --fake --out runs/orchestrator/sort/fake
Pre-pick posture / standoff (wave4 posture fix; defaults in configs/orchestrator_pick.yaml): the default spawns at the sort
stance (``sort.standoff_back_m`` 0); ``--set sort.standoff_back_m=0.03`` spawns 3 cm behind it;
``--set execution.settle_pose=standing`` = before the fix.

Example output line (one per episode):
    {"run_id": "t200_sort_L0_s0", "success": true, "n_correct": 3, "failure": null, "wall_s": 412.3, ...}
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
sys.path.insert(0, str(REPO / "scripts" / "orchestrator"))

from pick_run import Recorder, cells, log, make_runtime, video_start, video_stop  # noqa: E402

from agentic_humanoids.orchestrator.metrics import wilson_ci  # noqa: E402
from agentic_humanoids.orchestrator.pick.config import load_pick_config  # noqa: E402
from agentic_humanoids.orchestrator.pick.execute import grasp_mode_text  # noqa: E402
from agentic_humanoids.orchestrator.pick.scenes import spawn_for_seed, task_scene, task_spawn_xy_yaw  # noqa: E402
from agentic_humanoids.orchestrator.pick.sort import AGENT_SORT_SKILLS, PERCEPTION, SORT_SKILLS, run_agent_sort, run_scripted_sort  # noqa: E402

TASK = "t200_sort"


def sort_summary(rows: list[dict]) -> dict:
    """Summary of sort rows: full-sort success (Wilson 95%), mean cubes correct, per-skill success, failure histogram,
    stance shifts (pick approach walks), pelvis drift and wall time.

    Example:
        >>> rows = [{"success": True, "n_correct": 3, "n_objects": 3, "failure": None, "wall_s": 100.0, "skills": {"place": {"n": 3, "succeeded": 3}},
        ...          "steps": [], "stance": {"end_from_start_mm": 50.0}, "sort": {"counts": {"correct": 3}}},
        ...         {"success": False, "n_correct": 2, "n_objects": 3, "failure": "place:rim_resting", "wall_s": 120.0, "skills": {"place": {"n": 3, "succeeded": 2}},
        ...          "steps": [], "stance": {"end_from_start_mm": 70.0}, "sort": {"counts": {"correct": 2, "on_rim": 1}}}]
        >>> s = sort_summary(rows); s["full_sort"]["succeeded"], s["mean_cubes_correct"], s["per_skill"]["place"]["rate"], s["failure_histogram"]
        (1, 2.5, 0.833, {'place:rim_resting': 1})
    """
    n = len(rows)
    k = sum(1 for r in rows if r.get("success"))
    nc = [r.get("n_correct", 0) for r in rows]
    per_skill: dict[str, dict] = {}
    for r in rows:
        for sk, d in (r.get("skills") or {}).items():
            a = per_skill.setdefault(sk, {"n": 0, "succeeded": 0})
            a["n"] += d["n"]
            a["succeeded"] += d["succeeded"]
    for a in per_skill.values():
        a["rate"] = round(a["succeeded"] / max(a["n"], 1), 3)
        a["wilson95"] = [round(x, 3) for x in wilson_ci(a["succeeded"], a["n"])]
    hist: dict[str, int] = {}
    status: dict[str, int] = {}
    for r in rows:
        if not r.get("success"):
            f = r.get("failure") or "unknown"
            hist[f] = hist.get(f, 0) + 1
        for st, c in ((r.get("sort") or {}).get("counts") or {}).items():
            status[st] = status.get(st, 0) + c
    walks = [s.get("approach_walks") for r in rows for s in r.get("steps", []) if s.get("skill") == "pick_side_table"]
    walks = [w for w in walks if w is not None]
    drift = [r["stance"]["end_from_start_mm"] for r in rows if (r.get("stance") or {}).get("end_from_start_mm") is not None]
    walls = [r["wall_s"] for r in rows if r.get("wall_s") is not None]

    def stats(v):
        return None if not v else {"mean": round(float(np.mean(v)), 1), "median": round(float(np.median(v)), 1), "max": round(float(np.max(v)), 1)}

    return {"n_episodes": n, "full_sort": {"succeeded": k, "rate": round(k / max(n, 1), 3), "wilson95": [round(x, 3) for x in wilson_ci(k, n)]},
            "mean_cubes_correct": None if not n else round(float(np.mean(nc)), 3), "cubes_correct_hist": {str(i): nc.count(i) for i in range(4)},
            "per_skill": per_skill, "failure_histogram": hist, "cube_status_counts": status,
            "stance_shifts": {"picks": len(walks), "picks_with_walk": sum(1 for w in walks if w > 0), "walks_total": int(sum(walks))},
            "pelvis_drift_end_mm": stats(drift), "fell": sum(1 for r in rows if r.get("fell")), "wall_s": stats(walls)}  # fmt: skip


def agent_call_hook(sim, rec, run_id: str, provider: str):
    """SkillToolEnv ``on_call`` hook of an agent episode: log every call, mark watchdog progress after it, and show the
    agent's decision on the video banner (``agent`` label).

    Example:
        >>> class R:
        ...     class watchdog:
        ...         beat = staticmethod(lambda: None)
        >>> h = agent_call_hook(object(), R(), "t200_sort_L0_s0", "claude_cli")
        >>> h("start", {"k": 0, "skill_id": "place", "object_id": "bucket_red", "arguments": {"release_point": "center"}})
        {"event": "agent_call_start", "run": "t200_sort_L0_s0", "k": 0, "skill_id": "place", "object_id": "bucket_red", "arguments": {"release_point": "center"}}
    """
    set_label = getattr(sim, "set_video_label", None)

    def hook(phase: str, info: dict) -> None:
        args = ", ".join([info["object_id"]] * bool(info.get("object_id")) + [f"{k}={v}" for k, v in (info.get("arguments") or {}).items()])
        call = f"{provider} -> {info['skill_id']}({args})"
        if phase == "end":
            rec.watchdog.beat()
            call += " OK" if info.get("ok") else f" {info.get('status')}"
        if set_label is not None:
            set_label("agent", call)
        log(event=f"agent_call_{phase}", run=run_id, **{k: v for k, v in info.items() if k != "message"})

    return hook


def episode_events(rt, run_dir: Path, run_id: str):
    """Attach a UI event emitter writing ``<run_dir>/events.jsonl`` to the runtime for one agent episode (the run video,
    if any, is stopped by this script, not by ``task_complete``); returns it.

    Example:
        >>> import tempfile
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> from agentic_humanoids.orchestrator.pick.execute import PickRuntime
        >>> from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
        >>> from agentic_humanoids.orchestrator.pick.scenes import task_scene
        >>> pcfg = load_pick_config(); rt = PickRuntime.from_config(KinematicPickRuntime(pcfg, task_scene(pcfg, "t_sort_probe")), pcfg=pcfg, walk=False)
        >>> d = Path(tempfile.mkdtemp()); em = episode_events(rt, d, "e0"); _ = em.emit("user_message", text="sort")
        >>> detach_events(rt, em); (d / "events.jsonl").exists(), rt.extra.get("events") is None
        (True, True)
    """
    from agentic_humanoids.common.events import EventEmitter
    from agentic_humanoids.orchestrator.events import attach_events

    return attach_events(rt, EventEmitter.for_run(run_dir, run_id), stop_video_on_complete=False)


def detach_events(rt, em) -> None:
    """Remove an episode's emitter from the runtime and close its file (the next episode gets its own).

    Example: see :func:`episode_events`.
    """
    from agentic_humanoids.orchestrator.pick.execute import pick_runtime_of

    for r in (rt, pick_runtime_of(rt)):
        if r is not None and isinstance(getattr(r, "extra", None), dict):
            r.extra.pop("events", None)
    sim = getattr(rt, "sim", None)
    if sim is not None and getattr(sim, "ui_events", None) is em:
        sim.ui_events = None
    try:
        em.sink.close()
    except Exception:  # noqa: BLE001 - closing the event file never fails the run
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--layouts", type=int, nargs="*", default=None, help="only these layouts (split the grid over GPUs)")
    ap.add_argument("--fake", action="store_true", help="CPU kinematic fake (no physics)")
    ap.add_argument("--fake-walk-gain", type=float, default=0.8)
    ap.add_argument("--fake-settle-lean-m", type=float, default=None, help="fake: pelvis move onto the pre-pick posture "
                    "(KinematicPickRuntime settle_lean_m; default: execution.fake_settle_lean_m of the pick config; 0 = none)")
    ap.add_argument("--set", nargs="*", default=[], help="pick config overrides a.b=v")
    ap.add_argument("--oset", nargs="*", default=[], help="orchestrator config overrides a.b=v")
    ap.add_argument("--hard-exit", action="store_true", help="os._exit(0) after the summary (RTX camera under bwrap)")
    ap.add_argument("--run-timeout-s", type=float, default=0.0, help="stall guard (exit 75; relaunch with --resume); 0 = off")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--vset", nargs="*", default=[], help="configs/ui.yaml overrides")
    ap.add_argument("--agent", default=None, help="agent provider (claude_cli | mock_loop | replay | package.module:factory): "
                    "the agent drives the sort through the tool loop (plan M6); default: the scripted no-LLM baseline")
    ap.add_argument("--agent-set", nargs="*", default=[], help="configs/agent/loop.yaml overrides on top of sort.agent.loop_set")
    ap.add_argument("--events", action="store_true", help="--agent: write the UI event stream of each episode to "
                    "<out>/<run_id>/events.jsonl (configs/ui.yaml events; tool calls, skill_start / skill_result, "
                    "generation_status with the motion source and the text DreamControl got)")  # fmt: skip
    ap.add_argument("--instruction", default=None, help="--agent: the task given to the agent (default: sort.agent.instruction "
                    "of configs/orchestrator_pick.yaml)")  # fmt: skip
    ap.add_argument("--perception", default=None, help="gt (privileged) | oracle | learned | hybrid | hsv_ransac (camera; agent sort "
                    "in Isaac only). Default: sort.perception.backend (hsv_ransac) for an agent sort in Isaac, else gt")
    ap.add_argument("--pset", nargs="*", default=[], help="perception config overrides after sort.perception.set")
    ap.add_argument("--no-vlm", action="store_true", help="camera sort without the inspect tool's VLM")
    a = ap.parse_args()
    pcfg = load_pick_config(a.set)
    if a.perception is None:  # wave6: the agent sort in Isaac perceives with the configured camera backend
        a.perception = pcfg.sort.perception.backend if (a.agent is not None and not a.fake) else "gt"
    if a.perception != "gt" and (a.agent is None or a.fake):
        raise SystemExit("--perception other than gt is wired into the agent sort in Isaac only (--agent, no --fake)")
    a.perception_set = [*pcfg.sort.perception.set, *a.pset]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config_snapshot.json").write_text(json.dumps({"pick": pcfg.model_dump(mode="json"), "set": a.set, "oset": a.oset, "vset": a.vset,
                                                          "no_video": a.no_video, "task": a.task, "fake": a.fake, "layouts": a.layouts,
                                                          "agent": a.agent, "agent_set": a.agent_set, "perception": a.perception,
                                                          "perception_set": a.perception_set, "instruction": a.instruction}, indent=1))  # fmt: skip
    prov = None
    if a.agent:
        from agentic_humanoids.agent.llm.registry import make_provider

        prov = make_provider(a.agent)
    todo = cells(pcfg, a.task, a.limit, a.layouts)
    t0 = time.time()
    spec0 = task_scene(pcfg, a.task, layout=todo[0]["layout"])
    spawned_sizes = {o.object_id: tuple(o.size) for o in spec0.objects}
    rt, cam = make_runtime(a, pcfg, a.task, spec0)
    vlm = None
    if cam is not None and not a.no_vlm:
        from agentic_humanoids.agent.llm.claude_cli import ClaudeCliProvider

        ic = cam.tools.inspect
        vlm = ClaudeCliProvider(command=ic.command, model=ic.model, timeout_s=ic.timeout_s).ask_image
    perception_label = PERCEPTION if cam is None else None
    log(event="launched", s=round(time.time() - t0, 1), task=a.task, fake=a.fake, perception=a.perception,
        camera=None if cam is None else cam.camera.model_dump())  # fmt: skip
    rec = Recorder(out, resume=a.resume, timeout_s=a.run_timeout_s)
    try:
        for cell in todo:
            if cell["run_id"] in rec.done:
                continue
            spec = task_scene(pcfg, a.task, layout=cell["layout"])
            spawn = spawn_for_seed(pcfg, task_spawn_xy_yaw(pcfg, a.task), cell["seed"])  # sort.stance_xy_yaw - sort.standoff_back_m
            sizes = {o.object_id: tuple(o.size) for o in spec.objects}
            if sizes != spawned_sizes:  # set_layout writes poses only: a stand of another height cannot be resized
                raise SystemExit(f"layout {cell['layout']} has prop sizes (stand heights) different from the spawned layout "
                                 f"{todo[0]['layout']}: run it in its own process (--layouts {cell['layout']})")
            with rec.run(cell):
                rt.sim.set_layout(spec)
                rt.sim.reset(cell["seed"], spawn)
                recording = video_start(rt.sim, out / cell["run_id"] / "video", run=cell["run_id"]) is not None
                rt.sim.hold(pcfg.execution.object_settle_s, name="object_settle")
                if prov is None:
                    ep = run_scripted_sort(rt, seed=cell["seed"], spawn_xy_yaw=spawn, run_dir=out / cell["run_id"], reset=False,
                                           on_step=lambda s: (rec.watchdog.beat(), log(event="skill", run=cell["run_id"], skill=s["skill"],
                                                              obj=s["object_id"], status=s["status"], success=s["success"],
                                                              failure_mode=s.get("failure_mode"))))  # fmt: skip
                else:
                    perceiver = None
                    if cam is not None:
                        from agentic_humanoids.orchestrator.pick.instruction import SortCameraPerceiver

                        perceiver = SortCameraPerceiver(rt.sim, cam, pcfg.sort.perception.fixture_classes, backend=a.perception)
                        perception_label = perceiver.tier
                    em = episode_events(rt, out / cell["run_id"], cell["run_id"]) if a.events else None
                    try:
                        ep = run_agent_sort(rt, prov, seed=cell["seed"], spawn_xy_yaw=spawn, run_dir=out / cell["run_id"], reset=False,
                                            instruction=a.instruction, loop_set=a.agent_set, on_call=agent_call_hook(rt.sim, rec, cell["run_id"], prov.name),
                                            perceiver=perceiver, vlm=vlm)  # fmt: skip
                    finally:
                        if em is not None:
                            detach_events(rt, em)
                vid = video_stop(rt.sim, run_id=cell["run_id"], sort_success=ep["success"], n_correct=ep["n_correct"]) if recording else None
            row = {"run_id": cell["run_id"], "layout": cell["layout"], "seed": cell["seed"], "spawn_xy_yaw": [round(float(v), 4) for v in spawn],
                   "order": spec.extras["sort"]["order"], "hand": spec.extras["sort"]["hand"], "video": vid,
                   **{k: v for k, v in ep.items() if k != "world_state"}, "final_world_state": ep["world_state"]}  # fmt: skip
            rec.write(row)
            log(event="episode", run_id=cell["run_id"], success=ep["success"], n_correct=ep["n_correct"], failure=ep["failure"],
                statuses={o: v["status"] for o, v in ep["sort"]["per_object"].items()}, wall_s=ep["wall_s"],
                perceive_error_mm={k: v for k, v in (ep.get("perceive_error_mm") or {}).items() if k != "per_call"} or None,
                completion_checks=ep.get("completion_check_summary"))  # fmt: skip
    finally:
        summ = {"task": a.task, "grasp_mode": grasp_mode_text(rt.sim), "perception": perception_label or a.perception,
                "agent": "scripted (no LLM)" if prov is None else f"{prov.name} ({getattr(prov, 'model', None)})",
                "skills": list(SORT_SKILLS if prov is None else AGENT_SORT_SKILLS),
                "fake_sim": a.fake, "layouts": a.layouts, "summary": sort_summary(rec.rows), "wall_s_total": round(time.time() - t0, 1)}  # fmt: skip
        (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
        log(event="done", **summ["summary"])
        if hasattr(rt.sim, "close") and not a.fake:
            rt.sim.close()
    if a.hard_exit:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
