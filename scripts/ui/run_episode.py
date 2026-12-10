#!/usr/bin/env python
"""Write a UI run folder: a CPU demo episode (ticket M8) or a live agent sort in Isaac that the UI can watch (ticket M9).

CPU demo (default): the colour sort on the pure-Python world through the real agent loop and event emitter
(``agentic_humanoids.ui.demo_episode``); prints the run's meta.json.

``--isaac`` (M9): the agent sort of ``scripts/orchestrator/sort_run.py --agent <provider>`` (same runtime, scene,
layouts, seeds, spawn, video and ``run_agent_sort``: the agent chooses every skill call) for ONE run, with the UI event
emitter and the 10 Hz StateSampler attached, so ``<out>/<run_id>/`` (``<out>/<run name>/`` with ``--run-name``) holds
``events.jsonl``, ``state.jsonl`` and ``video/`` while it runs. ``--instruction "<text>"`` is the task the agent is given
(default ``sort.agent.instruction``); the UI harness (``python -m agentic_humanoids.ui --harness``) launches this script
with the text the user typed. Serve it with ``scripts/ui/serve.py --live <out>/<run_id>`` (docs/getting_started.md).
``--steps-probe N`` then measures sim steps/s with the StateSampler on vs off: the sim is reset to a standing robot,
then N rounds each hold it for ``--steps-probe-hold-s`` simulated seconds once per condition (order shuffled per
round), with the run video recording (``--steps-probe-video on``, as in a live run), without it (``off``, the
smaller denominator) or both; written to ``<out>/<run_id>/steps_probe.json``. ``--steps-probe-only`` skips the sort. Perception = simulator ground truth (privileged, as in
sort_run). Grasp = attachment abstraction.

Examples:
    .envs/sonic/bin/python scripts/ui/run_episode.py --scenario out_of_reach               # -> runs/ui/demo_out_of_reach/
    .envs/sonic/bin/python scripts/ui/run_episode.py --scenario claude_replay --out tests/fixtures/ui/sort3_claude_replay
    .envs/sonic/bin/python scripts/ui/serve.py --replay runs/ui/demo_out_of_reach
    AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/live_sort.log bash -c 'export PATH="<dir of the claude CLI>:$PATH"; exec env PYTHONPATH=src .envs/sonic/bin/python scripts/ui/run_episode.py --isaac --agent claude_cli --out runs/ui/live_sort --layouts 0 --hard-exit --run-timeout-s 1800 --steps-probe 5'
    .envs/sonic/bin/python scripts/ui/serve.py --live runs/ui/live_sort/t200_sort_L0_s0   # second shell, while it runs
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agentic_humanoids.common.events import StateSampler, run_dir_for  # noqa: E402
from agentic_humanoids.ui.demo_episode import SCENARIOS, run_demo_episode  # noqa: E402


class TimedStateSampler(StateSampler):
    """StateSampler that also adds up the wall time spent in :meth:`due` and :meth:`sample` (its cost on the sim thread).

    Example:
        >>> import tempfile
        >>> s = TimedStateSampler(tempfile.mkdtemp(), hz=10.0)
        >>> for k in range(1, 11):
        ...     if s.due(0.02 * k):
        ...         s.sample(0.02 * k, root_pos=[0, 0, 0.78], root_quat=[1, 0, 0, 0], q=[0.0] * 29)
        >>> s.close(); s.n, s.n_due, s.busy_s > 0
        (2, 10, True)
    """

    def __init__(self, *a: Any, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.busy_s = 0.0
        self.n_due = 0

    def due(self, t_sim: float) -> bool:
        t0 = time.perf_counter()
        try:
            return super().due(t_sim)
        finally:
            self.busy_s += time.perf_counter() - t0
            self.n_due += 1

    def sample(self, t_sim: float, **kw: Any) -> None:
        t0 = time.perf_counter()
        try:
            super().sample(t_sim, **kw)
        finally:
            self.busy_s += time.perf_counter() - t0


def steps_probe(sim: Any, probe_dir: Path, rounds: int, hold_s: float, seed: int = 0, video: bool = True) -> dict[str, Any]:
    """Sim steps/s of ``sim.hold(hold_s)`` with the StateSampler on vs off, ``rounds`` rounds, order shuffled per round.

    Example (CPU kinematic fake; the numbers are host-dependent):
        >>> import tempfile
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
        >>> from agentic_humanoids.orchestrator.pick.scenes import sort_scene
        >>> pcfg = load_pick_config(); sim = KinematicPickRuntime(pcfg, sort_scene(pcfg, 0)); _ = sim.reset(0)
        >>> r = steps_probe(sim, Path(tempfile.mkdtemp()), rounds=2, hold_s=0.2, video=False)
        >>> sorted(r["conditions"]), len(r["runs"]), r["runs"][0]["steps"]
        (['off', 'on'], 4, 10)
    """
    import numpy as np

    rng = random.Random(seed)
    sampler = TimedStateSampler(probe_dir)
    old = getattr(sim, "state_sampler", None)
    old_em = getattr(sim, "ui_events", None)
    sim.ui_events = None  # the run's emitter has finished (task_complete); the probe writes no UI events
    rec = None
    if video and callable(getattr(sim, "start_video", None)):
        rec = sim.start_video(probe_dir / "video", run="steps_probe")
    runs = []
    try:
        for r in range(rounds):
            order = ["on", "off"]
            rng.shuffle(order)
            for cond in order:
                sim.state_sampler = sampler if cond == "on" else None
                s0, b0, t0 = sim._step, sampler.busy_s, time.perf_counter()
                sim.hold(hold_s, name=f"steps_probe_{cond}")
                dt = time.perf_counter() - t0
                n = sim._step - s0
                runs.append({"round": r, "cond": cond, "steps": n, "wall_s": round(dt, 4), "steps_per_s": round(n / dt, 2),
                             "sampler_s": round(sampler.busy_s - b0, 5)})  # fmt: skip
    finally:
        sim.state_sampler = old
        if rec is not None:
            sim.stop_video(probe="steps_probe")
        sim.ui_events = old_em
        sampler.close()
    sps = {c: [x["steps_per_s"] for x in runs if x["cond"] == c] for c in ("on", "off")}
    paired = [1.0 - a["steps_per_s"] / b["steps_per_s"] for a, b in
              zip([x for x in runs if x["cond"] == "on"], [x for x in runs if x["cond"] == "off"])]  # same round
    on_runs = [x for x in runs if x["cond"] == "on"]
    return {"rounds": rounds, "hold_s": hold_s, "video": rec is not None, "runs": runs,
            "conditions": {c: {"median_steps_per_s": round(float(np.median(v)), 2), "mean_steps_per_s": round(float(np.mean(v)), 2),
                               "min": round(float(min(v)), 2), "max": round(float(max(v)), 2)} for c, v in sps.items()},
            "slowdown_paired": {"median": round(float(np.median(paired)), 4), "min": round(float(min(paired)), 4),
                                "max": round(float(max(paired)), 4)},
            "sampler_ms_per_step": round(1000 * sum(x["sampler_s"] for x in on_runs) / max(sum(x["steps"] for x in on_runs), 1), 4),
            "state_rows": sampler.n}  # fmt: skip


def run_isaac(a: argparse.Namespace) -> int:
    """One live agent sort in Isaac with UI events + StateSampler (see module docstring); returns the exit code."""
    sys.path.insert(0, str(ROOT / "scripts" / "orchestrator"))
    from pick_run import Recorder, cells, log, make_runtime, video_start, video_stop
    from sort_run import TASK, agent_call_hook

    from agentic_humanoids.agent.llm.registry import make_provider
    from agentic_humanoids.common.events import EventEmitter
    from agentic_humanoids.orchestrator.events import attach_events
    from agentic_humanoids.orchestrator.pick.config import load_pick_config
    from agentic_humanoids.orchestrator.pick.execute import GRASP_MODE
    from agentic_humanoids.orchestrator.pick.scenes import spawn_for_seed, task_scene, task_spawn_xy_yaw
    from agentic_humanoids.orchestrator.pick.sort import PERCEPTION, run_agent_sort

    a.perception = "gt"
    task = a.task or TASK
    pcfg = load_pick_config(a.set)
    todo = [c for c in cells(pcfg, task, None, a.layouts) if a.seed is None or c["seed"] == a.seed][:1]
    if not todo:
        print(f"run_episode: no cell of {task} for layouts {a.layouts} seed {a.seed}", file=sys.stderr)
        return 2
    cell = todo[0]
    out = Path(a.out)
    run_dir = out / (a.run_name or cell["run_id"])
    run_dir.mkdir(parents=True, exist_ok=True)
    for f in ("events.jsonl", "state.jsonl", "scene.json"):  # a fresh run: the live view must not mix two runs
        (run_dir / f).unlink(missing_ok=True)
    prov = None if a.steps_probe_only else make_provider(a.agent)
    t0 = time.time()
    spec = task_scene(pcfg, task, layout=cell["layout"])
    from agentic_humanoids.ui.sim3d import write_scene

    write_scene(run_dir, spec)  # the UI's 3D view draws the table / buckets / cubes from it
    rt, _ = make_runtime(a, pcfg, task, spec)
    log(event="launched", s=round(time.time() - t0, 1), task=task, run_dir=str(run_dir), perception=PERCEPTION)
    spawn = spawn_for_seed(pcfg, task_spawn_xy_yaw(pcfg, task), cell["seed"])  # sort: sort.stance_xy_yaw - sort.standoff_back_m
    rc = 0
    try:
        if prov is not None:
            em = EventEmitter.for_run(run_dir, run_id=run_dir.name)  # = the cell run id unless --run-name
            sampler = None if a.no_state else TimedStateSampler(run_dir)
            attach_events(rt, em, sampler)
            rec = Recorder(run_dir if a.run_name else out, resume=False, timeout_s=a.run_timeout_s)  # named (harness) runs share --out: rows stay in the run's folder
            with rec.run(cell):
                rt.sim.set_layout(spec)
                rt.sim.reset(cell["seed"], spawn)
                recording = video_start(rt.sim, run_dir / "video", run=cell["run_id"]) is not None
                rt.sim.hold(pcfg.execution.object_settle_s, name="object_settle")
                s0, w0 = rt.sim._step, time.time()
                ep = run_agent_sort(rt, prov, seed=cell["seed"], spawn_xy_yaw=spawn, run_dir=run_dir, reset=False,
                                    instruction=a.instruction, loop_set=a.agent_set, on_call=agent_call_hook(rt.sim, rec, cell["run_id"], prov.name))  # fmt: skip
                steps, wall = rt.sim._step - s0, time.time() - w0
                vid = video_stop(rt.sim, run_id=cell["run_id"], sort_success=ep["success"], n_correct=ep["n_correct"]) if recording else None
            em.close()
            if sampler is not None:
                sampler.close()
            row = {"run_id": cell["run_id"], "run_dir": run_dir.name, "layout": cell["layout"], "seed": cell["seed"],
                   "agent": f"{prov.name} ({getattr(prov, 'model', None)})", "instruction": ep["agent"]["instruction"],
                   "perception": PERCEPTION, "grasp_mode": GRASP_MODE,
                   "success": ep["success"], "n_correct": ep["n_correct"], "failure": ep["failure"], "wall_s": ep["wall_s"],
                   "sim_steps": steps, "episode_wall_s": round(wall, 2), "video": vid, "n_events": em.seq,
                   "emit_errors": list(em.errors), "state_rows": None if sampler is None else sampler.n,
                   "sampler_busy_s": None if sampler is None else round(sampler.busy_s, 4),
                   "statuses": {o: v["status"] for o, v in ep["sort"]["per_object"].items()}}  # fmt: skip
            rec.write(row)
            log(event="episode", **{k: v for k, v in row.items() if k != "video"})
        if a.steps_probe > 0:
            res = {}
            rt.sim.state_sampler, rt.sim.ui_events = None, None  # the finished run's files get nothing more
            for vid_on in {"on": [True], "off": [False], "both": [True, False]}[a.steps_probe_video]:
                if a.no_video and vid_on:
                    continue
                rt.sim.set_layout(spec)
                rt.sim.reset(cell["seed"], spawn)  # a fresh standing robot (the sort may have ended with a fall)
                rt.sim.hold(pcfg.execution.object_settle_s, name="object_settle")
                key = "video_on" if vid_on else "video_off"
                res[key] = steps_probe(rt.sim, run_dir.parent / f"{cell['run_id']}_steps_probe_{key}", a.steps_probe,
                                       a.steps_probe_hold_s, video=vid_on)  # fmt: skip
                log(event="steps_probe", condition=key, **{k: v for k, v in res[key].items() if k != "runs"})
            (run_dir / "steps_probe.json").write_text(json.dumps(res, indent=1))
    except BaseException as e:  # noqa: BLE001 - logged; the process must still exit (Kit may hang on close)
        import traceback

        traceback.print_exc()
        log(event="error", error=f"{type(e).__name__}: {e}"[:500])
        rc = 1
    if a.hard_exit:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
    if hasattr(rt.sim, "close"):
        rt.sim.close()
    return rc


def main(argv: list[str] | None = None) -> int:
    """CPU demo: exit 0 when the sort finished with every cube sorted and the stream invariants hold. ``--isaac``: one
    live agent sort (exit 0 when it ran; the sort verdict is in the log and ``rows.jsonl``)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="out_of_reach", choices=sorted(SCENARIOS))
    ap.add_argument("--out", help="CPU demo: run folder (default runs/ui/demo_<scenario>); --isaac: parent folder "
                    "(default runs/ui/live_sort), the run goes to <out>/<run_id>/")  # fmt: skip
    g = ap.add_argument_group("--isaac (ticket M9): a live agent sort in Isaac, as sort_run.py --agent")
    g.add_argument("--isaac", action="store_true")
    g.add_argument("--agent", default="claude_cli", help="agent provider (claude_cli | mock_loop | replay | package.module:factory)")
    g.add_argument("--agent-set", nargs="*", default=[], help="configs/agent/loop.yaml overrides on top of sort.agent.loop_set")
    g.add_argument("--instruction", default=None, help="the task given to the agent (default: sort.agent.instruction of "
                   "configs/orchestrator_pick.yaml); the UI harness passes what the user typed")  # fmt: skip
    g.add_argument("--run-name", default=None, help="run folder name under --out (default: the cell's run id, e.g. "
                   "t200_sort_L0_s0); the UI harness names every launched run")  # fmt: skip
    g.add_argument("--task", default=None, help="pick task (default t200_sort)")
    g.add_argument("--layouts", type=int, nargs="*", default=[0])
    g.add_argument("--seed", type=int, default=None, help="seed (default: the task's first)")
    g.add_argument("--set", nargs="*", default=[], help="pick config overrides a.b=v")
    g.add_argument("--oset", nargs="*", default=[], help="orchestrator config overrides a.b=v")
    g.add_argument("--vset", nargs="*", default=[], help="configs/ui.yaml video overrides")
    g.add_argument("--no-video", action="store_true")
    g.add_argument("--no-state", action="store_true", help="no StateSampler (no state.jsonl)")
    g.add_argument("--fake", action="store_true", help="CPU kinematic fake instead of Isaac (no physics; checks the wiring)")
    g.add_argument("--fake-walk-gain", type=float, default=0.8)
    g.add_argument("--hard-exit", action="store_true", help="os._exit(0) at the end (RTX camera under bwrap)")
    g.add_argument("--run-timeout-s", type=float, default=0.0, help="stall guard (exit 75); 0 = off")
    g.add_argument("--steps-probe", type=int, default=0, help="after the run: N rounds of sim steps/s, StateSampler on vs off")
    g.add_argument("--steps-probe-hold-s", type=float, default=10.0, help="simulated seconds per probe condition")
    g.add_argument("--steps-probe-video", default="on", choices=["on", "off", "both"],
                   help="probe with the run video recording (as in a live run), without, or both")
    g.add_argument("--steps-probe-only", action="store_true", help="no agent sort: only the steps probe (no LLM)")
    a = ap.parse_args(argv)
    if a.isaac:
        a.out = a.out or str(run_dir_for("live_sort"))
        return run_isaac(a)
    out = Path(a.out) if a.out else run_dir_for(f"demo_{a.scenario}")
    meta = run_demo_episode(out, a.scenario)
    print(json.dumps(meta, indent=1))
    return 0 if meta["status"] == "done" and meta["n_sorted"] == 3 and meta["invariants"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
