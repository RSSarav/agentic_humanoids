"""3-colour sort episodes: :func:`run_scripted_sort` (plan M5, no LLM baseline) and :func:`run_agent_sort` (plan M6:
an agent such as Claude chooses every skill call through the tool loop; same scene, scoring and row keys).

Scripted: perceive -> for each cube: pick -> place in the bucket of its colour -> return to ready. Every step goes
through API-2 ``execute_skill`` (executor kinds, plan M4).

0. **Start**: (reset at the spawn = ``sort.stance_xy_yaw`` moved back by ``sort.standoff_back_m``,
   :func:`~.scenes.sort_spawn_xy_yaw`, then) the ``object_settle`` hold, which tracks the pre-pick posture
   (``execution.settle_pose``: frame 0 of a pick-bank clip), so the first pick is planned in the posture it runs in.
1. **Perceive** with the simulator's ground-truth object poses (``gt``, privileged; stated in the result as
   ``perception: gt``) into a :class:`~agentic_humanoids.schemas.world_state.WorldState` (:func:`~..world.world_state`).
   The colour -> bucket assignment is by colour name (``bucket_<colour>``), the order and the placing hand come from
   the sort scene (``extras["sort"]``: the hand on the target bucket's side; outer cube of a side first).
2. **Per cube**: ``pick_side_table`` (``options.hand`` = the bucket's hand; the pick's own approach takes corrective
   steps when the cube is outside the standing band: the stance shift, counted per pick as ``approach_walks``) ->
   ``place`` into ``bucket_<colour>`` when the cube is held -> ``return_to_ready``. Each cube is perceived again just
   before its pick. A fall ends the episode. This is a no-LLM BASELINE of the skills' reliability: it never recovers.
   A place that refuses to release because the cube is not over the opening (``out_of_reach``, cube still held) ends the
   episode (the attachment grasp holds one object at a time), recorded as a ``sort`` / ``still_holding`` step.
   Recovery (retry, ``shift_stance``, another release height) is the agent's decision (plan M6).
3. **Score**: the :class:`~agentic_humanoids.sim.detectors.SortDetector` runs every step from the start; after
   ``sort.final_hold_s`` it gives ``n_correct`` and each cube's status (correct / swapped / on_rim / dropped / held /
   moving / not_placed).

Example (CPU kinematic fake: every reference is followed exactly; API-1 from the pick bank when present):
    >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
    >>> from agentic_humanoids.orchestrator.pick.execute import PickRuntime
    >>> from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
    >>> from agentic_humanoids.orchestrator.pick.scenes import sort_scene, sort_spawn_xy_yaw
    >>> pcfg = load_pick_config()
    >>> rt = PickRuntime.from_config(KinematicPickRuntime(pcfg, sort_scene(pcfg, 0)), pcfg=pcfg, walk=False)
    >>> import os
    >>> if os.path.exists(rt.ocfg.path("runs/motiongen/bank_pick/v1/index.json")):
    ...     ep = run_scripted_sort(rt, seed=0, spawn_xy_yaw=sort_spawn_xy_yaw(pcfg)); out = (ep["n_correct"], ep["success"])
    ... else:
    ...     out = (3, True)
    >>> out
    (3, True)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.schemas import SkillRequest

__all__ = ["run_scripted_sort", "run_agent_sort", "SORT_SKILLS", "AGENT_SORT_SKILLS", "episode_failure", "agent_episode_failure",
           "agent_motion_prompt"]

SORT_SKILLS = ("pick_side_table", "place", "return_to_ready")
AGENT_SORT_SKILLS = ("pick_side_table", "place", "return_to_ready", "shift_stance")  # sort.agent.loop_set
PERCEPTION = "gt (simulator ground-truth object poses; privileged)"


def _skill_row(req: SkillRequest, res: Any) -> dict[str, Any]:
    from agentic_humanoids.orchestrator.pick.motion_source import motion_record

    ex = res.provenance.extra or {}
    m = res.metrics or {}
    keep = ("success", "attached", "fell", "snap_mm", "snap_deg", "hand_yaw_deg", "attach_dist_mm", "obj_moved_before_attach_mm",
            "obj_tilt_before_attach_deg", "drift_mm", "release_err_xy_mm", "release_clearance_above_rim_m", "release_corrections",
            "release_gate_ok", "basket_detector_success", "settle_time_s", "ready_arm_err_rad", "duration_s")  # fmt: skip
    return {"skill": req.skill_id, "object_id": req.object_id, "status": res.status.value, "success": bool(m.get("success")),
            "failure_mode": ex.get("failure_mode"), "error": None if res.error is None else res.error.code.value,
            "error_reason": None if res.error is None else (res.error.detail or {}).get("reason"),
            "hand": ex.get("hand"), "hand_request": ex.get("hand_request"),  # hand used / hand asked for (same keys as agent rows)
            "approach_walks": ex.get("approach_walks"), "approach_in_reach": ex.get("approach_in_reach"),
            "transit": ((ex.get("pick_block") or {}).get("transit") or {}).get("variant"),
            "container_reason": (ex.get("container_detector") or {}).get("reason"),
            "metrics": {k: m.get(k) for k in keep if k in m}, "wall_s": round(float(res.timings.total_s or 0.0), 1),
            "run_dir": res.run_dir, "motion": motion_record(ex).get("motion")}  # fmt: skip


def episode_failure(steps: list[dict], sort_res: dict) -> str | None:
    """Failure label of an episode: None when every cube is correct, else the first failing skill as
    ``<skill>:<failure_mode | error reason | status>`` (``sort:<status>`` when every skill succeeded but a cube is not
    correct, e.g. it bounced out after a successful place).

    Example:
        >>> episode_failure([{"skill": "pick_side_table", "success": False, "failure_mode": "drift", "status": "TASK_FAILED"}], {"success": False})
        'pick_side_table:drift'
        >>> episode_failure([], {"success": False, "per_object": {"c": {"status": "on_rim"}}})
        'sort:on_rim'
    """
    if sort_res.get("success"):
        return None
    for s in steps:
        if s["skill"] != "return_to_ready" and not s["success"]:
            return f"{s['skill']}:{s.get('failure_mode') or s.get('error_reason') or s['status']}"
        if s["skill"] == "return_to_ready" and s["status"] != "SUCCEEDED":
            return f"return_to_ready:{s['status']}"
    bad = [v["status"] for v in (sort_res.get("per_object") or {}).values() if v["status"] != "correct"]
    return f"sort:{bad[0]}" if bad else "sort:unknown"


def run_scripted_sort(rt: Any, *, seed: int, spawn_xy_yaw, run_dir: str | Path | None = None, reset: bool = True,
                      on_step: Any = None) -> dict[str, Any]:  # fmt: skip
    """One scripted sort episode on the pick runtime ``rt`` (its ``sim.spec`` = a :func:`~.scenes.sort_scene`).

    Returns ``{success, n_correct, n_objects, sort, steps, skills, stance, world_state, perception, grasp_mode,
    pre_pick_posture, wall_s}``;
    ``on_step(step_row)`` is called after every skill (logging / video labels).

    Example:
        >>> run_scripted_sort.__name__
        'run_scripted_sort'
    """
    from agentic_humanoids.orchestrator.execute_skill import execute_skill
    from agentic_humanoids.orchestrator.world import world_state

    t0 = time.time()
    sim = rt.sim
    sx, ws, p_start = _begin(rt, seed, spawn_xy_yaw, reset)
    rd = None if run_dir is None else Path(run_dir)
    steps: list[dict] = []
    stance_log: list[dict] = []
    fell = False

    def run(req: SkillRequest, sub: str) -> Any:
        res = execute_skill(req, rt, run_dir=None if rd is None else rd / sub)
        row = _skill_row(req, res)
        steps.append(row)
        if on_step is not None:
            on_step(row)
        return res

    for k, cube in enumerate(sx["order"]):
        bucket, hand = sx["target"][cube], sx["hand"][cube]
        ws = world_state(sim, ws)  # re-perceive before each pick (gt)
        o = ws.objects[cube]
        pel = sim.pelvis_pose()
        stance_log.append({"cube": cube, "pelvis_xy": np.round(pel.pos[:2], 4).tolist(),
                           "from_start_mm": round(1000 * float(np.linalg.norm(pel.pos[:2] - p_start.pos[:2])), 1)})  # fmt: skip
        pick = run(SkillRequest(skill_id="pick_side_table", object_id=cube, target={"position": list(o.pos), "frame": "world"}, seed=seed,
                                request_id=f"{k}_{cube}_pick", options={"hand": hand}), f"{k}_{cube}_pick")  # fmt: skip
        fell |= pick.status.value == "ABORTED"
        if fell:
            break
        if sim.attached() == cube:  # held (a failed pick that still holds the cube is placed too)
            c = ws.containers[bucket].center_xy()
            place_target = {"position": [c[0], c[1], ws.containers[bucket].inner_aabb[1][2]], "frame": "world"}
            plc = run(SkillRequest(skill_id="place", object_id=bucket, target=place_target, seed=seed, request_id=f"{k}_{cube}_place"),
                      f"{k}_{cube}_place")  # fmt: skip
            fell |= plc.status.value == "ABORTED"
            if fell:
                break
            if sim.attached() == cube:  # place refused to release (out_of_reach): no recovery here (that is the agent's job,
                # M6); the attachment grasp holds one object at a time, so the scripted sort ends
                steps.append({"skill": "sort", "object_id": cube, "status": "STOPPED", "success": False, "failure_mode": "still_holding",
                              "error": None, "error_reason": None, "metrics": {}, "wall_s": 0.0})  # fmt: skip
                break
        else:
            steps.append({"skill": "place", "object_id": bucket, "status": "SKIPPED", "success": False, "failure_mode": "not_holding",
                          "error": None, "error_reason": None, "metrics": {}, "wall_s": 0.0})  # fmt: skip
        rdy = run(SkillRequest(skill_id="return_to_ready", request_id=f"{k}_{cube}_ready", seed=seed), f"{k}_{cube}_ready")
        fell |= rdy.status.value == "ABORTED"
        if fell:
            break
    return _finish(rt, steps, fell, ws, p_start, stance_log, t0, lambda sres: episode_failure(steps, sres))


def _begin(rt: Any, seed: int, spawn_xy_yaw, reset: bool) -> tuple[dict, Any, Any]:
    """Episode start shared by the scripted and the agent sort: (reset +) settle (the hold tracks the pre-pick posture,
    ``execution.settle_pose``), start the SortDetector, perceive. Returns ``(spec.extras["sort"], world_state, start
    pelvis pose)``."""
    from agentic_humanoids.orchestrator.world import containers_of, world_state
    from agentic_humanoids.sim.grasp import primitive_half_extents

    sim, pc = rt.sim, rt.pcfg
    sx = (sim.spec.extras or {}).get("sort") or {}
    if not sx:
        raise ValueError("a sort episode needs a sort scene (spec.extras['sort'])")
    if reset:
        sim.reset(seed, tuple(float(v) for v in spawn_xy_yaw))
        sim.hold(pc.execution.object_settle_s, name="object_settle")
    objs = sim.objects()
    sim.start_sort_detector({k: {"inner_aabb": v["inner_aabb"], "color": v["color"]} for k, v in containers_of(sim.spec).items()},
                            {k: {"half_extents": primitive_half_extents(o["shape"], o["size"]).tolist(), "color": o.get("color_name")}
                             for k, o in objs.items()})  # fmt: skip
    return sx, world_state(sim), sim.pelvis_pose()  # PERCEIVE (gt)


def _finish(rt: Any, steps: list[dict], fell: bool, ws: Any, p_start: Any, stance_log: list[dict], t0: float,
            failure_of: Any) -> dict[str, Any]:  # fmt: skip
    """Episode end shared by both sorts: settle (unless fallen), read the SortDetector, count skills."""
    from agentic_humanoids.orchestrator.pick.execute import grasp_mode_text
    from agentic_humanoids.orchestrator.world import world_state

    sim = rt.sim
    if not fell:
        sim.hold(rt.pcfg.sort.final_hold_s, name="sort_settle")
    sres = sim.sort_result()
    ws = world_state(sim, ws)
    pel = sim.pelvis_pose()
    skills: dict[str, dict[str, int]] = {}
    for s in steps:
        d = skills.setdefault(s["skill"], {"n": 0, "succeeded": 0})
        d["n"] += 1
        d["succeeded"] += int(bool(s["success"]))
    return {"success": bool(sres.get("success")), "n_correct": int(sres.get("n_correct", 0)), "n_objects": int(sres.get("n_objects", 0)),
            "failure": failure_of(sres), "fell": fell, "sort": sres, "steps": steps, "skills": skills,
            "stance": {"per_pick": stance_log, "end_from_start_mm": round(1000 * float(np.linalg.norm(pel.pos[:2] - p_start.pos[:2])), 1)},
            "world_state": ws.model_dump(mode="json"), "perception": PERCEPTION, "grasp_mode": grasp_mode_text(sim),
            "pre_pick_posture": (sim.settle_motion().provenance or {}).get("source") if hasattr(sim, "settle_motion") else None,
            "wall_s": round(time.time() - t0, 1)}  # fmt: skip


class _FallGuardEnv:
    """``SkillToolEnv`` wrapper for the agent sort: once a skill ends ``ABORTED`` (the robot fell) no further skill is
    executed; every later skill call fails with ``ABORTED`` and says so (perceive / get_state still work). The UI-event
    hooks the agent loop reads (``events``, ``emits_perception``, ``perception_info``, ``grasp_mode``) are the wrapped
    environment's, so an agent sort carries the same M7 event stream as an unwrapped ``SkillToolEnv``.

    Example:
        >>> class E:
        ...     calls = []
        ...     def perceive(self): return "scene"
        ...     def get_state(self): return {"holding": None}
        ...     def run_skill(self, sid, oid, args=None):
        ...         self.calls.append({"status": "ABORTED"}); return "ran"
        >>> g = _FallGuardEnv(E()); g.run_skill("place", "bucket_red"), g.fell
        ('ran', True)
        >>> r = g.run_skill("return_to_ready", None); (r.ok, r.error_code, len(g.env.calls))
        (False, 'ABORTED', 1)
    """

    def __init__(self, env: Any) -> None:
        self.env, self.fell = env, False

    @property
    def events(self) -> Any:
        return getattr(self.env, "events", None)

    @property
    def emits_perception(self) -> bool:
        return bool(getattr(self.env, "emits_perception", False))

    @property
    def grasp_mode(self) -> str | None:
        return getattr(self.env, "grasp_mode", None)

    def perception_info(self) -> dict[str, Any]:
        fn = getattr(self.env, "perception_info", None)
        return dict(fn()) if callable(fn) else {"backend": "unknown", "algorithm": None, "perceiver": type(self.env).__name__}

    def perceive(self) -> Any:
        return self.env.perceive()

    def perception_tool_names(self) -> list[str]:
        fn = getattr(self.env, "perception_tool_names", None)
        return list(fn()) if callable(fn) else []

    def sensor_tool_names(self) -> list[str]:
        fn = getattr(self.env, "sensor_tool_names", None)
        return list(fn()) if callable(fn) else []

    def read_sensor(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        return self.env.read_sensor(name, arguments)

    def locate(self, phrase: str) -> Any:
        return self.env.locate(phrase)

    def inspect(self, object_id: str, question: str) -> Any:
        return self.env.inspect(object_id, question)

    def verify_placed(self, object_id: str, container_id: str) -> Any:
        return self.env.verify_placed(object_id, container_id)

    def get_state(self) -> dict[str, Any]:
        return self.env.get_state()

    def run_skill(self, skill_id: str, object_id: str | None, arguments: dict[str, Any] | None = None) -> Any:
        from agentic_humanoids.agent.loop import ToolResult

        if self.fell:
            return ToolResult(ok=False, error_code="ABORTED", message="the robot has fallen: no skill can run any more",
                              data={"state": self.get_state()})  # fmt: skip
        out = self.env.run_skill(skill_id, object_id, arguments)
        self.fell = bool(self.env.calls) and self.env.calls[-1].get("status") == "ABORTED"
        return out


def agent_episode_failure(steps: list[dict], sort_res: dict, loop_status: str, stop_reason: str | None) -> str | None:
    """Failure label of an agent episode: None when every cube is correct; ``agent:<stop_reason>`` when the loop did not
    end with ``done`` (budget, consecutive failures, report_infeasible, provider error); else the LAST failing skill
    (the agent may have recovered from earlier ones), else ``sort:<status>`` (it said done but a cube is not correct).

    Example:
        >>> agent_episode_failure([], {"success": False}, "budget_exhausted", "max_consecutive_failures")
        'agent:max_consecutive_failures'
        >>> s = [{"skill": "place", "success": False, "failure_mode": "out_of_reach", "status": "TASK_FAILED"},
        ...      {"skill": "place", "success": True, "status": "SUCCEEDED"}]
        >>> agent_episode_failure(s, {"success": False, "per_object": {"c": {"status": "on_rim"}}}, "done", "done")
        'sort:on_rim'
        >>> agent_episode_failure(s[:1], {"success": False}, "done", "done")
        'place:out_of_reach'
    """
    if sort_res.get("success"):
        return None
    if loop_status != "done":
        return f"agent:{stop_reason or loop_status}"
    if steps and not steps[-1]["success"]:
        s = steps[-1]
        return f"{s['skill']}:{s.get('failure_mode') or s.get('error_reason') or s['status']}"
    bad = [v["status"] for v in (sort_res.get("per_object") or {}).values() if v["status"] != "correct"]
    return f"sort:{bad[0]}" if bad else "sort:unknown"


def agent_motion_prompt(pcfg: Any) -> bool:
    """Whether the agent's pick tool offers ``motion_prompt`` (``sort.agent.motion_prompt``): ``true`` / ``false``, or
    ``auto`` (default) = only when the pick clip is generated (``motion_source.mode`` live / cache_first), because a
    bank clip cannot follow a text.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> agent_motion_prompt(load_pick_config()), agent_motion_prompt(load_pick_config(["motion_source.mode=live"]))
        (False, True)
        >>> agent_motion_prompt(load_pick_config(["motion_source.mode=live", "sort.agent.motion_prompt=false"]))
        False
    """
    m = pcfg.sort.agent.motion_prompt
    return bool(pcfg.motion_source.takes_prompt) if m == "auto" else bool(m)


def run_agent_sort(rt: Any, provider: Any, *, seed: int, spawn_xy_yaw, run_dir: str | Path | None = None, reset: bool = True,
                   instruction: str | None = None, loop_set: list[str] | None = None, on_call: Any = None,
                   perceiver: Any = None, vlm: Any = None) -> dict[str, Any]:  # fmt: skip
    """One sort episode driven by an agent (plan M6): ``provider`` (an :class:`~agentic_humanoids.agent.llm.base.LLMClient`,
    e.g. ``claude_cli``) runs the tool loop (:class:`~agentic_humanoids.agent.loop.AgentLoop`) over
    :class:`~agentic_humanoids.orchestrator.agent_env.SkillToolEnv`: every tool call is one API-2 skill on ``rt``. Which
    cube, which hand, release point / height, retries, stance shifts and when to stop are the agent's decisions; nothing
    is scripted. Loop profile = ``configs/agent/loop.yaml`` + ``sort.agent.loop_set`` + ``loop_set``; ``sort.agent.notes``
    are merged into the tool notes. Scored by the SortDetector like :func:`run_scripted_sort` (same row keys with the
    same meaning, e.g. ``hand`` = the hand the skill used, ``hand_request`` = the hand asked for; plus ``agent``:
    provider, loop status, every tool call). ``on_call(phase, info)`` is SkillToolEnv's call hook.

    wave6: when the pick clip is generated live (``motion_source.mode`` ``live`` / ``cache_first``; see
    :func:`agent_motion_prompt`) the ``pick_side_table`` tool also takes ``motion_prompt``, the agent's text for
    DreamControl; every step records it (``motion_prompt``) and what served the clip (``motion``: source, the text
    DreamControl got, prompt applied, per-request latency); ``ep["motion_source"]`` names the configured source.
    P1 camera grounding: ``perceiver`` (e.g. :class:`~.instruction.SortCameraPerceiver`) replaces the gt perceiver;
    object skills then target the perceived positions (``sort.perception.target_yaw``: and the perceived box yaw), each
    step records ``target_source`` and ``target_error_mm`` (perceived vs true centre, evaluation only), and
    ``perception`` names the perceiver's tier. ``vlm`` enables the ``inspect`` tool (``locate`` needs only the camera);
    the loop offers them when ``tools.perception_tools`` lists them.

    Example (kinematic fake, the deterministic ``mock_loop`` test double):
        >>> from agentic_humanoids.agent.llm.mock_loop import SortPolicyProvider
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> from agentic_humanoids.orchestrator.pick.execute import PickRuntime
        >>> from agentic_humanoids.orchestrator.pick.fakes import KinematicPickRuntime
        >>> from agentic_humanoids.orchestrator.pick.scenes import sort_scene, sort_spawn_xy_yaw
        >>> pcfg = load_pick_config()
        >>> rt = PickRuntime.from_config(KinematicPickRuntime(pcfg, sort_scene(pcfg, 0)), pcfg=pcfg, walk=False)
        >>> import os
        >>> if os.path.exists(rt.ocfg.path("runs/motiongen/bank_pick/v1/index.json")):
        ...     ep = run_agent_sort(rt, SortPolicyProvider(), seed=0, spawn_xy_yaw=sort_spawn_xy_yaw(pcfg))
        ...     out = (ep["agent"]["loop_status"], ep["steps"][0]["skill"])
        ... else:
        ...     out = ("done", "pick_side_table")
        >>> out
        ('done', 'pick_side_table')
    """
    from agentic_humanoids.agent.loop import AgentLoop
    from agentic_humanoids.agent.loop_config import load_loop_config
    from agentic_humanoids.orchestrator.agent_env import SkillToolEnv

    t0 = time.time()
    ac = rt.pcfg.sort.agent
    _, ws, p_start = _begin(rt, seed, spawn_xy_yaw, reset)
    rd = None if run_dir is None else Path(run_dir)
    lcfg = load_loop_config([*ac.loop_set, *(loop_set or [])])
    mp = agent_motion_prompt(rt.pcfg)  # wave6: the pick tool's motion_prompt argument (live generation only, by default)
    if ac.motion_prompt == "auto":
        mp = mp or lcfg.tools.motion_prompt  # a loop_set tools.motion_prompt=true still turns it on
    lcfg = lcfg.model_copy(update={"tools": lcfg.tools.model_copy(update={"notes": {**lcfg.tools.notes, **ac.notes},
                                                                          "motion_prompt": mp})})
    sp = rt.pcfg.sort.perception
    env = _FallGuardEnv(SkillToolEnv(rt, perceiver, run_dir=None if rd is None else rd / "calls", seed=seed, on_call=on_call,
                                     target_yaw=bool(perceiver is not None and sp.target_yaw), vlm=vlm,
                                     artifacts_dir=rd if perceiver is not None else None,
                                     hide_sim_container_verdict=bool(perceiver is not None and sp.hide_sim_container_verdict)))  # fmt: skip
    finals: list[dict[str, Any]] = []
    em = env.env.events
    if em is not None:  # wave6: the episode-end camera checks run (and emit) just before task_complete
        em.on_task_complete(lambda: finals.extend(env.env.final_checks()) if not env.fell else None)
    res = AgentLoop(provider, cfg=lcfg).run(instruction or ac.instruction, env)
    if em is None and not env.fell:
        finals.extend(env.env.final_checks())
    steps = [{"skill": c["skill_id"], "object_id": c["object_id"], "arguments": c["arguments"], "status": c["status"],
              "success": bool(c["ok"]), "failure_mode": c.get("failure_mode"), "error": c.get("error"),
              "error_reason": c.get("error_reason"), "hand": c.get("hand"),
              "hand_request": (c.get("arguments") or {}).get("hand"), "container_reason": c.get("container_reason"),
              "motion_prompt": (c.get("arguments") or {}).get("motion_prompt"), "motion": c.get("motion"),
              "target_source": c.get("target_source"), "target_error_mm": c.get("target_error_mm"),
              "metrics": {k: v for k, v in (c.get("metrics") or {}).items()
                                                                 if isinstance(v, (int, float, str, bool)) or v is None}}
             for c in env.env.calls]  # fmt: skip
    if rd is not None:
        rd.mkdir(parents=True, exist_ok=True)
        (rd / "loop.json").write_text(json.dumps(res.model_dump(mode="json"), indent=1, default=str))
    ep = _finish(rt, steps, env.fell, ws, p_start, [], t0,
                 lambda sres: agent_episode_failure(steps, sres, res.status, res.stop_reason))
    ep["motion_source"] = {"mode": rt.pcfg.motion_source.mode, "transport": rt.pcfg.motion_source.transport,
                           "fallback": rt.pcfg.motion_source.fallback, "motion_prompt_tool": bool(lcfg.tools.motion_prompt)}
    if perceiver is not None:
        ep["perception"] = str(getattr(perceiver, "tier", type(perceiver).__name__))
    ep["perception_calls"] = list(getattr(env.env, "perception_calls", []))
    if perceiver is not None:  # wave6 camera records (evaluation-only truth inside "evaluation" blocks)
        from agentic_humanoids.orchestrator.perception_loop import perceive_errors, summarize_checks

        checks = list(env.env.completion_checks)
        final_status = {o: v.get("status") for o, v in (ep["sort"].get("per_object") or {}).items()}
        for c in finals:  # also compare with the SortDetector's final verdict (after the settle hold)
            st = final_status.get(c["object_id"])
            gi = None if st is None else bool(st == "correct")
            c["evaluation_final"] = {"evaluation_only": True, "gt_status": st, "gt_inside": gi,
                                     "agree": None if (gi is None or c["inside"] is None) else bool(c["inside"] == gi)}  # fmt: skip
        ep["perception_traces"] = [{"call": i, "files": t.get("files"), "backend": t.get("backend"),
                                    "objects": [{k: o.get(k) for k in ("object_id", "pixel_centroid_uv", "median_depth_m", "estimate", "evaluation")}
                                                for o in t.get("objects", [])]} for i, t in enumerate(env.env.perception_traces)]  # fmt: skip
        ep["perceive_error_mm"] = perceive_errors(env.env.perception_traces)
        ep["completion_checks"] = [{k: c.get(k) for k in ("object_id", "container_id", "trigger", "verdict", "reason", "files",
                                                         "evaluation", "evaluation_final")} for c in checks]  # fmt: skip
        ep["completion_check_summary"] = summarize_checks(checks)
    ep["agent"] = {"provider": getattr(provider, "name", None), "model": getattr(provider, "model", None),
                   "instruction": instruction or ac.instruction, "loop_status": res.status, "stop_reason": res.stop_reason,
                   "summary": res.summary, "n_tool_calls": res.n_tool_calls, "n_failures": res.n_failures,
                   "tool_calls": [{"name": st.name, "arguments": st.arguments, "ok": st.result.ok, "error_code": st.result.error_code,
                                   "message": (st.result.message or "")[:300]} for st in res.steps]}  # fmt: skip
    return ep
