"""``close_hand`` / ``open_hand`` as steps of a real-G1 plan: offered to the agent, planned by the real executor.

The two skills are the scripted hand actions of ``real.hand_skill_plan`` (grasp library ``configs/real/hand_grasps.yaml``,
robot tool ``scripts/real/robot/hand_skill.py``). ``real.plan.plan_instruction`` uses :func:`driver_factory` when
:func:`hand_skills_offered`; ``real.executor.RealPressExecutor`` hands a hand request to :func:`plan_hand_step`;
:func:`summarize` adds ``hand_steps`` to ``summary.json``. Nothing here drives the robot.

When a hand step runs (:func:`plan_hand_step` decides, the record says which):

* ``at_contact``: ``close_hand`` after a motion step that brings an open hand to the object (a step with a hand
  schedule: ``pick_stand``). The exported motion returns to the stand pose at its end, so the grasp is written into that
  step's ``hand_schedule.json`` at its contact frame (it replaces the step's own default grasp, which lets the agent
  choose hand and grasp type). ``open_hand`` after a motion whose schedule does not close that hand is merged the same way.
* ``now``: no motion step before it, or ``open_hand`` after a motion that closes that hand (let go once the motion has
  finished). The step carries the robot command; ``scripts/real/g1_task.sh run`` executes it.

``close_hand`` after a motion step without a hand schedule (``press_button_stand`` brings a closed fist to the box
face) is refused with reason ``NO_GRASP_MOTION``; ``close_hand`` at a contact with hands other than the motion's
with ``HAND_NOT_AT_OBJECT``. After a two-hand pick ``close_hand`` means both hands. When the motion's schedule already
names a grasp type (top grasp: ``tripod``, two-hand pick: ``clamp``), ``close_hand`` keeps it unless a type is asked for.

Hand and grasp type: ``hand=<left|right|both>`` / ``grasp=<type>`` in the agent step's ``rationale``, else the words
"left hand" / "right hand" / "both hands" and a grasp type name in the instruction, else the arm and grasp type of the
motion step, else ``real.grasp_library.select_grasp`` on the object's class and size.

Example:
    >>> from agentic_humanoids.real.config import load_real_config
    >>> cfg = load_real_config(overrides={"gripper": {"enabled": True}, "pick": {"enabled": True}, "walk": {"enabled": False}})
    >>> agent_registry(cfg).enabled_ids()
    ['press_button_stand', 'pick_stand', 'close_hand', 'open_hand']
    >>> hand_skills_offered(load_real_config(overrides={"gripper": {"enabled": False}}))
    False
"""

from __future__ import annotations

import json
import re
import shlex
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from agentic_humanoids.real.config import RealConfig
from agentic_humanoids.real.grasp_library import load_grasp_library
from agentic_humanoids.real.hand_skill_plan import (
    add_to_schedule,
    agent_skills,
    build_hand_step,
    hand_action_of,
    prompt_text,
)
from agentic_humanoids.schemas import ExecutionResult, Provenance, SkillRequest, Timings

__all__ = ["hand_skills_offered", "agent_registry", "register_skills", "agent_prompt", "driver_factory", "step_hints",
           "plan_hand_step", "summarize"]  # fmt: skip

_NOTE = ("planned only; the fingers are not simulated. at_contact: fired by the hand schedule while the motion plays; "
         "now: run by scripts/real/g1_task.sh run (docs/hand_skills.md)")
_HAND_WORDS = re.compile(r"\b(left|right|both)\s+hands?\b", re.I)
_KEY = re.compile(r"\b(hand|grasp)\s*=\s*([a-z_]+)", re.I)


def hand_skills_offered(cfg: RealConfig) -> bool:
    """The agent may choose ``close_hand`` / ``open_hand``: the hands are mounted and ``gripper.hand_skills`` is on.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> hand_skills_offered(load_real_config(overrides={"gripper": {"enabled": True, "hand_skills": False}}))
        False
    """
    return bool(cfg.gripper.enabled and cfg.gripper.hand_skills)


def agent_registry(cfg: RealConfig) -> Any:
    """``real.pick_step.agent_registry`` plus the two hand skills when :func:`hand_skills_offered`.

    ``close_hand`` requires only ``standing`` here, so it may follow a pick step (which already sets ``holding``).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> reg = agent_registry(load_real_config(overrides={"gripper": {"enabled": True}}))
        >>> reg.get("close_hand").requires, reg.get("open_hand").effects, "grip" in reg.get("close_hand").aliases
        (('standing',), ('hand_free',), True)
    """
    from agentic_humanoids.agent.semantics import AgentRegistry
    from agentic_humanoids.real.pick_step import agent_registry as base_registry

    reg = base_registry(cfg)
    if not hand_skills_offered(cfg):
        return reg
    lib = load_grasp_library()
    new = {s.skill_id: (replace(s, requires=("standing",)) if hand_action_of(s.skill_id, lib) == "grasp" else s)
           for s in agent_skills(lib)}  # fmt: skip
    return AgentRegistry({**reg.skills, **new}, reg.profile, reg.source, reg.version, list(reg.warnings))


def register_skills(cfg: RealConfig) -> None:
    """Make API-3's request check accept the two hand skill ids (``orchestrator.skill_executors``). The registered
    API-2 executor only reports that the skills are planned by ``real.executor``: no simulator moves fingers.

    Example:
        >>> from agentic_humanoids.orchestrator.execute_skill import validate_request
        >>> from agentic_humanoids.real.config import load_real_config
        >>> register_skills(load_real_config())
        >>> validate_request(SkillRequest(skill_id="close_hand", target={"position": [0.4, -0.1, 0.95]}))
        ('close_hand', None)
    """
    from agentic_humanoids.common.errors import invalid_request
    from agentic_humanoids.orchestrator.skill_executors import register_skill_executor

    def run(req: SkillRequest, runtime: Any, *, run_dir: Any = None) -> ExecutionResult:
        err = invalid_request(f"{req.skill_id} is planned for the real G1 only (real.plan.plan_instruction)", stage="real")
        return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="ERROR", error=err)

    sk = load_grasp_library().skill
    for sid in (sk.close_id, sk.open_id):
        register_skill_executor(sid, run, lambda req: None)


def agent_prompt(cfg: RealConfig) -> str:
    """What the LLM agent is told about the hand skills (added after the enabled-skill list).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> t = agent_prompt(load_real_config(overrides={"gripper": {"enabled": True}, "pick": {"enabled": True}}))
        >>> "pick_stand on the object, then close_hand on the same object" in t, 'hand=right grasp=pinch' in t
        (True, True)
    """
    from agentic_humanoids.real.pick import pick_offered

    lib = load_grasp_library()
    c, o = lib.skill.close_id, lib.skill.open_id
    lines = ["The Inspire hands are mounted. Hand skills (they move only the fingers):", prompt_text(lib),
             f"{c} and {o} need an object_id like every step: the object the hand is at, or is holding."]
    if pick_offered(cfg):
        p = cfg.pick.skill_id
        lines += [f"To pick an object up: {p} on the object, then {c} on the same object. The hand then closes at the "
                  f"moment the {p} motion has brought it to the object. {c} with no {p} before it closes the hand where "
                  f"it is now. {o} after a {p} lets go once the motion has finished."]
    lines += [f'To choose the hand or the grasp type, give that step "rationale": "hand=right grasp=pinch" (hand: left, '
              f"right or both; grasp: {', '.join(lib.grasps)}). Leave it out and the planner chooses from the object's size."]
    return "\n".join(lines)


def driver_factory(cfg: RealConfig, registry: Any = None, prompt_extra: str = "") -> Any:
    """``real.pick_step.driver_factory`` with :func:`agent_registry` (or ``registry``), :func:`register_skills` and,
    for the Claude provider, :func:`agent_prompt` followed by ``prompt_extra``.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config(overrides={"agent": {"provider": "mock"}, "gripper": {"enabled": True}})
        >>> drv = driver_factory(cfg)(None)
        >>> drv.provider.name, "close_hand" in drv.registry.enabled_ids(), "let go" in drv.provider.keywords["open_hand"]
        ('mock', True, True)
    """
    from agentic_humanoids.agent import AgentDriver
    from agentic_humanoids.agent.llm.mock import MockProvider
    from agentic_humanoids.real.pick import pick_offered
    from agentic_humanoids.real.pick_step import register_skill

    reg = registry or agent_registry(cfg)
    if pick_offered(cfg):
        register_skill(cfg)
    if hand_skills_offered(cfg):
        register_skills(cfg)
    mock = MockProvider.from_registry(reg)
    provider: Any = mock
    if cfg.agent.provider == "claude_code":
        from agentic_humanoids.real.claude_agent import ClaudeCodeProvider

        a = cfg.agent
        skills = reg.enabled_ids()
        text = "\n".join(t for t in (agent_prompt(cfg) if hand_skills_offered(cfg) else "", prompt_extra) if t)
        if text:  # the provider joins this list into its system prompt: ids, then the text about the extra skills
            skills = [", ".join(skills) + "\n" + text]
        provider = ClaudeCodeProvider(a.claude_command, a.claude_model, a.claude_timeout_s, skills, fallback=mock)

    def make(_agent_cfg: Any) -> Any:
        return AgentDriver(provider, registry=reg)

    make.provider = provider  # type: ignore[attr-defined]
    return make


def step_hints(skill_id: str, k: int, context: dict[str, Any] | None, grasps: Any = ()) -> dict[str, str]:
    """``{"hand": ..., "grasp": ...}`` asked for in step ``k``: ``hand=`` / ``grasp=`` in the agent's step rationale
    (``context["provider"].last_info["raw"]``), else "left hand" / "right hand" / "both hands" and a grasp type name
    (one of ``grasps``) in ``context["instruction"]``. Keys are absent when nothing was asked.

    Example:
        >>> step_hints("close_hand", 0, {"instruction": "pinch the cube with your left hand"}, ["power", "pinch"])
        {'hand': 'left', 'grasp': 'pinch'}
        >>> class P: last_info = {"raw": {"steps": [{"skill_id": "close_hand", "rationale": "hand=both grasp=clamp"}]}}
        >>> step_hints("close_hand", 0, {"instruction": "hold the tray", "provider": P}, ["clamp"])
        {'hand': 'both', 'grasp': 'clamp'}
        >>> step_hints("close_hand", 0, {"instruction": "grab the box on the left"}, ["power"])
        {}
    """
    ctx = context or {}
    out: dict[str, str] = {}
    text = str(ctx.get("instruction") or "")
    m = _HAND_WORDS.search(text)
    if m:
        out["hand"] = m.group(1).lower()
    named = [g for g in grasps if re.search(rf"\b{re.escape(g)}\b", text, re.I)]
    if len(named) == 1:
        out["grasp"] = named[0]
    raw = (getattr(ctx.get("provider"), "last_info", None) or {}).get("raw") or {}
    steps = raw.get("steps") or []
    if k < len(steps) and isinstance(steps[k], dict) and steps[k].get("skill_id") == skill_id:
        for key, val in _KEY.findall(str(steps[k].get("rationale") or "")):
            out[key.lower()] = val.lower()
    return out


def _result(req: SkillRequest, status: str, t0: float, step_dir: Path | None, rec: dict[str, Any], error: Any = None) -> ExecutionResult:
    return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status=status, error=error,
                           run_dir=None if step_dir is None else str(step_dir), timings=Timings(total_s=time.time() - t0),
                           provenance=Provenance(skill_id=req.skill_id, extra={"executed_on_robot": False, "hand_step": rec,
                                                                               "note": _NOTE}))  # fmt: skip


def plan_hand_step(ex: Any, req: SkillRequest, k: int, t0: float) -> ExecutionResult:
    """Plan one ``close_hand`` / ``open_hand`` step; ``ex`` is the ``RealPressExecutor``. Writes ``<out_dir>/step<k>/hand.json``
    (the step record) and, for an ``at_contact`` step, rewrites the preceding motion step's ``hand_schedule.json`` and
    the ``hand_schedule`` in its ``plan.json``. ``ex.last`` stays that of the motion step; the record is appended to
    ``ex.hand_steps``. See the module doc for ``now`` / ``at_contact`` and how hand and grasp type are chosen.

    Example (after a planned pick step)::

        res = plan_hand_step(executor, SkillRequest(skill_id="close_hand", object_id="box_1", target=...), 1, time.time())
        res.status.value, res.provenance.extra["hand_step"]["when"]          # ('SUCCEEDED', 'at_contact')
    """
    from agentic_humanoids.common.errors import make_error

    cfg = ex.cfg
    lib = load_grasp_library()
    action = hand_action_of(req.skill_id, lib)
    steps: list[dict[str, Any]] = ex.__dict__.setdefault("hand_steps", [])
    step_dir = ex.out_dir / f"step{k}"
    res_tt = getattr(ex.perceiver, "last_result", None)
    obj = None if res_tt is None else next((o for o in res_tt.scene_graph.objects if o.object_id == req.object_id), None)
    prev = ex.last if ex.last.get("status") == "SUCCEEDED" and ex.last.get("export") and ex.last.get("step_dir") else None
    sched = None if prev is None else prev.get("hand_schedule")
    arm = None if prev is None else (sched or {}).get("arm") or (prev.get("api1") or {}).get("arm")
    hints = step_hints(req.skill_id, k, getattr(ex, "hand_context", None), list(lib.grasps))
    if arm == "both":  # a two-hand motion: both hands unless one is asked for
        hints = {"hand": "both", **hints}
    if sched is not None and action == "grasp":  # the motion's own grasp type (top grasp, two-hand clamp) unless one is asked for
        own = {a_.get("grasp") for a_ in sched["actions"] if a_.get("action") == "grasp"}
        hints = {**({"grasp": own.pop()} if len(own) == 1 and None not in own else {}), **hints}
    kw = {"hand": hints.get("hand"), "grasp": hints.get("grasp"), "motion_arm": arm if arm in ("left", "right") else None,
          "object_id": req.object_id, "object_class": None if obj is None else obj.class_name,
          "extents_m": None if obj is None else list(obj.extents), "mounted": tuple(cfg.gripper.hands), "library": lib}  # fmt: skip

    def fail(error: Any, rec: dict[str, Any]) -> ExecutionResult:
        return _result(req, "ERROR", t0, None, rec, error)

    if prev is not None and sched is None and action == "grasp":
        msg = (f"{req.skill_id} after {prev.get('skill_id') or 'a press'}: that motion brings a closed fist to the object, "
               f"not an open hand; use {cfg.pick.skill_id} before {req.skill_id}")
        return fail(make_error("INVALID_REQUEST", msg, stage="real", detail={"reason": "NO_GRASP_MOTION"}), {"why": msg})
    when = "at_contact" if sched is not None else "now"
    step = build_hand_step(req.skill_id, when=when, **kw)
    if step.status == "READY" and when == "at_contact" and action == "release" and any(
            a.get("action") == "grasp" and a.get("hand") in step.hands for a in sched["actions"]):  # fmt: skip
        when, step = "now", build_hand_step(req.skill_id, when="now", **kw)  # the motion closes that hand: let go after it
    rec: dict[str, Any] = {"step": step_dir.name, "file": f"{step_dir.name}/hand.json", "hints": hints, "after_motion_step": None
                           if prev is None else Path(prev["step_dir"]).name, **step.model_dump(mode="json")}  # fmt: skip
    if step.status != "READY":
        return fail(step.error, rec)
    at = {"left": ["left"], "right": ["right"], "both": ["left", "right"]}.get(arm)
    if when == "at_contact" and action == "grasp" and at is not None and sorted(step.hands) != at:
        msg = (f"{req.skill_id} with {'both hands' if step.hand == 'both' else 'the ' + str(step.hand) + ' hand'}: the "
               f"motion before it brings {'both hands' if arm == 'both' else 'the ' + arm + ' hand'} to the object")
        return fail(make_error("INVALID_REQUEST", msg, stage="real", detail={"reason": "HAND_NOT_AT_OBJECT"}), rec)
    if when == "at_contact":
        frame = prev["export"].get("grasp_frame", prev["export"].get("press_frame"))
        try:
            new = add_to_schedule(sched, step, frame=int(frame))
        except Exception as e:  # noqa: BLE001 - AHError with the reason, or a contact frame that is missing
            err = getattr(e, "error", None) or make_error("INVALID_REQUEST", f"cannot add {req.skill_id} to the hand schedule: {e}",
                                                          stage="real", detail={"reason": "BAD_SCHEDULE"})  # fmt: skip
            return fail(err, rec)
        prev_dir = Path(prev["step_dir"])
        name = prev.get("hand_schedule_file") or "hand_schedule.json"
        (prev_dir / name).write_text(json.dumps(new, indent=1))
        pj = prev_dir / "plan.json"
        if pj.is_file():
            plan = json.loads(pj.read_text())
            plan["hand_schedule"] = new
            pj.write_text(json.dumps(plan, indent=1, default=str))
        prev["hand_schedule"], prev["hand_schedule_file"] = new, name
        rec.update(merged_into=f"{prev_dir.name}/{name}", contact_frame=int(frame), contact_t_s=round(int(frame) / new["fps"], 3))
    else:  # the run script adds --yes / --grasps / --config / --result
        kind = ["grasp", "--type", step.grasp_type] if action == "grasp" else ["release"]
        rec["command"] = shlex.join([*kind, "--hand", step.hand])
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / "hand.json").write_text(json.dumps(rec, indent=1, default=str))
    steps.append(rec)
    return _result(req, "SUCCEEDED", t0, step_dir, rec)


def summarize(summary: dict[str, Any], executor: Any, problems: list[str] | None = None) -> dict[str, Any]:
    """Add ``hand_steps`` (one record per planned hand step, in plan order) to a run ``summary``, in place. A plan with
    no motion step and at least one ``now`` hand step is ``ready`` when it succeeded and the robot state has no problems.
    With a motion step, ``skill_id`` stays that of the motion step.

    Example:
        >>> class E: hand_steps = [{"step": "step0", "file": "step0/hand.json", "when": "now", "skill_id": "close_hand",
        ...                         "command": "grasp --type power --hand right", "hands": ["right"], "grasp_type": "power"}]
        >>> s = summarize({"status": "SUCCEEDED", "reference_dir": None, "press_step": None, "ready": False}, E, [])
        >>> s["ready"], s["hand_steps"][0]["command"]
        (True, 'grasp --type power --hand right')
        >>> summarize({"status": "SUCCEEDED", "reference_dir": None, "press_step": None, "ready": False}, object(), [])["hand_steps"]
        []
    """
    keys = ("step", "file", "when", "skill_id", "command", "hands", "grasp_type", "merged_into", "contact_t_s", "why")
    recs = [{k_: r.get(k_) for k_ in keys} for r in getattr(executor, "hand_steps", None) or []]
    summary["hand_steps"] = recs
    hand_ids = {r["skill_id"] for r in recs}
    if summary.get("press_step") and summary.get("skill_id") in hand_ids:  # skill_id names the motion step, not the hand step
        ids = [d.get("skill_id") for d in summary.get("decisions") or [] if isinstance(d, dict)]
        summary["skill_id"] = next((i for i in reversed(ids) if i not in hand_ids), summary["skill_id"])
    if not summary.get("press_step") and not summary.get("reference_dir") and any(r["when"] == "now" for r in recs):
        summary["ready"] = bool(summary.get("status") == "SUCCEEDED" and not problems)
    return summary
