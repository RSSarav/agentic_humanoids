"""DreamControl's shipped task policies as steps of a real-G1 plan (``real.dc_policy``, ``configs/real/dc_policies.yaml``).

Off by default (``gripper.dc_policy_skills``). When on, the real agent is offered every policy whose simulation status
is ``works`` (today ``dc_pick_side_ub``: DreamControl's ``Pick_UB`` policy moves waist and arms, our Inspire driver
closes the hand). A step is **planned only**: :func:`plan_dc_policy_step` writes ``step<k>/dc_policy_step.json`` with
the target in the policy's frame, the problems and the command an operator runs on the robot. ``g1_task.sh`` does not
run it: the policy needs Unitree's built-in controller (``rt/arm_sdk``), which cannot run next to the SONIC deploy, so
a plan with such a step is never ``ready``. See ``docs/dc_policy_skills.md``.

Example:
    >>> from agentic_humanoids.real.config import load_real_config
    >>> on = {"gripper": {"enabled": True, "dc_policy_skills": True}, "walk": {"enabled": False}}
    >>> agent_registry(load_real_config(overrides=on)).enabled_ids()[-1], offered_ids()
    ('dc_pick_side_ub', ['dc_pick_side_ub'])
    >>> dc_skills_offered(load_real_config(overrides={"gripper": {"enabled": True}}))
    False
"""

from __future__ import annotations

import json
import time
from typing import Any

from agentic_humanoids.real.config import RealConfig
from agentic_humanoids.real.dc_policy import (
    load_dc_policies,
    make_policy_step,
    object_to_motion_target,
    real_blockers,
    real_command,
)
from agentic_humanoids.schemas import ExecutionResult, Provenance, SkillRequest, Timings

__all__ = ["dc_skills_offered", "offered_ids", "agent_registry", "register_skills", "agent_prompt", "driver_factory",
           "plan_dc_policy_step", "summarize"]  # fmt: skip

_NOTE = ("planned only; an operator runs the printed command on the robot with Unitree's built-in controller active "
         "(not the SONIC deploy); docs/dc_policy_skills.md")


def dc_skills_offered(cfg: RealConfig) -> bool:
    """The agent may choose a DreamControl policy skill: the hands are mounted and ``gripper.dc_policy_skills`` is on.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> dc_skills_offered(load_real_config(overrides={"gripper": {"enabled": False, "dc_policy_skills": True}}))
        False
    """
    return bool(cfg.gripper.enabled and cfg.gripper.dc_policy_skills)


def offered_ids() -> list[str]:
    """Policy skill ids whose simulation status is ``works``.

    Example:
        >>> offered_ids()
        ['dc_pick_side_ub']
    """
    return [k for k, p in load_dc_policies().policies.items() if p.status.sim == "works"]


def agent_registry(cfg: RealConfig) -> Any:
    """``real.hand_step.agent_registry`` plus the offered policy skills (alias: the id with spaces, "dreamcontrol pick").

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> reg = agent_registry(load_real_config(overrides={"gripper": {"enabled": True, "dc_policy_skills": True}}))
        >>> reg.get("dc_pick_side_ub").effects, reg.get("dc_pick_side_ub").aliases
        (('holding($obj)',), ('dreamcontrol pick', 'policy pick'))
    """
    from agentic_humanoids.agent.semantics import AgentRegistry, AgentSkill
    from agentic_humanoids.real.hand_step import agent_registry as base_registry

    reg = base_registry(cfg)
    if not dc_skills_offered(cfg):
        return reg
    dc = load_dc_policies()
    new = {}
    for sid in offered_ids():
        o = dc.policies[sid].object
        new[sid] = AgentSkill(
            skill_id=sid, description=f"DreamControl's {dc.policies[sid].checkpoint} policy picks an object ({o.shape}) "
            "and our hand driver closes the hand. Planned only: an operator starts it.", status="experimental",
            in_registry=True, accepts_classes=("*",), requires=("standing", "hand_free", "visible($obj)"),
            effects=("holding($obj)",), aliases=("dreamcontrol pick", "policy pick"), agent_enabled=True, deployment_only=True)  # fmt: skip
    return AgentRegistry({**reg.skills, **new}, reg.profile, reg.source, reg.version, list(reg.warnings))


def register_skills(cfg: RealConfig) -> None:
    """Make API-3's request check accept the offered policy skill ids (``orchestrator.skill_executors``).

    Example:
        >>> from agentic_humanoids.orchestrator.execute_skill import validate_request
        >>> from agentic_humanoids.real.config import load_real_config
        >>> register_skills(load_real_config())
        >>> validate_request(SkillRequest(skill_id="dc_pick_side_ub", target={"position": [0.4, -0.1, 0.95]}))
        ('dc_pick_side_ub', None)
    """
    from agentic_humanoids.common.errors import invalid_request
    from agentic_humanoids.orchestrator.skill_executors import register_skill_executor

    def run(req: SkillRequest, runtime: Any, *, run_dir: Any = None) -> ExecutionResult:
        err = invalid_request(f"{req.skill_id} is planned for the real G1 only (real.plan.plan_instruction)", stage="real")
        return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="ERROR", error=err)

    for sid in offered_ids():
        register_skill_executor(sid, run, lambda req: None)


def agent_prompt(cfg: RealConfig) -> str:
    """What the LLM agent is told about the policy skills ("" when they are not offered).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> "dc_pick_side_ub" in agent_prompt(load_real_config(overrides={"gripper": {"enabled": True, "dc_policy_skills": True}}))
        True
    """
    if not dc_skills_offered(cfg):
        return ""
    dc = load_dc_policies()
    lines = ["DreamControl policy skills (a trained policy moves the arms, the hand closes by itself; an operator starts "
             "them, so choose one only when the instruction asks for the DreamControl or policy pick):"]
    for sid in offered_ids():
        o = dc.policies[sid].object
        lines.append(f"{sid}(object_id): {o.shape}, about {' x '.join(str(v) for v in o.size_m)} m, on a support about "
                     f"{o.support_top_m} m high.")
    return "\n".join(lines)


def driver_factory(cfg: RealConfig) -> Any:
    """``real.hand_step.driver_factory`` with :func:`agent_registry`, :func:`register_skills` and :func:`agent_prompt`.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config(overrides={"agent": {"provider": "mock"}, "gripper": {"enabled": True, "dc_policy_skills": True}})
        >>> "policy pick" in driver_factory(cfg)(None).provider.keywords["dc_pick_side_ub"]
        True
    """
    from agentic_humanoids.real.hand_step import driver_factory as base_factory

    if dc_skills_offered(cfg):
        register_skills(cfg)
    return base_factory(cfg, registry=agent_registry(cfg), prompt_extra=agent_prompt(cfg))


def plan_dc_policy_step(ex: Any, req: SkillRequest, k: int, t0: float) -> ExecutionResult:
    """Plan one policy step for ``req.object_id``; ``ex`` is the ``RealPressExecutor``. Writes
    ``<out_dir>/step<k>/dc_policy_step.json``: the ``real.dc_policy.PolicyStep`` (target in the policy's frame from the
    object's centre, the table height and the measured pelvis height), ``real_blockers`` and ``operator_command``.
    The record is appended to ``ex.dc_policy_steps``; ``ex.last`` is not changed. A target outside what the policy was
    trained on is an ``ERROR`` with the problems.

    Example (with a perceived object)::

        res = plan_dc_policy_step(executor, SkillRequest(skill_id="dc_pick_side_ub", object_id="box_1", target=...), 0, time.time())
        res.provenance.extra["dc_policy_step"]["target_policy_m"]          # [0.4, -0.15, 0.293]
    """
    from agentic_humanoids.common.errors import make_error
    from agentic_humanoids.real.executor import press_geometry

    def result(status: str, rec: dict[str, Any], error: Any = None, run_dir: str | None = None) -> ExecutionResult:
        return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status=status, error=error, run_dir=run_dir,
                               timings=Timings(total_s=time.time() - t0),
                               provenance=Provenance(skill_id=req.skill_id, extra={"executed_on_robot": False,
                                                                                   "dc_policy_step": rec, "note": _NOTE}))  # fmt: skip

    steps: list[dict[str, Any]] = ex.__dict__.setdefault("dc_policy_steps", [])
    res_tt = getattr(ex.perceiver, "last_result", None)
    tgt = None if res_tt is None else res_tt.targets.get(req.object_id or "")
    if tgt is None:
        return result("ERROR", {}, make_error("PERCEPTION_FAILED", f"no tabletop target for object {req.object_id!r}", stage="real"))
    dc = load_dc_policies()
    policy = dc.policies[req.skill_id]
    center = press_geometry(ex.perceiver, tgt, ex.cfg, ex.walked_xy)["center"]
    robot = ex.perceiver.frame.extra.get("robot", {})
    target = object_to_motion_target(policy, (float(center[0]), float(center[1])), float(tgt.table_z))
    xy = robot.get("pelvis_xy_from_feet_m") or (0.0, 0.0)
    step = make_policy_step(dc, req.skill_id, target, pelvis_height_m=float(robot.get("pelvis_height_m", policy.target.base_height_m)),
                            pelvis_xy_m=(float(xy[0]), float(xy[1])))  # fmt: skip
    blockers = real_blockers(step)
    step_dir = ex.out_dir / f"step{k}"
    rec = {"step": step_dir.name, "file": f"{step_dir.name}/dc_policy_step.json", "object_id": tgt.object_id,
           "table_z_m": round(float(tgt.table_z), 4), "real_blockers": blockers,
           "operator_command": None if blockers else real_command(dc, step), **step.model_dump(mode="json")}  # fmt: skip
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / "dc_policy_step.json").write_text(json.dumps(rec, indent=1, default=str))
    if not step.ok:
        msg = f"{req.skill_id} cannot take {tgt.object_id}: " + "; ".join(step.problems)
        return result("ERROR", rec, make_error("TARGET_UNREACHABLE", msg[:500], stage="real", detail={"problems": step.problems}),
                      str(step_dir))  # fmt: skip
    steps.append(rec)
    return result("SUCCEEDED", rec, run_dir=str(step_dir))


def summarize(summary: dict[str, Any], executor: Any) -> dict[str, Any]:
    """Add ``dc_policy_steps`` to a run ``summary``, in place. A plan with such a step is never ``ready``: nothing in
    ``g1_task.sh`` runs a policy.

    Example:
        >>> class E: dc_policy_steps = [{"step": "step0", "file": "step0/dc_policy_step.json", "skill_id": "dc_pick_side_ub",
        ...                              "target_policy_m": [0.4, -0.15, 0.293], "operator_command": "cd ...", "real_blockers": []}]
        >>> s = summarize({"ready": True}, E)
        >>> s["ready"], s["dc_policy_steps"][0]["skill_id"]
        (False, 'dc_pick_side_ub')
    """
    keys = ("step", "file", "skill_id", "object_id", "target_policy_m", "operator_command", "real_blockers")
    recs = [{k_: r.get(k_) for k_ in keys} for r in getattr(executor, "dc_policy_steps", None) or []]
    summary["dc_policy_steps"] = recs
    if recs:
        summary["ready"] = False
    return summary
