"""Plan one ``pick_stand`` step for the real G1, and offer the skill to the real agent.

``real.executor.RealPressExecutor`` hands a pick request to :func:`plan_pick_step`; ``real.plan.plan_instruction`` uses
:func:`driver_factory` when :func:`agentic_humanoids.real.pick.pick_offered` is true. Nothing here drives the robot.

``pick_stand`` is not in ``configs/skills.yaml``: the agent's entry is made here (:func:`agent_registry`), API-3's
request check passes through ``orchestrator.skill_executors`` (:func:`register_skill`), and the motion comes from the
bank path of API-1 called directly (:func:`bank_pick_motion`: ``motiongen.cache.bank_generate`` on the ``pick_stand``
entries built by ``scripts/real/build_dc_pick_bank.py``, with the pick IK that carries the correction through the
lift). ``motiongen.api.generate_motion`` does not know the skill.

Example:
    >>> from agentic_humanoids.real.config import load_real_config
    >>> cfg = load_real_config(overrides={"pick": {"enabled": True}, "gripper": {"enabled": True}, "walk": {"enabled": False}})
    >>> agent_registry(cfg).enabled_ids()
    ['press_button_stand', 'pick_stand']
    >>> agent_registry(load_real_config(overrides={"gripper": {"enabled": False}, "walk": {"enabled": False}})).enabled_ids()
    ['press_button_stand']
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.real.config import REPO_ROOT, RealConfig
from agentic_humanoids.real.pick import (
    export_pick,
    grasp_center,
    grasp_geometry,
    hand_schedule,
    pick_offered,
    wrist_pose,
)
from agentic_humanoids.schemas import ExecutionResult, Provenance, SkillRequest, Timings

__all__ = ["agent_registry", "driver_factory", "register_skill", "contact_rotation", "bank_pick_motion", "plan_pick_step"]

_MIRROR = np.diag([1.0, -1.0, 1.0])
_NOTE = ("planned + exported only; the fingers are not simulated (the sim gate checks the arm) and the held object is "
         "not part of the table check; run it on the robot with scripts/real/g1_task.sh (docs/real_robot.md)")


def agent_registry(cfg: RealConfig) -> Any:
    """``real.runtime.agent_registry`` plus the pick skill when :func:`~agentic_humanoids.real.pick.pick_offered`.

    The entry (any object class, ``pick.aliases``, effect ``holding($obj)``) exists only in this registry object.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> reg = agent_registry(load_real_config(overrides={"pick": {"enabled": True}, "gripper": {"enabled": True}}))
        >>> s = reg.get("pick_stand"); s.accepts_classes, s.effects, "grab" in s.aliases, s.executable
        (('*',), ('holding($obj)',), True, True)
    """
    from agentic_humanoids.agent.semantics import AgentRegistry, AgentSkill
    from agentic_humanoids.real.runtime import agent_registry as base_registry

    reg = base_registry(cfg)
    if not pick_offered(cfg):
        return reg
    p = cfg.pick
    skill = AgentSkill(skill_id=p.skill_id, description=p.description, status="experimental", in_registry=True,
                       accepts_classes=("*",), requires=("standing", "hand_free", "visible($obj)", "reachable($obj)"),
                       effects=("holding($obj)",), aliases=tuple(p.aliases), agent_enabled=True)  # fmt: skip
    return AgentRegistry({**reg.skills, p.skill_id: skill}, reg.profile, reg.source, reg.version, list(reg.warnings))


def register_skill(cfg: RealConfig) -> None:
    """Make API-3's request check accept ``pick.skill_id`` (``orchestrator.skill_executors``). The registered API-2
    executor only reports that the skill is planned by ``real.executor``: there is no simulator pick for it.

    Example:
        >>> from agentic_humanoids.orchestrator.execute_skill import validate_request
        >>> from agentic_humanoids.real.config import load_real_config
        >>> register_skill(load_real_config())
        >>> validate_request(SkillRequest(skill_id="pick_stand", target={"position": [0.4, -0.1, 0.95]}))
        ('pick_stand', None)
    """
    from agentic_humanoids.common.errors import invalid_request
    from agentic_humanoids.orchestrator.skill_executors import register_skill_executor

    def run(req: SkillRequest, runtime: Any, *, run_dir: Any = None) -> ExecutionResult:
        err = invalid_request(f"{req.skill_id} is planned for the real G1 only (real.plan.plan_instruction)", stage="real")
        return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="ERROR", error=err)

    def validate(req: SkillRequest) -> Any:
        return None if req.target is not None else invalid_request(f"{req.skill_id} needs a target", stage="request")

    register_skill_executor(cfg.pick.skill_id, run, validate)


def driver_factory(cfg: RealConfig) -> Any:
    """``real.runtime.driver_factory`` with :func:`agent_registry` (same providers, same keyword fallback), and
    :func:`register_skill` when the pick is offered.

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> cfg = load_real_config(overrides={"agent": {"provider": "mock"}, "pick": {"enabled": True},
        ...                                   "gripper": {"enabled": True}})
        >>> drv = driver_factory(cfg)(None)
        >>> drv.provider.name, "pick_stand" in drv.registry.enabled_ids(), "grab" in drv.provider.keywords["pick_stand"]
        ('mock', True, True)
    """
    from agentic_humanoids.agent import AgentDriver
    from agentic_humanoids.agent.llm.mock import MockProvider

    reg = agent_registry(cfg)
    if pick_offered(cfg):
        register_skill(cfg)
    mock = MockProvider.from_registry(reg)
    provider: Any = mock
    if cfg.agent.provider == "claude_code":
        from agentic_humanoids.real.claude_agent import ClaudeCodeProvider

        a = cfg.agent
        provider = ClaudeCodeProvider(a.claude_command, a.claude_model, a.claude_timeout_s, reg.enabled_ids(), fallback=mock)

    def make(_agent_cfg: Any) -> Any:
        return AgentDriver(provider, registry=reg)

    make.provider = provider  # type: ignore[attr-defined]
    return make


def contact_rotation(point: Any, side: str, cfg: RealConfig, bank_skill: str | None = None) -> tuple[np.ndarray, dict[str, Any]] | None:
    """Wrist rotation (motion frame) at the contact frame of the bank clip nearest to hand position ``point``, from FK
    of that clip; mirrored for the left arm (the bank is right-handed). None when the bank has no pick entries.
    ``bank_skill``: the bank skill id to look under (default ``pick.skill_id``).

    Example (needs the pick entries, ``scripts/real/build_dc_pick_bank.py``)::

        R, entry = contact_rotation([0.33, -0.15, 0.97], "right", cfg)      # R is within 2.5 deg of the identity
    """
    from agentic_humanoids.motiongen.cache import MotionBank
    from agentic_humanoids.motiongen.config import load_config

    bank = MotionBank.from_config(load_config(dict(cfg.executor.motiongen_overrides)))
    p = np.asarray(point, float)
    hit = bank.nearest(bank_skill or cfg.pick.skill_id, _MIRROR @ p if side == "left" else p)
    if hit is None:
        return None
    m = bank.load(hit[0])
    c = int(m.contact_frame or 0)
    R = wrist_pose(m.q[c], m.root_pos[c], m.root_quat[c], "right")[1]
    return (_MIRROR @ R @ _MIRROR if side == "left" else R), hit[0]


def bank_pick_motion(hand_target: Any, side: str, cfg: RealConfig, out_dir: str | Path, request_id: str = "pick",
                     seed: int | None = None, bank_skill: str | None = None, ik_fn: Any = None) -> Any:  # fmt: skip
    """API-1's ``bank_only`` path for the pick: nearest ``pick_stand`` bank clip -> pick arm IK onto ``hand_target``
    (rubber-hand origin, motion frame = ``robot_base`` with an identity pose; correction held through the rest and
    carried through the lift) -> mirrored for ``side == "left"`` -> validated. Returns a ``MotionResult`` (``FAILED``
    with a structured error, never an exception), written to ``<out_dir>/<request_id>/``. ``bank_skill`` / ``ik_fn``
    replace the bank skill id (``pick.skill_id``) and the arm IK (``real.pick_top`` gives the top grasp's).

    Example (needs the pick entries of the bank)::

        bank_pick_motion([0.33, -0.15, 0.97], "right", cfg, "runs/real/demo/step0/api1").state.value     # 'SUCCEEDED'
    """
    from agentic_humanoids.common.errors import AHError, from_exception, make_error
    from agentic_humanoids.motiongen.api import check_reachability, config_hash, resolve_target
    from agentic_humanoids.motiongen.blas import limit_blas_threads
    from agentic_humanoids.motiongen.cache import bank_generate
    from agentic_humanoids.motiongen.config import load_config, resolve_path
    from agentic_humanoids.motiongen.pick.ik_carry import correct_pick_motion
    from agentic_humanoids.schemas.api import JobState, MotionRequest, MotionResult

    t0 = time.time()
    sid = cfg.pick.skill_id
    prov = Provenance(skill_id=sid, seed=seed, extra={"variant": "stand", "arm": side, "mirrored": side == "left",
                                                      "mode": "bank_only", "source": "none"})  # fmt: skip

    def fail(err: Any) -> Any:
        return MotionResult(request_id=request_id, state=JobState.FAILED, error=err,
                            timings=Timings(total_s=time.time() - t0), provenance=prov)  # fmt: skip

    try:
        mcfg = load_config(dict(cfg.executor.motiongen_overrides))
        g = mcfg["generation"]
        req = MotionRequest(request_id=request_id, skill_id=sid, seed=seed, end_effector=f"{side}_rubber_hand",
                            target={"position": [float(v) for v in hand_target], "frame": "robot_base",
                                    "frame_pose_world": {"pos": [0.0, 0.0, 0.0], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]}},
                            options={"mode": "bank_only", "out_dir": str(out_dir)})  # fmt: skip
        rt = resolve_target(req)
        prov.config_hash = config_hash(mcfg)
        prov.extra.update(target_robot_base=rt.target_rb.tolist(), target_world=rt.target_world.tolist())
        reach = check_reachability("stand", rt.target_rb, rt.side, mcfg) if g["check_reachability"] else {"reason": "off"}
        prov.extra["reachability"] = reach
        if not reach.get("reachable", True):
            return fail(make_error("TARGET_UNREACHABLE", f"hand target {np.round(rt.target_rb, 3).tolist()} (robot_base) "
                                   f"is outside the {rt.side} arm workspace ({reach['reason']})", stage="reachability",
                                   detail={"reason": reach["reason"], "margin_m": reach.get("margin_m"), "arm": rt.side}))  # fmt: skip
        with limit_blas_threads(int(g.get("blas_threads", 1))):
            return bank_generate(req, rt, "stand", mcfg, prov, resolve_path(str(out_dir)) / request_id, t0,
                                 bank_skill=bank_skill or sid, ik_fn=ik_fn or (lambda m, tp: correct_pick_motion(m, tp)))  # fmt: skip
    except AHError as exc:
        return fail(exc.info)
    except Exception as exc:  # noqa: BLE001 - boundary: a structured error, never a bare exception
        info = from_exception(exc, stage="generate")
        return fail(make_error("GENERATION_FAILED", info.message[:500], stage="generate",
                               detail={"exception": type(exc).__name__}))  # fmt: skip


def _error(ex: Any, req: SkillRequest, code: str, msg: str, t0: float, detail: dict | None = None, **extra: Any) -> ExecutionResult:
    from agentic_humanoids.common.errors import make_error

    ex.last = {"status": "ERROR", "error": msg, **extra}
    return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="ERROR",
                           error=make_error(code, msg, stage="real", detail=detail or {}),
                           timings=Timings(total_s=time.time() - t0),
                           provenance=Provenance(skill_id=req.skill_id, extra={"executed_on_robot": False, **extra}))  # fmt: skip


def plan_pick_step(ex: Any, req: SkillRequest, k: int, t0: float) -> ExecutionResult:
    """Plan, export and check one pick for ``req.object_id``; ``ex`` is the ``RealPressExecutor`` (perceiver, config,
    run folder, writer, planned walk). Writes ``<out_dir>/step<k>/``: ``plan.json``, ``sonic_arrays.npz``,
    ``reference/<pick.motion_name>/`` (with a writer) and ``hand_schedule.json``.

    Steps: object box (as for a press) -> arm by the object's side -> wrist orientation at the contact frame from the
    nearest bank clip -> :func:`~agentic_humanoids.real.pick.grasp_geometry` (refusals: too wide, too low; then
    :func:`~agentic_humanoids.real.pick_top.top_variant` tries the grasp from above, and ``plan.json`` ``grasp.variant``
    / ``variant_why`` say which one is planned) ->
    :func:`bank_pick_motion` -> :func:`~agentic_humanoids.real.pick.export_pick` (lift, way back, dwell; checks with
    the hand envelopes and the object's bottom) -> schedule. The plan is repeated, at most ``pick.refine_iters``
    times: with the hand target moved by the error while the grasp centre of the planned motion (FK at its contact
    frame) is more than ``pick.grasp_tol_m`` from the grasp point, then with the grasp point raised by the shortfall
    (at most ``pick.max_approach_raise_m`` in all, never above the object's top margin) when the hand comes closer to
    the table than allowed on its way in.

    Example (needs the pick entries of the bank)::

        res = plan_pick_step(executor, SkillRequest(skill_id="pick_stand", object_id="box_1", target=...), 0, time.time())
        res.status.value, res.provenance.extra["plan"]["hand_schedule"]["actions"][0]["action"]   # ('SUCCEEDED', 'grasp')
    """
    from agentic_humanoids.adapter.fk import effector_pos
    from agentic_humanoids.common.errors import make_error
    from agentic_humanoids.motiongen.mirror import side_for_y
    from agentic_humanoids.real.executor import press_geometry
    from agentic_humanoids.real.export import write_reference_folder
    from agentic_humanoids.real.pick_top import check_top_grasp, top_variant
    from agentic_humanoids.schemas.motion import load_npz

    cfg, p = ex.cfg, ex.cfg.pick
    res_tt = getattr(ex.perceiver, "last_result", None)
    tgt = None if res_tt is None else res_tt.targets.get(req.object_id or "")
    if tgt is None:
        return _error(ex, req, "PERCEPTION_FAILED", f"no tabletop target for object {req.object_id!r}", t0)
    box = press_geometry(ex.perceiver, tgt, cfg, ex.walked_xy)  # centre / extents / near face, after any planned walk
    center, ext = box["center"], box["extents"]
    from agentic_humanoids.real.pick_bimanual import two_hands_wanted

    if two_hands_wanted(ext, tgt.yaw_rad, cfg):  # too wide for one hand: both hands (real.pick_bimanual_step)
        from agentic_humanoids.real.pick_bimanual_step import plan_bimanual_step

        return plan_bimanual_step(ex, req, k, t0, tgt, box)
    side = side_for_y(float(center[1]))
    step_dir = ex.out_dir / f"step{k}"
    plan: dict[str, Any] = {
        "frame": "motion (feet-anchored world, z = 0 at the soles)", "skill_id": req.skill_id, "object_id": tgt.object_id,
        "box_center": center.round(4).tolist(), "box_yaw_rad": tgt.yaw_rad, "box_extents_m": ext,
        "box_top_z_m": round(float(tgt.top_z), 4), "table_z_m": round(float(tgt.table_z), 4),
        "pelvis_xy_from_feet_m": ex.perceiver.frame.extra.get("robot", {}).get("pelvis_xy_from_feet_m"),
        "after_walk_m": [round(float(v), 4) for v in ex.walked_xy] if ex.walks else None}  # fmt: skip
    rot = contact_rotation(center, side, cfg)
    if rot is None:
        return _error(ex, req, "GENERATION_FAILED", f"the motion bank has no {p.skill_id} entries "
                      "(scripts/real/build_dc_pick_bank.py)", t0, {"reason": "bank_miss"}, plan=plan)  # fmt: skip
    geo = grasp_geometry(center, tgt.yaw_rad, ext, float(tgt.top_z), plan["table_z_m"], rot[0], cfg, side)
    rot = contact_rotation(geo["hand_target"], side, cfg) or rot  # the clip nearest to the hand target itself
    geo = grasp_geometry(center, tgt.yaw_rad, ext, float(tgt.top_z), plan["table_z_m"], rot[0], cfg, side)
    var = top_variant(geo, center, tgt.yaw_rad, ext, float(tgt.top_z), plan["table_z_m"], side, cfg, tgt.class_name,
                      float(box["press_point"][0]))  # fmt: skip
    if var["variant"] == "top":  # the side grasp refuses the object and the top grasp fits (real.pick_top)
        cfg, p, rot, geo = var["cfg"], var["cfg"].pick, var["rot"], var["geo"]
    elif var["variant"] is None:  # both refuse it
        geo = {**geo, "error": var["error"]}
    gp, hand = geo["grasp_point"], geo["hand_target"]
    plan.update(grasp_point=gp.round(4).tolist(), hand_target=hand.round(4).tolist(),
                grasp={"arm": side, "center_offset_wrist_m": list(cfg.gripper.grasp_center_offset_m),
                       "wrist_rotation_at_contact": np.round(rot[0], 4).tolist(), "rotation_from_clip": rot[1]["id"],
                       "width_m": geo["width_m"], "max_width_m": cfg.gripper.max_grasp_width_m,
                       "min_grasp_z_m": geo["min_grasp_z_m"], "raised_m": geo["raised_m"], **var["record"]})  # fmt: skip
    step_dir.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        (step_dir / "plan.json").write_text(json.dumps(plan, indent=1, default=str))

    if geo["error"] is not None:
        save()
        return _error(ex, req, "INVALID_REQUEST", geo["error"]["message"], t0,
                      {"reason": geo["error"]["reason"], "width_m": geo["width_m"]}, plan=plan)  # fmt: skip
    yaw = float(tgt.yaw_rad or 0.0)
    ax, ay = np.array([np.cos(yaw), np.sin(yaw), 0.0]) * ext[0] / 2, np.array([-np.sin(yaw), np.cos(yaw), 0.0]) * ext[1] / 2
    bottom = [np.array([center[0], center[1], plan["table_z_m"]]) + sx * ax + sy * ay for sx in (-1, 1) for sy in (-1, 1)]
    gen_s, tries, raised, mres = 0.0, [], 0.0, None
    for it in range(p.refine_iters + 1):
        t1 = time.time()
        mres = bank_pick_motion(hand, side, cfg, step_dir / "api1", f"{req.request_id}-api1" + (f"-r{it}" if it else ""), req.seed,
                                **var.get("bank", {}))  # fmt: skip
        gen_s += time.time() - t1
        if mres.state.value != "SUCCEEDED":
            break
        mp = Path(mres.motion_path)
        motion = load_npz(mp if mp.is_absolute() else REPO_ROOT / mp)
        c = int(motion.contact_frame)
        err = gp - grasp_center(motion.q[c], motion.root_pos[c], motion.root_quat[c], cfg, side)
        arrays, info, safety = export_pick(motion, cfg, plan["table_z_m"], float(box["press_point"][0]), side, bottom)
        clr = safety["metrics"].get("min_hand_table_clearance_m")
        tries.append({"grasp_point": np.round(gp, 4).tolist(), "hand_target": np.round(hand, 4).tolist(),
                      "grasp_center_err_m": round(float(np.linalg.norm(err)), 4), "min_hand_table_clearance_m": clr})  # fmt: skip
        dz = 0.0 if clr is None or clr >= cfg.gripper.table_clearance_m else cfg.gripper.table_clearance_m - clr + p.table_margin_m
        if it == p.refine_iters:
            break
        if np.linalg.norm(err) > p.grasp_tol_m:  # the IK left the grasp centre off the grasp point: aim the difference
            hand = hand + err
        elif 0.0 < dz <= p.max_approach_raise_m - raised and gp[2] + dz <= float(tgt.top_z) - p.top_margin_m:
            gp, hand, raised = gp + [0.0, 0.0, dz], hand + [0.0, 0.0, dz], raised + dz  # the approach dips: grasp higher
        else:
            break
    plan.update(grasp_point=np.round(gp, 4).tolist(), hand_target=np.round(hand, 4).tolist())
    plan["grasp"].update(approach_raise_m=round(raised, 4), plans=tries)
    plan["api1"] = {"state": mres.state.value, "motion_path": mres.motion_path,
                    "error": None if mres.error is None else mres.error.model_dump(mode="json"),
                    **{k_: mres.provenance.extra.get(k_) for k_ in ("bank_entry", "bank_distance_m", "ik", "arm")}}  # fmt: skip
    if mres.state.value != "SUCCEEDED":
        save()
        code = mres.error.code.value if mres.error else "GENERATION_FAILED"
        return _error(ex, req, code, f"API-1 bank: {mres.error.message if mres.error else mres.state.value}", t0, plan=plan)
    ref_dir = step_dir / "reference"
    np.savez(step_dir / "sonic_arrays.npz", **arrays)
    folder = write_reference_folder(arrays, ref_dir, p.motion_name, ex.writer) if ex.writer else None
    gf, pf = info["grasp_frame"], info["press_frame"]
    q, rp, rq = info["q_mj"], info["root_pos"], info["root_quat"]
    hand_plan = effector_pos(q, rp, rq, f"{side}_rubber_hand")
    plan["export"] = {k_: v for k_, v in info.items() if k_ not in ("q_mj", "root_pos", "root_quat")}
    plan["export"]["hand_at_press"] = np.round(hand_plan[pf], 4).tolist()
    gc = grasp_center(q[gf], rp[gf], rq[gf], cfg, side)  # where the exported motion holds the hand while it closes
    off = float(np.linalg.norm(gp - gc))
    plan["export"]["grasp_center_at_grasp"] = np.round(gc, 4).tolist()
    plan["export"]["reference_dir"] = None if folder is None else str(ref_dir)
    if off > p.grasp_tol_m:
        safety["failures"].append(f"grasp centre {off:.3f} m from the grasp point after {len(tries)} plans "
                                  f"(> pick.grasp_tol_m {p.grasp_tol_m})")  # fmt: skip
        safety["passed"] = False
    if var["variant"] == "top":  # margins of the exported pose the hand closes in; under pick_top's minimums it fails
        plan["grasp"]["top"]["margins_at_grasp"] = check_top_grasp(var, q[:gf + 1], rp[:gf + 1], rq[:gf + 1], safety)
    plan["safety"] = safety
    sched = hand_schedule(info, side, cfg, var.get("grasp_type"))
    (step_dir / "hand_schedule.json").write_text(json.dumps(sched, indent=1))
    plan["hand_schedule"] = sched
    plan["hand_schedule_file"] = "hand_schedule.json"
    save()
    ex.last = {"status": "SUCCEEDED" if safety["passed"] else "ABORTED", "step_dir": str(step_dir), **plan}
    extra = {"executed_on_robot": False, "plan": plan, "step_dir": str(step_dir), "note": _NOTE}
    met = {"duration_s": info["duration_s"], "max_joint_speed_rad_s": safety["metrics"]["max_joint_speed_rad_s"],
           "ee_err_plan_mm": float(1000 * np.linalg.norm(hand_plan[pf] - hand)),
           "grasp_center_err_mm": 1000 * off}  # fmt: skip
    tim = Timings(generation_s=gen_s, total_s=time.time() - t0)
    if not safety["passed"]:
        return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="ABORTED", metrics=met,
                               motion_path=mres.motion_path, run_dir=str(step_dir), timings=tim,
                               error=make_error("NO_FEASIBLE_CANDIDATE", "exported motion failed the gantry checks: " + "; ".join(safety["failures"])[:500], stage="real"),
                               provenance=Provenance(skill_id=req.skill_id, extra=extra))  # fmt: skip
    return ExecutionResult(request_id=req.request_id, skill_id=req.skill_id, status="SUCCEEDED", metrics=met,
                           motion_path=mres.motion_path, run_dir=str(step_dir), timings=tim,
                           provenance=Provenance(skill_id=req.skill_id, extra=extra))  # fmt: skip
