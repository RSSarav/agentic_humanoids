"""Instruction + one real capture -> API-3 ``execute_instruction`` -> checked SONIC reference folder (nothing is executed).

Example:
    >>> from agentic_humanoids.real.capture import synthetic_capture
    >>> from agentic_humanoids.real.config import load_real_config
    >>> r = check_robot_state({"pelvis_height_m": 0.778, "tilt_deg": 1.0}, load_real_config())
    >>> r
    []
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentic_humanoids.real.capture import Capture
from agentic_humanoids.real.config import RealConfig

__all__ = ["check_robot_state", "plan_instruction"]


def check_robot_state(diag: dict[str, Any], cfg: RealConfig) -> list[str]:
    """Problems with the captured robot state (empty list = fine).

    Example:
        >>> from agentic_humanoids.real.config import load_real_config
        >>> check_robot_state({"pelvis_height_m": 0.4, "tilt_deg": 30.0}, load_real_config())[0][:22]
        'pelvis height 0.400 m '
    """
    r, out = cfg.robot, []
    h, tilt = float(diag.get("pelvis_height_m", 0.0)), float(diag.get("tilt_deg", 0.0))
    if not r.min_pelvis_height_m <= h <= r.max_pelvis_height_m:
        out.append(f"pelvis height {h:.3f} m outside [{r.min_pelvis_height_m}, {r.max_pelvis_height_m}] (feet on the floor?)")
    if tilt > r.max_tilt_deg:
        out.append(f"torso tilt {tilt:.1f} deg > {r.max_tilt_deg} deg")
    dz = float(diag.get("feet_height_diff_m", 0.0))
    if dz > r.max_feet_height_diff_m:
        out.append(f"one sole is {dz:.3f} m higher than the other (> {r.max_feet_height_diff_m}): both feet flat on the floor?")
    return out


def plan_instruction(instruction: str, capture: Capture, cfg: RealConfig, out_dir: str | Path,
                     writer: Any = None, events: Any = None) -> tuple[Any, dict[str, Any]]:  # fmt: skip
    """Run API-3 on the real runtime; returns ``(TaskResult, summary)`` and writes ``<out_dir>/summary.json``.

    ``summary`` holds ``ready`` (a checked folder exists), ``reference_dir``, the plan numbers and any problems.
    ``events``: a :class:`~agentic_humanoids.real.live_events.RealRunEvents` (the live real-robot UI): perception,
    the agent's decision and every step are then emitted as UI events while they run; None (default) emits nothing.

    Example (needs the bank, see ``scripts/real/build_dc_stand_bank.py``)::

        res, s = plan_instruction("touch the orange box", synthetic_capture(), cfg, "runs/real/demo", writer)
        res.status.value, s["ready"]          # ('SUCCEEDED', True)
    """
    from agentic_humanoids.orchestrator.execute_instruction import InstructionRuntime, execute_instruction
    from agentic_humanoids.real.executor import RealPressExecutor
    from agentic_humanoids.real.runtime import RealRobot, RealTabletopPerceiver, driver_factory, rewrite_instruction

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    perceiver = RealTabletopPerceiver(capture, cfg)
    diag = dict(perceiver.frame.extra.get("robot", {}))
    problems = check_robot_state(diag, cfg)
    text = rewrite_instruction(instruction, cfg, next(iter(cfg.perception.objects), "box"))
    executor = RealPressExecutor(perceiver, cfg, out, writer)
    df = driver_factory(cfg)
    if cfg.pick.enabled and cfg.gripper.enabled:  # hands mounted: the agent may also choose the pick (real.pick_step)
        from agentic_humanoids.real.pick_step import driver_factory as pick_driver_factory

        df = pick_driver_factory(cfg)
    if cfg.gripper.enabled and cfg.gripper.hand_skills:  # ... and close_hand / open_hand (real.hand_step)
        from agentic_humanoids.real.hand_step import driver_factory as hand_driver_factory

        df = hand_driver_factory(cfg)
        if cfg.gripper.dc_policy_skills:  # ... and DreamControl's shipped policies (real.dc_policy_step)
            from agentic_humanoids.real.dc_policy_step import driver_factory as dc_driver_factory

            df = dc_driver_factory(cfg)
        executor.hand_context = {"instruction": text, "provider": df.provider}
    if cfg.agent.motion_prompt:  # the agent may write the text of the generated press (real.motion_prompt)
        from agentic_humanoids.real.motion_prompt import with_motion_prompt

        df = with_motion_prompt(df, cfg)
    from agentic_humanoids.real.claude_agent import attach_sensors

    sensor_calls = attach_sensors(df.provider, capture, cfg, out)  # Claude may read the robot's sensors first
    run_step: Any = executor
    if events is not None:  # live UI: the same calls, each one also written to events.jsonl (real.live_events)
        events.instrument_perceiver(perceiver)
        events.instrument_provider(df, sensor_calls)  # its read_sensor readings become sensor_call cards
        run_step = events.instrument_executor(executor)
    rt = InstructionRuntime(perceiver=perceiver, executor=run_step, sim=RealRobot(perceiver.frame.robot.pelvis_w),
                            driver_factory=df, runs_dir=out / "api3")  # fmt: skip
    res = execute_instruction(text, None, rt, {"case_id": "real", "perception_tier": "real"})
    tab = perceiver.last_result
    summary = {
        "instruction": instruction, "instruction_used": text, "status": res.status.value,
        "agent": dict(getattr(df.provider, "last_info", None) or {"provider": getattr(df.provider, "name", "?")}),
        "decisions": [d.model_dump(mode="json") if hasattr(d, "model_dump") else d for d in res.decisions],
        "errors": [f"{e.code.value}: {e.message}" for e in res.errors],
        "robot_state": diag, "robot_problems": problems,
        "perception": None if tab is None else {
            "table_z_m": None if tab.table is None else round(float(tab.table.height_m), 4),
            "objects": [o.model_dump(mode="json") for o in tab.scene_graph.objects],
            "notes": [e.message for e in tab.errors]},
        "plan": {k: v for k, v in executor.last.items() if k != "status"},
        "walk": list(executor.walks),
        "reachability": dict(getattr(perceiver, "reach", {}) or {}),
        "sensor_calls": sensor_calls,
    }  # fmt: skip
    ref = (executor.last.get("export") or {}).get("reference_dir")
    safe = bool((executor.last.get("safety") or {}).get("passed"))
    summary["reference_dir"] = ref
    summary["press_step"] = Path(executor.last["step_dir"]).name if executor.last.get("step_dir") else None
    # skill of the planned (non-walk) step, and the hand schedule a pick step wrote (relative to the run folder)
    summary["skill_id"] = next((d.get("skill_id") for d in reversed(summary["decisions"]) if isinstance(d, dict)
                                and d.get("skill_id") != cfg.walk.skill_id), None)  # fmt: skip
    sched = executor.last.get("hand_schedule_file") if summary["press_step"] else None
    summary["hand_schedule"] = f"{summary['press_step']}/{sched}" if sched else None
    summary["ready"] = bool(res.status.value == "SUCCEEDED" and ref and safe and not problems)
    if cfg.gripper.enabled and cfg.gripper.hand_skills:  # hand_steps; a hand-only plan is ready without a reference
        from agentic_humanoids.real.hand_step import summarize

        summarize(summary, executor, problems)
    if cfg.gripper.enabled and cfg.gripper.dc_policy_skills:
        from agentic_humanoids.real.dc_policy_step import summarize as dc_summarize

        dc_summarize(summary, executor)
    summary["check_image"] = str(_write_check_image(out / "perception_check.png", perceiver.frame, summary))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return res, summary


def _write_check_image(path: Path, frame: Any, summary: dict[str, Any]) -> Path:
    """``real.check_image`` for this plan: box outline / press / hand on the head-camera picture, numbers below."""
    from agentic_humanoids.real.check_image import save_check_image

    plan, per = dict(summary.get("plan") or {}), summary.get("perception") or {}
    off = plan.get("after_walk_m")  # a press planned after a walk is in the predicted stance: draw it where the camera saw it
    if off:
        for k in ("box_center", "press_point", "hand_target"):
            if plan.get(k) is not None:
                plan[k] = [plan[k][0] + off[0], plan[k][1] + off[1], *plan[k][2:]]
    objs = [f"{o['object_id']} {o.get('class_name')} at {o.get('centroid')}" for o in per.get("objects", [])]
    lines = [f"objects: {'; '.join(objs) or 'none'}   table z {per.get('table_z_m')} m",
             f"press {plan.get('press_point')}  hand {plan.get('hand_target')}  (m, x fwd, y left, z up from floor)",
             f"status {summary['status']}  ready {summary['ready']}"
             + "".join(f"  walk {w['displacement_m']} m" for w in summary.get("walk") or [])]
    return save_check_image(path, frame, plan, lines)
