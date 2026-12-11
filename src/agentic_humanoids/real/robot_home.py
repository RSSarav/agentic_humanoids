"""The live UI's **Home** button: put the real G1 in its default position, standing straight at the SONIC planner's
default height (IDLE, mode 0, ``real.bringup.standing_height_m`` = 0.789 m) with both Inspire hands fully open.

``scripts/real/ui_run.py --home`` runs (``asyncio``, over the run's
:class:`~agentic_humanoids.real.robot_link.RobotLink`), one chat card per step:

1. ``controller`` (read-only): :func:`~agentic_humanoids.real.robot_init.check_controller`: a ``g1_deploy_onnx_``
   controller runs in walk mode. Home does not start one: if it is not running the card says so plainly ("press Init")
   and nothing is sent;
2. ONE **approval card** "Home: stand straight + open both hands" (``always=True``, ``details["moves_robot"]``: shown
   whatever the approval mode); nothing moves until Approve, a rejection ends the run;
3. ``stand``: :func:`home_stand_command` = ``sonic_planner.py release`` (stops a detached squat ``hold`` process; a no-op
   without one) ``&& sonic_planner.py idle`` (1 s of IDLE at the default height, keeping the facing in the planner state
   file); the same commands the task loop uses after a DreamControl stream (``taskloop.motion.transport``). Then the
   measured pelvis height (``pelvis_height``: one read-only ``rt/lowstate`` capture, foot-sole FK of
   ``real.capture.pelvis_pose_from_state``) is put on the card next to the 0.789 m target, when it can be read;
4. ``hands``: both hands opened (:mod:`agentic_humanoids.real.hand_open`; ``ctx.open_hands``); the card lists each
   hand's measured angles (1000 = open).

The first failed or rejected step stops the rest. Dry run: every step is skipped, no card asks, nothing is sent.

Example (dry run):
    >>> import asyncio, tempfile
    >>> from agentic_humanoids.common.events import EventEmitter
    >>> d = Path(tempfile.mkdtemp()); ctx = BringupContext(EventEmitter.for_run(d, "home"), {}, d, dry_run=True)
    >>> async def never(*a, **k): raise AssertionError("no approval in a dry run")
    >>> r = asyncio.run(run_home_steps(ctx, None, never))
    >>> [(s["step"], s["status"]) for s in r["steps"]], r["ok"]
    ([('controller', 'skipped'), ('stand', 'skipped'), ('hands', 'skipped')], True)
"""

from __future__ import annotations

import shlex
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from agentic_humanoids.real.bringup_config import BringupConfig
from agentic_humanoids.real.robot_init import Ask, BringupContext, StepFailed, check_controller, hands_open_step, run_step
from agentic_humanoids.real.robot_link import RobotLink

__all__ = ["HOME_TITLE", "home_stand_command", "pelvis_height_from_lowstate", "run_home_steps", "PelvisHeight"]

#: the one approval card's title
HOME_TITLE = "Home: stand straight + open both hands"

#: ``() -> (pelvis height in m or None, note)``: the measured height after the stand (injected by the run)
PelvisHeight = Callable[[], Awaitable[tuple[float | None, str]]]


def home_stand_command(hosts: dict[str, str], cfg: BringupConfig | None = None) -> str:
    """The stand-straight robot command: ``sonic_planner.py release && sonic_planner.py idle`` (``$AH_ROBOT_DIR/ah_tools``,
    port ``AH_ROBOT_ZMQ_PORT`` or ``real.bringup.zmq_port_default``).

    Example:
        >>> home_stand_command({"AH_ROBOT_DIR": "/r/"})
        'python3 /r/ah_tools/sonic_planner.py release --port 5556 && python3 /r/ah_tools/sonic_planner.py idle --port 5556'
    """
    d = hosts.get("AH_ROBOT_DIR")
    if not d:
        raise StepFailed("AH_ROBOT_DIR is not set in configs/real/hosts.env")
    port = int(hosts.get("AH_ROBOT_ZMQ_PORT") or (cfg or BringupConfig()).zmq_port_default)
    tool = shlex.quote(d.rstrip("/") + "/ah_tools/sonic_planner.py")
    return f"python3 {tool} release --port {port} && python3 {tool} idle --port {port}"


def pelvis_height_from_lowstate(lowstate_npz: str | Path) -> float:
    """Pelvis height (m) above the lower foot sole from one ``rt/lowstate`` capture (``q``, ``imu_quat_wxyz``):
    ``real.capture.pelvis_pose_from_state`` (forward kinematics, feet on the floor).

    Example:
        >>> import numpy as np, tempfile, os
        >>> from agentic_humanoids.real.capture import dc_stance_q29
        >>> p = os.path.join(tempfile.mkdtemp(), "lowstate.npz"); np.savez(p, q=dc_stance_q29(), imu_quat_wxyz=[1.0, 0, 0, 0])
        >>> round(pelvis_height_from_lowstate(p), 3)
        0.778
    """
    import numpy as np

    from agentic_humanoids.real.capture import pelvis_pose_from_state

    with np.load(lowstate_npz) as z:
        q, quat = np.asarray(z["q"], float).reshape(29), np.asarray(z["imu_quat_wxyz"], float).reshape(4)
    return float(pelvis_pose_from_state(q, quat)[1]["pelvis_height_m"])


async def run_home_steps(ctx: BringupContext, link: RobotLink | None, ask: Ask, pelvis_height: PelvisHeight | None = None) -> dict[str, Any]:
    """Steps 1-4 of the module docstring.

    Args:
        ctx: the run (emitter, hosts, run folder, dry run, ``real.bringup`` config, ``open_hands``).
        link: the run's :class:`RobotLink` to ``AH_ROBOT`` (None in a dry run).
        ask: ``ApprovalGate.ask_async`` (called once, ``always=True``, ``details["moves_robot"]``).
        pelvis_height: measures the pelvis height after the stand (None: not measured, the card says so).

    Returns ``{"ok", "steps": [{step, status, summary, ...}]}`` like ``real.robot_init.run_bringup_steps``.

    Example: see the module docstring; a fake robot is in ``tests/unit/test_robot_home.py``.
    """
    cfg, hosts, dry = ctx.cfg, ctx.hosts, ctx.dry_run
    steps: list[dict[str, Any]] = []

    async def controller() -> tuple[str, str]:
        if dry:
            return "skipped", "dry run: controller not checked"
        if link is None:
            raise StepFailed("AH_ROBOT is not set in configs/real/hosts.env")
        try:
            return "ok", await check_controller(link, step="controller")
        except StepFailed as e:
            if "no controller running" in e.cause:
                raise StepFailed("the SONIC controller is not running on the robot: press Init first (Home only moves a robot "
                                 "that is already under SONIC); nothing was sent", result=e.result) from None  # fmt: skip
            raise

    async def stand_step() -> tuple[str, str, dict[str, Any]]:
        if dry:
            return "skipped", f"dry run: a real run would now ask once ({HOME_TITLE}), then stand straight and open the hands", {}
        assert link is not None
        cmd = home_stand_command(hosts, cfg)
        ok, note = await ask("home", {}, HOME_TITLE, {
            "moves_robot": True, "command": cmd,
            "then": f"both Inspire hands to {list(cfg.hand_open_angles)} (1000 = open) over Modbus TCP",
            "result": f"standing straight, planner IDLE (mode 0) at the default height {cfg.standing_height_m:g} m, hands open"},
            always=True)  # fmt: skip
        if not ok:
            return "rejected", f"Home rejected{': ' + note if note else ''}; nothing sent", {}
        r = await link.run(cmd, step="stand", timeout=cfg.home_stand_timeout_s)
        if not r.ok:
            raise StepFailed.of("stand straight failed (sonic_planner.py release && idle)", r)
        h, hnote = (None, "not measured") if pelvis_height is None else await pelvis_height()
        meas = f"measured pelvis height {h:.3f} m" if h is not None else f"pelvis height not measured ({hnote})"
        tail = " | ".join(r.lines(2))
        return "ok", (f"standing straight, planner IDLE at the default height {cfg.standing_height_m:g} m; {meas}"
                      + (f"; planner: {tail}" if tail else "")), {"pelvis_height_m": h, "target_height_m": cfg.standing_height_m}  # fmt: skip

    async def hands_step() -> tuple[str, str, dict[str, Any]]:
        if dry:
            return "skipped", "dry run: hands not opened", {}
        return await hands_open_step(ctx)  # approved with the Home card

    for i, (n, t, fn, kind) in enumerate((("controller", "SONIC controller running (read-only)", controller, "perception"),
                                          ("stand", "stand straight (planner IDLE, default height)", stand_step, "skill"),
                                          ("hands", "both Inspire hands open", hands_step, "skill"))):  # fmt: skip
        if not await run_step(ctx, steps, f"h{i}_{n}", f"home_{n}", n, t, fn, tool_kind=kind):
            break
    return {"ok": len(steps) == 3 and all(s["status"] in ("ok", "skipped") for s in steps), "steps": steps}
