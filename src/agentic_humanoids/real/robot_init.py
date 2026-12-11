"""Robot bring-up of the live UI's **Init** button: everything between "robot powered on" and "robot standing under SONIC".

``scripts/real/ui_run.py --bringup`` runs (``asyncio``), in order, one chat card per step:

1. the read-only checklist of :mod:`agentic_humanoids.real.init_check` (checks run concurrently);
2. ``locomotion``: read Unitree's built-in locomotion mode (SDK ``MotionSwitcherClient.CheckMode`` on the robot). While
   it is active (mode name not empty) the SONIC controller must not run, so an **approval card** asks to release it
   (``ReleaseMode``): the robot goes limp, so it must hang on the gantry;
3. ``controller``: if no ``g1_deploy_onnx_`` runs, an **approval card** asks to start ``WALK=1 bash run_real.sh`` in the
   tmux session ``real.bringup.tmux_session``. The pane is mirrored (``tmux pipe-pane``) to
   ``$AH_ROBOT_DIR/<controller_log_dir>/controller_<run>.log`` and that file is streamed back (``tail -F`` over the
   run's ssh link, :class:`~agentic_humanoids.real.robot_link.RobotLink`): the step waits for run_real.sh's
   ``Type 'yes'`` prompt, answers it (``tmux send-keys yes Enter``; the approval was given before the start), then
   waits for ``Init Done``. Any ``real.bringup.fail_patterns`` line (run_real.sh's fatal messages: ``refusing to
   start``, ``Not started.``, ``Controller exited``, ``AH_CONTROLLER_EXITED``...; ``ignore_patterns`` lines such as
   ``WARNING:`` never fail) fails the step at once with that line as the cause; the pane is started only after the
   mirror is attached (``tmux wait-for``), so no line is lost. The start command re-checks on the robot, in the same
   shell, that no ``g1_deploy_onnx_`` runs (one may have been started while the approval card waited) and refuses
   (exit 3, nothing killed) if one does. If the step fails or is stopped after the session may have started, a **soft
   stop** (Ctrl-C into the session) is sent at once, so a half-started run_real.sh holds and ramps to damping instead
   of going on unwatched; the failure card says whether it was sent. The controller log's tail is copied into the run
   folder (``controller.log``) on success and failure;
4. ``stand``: an **approval card**, then :func:`stand` over the same link: the preconditions of ``g1_task.sh start``
   (a controller runs: ``pgrep -x g1_deploy_onnx_``; walk mode: ``--input-type zmq_manager`` in its arguments), then
   ``python3 $AH_ROBOT_DIR/ah_tools/sonic_planner.py start --port <AH_ROBOT_ZMQ_PORT>`` (the robot stands under the
   policy, walking planner IDLE). No ``yes`` is piped into anything: the approval card is the confirmation;
5. ``hands``: an **approval card**, then both Inspire hands fully open (:mod:`agentic_humanoids.real.hand_open`, Modbus
   TCP from this computer; ``ctx.open_hands`` is wired by ``ui_run.py``), so the hands are never left closed from an
   earlier session; the card shows each hand's measured angles (1000 = open). No hand configured: skipped.

The four motion steps ask with ``details["moves_robot"] = True`` and ``always=True`` (the one ``ApprovalGate`` rule
for any step that moves the robot): they show a card even when approval mode is off. A rejection or a
failure stops the bring-up there and nothing further is sent (except the controller step's soft stop above). When the
run is stopped (cancelled), the clean-up is bounded by ``real.bringup.cancel_cleanup_s``: the soft stop goes first,
the log copy only gets what is left of it. A failure card names the step, the failing command (its
id in ``commands.jsonl``), the cause line, and links the run's logs; its ``data`` holds the last output lines.
:func:`soft_stop` sends Ctrl-C to the controller's tmux session (run_real.sh soft stop: hold, ramp to damping, exit);
the page's **Soft stop** button calls it directly. Robot paths come from ``configs/real/hosts.env`` (``AH_ROBOT``,
``AH_ROBOT_DIR``, ``AH_ROBOT_SIM_PY``, ``AH_ROBOT_CYCLONEDDS_HOME``, ``AH_ROBOT_IFACE``, ``AH_ROBOT_ZMQ_PORT``).

Example (dry run: every robot step is skipped, no approval is asked, no link is needed):
    >>> import asyncio, tempfile
    >>> from agentic_humanoids.common.events import EventEmitter
    >>> d = Path(tempfile.mkdtemp()); ctx = BringupContext(EventEmitter.for_run(d, "init"), {}, d, dry_run=True)
    >>> async def never(*a, **k): raise AssertionError("no approval in a dry run")
    >>> r = asyncio.run(run_bringup_steps(ctx, None, never))
    >>> [(s["step"], s["status"]) for s in r["steps"]], r["ok"]
    ([('locomotion', 'skipped'), ('controller', 'skipped'), ('stand', 'skipped'), ('hands', 'skipped')], True)
"""

from __future__ import annotations

import asyncio
import json
import logging
import shlex
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentic_humanoids.real.bringup_config import BringupConfig
from agentic_humanoids.real.hand_open import HandOpener, hands_summary
from agentic_humanoids.real.robot_link import CommandResult, LineWaitError, RobotLink
from agentic_humanoids.real.run_log import LOGGER_NAME, CommandLog, log_url, step_scope

__all__ = ["BringupConfig", "BringupContext", "StepFailed", "loco_mode_command", "parse_loco_mode", "controller_start_command",
           "controller_running_command", "controller_log_path", "controller_stream_command", "walk_mode_command",
           "planner_start_command", "soft_stop_command", "stand", "soft_stop", "run_bringup_steps", "step_card", "LOG_FILES",
           "START_REFUSED_RC", "START_REFUSED_MSG", "check_controller", "run_step", "hands_open_step"]  # fmt: skip

log = logging.getLogger(LOGGER_NAME + ".init")

#: the run-folder logs a failure card links (served by ``GET /api/run/<run>/log/<file>``)
LOG_FILES = ("bringup.log", "commands.jsonl", "controller.log", "steps.log", "job.log")

Ask = Callable[..., Awaitable[tuple[bool, str | None]]]

#: exit code and line of :func:`controller_start_command` when a controller already runs (nothing was touched)
START_REFUSED_RC = 3
START_REFUSED_MSG = "AH refusing: g1_deploy_onnx_ already running"


@dataclass
class BringupContext:
    """What the bring-up steps share: the run's event emitter, hosts.env values, run folder, dry-run flag;
    ``cleanup_notes``: what a stopped or crashed step still sent (its soft stop), named on its card; ``open_hands``:
    opens both Inspire hands (:data:`~agentic_humanoids.real.hand_open.HandOpener`; None: the hands step is skipped and
    says so; ``ui_run.py`` wires it for a real run).

    Example:
        >>> BringupContext(None, {}, Path("runs/real/ui_1"), True).run_name
        'ui_1'
    """

    em: Any
    hosts: dict[str, str]
    run_dir: Path
    dry_run: bool = False
    cfg: BringupConfig = field(default_factory=BringupConfig)
    cleanup_notes: list[str] = field(default_factory=list)
    open_hands: HandOpener | None = None

    @property
    def run_name(self) -> str:
        """The run folder's name (used in log URLs and the robot-side controller log name).

        Example: see the class docstring.
        """
        return Path(self.run_dir).name


class StepFailed(Exception):
    """A bring-up step failed: ``cause`` (one line), the failing command (``result`` or ``cmd_id`` + ``remote``) and
    its last output ``lines``.

    Example:
        >>> e = StepFailed("no controller", cmd_id="c0004", remote="pgrep -x g1_deploy_onnx_", lines=["x"])
        >>> e.cause, e.command
        ('no controller', 'c0004 `pgrep -x g1_deploy_onnx_`')
    """

    def __init__(self, cause: str, *, result: CommandResult | None = None, lines: Sequence[str] = (), cmd_id: str | None = None,
                 remote: str | None = None) -> None:  # fmt: skip
        super().__init__(cause)
        self.cause, self.result = cause, result
        self.lines = list(lines) or (result.lines() if result is not None else [])
        self.cmd_id = cmd_id or (result.cmd_id if result is not None else None)
        self.remote = remote or (result.remote if result is not None else None)

    @property
    def command(self) -> str | None:
        """``<id> `<remote command>``` or None.

        Example: see the class docstring.
        """
        if self.result is not None:
            return self.result.short()
        if self.cmd_id:
            rem = (self.remote or "")[:120]
            return f"{self.cmd_id} `{rem}`"
        return None

    @classmethod
    def of(cls, what: str, r: CommandResult) -> StepFailed:
        """``<what>: <cause of r>`` with ``r`` attached.

        Example:
            >>> r = CommandResult("c1", "s", "t", "true", (), 255, "", "ssh: connect to host h port 22: No route to host\\n", 0, 1)
            >>> StepFailed.of("cannot reach the robot", r).cause
            'cannot reach the robot: ssh: connect to host h port 22: No route to host'
        """
        return cls(f"{what}: {r.cause()}", result=r)

    @classmethod
    def of_wait(cls, what: str, e: LineWaitError) -> StepFailed:
        """From a stream wait error (fail pattern / timeout / stream closed).

        Example:
            >>> from agentic_humanoids.real.robot_link import FailPatternSeen
            >>> f = StepFailed.of_wait("controller", FailPatternSeen("x", lines=["a"], cmd_id="c9", remote="tail", matched="Error: no imu"))
            >>> f.cause, f.lines
            ('controller: Error: no imu', ['a'])
        """
        return cls(f"{what}: {e.cause}", lines=e.lines, cmd_id=e.cmd_id, remote=e.remote)


# ---------------------------------------------------------------------------------------------------- remote commands
_LOCO_PY = (
    "import json,sys,time\n"
    "from unitree_sdk2py.core.channel import ChannelFactoryInitialize\n"
    "from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient\n"
    "ChannelFactoryInitialize(0, sys.argv[1]); c = MotionSwitcherClient(); c.SetTimeout(3.0); c.Init()\n"
    "code, d = c.CheckMode()\n"
    "if sys.argv[2] == 'release':\n"
    "    for _ in range(int(sys.argv[3])):\n"
    "        if not (d or {}).get('name'): break\n"
    "        c.ReleaseMode(); time.sleep(1.0); code, d = c.CheckMode()\n"
    "print('AH_LOCO ' + json.dumps({'code': code, 'mode': d}))\n"
)


def loco_mode_command(hosts: dict[str, str], release: bool = False, tries: int = 5) -> str:
    """Remote shell command that prints ``AH_LOCO {"code", "mode": {"name", "form"}}`` (and first releases the built-in
    locomotion when ``release``).

    Example:
        >>> h = {"AH_ROBOT_DIR": "/r", "AH_ROBOT_SIM_PY": "/r/.venv/bin/python", "AH_ROBOT_CYCLONEDDS_HOME": "/r/dds",
        ...      "AH_ROBOT_IFACE": "eth0"}
        >>> cmd = loco_mode_command(h); cmd.startswith("cd /r && CYCLONEDDS_HOME=/r/dds /r/.venv/bin/python -c "), cmd.endswith(" eth0 check 5")
        (True, True)
    """
    py, dds, iface = hosts["AH_ROBOT_SIM_PY"], hosts["AH_ROBOT_CYCLONEDDS_HOME"], hosts.get("AH_ROBOT_IFACE") or "eth0"
    return (f"cd {shlex.quote(hosts['AH_ROBOT_DIR'])} && CYCLONEDDS_HOME={shlex.quote(dds)} {shlex.quote(py)} -c "
            f"{shlex.quote(_LOCO_PY)} {shlex.quote(iface)} {'release' if release else 'check'} {int(tries)}")  # fmt: skip


def parse_loco_mode(out: str) -> dict[str, Any] | None:
    """The ``AH_LOCO`` line of :func:`loco_mode_command`'s output, or None.

    Example:
        >>> parse_loco_mode('noise\\nAH_LOCO {"code": 0, "mode": {"form": "0", "name": "ai"}}')
        {'code': 0, 'mode': {'form': '0', 'name': 'ai'}}
        >>> parse_loco_mode("Traceback ...") is None
        True
    """
    for line in out.splitlines():
        if line.startswith("AH_LOCO "):
            try:
                return json.loads(line[len("AH_LOCO "):])
            except ValueError:
                return None
    return None


def controller_log_path(hosts: dict[str, str], cfg: BringupConfig, run_name: str) -> str:
    """Robot-side file the controller's tmux pane is mirrored to.

    Example:
        >>> controller_log_path({"AH_ROBOT_DIR": "/r"}, BringupConfig(), "ui_1")
        '/r/logs/ah_sonic/controller_ui_1.log'
    """
    return f"{hosts['AH_ROBOT_DIR'].rstrip('/')}/{cfg.controller_log_dir.strip('/')}/controller_{run_name}.log"


def controller_start_command(hosts: dict[str, str], session: str, log_file: str) -> str:
    """Remote command: refuse (print :data:`START_REFUSED_MSG`, exit :data:`START_REFUSED_RC`, touch nothing) if a
    ``g1_deploy_onnx_`` runs, checked in the same shell right before anything is killed (a controller may have been
    started while the approval card waited); else a fresh (truncated) ``log_file``, then a new detached tmux session
    whose pane is mirrored to it (``pipe-pane -o``) **before** ``WALK=1 bash run_real.sh`` starts: the pane's shell
    blocks on ``tmux wait-for <session>_ready`` until the same tmux command list has attached the mirror and signalled
    the channel. An old session of that name is removed first; the pane stays after the controller exits
    (``AH_CONTROLLER_EXITED``).

    Example:
        >>> c = controller_start_command({"AH_ROBOT_DIR": "/r"}, "ah_sonic", "/r/logs/ah_sonic/c.log")
        >>> c.split("; fi; ")[0]
        "if pgrep -x g1_deploy_onnx_ >/dev/null; then echo 'AH refusing: g1_deploy_onnx_ already running'; exit 3"
        >>> c.split("; fi; ")[1].split(" || exit 1; ")[0]
        'mkdir -p /r/logs/ah_sonic && : > /r/logs/ah_sonic/c.log'
        >>> "pipe-pane -o -t ah_sonic 'cat >> /r/logs/ah_sonic/c.log'" in c, c.endswith("';' wait-for -S ah_sonic_ready")
        (True, True)
    """
    s, lf = shlex.quote(session), shlex.quote(log_file)
    chan = shlex.quote(f"{session}_ready")
    inner = (f"tmux wait-for {chan}; cd {shlex.quote(hosts['AH_ROBOT_DIR'])} && WALK=1 bash run_real.sh; "
             "echo AH_CONTROLLER_EXITED; sleep 86400")  # fmt: skip
    return (f"if pgrep -x g1_deploy_onnx_ >/dev/null; then echo {shlex.quote(START_REFUSED_MSG)}; exit {START_REFUSED_RC}; fi; "
            f"mkdir -p {shlex.quote(str(Path(log_file).parent))} && : > {lf} || exit 1; "
            f"tmux kill-session -t {s} 2>/dev/null; "
            f"tmux new-session -d -s {s} -x 200 -y 50 {shlex.quote(inner)} ';' pipe-pane -o -t {s} {shlex.quote('cat >> ' + lf)} "
            f"';' wait-for -S {chan}")  # fmt: skip


def controller_stream_command(log_file: str) -> str:
    """Remote reader of the controller log from its first line (``tail -F`` follows truncation and re-creation).

    Example:
        >>> controller_stream_command("/r/logs/ah_sonic/c.log")
        'tail -n +1 -F /r/logs/ah_sonic/c.log'
    """
    return f"tail -n +1 -F {shlex.quote(log_file)}"


def controller_running_command() -> str:
    """Remote command printing the controller's ``pid name`` line, or nothing (exit 0 either way).

    Example:
        >>> controller_running_command()
        'pgrep -a -x g1_deploy_onnx_ || true'
    """
    return "pgrep -a -x g1_deploy_onnx_ || true"


def walk_mode_command() -> str:
    """Remote command printing the controller's arguments (walk mode: they hold ``--input-type zmq_manager``).

    Example:
        >>> walk_mode_command()
        'ps -C g1_deploy_onnx_ -o args='
    """
    return "ps -C g1_deploy_onnx_ -o args="


def planner_start_command(hosts: dict[str, str], cfg: BringupConfig | None = None) -> str:
    """``g1_task.sh start``'s robot command: start control over ZMQ (``$AH_ROBOT_DIR/ah_tools/sonic_planner.py``, port
    ``AH_ROBOT_ZMQ_PORT`` or ``real.bringup.zmq_port_default``).

    Example:
        >>> planner_start_command({"AH_ROBOT_DIR": "/r"}), planner_start_command({"AH_ROBOT_DIR": "/r", "AH_ROBOT_ZMQ_PORT": "6000"})
        ('python3 /r/ah_tools/sonic_planner.py start --port 5556', 'python3 /r/ah_tools/sonic_planner.py start --port 6000')
    """
    port = int(hosts.get("AH_ROBOT_ZMQ_PORT") or (cfg or BringupConfig()).zmq_port_default)
    return f"python3 {shlex.quote(hosts['AH_ROBOT_DIR'].rstrip('/') + '/ah_tools/sonic_planner.py')} start --port {port}"


def soft_stop_command(session: str) -> str:
    """Remote command: Ctrl-C into the controller's tmux session (run_real.sh soft stop).

    Example:
        >>> soft_stop_command("ah_sonic")
        'tmux send-keys -t ah_sonic C-c'
    """
    return f"tmux send-keys -t {shlex.quote(session)} C-c"


# ---------------------------------------------------------------------------------------------------- steps
async def stand(link: RobotLink, hosts: dict[str, str], cfg: BringupConfig | None = None, *, step: str = "stand") -> str:
    """The stand command of ``g1_task.sh start`` over ``link`` (call it after the approval): checks that a controller
    runs and is in walk mode, then starts control over ZMQ. Returns the summary; raises :class:`StepFailed`.

    Example: ``tests/unit/test_robot_init.py`` drives it against a fake robot.
    """
    cfg = cfg or BringupConfig()
    await check_controller(link, step=step)
    cmd = planner_start_command(hosts, cfg)
    r = await link.run(cmd, step=step, timeout=cfg.stand_timeout_s)
    if not r.ok:
        raise StepFailed.of("sonic_planner.py start failed", r)
    tail = " | ".join(r.lines(2))
    return f"standing under the policy (planner IDLE): {cmd}" + (f": {tail}" if tail else "")


async def check_controller(link: RobotLink, *, step: str = "controller") -> str:
    """Read-only: a SONIC controller (``g1_deploy_onnx_``) runs on the robot, in walk mode (``--input-type
    zmq_manager``, i.e. started with WALK=1 / Init). Returns a one-line summary; raises :class:`StepFailed` with a plain
    cause otherwise.

    Example: ``tests/unit/test_robot_init.py`` and ``tests/unit/test_robot_home.py`` drive it against a fake robot.
    """
    r = await link.run("pgrep -x g1_deploy_onnx_", step=step)
    if r.rc == 1:
        raise StepFailed("no controller running on the robot (start it with Init, or WALK=1 bash run_real.sh)", result=r)
    if not r.ok:
        raise StepFailed.of("cannot check the controller", r)
    r = await link.run(walk_mode_command(), step=step)
    if not r.ok:
        raise StepFailed.of("cannot read the controller's arguments", r)
    if "--input-type zmq_manager" not in r.stdout:
        raise StepFailed("the controller is not in walk mode (not started with WALK=1): Ctrl-C it (Soft stop) and Init again", result=r)
    return "SONIC controller running in walk mode"


async def hands_open_step(ctx: BringupContext) -> tuple[str, str, dict[str, Any]]:
    """Open both hands with ``ctx.open_hands`` (call it after the approval): ``(status, summary, data)``; status
    ``ok`` (every hand measured open) or ``skipped`` (no opener wired, or no hand configured); a hand that is not open
    or does not answer raises :class:`StepFailed` naming each hand's angles / error. ``data["hands"]``: the raw results.

    Example:
        >>> import asyncio
        >>> async def fake(): return {"left": {"ok": True, "angles": [1000] * 6}, "right": {"ok": True, "angles": [990] * 6}}
        >>> ctx = BringupContext(None, {}, Path("r"), open_hands=fake)
        >>> asyncio.run(hands_open_step(ctx))[:2]
        ('ok', 'hands open (1000 = open): left [1000, 1000, 1000, 1000, 1000, 1000] open; right [990, 990, 990, 990, 990, 990] open')
        >>> asyncio.run(hands_open_step(BringupContext(None, {}, Path("r"))))[:2]
        ('skipped', 'hands not opened: no hand opener wired in this run')
    """
    if ctx.open_hands is None:
        return "skipped", "hands not opened: no hand opener wired in this run", {}
    res = await ctx.open_hands()
    if not res:
        return "skipped", "no hand configured (AH_HAND_LEFT / AH_HAND_RIGHT empty in configs/real/hosts.env)", {}
    ok, line = hands_summary(res)
    if not ok:
        raise StepFailed(f"hands not open (1000 = open): {line}", lines=[line])
    return "ok", f"hands open (1000 = open): {line}", {"hands": res}


async def soft_stop(hosts: dict[str, str], cfg: BringupConfig | None = None, *, ssh: str = "ssh",
                    commands: CommandLog | None = None) -> tuple[bool, str]:  # fmt: skip
    """Send the soft stop (Ctrl-C) to the controller's tmux session over a one-shot ssh (no master); ``(sent, message)``.
    Async and bounded by ``soft_stop_timeout_s``, so the UI server's event loop never blocks on it. ``commands``: where
    the command's record goes (the UI server passes the active run's ``commands.jsonl``).

    Example:
        >>> import asyncio
        >>> asyncio.run(soft_stop({}))
        (False, 'AH_ROBOT is not set in configs/real/hosts.env')
    """
    cfg = cfg or BringupConfig()
    robot = hosts.get("AH_ROBOT")
    if not robot:
        return False, "AH_ROBOT is not set in configs/real/hosts.env"
    ssh = hosts.get("AH_ROBOT_SSH") or ssh  # the sim robot profile runs robot commands on this computer
    async with RobotLink(robot, cfg, multiplex=False, ssh=ssh, commands=commands) as link:
        r = await link.run(soft_stop_command(cfg.tmux_session), step="soft_stop", timeout=cfg.soft_stop_timeout_s)
    if not r.ok:
        return False, f"soft stop not sent ({r.cause()})"
    return True, f"soft stop sent to tmux session {cfg.tmux_session} on {robot} (hold, ramp to damping, exit)"


def step_card(em: Any, cid: str, skill: str, status: str, summary: str, t0: float, *, run_name: str, tool_kind: str = "perception",
              fail: StepFailed | None = None, data: dict[str, Any] | None = None, logs: Sequence[str] = LOG_FILES,
              tail_lines: int = 12) -> None:  # fmt: skip
    """Emit one step's ``tool_call_result`` (``status`` ok / failed / skipped / rejected). A failure's summary names
    the cause and the failing command; its ``data`` carries ``cause``, ``command``, ``output_tail`` and ``logs`` (URLs
    of the run's log files for the card's Logs links).

    Example:
        >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
        >>> em = EventEmitter(MemorySink(), "r")
        >>> f = StepFailed("controller: Error: no imu", cmd_id="c0009", remote="tail -n +1 -F c.log", lines=["a", "Error: no imu"])
        >>> step_card(em, "b1_controller", "init_controller", "failed", "", 0.0, run_name="ui_1", fail=f)
        >>> ev = em.sink.events[-1]; ev.summary
        'FAIL: controller: Error: no imu | command c0009 `tail -n +1 -F c.log` | logs: bringup.log, commands.jsonl'
        >>> ev.data["output_tail"], ev.data["logs"]["bringup.log"]
        (['a', 'Error: no imu'], '/api/run/ui_1/log/bringup.log')
    """
    mark = {"ok": "PASS", "failed": "FAIL", "skipped": "SKIPPED", "rejected": "REJECTED"}[status]
    d: dict[str, Any] = {"check": status, **(data or {})}
    if fail is not None:
        summary = fail.cause + (f" | command {fail.command}" if fail.command else "") + " | logs: bringup.log, commands.jsonl"
        d |= {"cause": fail.cause, "command": fail.command, "output_tail": fail.lines[-tail_lines:]}
    if status in ("failed", "rejected"):
        d["logs"] = {f: log_url(run_name, f) for f in logs}
    em.emit("tool_call_result", call_id=cid, turn=0, skill=skill, status="failed" if status in ("failed", "rejected") else "ok",
            error_code={"failed": "INIT_CHECK_FAILED", "rejected": "USER_REJECTED"}.get(status), summary=f"{mark}: {summary}",
            duration_s=time.time() - t0, data=d)  # fmt: skip


async def run_step(ctx: BringupContext, steps: list[dict[str, Any]], cid: str, skill: str, name: str, title: str,
                   fn: Callable[[], Awaitable[tuple[Any, ...]]], *, tool_kind: str = "skill") -> bool:  # fmt: skip
    """One chat card around one step: ``tool_call_start``, then ``fn()`` -> ``(status, summary[, data])`` (status ``ok`` /
    ``skipped`` / ``rejected``; a :class:`StepFailed` = ``failed``), then the result card (:func:`step_card`) and a row
    ``{step, status, summary[, cause, command, output_tail]}`` appended to ``steps``. Returns True for ok / skipped.
    Cancellation or a crash closes the card as failed (with ``ctx.cleanup_notes``) and propagates.

    Example:
        >>> import asyncio
        >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
        >>> ctx, steps = BringupContext(EventEmitter(MemorySink(), "r"), {}, Path("r")), []
        >>> async def fn(): return "ok", "fine"
        >>> asyncio.run(run_step(ctx, steps, "h0_x", "home_x", "x", "a step", fn)), steps, ctx.em.sink.events[-1].summary
        (True, [{'step': 'x', 'status': 'ok', 'summary': 'fine'}], 'PASS: fine')
    """
    em, cfg = ctx.em, ctx.cfg
    em.emit("tool_call_start", call_id=cid, turn=0, skill=skill, tool_kind=tool_kind, args={"step": title})
    t0, fail, data = time.time(), None, None
    with step_scope(name):
        log.info("step %s: %s", name, title)
        try:
            out = await fn()
            status, summary = out[0], out[1]
            data = out[2] if len(out) > 2 else None
        except StepFailed as e:
            status, summary, fail = "failed", e.cause, e
            log.error("step %s FAILED: %s (command %s); last lines:\n  %s", name, e.cause, e.command, "\n  ".join(e.lines))
        except BaseException as e:  # noqa: BLE001 - cancellation / a crash still closes the card, then propagates
            cancelled = isinstance(e, asyncio.CancelledError)
            cause = ("cancelled (run stopped)" if cancelled else f"{type(e).__name__}: {e}") + "".join(f"; {n}" for n in ctx.cleanup_notes)
            log.error("step %s ended: %s", name, cause, exc_info=not cancelled)
            step_card(em, cid, skill, "failed", cause, t0, run_name=ctx.run_name, tool_kind=tool_kind)
            steps.append({"step": name, "status": "failed", "summary": cause})
            raise
        log.info("step %s: %s: %s", name, status, summary)
    step_card(em, cid, skill, status, summary, t0, run_name=ctx.run_name, fail=fail, data=data, tail_lines=cfg.output_tail_lines,
              tool_kind=tool_kind)  # fmt: skip
    row = {"step": name, "status": status, "summary": summary}
    if fail is not None:
        row |= {"cause": fail.cause, "command": fail.command, "output_tail": fail.lines}
    steps.append(row)
    return status in ("ok", "skipped")


async def run_bringup_steps(ctx: BringupContext, link: RobotLink | None, ask: Ask) -> dict[str, Any]:
    """Steps 2-4 of the module docstring (the read-only checklist runs before, in ``ui_run.py``).

    Args:
        ctx: the run (emitter, hosts, run folder, dry run, ``real.bringup`` config).
        link: the run's :class:`RobotLink` to ``AH_ROBOT`` (None in a dry run).
        ask: ``ApprovalGate.ask_async`` (called with ``always=True``; details carry ``moves_robot: True``).

    Returns ``{"ok", "steps": [{step, status, summary, cause?, command?}]}``; ``status`` is ``ok`` / ``failed`` /
    ``skipped`` / ``rejected``; the first ``failed`` / ``rejected`` step stops the rest (they are not listed).
    Cancellation (``asyncio.CancelledError``) propagates after the open card is closed as failed.

    Example: see the module docstring; a fake robot is in ``tests/unit/test_robot_init.py``.
    """
    cfg, em, hosts, dry = ctx.cfg, ctx.em, ctx.hosts, ctx.dry_run
    steps: list[dict[str, Any]] = []

    async def card(i: int, name: str, title: str, fn: Callable[[], Awaitable[tuple[Any, ...]]]) -> bool:
        return await run_step(ctx, steps, f"b{i}_{name}", f"init_{name}", name, title, fn,
                              tool_kind="perception" if name == "locomotion" else "skill")  # fmt: skip

    async def locomotion() -> tuple[str, str]:
        if dry:
            return "skipped", "dry run: built-in locomotion not read"
        assert link is not None
        if hosts.get("AH_ROBOT_KIND") == "sim":  # the sim robot (scripts/real/sim/sim_robot.py) has none to release
            return "ok", "sim robot: no Unitree built-in locomotion to release"
        r = await link.run(loco_mode_command(hosts), timeout=cfg.check_timeout("locomotion"))
        m = parse_loco_mode(r.stdout)
        if m is None:
            raise StepFailed.of("cannot read the locomotion mode", r)
        name = (m.get("mode") or {}).get("name") or ""
        if not name:
            return "ok", "built-in locomotion already released (low-level control free)"
        ok, note = await ask("release_builtin_locomotion", {"mode": name},
                             f"Release Unitree built-in locomotion (mode '{name}'): the robot goes LIMP", {
                                 "moves_robot": True, "warning": "the robot goes limp: it must hang on the gantry, E-stop in hand",
                                 "command": "MotionSwitcherClient.ReleaseMode() on the robot"}, always=True)  # fmt: skip
        if not ok:
            return "rejected", f"release rejected{': ' + note if note else ''}; the SONIC controller cannot start"
        r = await link.run(loco_mode_command(hosts, release=True, tries=cfg.release_tries), timeout=cfg.release_timeout_s)
        m = parse_loco_mode(r.stdout)
        left = ((m or {}).get("mode") or {}).get("name")
        if m is None:
            raise StepFailed.of("release did not report the locomotion mode", r)
        if left:
            raise StepFailed(f"built-in locomotion still active ({left!r}) after {cfg.release_tries} release tries", result=r)
        return "ok", f"released built-in locomotion (was '{name}')"

    async def controller() -> tuple[str, str]:
        if dry:
            return "skipped", "dry run: controller not started (a real run: WALK=1 bash run_real.sh in tmux on the robot)"
        assert link is not None
        r = await link.run(controller_running_command())
        if not r.ok:
            raise StepFailed.of(f"cannot reach {hosts.get('AH_ROBOT')} over ssh", r)
        if r.stdout.strip():
            return "ok", f"SONIC controller already running: {r.stdout.splitlines()[0][:120]}"
        ok, note = await ask("start_sonic_controller", {"session": cfg.tmux_session},
                             "Start the SONIC controller (WALK=1 bash run_real.sh): the robot ramps to standing over 3 s", {
                                 "moves_robot": True, "command": f"WALK=1 bash run_real.sh in tmux session {cfg.tmux_session} on {hosts.get('AH_ROBOT')}",
                                 "warning": "robot on the gantry, E-stop in hand, built-in locomotion released; its 'yes' prompt is answered by this approval"},
                             always=True)  # fmt: skip
        if not ok:
            return "rejected", f"controller start rejected{': ' + note if note else ''}"
        lf = controller_log_path(hosts, cfg, ctx.run_name)
        # may our tmux session exist (run_real.sh at its prompt, or ramping after 'yes')? True from the moment the
        # start is sent: a start that times out or is cancelled may still have created the session
        maybe_started = True
        cleanup_until: float | None = None  # set when the run is stopped: loop time the clean-up must end by
        try:
            r = await link.run(controller_start_command(hosts, cfg.tmux_session, lf))
            if r.rc == START_REFUSED_RC and START_REFUSED_MSG in r.stdout:
                maybe_started = False  # refused on the robot: someone else's controller, not touched, not soft-stopped
                raise StepFailed("a SONIC controller was started on the robot while the approval card waited: it was not "
                                 "touched; Init again to use it", result=r)  # fmt: skip
            if not r.ok:
                maybe_started = r.timed_out  # a failed start (mkdir / tmux error) created no session
                raise StepFailed.of("tmux start failed", r)
            try:
                async with link.stream_lines(controller_stream_command(lf)) as s:
                    await s.wait_for(cfg.prompt_patterns, cfg.fail_patterns, cfg.prompt_timeout_s, cfg.ignore_patterns)
                    log.info("run_real.sh asks for 'yes': answering (approved)")
                    r = await link.run(f"tmux send-keys -t {shlex.quote(cfg.tmux_session)} yes Enter")
                    if not r.ok:
                        raise StepFailed.of("could not type 'yes' into the controller", r)
                    done = await s.wait_for(cfg.init_done_patterns, cfg.fail_patterns, cfg.init_done_timeout_s, cfg.ignore_patterns)
            except LineWaitError as e:
                raise StepFailed.of_wait("controller", e) from None
            r = await link.run(controller_running_command())
            if not r.stdout.strip():
                raise StepFailed("'Init Done' printed but no g1_deploy_onnx_ process is running", result=r)
            maybe_started = False  # success: the controller stays up
            return "ok", f"SONIC controller running (tmux {cfg.tmux_session}; {done.strip()[:60]}): {r.stdout.splitlines()[0][:100]}"
        except StepFailed as e:
            if not maybe_started:
                raise
            note = await _soft_stop_on_failure(link, cfg, timeout=cfg.soft_stop_timeout_s)
            raise StepFailed(f"{e.cause}; {note}", result=e.result, lines=e.lines, cmd_id=e.cmd_id, remote=e.remote) from None
        except BaseException as e:  # cancellation (the run is stopped) or a crash: soft stop, then propagate
            if isinstance(e, asyncio.CancelledError):
                cleanup_until = asyncio.get_running_loop().time() + cfg.cancel_cleanup_s
            if maybe_started:
                budget = cfg.soft_stop_timeout_s if cleanup_until is None else min(cfg.soft_stop_timeout_s, cfg.cancel_cleanup_s)
                ctx.cleanup_notes.append(await asyncio.shield(_soft_stop_on_failure(link, cfg, timeout=budget)))
            raise
        finally:
            left = None if cleanup_until is None else cleanup_until - asyncio.get_running_loop().time()
            if left is None or left > 0:  # a stopped run copies the log only with what is left of its clean-up budget
                await _copy_controller_log(link, lf, ctx, timeout=left)
            else:
                log.warning("controller log not copied: the clean-up budget (%g s) went to the soft stop", cfg.cancel_cleanup_s)

    async def stand_step() -> tuple[str, str]:
        if dry:
            return "skipped", "dry run: a real run would now start control over ZMQ (sonic_planner.py start)"
        assert link is not None
        ok, note = await ask("stand", {}, "Stand: start control over ZMQ (sonic_planner.py start; the robot stands under the policy)", {
            "moves_robot": True, "command": planner_start_command(hosts, cfg)}, always=True)  # fmt: skip
        if not ok:
            return "rejected", f"stand rejected{': ' + note if note else ''}"
        return "ok", await stand(link, hosts, cfg)

    async def hands_step() -> tuple[str, str, dict[str, Any]]:
        if dry:
            return "skipped", "dry run: a real run would now open both Inspire hands (all joints 1000)", {}
        if ctx.open_hands is None:
            return await hands_open_step(ctx)
        ok, note = await ask("open_hands", {}, "Open both Inspire hands (all six joints to 1000 = fully open)", {
            "moves_robot": True, "command": f"Modbus TCP angle_set {list(cfg.hand_open_angles)} on each configured hand",
            "why": "the hands are never left closed from an earlier session"}, always=True)  # fmt: skip
        if not ok:
            return "rejected", f"open hands rejected{': ' + note if note else ''}", {}
        return await hands_open_step(ctx)

    if not dry and not hosts.get("AH_ROBOT"):
        async def no_robot() -> tuple[str, str]:
            raise StepFailed("AH_ROBOT is not set in configs/real/hosts.env")

        await card(0, "locomotion", "built-in locomotion", no_robot)
        return {"ok": False, "steps": steps}
    for i, (n, t, fn) in enumerate((("locomotion", "Unitree built-in locomotion released", locomotion),
                                    ("controller", "SONIC controller (WALK=1) running", controller),
                                    ("stand", "stand under the policy", stand_step),
                                    ("hands", "both Inspire hands open", hands_step))):  # fmt: skip
        if not await card(i, n, t, fn):
            break
    return {"ok": all(s["status"] in ("ok", "skipped") for s in steps) and len(steps) == 4, "steps": steps}


async def _soft_stop_on_failure(link: RobotLink, cfg: BringupConfig, *, timeout: float) -> str:
    """Ctrl-C into the controller's tmux session after a failed or stopped start (run_real.sh holds and ramps to
    damping; at its prompt it just exits); the phrase for the failure card. Never raises (except cancellation)."""
    cmd = soft_stop_command(cfg.tmux_session)
    try:
        r = await link.run(cmd, step="soft_stop", timeout=timeout)
    except Exception as e:  # noqa: BLE001 - e.g. the link is already closed: say so on the card
        log.error("soft stop after the failed controller start NOT sent: %s: %s", type(e).__name__, e)
        return f"soft stop NOT sent ({type(e).__name__}: {e})"
    if r.ok:
        log.warning("soft stop sent after the failed controller start (%s)", r.cmd_id)
        return f"soft stop sent ({r.cmd_id} `{cmd}`: hold, ramp to damping)"
    log.error("soft stop after the failed controller start NOT sent: %s", r.cause())
    return f"soft stop NOT sent ({r.cmd_id}: {r.cause()})"


async def _copy_controller_log(link: RobotLink, log_file: str, ctx: BringupContext, *, timeout: float | None = None) -> None:
    """The robot-side controller log's tail -> ``<run>/controller.log`` (best effort: a failure is logged, not raised).
    ``timeout``: a stopped run's shorter budget (default: ``min(command_timeout_s, connect_timeout_s + 2)``)."""
    try:
        # bounded tighter than a normal command: this also runs while a stopped run is being torn down
        r = await link.run(f"tail -n {int(ctx.cfg.controller_log_tail_lines)} {shlex.quote(log_file)}",
                           timeout=timeout or min(ctx.cfg.command_timeout_s, ctx.cfg.connect_timeout_s + 2.0))  # fmt: skip
        text = r.stdout if r.ok else f"(could not read {log_file}: {r.cause()})\n"
        (Path(ctx.run_dir) / "controller.log").write_text(f"# robot: {log_file} (last {ctx.cfg.controller_log_tail_lines} lines)\n" + text)
    except Exception as e:  # noqa: BLE001 - the copy must not hide the step's own result
        log.warning("controller log not copied: %s: %s", type(e).__name__, e)
