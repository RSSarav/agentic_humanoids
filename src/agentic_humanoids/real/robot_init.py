"""Robot bring-up of the live UI's **Init** button: everything between "robot powered on" and "robot standing under SONIC".

``scripts/real/ui_run.py --bringup`` runs, in order (one chat card per step):

1. the read-only checklist of :mod:`agentic_humanoids.real.init_check` (network, head camera, joints + IMU, hands,
   perception models, controller status);
2. ``locomotion``: read Unitree's built-in locomotion mode (SDK ``MotionSwitcherClient.CheckMode`` on the robot). While
   it is active (mode name not empty) the SONIC controller must not run, so an **approval card** asks to release it
   (``ReleaseMode``): the robot goes limp, so it must hang on the gantry;
3. ``controller``: if no ``g1_deploy_onnx_`` runs, an **approval card** asks to start ``WALK=1 bash run_real.sh`` in the
   tmux session ``real.bringup.tmux_session`` on the robot; its ``yes`` prompt is answered only after Approve, then the
   step waits for ``Init Done`` (the robot ramps to the default standing pose over 3 s);
4. ``stand``: an **approval card**, then ``scripts/real/g1_task.sh start`` (the page's Stand button: the robot stands
   under the policy, walking planner IDLE).

The three motion steps ask with ``details["moves_robot"] = True`` (the one ``ApprovalGate.ask`` rule for any step
that moves the robot): they show a card even when approval mode is off. A rejection or a
failure stops the bring-up there. :func:`soft_stop` sends Ctrl-C to the controller's tmux session (the run_real.sh soft
stop: hold, ramp to damping over ``SOFT_STOP_S`` s, exit); the page's **Soft stop** button calls it directly.

Every robot command runs over ``ssh <AH_ROBOT>`` with the paths of ``configs/real/hosts.env`` (``AH_ROBOT_DIR``,
``AH_ROBOT_SIM_PY``, ``AH_ROBOT_CYCLONEDDS_HOME``, ``AH_ROBOT_IFACE``); nothing host-specific is in this file.

Example (dry run: every robot step is skipped, the approvals are not asked):
    >>> import tempfile
    >>> from types import SimpleNamespace as NS
    >>> from agentic_humanoids.common.events import EventEmitter
    >>> d = tempfile.mkdtemp(); em = EventEmitter.for_run(d, "init")
    >>> c = NS(a=NS(dry_run=True), em=em, hosts={}, run_dir=__import__("pathlib").Path(d))
    >>> r = run_bringup_steps(c, ask=lambda *a, **k: (True, None), stand=lambda: (0, ""))
    >>> [(s["step"], s["status"]) for s in r["steps"]]
    [('locomotion', 'skipped'), ('controller', 'skipped'), ('stand', 'skipped')]
"""

from __future__ import annotations

import json
import shlex
import subprocess
import time
from collections.abc import Callable
from typing import Any

__all__ = ["BringupConfig", "robot_ssh", "loco_mode_command", "parse_loco_mode", "controller_start_command",
           "controller_running_command", "pane_command", "soft_stop_command", "soft_stop", "run_bringup_steps"]  # fmt: skip

SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5"]


class BringupConfig:
    """Timings and names of the bring-up (``configs/ui.yaml`` ``real.bringup``; these are the defaults).

    Example:
        >>> BringupConfig().tmux_session, BringupConfig(init_done_timeout_s=5).init_done_timeout_s
        ('ah_sonic', 5)
    """

    def __init__(self, tmux_session: str = "ah_sonic", prompt_timeout_s: float = 30.0, init_done_timeout_s: float = 90.0,
                 release_tries: int = 5, poll_s: float = 1.0, ssh_timeout_s: float = 30.0) -> None:  # fmt: skip
        self.tmux_session, self.prompt_timeout_s, self.init_done_timeout_s = tmux_session, prompt_timeout_s, init_done_timeout_s
        self.release_tries, self.poll_s, self.ssh_timeout_s = release_tries, poll_s, ssh_timeout_s


def robot_ssh(hosts: dict[str, str], remote: str) -> list[str]:
    """``ssh <AH_ROBOT> <remote>`` argv; raises ``KeyError`` when ``AH_ROBOT`` is not set.

    Example:
        >>> robot_ssh({"AH_ROBOT": "u@10.0.0.2"}, "true")[-2:]
        ['u@10.0.0.2', 'true']
    """
    return [*SSH, hosts["AH_ROBOT"], remote]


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


def controller_start_command(hosts: dict[str, str], session: str) -> str:
    """Remote command: a new detached tmux session running ``WALK=1 bash run_real.sh`` (an old session of that name is
    removed first; the pane stays after the controller exits so its last lines can be read).

    Example:
        >>> controller_start_command({"AH_ROBOT_DIR": "/r"}, "ah_sonic")  # doctest: +NORMALIZE_WHITESPACE
        "tmux kill-session -t ah_sonic 2>/dev/null; tmux new-session -d -s ah_sonic -x 200 -y 50
         'cd /r && WALK=1 bash run_real.sh; echo AH_CONTROLLER_EXITED; sleep 86400'"
    """
    s = shlex.quote(session)
    inner = f"cd {shlex.quote(hosts['AH_ROBOT_DIR'])} && WALK=1 bash run_real.sh; echo AH_CONTROLLER_EXITED; sleep 86400"
    return f"tmux kill-session -t {s} 2>/dev/null; tmux new-session -d -s {s} -x 200 -y 50 {shlex.quote(inner)}"


def controller_running_command() -> str:
    """Remote command printing the controller's ``pid name`` line, or nothing.

    Example:
        >>> controller_running_command()
        'pgrep -a -x g1_deploy_onnx_ || true'
    """
    return "pgrep -a -x g1_deploy_onnx_ || true"


def pane_command(session: str, lines: int = 60) -> str:
    """Remote command printing the last ``lines`` lines of the controller's tmux pane.

    Example:
        >>> pane_command("ah_sonic", 20)
        'tmux capture-pane -p -t ah_sonic -S -20'
    """
    return f"tmux capture-pane -p -t {shlex.quote(session)} -S -{int(lines)}"


def soft_stop_command(session: str) -> str:
    """Remote command: Ctrl-C into the controller's tmux session (run_real.sh soft stop).

    Example:
        >>> soft_stop_command("ah_sonic")
        'tmux send-keys -t ah_sonic C-c'
    """
    return f"tmux send-keys -t {shlex.quote(session)} C-c"


def _run(argv: list[str], timeout: float) -> tuple[int, str]:
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
        return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, f"{type(e).__name__}: {e}"


def soft_stop(hosts: dict[str, str], cfg: BringupConfig | None = None,
              run: Callable[[list[str], float], tuple[int, str]] = _run) -> tuple[bool, str]:  # fmt: skip
    """Send the soft stop (Ctrl-C) to the controller's tmux session; ``(sent, message)``.

    Example (a stub stands in for ssh):
        >>> soft_stop({"AH_ROBOT": "u@h"}, run=lambda argv, t: (0, ""))
        (True, 'soft stop sent to tmux session ah_sonic on u@h (hold, ramp to damping, exit)')
        >>> soft_stop({}, run=lambda argv, t: (0, ""))[0]
        False
    """
    cfg = cfg or BringupConfig()
    if not hosts.get("AH_ROBOT"):
        return False, "AH_ROBOT is not set in configs/real/hosts.env"
    rc, out = run(robot_ssh(hosts, soft_stop_command(cfg.tmux_session)), cfg.ssh_timeout_s)
    if rc != 0:
        return False, f"soft stop not sent (ssh exit {rc}): {out[-200:]}"
    return True, f"soft stop sent to tmux session {cfg.tmux_session} on {hosts['AH_ROBOT']} (hold, ramp to damping, exit)"


def run_bringup_steps(c: Any, ask: Callable[..., tuple[bool, str | None]], stand: Callable[[], tuple[int, str]],
                      cfg: BringupConfig | None = None, run: Callable[[list[str], float], tuple[int, str]] = _run,
                      sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:  # fmt: skip
    """Steps 2-4 of the module docstring (the read-only checklist runs before, in ``ui_run.py``).

    Args:
        c: run context (``a.dry_run``, ``em``, ``hosts``). ask: ``ApprovalGate.ask`` (details carry ``moves_robot: True``).
        stand: runs ``g1_task.sh start``; returns ``(exit code, output tail)``. run: ``(argv, timeout) -> (rc, out)``.

    Returns ``{"ok", "steps": [{step, status, summary}]}``; ``status`` is ``ok`` / ``failed`` / ``skipped`` /
    ``rejected``; the first ``failed`` / ``rejected`` step stops the rest (they are not listed).

    Example: see the module docstring; a stubbed robot is in ``tests/unit/test_robot_init.py``.
    """
    cfg = cfg or BringupConfig()
    em, hosts, dry = c.em, c.hosts, bool(c.a.dry_run)
    steps: list[dict[str, Any]] = []

    def card(i: int, name: str, title: str, fn: Callable[[], tuple[str, str]]) -> bool:
        cid = f"b{i}_{name}"
        with em.call_scope(cid):
            em.emit("tool_call_start", call_id=cid, turn=0, skill=f"init_{name}", tool_kind="motion" if name != "locomotion" else "perception",
                    args={"step": title})  # fmt: skip
            t0 = time.time()
            try:
                status, summary = fn()
            except Exception as e:  # noqa: BLE001 - a failed step is a card, not a crash
                status, summary = "failed", f"{type(e).__name__}: {e}"[:300]
            mark = {"ok": "PASS", "failed": "FAIL", "skipped": "SKIPPED", "rejected": "REJECTED"}[status]
            em.emit("tool_call_result", call_id=cid, turn=0, skill=f"init_{name}", status="failed" if status in ("failed", "rejected") else "ok",
                    error_code={"failed": "INIT_CHECK_FAILED", "rejected": "USER_REJECTED"}.get(status), summary=f"{mark}: {summary}"[:300],
                    duration_s=time.time() - t0, data={"check": status})  # fmt: skip
        steps.append({"step": name, "status": status, "summary": summary})
        return status in ("ok", "skipped")

    def ssh(remote: str, timeout: float | None = None) -> tuple[int, str]:
        return run(robot_ssh(hosts, remote), timeout or cfg.ssh_timeout_s)

    def locomotion() -> tuple[str, str]:
        if dry:
            return "skipped", "dry run: built-in locomotion not read"
        rc, out = ssh(loco_mode_command(hosts))
        m = parse_loco_mode(out)
        if m is None:
            return "failed", f"cannot read the locomotion mode (ssh exit {rc}): {out[-200:]}"
        name = (m.get("mode") or {}).get("name") or ""
        if not name:
            return "ok", "built-in locomotion already released (low-level control free)"
        ok, note = ask("release_builtin_locomotion", {"mode": name},
                       f"Release Unitree built-in locomotion (mode '{name}'): the robot goes LIMP", {
                           "moves_robot": True, "warning": "the robot goes limp: it must hang on the gantry, E-stop in hand",
                           "command": "MotionSwitcherClient.ReleaseMode() on the robot"})  # fmt: skip
        if not ok:
            return "rejected", f"release rejected{': ' + note if note else ''}; the SONIC controller cannot start"
        rc, out = ssh(loco_mode_command(hosts, release=True, tries=cfg.release_tries), cfg.ssh_timeout_s + 2 * cfg.release_tries)
        m = parse_loco_mode(out)
        left = ((m or {}).get("mode") or {}).get("name")
        if m is None or left:
            return "failed", f"built-in locomotion still active ({left!r}) after {cfg.release_tries} release tries: {out[-200:]}"
        return "ok", f"released built-in locomotion (was '{name}')"

    def controller() -> tuple[str, str]:
        if dry:
            return "skipped", "dry run: controller not started (a real run: WALK=1 bash run_real.sh in tmux on the robot)"
        rc, out = ssh(controller_running_command())
        if rc != 0:
            return "failed", f"cannot reach {hosts.get('AH_ROBOT')} over ssh: {out[-200:]}"
        if out.strip():
            return "ok", f"SONIC controller already running: {out.splitlines()[0][:120]}"
        ok, note = ask("start_sonic_controller", {"session": cfg.tmux_session},
                       "Start the SONIC controller (WALK=1 bash run_real.sh): the robot ramps to standing over 3 s", {
                           "moves_robot": True, "command": f"WALK=1 bash run_real.sh in tmux session {cfg.tmux_session} on {hosts.get('AH_ROBOT')}",
                           "warning": "robot on the gantry, E-stop in hand, built-in locomotion released; its 'yes' prompt is answered by this approval"})  # fmt: skip
        if not ok:
            return "rejected", f"controller start rejected{': ' + note if note else ''}"
        rc, out = ssh(controller_start_command(hosts, cfg.tmux_session))
        if rc != 0:
            return "failed", f"tmux start failed (ssh exit {rc}): {out[-200:]}"
        t0, pane = time.monotonic(), ""
        while time.monotonic() - t0 < cfg.prompt_timeout_s:  # run_real.sh checks, then asks "Type 'yes' to start"
            _, pane = ssh(pane_command(cfg.tmux_session))
            if "Type 'yes'" in pane or "AH_CONTROLLER_EXITED" in pane:
                break
            sleep(cfg.poll_s)
        if "Type 'yes'" not in pane:
            return "failed", "run_real.sh did not reach its 'yes' prompt: " + " | ".join(pane.strip().splitlines()[-4:])[-300:]
        ssh(f"tmux send-keys -t {shlex.quote(cfg.tmux_session)} yes Enter")
        t0 = time.monotonic()
        while time.monotonic() - t0 < cfg.init_done_timeout_s:
            _, pane = ssh(pane_command(cfg.tmux_session, 200))
            if "Init Done" in pane or "AH_CONTROLLER_EXITED" in pane:
                break
            sleep(cfg.poll_s)
        if "Init Done" not in pane:
            return "failed", "controller did not reach 'Init Done': " + " | ".join(pane.strip().splitlines()[-4:])[-300:]
        _, out = ssh(controller_running_command())
        if not out.strip():
            return "failed", "'Init Done' printed but no g1_deploy_onnx_ process is running"
        return "ok", f"SONIC controller running (tmux {cfg.tmux_session}): {out.splitlines()[0][:100]}"

    def stand_step() -> tuple[str, str]:
        if dry:
            return "skipped", "dry run: a real run would now: scripts/real/g1_task.sh start"
        ok, note = ask("stand", {}, "Stand: scripts/real/g1_task.sh start (the robot stands under the policy)", {
            "moves_robot": True, "command": "scripts/real/g1_task.sh start"})  # fmt: skip
        if not ok:
            return "rejected", f"stand rejected{': ' + note if note else ''}"
        rc, tail = stand()
        return ("ok" if rc == 0 else "failed"), f"g1_task.sh start exit {rc}: {tail[-200:]}"

    if not dry and not hosts.get("AH_ROBOT"):
        card(0, "locomotion", "built-in locomotion", lambda: ("failed", "AH_ROBOT is not set in configs/real/hosts.env"))
        return {"ok": False, "steps": steps}
    for i, (n, t, fn) in enumerate((("locomotion", "Unitree built-in locomotion released", locomotion),
                                    ("controller", "SONIC controller (WALK=1) running", controller),
                                    ("stand", "stand under the policy", stand_step))):  # fmt: skip
        if not card(i, n, t, fn):
            break
    return {"ok": all(s["status"] in ("ok", "skipped") for s in steps) and len(steps) == 3, "steps": steps}
