"""Robot side of a task-loop motion over the run's one :class:`~agentic_humanoids.real.robot_link.RobotLink` (every
command logged to ``commands.jsonl``; no extra ssh connections): what ``scripts/real/g1_task.sh`` push / stream / run do,
as async calls.

* :meth:`RobotTransport.copy_dir` -- the checked reference folder to ``<AH_ROBOT_DEPLOY_DIR>/reference/<stream.remote_subdir>/
  <motion_id>/`` (g1_task.sh push copies to ``reference/ah_<run>/<motion>``): a gzip tar, base64 in
  ``stream.chunk_bytes`` pieces (one ssh argument stays far below Linux's 128 KB limit), unpacked on the robot and
  verified file by file (sha256) against the local folder. Nothing is streamed unless the copy verifies.
* :meth:`RobotTransport.controller_ok` -- a controller runs (``pgrep -x g1_deploy_onnx_``) in walk mode (its arguments
  hold ``--input-type zmq_manager``: run_real.sh WALK=1, the UI's Init), as ``g1_task.sh stream`` checks.
* :meth:`RobotTransport.stream` -- ``python3 $AH_ROBOT_DIR/ah_tools/stream_motion.py <dir> --port <AH_ROBOT_ZMQ_PORT>
  --manager``: switches the controller to streamed-motion mode and sends every frame; the controller plays it at once
  and holds the last frame.
* :meth:`RobotTransport.planner_walk` -- ``sonic_planner.py walk <walk.json>`` (closed loop on leg odometry with
  ``walk.odometry``: ``CYCLONEDDS_HOME=$AH_ROBOT_CYCLONEDDS_HOME $AH_ROBOT_SIM_PY ... --odom-iface $AH_ROBOT_IFACE``).
* :meth:`RobotTransport.soft_stop` -- ``stream.stop_on_breach``: ``ctrl_c`` = Ctrl-C into the controller's tmux session
  (``real.robot_init.soft_stop_command``: run_real.sh holds, ramps to damping, exits) or ``planner_idle`` =
  ``sonic_planner.py idle`` (back to planner standing).

Example (commands only; ``tests/unit/test_taskloop_motion.py`` runs them against a fake robot):
    >>> from agentic_humanoids.taskloop.motion.config import MotionTrackConfig
    >>> t = RobotTransport(None, {"AH_ROBOT_DIR": "/r", "AH_ROBOT_DEPLOY_DIR": "/r/deploy"}, MotionTrackConfig())
    >>> t.remote_dir("tl1_reach"), t.stream_command("/r/deploy/reference/ah_taskloop/tl1_reach")
    ('/r/deploy/reference/ah_taskloop/tl1_reach', 'python3 /r/ah_tools/sonic_planner.py release --port 5556 && python3 /r/ah_tools/stream_motion.py /r/deploy/reference/ah_taskloop/tl1_reach --port 5556 --manager')
    >>> t.soft_stop_command()
    'tmux send-keys -t ah_sonic C-c'
"""

from __future__ import annotations

import base64
import hashlib
import io
import re
import shlex
import tarfile
from pathlib import Path
from typing import Any

from agentic_humanoids.real.bringup_config import BringupConfig
from agentic_humanoids.real.robot_init import soft_stop_command, walk_mode_command
from agentic_humanoids.taskloop.motion.config import MotionTrackConfig

__all__ = ["RobotTransport", "pack_dir"]

_SAFE = re.compile(r"^[~A-Za-z0-9_./-]+$")


def pack_dir(d: str | Path) -> tuple[bytes, dict[str, str]]:
    """gzip tar of the files of ``d`` (flat, names only) and their sha256 digests.

    Example:
        >>> import tempfile; d = Path(tempfile.mkdtemp()); _ = (d / "a.csv").write_text("x")
        >>> blob, sums = pack_dir(d); sums["a.csv"][:8], blob[:2] == b"\\x1f\\x8b"
        ('2d711642', True)
    """
    buf = io.BytesIO()
    sums = {}
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in sorted(Path(d).iterdir()):
            if p.is_file():
                tf.add(p, arcname=p.name)
                sums[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return buf.getvalue(), sums


class RobotTransport:
    """Copy / check / stream / walk / stop on the robot over ``link`` (module docstring).

    Args:
        link: the run's ``RobotLink`` (``run(cmd, step=, timeout=)``). hosts: ``configs/real/hosts.env`` values
        (``AH_ROBOT_DIR``, ``AH_ROBOT_DEPLOY_DIR``, ``AH_ROBOT_ZMQ_PORT``, odometry keys). mc: motion-track config.
        bringup: ``real.bringup`` settings (tmux session, default ZMQ port).

    Example: see the module docstring.
    """

    def __init__(self, link: Any, hosts: dict[str, str], mc: MotionTrackConfig, bringup: BringupConfig | None = None) -> None:
        self.link, self.hosts, self.mc, self.bringup = link, hosts, mc, bringup or BringupConfig()
        for k in ("AH_ROBOT_DIR", "AH_ROBOT_DEPLOY_DIR"):
            v = hosts.get(k, "")
            if v and not _SAFE.match(v):
                raise ValueError(f"{k}={v!r}: only letters, digits, ~ _ . / - allowed")
        self.port = int(hosts.get("AH_ROBOT_ZMQ_PORT") or self.bringup.zmq_port_default)

    def _need(self, k: str) -> str:
        v = self.hosts.get(k)
        if not v:
            raise ValueError(f"{k} is not set in configs/real/hosts.env")
        return v.rstrip("/")

    @property
    def tools(self) -> str:
        """``$AH_ROBOT_DIR/ah_tools`` (installed by ``g1_task.sh setup``)."""
        return self._need("AH_ROBOT_DIR") + "/ah_tools"

    def remote_dir(self, motion_id: str) -> str:
        """Where a motion's reference folder goes on the robot.

        Example: see the module docstring.
        """
        if not re.match(r"^[A-Za-z0-9_.-]+$", motion_id):
            raise ValueError(f"bad motion id {motion_id!r}")
        return f"{self._need('AH_ROBOT_DEPLOY_DIR')}/reference/{self.mc.stream.remote_subdir}/{motion_id}"

    def stream_command(self, remote_dir: str) -> str:
        """``sonic_planner.py release`` (stops a look-lower squat holder and stands; a no-op without one), then
        ``stream_motion.py <dir> --port <port> --manager``.

        Example:
            >>> RobotTransport(None, {"AH_ROBOT_DIR": "/r"}, MotionTrackConfig()).stream_command("/r/m")
            'python3 /r/ah_tools/sonic_planner.py release --port 5556 && python3 /r/ah_tools/stream_motion.py /r/m --port 5556 --manager'
        """
        rel = f"python3 {self.tools}/sonic_planner.py release --port {self.port}"
        return f"{rel} && python3 {self.tools}/stream_motion.py {remote_dir} --port {self.port} --manager"

    def walk_command(self, remote_json: str, log_path: str | None = None) -> str:
        """``sonic_planner.py walk`` (closed loop on odometry when ``walk.odometry`` and the hosts keys are set).

        Example:
            >>> t = RobotTransport(None, {"AH_ROBOT_DIR": "/r"}, MotionTrackConfig()); t.walk_command("/r/w.json")
            'python3 /r/ah_tools/sonic_planner.py walk /r/w.json --port 5556'
        """
        h = self.hosts
        base = f"{self.tools}/sonic_planner.py walk {remote_json} --port {self.port}"
        if self.mc.walk.odometry and h.get("AH_ROBOT_SIM_PY") and h.get("AH_ROBOT_IFACE") and h.get("AH_ROBOT_CYCLONEDDS_HOME"):
            log = f" --log {log_path}" if log_path else ""
            return f"CYCLONEDDS_HOME={h['AH_ROBOT_CYCLONEDDS_HOME']} {h['AH_ROBOT_SIM_PY']} {base} --odom-iface {h['AH_ROBOT_IFACE']}{log}"
        return f"python3 {base}"

    def soft_stop_command(self) -> str:
        """The breach stop (``stream.stop_on_breach``).

        Example: see the module docstring.
        """
        if self.mc.stream.stop_on_breach == "planner_idle":
            return f"python3 {self.tools}/sonic_planner.py idle --port {self.port}"
        return soft_stop_command(self.bringup.tmux_session)

    async def copy_dir(self, local_dir: str | Path, remote_dir: str, *, step: str = "copy") -> tuple[bool, str]:
        """Copy and verify (sha256 per file); ``(ok, message)``. The remote folder is replaced.

        Example: ``tests/unit/test_taskloop_motion.py`` (fake robot).
        """
        blob, sums = pack_dir(local_dir)
        b64 = base64.b64encode(blob).decode()
        rq = shlex.quote(remote_dir)
        tmp = shlex.quote(remote_dir.rstrip("/") + ".b64")
        to = self.mc.stream.copy_timeout_s
        r = await self.link.run(f"rm -rf {rq} {tmp} && mkdir -p {rq}", step=step, timeout=to)
        if not r.ok:
            return False, f"cannot create {remote_dir}: {r.cause()}"
        n = self.mc.stream.chunk_bytes
        for i in range(0, len(b64), n):
            r = await self.link.run(f"printf %s {b64[i:i + n]} >> {tmp}", step=step, timeout=to)
            if not r.ok:
                return False, f"copy chunk {i // n} failed: {r.cause()}"
        r = await self.link.run(f"base64 -d {tmp} | tar xzf - -C {rq} && rm -f {tmp} && cd {rq} && sha256sum -- *", step=step, timeout=to)
        if not r.ok:
            return False, f"unpack in {remote_dir} failed: {r.cause()}"
        got = {ln.split()[1].lstrip("*"): ln.split()[0] for ln in r.stdout.strip().splitlines() if len(ln.split()) == 2}
        if got != sums:
            bad = sorted(set(sums) ^ set(got) | {k for k in sums if got.get(k) != sums[k]})
            return False, f"copy to {remote_dir} does not verify: {bad[:4]}"
        return True, f"{len(sums)} files ({len(blob) // 1024} KB gz) -> {remote_dir}, sha256 verified"

    async def controller_ok(self, *, step: str = "controller") -> tuple[bool, str]:
        """A controller runs, in walk mode (``--input-type zmq_manager``); ``(ok, message)``.

        Example: ``tests/unit/test_taskloop_motion.py`` (fake robot).
        """
        r = await self.link.run("pgrep -x g1_deploy_onnx_", step=step, timeout=10.0)
        if r.rc == 1:
            return False, "no controller running on the robot (Init, or WALK=1 bash run_real.sh)"
        if not r.ok:
            return False, f"cannot check the controller: {r.cause()}"
        r = await self.link.run(walk_mode_command(), step=step, timeout=10.0)
        if not r.ok or "--input-type zmq_manager" not in r.stdout:
            return False, "the controller is not in walk mode (not started with WALK=1 / Init): streamed motions would be ignored"
        return True, "controller running in walk mode"

    async def stream(self, remote_dir: str, *, step: str = "stream") -> Any:
        """Run ``stream_motion.py --manager`` (returns the ``CommandResult``; it exits once every frame is sent).

        Example: ``tests/unit/test_taskloop_motion.py`` (fake robot).
        """
        return await self.link.run(self.stream_command(remote_dir), step=step, timeout=self.mc.stream.stream_timeout_s)

    async def planner_walk(self, remote_json: str, duration_s: float, *, log_path: str | None = None, step: str = "walk") -> Any:
        """Run ``sonic_planner.py walk`` (blocks for the walk; the ``CommandResult``).

        Example: ``tests/unit/test_taskloop_motion.py`` (fake robot).
        """
        return await self.link.run(self.walk_command(remote_json, log_path), step=step,
                                   timeout=duration_s + self.mc.stream.walk_timeout_margin_s)  # fmt: skip

    async def soft_stop(self, *, step: str = "soft_stop") -> tuple[bool, str]:
        """Send the breach stop over the link; ``(sent, message)``.

        Example: ``tests/unit/test_taskloop_motion.py`` (fake robot).
        """
        cmd = self.soft_stop_command()
        r = await self.link.run(cmd, step=step, timeout=self.bringup.soft_stop_timeout_s)
        return (r.ok, f"{cmd}: {'sent' if r.ok else r.cause()}")
