"""Async ssh link to one robot computer: one multiplexed OpenSSH connection per run, every command logged.

:class:`RobotLink` replaces the ``subprocess.run(["ssh", ...])``-per-call and poll-and-sleep code of the bring-up:

* **One connection.** The first command starts an OpenSSH master (``ControlMaster=yes``, ``-N -f``: it forks to the
  background after authentication) on a control socket ``<short tmp dir>/%C`` (``%C`` is a 40-character hash, so the
  path stays under the 104-byte unix socket limit wherever the run folder lives). Every command then runs as a mux
  client of it (``ControlMaster=no``: if the master is gone ssh connects directly instead, so a dead master costs
  speed, never correctness). Starting the master is serialised by an :class:`asyncio.Lock`, so checks gathered
  concurrently share one master instead of racing to create several; it is tried once per link (if it fails, e.g. the
  robot is unreachable, every command connects on its own and reports its own ssh error). ``ControlPersist`` is short
  (``real.bringup.control_persist_s``): a run that dies without :meth:`RobotLink.close` leaves no ssh behind for
  long; :meth:`RobotLink.close` ends it at once (``ssh -O exit``) and removes the socket folder.
* **Timeouts and cancellation, on both ends.** Each command is a local child process in its own session, awaited
  under :func:`asyncio.wait_for`. On the robot it runs inside :func:`remote_wrapper` with its stdin from
  ``/dev/null``; the wrapper watches the ssh session's stdin (a pipe we never write) and kills the command's process
  group when it closes. Killing the local ssh alone is not enough: sshd leaves a non-tty command running after the
  channel closes (measured: a timed-out ``sleep 20`` kept running on the far side), and on a robot a timed-out
  ``sonic_planner.py start`` must not go through later. So on timeout *or* cancellation we close that pipe (the remote
  command is killed), give it ``stream_close_grace_s``, then SIGTERM / SIGKILL the local process group and reap it
  (under :func:`asyncio.shield`) before the exception propagates. If the whole run is SIGKILLed, the pipe closes with
  it and the remote side still cleans up. The pipe must stay open for as long as the command runs, so output is
  collected with :func:`_collect` (stdout, stderr and the exit gathered), **never** ``Process.communicate()``: since
  Python 3.12 ``communicate()`` closes stdin even when it has no input, which would make the watchdog kill every
  command the moment it starts (measured: rc 143, no output, on 3.12 / 3.13). Works on Python 3.10 and later.
* **Streams.** :meth:`RobotLink.stream_lines` runs a remote reader (e.g. ``tail -F <log>``) in the same wrapper:
  leaving the ``async with`` block closes our end of the pipe, the remote shell kills the reader, ssh exits; after
  ``stream_close_grace_s`` the local ssh is killed anyway. Output is read in chunks, so a
  prompt without a newline (run_real.sh's ``Type 'yes' to start:``) is still seen. Terminal escape codes are removed.
  stderr is drained by a background task for the life of the stream (its last ``max_field_bytes`` kept): a stream
  that only read stdout would let ssh block on a full stderr pipe (about 64 KB of ``tail: file truncated`` notices or
  ssh warnings) and stop forwarding stdout, ending in a spurious :class:`LineTimeout`.
* **Waiting for a line.** :meth:`LineStream.wait_for` returns the first line holding an ``ok`` pattern, or raises
  :class:`FailPatternSeen` (a ``fail`` pattern came first; lines holding an ``ignore`` pattern, e.g. run_real.sh's
  non-fatal ``WARNING:`` lines, are never taken as failures), :class:`LineTimeout` or :class:`StreamClosed`; each
  carries the last ``output_tail_lines`` lines for the failure card.
* **Logging.** Every command gets an id (``c0001``...), is logged to ``bringup.log`` at start and end (the
  ``CMD_ID`` contextvar is set while it runs), and its full record goes to ``commands.jsonl``
  (:mod:`~agentic_humanoids.real.run_log`).

Example (a stand-in ``ssh`` that runs the command locally; tests do the same with a script on ``PATH``):
    >>> import asyncio, os, stat, tempfile
    >>> from agentic_humanoids.real.bringup_config import BringupConfig
    >>> d = tempfile.mkdtemp(); fake = os.path.join(d, "ssh")
    >>> _ = open(fake, "w").write(FAKE_SSH_SCRIPT); os.chmod(fake, stat.S_IRWXU)
    >>> async def demo():
    ...     async with RobotLink("u@robot", BringupConfig(), ssh=fake) as link:
    ...         r = await link.run("echo hello; echo oops >&2; exit 3", step="demo")
    ...         t = await link.run("sleep 5", step="demo", timeout=0.2)
    ...         line = await link.wait_for_line("printf 'a\\\\nType yes: '; sleep 5", ["Type yes"], ["Error"], timeout=3)
    ...     return r.rc, r.stdout, r.cause(), t.timed_out, t.rc, line
    >>> asyncio.run(demo())
    (3, 'hello\\n', 'oops', True, None, 'Type yes: ')
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import logging
import os
import re
import shlex
import shutil
import signal
import tempfile
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

from agentic_humanoids.real.bringup_config import BringupConfig
from agentic_humanoids.real.run_log import CMD_ID, LOGGER_NAME, STEP, CommandLog, cap_text, iso, next_cmd_id

__all__ = ["CommandResult", "LinkError", "LineWaitError", "FailPatternSeen", "LineTimeout", "StreamClosed", "RobotLink",
           "LineStream", "strip_ansi", "control_dir", "remote_wrapper", "in_daemon_thread", "run_local", "FAKE_SSH_SCRIPT"]  # fmt: skip

log = logging.getLogger(LOGGER_NAME + ".link")

#: unix domain socket paths are limited to 104 bytes on macOS (108 on Linux); %C expands to 40 hex characters
_SOCK_MAX = 100
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[()][A-Z0-9]|\x1b[=>]")
_READ_CHUNK = 65536


def strip_ansi(s: str) -> str:
    """Remove terminal escape sequences and carriage-return overdraws (tmux pipe-pane output is raw terminal output).

    Example:
        >>> strip_ansi("\\x1b[1;32mInit Done\\x1b[0m"), strip_ansi("50%\\r100%")
        ('Init Done', '100%')
    """
    s = _ANSI_RE.sub("", s)
    if "\r" in s:
        parts = [p for p in s.split("\r") if p]
        s = parts[-1] if parts else ""
    return s


def control_dir(base: str | Path | None = None) -> Path:
    """A new private folder for the ssh control socket: in ``base`` when ``base/<40-char hash>`` fits the unix socket
    limit, else in ``/tmp`` (short on every OS; macOS's ``$TMPDIR`` is too long), else the system temp dir.

    Example:
        >>> p = control_dir(); len(str(p)) + 41 <= 100, oct(p.stat().st_mode)[-3:]
        (True, '700')
        >>> p.rmdir()
    """
    for parent in (base, "/tmp", tempfile.gettempdir()):
        if parent is None or not Path(parent).is_dir():
            continue
        if len(str(Path(parent).resolve())) + len("/ah-ssh-xxxxxxxx/") + 40 <= _SOCK_MAX:
            return Path(tempfile.mkdtemp(prefix="ah-ssh-", dir=str(Path(parent).resolve())))
    raise OSError("no folder short enough for an ssh control socket (set TMPDIR to a short path)")


def remote_wrapper(cmd: str) -> str:
    """Remote ``bash -c`` program that runs ``cmd`` (stdin ``/dev/null``) and kills it when the ssh session's stdin
    closes (EOF): a timed-out or cancelled command, or a ``tail -F``, never outlives the local ssh. ``set -m`` gives
    ``cmd`` its own process group so the kill reaches all of it; the exit code is ``cmd``'s.

    Example:
        >>> w = remote_wrapper("tail -F /x.log"); w.startswith("bash -c "), "(tail -F /x.log) </dev/null 2>&4" in w, "kill -TERM -- -$p" in w
        (True, True, True)
    """
    # fd 3: the session's stdin (watched); fd 4: the real stderr (the command's); the wrapper's own stderr goes to
    # /dev/null so bash's job-control notices ("[1]+ Done ...") never mix into the command's output
    prog = (f"set -m; exec 3<&0 4>&2 2>/dev/null; ({cmd}) </dev/null 2>&4 3<&- 4>&- & p=$!; "
            "(read -r _ <&3; kill -TERM -- -$p) </dev/null 4>&- & w=$!; "
            "wait $p; rc=$?; kill $w; exit $rc")  # fmt: skip
    return "bash -c " + shlex.quote(prog)


async def in_daemon_thread(fn: Any, *args: Any) -> Any:
    """Await a blocking call on a **daemon** thread. Unlike :func:`asyncio.to_thread` (whose worker threads the
    interpreter joins at exit), a call stuck in blocking I/O cannot hold up the process after its awaiter is cancelled
    or timed out; the result is then dropped.

    Example:
        >>> import asyncio
        >>> asyncio.run(in_daemon_thread(sum, [1, 2, 3]))
        6
    """
    import threading

    loop = asyncio.get_running_loop()
    fut: asyncio.Future[Any] = loop.create_future()

    def done(ok: bool, value: Any) -> None:
        if not fut.done():
            (fut.set_result if ok else fut.set_exception)(value)

    def target() -> None:
        try:
            r = fn(*args)
        except BaseException as e:  # noqa: BLE001 - handed to the awaiting task
            with contextlib.suppress(RuntimeError):  # loop already closed: nobody waits any more
                loop.call_soon_threadsafe(done, False, e)
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(done, True, r)

    threading.Thread(target=target, name=f"ah-blocking-{getattr(fn, '__name__', 'call')}", daemon=True).start()
    return await fut


@dataclass
class CommandResult:
    """One finished command: exit code (None when killed), full output, timing, ids.

    Example:
        >>> r = CommandResult("c0007", "stand", "u@h", "pgrep -x x", ("ssh", "u@h", "pgrep -x x"), 1, "", "", 0.0, 0.25)
        >>> r.ok, r.duration_s, r.cause(), r.short()
        (False, 0.25, 'exit 1', 'c0007 `pgrep -x x` (exit 1, 0.25 s)')
    """

    cmd_id: str
    step: str
    target: str
    remote: str
    argv: tuple[str, ...]
    rc: int | None
    stdout: str
    stderr: str
    start: float
    end: float
    timed_out: bool = False
    cancelled: bool = False

    @property
    def ok(self) -> bool:
        """Exit code 0.

        Example: see the class docstring.
        """
        return self.rc == 0

    @property
    def duration_s(self) -> float:
        """Wall time in seconds.

        Example: see the class docstring.
        """
        return round(self.end - self.start, 3)

    def lines(self, n: int = 12) -> list[str]:
        """Last ``n`` non-empty lines of stdout then stderr.

        Example:
            >>> CommandResult("c", "s", "t", "r", (), 0, "a\\nb\\n", "e\\n", 0, 0).lines(2)
            ['b', 'e']
        """
        out = [x for x in (self.stdout + "\n" + self.stderr).splitlines() if x.strip()]
        return out[-n:]

    def cause(self) -> str:
        """One line on why it failed: timeout, the last stderr line, the last stdout line, or the exit code.

        Example: see the class docstring.
        """
        if self.timed_out:
            return f"timed out after {self.duration_s:g} s"
        if self.cancelled:
            return "cancelled"
        for text in (self.stderr, self.stdout):
            ls = [x.strip() for x in text.splitlines() if x.strip()]
            if ls and not self.ok:
                return ls[-1][:300]
        return f"exit {self.rc}"

    def short(self) -> str:
        """``<id> `<remote>` (exit N, T s)`` for a card.

        Example: see the class docstring.
        """
        what = "timed out" if self.timed_out else "cancelled" if self.cancelled else f"exit {self.rc}"
        rem = self.remote if len(self.remote) <= 120 else self.remote[:117] + "..."
        return f"{self.cmd_id} `{rem}` ({what}, {self.duration_s:g} s)"

    def record(self, max_bytes: int) -> dict[str, Any]:
        """The ``commands.jsonl`` object (stdout / stderr capped at ``max_bytes`` each, with a marker).

        Example:
            >>> CommandResult("c1", "s", "t", "true", ("ssh",), 0, "x" * 2000, "", 0, 1).record(1024)["stdout"].count("truncated")
            1
        """
        return {"id": self.cmd_id, "step": self.step, "target": self.target, "remote": self.remote, "argv": list(self.argv),
                "start": iso(self.start), "end": iso(self.end), "duration_s": self.duration_s, "rc": self.rc,
                "timed_out": self.timed_out, "cancelled": self.cancelled,
                "stdout": cap_text(self.stdout, max_bytes), "stderr": cap_text(self.stderr, max_bytes)}  # fmt: skip


class LinkError(Exception):
    """Base of the link's errors."""


class LineWaitError(LinkError):
    """A line wait did not see an ok pattern. ``lines``: the last lines read; ``cmd_id`` / ``remote``: the stream.

    Example:
        >>> e = LineTimeout("no 'Init Done' within 1 s", lines=["a", "b"], cmd_id="c0003", remote="tail -F x")
        >>> str(e), e.lines, e.cause
        ("no 'Init Done' within 1 s", ['a', 'b'], "no 'Init Done' within 1 s")
    """

    def __init__(self, message: str, *, lines: Sequence[str] = (), cmd_id: str = "-", remote: str = "",
                 matched: str | None = None) -> None:  # fmt: skip
        super().__init__(message)
        self.lines, self.cmd_id, self.remote, self.matched = list(lines), cmd_id, remote, matched

    @property
    def cause(self) -> str:
        """The matched line (fail pattern) or the message.

        Example: see the class docstring.
        """
        return self.matched or str(self)


class FailPatternSeen(LineWaitError):
    """A fail pattern appeared before any ok pattern (``matched``: that line)."""


class LineTimeout(LineWaitError):
    """No ok pattern within the timeout."""


class StreamClosed(LineWaitError):
    """The stream ended (remote reader exited, link dropped) before an ok pattern."""


async def _reap(proc: asyncio.subprocess.Process, grace_s: float = 0.5) -> None:
    """SIGTERM the child's process group, SIGKILL after ``grace_s``, wait for it."""
    if proc.returncode is not None:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, sig)
        try:
            await asyncio.wait_for(proc.wait(), grace_s)
            return
        except asyncio.TimeoutError:
            continue
    await proc.wait()


async def _collect(proc: asyncio.subprocess.Process) -> tuple[bytes, bytes]:
    """Read stdout and stderr to EOF (each only when it is a pipe) while waiting for the exit, all concurrently, and
    **leave stdin alone**: unlike ``Process.communicate()`` (which closes stdin on Python 3.12+ even without input)
    the watchdog pipe of :func:`remote_wrapper` stays open until the caller closes it.

    Example:
        >>> import asyncio
        >>> async def demo():
        ...     p = await asyncio.create_subprocess_exec("sh", "-c", "read x || echo eof; echo out; echo err >&2",
        ...         stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        ...     p.stdin.write(b"keep\\n"); out, err = await _collect(p); p.stdin.close()
        ...     return p.returncode, out, err
        >>> asyncio.run(demo())
        (0, b'out\\n', b'err\\n')
    """

    async def read(stream: asyncio.StreamReader | None) -> bytes:
        return await stream.read() if stream is not None else b""

    out, err, _ = await asyncio.gather(read(proc.stdout), read(proc.stderr), proc.wait())
    return out, err


async def _drain(stream: asyncio.StreamReader, buf: bytearray, cap: int) -> None:
    """Read ``stream`` to EOF into ``buf``, keeping only its last ``cap`` bytes (a stream's stderr: never let the
    writer block on a full pipe)."""
    while chunk := await stream.read(_READ_CHUNK):
        buf += chunk
        if len(buf) > cap:
            del buf[: len(buf) - cap]


class LineStream:
    """Lines of one running stream command (made by :meth:`RobotLink.stream_lines`). ``async for line in stream`` or
    :meth:`wait_for`. ``tail``: the last ``output_tail_lines`` lines seen.

    Example: see :class:`RobotLink`.
    """

    def __init__(self, proc: asyncio.subprocess.Process, cmd_id: str, remote: str, tail_n: int, keep_all: bool = True) -> None:
        self.proc, self.cmd_id, self.remote, self.keep_all = proc, cmd_id, remote, keep_all
        self.tail: collections.deque[str] = collections.deque(maxlen=tail_n)
        self.all_lines: list[str] = []  # every line (keep_all), else empty: a long-lived stream keeps only ``tail``
        self.n_lines = 0
        self._pending: list[str] = []  # complete lines not yet handed out
        self._partial = ""  # text after the last newline (a prompt)
        self._eof = False

    async def _fill(self) -> bool:
        """Read one chunk; False at EOF."""
        if self._eof:
            return False
        assert self.proc.stdout is not None
        chunk = await self.proc.stdout.read(_READ_CHUNK)
        if not chunk:
            self._eof = True
            if self._partial.strip():
                self._push(self._partial)
            self._partial = ""
            return False
        text = self._partial + chunk.decode("utf-8", "replace")
        *done, self._partial = text.split("\n")
        for raw in done:
            self._push(raw)
        return True

    def _push(self, raw: str) -> None:
        line = strip_ansi(raw.rstrip("\r"))
        self.tail.append(line)
        self.n_lines += 1
        if self.keep_all:
            self.all_lines.append(line)
        self._pending.append(line)
        log.debug("%s| %s", self.cmd_id, line)

    def __aiter__(self) -> AsyncIterator[str]:
        return self._iter()

    async def _iter(self) -> AsyncIterator[str]:
        while True:
            while self._pending:
                yield self._pending.pop(0)
            if not await self._fill():
                while self._pending:
                    yield self._pending.pop(0)
                return

    @property
    def partial(self) -> str:
        """The current unterminated line (escape codes removed).

        Example: see :class:`RobotLink`.
        """
        return strip_ansi(self._partial)

    async def wait_for(self, ok: Sequence[str], fail: Sequence[str] = (), timeout: float = 30.0,
                       ignore: Sequence[str] = ()) -> str:  # fmt: skip
        """The first line (complete, or the unterminated one) holding an ``ok`` substring; raises
        :class:`FailPatternSeen`, :class:`LineTimeout` or :class:`StreamClosed`. A line holding an ``ignore`` substring
        is never a failure (it may still be the ``ok`` line). Lines already consumed by an earlier wait are not looked
        at again.

        Example: see :class:`RobotLink`.
        """

        def hit(line: str, pats: Sequence[str]) -> bool:
            return any(p in line for p in pats)

        def failed(line: str) -> bool:
            return hit(line, fail) and not hit(line, ignore)

        async def scan() -> str:
            while True:
                while self._pending:
                    line = self._pending.pop(0)
                    if failed(line):
                        raise FailPatternSeen(f"fail pattern in output: {line.strip()[:200]}", lines=list(self.tail),
                                              cmd_id=self.cmd_id, remote=self.remote, matched=line.strip())  # fmt: skip
                    if hit(line, ok):
                        return line
                p = self.partial
                if p and failed(p):
                    raise FailPatternSeen(f"fail pattern in output: {p.strip()[:200]}", lines=[*self.tail, p], cmd_id=self.cmd_id,
                                          remote=self.remote, matched=p.strip())  # fmt: skip
                if p and hit(p, ok):
                    return p
                if not await self._fill():
                    if self._pending:
                        continue
                    raise StreamClosed(f"stream ended (exit {await self.proc.wait()}) before {list(ok)}", lines=list(self.tail),
                                       cmd_id=self.cmd_id, remote=self.remote)  # fmt: skip

        try:
            return await asyncio.wait_for(scan(), timeout)
        except asyncio.TimeoutError:
            raise LineTimeout(f"no {' / '.join(repr(x) for x in ok)} within {timeout:g} s", lines=list(self.tail),
                              cmd_id=self.cmd_id, remote=self.remote) from None  # fmt: skip


class RobotLink:
    """Async ssh to ``target`` (``user@host``), see the module docstring.

    Args:
        target: ssh destination. cfg: ``real.bringup`` settings. commands: ``commands.jsonl`` writer (None: not written).
        multiplex: False for a one-shot link (e.g. the server's Soft stop): no master, plain ssh per command.
        control_base: where the control-socket folder goes when short enough (e.g. the run folder).
        ssh: the ssh executable (tests put a stand-in first on ``PATH`` or pass its path).

    Example: see the module docstring.
    """

    def __init__(self, target: str, cfg: BringupConfig | None = None, *, commands: CommandLog | None = None,
                 multiplex: bool = True, control_base: str | Path | None = None, ssh: str = "ssh") -> None:  # fmt: skip
        if not target or target.startswith("-"):
            raise ValueError(f"bad ssh target {target!r}")
        self.target, self.cfg, self.commands, self.multiplex, self.ssh = target, cfg or BringupConfig(), commands, multiplex, ssh
        self._control_base = control_base
        self._ctl_dir: Path | None = None
        self._master_lock = asyncio.Lock()
        self._master_up = False
        self._master_tried = False  # one attempt per link: if it fails, commands connect one by one (each with its own error)
        self._closed = False
        self._live: set[asyncio.subprocess.Process] = set()

    # ------------------------------------------------------------------------------------------------ argv
    def _opts(self) -> list[str]:
        c = self.cfg
        o = ["-o", "BatchMode=yes", "-o", f"ConnectTimeout={max(1, int(round(c.connect_timeout_s)))}",
             "-o", f"ServerAliveInterval={c.server_alive_interval_s}", "-o", f"ServerAliveCountMax={c.server_alive_count_max}"]  # fmt: skip
        if self.multiplex and self._ctl_dir is not None:
            o += ["-o", f"ControlPath={self._ctl_dir}/%C"]
        return o

    def ssh_argv(self, remote: str) -> list[str]:
        """The local argv that runs ``remote`` on the target (a mux client once the master is up).

        Example:
            >>> a = RobotLink("u@h", multiplex=False).ssh_argv("true"); a[0], a[-2:], "BatchMode=yes" in a
            ('ssh', ['u@h', 'true'], True)
        """
        mux = ["-o", "ControlMaster=no"] if self.multiplex and self._ctl_dir is not None else []
        return [self.ssh, *self._opts(), *mux, self.target, remote]

    # ------------------------------------------------------------------------------------------------ master
    async def _ensure_master(self) -> None:
        if not self.multiplex or self._master_tried or self._closed:
            return
        async with self._master_lock:
            if self._master_tried or self._closed:
                return
            self._master_tried = True
            if self._ctl_dir is None:
                self._ctl_dir = control_dir(self._control_base)
            argv = [self.ssh, *self._opts(), "-o", "ControlMaster=yes", "-o", f"ControlPersist={self.cfg.control_persist_s}",
                    "-N", "-f", self.target]  # fmt: skip
            # the backgrounded master must not hold our pipes (_collect() would wait for its EOF forever): stdout
            # /dev/null, stderr to a file read back once the foreground ssh has exited
            errf = self._ctl_dir / "master.err"
            r = await self._exec(argv, "ssh master (ControlMaster=yes -N -f)", step=STEP.get(),
                                 timeout=self.cfg.connect_timeout_s + 10.0, stderr_file=errf)  # fmt: skip
            self._master_up = r.ok
            if not r.ok:
                log.warning("ssh master to %s not started (%s): commands connect one by one", self.target, r.cause())

    async def close(self) -> None:
        """End the master (``ssh -O exit``), kill any command still running, remove the socket folder. Idempotent.

        Example: see the module docstring.
        """
        if self._closed:
            return
        self._closed = True
        for p in list(self._live):
            await _reap(p)
        if self._ctl_dir is not None:
            if self._master_up:
                argv = [self.ssh, *self._opts(), "-O", "exit", self.target]
                await self._exec(argv, "ssh -O exit (end master)", step="close", timeout=self.cfg.connect_timeout_s + 5.0)
                self._master_up = False
            shutil.rmtree(self._ctl_dir, ignore_errors=True)

    async def __aenter__(self) -> RobotLink:
        return self

    async def __aexit__(self, et: type[BaseException] | None, e: BaseException | None, tb: TracebackType | None) -> None:
        await asyncio.shield(self.close())

    # ------------------------------------------------------------------------------------------------ commands
    async def _spawn(self, argv: list[str], stdin: int, stderr: Any, stdout: Any = asyncio.subprocess.PIPE) -> asyncio.subprocess.Process:
        p = await asyncio.create_subprocess_exec(*argv, stdin=stdin, stdout=stdout, stderr=stderr,
                                                 start_new_session=True, limit=_READ_CHUNK * 16)  # fmt: skip
        self._live.add(p)
        return p

    async def _exec(self, argv: list[str], remote: str, *, step: str, timeout: float, stderr_file: Path | None = None,
                    watchdog: bool = False) -> CommandResult:  # fmt: skip
        cid = next_cmd_id()
        tok, stok = CMD_ID.set(cid), STEP.set(step)
        t0 = time.time()
        log.info("$ %s  [%s, timeout %g s]", remote, self.target, timeout)
        rc: int | None = None
        out = err = b""
        timed_out = cancelled = False
        proc: asyncio.subprocess.Process | None = None
        errfh = stderr_file.open("wb") if stderr_file is not None else None
        try:
            # watchdog: stdin is a pipe we never write; closing it makes remote_wrapper kill the remote command
            stdin = asyncio.subprocess.PIPE if watchdog else asyncio.subprocess.DEVNULL
            proc = await self._spawn(argv, stdin, errfh if errfh is not None else asyncio.subprocess.PIPE,
                                     asyncio.subprocess.DEVNULL if errfh is not None else asyncio.subprocess.PIPE)  # fmt: skip
            try:
                # not communicate(): on Python 3.12+ it closes stdin, and the watchdog would kill the command at once
                out, err = await asyncio.wait_for(_collect(proc), timeout)
                rc = proc.returncode
            except asyncio.TimeoutError:
                timed_out = True
                await asyncio.shield(self._end_stream(proc))
            except asyncio.CancelledError:
                cancelled = True
                await asyncio.shield(self._end_stream(proc))
                raise
        except OSError as e:  # ssh missing, fork failure
            err = f"{type(e).__name__}: {e}".encode()
        finally:
            if proc is not None:
                self._live.discard(proc)
                if proc.stdin is not None:
                    with contextlib.suppress(Exception):
                        proc.stdin.close()
            if errfh is not None:
                errfh.close()
                with contextlib.suppress(OSError):
                    err = stderr_file.read_bytes()  # type: ignore[union-attr]
            res = CommandResult(cid, step, self.target, remote, tuple(argv), rc, (out or b"").decode("utf-8", "replace"),
                                (err or b"").decode("utf-8", "replace"), t0, time.time(), timed_out, cancelled)  # fmt: skip
            self._record(res)
            CMD_ID.reset(tok)
            STEP.reset(stok)
        return res

    def _record(self, res: CommandResult) -> None:
        lvl = logging.INFO if res.ok else logging.WARNING
        log.log(lvl, "%s -> %s%s", res.cmd_id, "ok" if res.ok else res.cause(),
                "" if res.ok else f" | last lines: {' | '.join(res.lines(4))}"[:600], extra={"cmd_id": res.cmd_id})  # fmt: skip
        if self.commands is not None:
            self.commands.write(res.record(self.cfg.max_field_bytes))

    async def run(self, cmd: str, *, step: str | None = None, timeout: float | None = None) -> CommandResult:
        """Run ``cmd`` on the target (inside :func:`remote_wrapper`); never raises for a remote failure or a timeout (see
        ``rc`` / ``timed_out``); on timeout or cancellation the remote command is killed, then the local ssh;
        re-raises :class:`asyncio.CancelledError`.

        Example: see the module docstring.
        """
        if self._closed:
            raise LinkError("link closed")
        await self._ensure_master()
        return await self._exec(self.ssh_argv(remote_wrapper(cmd)), cmd, step=step or STEP.get(),
                                timeout=timeout or self.cfg.command_timeout_s, watchdog=True)  # fmt: skip

    @contextlib.asynccontextmanager
    async def stream_lines(self, cmd: str, *, step: str | None = None, keep_all: bool = True) -> AsyncIterator[LineStream]:
        """``async with link.stream_lines("tail -n +1 -F x.log") as s: async for line in s: ...`` (or
        ``await s.wait_for(...)``). On leaving the block (normally, by an exception or by cancellation) the remote
        reader is stopped and the local ssh reaped; the stream is recorded in ``commands.jsonl`` with every line read
        (``keep_all=False``, for a long-lived high-rate stream such as ``real.lowstate_stream``: only the last
        ``output_tail_lines`` lines are kept in memory and recorded, plus the line count).

        Example: see :meth:`wait_for_line`.
        """
        if self._closed:
            raise LinkError("link closed")
        await self._ensure_master()
        cid = next_cmd_id()
        st = step or STEP.get()
        tok, stok = CMD_ID.set(cid), STEP.set(st)
        argv = self.ssh_argv(remote_wrapper(cmd))
        log.info("$ (stream) %s  [%s]", cmd, self.target)
        t0 = time.time()
        proc = await self._spawn(argv, asyncio.subprocess.PIPE, asyncio.subprocess.PIPE)
        s = LineStream(proc, cid, cmd, self.cfg.output_tail_lines, keep_all)
        err = bytearray()
        assert proc.stderr is not None
        drain = asyncio.create_task(_drain(proc.stderr, err, self.cfg.max_field_bytes), name=f"{cid}-stderr")
        drain.add_done_callback(lambda t: t.cancelled() or t.exception())  # an error is retrieved, never warned about
        cancelled = False
        try:
            yield s
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            try:
                await asyncio.shield(self._end_stream(proc))
                # ssh is reaped, so its stderr is at EOF: give the drain a moment to read the rest
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(asyncio.shield(drain), 1.0)
            finally:  # also when a second cancellation interrupts the waits above: stop the drain, record the stream
                drain.cancel()
                self._live.discard(proc)
                res = CommandResult(cid, st, self.target, cmd, tuple(argv), proc.returncode, "\n".join(s.all_lines if keep_all else s.tail),
                                    bytes(err).decode("utf-8", "replace"), t0, time.time(), cancelled=cancelled)  # fmt: skip
                log.info("%s stream closed (exit %s, %d lines)", cid, proc.returncode, s.n_lines)
                if self.commands is not None:
                    self.commands.write(res.record(self.cfg.max_field_bytes) | {"stream": True, "n_lines": s.n_lines})
                CMD_ID.reset(tok)
                STEP.reset(stok)

    async def _end_stream(self, proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is None and proc.stdin is not None:
            with contextlib.suppress(Exception):
                proc.stdin.close()  # EOF on the remote side: the wrapper kills the reader
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(proc.wait(), self.cfg.stream_close_grace_s)
        await _reap(proc)

    async def wait_for_line(self, stream_cmd: str, ok_patterns: Sequence[str], fail_patterns: Sequence[str] = (),
                            timeout: float = 30.0, *, step: str | None = None, ignore_patterns: Sequence[str] = ()) -> str:  # fmt: skip
        """Stream ``stream_cmd`` until a line holds one of ``ok_patterns`` (returned); raises :class:`FailPatternSeen`,
        :class:`LineTimeout` or :class:`StreamClosed` (each with the last lines). The stream is closed either way.

        Example: see the module docstring.
        """
        async with self.stream_lines(stream_cmd, step=step) as s:
            return await s.wait_for(ok_patterns, fail_patterns, timeout, ignore_patterns)


async def run_local(argv: Sequence[str], *, step: str | None = None, timeout: float = 30.0, commands: CommandLog | None = None,
                    cwd: str | Path | None = None, env: dict[str, str] | None = None, log_file: Path | None = None,
                    max_field_bytes: int = 1_000_000) -> CommandResult:  # fmt: skip
    """A local command with the link's guarantees: own session, stdin ``/dev/null``, timeout, process group killed on
    timeout or cancellation, logged (``bringup.log``, ``commands.jsonl``; ``log_file``: its output is also appended
    there, e.g. the run's ``steps.log``). stdout and stderr are kept apart.

    Example:
        >>> import asyncio
        >>> r = asyncio.run(run_local(["sh", "-c", "echo hi; exit 2"], step="demo", timeout=5))
        >>> r.rc, r.stdout, r.target
        (2, 'hi\\n', 'local')
        >>> asyncio.run(run_local(["sleep", "5"], timeout=0.2)).timed_out
        True
    """
    cid = next_cmd_id()
    st = step or STEP.get()
    tok, stok = CMD_ID.set(cid), STEP.set(st)
    shown = shlex.join(list(argv))
    log.info("$ %s  [local, timeout %g s]", shown, timeout)
    t0 = time.time()
    rc: int | None = None
    out = err = b""
    timed_out = cancelled = False
    try:
        proc = await asyncio.create_subprocess_exec(*argv, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.PIPE, start_new_session=True, cwd=cwd, env=env)  # fmt: skip
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout)
            rc = proc.returncode
        except asyncio.TimeoutError:
            timed_out = True
            await asyncio.shield(_reap(proc))
        except asyncio.CancelledError:
            cancelled = True
            await asyncio.shield(_reap(proc))
            raise
    except OSError as e:
        err = f"{type(e).__name__}: {e}".encode()
    finally:
        res = CommandResult(cid, st, "local", shown, tuple(argv), rc, out.decode("utf-8", "replace"),
                            err.decode("utf-8", "replace"), t0, time.time(), timed_out, cancelled)  # fmt: skip
        log.log(logging.INFO if res.ok else logging.WARNING, "%s -> %s", cid, "ok" if res.ok else res.cause())
        if commands is not None:
            commands.write(res.record(max_field_bytes))
        if log_file is not None:
            with contextlib.suppress(OSError), log_file.open("a") as fh:
                fh.write(f"\n$ {shown}  [{cid}]\n{res.stdout}{res.stderr}" + ("TIMEOUT\n" if timed_out else ""))
        CMD_ID.reset(tok)
        STEP.reset(stok)
    return res


#: a stand-in ``ssh`` for tests and examples: ignores the options, answers ``-O`` / ``-N`` master calls, runs the
#: remote command locally with bash (stdin passed through, so stream wrappers see EOF like on the robot)
FAKE_SSH_SCRIPT = r"""#!/usr/bin/env bash
master=0
while [ $# -gt 0 ]; do
  case "$1" in
    -o|-E|-p|-i|-l) shift 2 ;;
    -O) exit 0 ;;
    -N|-f|-M|-T|-q|-n) [ "$1" = -N ] && master=1; shift ;;
    -*) shift ;;
    *) break ;;
  esac
done
[ $master = 1 ] && exit 0
shift
exec bash -c "$*"
"""
