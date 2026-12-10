"""The chat page's run control (``--harness``): start a sort run from a typed instruction, watch it live, stop it.

:class:`Harness` holds at most one running job (:mod:`agentic_humanoids.ui.launcher`) and the
:class:`~agentic_humanoids.ui.server.LiveRun` of its folder, which the server's routes and WebSocket read. It also
closes a run that ended without ``task_complete``:

* **Stop** (``POST /api/stop``): the job's process group is killed; then ``session_state`` (``stopped``) and
  ``task_complete`` (``status: stopped``, ``success: null``) are appended to the run's ``events.jsonl`` so the page,
  a replay and every later reader see how it ended;
* **the job died** (exit without ``task_complete``, e.g. a crash or the stall guard): ``error`` (with the exit code),
  ``session_state`` (``failed``) and ``task_complete`` (``status: job_exited``).

These closing events are written by the UI server, after the episode process is gone (so the file has one writer at a
time); their ``detail`` / ``message`` says so. A tool call that was running when the job ended keeps no result.

Example (an in-process fake launcher; the real one is :class:`~agentic_humanoids.ui.launcher.JobLauncher`)::

    >>> import tempfile
    >>> from agentic_humanoids.ui.config import load_ui_config
    >>> from agentic_humanoids.ui.launcher import Job
    >>> root = Path(tempfile.mkdtemp())
    >>> class Fake:
    ...     def start(self, req):
    ...         d = root / "r1"; d.mkdir()
    ...         return Job(name="r1", run_dir=d, gpu=9, pid=None, log=d / "job.log", instruction=req.instruction,
    ...                    layout=req.layout, t_start=0.0)
    ...     def poll(self, job): return job
    ...     def stop(self, job): job.state = "stopped"; return job
    >>> h = Harness(load_ui_config(), Fake())
    >>> h.start("sort the cubes into the buckets by colour", 0)["job"]["run_dir"], h.busy
    ('r1', True)
    >>> h.stop()["job"]["state"], [e["kind"] for e in read_jsonl(root / "r1" / "events.jsonl")]
    ('stopped', ['session_state', 'task_complete'])
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from agentic_humanoids.ui.config import UIConfig
from agentic_humanoids.ui.launcher import Job, LaunchError, Launcher, RunRequest

__all__ = ["Harness", "HarnessError", "append_closing_events", "read_jsonl"]


class HarnessError(Exception):
    """A request the harness refuses: ``status`` is the HTTP status (400 bad input, 409 busy / nothing to stop,
    503 no GPU), ``detail`` the JSON body.

    Example:
        >>> HarnessError(409, {"error": "a run is already running"}).status
        409
    """

    def __init__(self, status: int, detail: dict[str, Any]) -> None:
        super().__init__(detail.get("error"))
        self.status, self.detail = status, detail


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Complete JSON lines of a file (a line cut off mid-write is skipped); ``[]`` when it does not exist.

    Example:
        >>> import tempfile
        >>> p = Path(tempfile.mkdtemp()) / "e.jsonl"; _ = p.write_text('{"seq": 0}\\n{"seq": 1')
        >>> read_jsonl(p)
        [{'seq': 0}]
    """
    if not path.exists():
        return []
    out = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return out


def append_closing_events(run_dir: Path, status: str, detail: str, error: dict[str, Any] | None = None,
                          clock: Any = time.time) -> list[dict[str, Any]]:  # fmt: skip
    """Append ``[error,] session_state, task_complete`` to a run whose episode ended without ``task_complete``;
    returns the events written (``[]`` when the run already has ``task_complete``). Each is validated against the
    event schema; ``seq`` continues the file's, ``run_id`` is the file's (the folder name for an empty run).

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp())
        >>> _ = (d / "events.jsonl").write_text(json.dumps({"kind": "user_message", "run_id": "r", "seq": 0,
        ...                                                  "t_wall": 1.0, "text": "sort"}) + "\\n{\\"kind\\": \\"agent")
        >>> evs = append_closing_events(d, "job_exited", "the job exited with code 1", {"code": "INTERNAL",
        ...                             "message": "exit code 1"}, clock=lambda: 2.0)
        >>> [(e["kind"], e["seq"]) for e in evs], evs[-1]["status"]
        ([('error', 1), ('session_state', 2), ('task_complete', 3)], 'job_exited')
        >>> append_closing_events(d, "stopped", "again")
        []
    """
    from agentic_humanoids.common.events import load_events_config
    from agentic_humanoids.schemas.ui_events import parse_event

    path = Path(run_dir) / load_events_config().events_file
    old = read_jsonl(path)
    if any(e.get("kind") == "task_complete" for e in old):
        return []
    run_id = next((e["run_id"] for e in old if e.get("run_id")), Path(run_dir).name)
    seq = max((int(e["seq"]) for e in old if isinstance(e.get("seq"), int)), default=-1) + 1
    t = float(clock())
    bodies: list[dict[str, Any]] = []
    if error is not None:
        bodies.append({"kind": "error", "code": error["code"], "message": error["message"], "recoverable": False})
    bodies.append({"kind": "session_state", "state": "stopped" if status == "stopped" else "failed", "detail": detail})
    bodies.append({"kind": "task_complete", "status": status, "stop_reason": status, "success": None,
                   "summary": detail})  # fmt: skip
    out = []
    for i, b in enumerate(bodies):
        ev = {"run_id": run_id, "seq": seq + i, "t_wall": t, **b}
        out.append(parse_event(ev).model_dump(mode="json", by_alias=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = path.read_bytes() if path.exists() else b""
    with path.open("a", encoding="utf-8") as fh:
        if raw and not raw.endswith(b"\n"):  # the episode was killed mid-line: end that line (readers skip it)
            fh.write("\n")
        for ev in out:
            fh.write(json.dumps(ev) + "\n")
    return out


class Harness:
    """At most one running sort job and the live view of its folder (see module docstring).

    Args:
        cfg: UI config (``harness`` block: layouts, instruction length, poll interval).
        launcher: starts / polls / stops jobs (:class:`~agentic_humanoids.ui.launcher.JobLauncher`).

    Example: see the module docstring.
    """

    def __init__(self, cfg: UIConfig, launcher: Launcher) -> None:
        self.cfg = cfg
        self.launcher = launcher
        self.job: Job | None = None
        self.run: Any = None  # LiveRun of the current / last job's folder
        self._lock = threading.Lock()
        self._t_check = 0.0
        #: "starting" | "stopping" while the launcher works; the slow launcher calls (run_job.sh up to
        #: start_timeout_s per GPU, stop_grace_s) run outside ``_lock`` so a poll never waits on them
        self._pending: str | None = None

    @property
    def busy(self) -> bool:
        """True while the current job runs.

        Example: see the module docstring.
        """
        return self._pending is not None or (self.job is not None and self.job.state == "running")

    def start(self, instruction: Any, layout: Any = None, action: str | None = None) -> dict[str, Any]:
        """Start a run with the typed instruction (stripped; 1..``max_instruction_chars`` characters) on ``layout``
        (default ``harness.default_layout``); raises :class:`HarnessError`.

        Example: see the module docstring.
        """
        from agentic_humanoids.ui.server import LiveRun

        hc = self.cfg.harness
        text = instruction.strip() if isinstance(instruction, str) else ""
        if not text:
            raise HarnessError(400, {"error": "type a task first (the instruction is empty)"})
        if len(text) > hc.max_instruction_chars:
            raise HarnessError(400, {"error": f"the instruction has {len(text)} characters (at most {hc.max_instruction_chars})"})
        lay = hc.default_layout if layout is None else layout
        if not isinstance(lay, int) or isinstance(lay, bool) or lay not in hc.layouts:
            raise HarnessError(400, {"error": f"layout {layout!r} is not one of {hc.layouts}"})
        if any(ord(c) < 32 and c not in "\t\n" for c in text):
            raise HarnessError(400, {"error": "the instruction has control characters"})
        with self._lock:
            self._check_locked()
            if self.busy:
                raise HarnessError(409, {"error": f"a run is already {self._pending or 'running'}: stop it first",
                                         "job": self.job.summary() if self.job else None})  # fmt: skip
            self._pending = "starting"
        try:  # outside the lock: run_job.sh may take start_timeout_s per GPU
            job = self.launcher.start(RunRequest(instruction=text, layout=lay, action=action))
        except LaunchError as e:
            raise HarnessError(503, {"error": str(e), "tried": e.tried}) from e
        finally:
            with self._lock:
                self._pending = None
        with self._lock:
            self.job = job
            self.run = LiveRun(job.run_dir, self.cfg)
            return {"ok": True, "job": job.summary()}

    def stop(self) -> dict[str, Any]:
        """Kill the running job (its process group only) and close its run with ``status: stopped``; raises
        :class:`HarnessError` (409) when nothing runs.

        Example: see the module docstring.
        """
        with self._lock:
            self._check_locked()
            if self._pending is not None:
                raise HarnessError(409, {"error": f"the run is {self._pending}: try again in a moment"})
            if not self.busy:
                raise HarnessError(409, {"error": "no run is running", "job": self.job.summary() if self.job else None})
            self._pending, job = "stopping", self.job
        try:  # outside the lock: the launcher waits up to stop_grace_s for the process group
            job = self.launcher.stop(job)
        finally:
            with self._lock:
                self._pending = None
        with self._lock:
            append_closing_events(job.run_dir, "stopped", f"stopped from the UI: the job ({'GPU ' + str(job.gpu) if job.gpu is not None else 'local process'}) was killed; "
                                  "written by the UI server")  # fmt: skip
            return {"ok": True, "job": job.summary()}

    def check(self, force: bool = False) -> None:
        """Poll the job (at most every ``harness.job_poll_s`` unless ``force``); a job that exited without
        ``task_complete`` gets its closing events.

        Example: ``Harness(cfg, launcher).check()`` -> None.
        """
        if not force and time.monotonic() - self._t_check < self.cfg.harness.job_poll_s:
            return
        if not self._lock.acquire(blocking=force):  # busy (a start / stop): poll next time, never block a request
            return
        try:
            self._check_locked()
        finally:
            self._lock.release()

    def _check_locked(self) -> None:
        self._t_check = time.monotonic()
        if self._pending is not None or self.job is None or self.job.state != "running":
            return
        self.launcher.poll(self.job)
        if self.job.state == "exited":
            code = self.job.exit_code
            append_closing_events(self.job.run_dir, "job_exited",
                                  f"the job exited (exit code {code}) before task_complete; see {self.job.log.name}; "
                                  "written by the UI server",
                                  {"code": "INTERNAL", "message": f"run job ended without task_complete (exit code {code})"})  # fmt: skip

    def status(self) -> dict[str, Any]:
        """The ``harness`` block of ``/api/run``: job, busy flag and the page's choices (layouts, example text).

        Example:
            >>> from agentic_humanoids.ui.config import load_ui_config
            >>> s = Harness(load_ui_config(), launcher=None).status(); s["busy"], s["job"], s["default_layout"]
            (False, None, 0)
        """
        hc = self.cfg.harness
        out = {"enabled": True, "busy": self.busy, "job": self.job.summary() if self.job else None,
               "layouts": hc.layouts, "default_layout": hc.default_layout, "task": hc.task, "agent": hc.agent,
               "gpus": hc.gpus, "example": hc.example, "max_instruction_chars": hc.max_instruction_chars,
               "runs_subdir": hc.runs_subdir}  # fmt: skip
        extra = getattr(self.launcher, "status_extra", None)  # the real-robot launcher labels its runs (ui.real_launcher)
        return out | (extra() if callable(extra) else {})
