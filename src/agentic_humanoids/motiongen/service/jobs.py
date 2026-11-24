"""Asynchronous generation jobs (issue 047.2): FIFO queue, one worker thread, cancellation, deadlines, persistence.

* ``submit`` -> QUEUED; the single worker runs jobs in order (one GPU, one request at a time) -> RUNNING -> terminal.
* Deadline = submission time + ``request.timeout_s`` (or the default). A watchdog marks a late job TIMED_OUT (error
  TIMEOUT) right away and asks the worker to stop at its next stage boundary; the late result is discarded.
* ``cancel``: a QUEUED job becomes CANCELLED immediately; a RUNNING job becomes CANCELLED and its computation stops at
  the next stage boundary (cooperative; the GPU is busy until then, see ``/healthz`` ``stopping``).
* A runner that raises does not kill the worker: the job ends FAILED with code INTERNAL.
* Records: ``<jobs_dir>/<job_id>/{request.json, job.json}`` + the runner's ``motion.npz``; one line per finished job in
  ``<jobs_dir>/latency.jsonl`` (queue/run/total seconds + stage timings: the issue-049 latency hook).

Example:
    >>> import tempfile
    >>> from agentic_humanoids.schemas.api import MotionRequest
    >>> def runner(req, token, out_dir, job_id, queue_s):
    ...     return failed_result(req.request_id, None, state=JobState.CANCELLED, job_id=job_id)
    >>> jm = JobManager(runner, tempfile.mkdtemp()); jm.start()
    >>> job = jm.submit(MotionRequest(skill_id="press_button", target={"position": [1.5, 0, 1.1]}))
    >>> jm.wait(job.job_id, 5.0).state.value
    'CANCELLED'
    >>> jm.stop()
"""

from __future__ import annotations

import collections
import json
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentic_humanoids.common.errors import ErrorInfo, internal_error, service_unavailable
from agentic_humanoids.common.logging import get_logger, log_event
from agentic_humanoids.schemas.api import JobState, MotionRequest, MotionResult, Timings

from .errors import CancelToken, failed_result

__all__ = ["Job", "JobManager", "Runner"]

_LOG = get_logger("motiongen.service.jobs")


def _stage_timings(r: MotionResult | None) -> dict[str, Any]:
    """The 047.1 library's per-stage seconds (``provenance.extra.stage_timings``: sample_s, retarget_s, refine_s, ik_s,
    ..., total_s) for the latency line; ``{}`` when the job never reached the library."""
    if r is None:
        return {}
    st = r.provenance.extra.get("stage_timings") or {}
    return {k: v for k, v in st.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}

#: runner(request, token, out_dir, job_id, queue_s) -> MotionResult
Runner = Callable[[MotionRequest, CancelToken, Path, str, float], MotionResult]


@dataclass
class Job:
    """One job record (thread-safe access through :class:`JobManager`).

    Example:
        >>> from agentic_humanoids.schemas.api import MotionRequest
        >>> j = Job("j1", MotionRequest(skill_id="s", target={"position": [1, 0, 1]}), CancelToken())
        >>> j.state.value, j.to_json()["result"] is None
        ('QUEUED', True)
    """

    job_id: str
    request: MotionRequest
    token: CancelToken
    state: JobState = JobState.QUEUED
    result: MotionResult | None = None
    submitted_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    stopping: bool = False  # terminal state set while the worker still computes this job

    def to_json(self) -> dict[str, Any]:
        """The ``GET /v1/jobs/{id}`` body. ``status`` is the 047.2 spec's key; ``state`` (same value) matches
        ``MotionResult.state`` and is what the client reads. ``stage`` is the last stage boundary the job passed
        (``None`` before it starts; e.g. ``sample:start``, ``retarget:start``, ``refine:start``).

        Example:
            >>> from agentic_humanoids.schemas.api import MotionRequest
            >>> d = Job("j1", MotionRequest(skill_id="s", target={"position": [1, 0, 1]}), CancelToken()).to_json()
            >>> d["status"], d["state"], d["stage"], d["result"]
            ('QUEUED', 'QUEUED', None, None)
        """
        return {
            "job_id": self.job_id, "request_id": self.request.request_id, "status": self.state.value,
            "state": self.state.value, "stage": self.token.last_stage,
            "submitted_at": self.submitted_at, "started_at": self.started_at, "finished_at": self.finished_at,
            "result": None if self.result is None else self.result.model_dump(mode="json"),
        }  # fmt: skip


class JobManager:
    """FIFO job queue with one worker thread and a deadline watchdog.

    Example (a runner that succeeds at once; real runners call :func:`.api.generate_motion`):
        >>> import tempfile
        >>> from agentic_humanoids.schemas.api import MotionRequest
        >>> ok = lambda req, token, out_dir, job_id, queue_s: MotionResult(request_id=req.request_id, state="SUCCEEDED",
        ...                                                                motion_path="runs/x/motion.npz")
        >>> jm = JobManager(ok, tempfile.mkdtemp()); jm.start()
        >>> job = jm.submit(MotionRequest(request_id="r1", skill_id="s", target={"position": [1, 0, 1]}))
        >>> jm.wait(job.job_id, 5.0).state.value, jm.get(job.job_id).result.job_id == job.job_id
        ('SUCCEEDED', True)
        >>> jm.stop()

    Args:
        runner: does the work (``generate_motion`` bound to the loaded models); must return a ``MotionResult``.
        jobs_dir: folder for job records.
        max_queue: QUEUED jobs beyond this are refused (``SERVICE_UNAVAILABLE``).
        default_timeout_s: deadline when ``request.timeout_s`` is null.
        watchdog_s: deadline check period.
        keep: finished jobs kept in memory.
    """

    def __init__(self, runner: Runner, jobs_dir: str | Path, *, max_queue: int = 16, default_timeout_s: float = 1800.0,
                 watchdog_s: float = 0.25, keep: int = 256):  # fmt: skip
        self.runner = runner
        self.jobs_dir = Path(jobs_dir)
        self.max_queue = max_queue
        self.default_timeout_s = default_timeout_s
        self.watchdog_s = watchdog_s
        self.keep = keep
        self._jobs: dict[str, Job] = {}
        self._order: collections.deque[str] = collections.deque()
        self._queue: collections.deque[str] = collections.deque()
        self._cv = threading.Condition()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._threads: list[threading.Thread] = []
        self.running_id: str | None = None
        self.counts = collections.Counter()

    # ---------------------------------------------------------------- lifecycle
    def start(self, ready: bool = True) -> None:
        """Start the worker + watchdog threads; jobs run once :meth:`set_ready` (or ``ready=True``).

        Example:
            >>> import tempfile
            >>> jm = JobManager(lambda *a: None, tempfile.mkdtemp()); jm.start(ready=False)
            >>> [t.name for t in jm._threads]
            ['api1-worker', 'api1-watchdog']
            >>> jm.stop()
        """
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        if ready:
            self._ready.set()
        for fn, name in ((self._worker, "api1-worker"), (self._watchdog, "api1-watchdog")):
            t = threading.Thread(target=fn, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def set_ready(self) -> None:
        """Models are loaded: let the worker start taking jobs.

        Example:
            >>> import tempfile
            >>> jm = JobManager(lambda *a: None, tempfile.mkdtemp()); jm.start(ready=False); jm.set_ready()
            >>> jm._ready.is_set()
            True
            >>> jm.stop()
        """
        self._ready.set()
        with self._cv:
            self._cv.notify_all()

    def stop(self, timeout_s: float = 5.0) -> None:
        """Stop threads; queued and running jobs are cancelled.

        Example:
            >>> import tempfile
            >>> from agentic_humanoids.schemas.api import MotionRequest
            >>> jm = JobManager(lambda *a: None, tempfile.mkdtemp()); jm.start(ready=False)   # never runs anything
            >>> job = jm.submit(MotionRequest(skill_id="s", target={"position": [1, 0, 1]})); jm.stop()
            >>> job.state.value, jm.submit(job.request).code.value
            ('CANCELLED', 'SERVICE_UNAVAILABLE')
        """
        self._stop.set()
        with self._cv:
            for jid in list(self._queue) + ([self.running_id] if self.running_id else []):
                self._jobs[jid].token.cancel("cancelled")
                self._finalize(self._jobs[jid], JobState.CANCELLED, None, note="server stopping")
            self._queue.clear()
            self._cv.notify_all()
        for t in self._threads:
            t.join(timeout_s)

    # ---------------------------------------------------------------- API
    @property
    def queue_depth(self) -> int:
        """Number of QUEUED jobs.

        Example:
            >>> import tempfile
            >>> from agentic_humanoids.schemas.api import MotionRequest
            >>> jm = JobManager(lambda *a: None, tempfile.mkdtemp()); jm.start(ready=False)
            >>> _ = jm.submit(MotionRequest(skill_id="s", target={"position": [1, 0, 1]})); jm.queue_depth
            1
            >>> jm.stop()
        """
        with self._cv:
            return len(self._queue)

    def submit(self, req: MotionRequest) -> Job | ErrorInfo:
        """Enqueue a validated request; ``SERVICE_UNAVAILABLE`` when the queue is full or the service stops.

        Example:
            >>> import tempfile
            >>> from agentic_humanoids.schemas.api import MotionRequest
            >>> jm = JobManager(lambda *a: None, tempfile.mkdtemp(), max_queue=1); jm.start(ready=False)
            >>> req = MotionRequest(skill_id="s", target={"position": [1, 0, 1]})
            >>> jm.submit(req).state.value, jm.submit(req).code.value
            ('QUEUED', 'SERVICE_UNAVAILABLE')
            >>> jm.stop()
        """
        with self._cv:
            if self._stop.is_set():
                return service_unavailable("service is stopping", stage="request")
            if len(self._queue) >= self.max_queue:
                return service_unavailable(f"queue full ({self.max_queue} jobs)", stage="request",
                                           detail={"queue_depth": len(self._queue)})  # fmt: skip
            jid = uuid.uuid4().hex[:12]
            timeout = float(req.timeout_s or self.default_timeout_s)
            job = Job(jid, req, CancelToken(time.monotonic() + timeout))
            self._jobs[jid] = job
            self._order.append(jid)
            self._queue.append(jid)
            self.counts["submitted"] += 1
            self._persist(job, write_request=True)
            self._cv.notify_all()
        log_event(_LOG, "info", "job queued", job_id=jid, request_id=req.request_id, timeout_s=timeout)
        return job

    def get(self, job_id: str) -> Job | None:
        """Job by id (in memory), or ``None``.

        Example:
            >>> import tempfile
            >>> JobManager(lambda *a: None, tempfile.mkdtemp()).get("0123456789ab") is None
            True
        """
        with self._cv:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> Job | None:
        """Cancel a job (no-op for terminal jobs); returns the job or ``None`` if unknown.

        Example:
            >>> import tempfile
            >>> from agentic_humanoids.schemas.api import MotionRequest
            >>> jm = JobManager(lambda *a: None, tempfile.mkdtemp()); jm.start(ready=False)
            >>> job = jm.submit(MotionRequest(skill_id="s", target={"position": [1, 0, 1]}))
            >>> jm.cancel(job.job_id).state.value, jm.queue_depth, jm.cancel("nope") is None
            ('CANCELLED', 0, True)
            >>> jm.stop()
        """
        with self._cv:
            job = self._jobs.get(job_id)
            if job is None or job.state.terminal:
                return job
            if job.state is JobState.QUEUED:
                self._queue.remove(job_id)
            job.token.cancel("cancelled")
            self._finalize(job, JobState.CANCELLED, None, note="cancelled by client")
            return job

    def wait(self, job_id: str, timeout_s: float) -> MotionResult | None:
        """Block until the job is terminal (for tests / in-process use); ``None`` on timeout.

        Example:
            >>> import tempfile
            >>> from agentic_humanoids.schemas.api import MotionRequest
            >>> jm = JobManager(lambda *a: None, tempfile.mkdtemp()); jm.start(ready=False)   # job stays QUEUED
            >>> job = jm.submit(MotionRequest(skill_id="s", target={"position": [1, 0, 1]}))
            >>> jm.wait(job.job_id, 0.2) is None
            True
            >>> jm.stop()
        """
        end = time.monotonic() + timeout_s
        with self._cv:
            while True:
                job = self._jobs.get(job_id)
                if job is not None and job.state.terminal:
                    return job.result
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self._cv.wait(min(left, 0.1))

    # ---------------------------------------------------------------- internals
    def _persist(self, job: Job, write_request: bool = False) -> None:
        try:
            d = self.jobs_dir / job.job_id
            d.mkdir(parents=True, exist_ok=True)
            if write_request:
                (d / "request.json").write_text(job.request.model_dump_json(indent=1))
            (d / "job.json").write_text(json.dumps(job.to_json(), indent=1))
        except OSError as exc:  # disk trouble must not kill the service; it is logged
            log_event(_LOG, "error", "job record not written", job_id=job.job_id, error=str(exc))

    def _latency_line(self, job: Job) -> None:
        r = job.result
        st = _stage_timings(r)
        line = {"job_id": job.job_id, "request_id": job.request.request_id, "skill_id": job.request.skill_id,
                "num_candidates": job.request.num_candidates, "state": job.state.value,
                "error": r.error.code.value if r and r.error else None,
                "queue_s": None if job.started_at is None else job.started_at - job.submitted_at,
                "run_s": None if job.started_at is None else (job.finished_at or time.time()) - job.started_at,
                "total_s": (job.finished_at or time.time()) - job.submitted_at, "stages_s": st}  # fmt: skip
        try:
            with open(self.jobs_dir / "latency.jsonl", "a") as f:
                f.write(json.dumps(line) + "\n")
        except OSError:
            pass

    def _finalize(self, job: Job, state: JobState, result: MotionResult | None, note: str = "") -> None:
        """Set a terminal state (caller holds the lock). The first terminal state wins."""
        if job.state.terminal:
            return
        if job.state is JobState.RUNNING:
            job.stopping = state is not JobState.SUCCEEDED and state is not JobState.FAILED
        if result is None:
            info = job.token.timeout_info(job.token.last_stage) if state is JobState.TIMED_OUT else None
            q = None if job.started_at is None else job.started_at - job.submitted_at
            result = failed_result(job.request.request_id, info, state=state, job_id=job.job_id,
                                   timings=Timings(queue_s=q, total_s=time.time() - job.submitted_at))  # fmt: skip
        job.result = result.model_copy(update={"job_id": job.job_id}) if result.job_id != job.job_id else result
        job.state = state
        job.finished_at = time.time()
        self.counts[state.value] += 1
        self._persist(job)
        self._latency_line(job)
        self._trim()
        self._cv.notify_all()
        log_event(_LOG, "info", "job finished", job_id=job.job_id, state=state.value, note=note,
                  error=None if job.result.error is None else job.result.error.code.value)  # fmt: skip

    def _trim(self) -> None:
        while len(self._order) > self.keep:
            old = self._order[0]
            j = self._jobs.get(old)
            if j is not None and not j.state.terminal:
                break
            self._order.popleft()
            self._jobs.pop(old, None)

    def _next(self) -> Job | None:
        with self._cv:
            while not self._stop.is_set() and (not self._queue or not self._ready.is_set()):
                self._cv.wait(0.2)
            if self._stop.is_set():
                return None
            job = self._jobs[self._queue.popleft()]
            job.state = JobState.RUNNING
            job.started_at = time.time()
            self.running_id = job.job_id
            self._persist(job)
            return job

    def _worker(self) -> None:
        while True:
            job = self._next()
            if job is None:
                return
            queue_s = (job.started_at or time.time()) - job.submitted_at
            try:
                res = self.runner(job.request, job.token, self.jobs_dir / job.job_id, job.job_id, queue_s)
                if not isinstance(res, MotionResult):
                    raise TypeError(f"runner returned {type(res).__name__}, not MotionResult")
                state = res.state if res.state.terminal else JobState.FAILED
            except Exception as exc:  # noqa: BLE001 - the server survives a job that raises (047.2)
                res = failed_result(job.request.request_id, internal_error(
                    f"job raised {type(exc).__name__}: {str(exc)[:300]}", stage="generation",
                    detail={"substage": job.token.last_stage}), job_id=job.job_id)  # fmt: skip
                state = JobState.FAILED
                log_event(_LOG, "error", "job raised", job_id=job.job_id, error=res.error.model_dump(mode="json"))
            with self._cv:
                if job.state.terminal:  # timed out / cancelled while computing: late result is discarded
                    job.stopping = False
                    log_event(_LOG, "info", "late result discarded", job_id=job.job_id, state=job.state.value)
                else:
                    self._finalize(job, state, res)
                self.running_id = None
                self._cv.notify_all()

    def _watchdog(self) -> None:
        while not self._stop.wait(self.watchdog_s):
            with self._cv:
                for jid in list(self._order):
                    job = self._jobs.get(jid)
                    if job is None or job.state.terminal or not job.token.expired():
                        continue
                    if job.state is JobState.QUEUED:
                        self._queue.remove(jid)
                    job.token.cancel("timeout")
                    self._finalize(job, JobState.TIMED_OUT, None, note="deadline passed")
