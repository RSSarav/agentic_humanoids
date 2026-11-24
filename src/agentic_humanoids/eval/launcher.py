"""GPU fan-out for the sweep (issue 094): worker processes on GPUs through ``scripts/remote/clifford/run_job.sh``.

``run_job.sh <gpu> <log> <cmd...>`` refuses a busy GPU (exit 3), pins exactly one GPU, sets the headless env and returns at
once; the job's log ends with ``[run_job] EXIT_CODE=<n>`` and ``<log>.pid`` holds the process id. :func:`fan_out` keeps at
most ``max_procs`` jobs running and at most ``jobs_per_gpu`` on one GPU (slots ``(gpu, k)``, ``k < jobs_per_gpu``; slot 0
of every GPU is filled before a second job goes on any GPU), tries the configured GPUs first and the spare pool second,
waits ``busy_retry_s`` before asking a refused GPU again, and relaunches a job whose process died (no ``EXIT_CODE`` line,
or a non-zero exit) up to ``job_retries`` times. Packing is enforced by ``run_job.sh`` itself: with ``AH_GPU_SHARE=<n>``
(:meth:`agentic_humanoids.eval.sweep_config.SweepConfig.share_env`) it starts a job only on a GPU whose every compute
process is a job of this checkout, below the cap and memory floor, and answers exit 3 otherwise, which ``fan_out`` treats
like any busy GPU. Launchers are pluggable: :class:`RunJobLauncher` (real), :class:`LocalLauncher` (plain subprocess,
CPU-only tests).

Example (fake launcher, instant clock):
    >>> class Fake:
    ...     def __init__(self): self.busy = {8}; self.done = {}
    ...     def launch(self, gpu, log, cmd):
    ...         if gpu in self.busy: return LaunchResult("busy", None, "busy")
    ...         self.done[cmd[-1]] = 0; return LaunchResult("started", cmd[-1], "")
    ...     def poll(self, handle): return self.done.get(handle)
    >>> jobs = [GpuJob("j0", ["w", "j0"], "logs/x0.log"), GpuJob("j1", ["w", "j1"], "logs/x1.log")]
    >>> out = fan_out(jobs, [8], Fake(), spare_gpus=[2], max_procs=2, sleep=lambda s: None)
    >>> [(o.job_id, o.gpu, o.exit_code) for o in out]
    [('j0', 2, 0), ('j1', 2, 0)]

Packed (two jobs share GPU 2 at the same time):
    >>> class Slow(Fake):
    ...     def poll(self, handle): self.n = getattr(self, "n", 0) + 1; return 0 if self.n > 4 else None
    >>> L = Slow(); out = fan_out(jobs, [2], L, max_procs=4, jobs_per_gpu=2, sleep=lambda s: None)
    >>> [(o.job_id, o.gpu, o.slot) for o in out]
    [('j0', 2, 0), ('j1', 2, 1)]
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from agentic_humanoids.common.runs import repo_root

__all__ = ["GpuJob", "LaunchResult", "JobOutcome", "Launcher", "RunJobLauncher", "LocalLauncher", "fan_out", "parse_exit_code"]

_EXIT_RE = re.compile(r"\[run_job\] EXIT_CODE=(-?\d+)")


@dataclass
class GpuJob:
    """One worker process to start (``cmd`` runs with the repo root as cwd; ``log`` repo-relative).

    Example:
        >>> GpuJob("j", ["true"], "logs/j.log").attempts
        0
    """

    job_id: str
    cmd: list[str]
    log: str
    attempts: int = 0


@dataclass
class LaunchResult:
    """``state`` in ``started | busy | failed``; ``handle`` identifies the process for :meth:`Launcher.poll`; ``pid`` (when
    known) is recorded by the sweep so a restarted sweep can find workers that outlived their launcher.

    Example:
        >>> LaunchResult("busy", None, "GPU 8 not idle").state
        'busy'
    """

    state: str
    handle: Any
    message: str = ""
    pid: int | None = None


@dataclass
class JobOutcome:
    """Final state of one job.

    Example:
        >>> JobOutcome("j", 8, 0, 1).ok
        True
    """

    job_id: str
    gpu: int | None
    exit_code: int | None
    attempts: int
    messages: list[str] = field(default_factory=list)
    slot: int | None = None

    @property
    def ok(self) -> bool:
        """True when the last attempt exited 0.

        Example:
            >>> JobOutcome("j", 8, 1, 2).ok
            False
        """
        return self.exit_code == 0


class Launcher(Protocol):
    """Start a command on one GPU and poll it (structural type: :class:`RunJobLauncher`, :class:`LocalLauncher`, test fakes).

    Example (any object with these two methods is a ``Launcher``):
        >>> class Instant:
        ...     def launch(self, gpu, log, cmd): return LaunchResult("started", cmd[-1], "", pid=None)
        ...     def poll(self, handle): return 0
        >>> L: Launcher = Instant(); r = L.launch(8, "logs/x.log", ["w", "j0"]); r.state, L.poll(r.handle)
        ('started', 0)
    """

    def launch(self, gpu: int, log: str, cmd: list[str]) -> LaunchResult:
        """Start ``cmd`` on ``gpu`` with output to ``log``; ``busy`` = GPU refused, nothing started.

        Example:
            >>> LocalLauncher(busy={8}).launch(8, "logs/x.log", ["true"]).state
            'busy'
        """
        ...

    def poll(self, handle: Any) -> int | None:
        """Exit code of the process behind ``handle``; ``None`` while it runs.

        Example:
            >>> LocalLauncher().poll("never-launched")
            -9
        """
        ...


def parse_exit_code(text: str) -> int | None:
    """Exit code from the last ``[run_job] EXIT_CODE=<n>`` line of a log text, else ``None``.

    Example:
        >>> parse_exit_code("a\\n[run_job] EXIT_CODE=0 2026\\n"), parse_exit_code("still running")
        (0, None)
    """
    m = _EXIT_RE.findall(text)
    return int(m[-1]) if m else None


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class RunJobLauncher:
    """Real launcher: ``bash <run_job.sh> <gpu> <log> <cmd...>``; exit 3 = busy GPU (refused, nothing started).

    Example:
        >>> RunJobLauncher("scripts/remote/clifford/run_job.sh").script.name
        'run_job.sh'
    """

    def __init__(self, script: str, isolate: str = "", env: dict[str, str] | None = None) -> None:
        p = Path(script)
        self.script = p if p.is_absolute() else repo_root() / p
        self.isolate = isolate
        self.env = env or {}
        self._offset: dict[str, int] = {}  # log size before each launch: run_job.sh APPENDS, so older EXIT_CODE lines are ignored

    def launch(self, gpu: int, log: str, cmd: list[str]) -> LaunchResult:
        """Start ``cmd`` on ``gpu``; the handle is the absolute log path.

        Example:
            >>> RunJobLauncher("/nonexistent/run_job.sh").launch(8, "logs/x.log", ["true"]).state
            'failed'
        """
        if not self.script.exists():
            return LaunchResult("failed", None, f"{self.script} not found")
        env = {**os.environ, **self.env}
        if self.isolate:
            env["AH_ISOLATE"] = self.isolate
        logp = Path(log) if Path(log).is_absolute() else repo_root() / log
        try:
            self._offset[str(logp)] = logp.stat().st_size
        except OSError:
            self._offset[str(logp)] = 0
        r = subprocess.run(["bash", str(self.script), str(gpu), str(logp), *cmd], cwd=str(repo_root()), env=env,
                           capture_output=True, text=True, timeout=120)  # fmt: skip
        if r.returncode == 3:
            return LaunchResult("busy", None, (r.stderr or r.stdout).strip()[-300:])
        if r.returncode != 0:
            return LaunchResult("failed", None, (r.stderr or r.stdout).strip()[-300:])
        try:
            pid: int | None = int(Path(str(logp) + ".pid").read_text().strip())
        except (OSError, ValueError):
            pid = None
        return LaunchResult("started", str(logp), r.stdout.strip()[-200:], pid=pid)

    def _tail(self, logp: Path) -> str:
        """Log text written since this launcher started the job (last 4000 chars)."""
        try:
            with open(logp, "rb") as f:
                f.seek(self._offset.get(str(logp), 0))
                return f.read().decode(errors="replace")[-4000:]
        except OSError:
            return ""

    def poll(self, handle: Any) -> int | None:
        """Exit code once the log has the ``EXIT_CODE`` line written AFTER this launch (run_job.sh appends to an existing
        log, so an earlier job's line is ignored); ``-9`` if the process is gone without one.

        Example:
            >>> RunJobLauncher("x").poll("/nonexistent/log.log")
            -9
        """
        logp = Path(handle)
        code = parse_exit_code(self._tail(logp))
        if code is not None:
            return code
        pidf = Path(str(logp) + ".pid")
        try:
            pid = int(pidf.read_text().strip())
        except (OSError, ValueError):
            return -9
        if _pid_alive(pid):
            return None
        code = parse_exit_code(self._tail(logp)) if logp.exists() else None
        return code if code is not None else -9


class LocalLauncher:
    """CPU-only launcher (tests / machines without ``run_job.sh``): ``subprocess.Popen`` with ``CUDA_VISIBLE_DEVICES=<gpu>``.

    Example:
        >>> import tempfile, sys
        >>> L = LocalLauncher(); r = L.launch(0, tempfile.mktemp(suffix=".log"), [sys.executable, "-c", "print(1)"])
        >>> while L.poll(r.handle) is None: time.sleep(0.05)
        >>> L.poll(r.handle)
        0
    """

    def __init__(self, busy: set[int] | None = None) -> None:
        self.busy = set(busy or ())
        self._procs: dict[str, subprocess.Popen] = {}

    def launch(self, gpu: int, log: str, cmd: list[str]) -> LaunchResult:
        """Start ``cmd`` with stdout/stderr to ``log``; ``busy`` GPUs are refused like run_job.sh does.

        Example:
            >>> LocalLauncher(busy={3}).launch(3, "x.log", ["true"]).state
            'busy'
        """
        if gpu in self.busy:
            return LaunchResult("busy", None, f"GPU {gpu} busy")
        logp = Path(log) if Path(log).is_absolute() else repo_root() / log
        logp.parent.mkdir(parents=True, exist_ok=True)
        f = open(logp, "ab")  # noqa: SIM115 - closed when the process ends (poll)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "AH_GPU": str(gpu)}
        p = subprocess.Popen(cmd, cwd=str(repo_root()), stdout=f, stderr=subprocess.STDOUT, env=env)
        self._procs[str(logp)] = p
        return LaunchResult("started", str(logp), f"pid {p.pid}", pid=p.pid)

    def poll(self, handle: Any) -> int | None:
        """Process exit code or ``None`` while running.

        Example:
            >>> LocalLauncher().poll("unknown")
            -9
        """
        p = self._procs.get(handle)
        return -9 if p is None else p.poll()


def fan_out(
    jobs: list[GpuJob], gpus: list[int], launcher: Launcher, *, spare_gpus: list[int] | None = None, max_procs: int = 2,
    poll_s: float = 10.0, busy_retry_s: float = 60.0, job_retries: int = 1, on_update: Callable[[dict], None] | None = None,
    sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic, max_wall_s: float | None = None,
    jobs_per_gpu: int = 1,
) -> list[JobOutcome]:  # fmt: skip
    """Run every job to completion with at most ``max_procs`` processes and at most ``jobs_per_gpu`` per GPU. Returns
    outcomes in job order. A refused launch (``busy``) backs the whole GPU off for ``busy_retry_s``.

    Example:
        >>> class L:
        ...     n = 0
        ...     def launch(self, gpu, log, cmd): L.n += 1; return LaunchResult("started", L.n, "")
        ...     def poll(self, h): return 1 if h == 1 else 0           # first launch crashes, the relaunch succeeds
        >>> o = fan_out([GpuJob("j", ["w"], "l.log")], [8], L(), sleep=lambda s: None)[0]
        >>> o.exit_code, o.attempts
        (0, 2)
    """
    per = max(1, int(jobs_per_gpu))
    main_gpus = list(dict.fromkeys(gpus))
    spares = [g for g in dict.fromkeys(spare_gpus or []) if g not in main_gpus]
    # slot 0 of every configured GPU, then slot 1, ...; the spare pool after all configured slots
    slots = [(g, k) for k in range(per) for g in main_gpus] + [(g, k) for k in range(per) for g in spares]
    queue = list(jobs)
    running: dict[tuple[int, int], tuple[GpuJob, Any]] = {}
    refused_at: dict[int, float] = {}
    outcomes: dict[str, JobOutcome] = {j.job_id: JobOutcome(j.job_id, None, None, 0) for j in jobs}
    t_start = clock()

    def label(slot: tuple[int, int]) -> int | str:
        return slot[0] if per == 1 else f"{slot[0]}/{slot[1]}"

    def emit(event: str, **kw: Any) -> None:
        if on_update:
            busy_ids = {j.job_id for j, _ in running.values()} | {q.job_id for q in queue}
            done = sum(1 for o in outcomes.values() if o.exit_code is not None and o.job_id not in busy_ids)
            on_update({"event": event, "queued": len(queue), "running": {label(s): j.job_id for s, (j, _) in running.items()},
                       "done": done, "jobs": {k: {"gpu": o.gpu, "slot": o.slot, "exit_code": o.exit_code, "attempts": o.attempts}
                                              for k, o in outcomes.items()}, **kw})  # fmt: skip

    while queue or running:
        # 1. poll running jobs
        for slot in list(running):
            job, handle = running[slot]
            code = launcher.poll(handle)
            if code is None:
                continue
            del running[slot]
            gpu = slot[0]
            o = outcomes[job.job_id]
            o.exit_code, o.gpu, o.slot, o.attempts = code, gpu, slot[1], job.attempts
            if code != 0 and job.attempts <= job_retries:
                o.messages.append(f"attempt {job.attempts} on GPU {gpu} exited {code}; relaunching")
                queue.insert(0, job)
                emit("relaunch", job=job.job_id, gpu=gpu, slot=slot[1], exit_code=code)
            else:
                emit("finished", job=job.job_id, gpu=gpu, slot=slot[1], exit_code=code)
        # 2. start queued jobs on free slots
        now = clock()
        for slot in slots:
            if not queue or len(running) >= max_procs:
                break
            gpu = slot[0]
            if slot in running or now - refused_at.get(gpu, -1e18) < busy_retry_s:
                continue
            job = queue[0]
            r = launcher.launch(gpu, job.log, job.cmd)
            if r.state == "busy":
                refused_at[gpu] = now
                outcomes[job.job_id].messages.append(f"GPU {gpu} refused (busy)" + (f": {r.message}" if r.message and per > 1 else ""))
                emit("busy", gpu=gpu, slot=slot[1])
                continue
            if r.state == "failed":
                queue.pop(0)
                o = outcomes[job.job_id]
                o.exit_code, o.gpu = -1, gpu
                o.messages.append(f"launch failed on GPU {gpu}: {r.message}")
                emit("launch_failed", job=job.job_id, gpu=gpu, message=r.message)
                continue
            queue.pop(0)
            job.attempts += 1
            running[slot] = (job, r.handle)
            outcomes[job.job_id].gpu, outcomes[job.job_id].slot = gpu, slot[1]
            emit("started", job=job.job_id, gpu=gpu, slot=slot[1], attempt=job.attempts, pid=getattr(r, "pid", None), log=job.log)
        if max_wall_s is not None and clock() - t_start > max_wall_s:
            for job in queue:
                outcomes[job.job_id].messages.append("not started: max_wall_s reached")
            break
        if queue or running:
            emit("tick")
            sleep(poll_s)
    emit("all_finished")
    return [outcomes[j.job_id] for j in jobs]
