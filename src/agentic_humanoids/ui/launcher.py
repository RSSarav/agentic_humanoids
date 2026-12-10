"""Start and stop a sort run for the chat page (``--harness``): one GPU job per run through ``run_job.sh``.

:class:`JobLauncher` turns what the user typed into one ``scripts/ui/run_episode.py --isaac`` job (the live agent sort
of ``sort_run.py --agent``, writing ``events.jsonl`` / ``state.jsonl`` / ``video/`` for the live page):

* the typed text goes to the agent unchanged as ``--instruction`` (one argv element, never through a shell);
* the run gets a new folder ``<harness.runs_subdir>/<YYYYmmdd_HHMMSS>_L<layout>/`` (``--out`` + ``--run-name``) and
  the job's log is ``job.log`` in it;
* the GPUs of ``harness.gpus`` are tried in order; ``run_job.sh`` refuses a busy GPU (exit 3) and the next one is
  tried; any other failure stops the search. ``run_job.sh`` starts the job with ``setsid`` and writes its pid to
  ``job.log.pid``, so the job is its own process group;
* :meth:`JobLauncher.stop` sends SIGTERM to that process group only (SIGKILL after ``harness.stop_grace_s``), after
  checking that the pid still leads its own group; nothing else is touched.

Example (a stub stands in for ``run_job.sh``: GPU 8 busy, GPU 9 starts the job)::

    >>> import tempfile
    >>> from types import SimpleNamespace as NS
    >>> from agentic_humanoids.ui.config import HarnessConfig
    >>> root = Path(tempfile.mkdtemp())
    >>> def runner(argv, **kw):
    ...     if argv[1] == "8":
    ...         return NS(returncode=3, stdout="", stderr="REFUSING: GPU 8 has running compute processes")
    ...     Path(argv[2] + ".pid").parent.mkdir(parents=True, exist_ok=True); Path(argv[2] + ".pid").write_text("4242")
    ...     return NS(returncode=0, stdout="started", stderr="")
    >>> L = JobLauncher(HarnessConfig(), root=root, runner=runner, clock=lambda: 0.0)
    >>> job = L.start(RunRequest(instruction="sort the cubes into the buckets by colour", layout=0))
    >>> job.gpu, job.pid, job.run_dir.name, [t["gpu"] for t in job.refused]
    (9, 4242, '19700101_000000_L0', [8])
    >>> argv = L.last_argv; [x for x in argv if x.startswith("--instruction=")], argv[argv.index("--run-name") + 1]
    (['--instruction=sort the cubes into the buckets by colour'], '19700101_000000_L0')
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import Field

from agentic_humanoids.schemas.base import AHModel
from agentic_humanoids.ui.config import HarnessConfig

__all__ = ["RunRequest", "Job", "LaunchError", "Launcher", "JobLauncher", "run_name", "episode_argv", "job_exit_code",
           "pid_alive"]  # fmt: skip

_EXIT_RE = re.compile(r"\[run_job\] EXIT_CODE=(-?\d+)")


class RunRequest(AHModel):
    """What the page sends to start a run: the typed instruction and the layout.

    Example:
        >>> RunRequest(instruction="sort the cubes", layout=0).layout
        0
    """

    instruction: str = Field(min_length=1)
    layout: int = 0
    action: str | None = None  # a quick-action button of the real-robot page (configs/real/quick_actions.yaml)


@dataclass
class Job:
    """One launched run. ``state``: ``running`` / ``exited`` (the job ended on its own; ``exit_code`` from the log) /
    ``stopped`` (Stop was pressed). ``refused``: the GPUs that ``run_job.sh`` refused first.

    Example:
        >>> j = Job(name="r1", run_dir=Path("runs/ui/harness/r1"), gpu=9, pid=42, log=Path("runs/ui/harness/r1/job.log"),
        ...         instruction="sort", layout=0, t_start=0.0)
        >>> s = j.summary(); s["state"], s["run_dir"], s["log"]
        ('running', 'r1', 'job.log')
    """

    name: str
    run_dir: Path
    gpu: int | None
    pid: int | None
    log: Path
    instruction: str
    layout: int
    t_start: float
    state: str = "running"
    exit_code: int | None = None
    t_end: float | None = None
    refused: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """JSON for the page (folder and log by name only: no host paths).

        Example: see the class docstring.
        """
        return {"name": self.name, "run_dir": self.run_dir.name, "gpu": self.gpu, "pid": self.pid, "log": self.log.name,
                "instruction": self.instruction, "layout": self.layout, "t_start": self.t_start, "state": self.state,
                "exit_code": self.exit_code, "t_end": self.t_end, "refused": self.refused}  # fmt: skip


class LaunchError(RuntimeError):
    """No job was started: ``tried`` lists ``{gpu, exit_code, message}`` per GPU asked.

    Example:
        >>> LaunchError("no GPU accepted the run", [{"gpu": 8, "exit_code": 3, "message": "busy"}]).tried[0]["gpu"]
        8
    """

    def __init__(self, message: str, tried: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.tried = tried or []


@runtime_checkable
class Launcher(Protocol):
    """What the harness needs from a launcher (:class:`JobLauncher`; tests use an in-process fake).

    Example:
        >>> isinstance(JobLauncher(HarnessConfig()), Launcher)
        True
    """

    def start(self, req: RunRequest) -> Job:
        """Start a run (raises :class:`LaunchError` when nothing was started)."""
        ...

    def poll(self, job: Job) -> Job:
        """Update ``job.state`` / ``exit_code`` when the job has ended."""
        ...

    def stop(self, job: Job) -> Job:
        """Kill the job (its own process group only); ``job.state`` becomes ``stopped``."""
        ...



def run_name(layout: int, now: float) -> str:
    """Folder name of a run started at ``now`` (local time): ``<YYYYmmdd_HHMMSS>_L<layout>``.

    Example:
        >>> import time as _t
        >>> run_name(2, _t.mktime((2026, 12, 9, 21, 5, 7, 0, 0, -1)))
        '20261209_210507_L2'
    """
    return time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"_L{layout}"


def episode_argv(cfg: HarnessConfig, root: Path, req: RunRequest, name: str) -> list[str]:
    """The run's command (what ``run_job.sh`` runs after the GPU argument and the log): ``run_episode.py --isaac``
    with the typed instruction as one ``--instruction=<text>`` argument, ``PYTHONPATH`` / ``AH_ROOT`` set to this checkout.

    Example:
        >>> a = episode_argv(HarnessConfig(), Path("/r"), RunRequest(instruction="put 'red' first; rm -rf x", layout=1), "n1")
        >>> a[:3], [x for x in a if x.startswith("--instruction")], a[a.index("--layouts") + 1], a[a.index("--out") + 1]
        (['env', 'PYTHONPATH=/r/src', 'AH_ROOT=/r'], ["--instruction=put 'red' first; rm -rf x"], '1', '/r/runs/ui/harness')
        >>> [x for x in episode_argv(HarnessConfig(), Path("/r"), RunRequest(instruction="--help", layout=0), "n")
        ...  if "help" in x]                     # one argv element: argparse cannot read a typed "--help" as a flag
        ['--instruction=--help']
    """
    return ["env", f"PYTHONPATH={root / 'src'}", f"AH_ROOT={root}", str(root / cfg.python), str(root / cfg.script),
            "--isaac", "--agent", cfg.agent, f"--instruction={req.instruction}", "--task", cfg.task,
            "--out", str(root / cfg.runs_subdir), "--run-name", name, "--layouts", str(req.layout), "--hard-exit",
            "--run-timeout-s", f"{cfg.run_timeout_s:g}", *cfg.extra_args]  # fmt: skip


def job_exit_code(log: Path) -> int | None:
    """The ``[run_job] EXIT_CODE=<n>`` of a job log (last one), None while the job runs.

    Example:
        >>> import tempfile
        >>> p = Path(tempfile.mkdtemp()) / "job.log"; _ = p.write_text("x\\n[run_job] EXIT_CODE=75 2026-12-09\\n")
        >>> job_exit_code(p), job_exit_code(p.with_name("none.log"))
        (75, None)
    """
    if not log.exists():
        return None
    with log.open("rb") as fh:
        fh.seek(max(0, log.stat().st_size - 4096))
        tail = fh.read().decode("utf-8", "replace")
    m = _EXIT_RE.findall(tail)
    return int(m[-1]) if m else None


def pid_alive(pid: int | None) -> bool:
    """True while process ``pid`` exists (signal 0).

    Example:
        >>> pid_alive(os.getpid()), pid_alive(None)
        (True, False)
    """
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # exists, but not ours: not our job any more (pid reused)
        return False
    return True


class JobLauncher:
    """Runs a sort as a GPU job through ``run_job.sh`` (see module docstring).

    Args:
        cfg: the ``harness`` block of ``configs/ui.yaml``.
        root: repository root (default :func:`agentic_humanoids.common.runs.repo_root`, which honours ``AH_ROOT``).
        runner: ``subprocess.run``-like callable (tests pass a stub).
        killpg: ``os.killpg``-like callable.
        clock: wall clock in seconds (names the run folder).

    Example: see the module docstring.
    """

    def __init__(self, cfg: HarnessConfig, root: Path | None = None, *, runner: Callable[..., Any] = subprocess.run,
                 killpg: Callable[[int, int], None] = os.killpg, clock: Callable[[], float] = time.time) -> None:  # fmt: skip
        from agentic_humanoids.common.runs import repo_root

        self.cfg = cfg
        self.root = Path(root) if root is not None else repo_root()
        self.runner, self.killpg, self.clock = runner, killpg, clock
        self.last_argv: list[str] = []

    def start(self, req: RunRequest) -> Job:
        """Start the run on the first GPU of ``harness.gpus`` that ``run_job.sh`` accepts; raises :class:`LaunchError`.

        Example: see the module docstring.
        """
        now = self.clock()
        name = run_name(req.layout, now)
        run_dir = self.root / self.cfg.runs_subdir / name
        if run_dir.exists():
            raise LaunchError(f"run folder {name} already exists (two starts within one second?)")
        log = run_dir / "job.log"
        env = dict(os.environ, AH_ROOT=str(self.root))
        if self.cfg.isolate:
            env["AH_ISOLATE"] = self.cfg.isolate
        tried: list[dict[str, Any]] = []
        for gpu in self.cfg.gpus:
            argv = [str(self.root / self.cfg.run_job), str(gpu), str(log), *episode_argv(self.cfg, self.root, req, name)]
            self.last_argv = argv
            try:
                r = self.runner(argv, cwd=str(self.root), env=env, capture_output=True, text=True,
                                timeout=self.cfg.start_timeout_s)  # fmt: skip
            except (OSError, subprocess.TimeoutExpired) as e:
                tried.append({"gpu": gpu, "exit_code": None, "message": f"{type(e).__name__}: {e}"[:300]})
                break
            msg = ((r.stderr or "").strip().splitlines() or [""])[-1][:300]
            if r.returncode == 0:
                pid_file = Path(str(log) + ".pid")
                pid = int(pid_file.read_text().strip()) if pid_file.exists() else None
                return Job(name=name, run_dir=run_dir, gpu=gpu, pid=pid, log=log, instruction=req.instruction,
                           layout=req.layout, t_start=now, refused=tried)  # fmt: skip
            tried.append({"gpu": gpu, "exit_code": r.returncode, "message": msg})
            if r.returncode != 3:  # 3 = GPU refused (busy): try the next one; anything else will not get better
                break
        raise LaunchError(f"no run started: GPUs {self.cfg.gpus} refused or failed", tried)

    def poll(self, job: Job) -> Job:
        """Mark a job that is no longer alive as ``exited`` with its log's exit code.

        Example:
            >>> j = Job(name="r", run_dir=Path("r"), gpu=9, pid=None, log=Path("r/job.log"), instruction="s", layout=0, t_start=0.0)
            >>> JobLauncher(HarnessConfig(), clock=lambda: 5.0).poll(j).state, j.t_end
            ('exited', 5.0)
        """
        if job.state == "running" and not pid_alive(job.pid):
            job.state, job.exit_code, job.t_end = "exited", job_exit_code(job.log), self.clock()
        return job

    def stop(self, job: Job) -> Job:
        """SIGTERM the job's process group, SIGKILL after ``stop_grace_s`` if it is still there; only when the pid still
        leads its own process group (the ``setsid`` of ``run_job.sh``).

        Example (a real child in its own session stands in for a job)::

            >>> p = subprocess.Popen(["sleep", "30"], start_new_session=True)
            >>> j = Job(name="r", run_dir=Path("r"), gpu=9, pid=p.pid, log=Path("r/job.log"), instruction="s", layout=0, t_start=0.0)
            >>> L = JobLauncher(HarnessConfig(stop_grace_s=0.5)); _ = L.stop(j); _ = p.wait(5)
            >>> j.state, p.returncode
            ('stopped', -15)
        """
        if job.state != "running" or job.pid is None:
            return job
        try:
            leads = os.getpgid(job.pid) == job.pid
        except ProcessLookupError:
            leads = False
        if leads:
            self._signal(job.pid, signal.SIGTERM)
            t_end = time.monotonic() + self.cfg.stop_grace_s
            while time.monotonic() < t_end and self._group_alive(job.pid):
                time.sleep(0.1)
            if self._group_alive(job.pid):
                self._signal(job.pid, signal.SIGKILL)
        job.state, job.exit_code, job.t_end = "stopped", job_exit_code(job.log), self.clock()
        return job

    def _signal(self, pgid: int, sig: int) -> None:
        try:
            self.killpg(pgid, sig)
        except ProcessLookupError:
            pass

    @staticmethod
    def _group_alive(pgid: int) -> bool:
        try:
            os.killpg(pgid, 0)  # a zombie leader still counts (run_job.sh jobs are reaped by init, not by this server)
        except (ProcessLookupError, PermissionError):
            return False
        return True
