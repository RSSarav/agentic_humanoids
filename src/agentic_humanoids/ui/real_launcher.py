"""Start and stop a real-G1 agent run for the chat page (``--real``): one local process per typed instruction.

:class:`RealLauncher` is the real-robot counterpart of :class:`~agentic_humanoids.ui.launcher.JobLauncher` (same
:class:`~agentic_humanoids.ui.launcher.Launcher` protocol, so :class:`~agentic_humanoids.ui.harness.Harness`, the
routes and the page are unchanged). It runs ``scripts/real/ui_run.py`` on this machine (the Legion: planning, sim gate
and the robot network are local) instead of a GPU job:

* the typed text goes to the run unchanged as one ``--instruction=<text>`` argument (never through a shell);
* each run gets a new plan folder ``<real.runs_subdir>/<real.run_prefix><YYYYmmdd_HHMMSS>/`` that ``ui_run.py``
  fills (``events.jsonl`` for the page; ``summary.json``, ``step*/`` for ``g1_task.sh``); its output is ``job.log``;
* the process starts in its own session (process group); Stop sends SIGTERM to that group only (SIGKILL after
  ``real.stop_grace_s``);
* ``dry_run=True`` adds ``--dry-run`` (no robot: recorded / synthetic capture, nothing sent).

Example (a stub stands in for ``subprocess.Popen``)::

    >>> import tempfile
    >>> from agentic_humanoids.ui.config import RealUIConfig
    >>> class P:
    ...     pid = 4242
    ...     def __init__(self, argv, **kw): P.argv = argv
    ...     def poll(self): return None
    >>> t_local = time.mktime(time.strptime("20261210_120000", "%Y%m%d_%H%M%S"))  # run names use local time
    >>> L = RealLauncher(RealUIConfig(), root=Path(tempfile.mkdtemp()), dry_run=True, popen=P, clock=lambda: t_local)
    >>> job = L.start(RunRequest(instruction="touch the orange box"))
    >>> job.name, job.pid, job.gpu, [x for x in P.argv if x.startswith("--instruction")], "--dry-run" in P.argv
    ('ui_20261210_120000', 4242, None, ['--instruction=touch the orange box'], True)
    >>> L.status_extra()["real"]["dry_run"]
    True
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agentic_humanoids.ui.config import RealUIConfig
from agentic_humanoids.ui.launcher import Job, LaunchError, RunRequest

__all__ = ["RealLauncher", "real_argv"]


def real_argv(cfg: RealUIConfig, root: Path, req: RunRequest, run_dir: Path, *, dry_run: bool,
              frames: str | None = None, approval: bool | None = None, sim_gate: bool | None = None) -> list[str]:  # fmt: skip
    """The run's command: ``<python> scripts/real/ui_run.py --instruction=<text> --out <run_dir> --execute <mode>``,
    plus ``--dry-run [--frames <dir>]`` / ``--sim-gate`` (opt-in advisory sim check; default ``cfg.sim_gate``, off) /
    ``extra_args``.

    Example:
        >>> a = real_argv(RealUIConfig(), Path("/r"), RunRequest(instruction="--help; rm -rf x"), Path("/r/runs/real/ui_1"), dry_run=True)
        >>> a[1:9], a[9:], a[0] == sys.executable  # doctest: +NORMALIZE_WHITESPACE
        (['/r/scripts/real/ui_run.py', '--instruction=--help; rm -rf x', '--out', '/r/runs/real/ui_1', '--execute', 'push', '--approval', 'on'],
         ['--ask', 'on', '--grounder', 'owlv2', '--sensor-cards', 'imu,joint_encoders', '--dry-run'], True)
        >>> [x for x in real_argv(RealUIConfig(), Path("/r"), RunRequest(instruction="x"), Path("/x"), dry_run=False, sim_gate=True) if "gate" in x]
        ['--sim-gate']
        >>> [x for x in real_argv(RealUIConfig(), Path("/r"), RunRequest(instruction="x"), Path("/x"), dry_run=False, sim_gate=False) if "gate" in x]
        ['--no-gate']
        >>> "--init" in real_argv(RealUIConfig(), Path("/r"), RunRequest(instruction="Init", action="init"), Path("/x"), dry_run=False)
        True
        >>> "--bringup" in real_argv(RealUIConfig(), Path("/r"), RunRequest(instruction="Init", action="bringup"), Path("/x"), dry_run=False)
        True
        >>> "--home" in real_argv(RealUIConfig(), Path("/r"), RunRequest(instruction="Home", action="home"), Path("/x"), dry_run=False)
        True
    """
    py = cfg.python or sys.executable
    if cfg.python and not Path(py).is_absolute():
        py = str(root / py)
    on = cfg.approval_default if approval is None else approval
    argv = [py, str(root / cfg.script), f"--instruction={req.instruction}", "--out", str(run_dir), "--execute", cfg.execute,
            "--approval", "on" if on else "off"]
    if req.action == "init":  # the read-only init checklist (header switch to Real robot / Re-init)
        argv.append("--init")
    elif req.action == "bringup":  # the header's Init button: checklist + release locomotion + controller + stand
        argv.append("--bringup")
    elif req.action == "home":  # the header's Home button: stand straight + open both hands (one approval card)
        argv.append("--home")
    elif req.action:  # a quick-action button: --action <name> (the label is the chat text)
        argv += ["--action", req.action]
    ask = cfg.ask
    argv += ["--ask", "on" if ask.enabled else "off", "--grounder", ask.grounder, "--sensor-cards", ",".join(ask.sensor_cards)]
    if dry_run:
        argv.append("--dry-run")
        if frames:
            argv += ["--frames", frames]
    if not dry_run:  # the page's toggle always wins over configs/real/g1_real.yaml sim_gate.enabled (both ways)
        argv.append("--sim-gate" if (cfg.sim_gate if sim_gate is None else sim_gate) else "--no-gate")
    return argv + list(cfg.extra_args)


class RealLauncher:
    """Runs ``scripts/real/ui_run.py`` locally, one run at a time (see module docstring).

    Args:
        cfg: the ``real`` block of ``configs/ui.yaml``.
        root: repository root (default ``common.runs.repo_root``).
        dry_run: no robot (adds ``--dry-run``).
        popen / killpg / clock: injectable for tests.

    Example: see the module docstring.
    """

    def __init__(self, cfg: RealUIConfig, root: Path | None = None, *, dry_run: bool = False, popen: Any = subprocess.Popen,
                 killpg: Callable[[int, int], None] = os.killpg, clock: Callable[[], float] = time.time) -> None:  # fmt: skip
        from agentic_humanoids.common.runs import repo_root

        self.cfg, self.dry_run = cfg, dry_run
        self.root = Path(root) if root is not None else repo_root()
        self.popen, self.killpg, self.clock = popen, killpg, clock
        self.procs: dict[str, Any] = {}
        self.last_argv: list[str] = []
        self.approval_on = cfg.approval_default  # the page's toggle (ui.server POST /api/approval_mode)
        self.sim_gate_on = cfg.sim_gate  # the page's "Sim check" toggle (POST /api/sim_gate_mode): advisory, next runs
        self.ui_url: str | None = None  # this server's URL, given to each run as AH_UI_URL (perception service)
        self.camera: Any = None  # real.head_camera.SwitchableHeadCamera: follows the Dry run / Real robot switch
        from agentic_humanoids.agent.llm import choice as llm_choice

        self.llm_choice_file = self.root / cfg.runs_subdir / "llm_choice.json"  # the header's LLM selector (POST /api/llm)
        saved = llm_choice.load(self.llm_choice_file)
        if saved is not None:  # kept across UI restarts; the runs inherit it (AH_LLM_PROVIDER / AH_LLM_MODEL)
            llm_choice.apply_env(saved)

    def set_llm(self, provider: Any, model: Any) -> dict[str, str]:
        """The header's LLM selector: validate, keep (``<runs>/llm_choice.json``), apply to this server and the next
        runs (``AH_LLM_PROVIDER`` / ``AH_LLM_MODEL``). Raises ``ValueError`` for a bad choice.

        Example:
            >>> import tempfile, os
            >>> L = RealLauncher(RealUIConfig(), root=Path(tempfile.mkdtemp()), dry_run=True)
            >>> L.set_llm("claude_cli", "claude-opus-5-5"), os.environ["AH_LLM_MODEL"], L.llm_choice_file.is_file()
            ({'provider': 'claude_cli', 'model': 'claude-opus-5-5'}, 'claude-opus-5-5', True)
            >>> _ = os.environ.pop("AH_LLM_MODEL"), os.environ.pop("AH_LLM_PROVIDER")
        """
        from agentic_humanoids.agent.llm import choice as llm_choice

        c = llm_choice.validate(provider, model)
        llm_choice.save(self.llm_choice_file, c)
        return llm_choice.apply_env(c) or c

    def set_dry_run(self, dry_run: bool) -> None:
        """The header switch (``POST /api/mode``): the next runs (and the head-camera panel) use the robot or not.

        Example:
            >>> L = RealLauncher(RealUIConfig(), dry_run=True); L.set_dry_run(False); L.dry_run, L.status_extra()["real"]["dry_run"]
            (False, False)
        """
        self.dry_run = bool(dry_run)
        if self.camera is not None and hasattr(self.camera, "set_dry_run"):
            self.camera.set_dry_run(self.dry_run)

    def _frames(self) -> str | None:
        f = self.cfg.dry_run_frames
        if not f:
            return None
        return str(Path(f) if Path(f).is_absolute() else self.root / f)

    def start(self, req: RunRequest) -> Job:
        """Start ``ui_run.py`` for ``req`` in a new plan folder; raises :class:`LaunchError` when it cannot start.

        Example: see the module docstring.
        """
        now = self.clock()
        name = self.cfg.run_prefix + time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
        run_dir = self.root / self.cfg.runs_subdir / name
        if run_dir.exists():
            raise LaunchError(f"run folder {name} already exists (two starts within one second?)")
        run_dir.mkdir(parents=True)
        log = run_dir / "job.log"
        argv = real_argv(self.cfg, self.root, req, run_dir, dry_run=self.dry_run, frames=self._frames(), approval=self.approval_on,
                         sim_gate=self.sim_gate_on)  # fmt: skip
        self.last_argv = argv
        env = dict(os.environ, AH_ROOT=str(self.root), PYTHONPATH=str(self.root / "src"), PYTHONUNBUFFERED="1")
        if self.ui_url:
            env["AH_UI_URL"] = self.ui_url
        try:
            with log.open("w") as fh:
                p = self.popen(argv, cwd=str(self.root), env=env, stdout=fh, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, start_new_session=True)  # fmt: skip
        except OSError as e:
            raise LaunchError(f"could not start {self.cfg.script}: {e}", [{"gpu": None, "exit_code": None, "message": str(e)[:300]}]) from e
        self.procs[name] = p
        return Job(name=name, run_dir=run_dir, gpu=None, pid=p.pid, log=log, instruction=req.instruction, layout=req.layout,
                   t_start=now)  # fmt: skip

    def poll(self, job: Job) -> Job:
        """Mark an ended run ``exited`` with its exit code.

        Example:
            >>> from agentic_humanoids.ui.config import RealUIConfig
            >>> L = RealLauncher(RealUIConfig(), clock=lambda: 5.0)
            >>> class Done:
            ...     def poll(self): return 0
            >>> L.procs["r"] = Done()
            >>> j = Job(name="r", run_dir=Path("r"), gpu=None, pid=1, log=Path("r/job.log"), instruction="x", layout=0, t_start=0.0)
            >>> L.poll(j).state, j.exit_code, j.t_end
            ('exited', 0, 5.0)
        """
        p = self.procs.get(job.name)
        if job.state == "running" and p is not None:
            rc = p.poll()
            if rc is not None:
                job.state, job.exit_code, job.t_end = "exited", int(rc), self.clock()
        return job

    def stop(self, job: Job) -> Job:
        """SIGTERM the run's process group, SIGKILL after ``stop_grace_s``.

        Example (a real child in its own session stands in for a run)::

            >>> from agentic_humanoids.real.bringup_config import BringupConfig
            >>> from agentic_humanoids.ui.config import RealUIConfig
            >>> p = subprocess.Popen(["sleep", "30"], start_new_session=True)
            >>> cfg = RealUIConfig(stop_grace_s=0.5, bringup=BringupConfig(cancel_cleanup_s=0.2))  # run clean-up < grace
            >>> L = RealLauncher(cfg); L.procs["r"] = p
            >>> j = Job(name="r", run_dir=Path("r"), gpu=None, pid=p.pid, log=Path("r/job.log"), instruction="x", layout=0, t_start=0.0)
            >>> L.stop(j).state, p.returncode
            ('stopped', -15)
        """
        p = self.procs.get(job.name)
        if job.state != "running" or p is None:
            return job
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                self.killpg(p.pid, sig)
            except ProcessLookupError:
                break
            try:
                p.wait(timeout=self.cfg.stop_grace_s)
                break
            except subprocess.TimeoutExpired:
                continue
        job.state, job.exit_code, job.t_end = "stopped", p.poll(), self.clock()
        return job

    def actions(self) -> list[dict[str, str]]:
        """The quick-action buttons (``configs/real/quick_actions.yaml``): ``[{name, label, text, kind}]``; ``[]`` when
        the file cannot be read.

        Example:
            >>> [a["label"] for a in RealLauncher(RealUIConfig()).actions()]
            ['Stand', 'Raise right arm']
        """
        try:
            from agentic_humanoids.real.quick_actions import load_quick_actions

            return [{"name": k, "label": str(v.get("label", k)), "text": str(v.get("text", "")), "kind": str(v.get("kind"))}
                    for k, v in load_quick_actions().items()]  # fmt: skip
        except Exception:  # noqa: BLE001 - no buttons rather than no page
            return []

    def status_extra(self) -> dict[str, Any]:
        """What the page needs to label a real run (merged into ``/api/run`` ``harness``).

        Example: see the module docstring.
        """
        try:
            from agentic_humanoids.agent.llm.backends import describe

            llm = describe()
        except Exception as e:  # noqa: BLE001 - a bad configs/llm.yaml is shown, not fatal
            llm = {"provider": "invalid configs/llm.yaml", "error": str(e)[:200]}
        return {"llm": llm, "real": {"dry_run": self.dry_run, "execute": "none (dry run)" if self.dry_run else self.cfg.execute,
                         "sim_gate": self.sim_gate_on and not self.dry_run, "runs_subdir": self.cfg.runs_subdir,
                         "approval": self.approval_on, "actions": self.actions(), "ask": self.cfg.ask.enabled},
                "example": self.cfg.example, "max_instruction_chars": self.cfg.max_instruction_chars}  # fmt: skip
