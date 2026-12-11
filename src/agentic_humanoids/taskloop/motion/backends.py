"""Where DreamControl runs: API-1 (``generate_motion``) on the generation host of ``configs/taskloop.yaml``
``generation.host`` -- ``local`` (default: this computer's GPU, the trajgen env) or ``ssh`` (a remote GPU host named by
the ``configs/real/hosts.env`` keys ``generation.ssh.*``).

Both go through the API-1 job service (``services/motiongen_server``), which keeps the OmniControl checkpoint and the
PyRoki/JAX retargeter warm, so one request costs a generation, not a model load:

* :class:`ServiceBackend` -- :class:`~agentic_humanoids.motiongen.service.client.MotionGenClient` against
  ``http://127.0.0.1:<port>`` (local) or the local end of an ssh tunnel (remote). Before the first request
  :meth:`ServiceBackend.ensure` checks ``/healthz``; a server that is not running is started when ``api1.autostart``:
* :class:`LocalServer` -- starts ``services/motiongen_server/app.py`` in ``generation.local_python`` on ``api1.gpu``
  only when ``nvidia-smi`` shows ``generation.min_free_gpu_gb`` free (the laptop GPU is shared with the live UI's
  perception models); it never touches another process and stops only the one it started.
* :class:`SshServer` -- opens ``ssh -N -L <tunnel_port>:127.0.0.1:<port>`` to the GPU host and, if no server answers
  there, starts one on an idle GPU (``nvidia-smi``: used memory below ``api1.ssh_gpu_max_used_mb`` and utilisation
  below ``api1.ssh_gpu_max_util_pct``), never a busy one.
* :class:`InprocBackend` -- the library ``generate_motion`` in this process (tests with ``FakeGenerator``; or a
  process that runs in the trajgen env itself).

Every backend answers a ``MotionResult`` and never raises across the boundary.

Example:
    >>> parse_gpus("0, 6200, 1874, 3\\n1, 100, 24000, 97\\n")
    [{'index': 0, 'free_mb': 6200.0, 'used_mb': 1874.0, 'util_pct': 3.0}, {'index': 1, 'free_mb': 100.0, 'used_mb': 24000.0, 'util_pct': 97.0}]
    >>> pick_idle_gpu(parse_gpus("0, 100, 24000, 97\\n1, 40000, 300, 0\\n"), max_used_mb=2000, max_util_pct=10)
    1
"""

from __future__ import annotations

import asyncio
import os
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from agentic_humanoids.common.runs import repo_root
from agentic_humanoids.real.robot_link import in_daemon_thread, run_local
from agentic_humanoids.schemas.api import MotionRequest, MotionResult
from agentic_humanoids.taskloop.config import TaskloopConfig
from agentic_humanoids.taskloop.motion.config import MotionTrackConfig

__all__ = ["Api1Backend", "GenerationUnavailable", "InprocBackend", "ServiceBackend", "LocalServer", "SshServer",
           "parse_gpus", "pick_idle_gpu", "make_backend", "NVIDIA_QUERY"]  # fmt: skip

#: nvidia-smi query used for the GPU checks
NVIDIA_QUERY = "nvidia-smi --query-gpu=index,memory.free,memory.used,utilization.gpu --format=csv,noheader,nounits"


class GenerationUnavailable(RuntimeError):
    """No API-1 server can be reached or started (the message says why: GPU busy, start failed, tunnel failed)."""


def parse_gpus(text: str) -> list[dict[str, float]]:
    """Rows of :data:`NVIDIA_QUERY` output.

    Example: see the module docstring.
    """
    out = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        try:
            out.append({"index": int(parts[0]), "free_mb": float(parts[1]), "used_mb": float(parts[2]), "util_pct": float(parts[3])})
        except ValueError:
            continue
    return out


def pick_idle_gpu(gpus: list[dict[str, float]], max_used_mb: float, max_util_pct: float) -> int | None:
    """The idle GPU with the most free memory (None: every GPU is busy).

    Example: see the module docstring.
    """
    idle = [g for g in gpus if g["used_mb"] <= max_used_mb and g["util_pct"] <= max_util_pct]
    return int(max(idle, key=lambda g: g["free_mb"])["index"]) if idle else None


@runtime_checkable
class Api1Backend(Protocol):
    """An API-1 endpoint: ``ensure()`` (reachable and ready, else :class:`GenerationUnavailable`), ``generate(req)``
    (a ``MotionResult``, never raises), ``close()``; ``host`` names it for the motion's provenance.

    Example:
        >>> isinstance(InprocBackend(), Api1Backend)
        True
        >>> InprocBackend().host
        'inproc'
    """

    host: str

    async def ensure(self) -> None: ...

    async def generate(self, req: MotionRequest, timeout_s: float | None = None) -> MotionResult: ...

    async def close(self) -> None: ...


class InprocBackend:
    """``motiongen.api.generate_motion`` in this process (``models``: e.g. ``LoadedModels(engine=None,
    generators={"dreamcontrol": FakeGenerator()})`` on the CPU).

    Example:
        >>> import asyncio
        >>> r = asyncio.run(InprocBackend().generate(MotionRequest(skill_id="fly", target={"position": [0.3, 0, 1]})))
        >>> r.state.value, r.error.code.value
        ('FAILED', 'UNKNOWN_SKILL')
    """

    host = "inproc"

    def __init__(self, models: Any = None, cfg: dict | None = None) -> None:
        self.models, self.cfg = models, cfg

    async def ensure(self) -> None:
        return None

    async def generate(self, req: MotionRequest, timeout_s: float | None = None) -> MotionResult:
        from agentic_humanoids.motiongen.api import generate_motion

        return await asyncio.to_thread(generate_motion, req, models=self.models, cfg=self.cfg)

    async def close(self) -> None:
        return None


class LocalServer:
    """Starts the API-1 server on this computer (trajgen env, ``api1.gpu``) when the GPU has room; stops only it.

    Example:
        >>> s = LocalServer(TaskloopConfig(), MotionTrackConfig()); s.argv()[-6:-4], s.pid is None
        (['--port', '8765'], True)
    """

    def __init__(self, cfg: TaskloopConfig, mc: MotionTrackConfig) -> None:
        self.cfg, self.mc = cfg, mc
        self.proc: subprocess.Popen | None = None
        self.log_path = repo_root() / "logs" / f"taskloop_api1_{mc.api1.port}.log"

    @property
    def pid(self) -> int | None:
        """PID of the server this object started (None: none)."""
        return None if self.proc is None else self.proc.pid

    def argv(self) -> list[str]:
        """The server command line (repository-relative paths; run from the repository root).

        Example: see the class docstring.
        """
        p = self.mc.api1.port
        return [self.cfg.generation.local_python, "services/motiongen_server/app.py", "--host", "127.0.0.1", "--port", str(p),
                "--log", f"logs/taskloop_api1_{p}.jsonl", "--ready-file", f"runs/taskloop/api1/ready_{p}.json"]  # fmt: skip

    async def free_gpu_gb(self) -> float | None:
        """Free memory of ``api1.gpu`` (GB) by nvidia-smi; None when it cannot be read."""
        r = await run_local(shlex.split(NVIDIA_QUERY), step="api1_gpu", timeout=15.0)
        for g in parse_gpus(r.stdout) if r.ok else []:
            if g["index"] == self.mc.api1.gpu:
                return g["free_mb"] / 1024.0
        return None

    async def start(self) -> str:
        """Start the server (after the free-memory check); returns a note. Raises :class:`GenerationUnavailable`."""
        free = await self.free_gpu_gb()
        need = self.cfg.generation.min_free_gpu_gb
        if free is None:
            raise GenerationUnavailable("nvidia-smi gave no reading for the local GPU: cannot start API-1 here")
        if free < need:
            raise GenerationUnavailable(f"local GPU {self.mc.api1.gpu} has {free:.1f} GB free < generation.min_free_gpu_gb {need:g}")
        root = repo_root()
        py = root / self.cfg.generation.local_python
        if not py.exists():
            raise GenerationUnavailable(f"{self.cfg.generation.local_python} not found (scripts/env/install_trajgen_env.sh)")
        (root / "logs").mkdir(exist_ok=True)
        (root / "runs" / "taskloop" / "api1").mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(self.mc.api1.gpu), "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
               "PYTHONDONTWRITEBYTECODE": "1", "MUJOCO_GL": "egl"}  # fmt: skip
        with self.log_path.open("ab") as fh:
            self.proc = subprocess.Popen(self.argv(), cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=fh,
                                         start_new_session=True)  # fmt: skip
        return f"started API-1 server pid {self.proc.pid} on local GPU {self.mc.api1.gpu} ({free:.1f} GB free); log {self.log_path.name}"

    async def stop(self) -> None:
        """SIGTERM the server this object started (queued jobs end CANCELLED); nothing else."""
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                await asyncio.to_thread(self.proc.wait, 20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


class SshServer:
    """API-1 on a remote GPU host over ssh: a local tunnel, and a server started on an idle GPU when none answers.

    Example:
        >>> s = SshServer(TaskloopConfig(), MotionTrackConfig(), "me@gpu", "~/ah", "~/ah/.envs/trajgen/bin/python")
        >>> s.tunnel_argv()[-3:], s.base_url
        (['-L', '18765:127.0.0.1:8765', 'me@gpu'], 'http://127.0.0.1:18765')
        >>> "CUDA_VISIBLE_DEVICES=3" in s.start_command(3)
        True
    """

    def __init__(self, cfg: TaskloopConfig, mc: MotionTrackConfig, login: str, repo: str, python: str, ssh: str = "ssh") -> None:
        if not login or login.startswith("-"):
            raise ValueError(f"bad ssh login {login!r}")
        self.cfg, self.mc, self.login, self.repo, self.python, self.ssh = cfg, mc, login, repo, python, ssh
        self.tunnel: subprocess.Popen | None = None
        self.base_url = f"http://127.0.0.1:{mc.api1.tunnel_port}"

    def _opts(self) -> list[str]:
        return ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15", "-o", "ExitOnForwardFailure=yes"]

    def tunnel_argv(self) -> list[str]:
        """``ssh -N -L <tunnel_port>:127.0.0.1:<port> <login>``.

        Example: see the class docstring.
        """
        a = self.mc.api1
        return [self.ssh, *self._opts(), "-N", "-L", f"{a.tunnel_port}:127.0.0.1:{a.port}", self.login]

    def start_command(self, gpu: int) -> str:
        """Remote command starting the server on ``gpu`` in the background (log under the checkout's ``logs/``).

        Example: see the class docstring.
        """
        p = self.mc.api1.port
        return (f"cd {self.repo} && mkdir -p logs runs/taskloop/api1 && CUDA_VISIBLE_DEVICES={gpu} "
                f"XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1 nohup {self.python} "
                f"services/motiongen_server/app.py --host 127.0.0.1 --port {p} --log logs/taskloop_api1_{p}.jsonl "
                f"--ready-file runs/taskloop/api1/ready_{p}.json > logs/taskloop_api1_{p}.log 2>&1 < /dev/null & echo $!")  # fmt: skip

    async def open_tunnel(self) -> None:
        """Start the tunnel (idempotent); :class:`GenerationUnavailable` when ssh exits at once."""
        if self.tunnel is not None and self.tunnel.poll() is None:
            return
        self.tunnel = subprocess.Popen(self.tunnel_argv(), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.PIPE, start_new_session=True)  # fmt: skip
        await asyncio.sleep(1.5)
        if self.tunnel.poll() is not None:
            err = (self.tunnel.stderr.read() if self.tunnel.stderr else b"").decode("utf-8", "replace")[-300:]
            self.tunnel = None
            raise GenerationUnavailable(f"ssh tunnel to {self.login} failed: {err.strip() or 'exited'}")

    async def start(self) -> str:
        """Start a server on an idle remote GPU; returns a note. Raises :class:`GenerationUnavailable`."""
        r = await run_local([self.ssh, *self._opts(), self.login, NVIDIA_QUERY], step="api1_gpu", timeout=30.0)
        gpu = pick_idle_gpu(parse_gpus(r.stdout), self.mc.api1.ssh_gpu_max_used_mb, self.mc.api1.ssh_gpu_max_util_pct) if r.ok else None
        if gpu is None:
            raise GenerationUnavailable(f"no idle GPU on {self.login} ({r.cause() if not r.ok else 'all busy'})")
        s = await run_local([self.ssh, *self._opts(), self.login, self.start_command(gpu)], step="api1_start", timeout=30.0)
        if not s.ok:
            raise GenerationUnavailable(f"could not start API-1 on {self.login}: {s.cause()}")
        return f"started API-1 server pid {s.stdout.strip()} on {self.login} GPU {gpu}"

    async def stop(self) -> None:
        """Close the tunnel (the remote server keeps running for the next task; stop it with its ready file's pid)."""
        if self.tunnel is not None and self.tunnel.poll() is None:
            self.tunnel.terminate()
        self.tunnel = None


class ServiceBackend:
    """API-1 over HTTP with an optional server starter (:class:`LocalServer` / :class:`SshServer`).

    Example (nothing listens and nothing may be started: unavailable, with the reason):
        >>> import asyncio
        >>> b = ServiceBackend("http://127.0.0.1:9", TaskloopConfig(), MotionTrackConfig(), server=None, host="local")
        >>> try:
        ...     asyncio.run(b.ensure())
        ... except GenerationUnavailable as e:
        ...     print(str(e)[:41])
        API-1 at http://127.0.0.1:9 not reachable
    """

    def __init__(self, base_url: str, cfg: TaskloopConfig, mc: MotionTrackConfig, *, server: LocalServer | SshServer | None,
                 host: str, client: Any = None) -> None:  # fmt: skip
        from agentic_humanoids.motiongen.service.client import MotionGenClient

        self.cfg, self.mc, self.server, self.host = cfg, mc, server, host
        self.base_url = base_url
        self.client = client or MotionGenClient(base_url, connect_timeout_s=mc.api1.health_timeout_s, download_dir=mc.api1.download_dir)
        self.notes: list[str] = []
        self._ready = False

    async def _health(self) -> dict[str, Any] | None:
        h = await in_daemon_thread(self.client.health)
        return h if isinstance(h, dict) else None

    async def ensure(self) -> None:
        """Reachable and ``ready`` (models loaded), starting the server if allowed; else :class:`GenerationUnavailable`."""
        if self._ready:
            return
        if isinstance(self.server, SshServer):
            await self.server.open_tunnel()
        h = await self._health()
        if h is None:
            if self.server is None or not self.mc.api1.autostart:
                raise GenerationUnavailable(f"API-1 at {self.base_url} not reachable and api1.autostart is off")
            self.notes.append(await self.server.start())
        t0 = time.monotonic()
        while True:
            h = await self._health()
            if h is not None and h.get("ready"):
                self._ready = True
                return
            if time.monotonic() - t0 > self.mc.api1.ready_timeout_s:
                raise GenerationUnavailable(f"API-1 at {self.base_url} not ready within {self.mc.api1.ready_timeout_s:g} s "
                                            f"({'no answer' if h is None else 'models still loading'})")  # fmt: skip
            await asyncio.sleep(2.0)

    async def generate(self, req: MotionRequest, timeout_s: float | None = None) -> MotionResult:
        """One live request; a server problem comes back as a FAILED ``MotionResult`` (SERVICE_UNAVAILABLE)."""
        from agentic_humanoids.common.errors import service_unavailable
        from agentic_humanoids.motiongen.service.errors import failed_result

        try:
            await self.ensure()
        except GenerationUnavailable as e:
            return failed_result(req.request_id, service_unavailable(str(e)))
        return await in_daemon_thread(lambda: self.client.generate_motion(req, timeout_s=timeout_s or self.cfg.generation.timeout_s))

    async def close(self) -> None:
        """Close the client and the tunnel; a local server this backend started is stopped too."""
        self.client.close()
        if self.server is not None:
            await self.server.stop()


def make_backend(cfg: TaskloopConfig, mc: MotionTrackConfig, hosts: dict[str, str] | None = None) -> ServiceBackend:
    """The backend of ``generation.host``: local (default) or ssh (hosts.env keys ``generation.ssh.*``).

    Example:
        >>> b = make_backend(TaskloopConfig(), MotionTrackConfig()); b.host, b.base_url, type(b.server).__name__
        ('local', 'http://127.0.0.1:8765', 'LocalServer')
        >>> make_backend(TaskloopConfig.model_validate({"generation": {"host": "ssh"}}), MotionTrackConfig(), {})
        Traceback (most recent call last):
        ...
        ValueError: generation.host ssh needs AH_TASKLOOP_GEN_HOST, AH_TASKLOOP_GEN_REPO, AH_TASKLOOP_GEN_PY in configs/real/hosts.env
    """
    if cfg.generation.host == "ssh":
        login, repo, py = cfg.generation.resolve_ssh(hosts or {})
        srv = SshServer(cfg, mc, login, repo, py)
        return ServiceBackend(srv.base_url, cfg, mc, server=srv, host=f"ssh:{login.split('@')[-1]}")
    return ServiceBackend(f"http://127.0.0.1:{mc.api1.port}", cfg, mc, server=LocalServer(cfg, mc), host="local")
