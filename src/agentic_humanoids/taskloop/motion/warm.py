"""Init's generation step: make sure the API-1 server (live DreamControl) is up and warm before the first typed task.

Measured on the Legion laptop (``motion/README.md``): the first request after a server start took 137.5 s (model load
25.8 s, JAX compile inside the retarget 86.4 s), a warm one 41 s. The server outlives the run that starts it (its own
session; later runs find it by its health check), so warming it once during Init helps every later task.

:func:`warm_generation`:
1. ``backend.ensure()``: the server answers and its models are loaded (started on the local GPU when it is not running
   and ``generation.min_free_gpu_gb`` is free; ``api1.ready_timeout_s``);
2. unless this server process was warmed already (``runs/taskloop/api1/warm_<port>.json`` holds the pid of the
   server it warmed, read from the server's ready file), one throwaway reach (``warmup`` in
   ``configs/taskloop_motion.yaml``) is **submitted, not awaited**: the compile runs in the background while the
   person gets ready; the first typed task then waits about the warm time.

Returns ``(status, summary, numbers)`` like an Init check (``real.init_check``). Never commands the robot.

Example (a stand-in backend; no server, no GPU):
    >>> import asyncio, tempfile
    >>> class Client:
    ...     def submit(self, req): return "job-7"
    >>> class Backend:
    ...     client, notes = Client(), ["started API-1 server pid 42"]
    ...     async def ensure(self): pass
    >>> d = Path(tempfile.mkdtemp())
    >>> st, summary, n = asyncio.run(warm_generation(backend=Backend(), state_dir=d, server_pid=lambda: 42))
    >>> st, "warm-up job job-7 submitted" in summary
    ('ok', True)
    >>> asyncio.run(warm_generation(backend=Backend(), state_dir=d, server_pid=lambda: 42))[1]
    'API-1 ready (started API-1 server pid 42); already warmed (server pid 42)'
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

from agentic_humanoids.taskloop.config import TaskloopConfig, load_taskloop_config
from agentic_humanoids.taskloop.interfaces import DCMotionSpec
from agentic_humanoids.taskloop.motion.config import MotionTrackConfig, load_motion_config

__all__ = ["warm_generation", "server_pid_from_ready_file"]


def server_pid_from_ready_file(port: int, root: Path | None = None) -> int | None:
    """PID in ``runs/taskloop/api1/ready_<port>.json`` (written by the server when its socket is bound), or None.

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp()); (d / "runs/taskloop/api1").mkdir(parents=True)
        >>> _ = (d / "runs/taskloop/api1/ready_8765.json").write_text('{"pid": 9}')
        >>> server_pid_from_ready_file(8765, d), server_pid_from_ready_file(1, d)
        (9, None)
    """
    from agentic_humanoids.common.runs import repo_root

    p = (root or repo_root()) / "runs" / "taskloop" / "api1" / f"ready_{port}.json"
    try:
        return int(json.loads(p.read_text())["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


async def warm_generation(cfg: TaskloopConfig | None = None, mc: MotionTrackConfig | None = None,
                          hosts: dict[str, str] | None = None, *, backend: Any = None, state_dir: Path | None = None,
                          server_pid: Callable[[], int | None] | None = None) -> tuple[str, str, dict[str, Any]]:  # fmt: skip
    """See the module docstring. ``backend`` / ``state_dir`` / ``server_pid``: injectable for tests.

    Example: see the module docstring.
    """
    from agentic_humanoids.common.runs import repo_root
    from agentic_humanoids.real.robot_link import in_daemon_thread
    from agentic_humanoids.taskloop.motion.backends import GenerationUnavailable, make_backend
    from agentic_humanoids.taskloop.motion.request import plan_request

    cfg = cfg or load_taskloop_config()
    mc = mc or load_motion_config()
    if backend is None:
        backend = make_backend(cfg, mc, hosts)
    t0 = time.monotonic()
    try:
        await backend.ensure()
    except GenerationUnavailable as e:
        return "failed", f"live DreamControl unavailable: {e}"[:300], {}
    ready_s = round(time.monotonic() - t0, 1)
    started = "; ".join(getattr(backend, "notes", []) or []) or "already running"
    head = f"API-1 ready ({started})"
    w = mc.warmup
    if not w.enabled:
        return "ok", f"{head}; warm-up off (warmup.enabled)", {"ready_s": ready_s}
    sdir = state_dir or (repo_root() / "runs" / "taskloop" / "api1")
    marker = sdir / f"warm_{mc.api1.port}.json"
    pid = (server_pid or (lambda: server_pid_from_ready_file(mc.api1.port)))()
    try:
        done = json.loads(marker.read_text())
    except (OSError, ValueError):
        done = {}
    if pid is not None and done.get("pid") == pid:
        return "ok", f"{head}; already warmed (server pid {pid})", {"ready_s": ready_s}
    spec = DCMotionSpec(text=w.text, kind="reach", target_rb=tuple(w.target_rb), hand=w.hand, standoff_m=w.standoff_m)
    req = plan_request(spec, mc, seed=0, request_id=f"warmup_{int(time.time())}").request
    job = await in_daemon_thread(backend.client.submit, req)
    if not isinstance(job, str):
        err = getattr(getattr(job, "error", None), "message", None) or str(job)
        return "failed", f"{head}; warm-up request refused: {err}"[:300], {"ready_s": ready_s}
    sdir.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"pid": pid, "job_id": job, "stamp": time.time()}))
    return "ok", (f"{head}; warm-up job {job} submitted (the one-time JAX compile runs in the background, ~1.5 min on "
                  f"the laptop GPU; the first task waits about the warm time)"), {"ready_s": ready_s}  # fmt: skip
