"""Launcher of the API-1 generation service (issue 047.2): ``python services/motiongen_server/app.py [options]``.

Runs in ``.envs/trajgen`` (``--backend real``, one GPU) or any env (``--backend fake``, CPU, for contract tests).
Binds ``127.0.0.1`` only, logs JSON lines to ``--log`` (default ``logs/api1_server.jsonl``), loads the models in the
background (``/healthz`` ready=false until done) and stops cleanly on SIGTERM / SIGINT (queued and running jobs end
CANCELLED). ``--ready-file`` receives ``{"url", "port", "pid", "backend"}`` as soon as the socket is bound.

Example (CPU fake backend on a free port)::

    .envs/sonic/bin/python services/motiongen_server/app.py --backend fake --port 0 --ready-file runs/motiongen/server/fake.json
    # -> stderr: "[api1] listening on http://127.0.0.1:<port> backend=fake pid=<pid>"

GPU (trajgen): use ``services/motiongen_server/start_server.sh <gpu>`` (pins one GPU, logs to ``logs/``).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

# numpy's BLAS on a many-core host oversubscribes small solves (the 130 IK post-pass took > 60 s instead of 0.3 s with
# the default thread count); torch/JAX set their own thread pools. Must happen before numpy is imported.
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, os.environ.get("AH_BLAS_THREADS", "1"))

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:  # allow running without the editable install
    sys.path.insert(0, str(_ROOT / "src"))

from agentic_humanoids.common.logging import configure_logging  # noqa: E402
from agentic_humanoids.motiongen.service.config import check_local_host, load_service_config, repo_path  # noqa: E402
from agentic_humanoids.motiongen.service.server import ServiceApp, make_http_server  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI arguments.

    Example:
        >>> a = parse_args(["--backend", "fake", "--port", "0"]); a.backend, a.port
        ('fake', 0)
    """
    p = argparse.ArgumentParser(description="API-1 motion generation service (localhost HTTP jobs)")
    p.add_argument("--host", default=None, help="bind address (default config server.host = 127.0.0.1)")
    p.add_argument("--port", type=int, default=None, help="port (default config server.port = 8765; 0 = free port)")
    p.add_argument("--backend", choices=["real", "fake"], default=None, help="generator (default config: real)")
    p.add_argument("--warmup", action="store_true", help="run one tiny request after loading the models")
    p.add_argument("--deterministic", action="store_true",
                   help="torch deterministic algorithms + CUBLAS_WORKSPACE_CONFIG + XLA deterministic ops")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="config override (repeatable)")
    p.add_argument("--log", default="logs/api1_server.jsonl", help="JSONL log file (repo-relative or absolute)")
    p.add_argument("--ready-file", default=None, help="write {url, port, pid, backend} here once bound")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Start the service and block until SIGTERM / SIGINT. Returns the process exit code (2: bad config / host).

    The effective bind address (``--host`` or ``server.host`` from the config / ``--set``) must be loopback.

    Example (refused before anything starts; a normal start blocks, see the module docstring)::

        >>> main(["--backend", "fake", "--port", "0", "--set", "server.host=0.0.0.0"])
        2
        >>> main(["--backend", "fake", "--port", "0", "--host", "0.0.0.0"])
        2
    """
    a = parse_args(argv)
    overrides = list(a.set)
    if a.backend:
        overrides.append(f"server.backend={a.backend}")
    if a.warmup:
        overrides.append("server.warmup=true")
    if a.deterministic:
        overrides.append("server.deterministic=true")
    if a.host:
        overrides.append(f"server.host={a.host}")
    try:
        cfg = load_service_config(overrides)
    except Exception as exc:  # noqa: BLE001 - pydantic ValidationError / bad override: refuse cleanly
        print(f"[api1] bad config: {str(exc).splitlines()[0]} ({str(exc).splitlines()[-1].strip()[:200]})",
              file=sys.stderr)  # fmt: skip
        return 2
    if cfg.server.deterministic:  # env must be set before CUDA / XLA initialise (models load later, in a thread)
        from agentic_humanoids.motiongen.service.backends import DETERMINISM_ENV

        for k, v in DETERMINISM_ENV.items():
            cur = os.environ.get(k, "")
            if v not in cur:
                os.environ[k] = f"{cur} {v}".strip() if k == "XLA_FLAGS" else v
    configure_logging(repo_path(a.log), level="INFO", stderr_level="WARNING")
    try:
        check_local_host(cfg.server.host)  # also validated by ServerCfg; kept explicit at the entry point
    except ValueError as exc:
        print(f"[api1] {exc}", file=sys.stderr)
        return 2
    app = ServiceApp(cfg)
    httpd = make_http_server(app, cfg.server.host, a.port)
    host, port = httpd.server_address[:2]
    url = f"http://{host}:{port}"
    print(f"[api1] listening on {url} backend={app.kind} pid={os.getpid()} "
          f"gpu={os.environ.get('CUDA_VISIBLE_DEVICES')}", file=sys.stderr, flush=True)  # fmt: skip
    if a.ready_file:
        rf = repo_path(a.ready_file)
        rf.parent.mkdir(parents=True, exist_ok=True)
        rf.write_text(json.dumps({"url": url, "port": port, "pid": os.getpid(), "backend": app.kind}))
    t0 = time.time()
    loader = app.load_models_async() if cfg.server.load_models_at_startup else None

    def _stop(signum: int, _frame: object) -> None:
        print(f"[api1] signal {signum}: stopping", file=sys.stderr, flush=True)
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    if loader is None:
        app.load_models()

    def _report_load() -> None:
        if loader is not None:
            loader.join()
        state = "ok" if app.models is not None else f"FAILED {app.load_error.message if app.load_error else ''}"
        print(f"[api1] models {state} cold_start_s={time.time() - t0:.1f} timings="
              f"{None if app.models is None else app.models.load_timings}", file=sys.stderr, flush=True)  # fmt: skip

    threading.Thread(target=_report_load, daemon=True).start()
    try:
        httpd.serve_forever(poll_interval=0.2)
    finally:
        app.stop()
        httpd.server_close()
        print("[api1] stopped", file=sys.stderr, flush=True)
    if app.kind == "real":  # skip interpreter teardown: torch/XLA worker threads abort() at exit (seen: exit 134)
        sys.stderr.flush()
        os._exit(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
