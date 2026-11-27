"""Sweep worker (issue 094 step 3): execute one job (a list of runs sharing a process key) inside ONE process / GPU.

For each run: skip if already ``ok`` with the same ``config_hash`` (resume); take the exclusive per-run claim (a run
claimed by another live process is skipped as ``claimed``, so a run never executes twice at once, e.g. after a launcher
restart while old workers live on); delete a partial dir; write a ``running`` manifest; call the backend under a
wall-clock timeout (``TIMEOUT`` is a result, not an exclusion: the alarm raises a ``TimeoutError`` subclass, which API-2 maps
to ``TIMEOUT``, and a run whose alarm fired is a ``TIMEOUT`` even if the executor swallowed the exception); classify the
error code with the protocol's exclusion rule:

* none / result code (``ROBOT_FELL``, ``TARGET_UNREACHABLE`` ...) -> status ``ok`` (a completed run, ``success`` False);
* excludable code (``SIM_ERROR``, ``SERVICE_UNAVAILABLE``) -> restart the backend and re-run with the same seeds, up to
  ``automatic_reruns`` times; still failing -> status ``error``, ``excluded: true``;
* anything else (``INTERNAL``, an exception, ``INVALID_REQUEST``) -> status ``error`` (infrastructure; counts toward the
  crash-rate stopping rule).

Each job has its own startup-DR seed (``process_seed``, a hash of the job's run ids; see :func:`process_seed`): SONIC's
startup DR is drawn once per process, so every worker process gets a distinct, recorded draw (manifest ``seeds.process``).
The worker registers itself in ``<exp_dir>/_workers/`` while it runs. Progress goes to the job's status file (never the
terminal). Entry point: ``python -m agentic_humanoids.eval.sweep worker
--job <job.json>`` (started by the launcher through ``run_job.sh``).

Example:
    >>> import tempfile, json
    >>> from agentic_humanoids.eval.expand import expand, ALL_PRESENT
    >>> from agentic_humanoids.eval.protocol import load_protocol
    >>> plan = expand("E3", "tiny", features=ALL_PRESENT, backend_override="stub")
    >>> d = Path(tempfile.mkdtemp())
    >>> job = make_job("j0", d, "stub", {}, plan.runs[:3], plan.arms, load_protocol().exclusion_rule.model_dump())
    >>> run_job(job)["counts"]
    {'ok': 3}
    >>> run_job(job)["counts"]                     # resume: everything already done
    {'skipped': 3}
"""

from __future__ import annotations

import hashlib
import json
import shutil
import signal
import time
import traceback
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from agentic_humanoids.common.runs import repo_root

from .arms import ArmConfig
from .backends.base import RunOutcome, error_info, get_backend
from .expand import RunSpec
from .protocol import ExclusionCfg
from .rundir import (
    claim_run,
    completed_ok,
    finish_run,
    read_json,
    register_worker,
    release_claim,
    start_run,
    unregister_worker,
    write_json_atomic,
)

__all__ = ["make_job", "run_job", "run_job_file", "execute_one", "resolve", "process_seed", "RunTimeout"]


def resolve(p: str | Path) -> Path:
    """Repo-relative path -> absolute (absolute paths unchanged).

    Example:
        >>> resolve("runs").name
        'runs'
    """
    q = Path(p)
    return q if q.is_absolute() else repo_root() / q


def _rel(p: str | Path) -> str:
    """Repo-relative path string when ``p`` lies under the repo root, else the resolved absolute path.

    Lexical comparison first, so a path inside a code snapshot (``AH_ROOT`` = the snapshot, whose ``runs/`` is a symlink
    to the shared outputs) stays ``runs/...`` and the job file does not depend on the snapshot directory; then the
    resolved paths. A lexical match that climbs out with ``..`` does not count.

    Example:
        >>> _rel(repo_root() / "runs" / "x"), _rel("/elsewhere/x")
        ('runs/x', '/elsewhere/x')
    """
    q, root = Path(p), repo_root()
    for a, b in ((q, root), (q.resolve(), root.resolve())):
        try:
            r = a.relative_to(b)
        except ValueError:
            continue
        if ".." not in r.parts:
            return str(r)
    return str(q.resolve())


def make_job(
    job_id: str, exp_dir: str | Path, backend: str, backend_cfg: dict[str, Any], specs: list[RunSpec], arms: dict[str, Any],
    exclusion: dict[str, Any], *, per_run_timeout_s: float = 600.0, noise: dict[str, Any] | None = None,
    process_key: tuple = (), status_path: str | Path | None = None, fixed_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Self-contained job description (JSON-serialisable; paths repo-relative when inside the repo). ``fixed_settings`` =
    the protocol's ``fixed_settings`` (the API-2 backend reads the amendment-1 request mapping from it).

    Example:
        >>> make_job("j", "runs/x", "stub", {}, [], {}, {"excludable_codes": [], "result_codes": [], "infrastructure_codes": []})["job_id"]
        'j'
    """
    used = {s.arm for s in specs}
    return {
        "job_id": job_id,
        "exp_dir": _rel(resolve(exp_dir)),
        "backend": backend,
        "backend_cfg": backend_cfg,
        "process_key": list(process_key),
        "exclusion": exclusion,
        "per_run_timeout_s": per_run_timeout_s,
        "noise": noise,
        "fixed_settings": dict(fixed_settings or {}),
        "arms": {a: (arms[a] if isinstance(arms[a], dict) else arms[a].model_dump()) for a in sorted(used)},
        "specs": [s.model_dump() for s in specs],
        "status_path": _rel(resolve(status_path)) if status_path else None,
        "first_sim_seed": specs[0].sim_seed if specs else 0,
        "process_seed": process_seed(specs, process_key),
    }


def process_seed(specs: list[RunSpec], process_key: tuple | list = ()) -> int:
    """Startup seed of one worker process (SONIC's startup DR draw): a hash of (experiment, process key, run ids).

    Distinct jobs get distinct draws; the same job (same runs) gets the same draw on a re-launch. 0 for an empty job.

    Example:
        >>> from agentic_humanoids.eval.expand import expand, ALL_PRESENT
        >>> runs = expand("E1", "tiny", features=ALL_PRESENT, backend_override="stub").runs
        >>> a, b = process_seed(runs[:4], ("on",)), process_seed(runs[4:8], ("on",))
        >>> a != b, a == process_seed(runs[:4], ("on",)), 0 <= a < 2 ** 31
        (True, True, True)
    """
    if not specs:
        return 0
    key = json.dumps([specs[0].exp, specs[0].profile, [str(k) for k in process_key], sorted(s.run_id for s in specs)])
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


class RunTimeout(TimeoutError):
    """Raised by the per-run alarm. A ``TimeoutError`` so an executor's API boundary maps it to ``TIMEOUT``
    (``common.errors.from_exception``) instead of ``INTERNAL``.

    Example:
        >>> from agentic_humanoids.common.errors import from_exception
        >>> from_exception(RunTimeout("run exceeded 0.5 s")).code.value
        'TIMEOUT'
    """


_RunTimeout = RunTimeout  # backwards-compatible private name


@contextmanager
def _alarm(seconds: float | None, state: dict[str, bool] | None = None):
    if not seconds or seconds <= 0 or not hasattr(signal, "setitimer"):
        yield
        return

    def _handler(signum, frame):
        if state is not None:
            state["fired"] = True
        raise RunTimeout(f"run exceeded {seconds} s")

    try:
        old = signal.signal(signal.SIGALRM, _handler)
    except ValueError:  # not in the main thread
        yield
        return
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old)


def _timeout_outcome(timeout_s: float | None, result: dict[str, Any] | None = None, metrics: dict[str, Any] | None = None) -> RunOutcome:
    m = {**(metrics or {}), "success": False, "error_code": "TIMEOUT", "timed_out": True}
    m.setdefault("fell", False)
    m.setdefault("fell_int", int(bool(m["fell"])))
    return RunOutcome(result={**(result or {"status": "ABORTED"}), "timed_out": True}, metrics=m,
                      error=error_info("TIMEOUT", f"run exceeded {timeout_s} s", "eval_worker"))  # fmt: skip


def _call(backend, spec: RunSpec, arm: ArmConfig, run_dir: Path, timeout_s: float | None) -> RunOutcome:
    state = {"fired": False}
    try:
        with _alarm(timeout_s, state):
            out = backend.run(spec, arm, run_dir)
    except RunTimeout:
        return _timeout_outcome(timeout_s)
    except Exception as e:  # noqa: BLE001 - every exception becomes a structured INTERNAL error
        if state["fired"]:  # the alarm fired and something re-raised it as another type
            return _timeout_outcome(timeout_s, {"status": "ABORTED", "exception": f"{type(e).__name__}: {e}"[:300]})
        tb = traceback.format_exc()
        (run_dir / "logs").mkdir(parents=True, exist_ok=True)
        (run_dir / "logs" / "exception.txt").write_text(tb)
        return RunOutcome(result={"status": "ERROR"}, error=error_info("INTERNAL", f"{type(e).__name__}: {e}"[:500], "orchestrator"))
    if state["fired"]:  # the executor caught the alarm (API-2 maps it to TIMEOUT; anything else is overridden)
        return _timeout_outcome(timeout_s, {**out.result, "executor_error": out.error}, out.metrics)
    return out


def execute_one(spec: RunSpec, arm: ArmConfig, backend, exp_dir: Path, exclusion: ExclusionCfg, *,
                timeout_s: float | None = None, gpu_id: Any = None, proc_seed: int | None = None,
                owner: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
    """Run one spec with resume, claim, timeout, re-run-on-excludable and classification.

    Returns ``{status, excluded, attempts, code}``; status ``skipped`` (already ok), ``claimed`` (another live process
    holds the run; nothing touched), ``ok`` or ``error``. ``proc_seed`` (the worker's startup-DR seed) goes into the
    manifest as ``seeds.process``.

    Example:
        >>> import tempfile
        >>> from agentic_humanoids.eval.expand import expand, ALL_PRESENT
        >>> from agentic_humanoids.eval.backends.stub import StubBackend
        >>> from agentic_humanoids.eval.arms import load_arms
        >>> from agentic_humanoids.eval.protocol import load_protocol
        >>> spec = expand("E3", "tiny", features=ALL_PRESENT, backend_override="stub").runs[0]
        >>> b = StubBackend({"fail": {"B__": "SIM_ERROR"}})
        >>> execute_one(spec, load_arms()["B"], b, Path(tempfile.mkdtemp()), load_protocol().exclusion_rule)
        {'status': 'error', 'excluded': True, 'attempts': 2, 'code': 'SIM_ERROR'}
    """
    if completed_ok(exp_dir, spec.run_id, spec.config_hash):
        return {"status": "skipped", "excluded": False, "attempts": 0, "code": None}
    holder = claim_run(exp_dir, spec.run_id, owner)
    if holder is not None:
        return {"status": "claimed", "excluded": False, "attempts": 0, "code": None, "holder": holder}
    try:
        if completed_ok(exp_dir, spec.run_id, spec.config_hash):  # finished by its previous holder just before our claim
            return {"status": "skipped", "excluded": False, "attempts": 0, "code": None}
        return _execute_claimed(spec, arm, backend, exp_dir, exclusion, timeout_s, gpu_id, proc_seed)
    finally:
        release_claim(exp_dir, spec.run_id)


def _execute_claimed(spec: RunSpec, arm: ArmConfig, backend, exp_dir: Path, exclusion: ExclusionCfg, timeout_s: float | None,
                     gpu_id: Any, proc_seed: int | None) -> dict[str, Any]:  # fmt: skip
    rd = exp_dir / spec.run_id
    if rd.exists():
        shutil.rmtree(rd)
    config = {**spec.flat(), "condition": arm.condition, "hypothesis": arm.hypothesis, "spec": spec.model_dump(), "arm_config": arm.model_dump()}
    seeds = {"generation": spec.generation_seed, "sim": spec.sim_seed}
    if proc_seed is not None:
        seeds["process"] = int(proc_seed)
    rd = start_run(exp_dir, spec.run_id, config, spec.config_hash, seeds=seeds,
                   gpu_id=gpu_id, extra={"protocol_hash": spec.protocol_hash, "backend": spec.backend})  # fmt: skip
    max_attempts = 1 + max(0, exclusion.automatic_reruns)
    attempts = 0
    while True:
        attempts += 1
        t0 = time.monotonic()
        out = _call(backend, spec, arm, rd, timeout_s)
        wall = time.monotonic() - t0
        kind = exclusion.classify(out.error_code)
        if kind == "excludable" and attempts < max_attempts:
            backend.close()
            backend.setup(backend.process_key(spec, arm))
            continue
        break
    result = {**out.result, "attempts": attempts, "wall_s": round(wall, 3)}
    if kind in ("none", "result"):
        metrics = {**(out.metrics or {}), "error_code": out.error_code}
        if "success" not in metrics or not isinstance(metrics["success"], bool):
            metrics["success"] = False
        finish_run(rd, "ok", result=result, metrics=metrics, error=out.error, attempts=attempts)
        return {"status": "ok", "excluded": False, "attempts": attempts, "code": out.error_code}
    excluded = kind == "excludable"
    finish_run(rd, "error", result=result, metrics=None, error=out.error, attempts=attempts, excluded=excluded)
    if out.restart or kind == "excludable":
        backend.close()
        backend.setup(backend.process_key(spec, arm))
    return {"status": "error", "excluded": excluded, "attempts": attempts, "code": out.error_code}


def run_job(job: dict[str, Any]) -> dict[str, Any]:
    """Execute every run of a job in this process; writes the job status file; returns ``{job_id, counts, codes}``.

    Example:
        >>> run_job({"job_id": "empty", "exp_dir": "/nonexistent_eval_job", "backend": "stub", "backend_cfg": {}, "specs": [],
        ...          "arms": {}, "exclusion": {"excludable_codes": [], "result_codes": [], "infrastructure_codes": []}})["counts"]
        {}
    """
    specs = [RunSpec(**s) for s in job.get("specs", [])]
    arms = {k: ArmConfig(**v) for k, v in job.get("arms", {}).items()}
    excl = ExclusionCfg(**job["exclusion"])
    exp_dir = resolve(job["exp_dir"])
    status_path = resolve(job["status_path"]) if job.get("status_path") else None
    counts: Counter = Counter()
    codes: Counter = Counter()
    state = {"job_id": job["job_id"], "n": len(specs), "done": 0, "current": None, "counts": {}, "state": "running"}
    if not specs:
        return {"job_id": job["job_id"], "counts": {}, "codes": {}}
    pseed = job.get("process_seed")
    backend = get_backend(job["backend"], job.get("backend_cfg") or {}, job)
    key = tuple(job.get("process_key") or ())
    register_worker(exp_dir, job["job_id"], "worker", gpu=_gpu_label(), process_seed=pseed)
    gpu = _gpu_label()
    try:
        backend.setup(key)
        try:
            for i, s in enumerate(specs):
                state.update(current=s.run_id, done=i)
                if status_path:
                    write_json_atomic(status_path, state)
                r = execute_one(s, arms[s.arm], backend, exp_dir, excl, timeout_s=job.get("per_run_timeout_s"), gpu_id=gpu,
                                proc_seed=pseed, owner={"job_id": job["job_id"]})  # fmt: skip
                counts["excluded" if r["excluded"] else r["status"]] += 1
                if r["code"]:
                    codes[r["code"]] += 1
                state["counts"] = dict(counts)
        finally:
            backend.close()
    finally:
        unregister_worker(exp_dir, job["job_id"], "worker")
    state.update(done=len(specs), current=None, state="finished", counts=dict(sorted(counts.items())))
    if status_path:
        write_json_atomic(status_path, state)
    return {"job_id": job["job_id"], "counts": dict(sorted(counts.items())), "codes": dict(sorted(codes.items()))}


def _gpu_label() -> str | None:
    import os

    return os.environ.get("AH_GPU") or os.environ.get("CUDA_VISIBLE_DEVICES")


def run_job_file(path: str | Path) -> int:
    """CLI helper: run the job JSON at ``path``; prints one summary line; exit code 0 (task failures are results).

    With ``backend_cfg.hard_exit: true`` the process ends with ``os._exit(0)`` right after the summary (every run file is
    already written and the runtime closed): with the Isaac RTX camera under bwrap the process does not exit after
    ``close()`` (orchestrator known issue), and ``run_job.sh`` only writes ``EXIT_CODE`` once it does.

    Example:
        >>> run_job_file("/nonexistent/job.json")
        worker: cannot read job file /nonexistent/job.json
        2
    """
    job = read_json(path)
    if job is None:
        print(f"worker: cannot read job file {path}")
        return 2
    summary = run_job(job)
    print("worker summary:", json.dumps(summary, sort_keys=True))
    if (job.get("backend_cfg") or {}).get("hard_exit"):
        import os
        import sys

        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    return 0
