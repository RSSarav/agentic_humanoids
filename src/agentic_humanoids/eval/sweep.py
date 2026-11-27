"""Automated benchmark sweep runner (issue 094): expand -> preflight -> jobs -> GPU fan-out -> status -> index.

CLI (``.envs/sonic/bin/python -m agentic_humanoids.eval.sweep <cmd>``; long runs via ``scripts/eval/run_sweep.sh`` which
backgrounds the launcher and logs to ``logs/``):

* ``plan EXP|all --profile P [--backend stub] [--out F]``   dry-run: counts per arm / DR, blocked arms, out-of-workspace
  cells, stated-vs-expanded run counts; writes ``expansion.json``; exits 0 (``--strict``: 1 on a count mismatch).
* ``run EXP --profile P [--backend B] [--launcher runjob|local|inline] [--gpus 8,2] [--max-procs 2] [--limit N]
  [--shard i/n] [--required-only] [--exp-dir D] [--orphans wait|refuse]``   refuses blocked required arms and failed
  preflights (exit 2), resumes (skips ``ok`` runs with the same config hash, deletes partial ones), groups runs by backend
  process key (DR, encoder), chunks them into jobs of ``runs_per_job`` and fans the jobs out over the GPUs, up to
  ``jobs_per_gpu`` (``sweep.yaml``, default 2; ``--set jobs_per_gpu=1`` = one job per idle GPU) of this sweep's jobs per GPU
  through ``run_job.sh`` with ``AH_GPU_SHARE`` (a GPU running any process that is not a job of this checkout is refused).
  Progress: ``<exp_dir>/status.json``.

  Restart after the launcher died: workers started through ``run_job.sh`` (``nohup setsid``) outlive it. Before touching
  any run dir the sweep lists the processes registered in ``<exp_dir>/_workers/`` that are still alive and, by default,
  waits for them to finish (``--orphans refuse``: exit 2 instead); partial dirs of runs claimed by a live process are never
  deleted, and the per-run claim in the worker makes a run execute at most once at a time. Job ids carry a launch number
  (``<exp>_L02_j000``), so a new launch never shares a job file, status file or log with an earlier one.
  ``--arms B,D`` runs only those arms (optional arms left out are listed as "not run: not selected"); ``--reuse-from
  DIR`` (repeatable) first copies finished ``ok`` runs with the same run id, arm config, unit, seeds, DR, factors, backend
  and protocol hash from an earlier experiment dir (e.g. E1's arm B runs into E3 / ABL: same request, same seeds; DR-on
  draws are per-reset from the sim seed) and marks them ``reused_from`` in the manifest, instead of re-running them.
  ``--reuse-required A,B,BS``: every planned run of those arms must be completed in the exp dir after that copy (copied, or
  already there); otherwise the sweep is refused (``status.json`` state ``refused``, exit 2) before any job is built or
  launched (post hoc E1W pairs its new arms with E1's copied A / B / BS runs and must never re-run them).
* ``worker --job F``   (used by the launcher) execute one job.
* ``status EXP_DIR``   counts by status.

Example:
    >>> import tempfile
    >>> d = tempfile.mkdtemp()
    >>> main(["run", "E3", "--profile", "tiny", "--backend", "stub", "--launcher", "inline", "--exp-dir", d, "--quiet"])
    0
    >>> json.loads((Path(d) / "status.json").read_text())["counts"]
    {'ok': 16, 'pending': 0}
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from .arms import ArmConfig, load_arms
from .backends.base import get_backend
from .expand import Plan, RunSpec, expand, shard
from .launcher import GpuJob, LocalLauncher, RunJobLauncher, fan_out
from .protocol import Protocol, load_experiment_cfg, load_protocol
from .rundir import (
    live_workers,
    read_json,
    rebuild_index,
    register_worker,
    reset_partial,
    status_counts,
    unregister_worker,
    write_json_atomic,
)
from .sweep_config import SweepConfig, load_sweep_config, runs_root
from .worker import completed_ok, make_job, resolve, run_job, run_job_file

__all__ = ["default_exp_dir", "build_jobs", "next_launch", "run_sweep", "plan_summary", "reuse_completed", "main"]


def default_exp_dir(exp: str, profile: str, cfg: SweepConfig | None = None) -> Path:
    """``<runs_root>/<exp>_<profile>`` (``runs/E1_smoke``).

    Example:
        >>> default_exp_dir("E1", "smoke").name
        'E1_smoke'
    """
    return runs_root(cfg) / f"{exp}_{profile}"


def plan_summary(plan: Plan) -> dict[str, Any]:
    """Compact dict of a plan for printing / ``expansion.json`` headers.

    Example:
        >>> from agentic_humanoids.eval.expand import ALL_PRESENT
        >>> s = plan_summary(expand("E1", "smoke", features=ALL_PRESENT)); s["required"], s["expected_required"], s["count_ok"]
        (80, 80, True)
    """
    c = plan.counts
    exp_ok = c.get("expected_required") is None or c.get("expected_required") == c.get("required")
    return {"exp": plan.exp, "profile": plan.profile, "protocol_hash": plan.protocol_hash, "total": c.get("total"),
            "required": c.get("required"), "expected_required": c.get("expected_required"), "count_ok": exp_ok,
            "by_arm": c.get("by_arm"), "by_dr": c.get("by_dr"), "claim_n_min": c.get("claim_n_min"),
            "blocked_required": plan.blocked_required, "not_run": plan.not_run, "out_of_workspace": c.get("out_of_workspace")}  # fmt: skip


def _lock(exp_dir: Path) -> Path:
    lock = exp_dir / "_sweep.lock"
    if lock.exists():
        try:
            pid = int(lock.read_text().strip())
            os.kill(pid, 0)
            raise RuntimeError(f"another sweep (pid {pid}) is using {exp_dir}")
        except (ValueError, ProcessLookupError):
            pass
        except PermissionError as e:
            raise RuntimeError(f"another sweep is using {exp_dir}") from e
    lock.write_text(str(os.getpid()))
    return lock


def next_launch(exp_dir: Path) -> int:
    """Launch number for a new ``run`` in ``exp_dir``: 1 + the highest ``_L<n>_`` among existing job files.

    Example:
        >>> import tempfile; d = Path(tempfile.mkdtemp()); (d / "_jobs").mkdir(); next_launch(d)
        1
        >>> (d / "_jobs" / "x_L03_j000.json").write_text("{}") and next_launch(d)
        4
    """
    jd = exp_dir / "_jobs"
    nums = [int(m.group(1)) for f in jd.glob("*.json") if (m := re.search(r"_L(\d+)_j\d+", f.name))] if jd.is_dir() else []
    return max(nums, default=0) + 1


def build_jobs(
    plan_runs: list[RunSpec], arms: dict[str, ArmConfig], backend_name: str, backend_cfg: dict[str, Any], exp_dir: Path,
    protocol: Protocol, sweep: SweepConfig, *, noise: dict[str, Any] | None = None, tag: str = "", launch: int | None = None,
) -> list[dict[str, Any]]:  # fmt: skip
    """Group runs by the backend's process key, chunk by ``runs_per_job`` and write ``<exp_dir>/_jobs/<job_id>.json``.

    Job ids are ``<exp_dir name><tag>_L<launch>_j<nnn>`` (``launch`` default: :func:`next_launch`), unique per launch.

    Example:
        >>> import tempfile
        >>> from agentic_humanoids.eval.expand import ALL_PRESENT
        >>> p = expand("E1", "tiny", features=ALL_PRESENT, backend_override="stub")
        >>> d = Path(tempfile.mkdtemp()) / "E1_tiny"
        >>> jobs = build_jobs(p.runs, load_arms(), "stub", {}, d, load_protocol(), load_sweep_config(overrides=["runs_per_job=20"]))
        >>> [len(j["specs"]) for j in jobs], jobs[0]["job_id"], len({j["process_seed"] for j in jobs})
        ([20, 20, 16], 'E1_tiny_L01_j000', 3)
        >>> build_jobs(p.runs[:1], load_arms(), "stub", {}, d, load_protocol(), load_sweep_config())[0]["job_id"]
        'E1_tiny_L02_j000'
    """
    backend = get_backend(backend_name, backend_cfg)
    groups: OrderedDict[tuple, list[RunSpec]] = OrderedDict()
    for r in plan_runs:
        groups.setdefault(tuple(backend.process_key(r, arms[r.arm])), []).append(r)
    jobs = []
    jd = exp_dir / "_jobs"
    jd.mkdir(parents=True, exist_ok=True)
    n = max(1, sweep.runs_per_job)
    launch = next_launch(exp_dir) if launch is None else launch
    for key, rs in groups.items():
        for i in range(0, len(rs), n):
            jid = f"{exp_dir.name}{tag}_L{launch:02d}_j{len(jobs):03d}"
            job = make_job(jid, exp_dir, backend_name, backend_cfg, rs[i : i + n], arms, protocol.exclusion_rule.model_dump(),
                           per_run_timeout_s=sweep.per_run_timeout_s, noise=noise, process_key=key,
                           status_path=jd / f"{jid}.status.json", fixed_settings=protocol.fixed_settings)  # fmt: skip
            write_json_atomic(jd / f"{jid}.json", job)
            jobs.append(job)
    return jobs


_REUSE_KEYS = ("arm", "unit", "cell", "sample_id", "generation_seed", "sim_seed", "dr", "factors", "backend", "protocol_hash")


def reuse_completed(exp_dir: str | Path, runs: list[RunSpec], arms: dict[str, ArmConfig], sources: list[str | Path]) -> list[dict[str, str]]:
    """Copy finished ``ok`` runs from earlier experiment dirs into ``exp_dir`` instead of re-running them.

    A source run qualifies when it has the same run id, its manifest status is ``ok``, its stored spec matches on
    ``arm, unit, cell, sample_id, generation_seed, sim_seed, dr, factors, backend, protocol_hash`` and its stored arm config
    equals the current one. The copy gets this experiment's spec + config hash (so resume treats it as done) and
    ``reused_from = {exp_dir, run_id, config_hash}`` in its manifest. Runs already ``ok`` here are left alone.

    Example:
        >>> import tempfile
        >>> from agentic_humanoids.eval.expand import ALL_PRESENT
        >>> src, dst = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        >>> _ = run_sweep("E1", "tiny", backend="stub", launcher="inline", exp_dir=src, quiet=True)
        >>> e3 = expand("E3", "tiny", features=ALL_PRESENT, backend_override="stub").runs
        >>> got = reuse_completed(dst, e3, load_arms(), [src]); len(got), {g["arm"] for g in got}
        (8, {'B'})
        >>> completed_ok(dst, got[0]["run_id"], next(r.config_hash for r in e3 if r.run_id == got[0]["run_id"]))
        True
    """
    import shutil

    ed = Path(exp_dir)
    out: list[dict[str, str]] = []
    for r in runs:
        if completed_ok(ed, r.run_id, r.config_hash):
            continue
        want = r.model_dump()
        for src in sources:
            sd = Path(src) / r.run_id
            man = read_json(sd / "manifest.json")
            if not man or man.get("status") != "ok":
                continue
            cfg = man.get("config") or {}
            sp = cfg.get("spec") or {}
            if any(sp.get(k) != want.get(k) for k in _REUSE_KEYS) or cfg.get("arm_config") != arms[r.arm].model_dump():
                continue
            dst = ed / r.run_id
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(sd, dst)
            from .worker import _rel

            src_info = {"exp_dir": _rel(Path(src)), "run_id": r.run_id, "config_hash": man.get("config_hash")}
            new_cfg = {**cfg, **r.flat(), "spec": want}
            man2 = {**man, "experiment": ed.name, "config": new_cfg, "config_hash": r.config_hash, "reused_from": src_info}
            write_json_atomic(dst / "manifest.json", man2)
            out.append({"run_id": r.run_id, "arm": r.arm, "from": src_info["exp_dir"]})
            break
    return out


def _noise_cfg(exp: str, protocol: Protocol) -> dict[str, Any] | None:
    ec = load_experiment_cfg(exp, protocol)
    if not ec.noise:
        return None
    from .noise import load_noise_spec

    return load_noise_spec(ec.noise).model_dump()


def run_sweep(
    exp: str, profile: str, *, backend: str | None = None, launcher: str = "runjob", exp_dir: str | Path | None = None,
    gpus: list[int] | None = None, max_procs: int | None = None, limit: int | None = None, shard_spec: str | None = None,
    include_optional: bool = True, sweep_overrides: list[str] | None = None, quiet: bool = False, orphans: str = "wait",
    only_arms: list[str] | None = None, reuse_from: list[str | Path] | None = None, reuse_required: list[str] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Run (or resume) one experiment; returns the final status dict (also written to ``<exp_dir>/status.json``).

    ``orphans``: what to do with live workers of an earlier launch of this experiment dir (see module doc): ``wait`` for
    them (default) or ``refuse`` (exit 2). ``only_arms``: run only these arms; ``reuse_from``: experiment dirs whose
    matching finished runs are copied instead of re-run (:func:`reuse_completed`); ``reuse_required``: arms whose every
    planned run must be completed in the exp dir after that copy, else refuse (these arms are never executed here).

    Raises:
        SystemExit(2): a required arm is blocked, a run fails its preflight, live workers exist with ``orphans="refuse"``,
        or a ``reuse_required`` arm has no planned run or a planned run that is not completed after the reuse (nothing is
        launched).

    Example:
        >>> import tempfile
        >>> st = run_sweep("E6", "tiny", backend="stub", launcher="inline", exp_dir=tempfile.mkdtemp(), quiet=True)
        >>> st["counts"]["ok"], st["n_runs"]
        (8, 8)
        >>> d = Path(tempfile.mkdtemp())
        >>> try:                                       # nothing to copy B from: refused, nothing runs
        ...     run_sweep("E3", "tiny", backend="stub", launcher="inline", exp_dir=d, quiet=True, reuse_required=["B"])
        ... except SystemExit as e:
        ...     e.code, json.loads((d / "status.json").read_text())["state"], sorted(p.name for p in d.glob("*__*"))
        (2, 'refused', [])
    """
    sweep = load_sweep_config(overrides=sweep_overrides)
    protocol = load_protocol()
    arms = load_arms()
    plan = expand(exp, profile, protocol=protocol, arms=arms, features=sweep.features, include_optional=include_optional,
                  backend_override=backend if backend == "stub" else None, only_arms=only_arms)  # fmt: skip
    if only_arms:
        ec0 = load_experiment_cfg(exp, protocol)
        left = [a for a in list(ec0.arms_required) + (list(ec0.arms_optional) if include_optional else []) if a not in only_arms]
        plan.not_run += [{"arm": a, "reason": "not run: not selected for this sweep (--arms)"} for a in left]
    ed = Path(exp_dir) if exp_dir else default_exp_dir(exp, profile, sweep)
    ed.mkdir(parents=True, exist_ok=True)
    write_json_atomic(ed / "_plan.json", json.loads(plan.to_json()))
    if plan.blocked_required:
        msg = "; ".join(b["reason"] for b in plan.blocked_required)
        _say(quiet, f"REFUSED {exp}/{profile}: required arm(s) blocked: {msg}")
        write_json_atomic(ed / "status.json", {"exp": exp, "profile": profile, "state": "refused", "reason": msg})
        raise SystemExit(2)
    bname = backend or load_experiment_cfg(exp, protocol).backend
    bcfg = dict(sweep.backends.get(bname) or {})
    be = get_backend(bname, bcfg)
    ec = load_experiment_cfg(exp, protocol)
    bad_opt: dict[str, str] = {}
    bad = []
    for r in plan.runs:
        why = be.preflight(r, arms[r.arm])
        if why and r.arm in ec.arms_optional:
            bad_opt.setdefault(r.arm, why)
        elif why:
            bad.append((r.run_id, why))
    if bad_opt:  # optional arms the executor cannot run yet: reported as "not run: <reason>", never launched
        plan.runs = [r for r in plan.runs if r.arm not in bad_opt]
        plan.not_run += [{"arm": a, "reason": f"not run: {w}"} for a, w in sorted(bad_opt.items())]
        write_json_atomic(ed / "_plan.json", json.loads(plan.to_json()))
    if bad:
        _say(quiet, f"REFUSED {exp}/{profile}: {len(bad)} run(s) fail preflight, e.g. {bad[0][1]}")
        write_json_atomic(ed / "status.json", {"exp": exp, "profile": profile, "state": "refused", "reason": bad[0][1], "n_bad": len(bad)})
        raise SystemExit(2)
    req_arms = list(dict.fromkeys(reuse_required or []))
    unplanned = [a for a in req_arms if not any(r.arm == a for r in plan.runs)]
    if unplanned:
        msg = f"--reuse-required arm(s) {', '.join(unplanned)} have no planned run in {exp}/{profile} (not an arm of it, or not selected)"
        _say(quiet, f"REFUSED {exp}/{profile}: {msg}")
        write_json_atomic(ed / "status.json", {"exp": exp, "profile": profile, "state": "refused", "reason": msg})
        raise SystemExit(2)
    lock = _lock(ed)
    try:
        _handle_orphans(ed, exp, profile, orphans, sweep.poll_s, quiet)
        reset_partial(ed)
        runs = plan.runs
        if reuse_from:
            reused = reuse_completed(ed, runs, arms, list(reuse_from))
            _say(quiet, f"{exp}/{profile}: reused {len(reused)} finished run(s) from {sorted({x['from'] for x in reused})}")
        if req_arms:  # before sharding and before any job file: these arms are copied, never executed here
            miss = [r.run_id for r in runs if r.arm in req_arms and not completed_ok(ed, r.run_id, r.config_hash)]
            if miss:
                src = ", ".join(_show(Path(s)) for s in reuse_from or []) or "none given"
                msg = (f"{len(miss)} planned run(s) of reuse-required arm(s) {','.join(req_arms)} are not completed in {_show(ed)} "
                       f"after the reuse (--reuse-from: {src}), e.g. {miss[0]}")  # fmt: skip
                _say(quiet, f"REFUSED {exp}/{profile}: {msg}")
                write_json_atomic(ed / "status.json", {"exp": exp, "profile": profile, "state": "refused", "reason": msg,
                                                       "n_missing_reuse": len(miss), "missing_reuse": miss[:50]})  # fmt: skip
                raise SystemExit(2)
        if shard_spec:
            i, n = (int(x) for x in shard_spec.split("/"))
            runs = shard(runs, i, n)
        pending = [r for r in runs if not completed_ok(ed, r.run_id, r.config_hash)]
        if limit:
            pending = pending[:limit]
        tag = f"_s{shard_spec.replace('/', 'of')}" if shard_spec else ""
        launch = next_launch(ed)
        while (sweep.abs_path(sweep.log_dir) / f"{sweep.log_prefix}{ed.name}{tag}_L{launch:02d}_j000.log").exists():
            launch += 1  # an exp dir that was deleted and recreated: never append to an earlier launch's worker log
        jobs = build_jobs(pending, arms, bname, bcfg, ed, protocol, sweep, noise=_noise_cfg(exp, protocol), tag=tag, launch=launch)
        expected = [r.run_id for r in runs]
        base = {"exp": exp, "profile": profile, "protocol_hash": plan.protocol_hash, "backend": bname, "launcher": launcher,
                "jobs_per_gpu": sweep.jobs_per_gpu if launcher == "runjob" else 1,
                "n_runs": len(runs), "n_pending_at_start": len(pending), "n_jobs": len(jobs),
                "not_run": plan.not_run, "out_of_workspace": len(plan.out_of_workspace)}  # fmt: skip
        events: list[dict] = []

        def update(ev: dict) -> None:
            if ev.get("event") == "started" and ev.get("pid"):
                register_worker(ed, ev["job"], "launcher", pid=int(ev["pid"]), gpu=ev.get("gpu"), log=ev.get("log"))
            elif ev.get("event") in ("finished", "relaunch") and ev.get("job"):
                unregister_worker(ed, ev["job"], "launcher")
            if ev.get("event") != "tick":
                events.append({k: v for k, v in ev.items() if k in ("event", "job", "gpu", "slot", "exit_code", "attempt", "message", "pid")})
            write_json_atomic(ed / "status.json", {**base, "state": "running", "counts": status_counts(ed, expected),
                                                   "launcher_state": {k: ev.get(k) for k in ("queued", "running", "done")},
                                                   "jobs": ev.get("jobs"), "events_tail": events[-30:]})  # fmt: skip

        outcomes: list[dict] = []
        if launcher == "inline":
            for j in jobs:
                s = run_job(j)
                outcomes.append({"job_id": j["job_id"], "gpu": None, "exit_code": 0, "attempts": 1, "counts": s["counts"]})
                update({"event": "finished", "job": j["job_id"]})
        else:
            gl = sweep.gpus if gpus is None else gpus
            L = RunJobLauncher(sweep.run_job, sweep.isolate, env=sweep.share_env()) if launcher == "runjob" else LocalLauncher()
            py = sweep.python if sweep.abs_path(sweep.python).exists() else sys.executable
            gjobs = [GpuJob(j["job_id"], [py, "-m", "agentic_humanoids.eval.sweep", "worker", "--job", _jobfile(ed, j["job_id"])],
                            f"{sweep.log_dir}/{sweep.log_prefix}{j['job_id']}.log") for j in jobs]  # fmt: skip
            res = fan_out(gjobs, gl, L, spare_gpus=sweep.spare_gpus, max_procs=max_procs or sweep.max_procs, poll_s=sweep.poll_s,
                          busy_retry_s=sweep.busy_retry_s, job_retries=sweep.job_retries, on_update=update,
                          jobs_per_gpu=1 if launcher == "local" else sweep.jobs_per_gpu)  # fmt: skip
            outcomes = [{"job_id": o.job_id, "gpu": o.gpu, "slot": o.slot, "exit_code": o.exit_code, "attempts": o.attempts,
                         "messages": o.messages[-5:]} for o in res]  # fmt: skip
        n_idx = rebuild_index(ed)
        reset_left = [rid for rid, m in _scan_running(ed).items()]
        final = {**base, "state": "finished", "counts": status_counts(ed, expected), "index_lines": n_idx,
                 "jobs_failed": [o for o in outcomes if o["exit_code"] != 0], "left_running": reset_left,
                 "events_tail": events[-30:]}  # fmt: skip
        write_json_atomic(ed / "status.json", final)
        _say(quiet, f"{exp}/{profile}: {final['counts']} ({len(jobs)} jobs) -> {_show(ed)}/status.json")
        return final
    finally:
        lock.unlink(missing_ok=True)


def _handle_orphans(ed: Path, exp: str, profile: str, policy: str, poll_s: float, quiet: bool) -> None:
    live = live_workers(ed)
    if not live:
        return
    desc = ", ".join(f"{k} (pid {v.get('pid')})" for k, v in sorted(live.items()))
    if policy == "refuse":
        _say(quiet, f"REFUSED {exp}/{profile}: {len(live)} process(es) of an earlier launch still running: {desc}")
        write_json_atomic(ed / "status.json", {"exp": exp, "profile": profile, "state": "refused",
                                               "reason": f"live workers of an earlier launch: {desc}"})  # fmt: skip
        raise SystemExit(2)
    _say(quiet, f"{exp}/{profile}: waiting for {len(live)} process(es) of an earlier launch: {desc}")
    t0 = time.monotonic()
    while live:
        write_json_atomic(ed / "status.json", {"exp": exp, "profile": profile, "state": "waiting_for_orphans",
                                               "orphans": live, "waited_s": round(time.monotonic() - t0, 1)})  # fmt: skip
        time.sleep(max(0.05, min(poll_s, 5.0)))
        live = live_workers(ed)


def _jobfile(ed: Path, job_id: str) -> str:
    p = ed / "_jobs" / f"{job_id}.json"
    from .worker import _rel

    return _rel(p)


def _scan_running(ed: Path) -> dict[str, dict]:
    from .rundir import scan

    return {k: v for k, v in scan(ed).items() if v.get("status") in (None, "running")}


def _show(p: Path) -> str:
    from .worker import _rel

    return _rel(p)


def _say(quiet: bool, msg: str) -> None:
    if not quiet:
        print(msg)


def main(argv: list[str] | None = None) -> int:
    """CLI entry (see module doc). Returns the exit code.

    Example:
        >>> main(["plan", "E1", "--profile", "smoke", "--all-features", "--quiet"])
        0
    """
    ap = argparse.ArgumentParser(prog="python -m agentic_humanoids.eval.sweep", description="Benchmark sweep runner (issue 094)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("plan", help="dry-run expansion (no execution)")
    pp.add_argument("exp")
    pp.add_argument("--profile", default="smoke")
    pp.add_argument("--backend", default=None)
    pp.add_argument("--out", default=None, help="expansion.json path (default: print only)")
    pp.add_argument("--all-features", action="store_true", help="treat every arm prerequisite as built (counts only)")
    pp.add_argument("--strict", action="store_true", help="exit 1 when an expanded count differs from the stated one")
    pp.add_argument("--quiet", action="store_true")
    rp = sub.add_parser("run", help="run / resume an experiment")
    rp.add_argument("exp")
    rp.add_argument("--profile", default="smoke")
    rp.add_argument("--backend", default=None)
    rp.add_argument("--launcher", default="runjob", choices=["runjob", "local", "inline"])
    rp.add_argument("--exp-dir", default=None)
    rp.add_argument("--gpus", default=None, help="comma list, e.g. 8,2 (default: sweep.yaml gpus, then spare_gpus)")
    rp.add_argument("--max-procs", type=int, default=None)
    rp.add_argument("--limit", type=int, default=None)
    rp.add_argument("--shard", default=None, help="i/n")
    rp.add_argument("--required-only", action="store_true")
    rp.add_argument("--arms", default=None, help="comma list: run only these arms (others listed as not run)")
    rp.add_argument("--reuse-from", action="append", default=[], help="experiment dir whose matching ok runs are copied, not re-run")
    rp.add_argument("--reuse-required", default=None,
                    help="comma list of arms that are only copied: every planned run of them must be completed after --reuse-from, "
                         "else refuse (exit 2) before anything launches")  # fmt: skip
    rp.add_argument("--set", action="append", default=[], help="sweep.yaml override, e.g. runs_per_job=4")
    rp.add_argument("--orphans", default="wait", choices=["wait", "refuse"],
                    help="live workers of an earlier launch: wait for them (default) or refuse (exit 2)")
    rp.add_argument("--quiet", action="store_true")
    wp = sub.add_parser("worker", help="execute one job file (used by the launcher)")
    wp.add_argument("--job", required=True)
    sp = sub.add_parser("status", help="counts by status of an experiment dir")
    sp.add_argument("exp_dir")
    a = ap.parse_args(argv)

    if a.cmd == "worker":
        return run_job_file(resolve(a.job))
    if a.cmd == "status":
        st = read_json(resolve(a.exp_dir) / "status.json") or {}
        print(json.dumps({"counts": status_counts(resolve(a.exp_dir)), "state": st.get("state")}, sort_keys=True))
        return 0
    if a.cmd == "plan":
        from .expand import ALL_PRESENT

        protocol = load_protocol()
        exps = sorted(protocol.experiments) if a.exp == "all" else [a.exp]
        feats = ALL_PRESENT if a.all_features else None
        out, bad = {}, 0
        for e in exps:
            p = expand(e, a.profile, protocol=protocol, features=feats, backend_override=a.backend)
            s = plan_summary(p)
            bad += 0 if s["count_ok"] else 1
            out[e] = {"summary": s, "runs": [r.run_id for r in p.runs]}
            _say(a.quiet, f"{e}/{a.profile}: total {s['total']}, required {s['required']} (stated {s['expected_required']}, "
                          f"{'OK' if s['count_ok'] else 'MISMATCH'}), by_arm {s['by_arm']}, by_dr {s['by_dr']}, claim n/arm/DR {s['claim_n_min']}, "
                          f"blocked {[b['arm'] for b in s['blocked_required']]}, not run {[b['arm'] for b in s['not_run']]}")  # fmt: skip
        if a.out:
            o = resolve(a.out)
            o.parent.mkdir(parents=True, exist_ok=True)
            o.write_text(json.dumps(out, sort_keys=True, indent=1))
        return 1 if (a.strict and bad) else 0
    gl = [int(x) for x in a.gpus.split(",")] if a.gpus else None
    try:
        run_sweep(a.exp, a.profile, backend=a.backend, launcher=a.launcher, exp_dir=resolve(a.exp_dir) if a.exp_dir else None,
                  gpus=gl, max_procs=a.max_procs, limit=a.limit, shard_spec=a.shard, include_optional=not a.required_only,
                  sweep_overrides=a.set, quiet=a.quiet, orphans=a.orphans, only_arms=a.arms.split(",") if a.arms else None,
                  reuse_from=[resolve(x) for x in a.reuse_from] or None,
                  reuse_required=[x for x in a.reuse_required.split(",") if x] if a.reuse_required else None)  # fmt: skip
    except SystemExit as e:
        return int(e.code or 0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
