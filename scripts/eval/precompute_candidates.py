#!/usr/bin/env python
"""Precompute the API-1 candidate sets of every generated-motion arm (protocol amendment 3): one live diffusion request
(K = 8) per (cell, generation seed, skill), shared by every arm and experiment that replays it.

Units = :func:`agentic_humanoids.eval.m4_plan.candidate_units` of the M4 launch (E1 A/Ab/B/BS, E3's B, E2's H, ABL's
B/D; E4 uses the motion bank by its override), or of one ``--exp``/``--profile``. Every run of a unit then replays the
same stored set (``agentic_humanoids.eval.candidate_cache``), so all arms execute identical generated motions, S0 / S1 /
S2 are compared on identical candidates and ``score_s1`` (API-1's -(131 score)) is present. Stand units of left-hand cells
are listed as unservable and not requested (API-2's API-1 source serves right-hand targets only).

Subcommands:
* ``plan [--variant all|right --seeds 3|5 | --exp E --profile P]``    units, how many are stored, GPU-time estimate
  (requests x ``api1_live_k8_s`` + ``api1_first_request_s`` per process; any env, CPU).
* ``run ... [--shard i/n]``    generate the missing / failed / stale units of shard i (trajgen env, ONE GPU: start it
  through ``scripts/remote/clifford/run_job.sh``). Writes ``<root>/<cell>__g<seed>[__press_button]/{<request_id>/motion.npz,
  cand_<i>.npz, result.json, entry.json}``; ``entry.json`` records the request, API-1's ``config_hash``, the
  ``hint_files_sha16`` digest of the hint-calibration files the request read and the
  ``code_snapshot`` id (``AH_CODE_SNAPSHOT``, else ``SNAPSHOT.json``), which ``entry_status`` checks (``stale`` sets are
  regenerated). A previous attempt in the unit's directory is moved to ``<dir>.prev`` first, so no old candidate file
  mixes into the new set.
* ``launch ... [--gpus 4,5,6,7,9] [--shards n]``    start ``run`` shards on idle GPUs through ``run_job.sh``
  (``eval.launcher.fan_out``, never packed: a live generation process fills a GPU), wait, then print ``plan``.

Usage:
    .envs/sonic/bin/python scripts/eval/precompute_candidates.py plan --variant right --seeds 5
    .envs/sonic/bin/python scripts/eval/precompute_candidates.py launch --variant right --seeds 5 --gpus 4,5,6,7,9
    scripts/remote/clifford/run_job.sh 4 logs/cand.log .envs/trajgen/bin/python scripts/eval/precompute_candidates.py run --variant right --seeds 5

Sample output (``plan --variant right --seeds 5``):
    M4 right/5 seeds: 140 units (70 press_button, 70 press_button_stand), stored 0 (succeeded 0, failed_result 0), to generate 140;
    unservable (left-hand stand units, not requested): 0
    estimate 5.38 GPU-h = 140 requests x 133 s + 147 s per process, 1.08 h on 5 GPUs
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agentic_humanoids.eval.candidate_cache import DEFAULT_ROOT, entry_dir, entry_status, nominal_request, units_for  # noqa: E402


def units(a) -> dict:
    """Units of the selection in ``a`` (``--exp``/``--profile`` if given, else the M4 launch of ``--variant``/``--seeds``).

    Example:
        >>> len(units(argparse.Namespace(exp=None, profile=None, variant="right", seeds=5))["units"])   # doctest: +SKIP
        140
    """
    if a.exp:
        if not a.profile:
            raise SystemExit("--exp needs --profile")
        return units_for([(a.exp, a.profile, None)])
    from agentic_humanoids.eval.m4_plan import candidate_units

    return candidate_units(a.variant, int(a.seeds))


def _label(a) -> str:
    return f"{a.exp}/{a.profile}" if a.exp else f"M4 {a.variant}/{a.seeds} seeds"


def _root(a) -> str:
    if a.root:
        return a.root
    from agentic_humanoids.eval.sweep_config import load_sweep_config

    return (load_sweep_config().backends.get("execute_skill") or {}).get("candidate_cache") or DEFAULT_ROOT


def _settings() -> dict:
    """The request settings ``entry_status`` / ``nominal_request`` need, loaded once: ``{fixed_settings, orch_cfg}``.

    Example:
        >>> sorted(_settings())       # doctest: +SKIP
        ['fixed_settings', 'orch_cfg']
    """
    from agentic_humanoids.eval.protocol import load_protocol
    from agentic_humanoids.orchestrator.config import load_orchestrator_config

    return {"fixed_settings": load_protocol().fixed_settings, "orch_cfg": load_orchestrator_config()}


def _code_snapshot() -> str | None:
    """Id of the code snapshot this process runs from: ``AH_CODE_SNAPSHOT``, else ``<repo root>/SNAPSHOT.json`` ``id``,
    else ``None`` (a plain checkout).

    Example:
        >>> _code_snapshot()          # doctest: +SKIP
        'm4_0123456789ab'
    """
    env = os.environ.get("AH_CODE_SNAPSHOT")
    if env:
        return env
    from agentic_humanoids.common.runs import repo_root

    try:
        return json.loads((repo_root() / "SNAPSHOT.json").read_text()).get("id") or None
    except (OSError, ValueError, AttributeError):
        return None


def _set_aside(d: Path) -> None:
    """Move a previous attempt of a unit (stale / incomplete) to ``<d>.prev`` (replacing an older one), so the new set
    starts from an empty directory.

    Example:
        >>> _set_aside(Path("/nonexistent/unit"))      # nothing there: no-op
    """
    if not d.exists():
        return
    prev = d.with_name(d.name + ".prev")
    if prev.exists():
        shutil.rmtree(prev)
    d.rename(prev)


def cmd_plan(a) -> int:
    from agentic_humanoids.eval.m4_plan import load_plan_times

    u = units(a)
    us, root = u["units"], _root(a)
    kw = _settings() if us else {}
    st = [entry_status(root, x["cell"], x["seed"], x["k"], x["skill"], **kw) for x in us]
    n_s = sum(1 for s in st if s["state"] == "succeeded")
    n_f = sum(1 for s in st if s["state"] == "failed_result")
    todo = len(us) - n_s - n_f
    t = load_plan_times()
    shards = max(1, min(a.shards or t.e2c_shards, max(1, todo)))
    gpu_h = (todo * t.api1_live_k8_s + (shards * t.api1_first_request_s if todo else 0)) / 3600
    wall_h = (t.api1_first_request_s + math.ceil(todo / shards) * t.api1_live_k8_s) / 3600 if todo else 0.0
    by = ", ".join(f"{v} {k}" for k, v in sorted(Counter(x["skill"] for x in us).items()))
    print(f"{_label(a)}: {len(us)} units ({by or 'none'}), stored {n_s + n_f} (succeeded {n_s}, failed_result {n_f}), to generate {todo};\n"
          f"unservable (left-hand stand units, not requested): {len(u['unservable'])}\n"
          f"estimate {gpu_h:.2f} GPU-h = {todo} requests x {t.api1_live_k8_s:.0f} s + {t.api1_first_request_s:.0f} s per process, "
          f"{wall_h:.2f} h on {shards} GPUs")  # fmt: skip
    short = [s for s in st if s["state"] == "succeeded" and s["reason"] != "ok"]
    if short:
        print(f"note: {len(short)} stored set(s) have fewer than K candidates, e.g. {short[0]['dir']}: {short[0]['reason']}")
    stale = [s for s in st if s["state"] == "stale"]
    if stale:
        print(f"note: {len(stale)} stored set(s) are stale (counted in 'to generate'), e.g. {stale[0]['dir']}: {stale[0]['reason']}")
    return 0 if todo == 0 or a.cmd == "plan" else 1


def cmd_run(a) -> int:
    from agentic_humanoids.common.runs import repo_root
    from agentic_humanoids.motiongen.api import expected_config_hash, generate_motion, hint_files_sha16, load_models

    root = _root(a)
    kw = _settings()
    fs = kw["fixed_settings"]
    us = units(a)["units"]
    i, n = (int(x) for x in a.shard.split("/"))
    mine = [u for k, u in enumerate(us)
            if k % n == i and not entry_status(root, u["cell"], u["seed"], u["k"], u["skill"], **kw)["ok"]]  # fmt: skip
    print(f"[cand] shard {i}/{n}: {len(mine)} unit(s) to generate", flush=True)
    if not mine:
        return 0
    models = load_models()
    snap = _code_snapshot()
    bad = 0
    for u in mine:
        d = entry_dir(root, u["cell"], u["seed"], u["skill"])
        _set_aside(d)
        d.mkdir(parents=True, exist_ok=True)
        req = nominal_request(u["depth"], u["y"], u["z"], u["seed"], fs, k=u["k"], skill=u["skill"], orch_cfg=kw["orch_cfg"])
        try:
            rel = str(d.relative_to(repo_root()))
        except ValueError:
            rel = str(d)
        req["options"]["out_dir"] = rel

        def _hint_digest() -> str | None:  # the bytes of the hint-calibration files the request reads
            try:
                return hint_files_sha16(req)
            except Exception:  # noqa: BLE001 - reported stale by entry_status (digest unknown)
                return "unknown"

        hf = _hint_digest()  # BEFORE generation: the engine reads the calibration file when the request starts
        t0 = time.time()
        res = generate_motion(req, models=models)
        dt = round(time.time() - t0, 1)
        if _hint_digest() != hf:  # a file was rewritten during the request: which bytes it ran with is unknown
            hf = "unknown"
        (d / "result.json").write_text(res.model_dump_json(indent=1))
        try:  # API-1 records no hash for a GENERATION_FAILED outcome: the config the request ran with, then
            h = res.provenance.config_hash or expected_config_hash(req)
        except Exception:  # noqa: BLE001 - unhashable request: the set is reported stale, never replayed
            h = None
        ent = {"cell": u["cell"], "generation_seed": u["seed"], "skill": u["skill"], "used_by": u["used_by"], "selection": _label(a),
               "request": req, "state": res.state.value, "selected_index": res.selected_index, "config_hash": h,
               "hint_files_sha16": hf, "code_snapshot": snap, "wall_s": dt}  # fmt: skip
        (d / "entry.json").write_text(json.dumps(ent, indent=1))
        st = entry_status(root, u["cell"], u["seed"], u["k"], u["skill"], **kw)
        ent.update(n_candidates=st["n_candidates"], sha16=st["sha16"])
        (d / "entry.json").write_text(json.dumps(ent, indent=1))
        bad += 0 if st["ok"] else 1
        print(f"[cand] {d.name}: {res.state.value} {st['reason']} ({dt} s)", flush=True)
    return 1 if bad else 0


def cmd_launch(a) -> int:
    from agentic_humanoids.eval.launcher import GpuJob, RunJobLauncher, fan_out
    from agentic_humanoids.eval.m4_plan import load_plan_times
    from agentic_humanoids.eval.sweep_config import load_sweep_config

    sw = load_sweep_config()
    gl = [int(x) for x in a.gpus.split(",")] if a.gpus else list(sw.gpus)
    n = max(1, min(a.shards or load_plan_times().e2c_shards, len(gl)))
    py = ".envs/trajgen/bin/python"
    sel = ["--exp", a.exp, "--profile", a.profile] if a.exp else ["--variant", a.variant, "--seeds", str(a.seeds)]
    tag = f"{a.exp}_{a.profile}" if a.exp else f"{a.variant}{a.seeds}"
    extra = ["--root", a.root] if a.root else []
    jobs = [GpuJob(f"cand_{tag}_s{i}of{n}", [py, "scripts/eval/precompute_candidates.py", "run", *sel, "--shard", f"{i}/{n}", *extra],
                   f"{sw.log_dir}/{sw.log_prefix}cand_{tag}_s{i}of{n}.log") for i in range(n)]  # fmt: skip
    out = fan_out(jobs, gl, RunJobLauncher(sw.run_job, env={"AH_GPU_SHARE": ""}), spare_gpus=sw.spare_gpus, max_procs=n,
                  poll_s=sw.poll_s, busy_retry_s=sw.busy_retry_s, job_retries=sw.job_retries)  # fmt: skip
    for o in out:
        print(f"[cand] {o.job_id}: GPU {o.gpu} exit {o.exit_code} (attempts {o.attempts})")
    a.cmd = "launch"
    rc = cmd_plan(a)
    return 0 if rc == 0 and all(o.ok for o in out) else 1


def main(argv: list[str] | None = None) -> int:
    """CLI entry (see module doc).

    Example:
        >>> main(["plan", "--variant", "right", "--seeds", "5", "--root", "/nonexistent"])     # doctest: +SKIP
        0
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "run", "launch"):
        p = sub.add_parser(name)
        p.add_argument("--variant", default="all", choices=["all", "right"])
        p.add_argument("--seeds", type=int, default=3, choices=[3, 5])
        p.add_argument("--exp", default=None, help="one experiment instead of the M4 launch (needs --profile)")
        p.add_argument("--profile", default=None)
        p.add_argument("--root", default=None, help="cache root (default: sweep.yaml backends.execute_skill.candidate_cache)")
        p.add_argument("--shards", type=int, default=None)
        if name == "run":
            p.add_argument("--shard", default="0/1")
        if name == "launch":
            p.add_argument("--gpus", default=None)
    a = ap.parse_args(argv)
    return {"plan": cmd_plan, "run": cmd_run, "launch": cmd_launch}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
