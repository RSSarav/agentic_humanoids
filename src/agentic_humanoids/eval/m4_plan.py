"""M4 headline launch plan (protocol amendments 2-3): stages, run counts and a wall-time estimate with GPU packing.

The stages are the ones ``scripts/eval/run_m4_benchmarks.sh`` runs, in order, for a grid variant (``all`` cells or
``right``-hand cells only) and a seed count (3 or 5): CAND (amendment 3: the API-1 live K = 8 candidate sets of EVERY
generated-motion arm of the later stages, one request per (cell, seed, skill), trajgen env, idle GPUs; see
:func:`candidate_units`), E1 (arms A, Ab, B, BS), E3 (arm G; B copied from E1), E2 (arm H), E4 (arms A, B under target
noise, motion bank by E4's override), ABL (arm D; B copied from E1). Profiles: ``m4<a|r><3|5>`` for E1 / E3 / ABL
(DR on + off), ``m4h<a|r>`` for E2 / E4 (DR on, 5 seeds). Stand units of left-hand cells cannot get generated motion
(API-2's API-1 source is right-handed): the ``all`` variant lists them as ``unservable`` and their runs as
``refused_preflight`` (the sweep refuses such a launch).

Estimate: every executed run costs its arm's measured run time (``configs/experiments/m4_plan.yaml``), runs are chunked
into worker jobs exactly as the sweep does (per DR condition, ``runs_per_job``), each job adds ``job_start_s``, and the jobs
of a stage are list-scheduled on ``len(gpus) * jobs_per_gpu`` processes (longest job first); stages run one after another.
With packing the per-run time is multiplied by ``packed_slowdown`` (measured 1.41 for 2 jobs per GPU with identical
outcomes; see ``configs/experiments/m4_plan.yaml``).

CLI: ``.envs/sonic/bin/python -m agentic_humanoids.eval.m4_plan [--variant all|right] [--seeds 3|5] [--gpus 4,5,6,7,9]
[--jobs-per-gpu 2] [--matrix] [--json]``

Example:
    >>> [(s.name, s.profile) for s in stages("right", 5)]
    [('CAND', 'm4r5+m4hr'), ('E1', 'm4r5'), ('E3', 'm4r5'), ('E2', 'm4hr'), ('E4', 'm4hr'), ('ABL', 'm4r5')]
    >>> e = estimate("right", 5, gpus=[4, 5, 6, 7, 9], jobs_per_gpu=2)
    >>> [(r["stage"], r["executed"], r["reused"], r["n_per_arm_dr"]) for r in e["stages"]]
    [('CAND', 140, 0, None), ('E1', 560, 0, 70), ('E3', 140, 140, 70), ('E2', 400, 0, 50), ('E4', 500, 0, 50), ('ABL', 100, 100, 50)]
    >>> e["stages"][0]["gpu_h"], e["stages"][0]["wall_h"]       # 140 requests x 133 s + 147 s per process, 5 processes
    (5.38, 1.08)
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
from dataclasses import dataclass
from typing import Any

from agentic_humanoids.common.config import ConfigModel, load_config

__all__ = ["Stage", "PlanTimes", "load_plan_times", "profiles_for", "stages", "sweep_pairs", "candidate_units", "makespan", "estimate", "main"]


class PlanTimes(ConfigModel):
    """``configs/experiments/m4_plan.yaml``.

    Example:
        >>> load_plan_times().run_time_s["A"], load_plan_times().packed_slowdown
        (115.0, 1.41)
    """

    run_time_s: dict[str, float]
    default_run_time_s: float = 100.0
    job_start_s: float = 120.0
    packed_slowdown: float = 1.0
    api1_live_k8_s: float = 133.0
    api1_first_request_s: float = 147.0
    e2c_shards: int = 5


def load_plan_times(overrides: list[str] | None = None) -> PlanTimes:
    """Load the run-time model.

    Example:
        >>> load_plan_times(["job_start_s=0"]).job_start_s
        0.0
    """
    return load_config("experiments/m4_plan", overrides, model=PlanTimes)  # type: ignore[return-value]


@dataclass(frozen=True)
class Stage:
    """One launch stage: ``arms`` are executed, ``reuse`` arms are copied from the E1 directory of the same profile.

    Example:
        >>> Stage("E3", "E3", "m4a3", ("G",), ("B",)).kind
        'sweep'
    """

    name: str
    exp: str
    profile: str
    arms: tuple[str, ...]
    reuse: tuple[str, ...] = ()
    kind: str = "sweep"


def profiles_for(variant: str, seeds: int) -> tuple[str, str]:
    """(profile of E1 / E3 / ABL, profile of E2 / E4) for a grid variant and seed count (same rule as the launch script).

    Example:
        >>> profiles_for("all", 3), profiles_for("right", 5)
        (('m4a3', 'm4ha'), ('m4r5', 'm4hr'))
    """
    if variant not in ("all", "right") or int(seeds) not in (3, 5):
        raise ValueError(f"variant must be all|right and seeds 3|5, got {variant!r}, {seeds!r}")
    v = variant[0]
    return f"m4{v}{int(seeds)}", f"m4h{v}"


def stages(variant: str = "all", seeds: int = 3) -> list[Stage]:
    """The launch stages in order (see module doc).

    Example:
        >>> [s.name for s in stages()]
        ['CAND', 'E1', 'E3', 'E2', 'E4', 'ABL']
    """
    p, ph = profiles_for(variant, seeds)
    return [Stage("CAND", "*", f"{p}+{ph}", (), kind="precompute"), Stage("E1", "E1", p, ("A", "Ab", "B", "BS")),
            Stage("E3", "E3", p, ("G",), ("B",)), Stage("E2", "E2", ph, ("H",)), Stage("E4", "E4", ph, ("A", "B")),
            Stage("ABL", "ABL", p, ("D",), ("B",))]  # fmt: skip


def sweep_pairs(variant: str = "all", seeds: int = 3) -> list[tuple[str, str, list[str]]]:
    """``(experiment, profile, arms incl. reused)`` of every sweep stage (what the candidate sets must cover).

    Example:
        >>> sweep_pairs("right", 3)[:2]
        [('E1', 'm4r3', ['A', 'Ab', 'B', 'BS']), ('E3', 'm4r3', ['G', 'B'])]
    """
    return [(st.exp, st.profile, list(st.arms) + list(st.reuse)) for st in stages(variant, seeds) if st.kind == "sweep"]


def candidate_units(variant: str = "all", seeds: int = 3) -> dict[str, list[dict[str, Any]]]:
    """Stored candidate sets the launch needs (:func:`agentic_humanoids.eval.candidate_cache.units_for` of :func:`sweep_pairs`).

    Example:
        >>> u = candidate_units("right", 5); len(u["units"]), len(u["unservable"])
        (140, 0)
        >>> len(candidate_units("all", 3)["unservable"])          # 8 left-hand cells x 3 seeds (stand arms)
        24
    """
    from .candidate_cache import units_for

    return units_for(sweep_pairs(variant, seeds))


def makespan(durations: list[float], procs: int) -> float:
    """Wall time of independent jobs on ``procs`` processes, longest job first onto the least-loaded process.

    Example:
        >>> makespan([10, 10, 10], 2), makespan([5, 1], 4), makespan([], 3)
        (20.0, 5.0, 0.0)
    """
    if not durations:
        return 0.0
    loads = [0.0] * max(1, int(procs))
    heapq.heapify(loads)
    for d in sorted(durations, reverse=True):
        heapq.heappush(loads, heapq.heappop(loads) + float(d))
    return max(loads)


def _stage_runs(st: Stage) -> tuple[list, dict[str, Any]]:
    from .expand import ALL_PRESENT, expand

    plan = expand(st.exp, st.profile, features=ALL_PRESENT, only_arms=list(st.arms) + list(st.reuse))
    return plan.runs, plan.counts


def estimate(variant: str = "all", seeds: int = 3, *, gpus: list[int] | None = None, jobs_per_gpu: int | None = None,
             times: PlanTimes | None = None, runs_per_job: int | None = None) -> dict[str, Any]:  # fmt: skip
    """Per-stage executed / reused runs, n per arm per DR, GPU hours and wall hours, plus totals.

    Example:
        >>> e = estimate("right", 5, gpus=[4, 5], jobs_per_gpu=1)
        >>> e["procs"], e["totals"]["executed"], e["stages"][1]["n_per_arm_dr"], e["totals"]["refused_preflight"]
        (2, 1840, 70, 0)
    """
    from .sweep_config import load_sweep_config

    sw = load_sweep_config()
    t = times or load_plan_times()
    gl = list(gpus if gpus is not None else sw.gpus)
    per = int(jobs_per_gpu if jobs_per_gpu is not None else sw.jobs_per_gpu)
    rpj = max(1, int(runs_per_job or sw.runs_per_job))
    procs = max(1, len(gl) * per)
    slow = t.packed_slowdown if per > 1 else 1.0
    rows = []
    cu = candidate_units(variant, seeds)
    bad = {(u["cell"], u["seed"]) for u in cu["unservable"]}
    for st in stages(variant, seeds):
        if st.kind == "precompute":
            n_u = len(cu["units"])
            shards = max(1, min(t.e2c_shards, len(gl), n_u))
            gpu_s = n_u * t.api1_live_k8_s + shards * t.api1_first_request_s
            wall = t.api1_first_request_s + math.ceil(n_u / shards) * t.api1_live_k8_s if n_u else 0.0
            arms = sorted({x.split(":")[1] for u in cu["units"] for x in u["used_by"]})
            skills = {s: sum(1 for u in cu["units"] if u["skill"] == s) for s in sorted({u["skill"] for u in cu["units"]})}
            rows.append({"stage": st.name, "exp": st.exp, "profile": st.profile, "arms": arms, "executed": n_u, "reused": 0,
                         "n_per_arm_dr": None, "jobs": shards, "gpu_h": round(gpu_s / 3600, 2), "wall_h": round(wall / 3600, 2),
                         "refused_preflight": 0, "unservable": len(cu["unservable"]), "requests_by_skill": skills,
                         "note": f"API-1 live K=8 requests x {t.api1_live_k8_s:.0f} s (+{t.api1_first_request_s:.0f} s per process; trajgen, idle GPUs)"})  # fmt: skip
            continue
        runs, counts = _stage_runs(st)
        ex = [r for r in runs if r.arm in st.arms]
        reused = sum(1 for r in runs if r.arm in st.reuse)
        from .arms import load_arms
        from .motion_provenance import effective_motion
        from .protocol import load_experiment_cfg

        arms_c, ec = load_arms(), load_experiment_cfg(st.exp)
        refused = sum(1 for r in ex if (r.cell, r.generation_seed) in bad and r.hand == "left"
                      and effective_motion(arms_c[r.arm], ec)["skill"] == "press_button_stand"
                      and effective_motion(arms_c[r.arm], ec)["source"] == "generated")  # fmt: skip
        groups: dict[str, list] = {}
        for r in ex:
            groups.setdefault(r.dr, []).append(r)
        durs = []
        for rs in groups.values():
            for i in range(0, len(rs), rpj):
                durs.append(t.job_start_s + slow * sum(t.run_time_s.get(r.arm, t.default_run_time_s) for r in rs[i : i + rpj]))
        rows.append({"stage": st.name, "exp": st.exp, "profile": st.profile, "arms": list(st.arms), "executed": len(ex), "reused": reused,
                     "n_per_arm_dr": counts.get("claim_n_min"), "jobs": len(durs), "gpu_h": round(sum(durs) / 3600, 2),
                     "wall_h": round(makespan(durs, procs) / 3600, 2), "refused_preflight": refused})  # fmt: skip
    tot = {k: round(sum(r[k] for r in rows), 2) for k in ("executed", "reused", "jobs", "gpu_h", "wall_h", "refused_preflight")}
    for k in ("executed", "reused", "jobs", "refused_preflight"):
        tot[k] = int(tot[k])
    return {"variant": variant, "seeds": int(seeds), "gpus": gl, "jobs_per_gpu": per, "procs": procs, "runs_per_job": rpj,
            "packed_slowdown": slow, "stages": rows, "totals": tot}  # fmt: skip


def _table(e: dict[str, Any]) -> str:
    hdr = f"variant {e['variant']}, {e['seeds']} seeds; GPUs {e['gpus']} x {e['jobs_per_gpu']} jobs = {e['procs']} processes"
    lines = [hdr, "| stage | exp/profile | arms | executed (CAND: API-1 requests) | reused | n/arm/DR | refused at preflight | jobs | GPU-h | wall h |",
             "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in e["stages"]:
        lines.append(f"| {r['stage']} | {r['exp']}/{r['profile']} | {','.join(r['arms'])} | {r['executed']} | {r['reused']} | "
                     f"{r['n_per_arm_dr'] if r['n_per_arm_dr'] is not None else '-'} | {r['refused_preflight']} | {r['jobs']} | {r['gpu_h']} | {r['wall_h']} |")  # fmt: skip
    t = e["totals"]
    lines.append(f"| total | | | {t['executed']} | {t['reused']} | | {t['refused_preflight']} | {t['jobs']} | {t['gpu_h']} | {t['wall_h']} |")
    c = e["stages"][0]
    if c.get("unservable"):
        lines.append(f"\n{c['unservable']} stand unit(s) of left-hand cells have no generated motion (API-2's API-1 source is right-handed): "
                     f"{t['refused_preflight']} run(s) would be refused at preflight, so this variant cannot launch until API-2 serves "
                     "left-hand API-1 clips.")  # fmt: skip
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI (see module doc); prints one table per (variant, seeds) or JSON.

    Example:
        >>> main(["--variant", "right", "--seeds", "5", "--json"]) == 0      # doctest: +ELLIPSIS
        {...
        True
    """
    ap = argparse.ArgumentParser(prog="python -m agentic_humanoids.eval.m4_plan", description="M4 launch plan and wall-time estimate")
    ap.add_argument("--variant", default="all", choices=["all", "right"])
    ap.add_argument("--seeds", type=int, default=3, choices=[3, 5])
    ap.add_argument("--gpus", default=None, help="comma list (default: sweep.yaml gpus)")
    ap.add_argument("--jobs-per-gpu", type=int, default=None, help="default: sweep.yaml jobs_per_gpu")
    ap.add_argument("--matrix", action="store_true", help="every variant x seed count, packed and one job per GPU")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    gl = [int(x) for x in a.gpus.split(",")] if a.gpus else None
    if a.matrix:
        out = [estimate(v, s, gpus=gl, jobs_per_gpu=j) for v in ("all", "right") for s in (3, 5) for j in (a.jobs_per_gpu or 2, 1)]
    else:
        out = [estimate(a.variant, a.seeds, gpus=gl, jobs_per_gpu=a.jobs_per_gpu)]
    if a.json:
        print(json.dumps(out if a.matrix else out[0], indent=1))
    else:
        print("\n\n".join(_table(e) for e in out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
