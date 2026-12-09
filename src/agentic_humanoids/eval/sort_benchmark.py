"""Sort MVP benchmark (plan M11): merge the per-layout sort runs of each condition and compute the pre-registered metrics.

The protocol is ``configs/experiments/sort_mvp.yaml`` (:class:`SortBenchmarkCfg`): task ``t200_sort``, 6 layouts x 3
seeds per condition (scripted, plan + replay, plan + live, loop + live), ``gt`` perception and the attachment grasp
disclosed. ``scripts/orchestrator/sort_run.py`` runs one layout per Isaac process, so a condition is a set of directories
(``<runs_root>/<out_prefix>_L<layout>/``, each with ``rows.jsonl``, ``summary.json``, ``config_snapshot.json`` and, for
agent episodes, ``<run_id>/loop.json``). For each condition this module

1. **merges** the directories (sorted by name) and **dedups by run_id**: the last row of a run id wins (a TIMEOUT row
   followed by a resumed row keeps the resumed one); every TIMEOUT row read is counted, superseded or final;
2. checks every final row against the protocol (:mod:`agentic_humanoids.eval.sort_benchmark_checks`): its directory's
   ``config_snapshot.json`` (CPU fake, video off, another agent or task, config overrides; applies to every episode of
   the directory) and what the row itself shows (no video, another agent provider, another perception). An episode with
   any deviation is **excluded from the headline metrics** and listed separately with its deviations (``deviating``);
   directories whose snapshot may not cover all their episodes (``sort_run.py`` rewrites it on every launch, ``--resume``
   included) are flagged with the episodes concerned (``snapshot_coverage``);
3. computes, over the protocol-conforming final rows: full-sort success with its Wilson 95 % CI
   (:func:`agentic_humanoids.orchestrator.metrics.wilson_ci`, the one ``sort_run.sort_summary`` uses), also with missing
   and deviating cells counted as failures; mean cubes correct and its histogram; success per layout; per-skill success;
   the failure taxonomy (episode labels, their stage, ErrorCodes and failure modes of the failed skill calls); wall time;
4. for agent conditions: tool calls and failed calls per episode, the ErrorCodes of failed calls, recoveries (a failed
   skill call later followed by a success of the same skill on the same object), loop status, the model that answered
   (``loop.json`` per-turn model), and the provider usage from ``loop.json`` (tokens and the provider-reported cost, per
   turn and per episode, with how many episodes recorded them; "not recorded" when absent);
5. lists the **missing cells** (expected run ids without a row) and rows outside the protocol: never silently dropped.

A final TIMEOUT row is a failed episode (``failure: timeout``) without a sort score: it counts in the full-sort rate and
is excluded from mean cubes correct (``unscored``). Markdown: :mod:`agentic_humanoids.eval.sort_benchmark_report`.
CLI: ``scripts/eval/sort_benchmark.py``.

Example (synthetic rows):
    >>> cfg = load_sort_benchmark_config(["layouts=[0]", "seeds=[0,1]"])
    >>> rows = [{"run_id": "t200_sort_L0_s0", "status": "TIMEOUT", "error": "TIMEOUT", "success": False, "wall_s": 901.0},
    ...         {"run_id": "t200_sort_L0_s0", "success": True, "n_correct": 3, "failure": None, "wall_s": 400.0,
    ...          "skills": {"place": {"n": 3, "succeeded": 3}}, "steps": []}]
    >>> s = condition_summary(cfg, "scripted", rows)
    >>> s["full_sort"]["succeeded"], s["full_sort"]["n"], s["missing"], s["dedup"]["timeout_rows"], s["dedup"]["timeouts_superseded"]
    (1, 1, ['t200_sort_L0_s1'], 1, 1)
"""

from __future__ import annotations

import glob as _glob
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator

from agentic_humanoids.common.config import ConfigModel, load_config
from agentic_humanoids.common.runs import read_jsonl
from agentic_humanoids.eval.sort_benchmark_checks import episode_models, row_deviations, snapshot_covers, snapshot_deviations
from agentic_humanoids.orchestrator.metrics import wilson_ci

__all__ = ["SortCondition", "SortBenchmarkCfg", "load_sort_benchmark_config", "expected_run_ids", "launch_commands",
           "condition_dirs", "dedup_rows", "load_condition", "snapshot_deviations", "row_deviations", "recoveries",
           "usage_summary", "condition_summary", "benchmark", "num_stats"]  # fmt: skip


class SortCondition(BaseModel):
    """One benchmark condition of ``configs/experiments/sort_mvp.yaml``.

    Example:
        >>> SortCondition(label="x", kind="agent_plan", status="blocked", blocked_by="G1", out_prefix="mvp_x").launch is None
        True
        >>> SortCondition(label="x", kind="scripted", out_prefix="mvp_x")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        pydantic_core._pydantic_core.ValidationError: 1 validation error for SortCondition
        ...
    """

    model_config = ConfigDict(extra="forbid")
    label: str
    kind: Literal["scripted", "agent_plan", "agent_loop"]
    status: Literal["ready", "blocked"] = "ready"
    blocked_by: str | None = None
    agent: str | None = None        # sort_run.py --agent value (None = scripted)
    out_prefix: str
    launch: str | None = None       # command template: {gpu} {layout} {out_dir} {run_timeout_s}

    @model_validator(mode="after")
    def _check(self) -> SortCondition:
        if self.status == "ready" and not self.launch:
            raise ValueError(f"condition {self.label!r} is ready but has no launch command")
        if self.status == "blocked" and not self.blocked_by:
            raise ValueError(f"condition {self.label!r} is blocked but names no blocker (blocked_by)")
        return self


class SortBenchmarkCfg(ConfigModel):
    """``configs/experiments/sort_mvp.yaml``: the pre-registered sort protocol.

    Example:
        >>> c = load_sort_benchmark_config(); c.task, c.layouts, c.seeds, list(c.conditions)
        ('t200_sort', [0, 1, 2, 3, 4, 5], [0, 1, 2], ['scripted', 'plan_replay', 'plan_live', 'loop_live'])
        >>> c.conditions["plan_live"].status, c.perception, c.video
        ('blocked', 'gt', True)
    """

    name: str
    task: str
    layouts: list[int]
    seeds: list[int]
    n_objects: int = 3
    perception: str
    grasp_mode: str
    video: bool = True
    run_timeout_s: float = 900.0
    runs_root: str
    headline: Literal["full_sort"] = "full_sort"
    conditions: dict[str, SortCondition]


def load_sort_benchmark_config(overrides: list[str] | None = None, name: str = "experiments/sort_mvp") -> SortBenchmarkCfg:
    """Load the protocol (``a.b=v`` overrides).

    Example:
        >>> load_sort_benchmark_config(["seeds=[0]"]).seeds
        [0]
    """
    return load_config(name, overrides, model=SortBenchmarkCfg)  # type: ignore[return-value]


def expected_run_ids(cfg: SortBenchmarkCfg) -> list[str]:
    """Run ids the protocol expects per condition (``sort_run.py``'s ``<task>_L<layout>_s<seed>``).

    Example:
        >>> expected_run_ids(load_sort_benchmark_config(["layouts=[2]", "seeds=[0,1]"]))
        ['t200_sort_L2_s0', 't200_sort_L2_s1']
    """
    return [f"{cfg.task}_L{L}_s{s}" for L in cfg.layouts for s in cfg.seeds]


def launch_commands(cfg: SortBenchmarkCfg, condition: str, gpu: str = "<gpu>") -> list[str]:
    """The pre-registered launch command of a ready condition, one per layout (one Isaac process per layout).

    Example:
        >>> launch_commands(load_sort_benchmark_config(["layouts=[0]"]), "loop_live")[0]  # doctest: +ELLIPSIS
        'AH_ISOLATE=bwrap scripts/remote/clifford/run_job.sh <gpu> logs/sort_mvp_loop_live_L0.log env ... --agent claude_cli --out runs/orchestrator/sort/mvp_loop_live_L0 --layouts 0 ...'
        >>> launch_commands(load_sort_benchmark_config(), "plan_live")
        []
    """
    c = cfg.conditions[condition]
    if c.status != "ready" or not c.launch:
        return []
    return [" ".join(c.launch.split()).format(gpu=gpu, layout=L, out_dir=f"{cfg.runs_root}/{c.out_prefix}_L{L}",
                                              run_timeout_s=int(cfg.run_timeout_s)) for L in cfg.layouts]  # fmt: skip


def condition_dirs(cfg: SortBenchmarkCfg, condition: str, root: str | Path = ".", pattern: str | None = None) -> list[Path]:
    """Run directories of a condition: ``pattern`` (a glob, relative to ``root`` or absolute) or the protocol's
    ``<runs_root>/<out_prefix>_L*``; only directories with a ``rows.jsonl``, sorted by name.

    Example:
        >>> import tempfile; t = Path(tempfile.mkdtemp())
        >>> for d in ("runs/orchestrator/sort/mvp_scripted_L1", "runs/orchestrator/sort/mvp_scripted_L0", "runs/x"):
        ...     (t / d).mkdir(parents=True); _ = (t / d / "rows.jsonl").write_text("")
        >>> [p.name for p in condition_dirs(load_sort_benchmark_config(), "scripted", t)]
        ['mvp_scripted_L0', 'mvp_scripted_L1']
        >>> [p.name for p in condition_dirs(load_sort_benchmark_config(), "scripted", "/elsewhere", f"{t}/runs/x*")]
        ['x']
    """
    pat = pattern or f"{cfg.runs_root}/{cfg.conditions[condition].out_prefix}_L*"
    hits = sorted(_glob.glob(str(Path(root) / pat)))
    return [Path(h) for h in hits if (Path(h) / "rows.jsonl").is_file()]


def dedup_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Keep the LAST row of every run id (input order = directory order, then file order) and count what was dropped.

    Returns ``(final rows in first-seen order, info)``; info: ``rows_read``, ``duplicates`` (rows superseded),
    ``timeout_rows`` (TIMEOUT rows read), ``timeouts_superseded`` (a later row replaced them), ``timeouts_final``,
    ``multi_dir_run_ids`` (run ids found in more than one directory).

    Example:
        >>> rows = [{"run_id": "a", "status": "TIMEOUT", "_dir": "L0"}, {"run_id": "b", "_dir": "L0"},
        ...         {"run_id": "a", "success": True, "_dir": "L0"}, {"run_id": "c", "status": "TIMEOUT", "_dir": "L0"}]
        >>> final, info = dedup_rows(rows)
        >>> [(r["run_id"], r.get("status")) for r in final]
        [('a', None), ('b', None), ('c', 'TIMEOUT')]
        >>> info
        {'rows_read': 4, 'duplicates': 1, 'timeout_rows': 2, 'timeouts_superseded': 1, 'timeouts_final': 1, 'multi_dir_run_ids': []}
    """
    last: dict[str, dict[str, Any]] = {}
    dirs: dict[str, set] = {}
    for r in rows:
        rid = str(r.get("run_id"))
        last[rid] = r
        dirs.setdefault(rid, set()).add(r.get("_dir"))
    final = list(last.values())  # a dict keeps the first-insertion position when a key is re-assigned
    n_to = sum(1 for r in rows if r.get("status") == "TIMEOUT")
    n_to_final = sum(1 for r in final if r.get("status") == "TIMEOUT")
    return final, {"rows_read": len(rows), "duplicates": len(rows) - len(final), "timeout_rows": n_to,
                   "timeouts_superseded": n_to - n_to_final, "timeouts_final": n_to_final,
                   "multi_dir_run_ids": sorted(k for k, v in dirs.items() if len(v) > 1)}  # fmt: skip


def _read_json(p: Path) -> Any:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def load_condition(dirs: list[Path], with_loops: bool = False) -> tuple[list[dict], dict[str, dict], dict[str, Any]]:
    """Read the rows of every directory (tagged ``_dir``, and ``_snap_covers``: whether the directory's
    ``config_snapshot.json`` covers the episode, see :func:`~agentic_humanoids.eval.sort_benchmark_checks.snapshot_covers`),
    each directory's ``config_snapshot.json`` and, with ``with_loops``, ``<dir>/<run_id>/loop.json`` per run id (the
    last directory that has one wins).

    Example:
        >>> import tempfile; d = Path(tempfile.mkdtemp()) / "agent_L0"; (d / "t_L0_s0").mkdir(parents=True)
        >>> _ = (d / "rows.jsonl").write_text('{"run_id": "t_L0_s0", "success": true}\\n')
        >>> _ = (d / "t_L0_s0" / "loop.json").write_text('{"usage": {"input_tokens": 5}}')
        >>> rows, loops, snaps = load_condition([d], with_loops=True)
        >>> rows[0]["_dir"], rows[0]["_snap_covers"], loops["t_L0_s0"]["usage"], snaps
        ('agent_L0', None, {'input_tokens': 5}, {'agent_L0': None})
    """
    rows: list[dict] = []
    loops: dict[str, dict] = {}
    snaps: dict[str, Any] = {}
    for d in dirs:
        snaps[d.name] = _read_json(d / "config_snapshot.json")
        for r in read_jsonl(d / "rows.jsonl"):
            rows.append({**r, "_dir": d.name, "_snap_covers": snapshot_covers(d, str(r.get("run_id")))})
            if with_loops:
                lj = _read_json(d / str(r.get("run_id")) / "loop.json")
                if isinstance(lj, dict):
                    loops[str(r.get("run_id"))] = lj
    return rows, loops, snaps


def num_stats(v: list[float], nd: int = 1) -> dict[str, float] | None:
    """n, mean, median, min, max and total of a list (None when empty).

    Example:
        >>> num_stats([1.0, 2.0, 6.0])
        {'n': 3, 'mean': 3.0, 'median': 2.0, 'min': 1.0, 'max': 6.0, 'total': 9.0}
    """
    if not v:
        return None
    a = np.asarray(v, float)
    return {"n": len(v), "mean": round(float(a.mean()), nd), "median": round(float(np.median(a)), nd),
            "min": round(float(a.min()), nd), "max": round(float(a.max()), nd), "total": round(float(a.sum()), nd)}  # fmt: skip


def recoveries(steps: list[dict[str, Any]]) -> dict[str, int]:
    """Recoveries in one episode's skill calls: a failed call is *recovered* when a later call of the same skill on the
    same object succeeds (e.g. ``place(bucket_red)`` out_of_reach -> ``shift_stance`` -> ``place(bucket_red)`` OK).

    Example:
        >>> s = [{"skill": "place", "object_id": "bucket_red", "success": False},
        ...      {"skill": "shift_stance", "object_id": "bucket_red", "success": True},
        ...      {"skill": "place", "object_id": "bucket_red", "success": True},
        ...      {"skill": "pick_side_table", "object_id": "cube_blue", "success": False}]
        >>> recoveries(s)
        {'failed_calls': 2, 'recovered': 1, 'unrecovered': 1}
    """
    failed = recovered = 0
    for i, s in enumerate(steps):
        if s.get("success"):
            continue
        failed += 1
        key = (s.get("skill"), s.get("object_id"))
        if any(t.get("success") and (t.get("skill"), t.get("object_id")) == key for t in steps[i + 1:]):
            recovered += 1
    return {"failed_calls": failed, "recovered": recovered, "unrecovered": failed - recovered}


def usage_summary(loops: list[dict[str, Any]]) -> dict[str, Any]:
    """Provider usage of agent episodes from their ``loop.json`` (``LoopResult``): tokens and the provider-reported
    cost per episode (``usage``) and per turn (``turn_usage``, recorded since M11). Never estimates a cost: when no
    episode recorded one, ``cost_recorded`` is 0 and the cost stats are None.

    Example:
        >>> lp = {"turns": 2, "usage": {"input_tokens": 300, "output_tokens": 20, "cost_usd": 0.03},
        ...       "turn_usage": [{"turn": 1, "latency_s": 4.0, "usage": {"input_tokens": 100, "output_tokens": 10, "cost_usd": 0.01}},
        ...                      {"turn": 2, "latency_s": 6.0, "usage": {"input_tokens": 200, "output_tokens": 10, "cost_usd": 0.02}}]}
        >>> u = usage_summary([lp, {"turns": 3, "usage": {"input_tokens": 50, "output_tokens": 5}}])
        >>> u["episodes"], u["cost_recorded"], u["turn_usage_recorded"], u["per_episode"]["cost_usd"]["mean"], u["per_turn"]["cost_usd"]["mean"]
        (2, 1, 1, 0.03, 0.015)
        >>> u["per_episode"]["input_tokens"]["total"], u["per_turn"]["latency_s"]["median"]
        (350.0, 5.0)
    """
    ep_in, ep_out, ep_cost, ep_turns = [], [], [], []
    t_in, t_out, t_cost, t_lat = [], [], [], []
    n_turn_rec = 0
    for lp in loops:
        u = lp.get("usage") or {}
        ep_in.append(u.get("input_tokens", 0))
        ep_out.append(u.get("output_tokens", 0))
        ep_turns.append(lp.get("turns", 0))
        if u.get("cost_usd") is not None:
            ep_cost.append(u["cost_usd"])
        tu = lp.get("turn_usage")
        if tu:
            n_turn_rec += 1
        for t in tu or []:
            v = t.get("usage") or {}
            t_in.append(v.get("input_tokens", 0))
            t_out.append(v.get("output_tokens", 0))
            t_lat.append(t.get("latency_s", 0.0))
            if v.get("cost_usd") is not None:
                t_cost.append(v["cost_usd"])
    return {"episodes": len(loops), "cost_recorded": len(ep_cost), "turn_usage_recorded": n_turn_rec,
            "per_episode": {"input_tokens": num_stats(ep_in, 0), "output_tokens": num_stats(ep_out, 0),
                            "cost_usd": num_stats(ep_cost, 4), "turns": num_stats(ep_turns, 1)},
            "per_turn": {"input_tokens": num_stats(t_in, 0), "output_tokens": num_stats(t_out, 0),
                         "cost_usd": num_stats(t_cost, 5), "latency_s": num_stats(t_lat, 1)}}  # fmt: skip


def _hist(items: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))


def _rate(k: int, n: int) -> dict[str, Any]:
    return {"succeeded": k, "n": n, "rate": None if n == 0 else round(k / n, 3), "wilson95": [round(x, 3) for x in wilson_ci(k, n)]}


def _failure_label(r: dict[str, Any]) -> str:
    if r.get("status") == "TIMEOUT":
        return "timeout"
    return r.get("failure") or "unknown"


def condition_summary(cfg: SortBenchmarkCfg, condition: str, rows: list[dict[str, Any]],
                      loops: dict[str, dict] | None = None, snaps: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
    """Metrics of one condition from its raw rows (all directories, any order of resumes; see the module docstring).

    Example:
        >>> cfg = load_sort_benchmark_config(["layouts=[0]", "seeds=[0,1,2]"])
        >>> st = [{"skill": "pick_side_table", "object_id": "cube_red", "success": False, "status": "TASK_FAILED",
        ...        "error": "TRACKING_FAULT", "failure_mode": "drift"}]
        >>> rows = [{"run_id": "t200_sort_L0_s0", "layout": 0, "success": True, "n_correct": 3, "wall_s": 300.0, "steps": []},
        ...         {"run_id": "t200_sort_L0_s1", "layout": 0, "success": False, "n_correct": 1, "wall_s": 200.0,
        ...          "failure": "pick_side_table:drift", "steps": st}]
        >>> s = condition_summary(cfg, "scripted", rows)
        >>> s["full_sort"], s["full_sort_missing_as_failure"]["n"], s["mean_cubes_correct"], s["cubes_correct_hist"]
        ({'succeeded': 1, 'n': 2, 'rate': 0.5, 'wilson95': [0.095, 0.905]}, 3, 2.0, {'0': 0, '1': 1, '2': 0, '3': 1, 'unscored': 0})
        >>> s["failures"]["episode"], s["failures"]["stage"], s["failures"]["error_codes"], s["missing"]
        ({'pick_side_table:drift': 1}, {'pick_side_table': 1}, {'TRACKING_FAULT': 1}, ['t200_sort_L0_s2'])

    Deviating episodes (snapshot of their directory, or the row itself) are not in the headline metrics; they are
    listed with their deviations, and their cells count as failures in ``full_sort_missing_as_failure``:
        >>> rows[1] |= {"_dir": "L0_novideo", "video": None}
        >>> s = condition_summary(cfg, "scripted", rows, snaps={"L0_novideo": {"task": "t200_sort", "no_video": True}})
        >>> s["full_sort"]["n"], s["full_sort_missing_as_failure"]["n"], [(d["run_id"], d["deviations"]) for d in s["deviating"]]
        (1, 3, [('t200_sort_L0_s1', ['video off (--no-video)', 'no video in the row (--no-video, --fake or no camera)'])])
    """
    c = cfg.conditions[condition]
    final, dedup = dedup_rows(rows)
    expected = expected_run_ids(cfg)
    exp_set = set(expected)
    in_exp = [r for r in final if r.get("run_id") in exp_set]
    snap_dev = {str(d): snapshot_deviations(cfg, condition, s) for d, s in (snaps or {}).items()}
    devs = {str(r.get("run_id")): [*snap_dev.get(str(r.get("_dir")), []), *row_deviations(cfg, condition, r)] for r in in_exp}
    inp = [r for r in in_exp if not devs[str(r.get("run_id"))]]  # the headline: protocol-conforming episodes only
    dev_rows = [r for r in in_exp if devs[str(r.get("run_id"))]]
    cov: dict[str, dict[str, list[str]]] = {}  # directories whose snapshot may not cover all their episodes
    for r in in_exp:
        if r.get("_snap_covers", True) is True or (snaps or {}).get(str(r.get("_dir"))) is None:
            continue  # covered, not read from disk, or no snapshot at all (already a deviation of the whole directory)
        key = "earlier_launch" if r["_snap_covers"] is False else "undated"
        cov.setdefault(str(r.get("_dir")), {"earlier_launch": [], "undated": []})[key].append(str(r.get("run_id")))
    uncovered = {rid for v in cov.values() for ids in v.values() for rid in ids}
    seen = {r.get("run_id") for r in in_exp}
    n, n_exp = len(inp), len(expected)
    k = sum(1 for r in inp if r.get("success"))
    scored = [r for r in inp if r.get("status") != "TIMEOUT" and r.get("n_correct") is not None]
    nc = [int(r["n_correct"]) for r in scored]
    hist = {str(i): nc.count(i) for i in range(cfg.n_objects + 1)} | {"unscored": n - len(scored)}
    per_layout: dict[str, dict] = {}
    for L in cfg.layouts:
        rl = [r for r in inp if str(r.get("run_id", "")).startswith(f"{cfg.task}_L{L}_s")]
        per_layout[str(L)] = {"succeeded": sum(1 for r in rl if r.get("success")), "n": len(rl), "expected": len(cfg.seeds)}
    per_skill: dict[str, dict] = {}
    for r in inp:
        for sk, d in (r.get("skills") or {}).items():
            a = per_skill.setdefault(sk, {"n": 0, "succeeded": 0})
            a["n"] += int(d.get("n", 0))
            a["succeeded"] += int(d.get("succeeded", 0))
    per_skill = {sk: _rate(a["succeeded"], a["n"]) for sk, a in sorted(per_skill.items())}
    failed = [r for r in inp if not r.get("success")]
    labels = [_failure_label(r) for r in failed]
    bad_steps = [s for r in inp for s in (r.get("steps") or []) if not s.get("success")]
    codes = [s.get("error") or f"status:{s.get('status')}" for s in bad_steps] + ["TIMEOUT" for r in inp if r.get("status") == "TIMEOUT"]
    out: dict[str, Any] = {
        "condition": condition, "label": c.label, "kind": c.kind, "status": c.status, "blocked_by": c.blocked_by,
        "agent": c.agent, "dirs": sorted({str(r.get("_dir")) for r in rows}), "n_expected": n_exp, "n_episodes": n,
        "missing": [rid for rid in expected if rid not in seen],
        "outside_protocol": sorted(str(r.get("run_id")) for r in final if r.get("run_id") not in exp_set),
        "dedup": dedup, "full_sort": _rate(k, n), "full_sort_missing_as_failure": _rate(k, n_exp),
        "mean_cubes_correct": None if not nc else round(float(np.mean(nc)), 3), "cubes_correct_hist": hist,
        "per_layout": per_layout, "per_skill": per_skill,
        "failures": {"episode": _hist(labels), "stage": _hist([x.split(":", 1)[0] for x in labels]),
                     "error_codes": _hist(codes),
                     "step_failure_modes": _hist([f"{s.get('skill')}:{s.get('failure_mode') or s.get('error_reason') or s.get('status')}"
                                                  for s in bad_steps])},
        "fell": sum(1 for r in inp if r.get("fell")),
        "wall_s": num_stats([float(r["wall_s"]) for r in inp if r.get("wall_s") is not None]),
        "deviations": {d: dv for d, dv in snap_dev.items() if dv},
        "deviating": [{"run_id": str(r.get("run_id")), "dir": r.get("_dir"), "status": r.get("status"),
                       "success": bool(r.get("success")), "n_correct": r.get("n_correct"),
                       "deviations": devs[str(r.get("run_id"))]} for r in dev_rows],
        "deviating_summary": {"n": len(dev_rows), "full_sort": _rate(sum(1 for r in dev_rows if r.get("success")), len(dev_rows)),
                              "reasons": _hist([x for r in dev_rows for x in devs[str(r.get("run_id"))]])},
        "snapshot_coverage": cov,
        "headline_snapshot_uncovered": sum(1 for r in inp if str(r.get("run_id")) in uncovered),
        "models": {}, "models_not_recorded": [],
    }  # fmt: skip
    if c.kind != "scripted":
        for r in inp:
            if r.get("status") == "TIMEOUT":
                continue
            em = episode_models(r, (loops or {}).get(str(r.get("run_id"))))
            if not em:
                out["models_not_recorded"].append(str(r.get("run_id")))
            for m, t in em.items():
                a = out["models"].setdefault(m, {"episodes": 0, "turns": None})
                a["episodes"] += 1
                if t is not None:
                    a["turns"] = (a["turns"] or 0) + t
        ag = [r.get("agent") or {} for r in inp if r.get("status") != "TIMEOUT"]
        calls = [t for a in ag for t in (a.get("tool_calls") or [])]
        rec = [recoveries(r.get("steps") or []) for r in inp if r.get("status") != "TIMEOUT"]
        lp = [loops[r["run_id"]] for r in inp if loops and r.get("run_id") in loops]
        out["agent_metrics"] = {
            "tool_calls_per_episode": num_stats([a.get("n_tool_calls", 0) for a in ag]),
            "failed_calls_per_episode": num_stats([a.get("n_failures", 0) for a in ag]),
            "tool_call_names": _hist([str(t.get("name")) for t in calls]),
            "failed_call_error_codes": _hist([str(t.get("error_code")) for t in calls if not t.get("ok")]),
            "failed_skill_calls": sum(x["failed_calls"] for x in rec), "recovered": sum(x["recovered"] for x in rec),
            "episodes_with_recovery": sum(1 for x in rec if x["recovered"]),
            "successful_episodes_with_recovery": sum(1 for r, x in zip([r for r in inp if r.get("status") != "TIMEOUT"], rec)
                                                     if x["recovered"] and r.get("success")),
            "loop_status": _hist([f"{a.get('loop_status')}/{a.get('stop_reason')}" for a in ag]),
            "loop_json_missing": sorted(str(r.get("run_id")) for r in inp if r.get("status") != "TIMEOUT" and r.get("run_id") not in (loops or {})),
            "usage": usage_summary(lp),
        }  # fmt: skip
    return out


def benchmark(cfg: SortBenchmarkCfg, root: str | Path = ".", patterns: dict[str, str] | None = None) -> dict[str, Any]:
    """Summary of every condition of the protocol (blocked and not-yet-run conditions included and stated).

    ``patterns`` maps a condition to a run-directory glob (relative to ``root``) instead of the protocol's
    ``<runs_root>/<out_prefix>_L*`` (e.g. runs started before the protocol was frozen: their deviations are listed).

    Example:
        >>> import tempfile; t = Path(tempfile.mkdtemp())
        >>> d = t / "runs/orchestrator/sort/mvp_scripted_L0"; d.mkdir(parents=True)
        >>> _ = (d / "rows.jsonl").write_text('{"run_id": "t200_sort_L0_s0", "success": true, "n_correct": 3}\\n')
        >>> cfg = load_sort_benchmark_config(["layouts=[0]", "seeds=[0]"])
        >>> s = benchmark(cfg, t)["conditions"]["scripted"]     # no config_snapshot.json: the episode cannot be checked
        >>> s["n_episodes"], s["deviating"][0]["deviations"]
        (0, ['no config_snapshot.json'])
        >>> _ = (d / "config_snapshot.json").write_text('{"task": "t200_sort", "no_video": false, "agent": null}')
        >>> b = benchmark(cfg, t)
        >>> {k: (v["state"], v["n_episodes"]) for k, v in b["conditions"].items()}
        {'scripted': ('measured', 1), 'plan_replay': ('blocked', 0), 'plan_live': ('blocked', 0), 'loop_live': ('not run', 0)}
        >>> b["conditions"]["scripted"]["snapshot_coverage"]     # no <run_id>/ directory to date the episode by
        {'mvp_scripted_L0': {'earlier_launch': [], 'undated': ['t200_sort_L0_s0']}}
    """
    patterns = patterns or {}
    out: dict[str, Any] = {"protocol": cfg.model_dump(mode="json"), "expected_run_ids": expected_run_ids(cfg), "conditions": {}}
    for name, c in cfg.conditions.items():
        dirs = condition_dirs(cfg, name, root, patterns.get(name))
        rows, loops, snaps = load_condition(dirs, with_loops=c.kind != "scripted")
        s = condition_summary(cfg, name, rows, loops, snaps)
        s["patterns"] = patterns.get(name) or f"{cfg.runs_root}/{c.out_prefix}_L*"
        s["state"] = "measured" if rows else ("blocked" if c.status == "blocked" else "not run")
        out["conditions"][name] = s
    return out
