"""Markdown of the Sort MVP benchmark summary (:func:`agentic_humanoids.eval.sort_benchmark.benchmark`).

One headline table (one row per condition, blocked and not-run conditions included) over the **protocol-conforming**
episodes only, then a table of the deviating episodes (excluded from the headline, with their deviations), then one
section per condition: its run directories, protocol deviations, snapshot coverage, missing cells, dedup counts, success
per layout, per-skill success, the failure taxonomy and, for agent conditions, the model, tool calls, recoveries, loop
outcomes and provider usage (tokens and the provider-reported cost per turn and per episode). Every number comes from the
summary; nothing is estimated, and an absent measurement is written as ``-`` or "not recorded". Token and cost cells say
over how many episodes they are averaged: ``mean (n/N)``, N = the episodes in the headline.

Example:
    >>> from agentic_humanoids.eval.sort_benchmark import condition_summary, load_sort_benchmark_config
    >>> cfg = load_sort_benchmark_config(["layouts=[0]", "seeds=[0]"])
    >>> s = condition_summary(cfg, "scripted", [{"run_id": "t200_sort_L0_s0", "success": True, "n_correct": 3, "wall_s": 412.3}])
    >>> s["state"] = "measured"
    >>> print(headline_row(s))
    | scripted (no LLM) | measured | conforms | 1/1 | 1/1 = 1.000 [0.207, 1.000] | 1/1 | 3.00 | 0 | 0 | 412 | - | - | - | - | - |
"""

from __future__ import annotations

from typing import Any

__all__ = ["headline_row", "protocol_check", "deviating_row", "condition_section", "benchmark_markdown", "HEADER",
           "DEVIATING_HEADER"]  # fmt: skip

HEADER = ("| condition | state | protocol check | episodes in headline (conforming/expected) | full sort, Wilson 95 % "
          "| missing or deviating counted as failure | mean cubes correct | timeouts | fell | wall s, median "
          "| tool calls / episode, mean | failed calls / episode, mean | recovered / failed skill calls "
          "| tokens in / out per episode, mean (n/N episodes) | cost USD / episode, mean (n/N episodes) |\n|" + "---|" * 15)  # fmt: skip
DEVIATING_HEADER = ("| condition | deviating episodes (not in the headline) | full sort among them | deviations (episodes) |"
                    "\n|---|---|---|---|")  # fmt: skip


def _rate(d: dict[str, Any]) -> str:
    if not d["n"]:
        return "-"
    lo, hi = d["wilson95"]
    return f"{d['succeeded']}/{d['n']} = {d['rate']:.3f} [{lo:.3f}, {hi:.3f}]"


def _m(st: dict[str, Any] | None, key: str = "mean", fmt: str = "{:.1f}") -> str:
    return "-" if not st else fmt.format(st[key])


def protocol_check(s: dict[str, Any]) -> str:
    """The headline's protocol-check cell: ``conforms``, or how many deviating episodes were excluded and how many
    headline episodes the latest ``config_snapshot.json`` may not cover (``sort_run.py`` rewrites it on every launch).

    Example:
        >>> protocol_check({"n_episodes": 4, "deviating_summary": {"n": 2}, "headline_snapshot_uncovered": 3})
        '2 deviating excluded; snapshot may not cover 3 of 4'
        >>> protocol_check({"n_episodes": 0, "deviating_summary": {"n": 0}, "headline_snapshot_uncovered": 0})
        'conforms'
    """
    parts = []
    if s["deviating_summary"]["n"]:
        parts.append(f"{s['deviating_summary']['n']} deviating excluded")
    if s["headline_snapshot_uncovered"]:
        parts.append(f"snapshot may not cover {s['headline_snapshot_uncovered']} of {s['n_episodes']}")
    return "; ".join(parts) or "conforms"


def headline_row(s: dict[str, Any]) -> str:
    """One headline-table row of a condition summary (protocol-conforming episodes only; see the module docstring).

    Example (2 episodes in the headline, 1 of them with a loop.json that recorded tokens and cost):
        >>> from agentic_humanoids.eval.sort_benchmark import condition_summary, load_sort_benchmark_config
        >>> cfg = load_sort_benchmark_config(["layouts=[0]", "seeds=[0, 1]"])
        >>> ag = {"provider": "claude_cli", "n_tool_calls": 8, "n_failures": 0}
        >>> rows = [{"run_id": f"t200_sort_L0_s{i}", "success": True, "n_correct": 3, "agent": ag} for i in (0, 1)]
        >>> lp = {"turns": 8, "usage": {"input_tokens": 9000, "output_tokens": 400, "cost_usd": 0.05}}
        >>> s = condition_summary(cfg, "loop_live", rows, loops={"t200_sort_L0_s0": lp}); s["state"] = "measured"
        >>> headline_row(s).split(" | ")[-2:]
        ['9000 / 400 (1/2)', '0.0500 (1/2) |']
    """
    a = (s.get("agent_metrics") or {}) if s["n_episodes"] else {}  # no episode: every agent cell is "-"
    us = a.get("usage") or {}
    u = us.get("per_episode") or {}
    of = f"/{s['n_episodes']}"  # N: the episodes in the headline; n: those that recorded the quantity
    tok = "-" if not u.get("input_tokens") else f"{u['input_tokens']['mean']:.0f} / {u['output_tokens']['mean']:.0f} ({us['episodes']}{of})"
    cost = "-" if not a else (f"not recorded (0{of})" if not u.get("cost_usd") else f"{u['cost_usd']['mean']:.4f} ({us['cost_recorded']}{of})")
    rec = "-" if not a else f"{a['recovered']}/{a['failed_skill_calls']}"
    state = s["state"] if s["state"] != "blocked" else f"blocked: {s['blocked_by']}"
    fs = s["full_sort_missing_as_failure"]
    return (f"| {s['label']} | {state} | {protocol_check(s)} | {s['n_episodes']}/{s['n_expected']} | {_rate(s['full_sort'])} "
            f"| {fs['succeeded']}/{fs['n']} | {'-' if s['mean_cubes_correct'] is None else format(s['mean_cubes_correct'], '.2f')} "
            f"| {s['dedup']['timeouts_final']} | {s['fell']} | {_m(s['wall_s'], 'median', '{:.0f}')} "
            f"| {_m(a.get('tool_calls_per_episode'))} | {_m(a.get('failed_calls_per_episode'))} | {rec} | {tok} | {cost} |")  # fmt: skip


def deviating_row(s: dict[str, Any]) -> str:
    """One row of the deviating-episodes table (episodes excluded from the headline), or "" when there are none.

    Example:
        >>> d = {"n": 2, "full_sort": {"succeeded": 1, "n": 2, "rate": 0.5, "wilson95": [0.095, 0.905]},
        ...      "reasons": {"video off (--no-video)": 2}}
        >>> deviating_row({"label": "scripted (no LLM)", "deviating_summary": d})
        '| scripted (no LLM) | 2 | 1/2 = 0.500 [0.095, 0.905] | video off (--no-video) (2) |'
    """
    d = s["deviating_summary"]
    if not d["n"]:
        return ""
    return f"| {s['label']} | {d['n']} | {_rate(d['full_sort'])} | " + "; ".join(f"{k} ({v})" for k, v in d["reasons"].items()) + " |"


def _hist_line(h: dict[str, int]) -> str:
    return ", ".join(f"`{k}` {v}" for k, v in h.items()) or "none"


def _deviating_episode(d: dict[str, Any]) -> str:
    outcome = "TIMEOUT" if d["status"] == "TIMEOUT" else ("full sort" if d["success"] else "not sorted")
    if d["n_correct"] is not None:
        outcome += f", {d['n_correct']} correct"
    return f"`{d['run_id']}` (`{d['dir']}`, {outcome}): {', '.join(d['deviations'])}"


def condition_section(s: dict[str, Any]) -> str:
    """The per-condition section (markdown) of one condition summary.

    Example:
        >>> from agentic_humanoids.eval.sort_benchmark import condition_summary, load_sort_benchmark_config
        >>> s = condition_summary(load_sort_benchmark_config(["layouts=[0]", "seeds=[0, 1]"]), "loop_live", [])
        >>> s["state"] = "not run"; s["patterns"] = "runs/orchestrator/sort/mvp_loop_live_L*"
        >>> print(condition_section(s).splitlines()[2])
        Not run: no run directory matches `runs/orchestrator/sort/mvp_loop_live_L*`. Missing cells: 2 of 2.
    """
    L = [f"### {s['label']} (`{s['condition']}`)", ""]
    if s["state"] != "measured":
        why = f"blocked: {s['blocked_by']}" if s["state"] == "blocked" else "Not run"
        L.append(f"{why}: no run directory matches `{s['patterns']}`. Missing cells: {len(s['missing'])} of {s['n_expected']}.")
        return "\n".join(L) + "\n"
    d = s["dedup"]
    L += [f"* Run directories (`{s['patterns']}`): {', '.join(f'`{x}`' for x in s['dirs'])}.",
          f"* Rows read {d['rows_read']}, superseded duplicates {d['duplicates']}; TIMEOUT rows {d['timeout_rows']} "
          f"({d['timeouts_superseded']} superseded by a resumed run, {d['timeouts_final']} final = failed episodes)."
          + (f" Run ids in more than one directory: {', '.join(d['multi_dir_run_ids'])}." if d["multi_dir_run_ids"] else ""),
          f"* Missing cells ({len(s['missing'])} of {s['n_expected']}): {', '.join(s['missing']) or 'none'}."]  # fmt: skip
    if s["outside_protocol"]:
        L.append(f"* Rows outside the protocol (not counted): {', '.join(s['outside_protocol'])}.")
    if s["deviations"]:
        L.append("* **Protocol deviations (config_snapshot.json, applied to every episode of the directory):** "
                 + "; ".join(f"`{k}`: {', '.join(v)}" for k, v in s["deviations"].items()) + ".")
    if s["deviating"]:
        L.append(f"* **Deviating episodes, not in the headline ({len(s['deviating'])}):** "
                 + "; ".join(_deviating_episode(d) for d in s["deviating"]) + ".")
    for k, v in s["snapshot_coverage"].items():
        why = [f"run before the snapshot was last written (an earlier launch): {', '.join(v['earlier_launch'])}" if v["earlier_launch"] else "",
               f"no run directory to date them by: {', '.join(v['undated'])}" if v["undated"] else ""]  # fmt: skip
        L.append(f"* **Snapshot may not cover all episodes** of `{k}` (sort_run.py rewrites config_snapshot.json on every "
                 f"launch, `--resume` included): {'; '.join(x for x in why if x)}.")
    if s["models"] or s["models_not_recorded"]:
        ms = [f"`{m}` {v['episodes']} episodes, " + ("configured model from the row (no per-turn record)" if v["turns"] is None
              else f"{v['turns']} turns") for m, v in s["models"].items()]  # fmt: skip
        if s["models_not_recorded"]:
            ms.append(f"not recorded: {', '.join(s['models_not_recorded'])}")
        L.append("* Model (as the provider reported it per turn, loop.json `turn_usage`): " + "; ".join(ms) + ".")
    L += ["", "| layout | " + " | ".join(s["per_layout"]) + " |", "|---|" + "---|" * len(s["per_layout"]),
          "| full sort | " + " | ".join(f"{v['succeeded']}/{v['n']}" + ("" if v["n"] == v["expected"] else f" (of {v['expected']})")
                                     for v in s["per_layout"].values()) + " |", ""]  # fmt: skip
    if s["per_skill"]:
        L += ["| skill | calls | succeeded, Wilson 95 % |", "|---|---|---|"]
        L += [f"| `{k}` | {v['n']} | {_rate(v)} |" for k, v in s["per_skill"].items()]
        L.append("")
    f = s["failures"]
    h = s["cubes_correct_hist"]
    L += [f"* Cubes correct per episode: {', '.join(f'{k}: {v}' for k, v in h.items())}.",
          f"* Episode failures: {_hist_line(f['episode'])}. By stage: {_hist_line(f['stage'])}.",
          f"* ErrorCodes of failed skill calls (and TIMEOUT rows): {_hist_line(f['error_codes'])}.",
          f"* Failure modes of failed skill calls: {_hist_line(f['step_failure_modes'])}.",
          "* Wall time per episode, s: " + ("-" if not s["wall_s"] else
          f"median {s['wall_s']['median']:.0f}, mean {s['wall_s']['mean']:.0f}, min {s['wall_s']['min']:.0f}, "
          f"max {s['wall_s']['max']:.0f}, total {s['wall_s']['total']:.0f}") + "."]  # fmt: skip
    a = s.get("agent_metrics")
    if a:
        u = a["usage"]
        pe, pt = u["per_episode"], u["per_turn"]
        L += [f"* Tool calls per episode: {_m(a['tool_calls_per_episode'])} mean, {_m(a['tool_calls_per_episode'], 'max', '{:.0f}')} max; "
              f"failed calls {_m(a['failed_calls_per_episode'])} mean. Calls by tool: {_hist_line(a['tool_call_names'])}.",
              f"* ErrorCodes of failed tool calls: {_hist_line(a['failed_call_error_codes'])}.",
              f"* Recoveries (a failed skill call later succeeded on the same object): {a['recovered']} of "
              f"{a['failed_skill_calls']} failed skill calls, in {a['episodes_with_recovery']} episodes "
              f"({a['successful_episodes_with_recovery']} of them full sorts).",
              f"* Loop outcome (status/stop reason): {_hist_line(a['loop_status'])}."
              + (f" Episodes without loop.json: {', '.join(a['loop_json_missing'])}." if a["loop_json_missing"] else ""),
              f"* Provider usage ({u['episodes']} of {s['n_episodes']} headline episodes have a loop.json): tokens in / out per episode "
              f"{_m(pe['input_tokens'], 'mean', '{:.0f}')} / {_m(pe['output_tokens'], 'mean', '{:.0f}')}, turns per episode "
              f"{_m(pe['turns'])}; per turn {_m(pt['input_tokens'], 'mean', '{:.0f}')} / {_m(pt['output_tokens'], 'mean', '{:.0f}')} "
              f"tokens, latency {_m(pt['latency_s'], 'median')} s median ({u['turn_usage_recorded']} episodes record per-turn usage).",
              "* Cost (provider-reported, USD): " + ("not recorded" if not pe["cost_usd"] else
              f"per episode mean {pe['cost_usd']['mean']:.4f}, max {pe['cost_usd']['max']:.4f}, total {pe['cost_usd']['total']:.4f} "
              f"({u['cost_recorded']} of {s['n_episodes']} headline episodes recorded a cost); per turn mean "
              f"{_m(pt['cost_usd'], 'mean', '{:.5f}')}") + "."]  # fmt: skip
    return "\n".join(L) + "\n"


def benchmark_markdown(b: dict[str, Any]) -> str:
    """The whole report: protocol line, headline table (protocol-conforming episodes only), the deviating episodes
    excluded from it (a table, or a line saying there are none), then every condition's section.

    Example:
        >>> import tempfile
        >>> from agentic_humanoids.eval.sort_benchmark import benchmark, load_sort_benchmark_config
        >>> md = benchmark_markdown(benchmark(load_sort_benchmark_config(["layouts=[0]"]), tempfile.mkdtemp()))
        >>> md.splitlines()[0], md.count("| blocked: G1"), "Deviating episodes (excluded from the headline): none." in md
        ('# Sort MVP benchmark (`sort_mvp`)', 2, True)
    """
    p = b["protocol"]
    n = len(p["layouts"]) * len(p["seeds"])
    L = [f"# Sort MVP benchmark (`{p['name']}`)", "",
         f"Pre-registered protocol `configs/experiments/sort_mvp.yaml`: task `{p['task']}`, layouts {p['layouts']} x seeds "
         f"{p['seeds']} = {n} episodes per condition, {p['n_objects']} cubes each. Perception: `{p['perception']}` (simulator "
         f"ground truth, privileged). Grasp: {p['grasp_mode']} abstraction (fixed-finger hand). Video: {'on' if p['video'] else 'off'}. "
         f"Stall guard {p['run_timeout_s']:.0f} s (a final TIMEOUT row is a failed, unscored episode). Full sort = every cube "
         "in the bucket of its colour after the final settle (SortDetector). Measured from the run rows; nothing is estimated. "
         "The headline counts protocol-conforming episodes only; an episode whose run directory's config_snapshot.json or "
         "own row deviates from the protocol is excluded and listed below with its deviations.",
         "", HEADER] + [headline_row(s) for s in b["conditions"].values()] + [""]  # fmt: skip
    dev = [r for r in (deviating_row(s) for s in b["conditions"].values()) if r]
    L += ["### Deviating episodes (excluded from the headline)", "", DEVIATING_HEADER, *dev, ""] if dev else [
        "Deviating episodes (excluded from the headline): none.", ""]  # fmt: skip
    L += [condition_section(s) for s in b["conditions"].values()]
    return "\n".join(L)
