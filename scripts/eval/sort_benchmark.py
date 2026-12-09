#!/usr/bin/env python3
"""Sort MVP benchmark (plan M11): merge the per-layout sort runs of every condition and write the pre-registered table.

Protocol: ``configs/experiments/sort_mvp.yaml`` (6 layouts x 3 seeds per condition; scripted, plan + replay, plan + live,
loop + live; ``gt`` perception disclosed). Logic: :mod:`agentic_humanoids.eval.sort_benchmark` (merge, dedup by run id,
Wilson CIs, failure taxonomy, agent tool calls / recoveries / per-turn cost) and
:mod:`agentic_humanoids.eval.sort_benchmark_report` (markdown). CPU only, read-only on the runs.

Writes ``<out>/<name>_benchmark.json`` and ``<out>/<name>_benchmark.md``; ``<out>`` defaults to the directory that holds
the run directories (the protocol's ``runs_root``, or the common parent of the ``--glob`` matches). A ``--glob`` pattern
is relative to ``--root`` or absolute.

``--print-commands`` prints a shell script: one launch command per layout of each ready condition, blocked conditions as
``#`` comment lines. Every command gets the same ``--gpu`` value: each is one Isaac process that needs its own idle GPU
(``run_job.sh`` refuses a busy one), so substitute a different GPU per line (the default ``<gpu>`` placeholder makes the
script fail until you do).

Run (from the repository root):
    .envs/sonic/bin/python scripts/eval/sort_benchmark.py --print-commands            # the pre-registered launch commands
    .envs/sonic/bin/python scripts/eval/sort_benchmark.py                             # protocol dirs runs/orchestrator/sort/mvp_<condition>_L*
    .envs/sonic/bin/python scripts/eval/sort_benchmark.py --glob 'scripted=runs/orchestrator/sort/base_v2_L*' \
        --glob 'loop_live=runs/orchestrator/sort/agent_v1_L*'                         # runs started before the protocol froze
Example output (last lines):
    wrote runs/orchestrator/sort/sort_mvp_benchmark.json and runs/orchestrator/sort/sort_mvp_benchmark.md
    | scripted (no LLM) | measured | conforms | 18/18 | ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agentic_humanoids.eval.sort_benchmark import (  # noqa: E402
    benchmark,
    condition_dirs,
    launch_commands,
    load_sort_benchmark_config,
)
from agentic_humanoids.eval.sort_benchmark_report import HEADER, benchmark_markdown, headline_row  # noqa: E402


def parse_globs(items: list[str], conditions: list[str]) -> dict[str, str]:
    """``cond=pattern`` arguments -> dict (unknown condition -> SystemExit).

    Example:
        >>> parse_globs(["scripted=runs/x/base_v2_L*"], ["scripted", "loop_live"])
        {'scripted': 'runs/x/base_v2_L*'}
    """
    out = {}
    for it in items:
        k, sep, v = it.partition("=")
        if not sep or k not in conditions:
            raise SystemExit(f"--glob expects <condition>=<pattern> with a condition in {conditions}; got {it!r}")
        out[k] = v
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (see the module docstring).

    Example:
        >>> main(["--print-commands", "plan_live"])
        # plan_live: blocked (G1 (agent semantics merge): plan mode cannot express the sort yet)
        0
        >>> main(["--print-commands", "nope"])
        Traceback (most recent call last):
        ...
        SystemExit: --print-commands: unknown condition(s) ['nope']; conditions: ['scripted', 'plan_replay', 'plan_live', 'loop_live']
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=os.environ.get("AH_ROOT", str(REPO)), help="repository root the run paths are relative to")
    ap.add_argument("--set", nargs="*", default=[], help="protocol overrides a.b=v (an amendment: say so in docs/results.md)")
    ap.add_argument("--glob", action="append", default=[], help="<condition>=<run-dir glob> instead of the protocol's dirs")
    ap.add_argument("--out", default=None, help="output directory (default: next to the run directories)")
    ap.add_argument("--print-commands", nargs="*", default=None, metavar="CONDITION", help="print the launch commands and exit")
    ap.add_argument("--gpu", default="<gpu>", help="GPU index substituted into every printed command (one idle GPU per command)")
    a = ap.parse_args(argv)
    cfg = load_sort_benchmark_config(a.set)
    if a.print_commands is not None:
        unknown = [n for n in a.print_commands if n not in cfg.conditions]
        if unknown:
            raise SystemExit(f"--print-commands: unknown condition(s) {unknown}; conditions: {list(cfg.conditions)}")
        for name in a.print_commands or list(cfg.conditions):
            c = cfg.conditions[name]
            if c.status != "ready":
                print(f"# {name}: blocked ({c.blocked_by})")
            for cmd in launch_commands(cfg, name, a.gpu):
                print(cmd)
        return 0
    root = Path(a.root)
    patterns = parse_globs(a.glob, list(cfg.conditions))
    b = benchmark(cfg, root, patterns)
    hits = [h for name, pat in patterns.items() for h in condition_dirs(cfg, name, root, pat)]  # absolute patterns too
    if a.out:
        out = Path(a.out) if Path(a.out).is_absolute() else root / a.out
    elif hits:  # next to the --glob run directories
        out = Path(os.path.commonpath([str(h.parent) for h in hits]))
    else:
        out = root / cfg.runs_root
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{cfg.name}_benchmark"
    stem.with_suffix(".json").write_text(json.dumps(b, indent=1, default=str))
    stem.with_suffix(".md").write_text(benchmark_markdown(b))
    print(f"wrote {stem.with_suffix('.json')} and {stem.with_suffix('.md')}")
    print(HEADER)
    for s in b["conditions"].values():
        print(headline_row(s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
