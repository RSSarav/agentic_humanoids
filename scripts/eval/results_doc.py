#!/usr/bin/env python
"""Results write-up: snapshot the analysis outputs into the tracked data root, render the generated doc sections from
their templates, and check that every number traces to the snapshot (``configs/eval/results_doc.yaml``).

Usage (sonic env, CPU only; run the experiments' analyses, ``failure_report.py`` and ``timing_report.py`` first):
    .envs/sonic/bin/python scripts/eval/results_doc.py snapshot   # runs/<exp>/_analysis/... -> docs/results_data/ + MANIFEST.json
    .envs/sonic/bin/python scripts/eval/results_doc.py render     # docs/results_data/*.md.in -> generated sections of docs/results.md
    .envs/sonic/bin/python scripts/eval/results_doc.py check      # exit 1 unless every number traces (= scripts/dev/trace_numbers.py)

Sample output (``render`` then ``check``):
    benchmark: 327 placeholders (0 literal), 0 unresolved -> docs/results.md
    benchmark: 327 placeholders (0 literal), 0 unresolved, 0 hand-typed table numbers, up to date; data: 0 changed, 0 missing -> OK
"""

from __future__ import annotations

import argparse
import sys

from agentic_humanoids.common.runs import repo_root
from agentic_humanoids.eval.results_doc import (PLACEHOLDER, check, load_results_doc_config, render, snapshot, splice)


def cmd_snapshot(args: argparse.Namespace) -> int:
    cfg, root = load_results_doc_config(overrides=args.set), repo_root()
    m = snapshot(cfg, root)
    print(f"{len(m['files'])} files -> {cfg.data_root}/ ({len(m['absent'])} configured files absent: "
          f"{', '.join(m['absent']) or '-'})")  # fmt: skip
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    cfg, root = load_results_doc_config(overrides=args.set), repo_root()
    rc = 0
    for name, sec in cfg.sections.items():
        if args.section and name not in args.section:
            continue
        tpl = (root / cfg.data_root / sec.template).read_text()
        body, problems = render(tpl, root / cfg.data_root)
        for p in problems:
            print(f"  {name}: {p}", file=sys.stderr)
        doc = root / sec.doc
        old = doc.read_text() if doc.is_file() else ""
        doc.write_text(splice(old, name, body, f"{cfg.data_root}/{sec.template}"))
        n = PLACEHOLDER.findall(tpl)
        print(f"{name}: {len(n)} placeholders ({sum(1 for k, _ in n if k == 'lit')} literal), {len(problems)} unresolved -> {sec.doc}")
        rc = rc or (1 if problems else 0)
    return rc


def cmd_check(args: argparse.Namespace) -> int:
    cfg, root = load_results_doc_config(overrides=args.set), repo_root()
    rep = check(cfg, root, args.section)
    d = rep["data"]
    for name, s in rep["sections"].items():
        for p in s["unresolved"] + s["bare_numbers"]:
            print(f"  {name}: {p}")
        print(f"{name}: {s['placeholders']} placeholders ({s['literals']} literal), {len(s['unresolved'])} unresolved, "
              f"{len(s['bare_numbers'])} hand-typed table numbers, {'STALE (run render)' if s['stale'] else 'up to date'}; "
              f"data: {len(d['changed'])} changed, {len(d['missing'])} missing -> {'OK' if rep['ok'] else 'FAIL'}")  # fmt: skip
    for k in ("changed", "missing"):
        for f in d[k]:
            print(f"  data {k}: {f}")
    return 0 if rep["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("snapshot", cmd_snapshot), ("render", cmd_render), ("check", cmd_check)):
        p = sub.add_parser(name)
        p.add_argument("--set", nargs="*", default=[], help="config overrides a.b=v")
        if name != "snapshot":
            p.add_argument("--section", nargs="*", default=None, help="only these generated sections")
        p.set_defaults(fn=fn)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
