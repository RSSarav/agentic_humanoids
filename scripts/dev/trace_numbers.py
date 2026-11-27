#!/usr/bin/env python
"""Check that every number in the generated results sections traces to the tracked analysis snapshot: all placeholders
resolve, no table cell holds a hand-typed number, the doc matches a fresh render, and the snapshot files match their
manifest. Same as ``scripts/eval/results_doc.py check``; exit code 0 = OK, 1 = a problem (each is printed).

Usage (sonic env, CPU only):
    .envs/sonic/bin/python scripts/dev/trace_numbers.py

Sample output:
    benchmark: 327 placeholders (0 literal), 0 unresolved, 0 hand-typed table numbers, up to date; data: 0 changed, 0 missing -> OK
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from results_doc import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["check", *sys.argv[1:]]))
