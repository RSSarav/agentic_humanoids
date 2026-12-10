#!/usr/bin/env python
"""Write a UI run folder from a CPU demo episode (ticket M8): the colour sort on the pure-Python world through the real
agent loop and event emitter (``agentic_humanoids.ui.demo_episode``). Isaac episodes for live mode are ticket M9.

Examples:
    .envs/sonic/bin/python scripts/ui/run_episode.py --scenario out_of_reach               # -> runs/ui/demo_out_of_reach/
    .envs/sonic/bin/python scripts/ui/run_episode.py --scenario claude_replay --out tests/fixtures/ui/sort3_claude_replay
    .envs/sonic/bin/python scripts/ui/serve.py --replay runs/ui/demo_out_of_reach

Prints the run's meta.json (status, tool calls, failures, n_sorted, n_events, invariants).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agentic_humanoids.common.events import run_dir_for  # noqa: E402
from agentic_humanoids.ui.demo_episode import SCENARIOS, run_demo_episode  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Run one scenario; exit 0 when the sort finished with every cube sorted and the stream invariants hold."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="out_of_reach", choices=sorted(SCENARIOS))
    ap.add_argument("--out", help="run folder (default runs/ui/demo_<scenario>)")
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else run_dir_for(f"demo_{a.scenario}")
    meta = run_demo_episode(out, a.scenario)
    print(json.dumps(meta, indent=1))
    return 0 if meta["status"] == "done" and meta["n_sorted"] == 3 and meta["invariants"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
