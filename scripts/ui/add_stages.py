#!/usr/bin/env python
"""Back-fill ``skill_stage`` events (the per-call pipeline stages of the UI) into a run recorded before they existed.

Writes a NEW run folder: ``events.jsonl`` with the stages inserted, ``state.jsonl`` copied, ``video/`` and ``calls/``
linked to the recorded run (which is not modified). The stages come from the run's own records (``calls/<request>/``
``result.json`` + ``telemetry.npz``, ``video/index.jsonl``) through the same builders the live path uses
(``agentic_humanoids.orchestrator.stages``); see ``agentic_humanoids.ui.backfill``. CPU only.

Usage:
    PYTHONPATH=src .envs/sonic/bin/python scripts/ui/add_stages.py --run <recorded run folder> --out runs/ui/<new name>
    PYTHONPATH=src .envs/sonic/bin/python scripts/ui/serve.py --replay runs/ui/<new name>

Prints the report: ``{"added": <stage events>, "calls": [...], "calls_without_folder": [...], "perception": n}``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def main(argv: list[str] | None = None) -> int:
    """Exit 0 when the new folder was written."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="recorded run folder (events.jsonl, calls/, video/)")
    ap.add_argument("--out", required=True, help="new run folder to write")
    a = ap.parse_args(argv)
    from agentic_humanoids.common.events import load_events_config
    from agentic_humanoids.ui.backfill import write_backfilled_run

    if not (Path(a.run) / "events.jsonl").is_file():
        print(f"add_stages: no events.jsonl in {a.run}", file=sys.stderr)
        return 2
    try:
        info = write_backfilled_run(a.run, a.out, load_events_config().stage_series_max)
    except ValueError as e:
        print(f"add_stages: {e}", file=sys.stderr)
        return 2
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
