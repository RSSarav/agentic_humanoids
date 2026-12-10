#!/usr/bin/env python
"""Serve the agent UI (replay: ticket M8; live: ticket M9; harness: chat page that starts a sort run): same as
``python -m agentic_humanoids.ui``.

Examples:
    .envs/sonic/bin/python scripts/ui/serve.py --replay tests/fixtures/ui/sort3_out_of_reach
    .envs/sonic/bin/python scripts/ui/serve.py --replay runs/ui/<run> --speed 2 --port 8300
    .envs/sonic/bin/python scripts/ui/serve.py --live runs/ui/live_sort/t200_sort_L0_s0     # while run_episode.py --isaac writes it
    PATH="<dir of the claude CLI>:$PATH" .envs/sonic/bin/python scripts/ui/serve.py --harness   # type a task, Start
Then, from a laptop: ``ssh -N -L 8200:localhost:8200 <cluster>`` and open http://localhost:8200 (docs/getting_started.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agentic_humanoids.ui.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
