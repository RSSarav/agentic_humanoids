#!/usr/bin/env python
"""Serve the agent UI for one recorded run (ticket M8, replay mode): same as ``python -m agentic_humanoids.ui``.

Examples:
    .envs/sonic/bin/python scripts/ui/serve.py --replay tests/fixtures/ui/sort3_out_of_reach
    .envs/sonic/bin/python scripts/ui/serve.py --replay runs/ui/<run> --speed 2 --port 8300
Then, from a laptop: ``ssh -L 8200:localhost:8200 <cluster>`` and open http://localhost:8200.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agentic_humanoids.ui.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
