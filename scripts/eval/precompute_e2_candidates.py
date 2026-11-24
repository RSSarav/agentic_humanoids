#!/usr/bin/env python
"""Former E2-only candidate precompute (protocol amendment 2), kept so recorded commands still work.

Amendment 3 generalised it to every generated-motion arm: ``scripts/eval/precompute_candidates.py``. This entry point
forwards to it with ``--exp E2`` unless the arguments name a selection themselves.

Usage:
    .envs/sonic/bin/python scripts/eval/precompute_e2_candidates.py plan --profile m4hr      # = precompute_candidates.py plan --exp E2 --profile m4hr
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


def forwarded(argv: list[str]) -> list[str]:
    """Arguments for ``precompute_candidates.py``: ``--exp E2`` is added when a ``--profile`` is given without ``--exp``.

    Example:
        >>> forwarded(["plan", "--profile", "m4hr"])
        ['plan', '--profile', 'm4hr', '--exp', 'E2']
        >>> forwarded(["plan", "--variant", "right", "--seeds", "5"])
        ['plan', '--variant', 'right', '--seeds', '5']
    """
    return list(argv) + (["--exp", "E2"] if "--profile" in argv and "--exp" not in argv else [])


if __name__ == "__main__":
    sys.argv = [str(Path(__file__).with_name("precompute_candidates.py")), *forwarded(sys.argv[1:])]
    runpy.run_path(sys.argv[0], run_name="__main__")
