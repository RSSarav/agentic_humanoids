#!/usr/bin/env python3
"""Export CanonicalMotion ``.npz`` files to one SONIC motion-lib PKL (issue 132).

Any env (numpy only). Names are ``<parent-folder>_<stem>`` unless ``--names`` is given.

    .envs/sonic/bin/python scripts/adapter/export_clips.py runs/import_dc/Button_Press/0_n.npz \\
        runs/import_dc/Pick/0_n.npz --out runs/adapter/demo/clips.pkl [--fps-out 50 --method linear]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agentic_humanoids.adapter.export_sonic import export_motionlib  # noqa: E402
from agentic_humanoids.adapter.resample import resample  # noqa: E402
from agentic_humanoids.schemas import load_npz  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--fps-out", type=float, default=None, help="optionally resample before export")
    ap.add_argument("--method", default="linear")
    a = ap.parse_args()
    motions = {}
    for i, f in enumerate(a.npz):
        p = Path(f)
        name = a.names[i] if a.names else f"{p.parent.name}_{p.stem}"
        m = load_npz(p)
        motions[name] = resample(m, a.fps_out, a.method) if a.fps_out else m
    out = export_motionlib(motions, a.out)
    print(f"exported {len(motions)} motions -> {out}: {list(motions)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
