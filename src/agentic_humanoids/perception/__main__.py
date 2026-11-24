"""CLI: ``python -m agentic_humanoids.perception --perception <backend> --frames DIR --out DIR`` (file-in/file-out).

``--compare`` runs the comparison harness (gt, oracle, hybrid, oracle_mask+mono_depth, learned) instead.

Shell example (sonic env, repo root)::

    python -m agentic_humanoids.perception --perception oracle --frames runs/perception/m3b/rtx/frames \\
        --out runs/perception/m3b/results/rtx_oracle
    # -> prints {"backend": "oracle", "frames": 68, "summary": {"detection_rate": ..., "err_mm": {...}}, ...}
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys


def main(argv: list[str] | None = None) -> int:
    """Entry point (see module doc). Returns the process exit code (2 = no frames).

    Example:
        >>> import os, tempfile, contextlib, io
        >>> from agentic_humanoids.perception.types import PerceptionFrame
        >>> d = tempfile.mkdtemp(); PerceptionFrame.synthetic_example().save(os.path.join(d, "syn000.npz"))
        >>> buf = io.StringIO()
        >>> with contextlib.redirect_stdout(buf):
        ...     rc = main(["--perception", "gt", "--frames", d, "--out", os.path.join(d, "out")])
        >>> rc, json.loads(buf.getvalue())["summary"]["detection_rate"]
        (0, 1.0)
        >>> with contextlib.redirect_stderr(io.StringIO()):
        ...     main(["--frames", os.path.join(d, "none"), "--out", d])
        2
    """
    ap = argparse.ArgumentParser(prog="python -m agentic_humanoids.perception", description=__doc__.splitlines()[0])
    ap.add_argument("--perception", default=None, help="backend: gt | oracle | learned | hybrid (default: config)")
    ap.add_argument("--frames", required=True, help="directory of PerceptionFrame .npz files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--query", default=None, help="restrict to one class, e.g. button")
    ap.add_argument("--compare", action="store_true", help="run all default variants")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. learned.detector=grounding_dino")
    args = ap.parse_args(argv)

    from agentic_humanoids.perception.config import load_perception_config
    from agentic_humanoids.perception.runner import compare_backends, run_backend

    paths = sorted(glob.glob(os.path.join(args.frames, "*.npz")))
    if not paths:
        print(f"no frames in {args.frames}", file=sys.stderr)
        return 2
    if args.compare:
        rep = compare_backends(paths, args.out, base_overrides=args.set)
        print(json.dumps({k: v["summary"] for k, v in rep.items()}))
        return 0
    cfg = load_perception_config(args.set)
    s = run_backend(paths, args.perception or cfg.backend, cfg, args.out, args.query)
    print(json.dumps(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
