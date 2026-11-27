"""CLI: ``python -m agentic_humanoids.eval.figures <exp_dir> [--dr on|off|all] [--out DIR]``.

Example:
    $ .envs/sonic/bin/python -m agentic_humanoids.eval.figures runs/E1_smoke --dr all
    success_heatmap: 2 files ... (one line per figure; "skipped: <reason>" when the data are absent)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .plots import make_all


def main(argv: list[str] | None = None) -> int:
    """Make all figures for the DR condition(s); prints one line per figure. Every output name ends in ``_dr<dr>`` (a
    heatmap also names its factor level), so ``--dr all`` keeps both conditions, e.g. ``results_table_dron.md`` and
    ``results_table_droff.md``.

    Example:
        >>> main(["/nonexistent_exp_dir"])  # doctest: +ELLIPSIS
        [dr on] success_heatmap: skipped: no completed cell runs
        ...
        0
    """
    ap = argparse.ArgumentParser(description="issue 099 figures from <exp_dir>/_analysis")
    ap.add_argument("exp_dir")
    ap.add_argument("--dr", default="on", help="on | off | all")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    ed = Path(a.exp_dir)
    for dr in (["on", "off"] if a.dr == "all" else [a.dr]):
        res = make_all(ed / "_analysis", Path(a.out) if a.out else ed / "_figures", dr)
        for k, v in res.items():
            print(f"[dr {dr}] {k}: " + (f"{len(v)} files" if isinstance(v, list) else v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
