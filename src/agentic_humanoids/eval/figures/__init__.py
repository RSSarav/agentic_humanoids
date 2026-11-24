"""Report figures and tables (issue 099): Agg backend, fixed colour per arm, PNG + PDF without date metadata.

Entry point: ``python -m agentic_humanoids.eval.figures <exp_dir> [--dr on]`` (reads ``<exp_dir>/_analysis``, writes
``<exp_dir>/_figures``) or ``scripts/eval/make_figures.sh <exp_dir>``.
"""

from .plots import FIGURES, make_all, read_csv

__all__ = ["FIGURES", "make_all", "read_csv"]
