# `agentic_humanoids.eval.figures`

Report figures and tables (issue 099): Agg backend, fixed colour per arm, PNG + PDF without date metadata.

Entry point: ``python -m agentic_humanoids.eval.figures <exp_dir> [--dr on]`` (reads ``<exp_dir>/_analysis``, writes
``<exp_dir>/_figures``) or ``scripts/eval/make_figures.sh <exp_dir>``.

Part of the [`eval` module](../README.md). This README is drafted from the code's own docstrings (`scripts/dev/draft_dir_readmes.py`).

## Files

| File | Purpose (first docstring line) |
|---|---|
| `__main__.py` | CLI: ``python -m agentic_humanoids.eval.figures <exp_dir> [--dr on|off|all] [--out DIR]``. |
| `plots.py` | The six report figures + results tables (issue 099). Each reads ONLY the analysis tables of one sweep |
| `review.py` | Blind-review panel for one run (issue 119 manual review): four plots from ``orchestrator/telemetry.npz`` that show what |
| `style.py` | Figure style for issue 099: one fixed colour + marker per arm id (never by rank), recessive axes, deterministic files. |

## Environment

`sonic` env (Isaac Sim / GPU-side code); see the files below.

## Tests

- `tests/unit/test_eval_analysis_figures.py`
- `tests/unit/test_eval_m4_amendment2.py`

```bash
.envs/sonic/bin/python -m pytest -q -m "not sim and not gpu" tests/unit/test_eval_analysis_figures.py tests/unit/test_eval_m4_amendment2.py
```
