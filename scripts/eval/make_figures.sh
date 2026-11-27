#!/usr/bin/env bash
#
# Regenerate the issue-099 figures + results tables of one sweep from its analysis tables (no simulation, CPU only).
# Usage: scripts/eval/make_figures.sh <exp_dir> [--dr on|off|all]   (default --dr all)
#   e.g. scripts/eval/make_figures.sh runs/E1_smoke --dr all   -> runs/E1_smoke/_figures/<figure>_dr{on,off}.png|pdf and
#        results_table_dr{on,off}.{md,tex}; E4 heatmaps: one success_heatmap_dr<dr>_ax<axis>_sig<s> per factor level
# Runs the analysis first if <exp_dir>/_analysis is missing.
set -euo pipefail
ROOT="${AH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${ROOT}"
if [[ $# -lt 1 ]]; then sed -n '3,7p' "$0" >&2; exit 2; fi
DIR="$1"; shift
PY="${AH_PYTHON:-.envs/sonic/bin/python}"
if [[ ! -d "${DIR}/_analysis" ]]; then "${PY}" -m agentic_humanoids.eval.analysis "${DIR}"; fi
if [[ $# -eq 0 ]]; then set -- --dr all; fi
"${PY}" -m agentic_humanoids.eval.figures "${DIR}" "$@"
