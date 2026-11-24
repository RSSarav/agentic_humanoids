#!/usr/bin/env bash
# Manual invocation (issue 077): thin wrapper around `python -m agentic_humanoids.orchestrator.cli` in the sonic env.
# Headless; caps BLAS threads; GPU via --gpu or CUDA_VISIBLE_DEVICES (launch GPU runs through scripts/remote/clifford/run_job.sh).
#   scripts/orchestrator/ah.sh run-skill --skill press_button_stand --target 0.5 -0.2 1.0 --dry-run
#   scripts/remote/clifford/run_job.sh 6 logs/orch_cli.log scripts/orchestrator/ah.sh run-skill --skill press_button --target 1.6 0.1 1.0 --out runs/orchestrator/cli
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
exec .envs/sonic/bin/python -m agentic_humanoids.orchestrator.cli "$@"
