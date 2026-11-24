#!/usr/bin/env bash
# Freeze the code for a benchmark: copy src/, configs/, scripts/, tests/, schemas/ into .snapshots/m4_<hash>/ (hash = sha256 of
# every file under src/ and configs/, first 12 hex) and link the data dirs (runs, logs, assets, submodules, .envs, .tmp,
# internal, docs, services) back to the repo. Other agents can keep editing the repo; runs started from the snapshot
# (its own scripts/eval/run_m4_benchmarks.sh sets AH_ROOT + PYTHONPATH to it) all use the same code.
#
# Usage: scripts/eval/snapshot_code.sh            -> prints the snapshot dir, e.g. ".snapshots/m4_0ab03990a121"
#        .snapshots/m4_<hash>/scripts/eval/run_m4_benchmarks.sh --variant all --seeds 3      (stages CAND E1 E3 E2 E4 ABL)
# Packed jobs (run_job.sh AH_GPU_SHARE) count as "ours" only within one checkout: the snapshot sets AH_ROOT to its own root,
# so its sweep jobs share GPUs with each other but never with jobs started from the repo itself (those are refused as foreign).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
H=$(find src configs -type f ! -path "*/__pycache__/*" ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-12)
SNAP=".snapshots/m4_${H}"
if [[ ! -d "${SNAP}" ]]; then
  mkdir -p "${SNAP}"
  rsync -a --exclude __pycache__ --exclude "*.pyc" src configs scripts tests schemas pyproject.toml "${SNAP}/"
  for d in assets submodules .envs runs logs .tmp internal docs services; do ln -sfn "../../${d}" "${SNAP}/${d}"; done
fi
echo "${SNAP}"
