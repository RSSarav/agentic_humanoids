#!/usr/bin/env bash
# One GPU job running the E6/R153 study workers of ONE DR condition sequentially (one SONIC process at a time):
#   1) g1 encoder, noise none (R27 = T0, R29) on every usable sample
#   2) SMPL encoder (T2) on every usable sample
#   3) g1 encoder, joint-noise levels on the first `noise_samples` samples (R153 noise sweep)
#   smplnt (optional stage): diagnostic T2nt = T2 with SONIC's eval terminations off
# Resumable: finished run JSONs are skipped. Usage (sonic env; inputs from build_study_inputs.py):
#   scripts/remote/clifford/run_job.sh 1 logs/retarget_studies_on.log scripts/tracking/run_retarget_studies.sh on
#   scripts/remote/clifford/run_job.sh 9 logs/retarget_studies_off.log scripts/tracking/run_retarget_studies.sh off
set -euo pipefail
dr="${1:?usage: run_retarget_studies.sh on|off [stages]}"
stages="${2:-none smpl noise}"
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
py=.envs/sonic/bin/python
for st in ${stages}; do
  case "${st}" in
    none)  ${py} scripts/tracking/run_retarget_studies.py worker --dr "${dr}" --encoder g1 --noise none ;;
    smpl)  ${py} scripts/tracking/run_retarget_studies.py worker --dr "${dr}" --encoder smpl --arms T2 ;;
    smplnt) ${py} scripts/tracking/run_retarget_studies.py worker --dr "${dr}" --encoder smpl --arms T2nt ;;   # diagnostic
    noise) ${py} scripts/tracking/run_retarget_studies.py worker --dr "${dr}" --encoder g1 ;;
    *) echo "unknown stage ${st}" >&2; exit 2 ;;
  esac
done
