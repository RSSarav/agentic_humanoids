#!/usr/bin/env bash
# CPU-only simulation rehearsal; never launches a hardware controller or a relay.
set -euo pipefail

repo_dir="${1:?Usage: rehearse_offline.sh /path/to/Agentic_Humanoids /path/to/python [output-dir]}"
python_bin="${2:?Pass the existing project Python interpreter}"
out_dir="${3:-$(mktemp -d /tmp/ah-offline.XXXXXX)}"
mkdir -p "$out_dir"
out_dir="$(cd "$out_dir" && pwd)"
cd "$repo_dir"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2
export PYTHONPATH="$PWD/src"

printf 'Simulation-only rehearsal: %s\n' "$out_dir"
core_rc=0
"$python_bin" -m pytest -o addopts='' -q -p no:cacheprovider \
  tests/unit/test_orchestrator_api3_cli.py \
  tests/unit/test_agent_validation.py \
  tests/unit/test_agent_grounding_driver.py \
  tests/unit/test_perception_core.py \
  tests/unit/test_perception_pelvis.py \
  tests/unit/test_frames.py || core_rc=$?

asset_rc=0
"$python_bin" -m pytest -o addopts='' -q -p no:cacheprovider \
  tests/unit/test_orchestrator_api3_play_motion.py || asset_rc=$?

"$python_bin" scripts/orchestrator/run_nl_demo.py --fake \
  --cases amb_009 play_infeas_001 direct_001 --seeds 0 --out "$out_dir"

"$python_bin" - "$out_dir/summary.json" "$PWD" "$core_rc" "$asset_rc" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text())
assert summary["fake_sim"] is True, "Missing fake-runtime confirmation"
rows = {row["case_id"]: row for row in summary["rows"]}
for case, expected in (("amb_009", "NEEDS_CLARIFICATION"),
                       ("play_infeas_001", "TASK_FAILED")):
    row = rows[case]
    assert row["status"] == expected and not row["steps"], row
print("PASS: ambiguous and unsupported inputs produced no execution steps")
row = rows["direct_001"]
print("Benign simulated task:", row["status"], row["errors"])
root = Path(sys.argv[2])
bank = root / "runs/orchestrator/bank/press_stand"
clips = root / "submodules/GR00T-WholeBodyControl/gear_sonic_deploy/reference/example"
core_rc, asset_rc = map(int, sys.argv[3:5])
report = {
    "scope": "simulation only",
    "core_test_exit": core_rc,
    "named_clip_tests_exit": asset_rc,
    "negative_cases": "passed",
    "demo_task": row["status"],
    "demo_errors": row["errors"],
    "press_bank_exists": bank.is_dir(),
    "press_bank_npz_count": len(list(bank.glob("*.npz"))),
    "example_clips_dir_exists": clips.is_dir(),
    "hardware_readiness": "not assessed",
}
report_path = Path(sys.argv[1]).with_name("offline_readiness.json")
report_path.write_text(json.dumps(report, indent=2) + "\n")
print("REVIEW_REPORT:", report_path)
if core_rc or asset_rc or row["status"] != "SUCCEEDED":
    print("SIM_REHEARSAL_INCOMPLETE: inspect the saved task result; no hardware readiness implied.")
    sys.exit(1)
print("SIM_REHEARSAL_PASS: simulation only; no hardware readiness implied.")
PY
