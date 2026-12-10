#!/usr/bin/env bash
# Apply the local gear_sonic_deploy patches to ONE deploy copy (robot or planning machine; never a submodule):
#   apply_softstop_patch.py   Ctrl-C = 3 s soft stop to damping (run_real.sh refuses a binary without it)
#   apply_initpose_patch.py   optional --init-pose-from-reference (INIT ramp to the motion's frame 0)
#   apply_history_pad_patch.py  no zero-padded observation history after "]" (no leg jolt)
#   apply_joint_offset_patch.py encoder zero corrections from $AH_JOINT_OFFSETS (unset = upstream behaviour)
# Each is idempotent; an already patched file is reported and left alone. Then rebuild the binary
# (docs/real_robot.md: section 3b on the planning machine, 3c on the robot).
#
# Usage:   bash apply_all.sh <gear_sonic_deploy dir>
# Output:  one line per patch ("patched" / "already patched"), then "ALL PATCHES PRESENT".
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
D="${1:?usage: apply_all.sh <gear_sonic_deploy dir>}"
S="$D/src/g1/g1_deploy_onnx_ref/src"
[ -f "$S/g1_deploy_onnx_ref.cpp" ] && [ -f "$S/state_logger.cpp" ] || { echo "not a gear_sonic_deploy tree: $D"; exit 2; }
ok=1
for p in "apply_softstop_patch.py g1_deploy_onnx_ref.cpp SoftStop" "apply_initpose_patch.py g1_deploy_onnx_ref.cpp InitPose" \
         "apply_history_pad_patch.py state_logger.cpp HistoryPad" "apply_joint_offset_patch.py g1_deploy_onnx_ref.cpp JointOffset"; do
  set -- $p
  out="$(python3 "$HERE/$1" "$S/$2" 2>&1)"; echo "$1: $out"
  grep -q "\[$3\]" "$S/$2" || { echo "  -> $3 marker missing in $2"; ok=0; }
done
[ $ok = 1 ] && echo "ALL PATCHES PRESENT (now rebuild the binary)" || { echo "SOME PATCHES FAILED"; exit 1; }
