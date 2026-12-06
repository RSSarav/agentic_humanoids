#!/usr/bin/env bash
# READ-ONLY capture on the robot: one head D435i RGB-D frame + averaged rt/lowstate -> <out_dir>/{rgbd,lowstate}.npz.
# Commands nothing. Called by scripts/real/g1_task.sh capture (from the workstation), or by hand on the robot:
#
#   AH_ROBOT_IFACE=enP8p1s0 AH_ROBOT_SIM_PY=<python with unitree_sdk2py> AH_ROBOT_CYCLONEDDS_HOME=<dir> \
#   AH_ROBOT_CAM_URL=http://<robot>:8090 bash capture.sh <out_dir>
#
# Camera: if cam_stream.py is serving at AH_ROBOT_CAM_URL, its /snapshot is used (it owns the camera); otherwise
# capture_rgbd.py opens the camera for one frame.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:?usage: capture.sh <out_dir>}"
mkdir -p "$OUT"
: "${AH_ROBOT_IFACE:?}" "${AH_ROBOT_SIM_PY:?}" "${AH_ROBOT_CYCLONEDDS_HOME:?}"
if [ -n "${AH_ROBOT_CAM_URL:-}" ] && curl -s -m 2 -o /dev/null "$AH_ROBOT_CAM_URL/"; then
  P="$(curl -s -m 10 "$AH_ROBOT_CAM_URL/snapshot" | sed -n 's/^saved //p')"
  [ -f "$P" ] || { echo "capture: cam_stream /snapshot failed"; exit 1; }
  cp "$P" "$OUT/rgbd.npz"
  echo "rgbd: cam_stream snapshot $P -> $OUT/rgbd.npz"
else
  python3 "$HERE/capture_rgbd.py" "$OUT/rgbd.npz"
fi
CYCLONEDDS_HOME="$AH_ROBOT_CYCLONEDDS_HOME" "$AH_ROBOT_SIM_PY" "$HERE/capture_lowstate.py" "$AH_ROBOT_IFACE" "$OUT/lowstate.npz"
echo "CAPTURED $OUT"
