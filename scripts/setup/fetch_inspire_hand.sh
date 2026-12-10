#!/usr/bin/env bash
# Download Unitree's G1 + Inspire RH56DFTP URDF and the 60 Inspire hand meshes at a pinned unitree_ros commit into
# assets/inspire_hand/<commit>/ (git-ignored). Used by agentic_humanoids.sim.inspire_hand.build_inspire_urdf
# (tracking hand_model: inspire). The URDF's sha256 must match configs/real/inspire_hand_model.yaml source.urdf_sha256
# (the file the hand geometry/mass model was generated from); the script refuses anything else.
#
# Usage:  scripts/setup/fetch_inspire_hand.sh            # idempotent; ~180 MB of STL meshes
# Output: [fetch_inspire_hand] OK assets/inspire_hand/7c40519e.../g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf (60 meshes)
set -euo pipefail
ROOT="${AH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
CFG="$ROOT/configs/sim/inspire_hand.yaml"
val() { sed -n "s/^$1: *\([^ #]*\).*/\1/p" "$CFG" | head -1; }
REPO="$(val source_repo)"; COMMIT="$(val source_commit)"; SUBDIR="$(val source_subdir)"; URDF="$(val source_urdf)"
SHA="$(sed -n 's/^ *urdf_sha256: *\([0-9a-f]*\).*/\1/p' "$ROOT/configs/real/inspire_hand_model.yaml" | head -1)"
OUT="$ROOT/assets/inspire_hand/$COMMIT"
BASE="https://raw.githubusercontent.com/$REPO/$COMMIT/$SUBDIR"
mkdir -p "$OUT/meshes"

sha() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
get() { [ -s "$2" ] && return 0; curl -fsSL --retry 3 -o "$2.part" "$1"; mv "$2.part" "$2"; }

get "$BASE/$URDF" "$OUT/$URDF"
got="$(sha "$OUT/$URDF")"
if [ "$got" != "$SHA" ]; then
  echo "[fetch_inspire_hand] sha256 mismatch for $URDF: $got != $SHA (configs/real/inspire_hand_model.yaml)" >&2
  rm -f "$OUT/$URDF"; exit 1
fi
n=0
for side in left right; do
  for m in base_link palm_force_sensor \
           thumb_1 thumb_2 thumb_3 thumb_4 thumb_force_sensor_1 thumb_force_sensor_2 thumb_force_sensor_3 thumb_force_sensor_4 \
           index_1 index_2 index_force_sensor_1 index_force_sensor_2 index_force_sensor_3 \
           middle_1 middle_2 middle_force_sensor_1 middle_force_sensor_2 middle_force_sensor_3 \
           ring_1 ring_2 ring_force_sensor_1 ring_force_sensor_2 ring_force_sensor_3 \
           little_1 little_2 little_force_sensor_1 little_force_sensor_2 little_force_sensor_3; do
    get "$BASE/meshes/${side}_$m.STL" "$OUT/meshes/${side}_$m.STL"; n=$((n + 1))
  done
done
echo "[fetch_inspire_hand] OK ${OUT#"$ROOT"/}/$URDF ($n meshes)"
