#!/usr/bin/env bash
# First real-robot run of stock GEAR-SONIC (public gear_sonic_deploy, policy/release) on this G1's Orin.
# Run it YOURSELF in an interactive terminal on the robot, with the robot on the gantry and the E-stop in hand.
#
# Installed as $AH_ROBOT_DIR/run_real.sh (next to gear_sonic_deploy/) by scripts/real/g1_task.sh setup.
#   ssh <AH_ROBOT>
#   bash <AH_ROBOT_DIR>/run_real.sh                                         # stand only (reference/example)
#   MOTION_DIR=reference/ah_<run>/ bash <AH_ROBOT_DIR>/run_real.sh          # a planned press: ] then T
#   STREAM=1 bash <AH_ROBOT_DIR>/run_real.sh                                # stand, plan while standing, stream (below)
#   WALK=1 bash <AH_ROBOT_DIR>/run_real.sh                                  # like STREAM=1, plus walking (below)
#   JOINT_OFFSETS=0 bash <AH_ROBOT_DIR>/run_real.sh                         # without the encoder corrections
#
# STREAM=1 (plan while standing): ZMQ input on localhost:${ZMQ_PORT:-5556}; loaded motion = reference/ah_synthetic/ (its
# frame 0 is the standing pose; do NOT press T in this mode). "]" -> it stands; on the workstation run
# "g1_task.sh go ..." then press Enter HERE (streaming on, it keeps standing), then "g1_task.sh stream <run>":
# the planned press plays from the stand and ends holding the standing pose. Enter again: back to the loaded motion.
#
# WALK=1 (walk + act): --input-type zmq_manager on localhost:${ZMQ_PORT:-5556}; everything comes over ZMQ, so there is
# NO "]" key and no Enter/T: after "Init Done" run "g1_task.sh start" on the workstation (the robot stands, walking
# planner IDLE), then "g1_task.sh go ..." and "g1_task.sh run <run>" (walks if the plan says so, re-plans from the new
# stance, streams the press). Keys that still work here: O (stop), Ctrl-C (soft stop). The gantry must let the robot
# walk (a moving gantry or a spotter holding the harness): a fixed rope with 3 cm slack does not.
#
# Before running:
#   - Robot on the gantry, feet on the ground, hardware E-stop in your hand.
#   - Unitree's built-in locomotion released to low-level control (your lab's usual procedure).
#   - Nothing else commanding the motors (no other g1_deploy / gr00t control process).
# The ROBOT MOVES AS SOON AS THE BINARY STARTS: once it receives LowState it ramps every joint from its
# current pose to the default standing pose over 3 s at full gains, then waits for "]".
# INIT_FROM_REF=1: the 3 s ramp goes to frame 0 of the motion (needs the init-pose patch), so "]" barely moves.
# Keys once it prints "Init Done":
#   ]       start the policy (it holds the standing pose: frame 0 of the first reference motion)
#   O       stop: instant switch to damping (kp=0, kd=8), then exit          (upstream behaviour)
#   Ctrl-C  SOFT STOP (local patch): hold the current targets, ramp kp->0 / kd->8 over
#           SOFT_STOP_S seconds, then damping and exit. Ctrl-C again = immediate damping.
#   T       play the selected motion once (a planned press: ~25-35 s, arm only, feet planted, ends at frame 0)
#   Do not press T with the default reference/example (those motions kick, jump, lunge, squat 51 cm or walk 5 m).
# Walking (planner), only after ] and while standing still:
#   ENTER   planner on (robot keeps standing, IDLE).  Do not press ENTER again (switching back can jump).
#   1       slow walk mode (0.2 m/s, the minimum)
#   W / S   walk forward / backward. ONE TAP KEEPS WALKING ~23 s: press R to stop.
#   R       stop walking now (back to IDLE standing)
# Damping holds no posture: after any stop the robot sags into the gantry.
# Logs (CSV: q, dq, action, torque, temperature, IMU) go to logs/real_<timestamp>/ for analysis.
set -euo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
D="$W/gear_sonic_deploy"
IFACE="${AH_ROBOT_IFACE:-enP8p1s0}"
ROBOT_NET="${AH_ROBOT_NET:-192.168.123.}"   # Unitree G1 internal network prefix
SOFT_STOP_S="${SOFT_STOP_S:-3}"
STREAM="${STREAM:-0}"; WALK="${WALK:-0}"; [ "$WALK" = 1 ] && STREAM=1
if [ "$STREAM" = 1 ]; then MOTION_DIR="${MOTION_DIR:-reference/ah_synthetic/}"; else MOTION_DIR="${MOTION_DIR:-reference/example/}"; fi
INPUT_ARGS=(--input-type keyboard)
[ "$STREAM" = 1 ] && INPUT_ARGS=(--input-type zmq --zmq-host localhost --zmq-port "${ZMQ_PORT:-5556}")
[ "$WALK" = 1 ] && INPUT_ARGS=(--input-type zmq_manager --zmq-host localhost --zmq-port "${ZMQ_PORT:-5556}")
L="$W/logs/real_$(date +%Y%m%d_%H%M%S)"

if ! grep -qa "SoftStop" "$D/target/release/g1_deploy_onnx_ref"; then
  echo "Binary lacks the Ctrl-C soft-stop patch; rebuild with apply_softstop_patch.py + build_orin.sh"; exit 1
fi
if ! grep -qa "HistoryPad" "$D/target/release/g1_deploy_onnx_ref"; then  # see scripts/real/deploy_patches/
  echo "WARNING: binary lacks the history-pad patch: the policy sees zero-padded history for 0.2 s after ']' and the legs"
  echo "         jolt (sim: up to 18 rad/s). Patch: python3 $W/ah_tools/apply_history_pad_patch.py \\"
  echo "         $D/src/g1/g1_deploy_onnx_ref/src/state_logger.cpp, then rebuild as for the soft-stop patch."
fi
# Encoder zero corrections (scripts/real/deploy_patches/apply_joint_offset_patch.py): encoder_offsets.env next to this
# script, written by "g1_task.sh setup" / "g1_task.sh calibrate" from configs/real/g1_real.yaml encoders.offsets_deg.
# JOINT_OFFSETS=0 starts without them (the uncorrected behaviour: the robot stands several cm back on its heels).
unset AH_JOINT_OFFSETS
if [ "${JOINT_OFFSETS:-1}" = 1 ] && [ -f "$W/encoder_offsets.env" ]; then
  # shellcheck disable=SC1091
  source "$W/encoder_offsets.env"
  if [ -n "${AH_JOINT_OFFSETS:-}" ]; then
    if ! grep -qa "JointOffset" "$D/target/release/g1_deploy_onnx_ref"; then
      echo "encoder_offsets.env sets corrections but the binary lacks the joint-offset patch:"
      echo "  bash $W/ah_tools/apply_all.sh $D, rebuild (docs/real_robot.md 3c); or JOINT_OFFSETS=0 to run uncorrected."
      exit 1
    fi
    export AH_JOINT_OFFSETS
  fi
fi
if [ ! -d "$D/$MOTION_DIR" ]; then
  echo "Motion folder $D/$MOTION_DIR not found"; [ "$STREAM" = 1 ] && echo "(STREAM=1: run 'g1_task.sh push synthetic' once)"; exit 1
fi
INIT_ARGS=()
if [ "${INIT_FROM_REF:-0}" = 1 ]; then  # INIT ramp to the motion's frame 0 instead of default_angles (init-pose patch)
  grep -qa "InitPose" "$D/target/release/g1_deploy_onnx_ref" || { echo "INIT_FROM_REF=1 needs the init-pose patch build"; exit 1; }
  INIT_ARGS=(--init-pose-from-reference)
fi
if pgrep -f g1_deploy >/dev/null; then
  echo "Another g1_deploy process is running; refusing to start:"; pgrep -af g1_deploy; exit 1
fi
if ! ip -4 -o addr show "$IFACE" | grep -q "$ROBOT_NET"; then
  echo "Interface $IFACE has no ${ROBOT_NET}x address; is the robot network up?"; exit 1
fi

export LD_LIBRARY_PATH="$HOME/TensorRT/lib:/usr/local/cuda/lib64:/opt/onnxruntime/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "$L"
CMD=(./target/release/g1_deploy_onnx_ref "$IFACE" policy/release/model_decoder.onnx "$MOTION_DIR"
     --obs-config policy/release/observation_config.yaml
     --encoder-file policy/release/model_encoder.onnx
     --planner-file planner/target_vel/V2/planner_sonic.onnx
     "${INPUT_ARGS[@]}" --output-type zmq
     --soft-stop-seconds "$SOFT_STOP_S" "${INIT_ARGS[@]}"
     --enable-csv-logs --logs-dir "$L")

echo "REAL ROBOT on $IFACE. Policy: policy/release (md5-identical to the robot's default checkpoint)."
echo "Command: (cd $D && ${CMD[*]})"
echo "Motions: $MOTION_DIR ($(ls "$D/$MOTION_DIR" | tr '\n' ' '))"
echo "Logs:    $L"
if [ -n "${AH_JOINT_OFFSETS:-}" ]; then
  echo "Encoder corrections ON ($W/encoder_offsets.env): logs record corrected angles."
  cp "$W/encoder_offsets.env" "$L/" 2>/dev/null || true
else
  echo "Encoder corrections OFF (no encoder_offsets.env, or JOINT_OFFSETS=0)."
fi
echo "The robot will move to its standing pose (3 s ramp) as soon as it starts. Ctrl-C = ${SOFT_STOP_S} s soft stop."
[ "$WALK" = 1 ] && echo "WALK=1: no ] key; after 'Init Done' run 'scripts/real/g1_task.sh start' on the workstation. It may WALK: gantry must follow."
read -r -p "Robot on gantry, E-stop in hand, built-in locomotion released? Type 'yes' to start: " ok
[ "$ok" = "yes" ] || { echo "Not started."; exit 0; }
cd "$D"
# This script and the log writer ignore Ctrl-C; only the controller handles it (soft stop), so the
# log keeps recording through the ramp and the script waits for the controller to finish.
trap '' INT
"${CMD[@]}" 2>&1 | ( trap '' INT; exec tee "$L/deploy.log" )
echo "Controller exited with code ${PIPESTATUS[0]}. Logs: $L"
