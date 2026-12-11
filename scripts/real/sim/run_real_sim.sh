#!/usr/bin/env bash
# Sim twin of scripts/real/robot/run_real.sh: the same GEAR-SONIC deploy, prompt, soft stop and log, against the sim
# robot (scripts/real/sim/sim_robot.py) on this computer instead of a G1. Installed as <AH_ROBOT_DIR>/run_real.sh of
# the sim profile by scripts/real/sim/sim_ui.sh; the UI's Init starts it exactly as on the robot ("WALK=1 bash
# run_real.sh" in tmux, answers its 'yes' prompt, waits for "Init Done").
#
# Differences from run_real.sh (only what a desktop needs):
#   - the x86 build (AH_SONIC_DEPLOY_DIR, patched by scripts/real/deploy_patches/apply_all.sh) with AH_DEPLOY_ENV_SH
#     sourced (TensorRT / CUDA paths), on the GPU AH_SIM_GPU; DDS on lo (AH_ROBOT_IFACE), no robot-network check;
#   - started under taskset AH_SIM_DEPLOY_CORES (away from the sim's cores); the binary then pins its control loop
#     to core 0 itself, as on the robot (measured on the server: core 0 otherwise ~1 % busy);
#   - the loaded motion folder is reference/example/ (WALK=1: every motion arrives over ZMQ; T is never pressed).
# Keys and behaviour after "Init Done" are run_real.sh's (Ctrl-C = soft stop over SOFT_STOP_S seconds).
set -euo pipefail
W="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# sim.env first: ZMQ_PORT must be set before INPUT_ARGS uses it (else the deploy listens on 5556 and never hears start)
[ -f "$W/sim.env" ] && source "$W/sim.env"       # AH_DEPLOY_ENV_SH, AH_SIM_GPU, AH_SIM_DEPLOY_CORES, ZMQ_PORT (sim_ui.sh)
D="$W/gear_sonic_deploy"                       # sim_ui.sh links the x86 build's target/ policy/ planner/ here
IFACE="${AH_ROBOT_IFACE:-lo}"
SOFT_STOP_S="${SOFT_STOP_S:-3}"
STREAM="${STREAM:-0}"; WALK="${WALK:-0}"; [ "$WALK" = 1 ] && STREAM=1
MOTION_DIR="${MOTION_DIR:-reference/example/}"
INPUT_ARGS=(--input-type keyboard)
[ "$STREAM" = 1 ] && INPUT_ARGS=(--input-type zmq --zmq-host localhost --zmq-port "${ZMQ_PORT:-5556}")
[ "$WALK" = 1 ] && INPUT_ARGS=(--input-type zmq_manager --zmq-host localhost --zmq-port "${ZMQ_PORT:-5556}")
L="$W/logs/real_$(date +%Y%m%d_%H%M%S)"

if ! grep -qa "SoftStop" "$D/target/release/g1_deploy_onnx_ref"; then
  echo "Binary lacks the Ctrl-C soft-stop patch; rebuild it with scripts/real/deploy_patches/apply_all.sh"; exit 1
fi
[ -d "$D/$MOTION_DIR" ] || { echo "Motion folder $D/$MOTION_DIR not found"; exit 1; }
if pgrep -x g1_deploy_onnx_ >/dev/null; then
  echo "Another g1_deploy process is running; refusing to start:"; pgrep -a -x g1_deploy_onnx_; exit 1
fi
ip -o link show "$IFACE" >/dev/null 2>&1 || { echo "Interface $IFACE not found"; exit 1; }

# shellcheck disable=SC1090
source "${AH_DEPLOY_ENV_SH:?AH_DEPLOY_ENV_SH (sim.env)}"
mkdir -p "$L"
CMD=(./target/release/g1_deploy_onnx_ref "$IFACE" policy/release/model_decoder.onnx "$MOTION_DIR"
     --obs-config policy/release/observation_config.yaml
     --encoder-file policy/release/model_encoder.onnx
     --planner-file planner/target_vel/V2/planner_sonic.onnx
     "${INPUT_ARGS[@]}" --output-type zmq --disable-crc-check
     --soft-stop-seconds "$SOFT_STOP_S"
     --enable-csv-logs --logs-dir "$L")
PIN=(); [ -n "${AH_SIM_DEPLOY_CORES:-}" ] && PIN=(taskset -c "$AH_SIM_DEPLOY_CORES")

echo "SIM ROBOT on $IFACE (scripts/real/sim/sim_robot.py). Policy: policy/release. GPU ${AH_SIM_GPU:-default}."
echo "Command: (cd $D && ${PIN[*]} ${CMD[*]})"
echo "Motions: $MOTION_DIR ($(ls "$D/$MOTION_DIR" | tr '\n' ' '))"
echo "Logs:    $L"
echo "The robot will move to its standing pose (3 s ramp) as soon as it starts. Ctrl-C = ${SOFT_STOP_S} s soft stop."
[ "$WALK" = 1 ] && echo "WALK=1: no ] key; after 'Init Done' start control over ZMQ (sonic_planner.py start)."
read -r -p "Sim robot on its gantry? Type 'yes' to start: " ok
[ "$ok" = "yes" ] || { echo "Not started."; exit 0; }
cd "$D"
trap '' INT
CUDA_VISIBLE_DEVICES="${AH_SIM_GPU:-0}" "${PIN[@]}" "${CMD[@]}" 2>&1 | ( trap '' INT; exec tee "$L/deploy.log" )
echo "Controller exited with code ${PIPESTATUS[0]}. Logs: $L"
