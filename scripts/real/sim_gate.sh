#!/usr/bin/env bash
# MuJoCo sim2sim gate for an exported real-G1 reference folder, on the GPU server, headless.
#
# Same deploy binary (x86 build of g1_deploy_onnx_ref, with the soft-stop patch) and the same keys as the real run:
# the operator procedure of docs/real_robot.md: sim with the elastic band lowered until the feet just carry the robot,
# deploy started, "]" (policy on while the band still holds the robot), 3 cm of slack added (the gantry case), "t"
# (play), wait for the motion, Ctrl-C (soft stop). Then scripts/real/sim_gate_eval.py checks the logs.
# AH_SIM_SLACK_AFTER_START=0: the slack is added before the deploy starts instead (robot sags during INIT).
# AH_SIM_STREAM=1: stand-then-stream (docs/real_robot.md "Plan while standing"): deploy with --input-type zmq, "]",
# slack, stand AH_SIM_STAND_S more seconds, Enter (ZMQ streaming on), then robot/stream_motion.py sends the reference.
# Walk plans (a sibling step<j>/walk.json with j < this step, written by the walk_to step): the real WALK=1 procedure:
# deploy with --input-type zmq_manager, robot/sonic_planner.py start (instead of "]"), the band is RELEASED (a fixed
# virtual gantry would hold the robot in place), stand, sonic_planner.py walk, then stream_motion.py --manager. The eval
# then also reports how far the robot really walked (walk_window, from the sim's pelvis xy). AH_SIM_WALK=0: ignore walks.
#
# AH_SIM_FREE=1: band released and the motion streamed in a zmq_manager deploy, with no planner walk (whole-body clips).
# Usage:   scripts/real/sim_gate.sh <step_dir>          (step_dir = runs/real/<run>/step0, holds plan.json + reference/)
# Output:  <step_dir>/sim_gate/{sim.log,deploy.log,deploy/*.csv,state.csv,play_t0,gate.json}; last line "GATE PASS" or
#          "GATE FAIL ...". state.csv (the sim's true pelvis pose + joints) lets the eval score the touch in the world
#          (real.touch_eval: contact point vs the press point, collisions with the table / object before the touch).
# Needs:   configs/real/hosts.env (AH_SONIC_DEPLOY_DIR, AH_DEPLOY_ENV_SH, AH_GR00T_WBC_DIR, AH_SIM_PY, AH_SIM_CORES, AH_PY).
# GPU:     the deploy's TensorRT policy needs ~0.2 GB. AH_SIM_GPU picks one; else the first GPU with < 5 % utilisation and
#          < 2000 MiB used (this server has no GPU without other users' small idle processes, so run_job.sh's strict
#          idle check would refuse every GPU). Nothing else is touched.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
STEP="$(cd "${1:?usage: sim_gate.sh <step_dir>}" && pwd)"
[ -f "$REPO/configs/real/hosts.env" ] && while IFS='=' read -r k v; do [ -n "${!k:-}" ] || export "$k=$v"; done < <(grep -E '^AH_[A-Z0-9_]+=' "$REPO/configs/real/hosts.env" | sed 's/ *#.*//')  # env vars win
for v in AH_SONIC_DEPLOY_DIR AH_DEPLOY_ENV_SH AH_GR00T_WBC_DIR AH_SIM_PY AH_SIM_CORES AH_PY; do
  [ -n "${!v:-}" ] || { echo "sim_gate: $v is not set (configs/real/hosts.env)"; exit 2; }
done
REF="$STEP/reference"
[ -d "$REF" ] || { echo "sim_gate: $REF missing (run scripts/real/plan_task.py first)"; exit 2; }
NAME="$(ls "$REF" | head -1)"
FRAMES="$(grep -m1 -oE 'Total timesteps: [0-9]+' "$REF/$NAME/metadata.txt" | grep -oE '[0-9]+')"
PLAY_S=$(( FRAMES / 50 + 4 ))
SLACK="${AH_SIM_SLACK_M:-0.03}"   # gantry rope slack once the feet carry the robot (lab gantry: ~3 cm)
AFTER="${AH_SIM_SLACK_AFTER_START:-1}"; SLACK_FLAG=""; [ "$AFTER" = 1 ] && SLACK_FLAG="--slack-on-trigger"
STREAM="${AH_SIM_STREAM:-0}"; ZP="${AH_SIM_ZMQ_PORT:-$((20000 + $$ % 10000))}"
K="$(basename "$STEP" | sed -n 's/^step\([0-9][0-9]*\)$/\1/p')"; WALKS=()
if [ "${AH_SIM_WALK:-1}" = 1 ] && [ -n "$K" ]; then
  for j in $(seq 0 $((K - 1))); do [ -f "$STEP/../step$j/walk.json" ] && WALKS+=("$(cd "$STEP/../step$j" && pwd)/walk.json"); done
fi
WALK=0; [ ${#WALKS[@]} -gt 0 ] && { WALK=1; STREAM=1; }
# AH_SIM_FREE=1: the WALK=1 procedure without a planner walk (band released, stream --manager): for whole-body clips that
# step or crouch on their own (a fixed band would hold the pelvis in place)
[ "${AH_SIM_FREE:-0}" = 1 ] && { WALK=1; STREAM=1; }
INPUT="--input-type keyboard"; [ "$STREAM" = 1 ] && INPUT="--input-type zmq --zmq-port $ZP"
[ "$WALK" = 1 ] && INPUT="--input-type zmq_manager --zmq-port $ZP"
INIT_FLAG=""; [ "${AH_INIT_FROM_REF:-0}" = 1 ] && INIT_FLAG="--init-pose-from-reference"   # needs the init-pose patch
if [ -z "${AH_SIM_GPU:-}" ]; then
  AH_SIM_GPU="$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits \
    | awk -F', ' '$2 < 5 && $3 < 2000 {print $1; exit}')"
fi
[ -n "$AH_SIM_GPU" ] || { echo "sim_gate: no GPU under 5 % utilisation and 2000 MiB; set AH_SIM_GPU"; exit 3; }
FIRST="${AH_SIM_CORES%%-*}"; LAST="${AH_SIM_CORES##*-}"
SIM_CORE="$FIRST"; DEP_CORES="$((FIRST + 1))-$LAST"
L="$STEP/sim_gate"; rm -rf "$L"; mkdir -p "$L/deploy"
# Opt-in (HD-05): hands mounted (gripper.enabled in configs/real/g1_real.yaml) -> hand_mass.json is written and the sim
# puts the Inspire hands' mass on the wrists (sim/inspire_hand_mass.py). Not mounted: no file, no flag, sim as before.
HAND_FLAG=""
PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}" "$AH_PY" -m agentic_humanoids.real.hand_model --sim-payload "$L/hand_mass.json" \
  || { echo "GATE FAIL hand mass for the sim could not be prepared"; exit 2; }
[ -f "$L/hand_mass.json" ] && HAND_FLAG="--hand-mass $L/hand_mass.json"
S="ah_gate_$$"
T1="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1"
echo "sim_gate: $REF/$NAME ($FRAMES frames, stream=$STREAM, walks=${#WALKS[@]}), GPU $AH_SIM_GPU, sim core $SIM_CORE, deploy cores $DEP_CORES, logs $L"
cleanup() { tmux kill-session -t "$S" 2>/dev/null; }
trap cleanup EXIT
tmux new-session -d -s "$S" -n sim -x 200 -y 50
tmux send-keys -t "$S:sim" "cd $AH_GR00T_WBC_DIR && $T1 MUJOCO_GL=egl taskset -c $SIM_CORE $AH_SIM_PY $HERE/sim/headless_sim.py --band-trigger $L/release_band --interface lo --print-every 5 --stand-z 0.70 --slack-m $SLACK $SLACK_FLAG $HAND_FLAG --state-log $L/state.csv > $L/sim.log 2>&1" Enter
for i in $(seq 60); do grep -q "\[sim\] t=" "$L/sim.log" 2>/dev/null && break; sleep 1; done
touch "$L/release_band.lower"
for i in $(seq 60); do grep -q "band lowered" "$L/sim.log" 2>/dev/null && break; sleep 1; done
grep -q "band lowered" "$L/sim.log" || { echo "GATE FAIL sim did not start (see $L/sim.log)"; exit 1; }
tmux new-window -t "$S" -n deploy
tmux send-keys -t "$S:deploy" "cd $AH_SONIC_DEPLOY_DIR && source $AH_DEPLOY_ENV_SH && $T1 CUDA_VISIBLE_DEVICES=$AH_SIM_GPU taskset -c $DEP_CORES ./target/release/g1_deploy_onnx_ref lo policy/release/model_decoder.onnx $REF/ --obs-config policy/release/observation_config.yaml --encoder-file policy/release/model_encoder.onnx --planner-file planner/target_vel/V2/planner_sonic.onnx $INPUT --output-type zmq --disable-crc-check --soft-stop-seconds 3 $INIT_FLAG --enable-csv-logs --logs-dir $L/deploy > $L/deploy.log 2>&1" Enter
for i in $(seq 120); do grep -q "Init Done" "$L/deploy.log" 2>/dev/null && break; sleep 1; done
grep -q "Init Done" "$L/deploy.log" || { echo "GATE FAIL deploy did not initialise (see $L/deploy.log)"; exit 1; }
if [ "$WALK" = 1 ]; then                                       # zmq_manager: start over ZMQ, then free the robot
  sleep 2; "$AH_SIM_PY" "$HERE/robot/sonic_planner.py" start --port "$ZP" > "$L/planner.log" 2>&1; sleep 4
  touch "$L/release_band"
  for i in $(seq 20); do grep -q "band released" "$L/sim.log" 2>/dev/null && break; sleep 1; done; sleep 3
  AFTER=0
else
  sleep 2; tmux send-keys -t "$S:deploy" "]"; sleep 4
fi
if [ "$AFTER" = 1 ]; then                                      # slack only now that the policy holds the robot
  touch "$L/release_band.slack"
  for i in $(seq 20); do grep -q "slack added" "$L/sim.log" 2>/dev/null && break; sleep 1; done; sleep 3
fi
SV=(); [ -f "$REF/$NAME/servo.json" ] && SV=(--servo "$REF/$NAME/servo.json" --servo-iface lo --servo-log "$L/servo_log.json")  # reach servo, as on the robot
if [ "$WALK" = 1 ]; then                                       # stand, walk, then stream the planned press
  sleep "${AH_SIM_STAND_S:-10}"
  W0=$(wc -l < "$L/sim.log")
  ODOM=(); [ "${AH_SIM_WALK_ODOM:-1}" = 1 ] && ODOM=(--odom-iface lo --log "$L/odom.json")  # closed loop, as on the robot
  [ ${#WALKS[@]} -gt 0 ] && { "$AH_SIM_PY" "$HERE/robot/sonic_planner.py" walk "${WALKS[@]}" --port "$ZP" "${ODOM[@]}" >> "$L/planner.log" 2>&1; sleep 1; }
  W1=$(wc -l < "$L/sim.log"); echo "$W0 $W1" > "$L/walk_window"; printf '%s\n' "${WALKS[@]}" > "$L/walk_files"
  A=$(wc -l < "$L/sim.log"); date +%s.%N > "$L/play_t0"
  "$AH_SIM_PY" "$HERE/robot/stream_motion.py" "$REF/$NAME" --port "$ZP" --manager "${SV[@]}" > "$L/stream.log" 2>&1; sleep "$PLAY_S"
elif [ "$STREAM" = 1 ]; then                                   # stand, then stream the planned motion into it
  sleep "${AH_SIM_STAND_S:-10}"; tmux send-keys -t "$S:deploy" Enter; sleep 1
  A=$(wc -l < "$L/sim.log"); date +%s.%N > "$L/play_t0"
  "$AH_SIM_PY" "$HERE/robot/stream_motion.py" "$REF/$NAME" --port "$ZP" "${SV[@]}" > "$L/stream.log" 2>&1; sleep "$PLAY_S"
else
  A=$(wc -l < "$L/sim.log"); date +%s.%N > "$L/play_t0"; tmux send-keys -t "$S:deploy" "t"; sleep "$PLAY_S"
fi
B=$(wc -l < "$L/sim.log"); echo "$A $B" > "$L/sim_window"   # sim.log lines printed while the motion played
tmux send-keys -t "$S:deploy" C-c; sleep 6
cleanup; trap - EXIT
cd "$REPO" && "$AH_PY" "$HERE/sim_gate_eval.py" "$STEP"
