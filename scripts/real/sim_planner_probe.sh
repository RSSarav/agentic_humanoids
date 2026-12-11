#!/usr/bin/env bash
# MuJoCo sim2sim probe of the SONIC planner moves the task loop uses for explore: turn in place, squat (look lower) with
# the detached holder, release (stand), and a walk after a turn (does it walk along the NEW heading?).
#
# Same procedure as scripts/real/sim_gate.sh in walk mode: headless sim (lowstate on lo), the x86 deploy with
# --input-type zmq_manager, robot/sonic_planner.py start, band released, stand. Then each step runs the robot-side
# sonic_planner.py exactly as the robot runs it (closed loop on rt/lowstate from the sim), and the sim's own pelvis
# (xy, yaw, pelvis_z printed by headless_sim.py) is the ground truth. scripts/real/sim_planner_probe_eval.py reports.
#
# Usage:   scripts/real/sim_planner_probe.sh <out_dir> [reference_dir]
#          reference_dir: any exported reference folder for the deploy to load (not played); default
#          $AH_SONIC_DEPLOY_DIR/reference/example/
# Turns:   AH_PROBE_TOL (deg, default 6), AH_PROBE_MAXCORR (re-aims, default 1)
# Steps:   AH_PROBE_STEPS (default "turn:30 turn:-60 walk:0.3 squat:0.60 hold:6 release turn:45 idle");
#          walk:<dx> forward, walkxy:<dx>,<dy> any direction (robot frame, + left)
#          Stops at the first fall (the sim resets a fallen robot; later steps would be meaningless):
#          AH_PROBE_STOP_ON_FALL=0 runs them anyway. Inspire hand mass on the wrists: AH_SIM_HAND_MASS (default 1).
#          Band release fades over AH_SIM_RELEASE_RAMP_S seconds (default 3; 0 = the instant release).
# Needs:   AH_SONIC_DEPLOY_DIR AH_DEPLOY_ENV_SH AH_GR00T_WBC_DIR AH_SIM_PY AH_SIM_CORES AH_PY (env or configs/real/hosts.env)
# Output:  <out_dir>/{sim.log,deploy.log,planner.log,steps.tsv,step_*.json,probe.json,qpos.npz(+.marks)}; last line
#          "PROBE DONE". Watch it: scripts/real/sim/replay_viewer.py <out_dir> (MuJoCo viewer, on a machine with a display).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
OUT="${1:?usage: sim_planner_probe.sh <out_dir> [reference_dir]}"
[ -f "$REPO/configs/real/hosts.env" ] && while IFS='=' read -r k v; do [ -n "${!k:-}" ] || export "$k=$v"; done < <(grep -E '^AH_[A-Z0-9_]+=' "$REPO/configs/real/hosts.env" | sed 's/ *#.*//')
for v in AH_SONIC_DEPLOY_DIR AH_DEPLOY_ENV_SH AH_GR00T_WBC_DIR AH_SIM_PY AH_SIM_CORES AH_PY; do
  [ -n "${!v:-}" ] || { echo "sim_planner_probe: $v is not set"; exit 2; }
done
REF="${2:-$AH_SONIC_DEPLOY_DIR/reference/example}"
STEPS="${AH_PROBE_STEPS:-turn:30 turn:-60 walk:0.3 squat:0.60 hold:6 release turn:45 idle}"
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"; L="$OUT"; rm -rf "$L"/{sim.log,deploy.log,planner.log,steps.tsv,step_*,deploy,qpos.npz,qpos.npz.marks}; mkdir -p "$L/deploy"
ZP="${AH_SIM_ZMQ_PORT:-$((20000 + $$ % 10000))}"
export AH_PLANNER_STATE="$L/planner_state.json"   # the probe's own facing / holder state (never the robot's)
if [ -z "${AH_SIM_GPU:-}" ]; then
  AH_SIM_GPU="$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 5 && $3 < 2000 {print $1; exit}')"
fi
[ -n "$AH_SIM_GPU" ] || { echo "sim_planner_probe: no idle GPU; set AH_SIM_GPU"; exit 3; }
FIRST="${AH_SIM_CORES%%-*}"; LAST="${AH_SIM_CORES##*-}"; SIM_CORE="$FIRST"; DEP_CORES="$((FIRST + 1))-$LAST"
S="ah_probe_$$"
T1="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1"
PL=("$AH_SIM_PY" "$HERE/robot/sonic_planner.py")
cleanup() {
  [ -f "$AH_PLANNER_STATE" ] && "${PL[@]}" idle --port "$ZP" --connect-wait-s 0.2 >> "$L/planner.log" 2>&1   # stops our holder
  tmux kill-session -t "$S" 2>/dev/null
}
trap cleanup EXIT
# The real G1 carries the Inspire hands (0.88 kg each): their mass on the wrists of the sim's Dex3 model
# (sim/inspire_hand_mass.py; the fingers drawn stay Dex3). AH_SIM_HAND_MASS=0: the upstream Dex3 mass.
HAND_FLAG=""
if [ "${AH_SIM_HAND_MASS:-1}" = 1 ]; then
  PYTHONPATH="$REPO/src" "$AH_PY" -m agentic_humanoids.real.hand_model --sim-payload "$L/hand_mass.json" || exit 2
  [ -f "$L/hand_mass.json" ] && HAND_FLAG="--hand-mass $L/hand_mass.json"
fi
echo "sim_planner_probe: steps [$STEPS], GPU $AH_SIM_GPU, port $ZP, hand mass ${AH_SIM_HAND_MASS:-1}, out $L"
tmux new-session -d -s "$S" -n sim -x 200 -y 50
tmux send-keys -t "$S:sim" "cd $AH_GR00T_WBC_DIR && $T1 MUJOCO_GL=egl taskset -c $SIM_CORE $AH_SIM_PY $HERE/sim/headless_sim.py --band-trigger $L/release_band --interface lo --record $L/qpos.npz $HAND_FLAG --print-every 1 --stand-z 0.70 --slack-m 0.03 --release-ramp-s ${AH_SIM_RELEASE_RAMP_S:-3} > $L/sim.log 2>&1" Enter
for i in $(seq 60); do grep -q "\[sim\] t=" "$L/sim.log" 2>/dev/null && break; sleep 1; done
touch "$L/release_band.lower"
for i in $(seq 60); do grep -q "band lowered" "$L/sim.log" 2>/dev/null && break; sleep 1; done
grep -q "band lowered" "$L/sim.log" || { echo "PROBE FAIL sim did not start (see $L/sim.log)"; exit 1; }
tmux new-window -t "$S" -n deploy
tmux send-keys -t "$S:deploy" "cd $AH_SONIC_DEPLOY_DIR && source $AH_DEPLOY_ENV_SH && $T1 CUDA_VISIBLE_DEVICES=$AH_SIM_GPU taskset -c $DEP_CORES ./target/release/g1_deploy_onnx_ref lo policy/release/model_decoder.onnx $REF/ --obs-config policy/release/observation_config.yaml --encoder-file policy/release/model_encoder.onnx --planner-file planner/target_vel/V2/planner_sonic.onnx --input-type zmq_manager --zmq-port $ZP --output-type zmq --disable-crc-check --soft-stop-seconds 3 --enable-csv-logs --logs-dir $L/deploy > $L/deploy.log 2>&1" Enter
for i in $(seq 120); do grep -q "Init Done" "$L/deploy.log" 2>/dev/null && break; sleep 1; done
grep -q "Init Done" "$L/deploy.log" || { echo "PROBE FAIL deploy did not initialise (see $L/deploy.log)"; exit 1; }
sleep 2; "${PL[@]}" start --port "$ZP" > "$L/planner.log" 2>&1; sleep 4
echo "phase in band: SONIC took control" >> "$L/qpos.npz.marks"
touch "$L/release_band"
echo "phase band fading out (${AH_SIM_RELEASE_RAMP_S:-3} s)" >> "$L/qpos.npz.marks"
for i in $(seq 20); do grep -q "band released" "$L/sim.log" 2>/dev/null && break; sleep 1; done
echo "phase band released: standing" >> "$L/qpos.npz.marks"
sleep "${AH_SIM_STAND_S:-8}"
export AH_PROBE_MARKS="$L/qpos.npz.marks"   # sonic_planner.py marks each command (replay_viewer.py)
if [ "${AH_PROBE_STOP_ON_FALL:-1}" = 1 ] && grep -q "Robot has fallen" "$L/sim.log"; then
  echo "fell standing" >> "$L/qpos.npz.marks"
  echo "PROBE STOP: the robot fell while standing (band release / IDLE), before any step"
  cleanup; trap - EXIT; exit 4
fi
ODOM=(--odom-iface lo)
k=0
for st in $STEPS; do
  name="${st%%:*}"; arg="${st#*:}"; [ "$arg" = "$st" ] && arg=""
  j="$L/step_${k}_${name}.json"; A=$(wc -l < "$L/sim.log")
  echo "== step $k $st" >> "$L/planner.log"; echo "start $k $st" >> "$L/qpos.npz.marks"
  case "$name" in
    turn)    printf '{"kind":"turn","turn_deg":%s,"mode":0,"heartbeat_hz":20,"step_deg":30,"closed_loop":{"tol_deg":%s,"settle_s":1.0,"still_deg_s":3,"step_max_s":5,"min_correction_deg":6,"max_corrections":%s}}\n' "$arg" "${AH_PROBE_TOL:-6}" "${AH_PROBE_MAXCORR:-1}" > "$j"
             "${PL[@]}" walk "$j" --port "$ZP" "${ODOM[@]}" --log "$L/step_${k}_log.json" >> "$L/planner.log" 2>&1 ;;
    walk)    PYTHONPATH="$REPO/src" "$AH_PY" -c "import json,sys; from agentic_humanoids.orchestrator.walk import load_walk_config, plan_walk; c=load_walk_config(); g=c.goal_xy_m; json.dump(plan_walk([g[0]+float(sys.argv[1]), g[1], 0.0], c), open(sys.argv[2],'w'))" "$arg" "$j"
             "${PL[@]}" walk "$j" --port "$ZP" "${ODOM[@]}" --log "$L/step_${k}_log.json" >> "$L/planner.log" 2>&1 ;;
    walkxy)  PYTHONPATH="$REPO/src" "$AH_PY" -c "import json,sys; from agentic_humanoids.orchestrator.walk import load_walk_config, plan_walk; c=load_walk_config(); g=c.goal_xy_m; dx,dy=map(float,sys.argv[1].split(',')); json.dump(plan_walk([g[0]+dx, g[1]+dy, 0.0], c), open(sys.argv[2],'w'))" "$arg" "$j"
             "${PL[@]}" walk "$j" --port "$ZP" "${ODOM[@]}" --log "$L/step_${k}_log.json" >> "$L/planner.log" 2>&1 ;;
    squat)   printf '{"kind":"posture","posture":"squat","height_m":%s,"mode":4,"transition_s":3.0,"hold_max_s":120,"heartbeat_hz":20}\n' "$arg" > "$j"
             "${PL[@]}" walk "$j" --port "$ZP" "${ODOM[@]}" --log "$L/step_${k}_log.json" >> "$L/planner.log" 2>&1 ;;
    stand)   printf '{"kind":"posture","posture":"stand","transition_s":3.0,"heartbeat_hz":20}\n' > "$j"
             "${PL[@]}" walk "$j" --port "$ZP" "${ODOM[@]}" --log "$L/step_${k}_log.json" >> "$L/planner.log" 2>&1 ;;
    hold)    sleep "$arg" ;;
    release) "${PL[@]}" release --port "$ZP" >> "$L/planner.log" 2>&1 ;;
    idle)    "${PL[@]}" idle --port "$ZP" >> "$L/planner.log" 2>&1 ;;
    *)       echo "unknown step $st" >> "$L/planner.log" ;;
  esac
  sleep 2
  echo "end $k $st" >> "$L/qpos.npz.marks"
  B=$(wc -l < "$L/sim.log"); printf '%s\t%s\t%s\t%s\t%s\n' "$k" "$name" "$arg" "$A" "$B" >> "$L/steps.tsv"
  k=$((k + 1))
  # The sim resets a fallen robot (pelvis below 0.2 m) to its start pose; later steps would run on that, not on the
  # walk being tested. AH_PROBE_STOP_ON_FALL=0 keeps going anyway.
  if [ "${AH_PROBE_STOP_ON_FALL:-1}" = 1 ] && sed -n "${A},${B}p" "$L/sim.log" | grep -q "Robot has fallen"; then
    echo "fell $((k - 1)) $st" >> "$L/qpos.npz.marks"
    echo "PROBE STOP: the robot fell in step $((k - 1)) ($st); later steps skipped (AH_PROBE_STOP_ON_FALL=0 runs them)"
    break
  fi
done
cleanup; trap - EXIT
"$AH_PY" "$HERE/sim_planner_probe_eval.py" "$L"
echo "PROBE DONE"
