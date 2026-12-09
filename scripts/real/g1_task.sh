#!/usr/bin/env bash
# Workstation orchestrator for the real G1: language instruction -> capture (robot) -> plan + sim gate (planning
# machine with an NVIDIA GPU) -> reference folder on the robot. It NEVER starts the controller: the last step prints the command you run yourself
# on the robot (gantry, E-stop in hand). Full walkthrough: docs/real_robot.md.
#
#   scripts/real/g1_task.sh check                       # reachability + everything each machine needs
#   scripts/real/g1_task.sh setup                       # sync repo to the server, build the bank, install robot tools
#   scripts/real/g1_task.sh capture [run]               # robot: RGB-D + lowstate -> server + runs/real/<run>/ here
#   scripts/real/g1_task.sh plan <run> "<instruction>"  # server: API-3 -> API-1 bank_only -> export -> sim gate
#   scripts/real/g1_task.sh push <run>                  # copy the checked folder to the robot, print the run command
#   scripts/real/g1_task.sh go "<instruction>"          # capture + plan + push in one go
#   scripts/real/g1_task.sh synthetic "<instruction>"   # plan + gate on a rendered test scene (no robot needed)
#   AH_SKIP_GATE=1 scripts/real/g1_task.sh go "..."     # any command without the sim gate (plan skips it, push allows it)
#   scripts/real/g1_task.sh review <run> [robot_log_dir] # after a run on the robot: fetch its logs, check the press
#   scripts/real/g1_task.sh view <run>                  # (re)build runs/real/<run>/viewer.html here (plan/review do it too)
#   scripts/real/g1_task.sh stream <run>                # play a pushed plan in a running STREAM=1 controller (from the stand)
# Walking (controller started with WALK=1 bash run_real.sh; docs/real_robot.md "Walking"):
#   scripts/real/g1_task.sh start                       # start the WALK=1 controller over ZMQ (it stands; replaces "]")
#   AH_WALK=1 scripts/real/g1_task.sh go "<instruction>" # plan with walk_to allowed (out-of-reach object: walk first)
#   scripts/real/g1_task.sh run <run>                   # walk if the plan says so, re-plan from the new stance, press
# Inspire hands (parallel jaw; configs/real/g1_real.yaml gripper:):
#   scripts/real/g1_task.sh gripper <left|right|both> <status|open|close|width W>   # status is read-only
# A pick plan has a hand schedule (<step>/hand_schedule.json): push copies it to the robot, stream / run set the hands
# and fire its actions during the motion, review also checks them (scripts/real/g1_hands.sh; a press is unchanged).
# Hand skills (docs/hand_skills.md): a plan's close_hand / open_hand steps are run by run / stream, before or after its
# motion, or alone when the plan has no motion (then: push, run, review; no controller needed). By hand:
#   scripts/real/g1_task.sh hand <list | grasp --type T --hand H | release --hand H>   # grasp / release ask for yes
#
# Hosts and paths: configs/real/hosts.env (template configs/real/hosts.example.env). The robot side only reads
# sensors (scripts/real/robot/capture.sh) and receives files under AH_ROBOT_DIR; nothing else on the robot is touched.
# Planning machine: AH_SERVER=user@host (a GPU server, over ssh) or AH_SERVER=local (this computer has the GPU and the
# environments; the "server" steps then run here, in AH_SERVER_REPO, which defaults to this repository).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
HOSTS="$REPO/configs/real/hosts.env"
[ -f "$HOSTS" ] || { echo "missing $HOSTS (copy configs/real/hosts.example.env and fill it in)"; exit 2; }
while IFS='=' read -r k v; do [ -n "${!k:-}" ] || export "$k=$v"; done < <(grep -E '^AH_[A-Z0-9_]+=' "$HOSTS" | sed 's/ *#.*//')  # env vars win
SSH=(ssh -o ConnectTimeout=10 -o BatchMode=yes)
SCP=(scp -q -o ConnectTimeout=10 -o BatchMode=yes)
robot() { "${SSH[@]}" "$AH_ROBOT" "$@"; }
LOCAL=0; [ "${AH_SERVER:-}" = local ] && LOCAL=1
if [ $LOCAL = 1 ]; then
  AH_SERVER_REPO="$(cd "${AH_SERVER_REPO:-$REPO}" 2>/dev/null && pwd || echo "${AH_SERVER_REPO:-$REPO}")"
  server() { bash -c "$*"; }                  # the planning machine is this computer
  sv() { echo "$1"; }                         # a planning-machine path as an scp argument
else
  server() { "${SSH[@]}" "$AH_SERVER" "$@"; }
  sv() { echo "$AH_SERVER:$1"; }
fi
SAME=0; [ $LOCAL = 1 ] && [ "$AH_SERVER_REPO" = "$REPO" ] && SAME=1   # planning copy = this checkout
fetch() {  # fetch <planning-machine file>... <local dir>: copy results back here (nothing to do when SAME=1)
  [ $SAME = 1 ] && return 0
  local n=$#; local dst="${!n}"; local args=(); local i=1
  for a in "$@"; do [ $i -lt $n ] && args+=("$(sv "$a")"); i=$((i + 1)); done
  "${SCP[@]}" "${args[@]}" "$dst"
}
SPY="cd $AH_SERVER_REPO && OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $AH_PY"
TOOLS="$AH_ROBOT_DIR/ah_tools"

cmd_check() {
  local ok=1
  echo "== planning machine $AH_SERVER (repo copy $AH_SERVER_REPO)"
  if server true; then
    server "test -x $AH_PY && echo '  repo python ok' || echo '  MISSING AH_PY'; \
            test -f $AH_SERVER_REPO/runs/motiongen/bank/dc_real_v1/index.json && echo '  bank dc_real_v1 ok' || echo '  bank missing (run setup)'; \
            test -x $AH_SONIC_DEPLOY_DIR/target/release/g1_deploy_onnx_ref && echo '  x86 deploy binary ok' || echo '  MISSING deploy binary'; \
            test -f $AH_SONIC_DEPLOY_DIR/reference/convert_motions.py && echo '  convert_motions.py ok' || echo '  MISSING convert_motions.py'; \
            test -x $AH_SIM_PY && echo '  sim python ok' || echo '  MISSING AH_SIM_PY'; \
            grep -qa HistoryPad $AH_SONIC_DEPLOY_DIR/target/release/g1_deploy_onnx_ref 2>/dev/null && echo '  x86 deploy history-pad patch ok' \
              || echo '  x86 deploy without the history-pad patch (sim gate shows the jolt at ])'"
  else ok=0; echo "  UNREACHABLE"; fi
  echo "== robot $AH_ROBOT"
  if robot true; then
    robot "test -x $AH_ROBOT_DEPLOY_DIR/target/release/g1_deploy_onnx_ref && grep -qa SoftStop $AH_ROBOT_DEPLOY_DIR/target/release/g1_deploy_onnx_ref \
             && echo '  deploy binary with soft stop ok' || echo '  deploy binary missing or without the soft-stop patch'; \
           grep -qa HistoryPad $AH_ROBOT_DEPLOY_DIR/target/release/g1_deploy_onnx_ref 2>/dev/null && echo '  history-pad patch ok' \
             || echo '  deploy binary without the history-pad patch (jolt at ]; see docs/real_robot.md)'; \
           test -f $AH_ROBOT_DIR/run_real.sh && echo '  run_real.sh ok' || echo '  run_real.sh missing (run setup)'; \
           test -f $TOOLS/capture.sh && echo '  capture tools ok' || echo '  capture tools missing (run setup)'; \
           test -x $AH_ROBOT_SIM_PY && echo '  unitree_sdk2py python ok' || echo '  MISSING AH_ROBOT_SIM_PY'; \
           ip -4 -o addr show $AH_ROBOT_IFACE >/dev/null 2>&1 && echo '  interface $AH_ROBOT_IFACE ok' || echo '  interface $AH_ROBOT_IFACE missing'; \
           curl -s -m 2 -o /dev/null $AH_ROBOT_CAM_URL/ && echo '  cam_stream serving' || echo '  cam_stream not running (capture opens the camera itself)'; \
           pgrep -x g1_deploy_onnx_ >/dev/null && echo '  NOTE: a g1_deploy process is running' || true"
  else ok=0; echo "  UNREACHABLE (robot network cable / address?)"; fi
  [ $ok = 1 ]
}

cmd_setup() {
  local ex=(--exclude .git --exclude __pycache__ --exclude runs --exclude logs --exclude .envs --exclude assets
            --exclude submodules --exclude internal --exclude .tmp)
  if [ $SAME = 1 ]; then
    echo "== planning machine is this checkout ($REPO): nothing to sync"
  elif [ $LOCAL = 1 ]; then
    echo "== sync repo -> $AH_SERVER_REPO"; mkdir -p "$AH_SERVER_REPO"; rsync -a "${ex[@]}" "$REPO/" "$AH_SERVER_REPO/"
  else
    echo "== sync repo -> $AH_SERVER:$AH_SERVER_REPO"; rsync -a "${ex[@]}" -e "${SSH[*]}" "$REPO/" "$AH_SERVER:$AH_SERVER_REPO/"
  fi
  if server "test -f $AH_SERVER_REPO/runs/motiongen/bank/dc_real_v1/index.json"; then
    echo "== bank dc_real_v1 present"
  else
    echo "== building bank dc_real_v1 from DreamControl's released real-robot presses (~1 min)"
    server "cd $AH_SERVER_REPO && JAX_PLATFORMS=cpu $AH_DC_PYTHON scripts/real/build_dc_stand_bank.py dump --dc-dir $AH_DC_DIR --out runs/real/dc_real2_npz && \
            $SPY scripts/real/build_dc_stand_bank.py build --npz-dir runs/real/dc_real2_npz"
  fi
  echo "== robot tools -> $AH_ROBOT:$TOOLS"
  robot "mkdir -p $TOOLS $AH_ROBOT_DIR/logs/ah_capture"
  "${SCP[@]}" "$HERE"/robot/capture.sh "$HERE"/robot/capture_lowstate.py "$HERE"/robot/capture_rgbd.py \
              "$HERE"/robot/cam_stream.py "$HERE"/robot/stream_motion.py "$HERE"/robot/sonic_planner.py "$REPO"/src/agentic_humanoids/real/leg_odometry.py "$REPO"/src/agentic_humanoids/real/gripper.py "$HERE"/deploy_patches/*.py "$HERE"/deploy_patches/apply_all.sh "$AH_ROBOT:$TOOLS/"
  "${SCP[@]}" "$HERE"/robot/inspire_hand.py "$HERE"/robot/hand_run.py "$HERE"/robot/hand_skill.py "$AH_ROBOT:$TOOLS/"  # hands (g1_hands.sh)
  if robot "test -f $AH_ROBOT_DIR/run_real.sh"; then
    echo "   run_real.sh already on the robot (left as is; repo copy: scripts/real/robot/run_real.sh)"
  else
    "${SCP[@]}" "$HERE/robot/run_real.sh" "$AH_ROBOT:$AH_ROBOT_DIR/run_real.sh"; echo "   installed run_real.sh"
  fi
}

cmd_capture() {
  local run="${1:-$(date +%Y%m%d_%H%M%S)}"
  local rdir="$AH_ROBOT_DIR/logs/ah_capture/$run"
  echo "== capture on the robot -> $rdir (read-only: camera + rt/lowstate)"
  robot "AH_ROBOT_IFACE=$AH_ROBOT_IFACE AH_ROBOT_SIM_PY=$AH_ROBOT_SIM_PY AH_ROBOT_CYCLONEDDS_HOME=$AH_ROBOT_CYCLONEDDS_HOME \
         AH_ROBOT_CAM_URL=${AH_ROBOT_CAM_URL:-} bash $TOOLS/capture.sh $rdir"
  server "mkdir -p $AH_SERVER_REPO/runs/real/$run"
  "${SCP[@]}" -3 "$AH_ROBOT:$rdir/rgbd.npz" "$AH_ROBOT:$rdir/lowstate.npz" "$(sv "$AH_SERVER_REPO/runs/real/$run/")"
  mkdir -p "$REPO/runs/real/$run"
  fetch "$AH_SERVER_REPO/runs/real/$run/rgbd.npz" "$AH_SERVER_REPO/runs/real/$run/lowstate.npz" "$REPO/runs/real/$run/"
  echo "RUN $run"
}

_gate_enabled() {  # AH_SKIP_GATE=1: skip the sim gate for this command only (config sim_gate.enabled stays as is)
  [ "${AH_SKIP_GATE:-0}" = 1 ] && { echo False; return; }
  server "$SPY -c 'import sys; sys.path.insert(0, \"src\"); from agentic_humanoids.real.config import load_real_config as l; print(l().sim_gate.enabled)'"
}

_press_step() {  # step folder of the plan's press (step0, or step1 after a walk_to step)
  server "cd $AH_SERVER_REPO && $AH_PY -c 'import json; print(json.load(open(\"runs/real/$1/summary.json\")).get(\"press_step\") or \"step0\")'" 2>/dev/null || echo step0
}

cmd_view() {  # build the run viewer on the planning machine and copy it here (never fails the caller)
  local run="${1:?run}"
  server "$SPY scripts/real/make_viewer.py runs/real/$run" | tail -2 || true
  mkdir -p "$REPO/runs/real/$run"
  fetch "$AH_SERVER_REPO/runs/real/$run/viewer.html" "$REPO/runs/real/$run/" 2>/dev/null || true
  [ -f "$REPO/runs/real/$run/viewer.html" ] && echo "VIEWER (open here): runs/real/$run/viewer.html" || echo "viewer not written"
}

cmd_plan() {
  local run="${1:?run}" instr="${2:?instruction}" rc=0 extra=""
  [ "$run" = "synthetic" ] && extra="--synthetic" || extra="--rgbd runs/real/$run/rgbd.npz --lowstate runs/real/$run/lowstate.npz"
  [ "${AH_WALK:-0}" = 1 ] && extra="$extra --walk"
  echo "== plan on the planning machine: \"$instr\""
  server "$SPY scripts/real/plan_task.py --instruction $(printf %q "$instr") $extra --out runs/real/$run" || rc=$?
  mkdir -p "$REPO/runs/real/$run"
  fetch "$AH_SERVER_REPO/runs/real/$run/summary.json" "$AH_SERVER_REPO/runs/real/$run/perception_check.png" \
        "$REPO/runs/real/$run/" 2>/dev/null || true
  echo "check image (here): runs/real/$run/perception_check.png"
  [ $rc = 0 ] || { cmd_view "$run"; echo "PLAN NOT READY (see runs/real/$run/summary.json)"; return 1; }
  _hand_only_plan "$run" && { cmd_view "$run"; return 0; }  # hand steps and no motion: nothing to gate (g1_hands.sh)
  if [ "$(_gate_enabled)" = "True" ]; then
    local ps; ps="$(_press_step "$run")"
    echo "== sim gate (MuJoCo sim2sim with the deploy binary, ~1-2 min; $ps)"
    server "cd $AH_SERVER_REPO && AH_SIM_STREAM=${AH_SIM_STREAM:-1} bash scripts/real/sim_gate.sh runs/real/$run/$ps" | grep -vE "^\s*$" | tail -5 || rc=$?
    fetch "$AH_SERVER_REPO/runs/real/$run/$ps/sim_gate/gate.json" "$REPO/runs/real/$run/" 2>/dev/null || true
    cmd_view "$run"
    [ $rc = 0 ] || { echo "GATE did not pass (runs/real/$run/gate.json): run the same plan command once more; twice: move the box"; return 1; }
  else
    cmd_view "$run"
  fi
}

cmd_push() {
  local run="${1:?run}"
  if _hand_only_plan "$run"; then _push_hand_only "$run"; return; fi  # no motion to copy (g1_hands.sh)
  local src="$AH_SERVER_REPO/runs/real/$run/$(_press_step "$run")"
  server "$SPY - <<EOF
import json, sys
from pathlib import Path
sys.path.insert(0, 'src')
from agentic_humanoids.real.config import load_real_config
s = json.loads(Path('runs/real/$run/summary.json').read_text())
if not s.get('ready'):
    sys.exit('plan not ready: ' + '; '.join(s.get('errors') or s.get('robot_problems') or ['see summary.json']))
g = Path('$src/sim_gate/gate.json')
if load_real_config().sim_gate.enabled and '${AH_SKIP_GATE:-0}' != '1' and not (g.exists() and json.loads(g.read_text())['passed']):
    sys.exit('sim gate did not pass: ' + (str(json.loads(g.read_text())['failures']) if g.exists() else 'not run'))
EOF"
  _push_hands "$run" "$src" || return 1  # a pick: its hand schedule goes to the robot first (g1_hands.sh)
  local name; name="$(server "ls $src/reference | head -1")"
  local dst="$AH_ROBOT_DEPLOY_DIR/reference/ah_$run"
  robot "mkdir -p $dst/$name"
  "${SCP[@]}" -3 "$(sv "$src/reference/$name")"/* "$AH_ROBOT:$dst/$name/"
  robot "test -f $dst/$name/joint_pos.csv" || { echo "copy to the robot failed"; return 1; }
  local w walks; walks="$(server "ls $AH_SERVER_REPO/runs/real/$run/step*/walk.json 2>/dev/null" || true)"
  if [ -n "$walks" ]; then  # walk plans go next to the run, not into the deploy's motion folder
    robot "rm -rf $AH_ROBOT_DIR/logs/ah_walk/$run && mkdir -p $AH_ROBOT_DIR/logs/ah_walk/$run"
    for w in $walks; do
      "${SCP[@]}" -3 "$(sv "$w")" "$AH_ROBOT:$AH_ROBOT_DIR/logs/ah_walk/$run/$(basename "$(dirname "$w")").json"
    done
    echo "walk plan(s) on the robot: $AH_ROBOT_DIR/logs/ah_walk/$run/ (played by: scripts/real/g1_task.sh run $run)"
  fi
  cat <<EOF

READY on the robot: $dst/$name
Run it yourself (docs/real_robot.md, stage R3), E-stop in hand, rope carrying the robot with the soles just touching:
  ssh $AH_ROBOT
  MOTION_DIR=reference/ah_$run/ bash $AH_ROBOT_DIR/run_real.sh
  -> type yes, wait for "Init Done", press ]; wait 3-4 s; lower the rope ~3 cm; wait until still; press T (plays once)
  -> when it stands still again: raise the rope, Ctrl-C (3 s soft stop)
Or, if the robot is already standing in a STREAM=1 controller (plan while standing): press Enter in the controller
terminal (streaming on), then here:  scripts/real/g1_task.sh stream $run
Or, in a WALK=1 controller (started with: scripts/real/g1_task.sh start):  scripts/real/g1_task.sh run $run
Afterwards: scripts/real/g1_task.sh review $run
EOF
  _push_hands_note "$run" "$src"
}

_walk_mode() {  # the running controller takes ZMQ manager input (WALK=1 bash run_real.sh), else explain and fail
  robot "ps -C g1_deploy_onnx_ -o args= | grep -q -- '--input-type zmq_manager'" && return 0
  echo "the controller on the robot is not in walk mode (it was not started with WALK=1): walk commands would be ignored."
  echo "On the robot: Ctrl-C the controller (gantry holding), then: cd $AH_ROBOT_DIR && WALK=1 bash run_real.sh"
  return 1
}

_press_hand() {  # gripper.enabled (Inspire hands mounted): close the pressing hand first; the plan aims the closed hand
  local on; on="$(server "$SPY -c 'import sys; sys.path.insert(0, \"src\"); from agentic_humanoids.real.config import load_real_config as l; g = l().gripper; print(g.enabled, g.table_check_arms[0])'")"
  [ "${on%% *}" = True ] || return 0
  echo "== closing the ${on##* } hand for the press (gripper.enabled)"
  cmd_gripper "${on##* }" close || { echo "could not close the ${on##* } hand: not pressing (the plan aims the closed hand)"; return 1; }
}

. "$HERE/g1_hands.sh"  # the hands of a plan (schedule, hand steps) and the hand command

cmd_gripper() {  # Inspire hands as parallel jaws (real.gripper); open/close/width move the fingers
  local hand="${1:?left|right|both}" what="${2:?status|open|close|width}" val="${3:-}"
  local js; js="$(server "$SPY -c 'import sys, json; sys.path.insert(0, \"src\"); from agentic_humanoids.real.config import load_real_config as l; print(json.dumps(l().gripper.robot_json()))'")" || js=""
  if [ -n "$js" ]; then echo "$js" | robot "cat > $TOOLS/gripper.json.new && mv $TOOLS/gripper.json.new $TOOLS/gripper.json"
  else echo "(could not read the gripper config on the planning machine: using the robot's last gripper.json / built-in defaults)"; fi
  robot "test -s $TOOLS/gripper.json && C=--config\ $TOOLS/gripper.json; python3 $TOOLS/gripper.py $what $val --hand $hand \$C"
}

cmd_start() {  # WALK=1 controller (--input-type zmq_manager): start control over ZMQ; the robot stands (planner IDLE)
  robot "pgrep -x g1_deploy_onnx_ >/dev/null" || { echo "no controller running on the robot (WALK=1 bash run_real.sh)"; return 1; }
  _walk_mode || return 1
  read -r -p "Start the WALK=1 controller (the robot goes to standing under the policy, like ]). E-stop in hand? Type 'yes': " ok
  [ "$ok" = "yes" ] || { echo "not started"; return 1; }
  robot "python3 $TOOLS/sonic_planner.py start --port ${AH_ROBOT_ZMQ_PORT:-5556}"
}

cmd_run() {  # WALK=1 controller: walk (if planned) -> capture + plan again from the new stance -> stream the press
  local run="${1:?run}" depth="${AH_RUN_DEPTH:-0}" port="${AH_ROBOT_ZMQ_PORT:-5556}"
  local dst="$AH_ROBOT_DEPLOY_DIR/reference/ah_$run" wdir="$AH_ROBOT_DIR/logs/ah_walk/$run" name walks
  if _hand_only_run "$run"; then _run_hand_steps "$run"; return; fi  # hand steps and no motion (g1_hands.sh)
  robot "pgrep -x g1_deploy_onnx_ >/dev/null" || { echo "no controller running (WALK=1 bash run_real.sh, then g1_task.sh start)"; return 1; }
  name="$(robot "ls $dst 2>/dev/null | head -1")"
  walks="$(robot "ls $wdir/*.json 2>/dev/null" || true)"
  if [ -z "$walks" ]; then
    [ -n "$name" ] || { echo "no $dst on the robot (run: scripts/real/g1_task.sh push $run)"; return 1; }
    echo "== no walk in plan $run: streaming the press from where the robot stands"
    if _has_hands "$run"; then _pick_stream "$run" "$dst/$name --port $port --manager"; return; fi
    _press_hand && robot "python3 $TOOLS/stream_motion.py $dst/$name --port $port --manager"
    return
  fi
  _walk_mode || return 1
  echo "== plan $run walks first: $(for w in $walks; do basename "$w"; done | tr '\n' ' ')"
  read -r -p "The robot is about to WALK. Gantry follows it / spotter on the harness, path clear, E-stop in hand? Type 'yes': " ok
  [ "$ok" = "yes" ] || { echo "not walking"; return 1; }
  # closed loop: leg odometry from rt/lowstate stops the walk at the target (AH_WALK_ODOM=0: timed walk)
  if [ "${AH_WALK_ODOM:-1}" = 1 ]; then
    robot "CYCLONEDDS_HOME=$AH_ROBOT_CYCLONEDDS_HOME $AH_ROBOT_SIM_PY $TOOLS/sonic_planner.py walk $(echo $walks) --port $port --odom-iface $AH_ROBOT_IFACE --log $wdir/odom.json"
  else
    robot "python3 $TOOLS/sonic_planner.py walk $(echo $walks) --port $port"
  fi
  if [ "${AH_REPLAN_AFTER_WALK:-1}" != 1 ]; then  # play the press planned from the predicted stance (sim-gated chain)
    echo "== AH_REPLAN_AFTER_WALK=0: streaming the press planned before the walk"
    if _has_hands "$run"; then _pick_stream "$run" "$dst/$name --port $port --manager"; return; fi
    _press_hand && robot "python3 $TOOLS/stream_motion.py $dst/$name --port $port --manager"
    return
  fi
  [ "$depth" -lt 2 ] || { echo "still walking after 2 re-plans: stopping here (robot stands, planner IDLE)"; return 1; }
  local instr new
  instr="$(server "cd $AH_SERVER_REPO && $AH_PY -c 'import json; print(json.load(open(\"runs/real/$run/summary.json\"))[\"instruction\"])'")"
  new="$(date +%Y%m%d_%H%M%S)"
  echo "== walked; re-planning \"$instr\" from the new stance as run $new"
  cmd_capture "$new" && AH_WALK=1 cmd_plan "$new" "$instr" && cmd_push "$new" && AH_RUN_DEPTH=$((depth + 1)) cmd_run "$new"
}

cmd_stream() {  # play a pushed plan in the running STREAM=1 controller: it starts from the stand at once
  local run="${1:?run}" dst="$AH_ROBOT_DEPLOY_DIR/reference/ah_${1}" name
  if _hand_only_run "$run"; then _run_hand_steps "$run"; return; fi  # hand steps and no motion (g1_hands.sh)
  name="$(robot "ls $dst 2>/dev/null | head -1")"
  [ -n "$name" ] || { echo "no $dst on the robot (run: scripts/real/g1_task.sh push $run)"; return 1; }
  robot "pgrep -x g1_deploy_onnx_ >/dev/null" || { echo "no controller running on the robot (STREAM=1 bash run_real.sh)"; return 1; }
  echo "== streaming $dst/$name into the running controller (Enter must have been pressed there: ZMQ STREAMING MODE: ENABLED)"
  if _has_hands "$run"; then _pick_stream "$run" "$dst/$name --port ${AH_ROBOT_ZMQ_PORT:-5556}"; return; fi
  _press_hand && robot "python3 $TOOLS/stream_motion.py $dst/$name --port ${AH_ROBOT_ZMQ_PORT:-5556}"
}

cmd_review() {
  local run="${1:?run}" logs="${2:-}"
  if _hand_only_plan "$run"; then _review_hand_only "$run"; return; fi  # no motion logs to check (g1_hands.sh)
  [ -n "$logs" ] || logs="$(robot "ls -1dt $AH_ROBOT_DIR/logs/real_* 2>/dev/null | head -1")"
  [ -n "$logs" ] || { echo "no run logs under $AH_ROBOT_DIR/logs/real_* on the robot"; return 1; }
  local ps; ps="$(_press_step "$run")"
  local dst="$AH_SERVER_REPO/runs/real/$run/$ps/robot_logs"
  echo "== review: $AH_ROBOT:$logs -> planning machine $dst"
  server "rm -rf $dst && mkdir -p $dst"
  "${SCP[@]}" -3 "$AH_ROBOT:$logs/*.csv" "$(sv "$dst/")"
  local rc=0
  server "$SPY scripts/real/sim_gate_eval.py runs/real/$run/$ps --real-logs runs/real/$run/$ps/robot_logs" || rc=$?
  _review_hands "$run" "$ps" "$dst" || rc=$?  # a pick: fetch the hand log and result, review them (g1_hands.sh)
  cmd_view "$run"
  return $rc
}

case "${1:-}" in
  check) cmd_check ;;
  setup) cmd_setup ;;
  capture) shift; cmd_capture "$@" ;;
  plan) shift; cmd_plan "$@" ;;
  push) shift; cmd_push "$@" ;;
  review) shift; cmd_review "$@" ;;
  view) shift; cmd_view "$@" ;;
  stream) shift; cmd_stream "$@" ;;
  start) cmd_start ;;
  gripper) shift; cmd_gripper "$@" ;;
  hand) shift; _hand_cmd "$@" ;;
  run) shift; cmd_run "$@" ;;
  go) shift; run="$(date +%Y%m%d_%H%M%S)"; cmd_capture "$run" && cmd_plan "$run" "${1:?instruction}" && cmd_push "$run" ;;
  synthetic) shift; cmd_plan synthetic "${1:?instruction}" ;;
  *) sed -n '2,32p' "$0"; exit 2 ;;
esac
