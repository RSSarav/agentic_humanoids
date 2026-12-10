#!/usr/bin/env bash
# Workstation orchestrator for the real G1: language instruction -> capture (robot) -> plan + sim gate (planning
# machine with an NVIDIA GPU) -> reference folder on the robot. It NEVER starts the controller: the last step prints the command you run yourself
# on the robot (gantry, E-stop in hand). Full walkthrough: docs/real_robot.md.
#
#   scripts/real/g1_task.sh check                       # reachability + everything each machine needs
#   scripts/real/g1_task.sh setup                       # sync repo to the server, build the bank, install robot tools
#   scripts/real/g1_task.sh calibrate [--write]         # robot standing still: measure the ankle encoder offsets
#                                                       # (--write: into configs/real/g1_real.yaml + the robot's encoder_offsets.env)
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
#   AH_TWIN=1 scripts/real/g1_task.sh go "<instruction>" # sim twin: subtract the gate's touch error, re-plan, gate again
#                                                        # (SIM's error: the real G1 errs the other way; not for the robot)
#   AH_SERVO=0 ... run|stream                           # press without the reach servo even if the plan has servo.json
#   AH_SERVO=measure ... run|stream                     # reach servo measures and logs only (first runs on the robot)
#   scripts/real/g1_task.sh run <run>                   # walk if the plan says so, re-plan from the new stance, press
# Inspire hands (parallel jaw; configs/real/g1_real.yaml gripper:):
#   scripts/real/g1_task.sh gripper <left|right|both> <status|open|close|width W>   # status is read-only
# Ground pick (DreamControl top grasp, feet planted; walk first if the object is further away):
#   scripts/real/g1_task.sh ground setup | plan --grasp X Y Z | plan --in-place [--hold S] | run <run>
#     ground plan --look [X Y]: capture, find the object (near X Y), plan it; ground run re-checks it by camera after the walk
# Two-hand box pick (DreamControl Bimanual_Pick_real, feet planted; box ~0.25-0.38 m wide, top ~0.6-0.75 m):
#   scripts/real/g1_task.sh bimanual setup | plan --look | plan --in-place | look <run> | run <run>   (after the walk: bend, look, re-plan)
# Chair push (wheeled chair onto a floor marker; SONIC walks, the arms hold the backrest):
#   scripts/real/g1_task.sh chair plan | run <run>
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
           grep -qa JointOffset $AH_ROBOT_DEPLOY_DIR/target/release/g1_deploy_onnx_ref 2>/dev/null && echo '  joint-offset patch ok' \
             || echo '  deploy binary without the joint-offset patch (encoder corrections cannot be applied; docs/real_robot.md 3c)'; \
           grep -q encoder_offsets.env $AH_ROBOT_DIR/run_real.sh 2>/dev/null && echo '  run_real.sh reads encoder_offsets.env' \
             || echo '  run_real.sh predates encoder corrections (run setup)'; \
           test -f $AH_ROBOT_DIR/run_real.sh && echo '  run_real.sh ok' || echo '  run_real.sh missing (run setup)'; \
           test -f $TOOLS/capture.sh && echo '  capture tools ok' || echo '  capture tools missing (run setup)'; \
           test -x $AH_ROBOT_SIM_PY && echo '  unitree_sdk2py python ok' || echo '  MISSING AH_ROBOT_SIM_PY'; \
           ip -4 -o addr show $AH_ROBOT_IFACE >/dev/null 2>&1 && echo '  interface $AH_ROBOT_IFACE ok' || echo '  interface $AH_ROBOT_IFACE missing'; \
           curl -s -m 2 -o /dev/null $AH_ROBOT_CAM_URL/ && echo '  cam_stream serving' || echo '  cam_stream not running (capture opens the camera itself)'; \
           pgrep -x g1_deploy_onnx_ >/dev/null && echo '  NOTE: a g1_deploy process is running' || true"
  else ok=0; echo "  UNREACHABLE (robot network cable / address?)"; fi
  if [ $ok = 1 ]; then
    echo "== encoder corrections"
    local want; want="$(_offsets_env)"
    local have; have="$(robot "cat $AH_ROBOT_DIR/encoder_offsets.env 2>/dev/null" || true)"
    [ "$want" = "$have" ] && echo "  robot encoder_offsets.env matches configs/real/g1_real.yaml" \
      || { ok=0; echo "  robot encoder_offsets.env differs from the config (run setup)"; }
    if robot "pgrep -x g1_deploy_onnx_ >/dev/null"; then
      _encoder_gate || ok=0
    else
      echo "  live check skipped: no controller standing (rerun check with the robot standing to gate on it)"
    fi
  fi
  [ $ok = 1 ]
}

_offsets_env() {  # encoder_offsets.env for the robot, from the planning copy's config
  server "$SPY -c 'import sys; sys.path.insert(0, \"src\"); from agentic_humanoids.real.config import load_real_config as l; from agentic_humanoids.real.encoder_offsets import deploy_env_value as v; c = l(); print(\"# configs/real/g1_real.yaml encoders.offsets_deg\", dict(c.encoders.offsets_deg)); print(\"AH_JOINT_OFFSETS=\" + v(c))'"
}

_standing_lowstates() {  # _standing_lowstates <run> <n>: n raw lowstate captures 3 s apart -> planning copy runs/real/<run>/s<i>/
  local run="$1" n="$2" rdir="$AH_ROBOT_DIR/logs/ah_capture/$1"
  for i in $(seq 1 "$n"); do
    robot "mkdir -p $rdir/s$i && CYCLONEDDS_HOME=$AH_ROBOT_CYCLONEDDS_HOME $AH_ROBOT_SIM_PY $TOOLS/capture_lowstate.py $AH_ROBOT_IFACE $rdir/s$i/lowstate.npz --seconds 1.0"
    server "mkdir -p $AH_SERVER_REPO/runs/real/$run/s$i"
    "${SCP[@]}" -3 "$AH_ROBOT:$rdir/s$i/lowstate.npz" "$(sv "$AH_SERVER_REPO/runs/real/$run/s$i/")"
    if [ "$i" -lt "$n" ]; then sleep 3; fi
  done
}

_encoder_gate() {  # robot standing still under the controller: do the configured offsets make its feet read flat?
  local run="enc_check_$(date +%Y%m%d_%H%M%S)"
  echo "  live check: 3 lowstate samples (robot must stand still, both soles flat)"
  _standing_lowstates "$run" 3
  server "$SPY scripts/real/calibrate_encoders.py runs/real/$run/s1 runs/real/$run/s2 runs/real/$run/s3 --check" | sed 's/^/  /'
  return "${PIPESTATUS[0]}"
}

cmd_calibrate() {  # robot standing still (controller holding the stance): measure the offsets; --write stores them
  local run="enc_cal_$(date +%Y%m%d_%H%M%S)"
  robot "pgrep -x g1_deploy_onnx_ >/dev/null" || { echo "no controller running: start it (bash run_real.sh, then ]) and let the robot stand still"; return 1; }
  echo "== 5 raw lowstate samples, 3 s apart (keep the robot still, both soles flat; rope slack or carrying is fine)"
  _standing_lowstates "$run" 5
  local out; out="$(server "$SPY scripts/real/calibrate_encoders.py runs/real/$run/s1 runs/real/$run/s2 runs/real/$run/s3 runs/real/$run/s4 runs/real/$run/s5")" \
    || { echo "$out"; echo "calibration NOT OK (nothing written)"; return 1; }
  echo "$out"
  [ "${1:-}" = --write ] || { echo "(report only; add --write to store the offsets)"; return 0; }
  local js; js="$(echo "$out" | sed -n 's/.*encoders.offsets_deg: //p' | tail -1)"
  python3 - "$REPO/configs/real/g1_real.yaml" "$js" <<'PY'
import ast, re, sys
path, off = sys.argv[1], ast.literal_eval(sys.argv[2])
s = open(path).read()
block = "encoders:\n  offsets_deg:\n" + "".join(f"    {k}: {v}\n" for k, v in off.items() if v != 0.0)
new, n = re.subn(r"^encoders:\n  offsets_deg:\n(?:    .*\n)*", block, s, flags=re.M)
if not n:
    sys.exit("encoders.offsets_deg block not found in " + path)
open(path, "w").write(new)
print("wrote encoders.offsets_deg into", path)
PY
  [ $SAME = 1 ] || { [ $LOCAL = 1 ] && cp "$REPO/configs/real/g1_real.yaml" "$AH_SERVER_REPO/configs/real/" \
                     || "${SCP[@]}" "$REPO/configs/real/g1_real.yaml" "$AH_SERVER:$AH_SERVER_REPO/configs/real/"; }
  _offsets_env | robot "cat > $AH_ROBOT_DIR/encoder_offsets.env" && echo "wrote $AH_ROBOT:$AH_ROBOT_DIR/encoder_offsets.env"
  echo "Now restart the controller on the robot (gantry carrying, Ctrl-C, then bash run_real.sh): it applies the new offsets."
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
              "$HERE"/robot/cam_stream.py "$HERE"/robot/stream_motion.py "$HERE"/robot/reach_servo.py "$REPO"/src/agentic_humanoids/adapter/g1_kinematics.py "$HERE"/robot/sonic_planner.py "$REPO"/src/agentic_humanoids/real/leg_odometry.py "$REPO"/src/agentic_humanoids/real/gripper.py "$HERE"/deploy_patches/*.py "$HERE"/deploy_patches/apply_all.sh "$AH_ROBOT:$TOOLS/"
  "${SCP[@]}" "$HERE"/robot/inspire_hand.py "$HERE"/robot/hand_run.py "$HERE"/robot/hand_skill.py "$AH_ROBOT:$TOOLS/"  # hands (g1_hands.sh)
  if robot "test -f $AH_ROBOT_DIR/run_real.sh && grep -q encoder_offsets.env $AH_ROBOT_DIR/run_real.sh"; then
    echo "   run_real.sh already on the robot (left as is; repo copy: scripts/real/robot/run_real.sh)"
  elif robot "test -f $AH_ROBOT_DIR/run_real.sh"; then
    local bak="run_real.sh.bak_$(date +%Y%m%d_%H%M%S)"
    robot "cp $AH_ROBOT_DIR/run_real.sh $AH_ROBOT_DIR/$bak"
    "${SCP[@]}" "$HERE/robot/run_real.sh" "$AH_ROBOT:$AH_ROBOT_DIR/run_real.sh"
    echo "   updated run_real.sh (encoder corrections); the previous one is $AH_ROBOT_DIR/$bak"
  else
    "${SCP[@]}" "$HERE/robot/run_real.sh" "$AH_ROBOT:$AH_ROBOT_DIR/run_real.sh"; echo "   installed run_real.sh"
  fi
  _offsets_env | robot "cat > $AH_ROBOT_DIR/encoder_offsets.env" && echo "   encoder_offsets.env (from configs/real/g1_real.yaml encoders)"
  robot "grep -qa JointOffset $AH_ROBOT_DEPLOY_DIR/target/release/g1_deploy_onnx_ref" 2>/dev/null \
    || echo "   NOTE: the robot's deploy binary lacks the joint-offset patch: bash $TOOLS/apply_all.sh $AH_ROBOT_DEPLOY_DIR, then rebuild (docs/real_robot.md 3c)"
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
    server "cd $AH_SERVER_REPO && AH_SIM_STREAM=${AH_SIM_STREAM:-1} bash scripts/real/sim_gate.sh runs/real/$run/$ps" | grep -vE "^\s*$" | tail -6 || rc=$?
    # AH_TWIN=1: sim twin refinement: subtract the gate's world-frame touch error from the aim, re-plan the press from
    # the same geometry, gate again (AH_TWIN_ITERS times at most; stops once the touch is within 4 mm)
    local it=0
    while [ "${AH_TWIN:-0}" = 1 ] && [ "$it" -lt "${AH_TWIN_ITERS:-1}" ]; do
      it=$((it + 1))
      server "$SPY scripts/real/twin_refine.py runs/real/$run/$ps" || break
      rc=0
      server "cd $AH_SERVER_REPO && AH_SIM_STREAM=${AH_SIM_STREAM:-1} bash scripts/real/sim_gate.sh runs/real/$run/$ps" | grep -vE "^\s*$" | tail -6 || rc=$?
    done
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

_press_stream() {  # <motion dir on the robot> <stream_motion args...>: stream a press, with the reach servo if planned
  local d="$1"; shift
  local sv="${AH_SERVO:-1}" mo=""
  if [ "$sv" != 0 ] && robot "grep -q '\"enabled\": true' $d/servo.json 2>/dev/null"; then
    [ "$sv" = measure ] && mo="--servo-measure-only"
    echo "== reach servo ${mo:+(MEASURE ONLY) }(servo.json): rt/lowstate on $AH_ROBOT_IFACE ${mo:+measures}${mo:-corrects} the reach during the holds (AH_SERVO=0: off, =measure: log only)"
    robot "CYCLONEDDS_HOME=$AH_ROBOT_CYCLONEDDS_HOME $AH_ROBOT_SIM_PY $TOOLS/stream_motion.py $d $* --servo $d/servo.json --servo-iface $AH_ROBOT_IFACE $mo"
  else
    robot "python3 $TOOLS/stream_motion.py $d $*"
  fi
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
  walks="$(robot "ls $wdir/step*.json 2>/dev/null" || true)"  # walk plans only (odom.json is the last walk's log)
  if [ -z "$walks" ]; then
    [ -n "$name" ] || { echo "no $dst on the robot (run: scripts/real/g1_task.sh push $run)"; return 1; }
    echo "== no walk in plan $run: streaming the press from where the robot stands"
    if _has_hands "$run"; then _pick_stream "$run" "$dst/$name --port $port --manager"; return; fi
    _press_hand && _press_stream "$dst/$name" --port $port --manager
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
    _press_hand && _press_stream "$dst/$name" --port $port --manager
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
  _press_hand && _press_stream "$dst/$name" --port ${AH_ROBOT_ZMQ_PORT:-5556}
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
  "${SCP[@]}" -3 "$AH_ROBOT:$AH_ROBOT_DEPLOY_DIR/reference/ah_$run/*/servo_log.json" "$(sv "$dst/")" 2>/dev/null || true  # reach servo
  local rc=0
  server "$SPY scripts/real/sim_gate_eval.py runs/real/$run/$ps --real-logs runs/real/$run/$ps/robot_logs" || rc=$?
  _review_hands "$run" "$ps" "$dst" || rc=$?  # a pick: fetch the hand log and result, review them (g1_hands.sh)
  cmd_view "$run"
  return $rc
}

# ---------------------------------------------------------------------------------------------------------------------
# Two-hand box pick (DreamControl's Bimanual_Pick_real clip, feet planted; src/agentic_humanoids/real/bimanual_dc.py)
_bi_box() {  # <capture run> [X Y --check-shift]: the box in that capture -> prints "cx cy top depth width support_z"
  local cap="$1"; shift
  local out; out="$(server "$SPY scripts/real/locate_ground_object.py --run $cap ${1:+--near $1 $2} ${3:-} 2>&1 | tail -3")"
  fetch "$AH_SERVER_REPO/runs/real/$cap/locate.png" "$REPO/runs/real/$cap/" >/dev/null 2>&1 || true
  echo "$out" | grep -v '^GRASP\|^BOX' >&2
  echo "   (picture: runs/real/$cap/locate.png)" >&2
  echo "$out" | sed -n 's/^BOX //p' | grep . || return 1
}

_bi_plan() {  # --box CX CY TOP DEPTH WIDTH [--table-z Z] | --in-place [--no-walk] -> prints the run id on its last line
  local run="bimanual_$(date +%Y%m%d_%H%M%S)"
  server "test -f $AH_SERVER_REPO/runs/real/dc_bimanual_npz/0_n_500.npz" \
    || { echo "DreamControl clip missing on the planning machine: scripts/real/g1_task.sh bimanual setup" >&2; return 1; }
  server "$SPY scripts/real/plan_bimanual_dc.py $* --out runs/real/$run 2>&1 | grep -v -e '^  Timesteps' -e 'Saved 7 files'" >&2
  server "cd $AH_SERVER_REPO && $AH_PY -c 'import json, sys; sys.exit(0 if json.load(open(\"runs/real/$run/step1/plan.json\"))[\"ok\"] else 1)'" \
    || { echo "PLAN NOT READY: runs/real/$run/step1/plan.json" >&2; return 1; }
  local src="$AH_SERVER_REPO/runs/real/$run/step1" dst="$AH_ROBOT_DEPLOY_DIR/reference/ah_$run" wdir="$AH_ROBOT_DIR/logs/ah_bimanual/$run"
  robot "mkdir -p $dst/bimanual_pick && rm -rf $wdir && mkdir -p $wdir"
  "${SCP[@]}" -3 "$(sv "$src/reference/bimanual_pick")"/* "$AH_ROBOT:$dst/bimanual_pick/"
  robot "test -f $dst/bimanual_pick/joint_pos.csv" || { echo "copy to the robot failed" >&2; return 1; }
  if server "test -f $AH_SERVER_REPO/runs/real/$run/step0/walk.json"; then
    "${SCP[@]}" -3 "$(sv "$AH_SERVER_REPO/runs/real/$run/step0/walk.json")" "$AH_ROBOT:$wdir/step0.json"
  fi
  if server "test -f $AH_SERVER_REPO/runs/real/$run/step_look/reference/bimanual_look/joint_pos.csv"; then
    robot "mkdir -p $dst/bimanual_look"
    "${SCP[@]}" -3 "$(sv "$AH_SERVER_REPO/runs/real/$run/step_look/reference/bimanual_look")"/* "$AH_ROBOT:$dst/bimanual_look/"
  fi
  echo "$run"
}

_bi_info() {  # squeeze_s set_down_s duration_s min_pelvis_z in_place walk_m box_x box_y (planned from) of a two-hand plan
  server "cd $AH_SERVER_REPO && $AH_PY -c 'import json; p = json.load(open(\"runs/real/$1/step1/plan.json\")); \
w = p[\"after_walk_m\"] or [0, 0]; b = p.get(\"box\") or {\"center\": [0, 0]}; mx, my = b[\"center\"][0], b[\"center\"][1]; \
print(p[\"grasp_time_s\"], p[\"set_down_time_s\"], p[\"export\"][\"duration_s\"], p[\"planted\"][\"min_pelvis_z_m\"], \
int(p[\"in_place\"]), round((w[0] ** 2 + w[1] ** 2) ** 0.5, 3), mx, my)'"
}

_bi_look() {  # <run> <dst> <X> <Y> <port> [nocheck]: bend, capture in the hold, stand, find the box near X Y -> box line
  local run="$1" dst="$2" nx="$3" ny="$4" port="$5" chk="--check-shift" ok
  [ "${6:-}" = nocheck ] && chk=""
  local lk; lk="$(server "cd $AH_SERVER_REPO && $AH_PY -c 'import json; l = json.load(open(\"runs/real/$run/step1/plan.json\"))[\"look\"]; \
print(l[\"capture_at_s\"], l[\"duration_s\"], l[\"pelvis_z_m\"], l[\"safety_passed\"])'")"
  local cat ldur lpz lok; read -r cat ldur lpz lok <<< "$lk"
  [ "$lok" = True ] || { echo "look motion failed its checks: robot stands" >&2; return 1; }
  read -r -p "The robot will BEND to look at the box: pelvis to $lpz m, arms down, ${ldur} s, then stand. Type 'yes': " ok
  [ "$ok" = "yes" ] || { echo "not looking (robot stands)" >&2; return 1; }
  local cap="${run}_look_$(date +%H%M%S)" b t0; t0=$(date +%s.%N)
  robot "python3 $TOOLS/stream_motion.py $dst/bimanual_look --port $port --manager" >&2 || return 1
  # stream_motion returns ~1 s after the controller starts the motion; capture inside the hold
  sleep "$(awk -v c="$cat" -v t0="$t0" -v now="$(date +%s.%N)" 'BEGIN{d = c - (now - t0) + 1.0; print (d > 0 ? d : 0)}')"
  cmd_capture "$cap" >&2 || { echo "capture while bent failed" >&2; return 1; }
  sleep "$(awk -v d="$ldur" -v t0="$t0" -v now="$(date +%s.%N)" 'BEGIN{r = d - (now - t0) + 2.0; print (r > 0 ? r : 0)}')"
  b="$(_bi_box "$cap" "$nx" "$ny" $chk)" || { echo "box not found while bent (see above): robot stands" >&2; return 1; }
  local cx cy top dep wid tz; read -r cx cy top dep wid tz <<< "$b"
  echo "== seen while bent ($cap): box top centre ($cx, $cy, $top) m, $dep m deep, $wid m wide (expected near ($nx, $ny))" >&2
  echo "$b"
}

cmd_bimanual() {  # setup | plan [--look | --box ...| --in-place] | look <run> | run <run>
  local sub="${1:-}"; shift || true
  local port="${AH_ROBOT_ZMQ_PORT:-5556}"
  case "$sub" in
    setup)
      server "cd $AH_SERVER_REPO && JAX_PLATFORMS=cpu $AH_DC_PYTHON scripts/real/measure_dc_bimanual.py dump --dc-dir $AH_DC_DIR --source Bimanual_Pick_real --out runs/real/dc_bimanual_npz" ;;
    plan)
      if [ "${1:-}" = "--look" ]; then
        shift; local cap="look_$(date +%Y%m%d_%H%M%S)" b
        cmd_capture "$cap" >&2 || return 1
        b="$(_bi_box "$cap")" || { echo "no box found in the capture: not planning"; return 1; }
        local cx cy top dep wid tz; read -r cx cy top dep wid tz <<< "$b"
        echo "== box: top centre ($cx, $cy, $top) m, $dep m deep, $wid m wide, standing on $tz m"
        set -- --box "$cx" "$cy" "$top" "$dep" "$wid" $( [ "$tz" != nan ] && echo "--table-z $tz" ) "$@"
      fi
      local run; run="$(_bi_plan "$@")" || return 1
      local sq sd dur pz inplace wm mx my; read -r sq sd dur pz inplace wm mx my <<< "$(_bi_info "$run")"
      cat <<EOT

READY: two-hand pick $run ($( [ "$inplace" = 1 ] && echo "test squat, no box" || echo "walk $wm m first" )).
The motion: $dur s; squat to pelvis $pz m; hands squeeze at $sq s, lift with the legs, hold, set down by $sd s, back out.
Both hands open (paddles) the whole time. Rope slack >= 20 cm. Then:  scripts/real/g1_task.sh bimanual run $run
EOT
      ;;
    look)  # the bend-and-look step alone, from where the robot stands (no walk, no squat): is the box seen?
      local run="${1:?run}" dst="$AH_ROBOT_DEPLOY_DIR/reference/ah_$1"
      robot "pgrep -x g1_deploy_onnx_ >/dev/null" || { echo "no controller running"; return 1; }
      _walk_mode || return 1
      robot "test -f $dst/bimanual_look/joint_pos.csv" || { echo "no look motion on the robot for $run (plan with a walk)"; return 1; }
      local sq sd dur pz inplace wm mx my; read -r sq sd dur pz inplace wm mx my <<< "$(_bi_info "$run")"
      echo "note: the look is made for after the walk (box ~0.4 m ahead); from further away the bent camera looks past it"
      local b; b="$(_bi_look "$run" "$dst" "$mx" "$my" "$port" nocheck)" || return 1
      local cx cy top dep wid tz; read -r cx cy top dep wid tz <<< "$b"
      echo "LOOK OK (picture under runs/real/${run}_look_*/locate.png). To plan the squat from this measurement, no walk:"
      echo "  scripts/real/g1_task.sh bimanual plan --box $cx $cy $top $dep $wid $( [ "$tz" != nan ] && echo "--table-z $tz" ) --no-walk"
      ;;
    run)
      local run="${1:?run}" ok
      local wdir="$AH_ROBOT_DIR/logs/ah_bimanual/$run" dst="$AH_ROBOT_DEPLOY_DIR/reference/ah_$run"
      robot "pgrep -x g1_deploy_onnx_ >/dev/null" || { echo "no controller running (WALK=1 bash run_real.sh, then g1_task.sh start)"; return 1; }
      _walk_mode || return 1
      robot "test -f $dst/bimanual_pick/joint_pos.csv" || { echo "no $dst/bimanual_pick on the robot (plan it: g1_task.sh bimanual plan ...)"; return 1; }
      local sq sd dur pz inplace wm mx my; read -r sq sd dur pz inplace wm mx my <<< "$(_bi_info "$run")"
      [ -n "$sq" ] || { echo "could not read runs/real/$run/step1/plan.json on the planning machine"; return 1; }
      if robot "test -f $wdir/step0.json"; then
        read -r -p "The robot is about to WALK $wm m. Gantry follows it, path clear, E-stop in hand? Type 'yes': " ok
        [ "$ok" = "yes" ] || { echo "not walking"; return 1; }
        robot "CYCLONEDDS_HOME=$AH_ROBOT_CYCLONEDDS_HOME $AH_ROBOT_SIM_PY $TOOLS/sonic_planner.py walk $wdir/step0.json --port $port --odom-iface $AH_ROBOT_IFACE --log $wdir/odom.json" \
          || { echo "walk failed: robot stands (planner IDLE); not squatting"; return 1; }
        local wx wy; read -r wx wy <<< "$(robot "python3 -c 'import json; print(*json.load(open(\"$wdir/odom.json\"))[\"after_settle_m\"])'" 2>/dev/null)"
        [ -n "$wy" ] || { echo "no odometry result in $wdir/odom.json: not squatting"; return 1; }
        local nx ny; nx="$(awk -v a="$mx" -v b="$wx" 'BEGIN{printf "%.4f", a - b}')"; ny="$(awk -v a="$my" -v b="$wy" 'BEGIN{printf "%.4f", a - b}')"
        local top dep wid tz; read -r top dep wid tz <<< "$(server "cd $AH_SERVER_REPO && $AH_PY -c 'import json; b = json.load(open(\"runs/real/$run/step1/plan.json\"))[\"box\"]; \
print(b[\"top_z\"], b[\"extents\"][0], b[\"extents\"][1], b[\"table_z\"] if b[\"table_z\"] is not None else \"nan\")'")"
        local cx="$nx" cy="$ny"
        echo "== walked ($wx, $wy) m by odometry: box top centre now ($nx, $ny, $top) m"
        if [ "${AH_BI_STOP:-}" = walk ]; then  # step by step: stop standing after the walk; look with `bimanual look $run`
          echo "STOPPED after the walk (AH_BI_STOP=walk). Next: scripts/real/g1_task.sh bimanual look $run"
          return 0
        fi
        if [ "${AH_BI_LOOK:-1}" = 1 ] && robot "test -f $dst/bimanual_look/joint_pos.csv"; then
          # odometry is not checked against the camera (a short walk overshot it: 0.38 m logged for a 0.155 m target), and
          # the bent view reads the box ~6 cm low (0.544 vs 0.607 m): take x, y from it, height and size from the standing plan
          local b; b="$(_bi_look "$run" "$dst" "$nx" "$ny" "$port" nocheck)" || return 1
          read -r cx cy _ _ _ _ <<< "$b"
        fi
        echo "== re-planning from this stance (no walk)"
        local new; new="$(_bi_plan --box "$cx" "$cy" "$top" "$dep" "$wid" $( [ "$tz" != nan ] && echo "--table-z $tz" ) --no-walk)" \
          || { echo "re-plan failed: robot stands, not squatting"; return 1; }
        run="$new"; dst="$AH_ROBOT_DEPLOY_DIR/reference/ah_$new"
        read -r sq sd dur pz inplace wm mx my <<< "$(_bi_info "$run")"
        if [ "${AH_BI_STOP:-}" = look ]; then  # step by step: stop here, standing; the squat is the new plan's run
          echo "STOPPED after the look (AH_BI_STOP=look). Re-planned from here as $new (no walk). Next: scripts/real/g1_task.sh bimanual run $new"
          return 0
        fi
      fi
      local en; en="$(server "$SPY -c 'import sys; sys.path.insert(0, \"src\"); from agentic_humanoids.real.config import load_real_config as l; print(int(l().gripper.enabled))'")"
      if [ "$en" = 1 ]; then
        echo "== opening both hands (paddles)"; cmd_gripper left open && cmd_gripper right open || { echo "could not open the hands: not squatting"; return 1; }
      fi
      read -r -p "The robot will SQUAT ($dur s): pelvis to $pz m, hands squeeze at $sq s, lift, hold, set down by $sd s. Rope slack >= 20 cm, E-stop in hand? Type 'yes': " ok
      [ "$ok" = "yes" ] || { echo "not squatting (robot stands)"; return 1; }
      robot "python3 $TOOLS/stream_motion.py $dst/bimanual_pick --port $port --manager" || return 1
      echo "streamed: the robot squats, lifts the box, sets it down and stands ($dur s), where it is."
      ;;
    *) echo "usage: g1_task.sh bimanual setup | plan [--look | --box CX CY TOP DEPTH WIDTH [--table-z Z] | --in-place] | run <run>"; return 2 ;;
  esac
}

# ---------------------------------------------------------------------------------------------------------------------
# Ground pick (DreamControl's top-grasp clip, feet planted; src/agentic_humanoids/real/ground_pick.py, docs/real_robot.md)
_ground_push() {  # copy a ground plan to the robot: the motion into the deploy's reference dir, walk + plan beside the run
  local run="$1" src="$AH_SERVER_REPO/runs/real/$1/step1" dst="$AH_ROBOT_DEPLOY_DIR/reference/ah_$1" wdir="$AH_ROBOT_DIR/logs/ah_ground/$1"
  robot "mkdir -p $dst/ground_pick && rm -rf $wdir && mkdir -p $wdir"
  "${SCP[@]}" -3 "$(sv "$src/reference/ground_pick")"/* "$AH_ROBOT:$dst/ground_pick/"
  robot "test -f $dst/ground_pick/joint_pos.csv" || { echo "copy to the robot failed"; return 1; }
  "${SCP[@]}" -3 "$(sv "$src/plan.json")" "$AH_ROBOT:$wdir/plan.json"
  if server "test -f $AH_SERVER_REPO/runs/real/$run/step0/walk.json"; then
    "${SCP[@]}" -3 "$(sv "$AH_SERVER_REPO/runs/real/$run/step0/walk.json")" "$AH_ROBOT:$wdir/step0.json"
  fi
}

_ground_info() {  # grasp_time_s hold_s duration_s min_pelvis_z in_place gx gy gz walk_m of a ground plan
  server "cd $AH_SERVER_REPO && $AH_PY -c 'import json; p = json.load(open(\"runs/real/$1/step1/plan.json\")); \
w = p[\"after_walk_m\"] or [0, 0]; print(p[\"grasp_time_s\"], p[\"hold_s\"], p[\"export\"][\"duration_s\"], p[\"planted\"][\"min_pelvis_z_m\"], \
int(p[\"in_place\"]), *p[\"grasp_rb\"], round((w[0] ** 2 + w[1] ** 2) ** 0.5, 3))'"
}

_ground_plan() {  # [--grasp X Y Z | --in-place] [--hold S] [--no-walk]  -> prints the run id on its last line
  local run="ground_$(date +%Y%m%d_%H%M%S)"
  server "test -f $AH_SERVER_REPO/runs/real/dc_ground_npz/Ground_Pick_Top_sim2.npz" \
    || { echo "DreamControl clip missing on the planning machine: scripts/real/g1_task.sh ground setup" >&2; return 1; }
  server "$SPY scripts/real/plan_ground_pick.py $* --out runs/real/$run 2>&1 | grep -v -e '^  Timesteps' -e 'Saved 7 files'" >&2
  server "cd $AH_SERVER_REPO && $AH_PY -c 'import json, sys; sys.exit(0 if json.load(open(\"runs/real/$run/step1/plan.json\"))[\"ok\"] else 1)'" \
    || { echo "PLAN NOT READY: runs/real/$run/step1/plan.json (ik / safety)" >&2; return 1; }
  if [ "${AH_GROUND_GATE:-0}" = 1 ]; then  # opt-in: the full MuJoCo sim gate (needs an idle GPU on the planning machine)
    server "cd $AH_SERVER_REPO && bash scripts/real/sim_gate.sh runs/real/$run/step1" >&2 || { echo "SIM GATE FAILED (runs/real/$run/step1/sim_gate)" >&2; return 1; }
  fi
  _ground_push "$run" >&2 || return 1
  echo "$run"
}

_ground_locate() {  # <capture run> [X Y [--check-shift]]: the object in that capture -> prints "x y z" (stderr: details)
  local cap="$1"; shift
  local out; out="$(server "$SPY scripts/real/locate_ground_object.py --run $cap ${1:+--near $1 $2} ${3:-} 2>&1 | tail -3")"
  fetch "$AH_SERVER_REPO/runs/real/$cap/locate.png" "$REPO/runs/real/$cap/" >/dev/null 2>&1 || true
  echo "$out" | grep -v '^GRASP' >&2
  echo "   (picture: runs/real/$cap/locate.png)" >&2
  echo "$out" | sed -n 's/^GRASP //p' | grep . || return 1
}

cmd_ground() {  # setup | plan [--look [X Y] | --grasp X Y Z | --in-place] [--hold S] | run <run>
  local sub="${1:-}"; shift || true
  local port="${AH_ROBOT_ZMQ_PORT:-5556}"
  case "$sub" in
    setup)
      server "cd $AH_SERVER_REPO && JAX_PLATFORMS=cpu $AH_DC_PYTHON scripts/real/build_ground_pick.py dump --dc-dir $AH_DC_DIR --out runs/real/dc_ground_npz" ;;
    plan)
      if [ "${1:-}" = "--look" ]; then  # capture now and find the object (near X Y if given): its grasp point
        shift; local near=""; if [[ "${1:-}" =~ ^-?[0-9.]+$ ]]; then near="$1 $2"; shift 2; fi
        local cap="look_$(date +%Y%m%d_%H%M%S)" g
        cmd_capture "$cap" >&2 || return 1
        g="$(_ground_locate "$cap" $near)" || { echo "no object found in the capture: not planning"; return 1; }
        echo "== object found: grasp point ($g) m"
        set -- --grasp $g "$@"
      fi
      local run; run="$(_ground_plan "$@")" || return 1
      local gt hold dur pz inplace gx gy gz wm; read -r gt hold dur pz inplace gx gy gz wm <<< "$(_ground_info "$run")"
      cat <<EOT

READY: ground pick $run ($( [ "$inplace" = 1 ] && echo "crouch only, in place" || echo "grasp point ($gx, $gy, $gz) m, walk $wm m first" )).
The motion: $dur s; crouch to pelvis $pz m (standing ~0.76 m); grasp pose from $gt s, held $hold s. Feet stay planted.
Robot: WALK=1 controller started (WALK=1 bash run_real.sh, then scripts/real/g1_task.sh start), standing, E-stop in hand.
The rope must give at least 25 cm during the crouch. Then:  scripts/real/g1_task.sh ground run $run
EOT
      ;;
    run)
      local run="${1:?run}" wdir="$AH_ROBOT_DIR/logs/ah_ground/$1" dst="$AH_ROBOT_DEPLOY_DIR/reference/ah_$1" ok
      robot "pgrep -x g1_deploy_onnx_ >/dev/null" || { echo "no controller running (WALK=1 bash run_real.sh, then g1_task.sh start)"; return 1; }
      _walk_mode || return 1
      robot "test -f $dst/ground_pick/joint_pos.csv" || { echo "no $dst/ground_pick on the robot (plan it: g1_task.sh ground plan ...)"; return 1; }
      local gt hold dur pz inplace gx gy gz wm; read -r gt hold dur pz inplace gx gy gz wm <<< "$(_ground_info "$run")"
      [ -n "$gt" ] || { echo "could not read runs/real/$run/step1/plan.json on the planning machine"; return 1; }
      server "cd $AH_SERVER_REPO && $AH_PY -c 'import json, sys; p = json.load(open(\"runs/real/$run/step1/plan.json\")); sys.exit(0 if p[\"ok\"] and (p[\"planted\"] or {}).get(\"balance\") else 1)'" \
        || { echo "plan $run was made before the balance fix (or did not pass): re-plan it (g1_task.sh ground plan ...)"; return 1; }
      if robot "test -f $wdir/step0.json"; then
        read -r -p "The robot is about to WALK $wm m. Gantry follows it / spotter on the harness, path clear, E-stop in hand? Type 'yes': " ok
        [ "$ok" = "yes" ] || { echo "not walking"; return 1; }
        robot "CYCLONEDDS_HOME=$AH_ROBOT_CYCLONEDDS_HOME $AH_ROBOT_SIM_PY $TOOLS/sonic_planner.py walk $wdir/step0.json --port $port --odom-iface $AH_ROBOT_IFACE --log $wdir/odom.json" \
          || { echo "walk failed: robot stands (planner IDLE); not crouching"; return 1; }
        if [ "${AH_GROUND_REPLAN:-1}" = 1 ]; then  # the measured walk comes off the grasp point; re-plan from here, no walk
          local wx wy; read -r wx wy <<< "$(robot "python3 -c 'import json; print(*json.load(open(\"$wdir/odom.json\"))[\"after_settle_m\"])'" 2>/dev/null)"
          [ -n "$wy" ] || { echo "no odometry result in $wdir/odom.json: not crouching (re-plan by hand: ground plan --grasp ... --no-walk)"; return 1; }
          local nx ny; nx="$(awk -v a="$gx" -v b="$wx" 'BEGIN{printf "%.4f", a - b}')"; ny="$(awk -v a="$gy" -v b="$wy" 'BEGIN{printf "%.4f", a - b}')"
          echo "== walked ($wx, $wy) m by odometry: grasp point now ($nx, $ny, $gz) by odometry"
          if [ "${AH_GROUND_RECHECK:-1}" = 1 ]; then  # camera re-check: find the object again from where the robot stopped
            local cap="${run}_after" g
            cmd_capture "$cap" >&2 || { echo "capture after the walk failed: robot stands, not crouching"; return 1; }
            g="$(_ground_locate "$cap" "$nx" "$ny" --check-shift)" \
              || { echo "camera re-check failed (see above): robot stands, not crouching (AH_GROUND_RECHECK=0: odometry only)"; return 1; }
            read -r nx ny gz <<< "$g"
            echo "== camera re-check: grasp point ($nx, $ny, $gz) m from where the robot stands"
          fi
          echo "== re-planning from this stance (no walk)"
          local new; new="$(_ground_plan --grasp "$nx" "$ny" "$gz" --no-walk --hold "$hold")" \
            || { echo "re-plan failed (box too far from where the robot stopped for the arm IK): robot stands, not crouching"; return 1; }
          run="$new"; dst="$AH_ROBOT_DEPLOY_DIR/reference/ah_$new"; wdir="$AH_ROBOT_DIR/logs/ah_ground/$new"
          read -r gt hold dur pz inplace gx gy gz wm <<< "$(_ground_info "$run")"
        fi
      fi
      local hand=""; hand="$(server "$SPY -c 'import sys; sys.path.insert(0, \"src\"); from agentic_humanoids.real.config import load_real_config as l; c = l(); print(c.ground_pick.arm if c.gripper.enabled else \"\")'")"
      if [ -n "$hand" ]; then
        echo "== opening the $hand hand before the crouch (gripper.enabled)"
        cmd_gripper "$hand" open || { echo "could not open the $hand hand: not crouching"; return 1; }
      fi
      read -r -p "The robot will CROUCH: pelvis down to $pz m for a $dur s motion, grasp pose from $gt s held $hold s, feet planted. Rope gives >= 25 cm, E-stop in hand? Type 'yes': " ok
      [ "$ok" = "yes" ] || { echo "not crouching (robot stands)"; return 1; }
      if [ -n "$hand" ] && [ -n "${AH_GROUND_CLOSE_WIDTH:-}" ]; then  # opt-in timed close (approximate timing; HD-03 replaces this)
        local t; t="$(awk -v a="$gt" -v b="${AH_GROUND_CLOSE_LEAD:-0.2}" 'BEGIN{v = a - b; printf "%.2f", (v > 0 ? v : 0)}')"
        echo "== the $hand hand closes to width $AH_GROUND_CLOSE_WIDTH at ~$t s (AH_GROUND_CLOSE_WIDTH; force limit only, no contact stop)"
        robot "nohup sh -c 'sleep $t; python3 $TOOLS/gripper.py width $AH_GROUND_CLOSE_WIDTH --hand $hand --config $TOOLS/gripper.json' > $wdir/hand.log 2>&1 &"
      fi
      robot "python3 $TOOLS/stream_motion.py $dst/ground_pick --port $port --manager" || return 1
      echo "streamed: the robot crouches now and stands up at the end ($dur s), where it is. Afterwards: scripts/real/g1_task.sh gripper $hand open"
      ;;
    *) echo "usage: g1_task.sh ground setup | plan [--look [X Y] | --grasp X Y Z | --in-place] [--hold S] [--no-walk] | run <run>"; return 2 ;;
  esac
}

# ---------------------------------------------------------------------------------------------------------------------
# Chair push (src/agentic_humanoids/real/push_chair.py, docs/real_robot.md "Chair push"): SONIC walks, the arms hold the
# backrest (planner message upper_body_position), closed loop on leg odometry.
cmd_chair() {  # plan | run <run>
  local sub="${1:-}"; shift || true
  local port="${AH_ROBOT_ZMQ_PORT:-5556}"
  case "$sub" in
    plan)
      local run="chair_$(date +%Y%m%d_%H%M%S)" wdir rc=0
      cmd_capture "$run" || return 1
      server "$SPY scripts/real/plan_push_chair.py --run $run" || rc=$?
      mkdir -p "$REPO/runs/real/$run/push"
      fetch "$AH_SERVER_REPO/runs/real/$run/push/seen.png" "$AH_SERVER_REPO/runs/real/$run/push/plan.json" "$REPO/runs/real/$run/push/" || true
      echo "what was seen: runs/real/$run/push/seen.png (circles: hand targets on the backrest; red cross: marker centre)"
      [ $rc = 0 ] || { echo "NOT READY (runs/real/$run/push/plan.json)"; return 1; }
      wdir="$AH_ROBOT_DIR/logs/ah_chair/$run"
      robot "mkdir -p $wdir"
      "${SCP[@]}" -3 "$(sv "$AH_SERVER_REPO/runs/real/$run/push/walk.json")" "$(sv "$AH_SERVER_REPO/runs/real/$run/push/upper_body.json")" "$AH_ROBOT:$wdir/"
      robot "grep -q -- --upper-body $TOOLS/sonic_planner.py" || "${SCP[@]}" "$HERE/robot/sonic_planner.py" "$AH_ROBOT:$TOOLS/"
      cat <<EOT

READY: chair push $run. Robot: WALK=1 controller started (g1_task.sh start), standing on its own, E-stop in hand.
The robot raises both arms to the backrest (2 s), then walks while holding them; the gantry must follow it and the
chair's path to the marker must be clear. Then:  scripts/real/g1_task.sh chair run $run
EOT
      ;;
    run)
      local run="${1:?run}" wdir="$AH_ROBOT_DIR/logs/ah_chair/$1" ok info
      robot "pgrep -x g1_deploy_onnx_ >/dev/null" || { echo "no controller running (WALK=1 bash run_real.sh, then g1_task.sh start)"; return 1; }
      _walk_mode || return 1
      robot "test -f $wdir/walk.json && test -f $wdir/upper_body.json" || { echo "no plan $run on the robot (g1_task.sh chair plan)"; return 1; }
      info="$(server "cd $AH_SERVER_REPO && $AH_PY -c 'import json; p = json.load(open(\"runs/real/$run/push/plan.json\")); d = p[\"chair_displacement_m\"]; \
print(\"chair (%+.2f, %+.2f) m, robot walks %.2f m at %.2f m/s\" % (d[0], d[1], p[\"walk\"][\"distance_m\"], p[\"walk\"][\"segments\"][0][\"speed\"]))'")"
      read -r -p "PUSH: $info, arms on the backrest. Gantry follows, chair path clear, E-stop in hand? Type 'yes': " ok
      [ "$ok" = "yes" ] || { echo "not pushing"; return 1; }
      robot "CYCLONEDDS_HOME=$AH_ROBOT_CYCLONEDDS_HOME $AH_ROBOT_SIM_PY $TOOLS/sonic_planner.py walk $wdir/walk.json --upper-body $wdir/upper_body.json \
             --port $port --odom-iface $AH_ROBOT_IFACE --log $wdir/odom.json"
      echo "done. To see where the chair is now: scripts/real/g1_task.sh chair plan (it plans the rest of the push, if any)"
      ;;
    *) echo "usage: g1_task.sh chair plan | run <run>"; return 2 ;;
  esac
}

case "${1:-}" in
  check) cmd_check ;;
  setup) cmd_setup ;;
  calibrate) shift; cmd_calibrate "$@" ;;
  capture) shift; cmd_capture "$@" ;;
  plan) shift; cmd_plan "$@" ;;
  push) shift; cmd_push "$@" ;;
  review) shift; cmd_review "$@" ;;
  view) shift; cmd_view "$@" ;;
  stream) shift; cmd_stream "$@" ;;
  start) cmd_start ;;
  gripper) shift; cmd_gripper "$@" ;;
  ground) shift; cmd_ground "$@" ;;
  bimanual) shift; cmd_bimanual "$@" ;;
  chair) shift; cmd_chair "$@" ;;
  hand) shift; _hand_cmd "$@" ;;
  run) shift; cmd_run "$@" ;;
  go) shift; run="$(date +%Y%m%d_%H%M%S)"; cmd_capture "$run" && cmd_plan "$run" "${1:?instruction}" && cmd_push "$run" ;;
  synthetic) shift; cmd_plan synthetic "${1:?instruction}" ;;
  *) sed -n '2,41p' "$0"; exit 2 ;;
esac
