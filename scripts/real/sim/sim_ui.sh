#!/usr/bin/env bash
# The real-robot UI against the sim robot, all on this computer: a MuJoCo G1 (Inspire hands, head D435, a box on the
# floor; scripts/real/sim/sim_robot.py) stands in for the robot, and the UI (python -m agentic_humanoids.ui --real)
# runs unchanged on its own port. The only switch is the hosts profile (AH_HOSTS_FILE=configs/real/hosts.sim.env).
#
#   scripts/real/sim/sim_ui.sh up        # profile + robot folder + scene, then sim robot and UI in tmux session ah_simui
#   scripts/real/sim/sim_ui.sh status    # sessions, ports, last sim status line
#   scripts/real/sim/sim_ui.sh down      # soft-stops a running sim controller, ends the session
#
# Settings (environment; defaults in brackets):
#   AH_REAL_HOSTS   the real hosts.env whose planning-machine keys (AH_PY, AH_DC_*, AH_TASKLOOP_GEN_*,
#                   AH_SONIC_DEPLOY_DIR, AH_DEPLOY_ENV_SH, AH_GR00T_WBC_DIR, AH_SIM_PY, AH_SIM_CORES) are copied
#                   [configs/real/hosts.env; optional: a key it lacks, or the whole file, falls back to the repo-local
#                   build of scripts/env/install_sim_robot_env.sh, see default_key]; every robot key (AH_ROBOT*,
#                   AH_HAND_*) is replaced by the sim robot's, and AH_SERVER=local (one computer: this one plans,
#                   generates and simulates)
#   AH_SIM_UI_PORT [8202]  AH_SIM_GPU [first idle GPU; the only GPU if there is one]  AH_SIM_CORES [from AH_REAL_HOSTS; sim on the first 4, deploy next 4]
#   AH_SIM_RELEASE_DELAY [3] / AH_SIM_RELEASE_RAMP [0.05] s: gantry let go after 'start' (gear_sonic's sim: key 9, instant)
#   AH_SIM_HAND_MASS [URDF 0.878] kg per Inspire hand below the wrist
#   AH_SIM_CONE [elliptic] / AH_SIM_IMPRATIO [10] the scene's contact cone and impratio (the scene default since the
#                   user's decision 2026-12-18: MuJoCo's grasping setting; pyramidal / 1 = SONIC's own; scripts/real/sim/
#                   README.md 'Contact settings')
#   AH_SIM_CLAUDE_DIR [~/.local/claude-code/node_modules/.bin] a Claude CLI that knows --output-format, first on the UI's PATH
#   AH_SIM_GANTRY_SLACK [0] > 0: keep the virtual gantry on as a slack rope (m below standing height), never released
#   AH_SIM_TABLE_HEIGHT [unset: box on the floor] m: the box on a collidable table this high (fallback; 0.70 = a normal
#                    table, inside the standing reach band configs/taskloop.yaml stance.band_z_m 0.55-1.20)
#   AH_SIM_SUBSTEPS [1] physics steps per 5 ms control step (gear_sonic's sim: 1)   AH_SIM_CAM_HZ [15]
#   AH_SIM_AUTO_APPROVE [1]  sim only: the UI approves every card itself (never possible with a real robot profile)
#   AH_SIM_UI_CAM_FPS [15]   the UI's head-camera panel rate with the sim (real.camera_fps; the sim renders at AH_SIM_CAM_HZ)
#
# Sim-robot endpoints (127.0.0.1): DDS on lo, ZMQ 45756 (deploy), Modbus hands 46010 / 46011, head camera 45105, scene
# camera 45106 (third-person view for the UI's "Scene camera (sim)" panel; framing in configs/real/sim_robot.yaml).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
BASE="${AH_REAL_HOSTS:-$REPO/configs/real/hosts.env}"
PROFILE="$REPO/configs/real/hosts.sim.env"
STATE="$REPO/.tmp/sim_robot"; RDIR="$STATE/robot"; LOGS="$REPO/logs/sim_robot"
S=ah_simui; UI_PORT="${AH_SIM_UI_PORT:-8202}"
ZMQ_PORT=45756; CAM_PORT=45105; SCENE_CAM_PORT=45106; HAND_PORTS=46010,46011

# A key of the real profile, else the repo-local default that scripts/env/install_sim_robot_env.sh builds (a machine
# set up with that script needs no hosts.env at all).
base() {
  local v; v="$(grep -E "^$1=" "$BASE" 2>/dev/null | tail -1 | cut -d= -f2- | sed 's/ *#.*//')"
  [ -n "$v" ] || v="$(default_key "$1")"
  printf '%s\n' "$v"
}
default_key() {
  case "$1" in
    AH_PY) echo "$REPO/.envs/sonic/bin/python" ;;
    AH_SIM_PY) echo "$REPO/.envs/sonic_sim/bin/python" ;;
    AH_SONIC_DEPLOY_DIR) echo "$REPO/.envs/gear_sonic_deploy" ;;
    AH_DEPLOY_ENV_SH) echo "$REPO/.envs/deploy_toolchain/deploy_env.sh" ;;
    AH_GR00T_WBC_DIR) echo "$REPO/submodules/GR00T-WholeBodyControl" ;;
    AH_DC_DIR) echo "$REPO/submodules/DreamControl" ;;
    AH_DC_PYTHON) echo "$REPO/.envs/trajgen/bin/python" ;;
    AH_SIM_CORES) echo "2-13" ;;   # not core 0: the deploy pins its control loop there itself
  esac
}
DEFAULT_KEYS="AH_PY AH_SIM_PY AH_SONIC_DEPLOY_DIR AH_DEPLOY_ENV_SH AH_GR00T_WBC_DIR AH_DC_DIR AH_DC_PYTHON AH_SIM_CORES"

profile() {  # configs/real/hosts.sim.env: planning keys of the real profile + the sim robot
  [ -f "$BASE" ] || echo "sim_ui: no $BASE: repo-local defaults (scripts/env/install_sim_robot_env.sh)"
  { echo "# Sim robot profile, written by scripts/real/sim/sim_ui.sh from $BASE: do not edit (rerun sim_ui.sh up)."
    [ -f "$BASE" ] && grep -E '^AH_[A-Z0-9_]+=' "$BASE" | grep -vE '^AH_(ROBOT|HAND_|SERVER=|SERVER_REPO=)' | sed 's/ *#.*//'
    for k in $DEFAULT_KEYS; do grep -qE "^$k=." "$BASE" 2>/dev/null || echo "$k=$(base "$k")"; done
    cat <<EOF
AH_SERVER=local
AH_ROBOT_KIND=sim
AH_ROBOT=sim@127.0.0.1
AH_ROBOT_SSH=$HERE/local_ssh.sh
AH_ROBOT_DIR=$RDIR
AH_ROBOT_DEPLOY_DIR=$RDIR/gear_sonic_deploy
AH_ROBOT_IFACE=lo
AH_ROBOT_SIM_PY=$(base AH_SIM_PY)
AH_ROBOT_CYCLONEDDS_HOME=$STATE/no_cyclonedds_home
AH_ROBOT_ZMQ_PORT=$ZMQ_PORT
AH_ROBOT_RS_HOST=127.0.0.1
AH_ROBOT_RS_PORT=$CAM_PORT
AH_ROBOT_SCENE_CAM=127.0.0.1:$SCENE_CAM_PORT
AH_HAND_RUN_ON=local
AH_HAND_LEFT=tcp:127.0.0.1:${HAND_PORTS%,*}
AH_HAND_RIGHT=tcp:127.0.0.1:${HAND_PORTS#*,}
EOF
  } > "$PROFILE"
  echo "sim_ui: profile $PROFILE"
}

robot_dir() {  # what g1_task.sh setup installs on a robot, plus the sim twin of run_real.sh
  local dep; dep="$(base AH_SONIC_DEPLOY_DIR)"
  mkdir -p "$RDIR/ah_tools" "$RDIR/logs/ah_capture" "$RDIR/gear_sonic_deploy/reference" "$STATE/no_cyclonedds_home"
  mkdir -p "$STATE/bin"   # the robot's python3 (numpy + pyzmq) for robot commands (local_ssh.sh): the sim interpreter
  printf '#!/usr/bin/env bash\nexec %q "$@"\n' "$(base AH_SIM_PY)" > "$STATE/bin/python3"; chmod +x "$STATE/bin/python3"
  cp "$REPO"/scripts/real/robot/{capture.sh,capture_lowstate.py,lowstate_stream.py,capture_rgbd.py,cam_stream.py,stream_motion.py,sonic_planner.py,inspire_hand.py,hand_run.py,hand_skill.py} \
     "$REPO"/src/agentic_humanoids/real/{leg_odometry.py,gripper.py} "$RDIR/ah_tools/"
  cp "$HERE/run_real_sim.sh" "$RDIR/run_real.sh"
  for x in target policy planner; do ln -sfn "$dep/$x" "$RDIR/gear_sonic_deploy/$x"; done
  ln -sfn "$dep/reference/example" "$RDIR/gear_sonic_deploy/reference/example"
  cat > "$RDIR/sim.env" <<EOF
export AH_DEPLOY_ENV_SH=$(base AH_DEPLOY_ENV_SH)
export AH_SIM_GPU=$GPU
export AH_SIM_DEPLOY_CORES=$DEP_CORES
export ZMQ_PORT=$ZMQ_PORT
EOF
  echo "sim_ui: robot folder $RDIR"
}

pick() {
  GPU="${AH_SIM_GPU:-$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits \
         | awk -F', ' '$2 < 5 && $3 < 2000 && g == "" {g = $1} END {print g}')}"   # no early exit: SIGPIPE + pipefail
  # a laptop's only GPU also drives its display (never idle by that test): use it
  [ -n "$GPU" ] || { [ "$(nvidia-smi -L | wc -l)" = 1 ] && GPU=0 && echo "sim_ui: the only GPU (0), though not idle"; }
  [ -n "$GPU" ] || { echo "sim_ui: no idle GPU (set AH_SIM_GPU)"; exit 3; }
  local cores="${AH_SIM_CORES:-$(base AH_SIM_CORES)}"; local f="${cores%%-*}"
  SIM_CORES="$f-$((f + 3))"; DEP_CORES="$((f + 4))-$((f + 7))"; UI_CORES="$((f + 8))-$((f + 11))"
}

up() {
  pick; profile; robot_dir
  mkdir -p "$LOGS"
  local scene
  scene="$(PYTHONPATH="$REPO/src" "$REPO/.envs/sonic/bin/python" -W ignore -m agentic_humanoids.sim.sim_robot_scene ${AH_SIM_HAND_MASS:+--hand-mass-kg $AH_SIM_HAND_MASS} \
    ${AH_SIM_CONE:+--cone $AH_SIM_CONE} ${AH_SIM_IMPRATIO:+--impratio $AH_SIM_IMPRATIO} \
    ${AH_SIM_TABLE_HEIGHT:+--table --table-height-m $AH_SIM_TABLE_HEIGHT} 2>/dev/null | tail -1)"
  [ -f "$scene" ] || { echo "sim_ui: scene build failed (python -m agentic_humanoids.sim.sim_robot_scene)"; exit 1; }
  local tag; tag="$(date +%Y%m%d_%H%M%S)"
  tmux has-session -t "$S" 2>/dev/null && { echo "sim_ui: session $S already up (sim_ui.sh down first)"; exit 1; }
  tmux new-session -d -s "$S" -n sim -x 220 -y 50
  tmux send-keys -t "$S:sim" "cd $REPO && MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU taskset -c $SIM_CORES $(base AH_SIM_PY) \
scripts/real/sim/sim_robot.py --scene $scene --wbc-dir $(base AH_GR00T_WBC_DIR) --zmq-port $ZMQ_PORT --cam-port $CAM_PORT \
--hand-ports $HAND_PORTS --substeps ${AH_SIM_SUBSTEPS:-1} --gantry-slack-m ${AH_SIM_GANTRY_SLACK:-0} --release-delay-s ${AH_SIM_RELEASE_DELAY:-3} --release-ramp-s ${AH_SIM_RELEASE_RAMP:-0.05} --cam-hz ${AH_SIM_CAM_HZ:-15} --scene-cam-port $SCENE_CAM_PORT --record $LOGS/$tag.npz --shot-dir $LOGS/shots 2>&1 | tee $LOGS/$tag.sim.log" Enter
  for _ in $(seq 60); do grep -q "\[sim\] running" "$LOGS/$tag.sim.log" 2>/dev/null && break; sleep 1; done
  grep -q "\[sim\] running" "$LOGS/$tag.sim.log" || { echo "sim_ui: sim robot did not start (see $LOGS/$tag.sim.log)"; exit 1; }
  tmux new-window -t "$S" -n ui
  # the UI's claude_cli backend runs `claude -p --output-format ...`: a system-wide CLI can be too old for it (measured
  # on a server: /usr/bin/claude 0.2.29, "unknown option '--output-format'"), so a user install goes first on PATH
  local cdir="${AH_SIM_CLAUDE_DIR:-$HOME/.local/claude-code/node_modules/.bin}" cpath=""
  [ -x "$cdir/claude" ] && cpath="PATH=$cdir:\$PATH "
  tmux send-keys -t "$S:ui" "cd $REPO && ${cpath}AH_HOSTS_FILE=$PROFILE AH_SIM_ROBOT_BIN=$STATE/bin AH_SIM_AUTO_APPROVE=${AH_SIM_AUTO_APPROVE:-1} \
CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$REPO/src taskset -c $UI_CORES .envs/sonic/bin/python -m agentic_humanoids.ui --real \
--host 127.0.0.1 --port $UI_PORT --set real.camera_fps=${AH_SIM_UI_CAM_FPS:-15} 2>&1 | tee $LOGS/$tag.ui.log" Enter
  echo "sim_ui: sim robot (cores $SIM_CORES, GPU $GPU) + UI http://127.0.0.1:$UI_PORT (tmux $S; logs $LOGS/$tag.*)"
}

case "${1:-up}" in
  up) up ;;
  profile) pick; profile; robot_dir ;;
  status) tmux ls 2>/dev/null | grep "^$S:" || echo "no session $S"
          ls -t "$LOGS"/*.sim.log 2>/dev/null | head -1 | xargs -r tail -n 1 ;;
  down) tmux send-keys -t ah_sonic C-c 2>/dev/null || true; sleep 4; tmux kill-session -t ah_sonic 2>/dev/null || true
        tmux kill-session -t "$S" 2>/dev/null || true; echo "sim_ui: down" ;;
  *) echo "usage: sim_ui.sh up|status|down|profile"; exit 2 ;;
esac
