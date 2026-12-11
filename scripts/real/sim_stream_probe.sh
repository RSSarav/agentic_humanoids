#!/usr/bin/env bash
# MuJoCo sim2sim probe of task-loop streamed motions (e.g. a trimmed DreamControl walk): stand, then stream each exported
# reference folder with robot/stream_motion.py --manager, exactly as the task loop's executor does on the robot.
#
# Same launch as scripts/real/sim_planner_probe.sh (headless sim with lowstate on lo, the x86 deploy with --input-type
# zmq_manager, robot/sonic_planner.py start, band released, stand AH_SIM_STAND_S). Each motion then plays from where
# the previous one left the robot (hold-at-end, as on the robot). The sim's pelvis (xy, yaw, pelvis_z printed by
# headless_sim.py) is the ground truth: per motion, the pelvis before / after (settled AH_PROBE_SETTLE_S after the
# planned end), the displacement in the start yaw frame, min pelvis z, and fall yes / no (any "Robot has fallen").
# The deploy binds debug port 5557: one sim per host; this script refuses to start while the port is taken.
#
# Usage:   scripts/real/sim_stream_probe.sh <out_dir> <reference_dir> [<reference_dir> ...]
#          reference_dir: an exported folder (taskloop.motion.export: <out>/<motion_id>/reference/<motion_id>)
# Env:     AH_SIM_HAND_MASS=1: the Inspire hands' mass on the wrists (real.hand_model --sim-payload), default 0
# Needs:   AH_SONIC_DEPLOY_DIR AH_DEPLOY_ENV_SH AH_GR00T_WBC_DIR AH_SIM_PY AH_SIM_CORES AH_PY (env or configs/real/hosts.env)
# Output:  <out_dir>/{sim.log,deploy.log,planner.log,stream_*.log,motions.tsv,probe.json}; last line "PROBE DONE".
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
OUT="${1:?usage: sim_stream_probe.sh <out_dir> <reference_dir>...}"; shift
[ $# -ge 1 ] || { echo "sim_stream_probe: no reference folder"; exit 2; }
[ -f "$REPO/configs/real/hosts.env" ] && while IFS='=' read -r k v; do [ -n "${!k:-}" ] || export "$k=$v"; done < <(grep -E '^AH_[A-Z0-9_]+=' "$REPO/configs/real/hosts.env" | sed 's/ *#.*//')
for v in AH_SONIC_DEPLOY_DIR AH_DEPLOY_ENV_SH AH_GR00T_WBC_DIR AH_SIM_PY AH_SIM_CORES AH_PY; do
  [ -n "${!v:-}" ] || { echo "sim_stream_probe: $v is not set"; exit 2; }
done
if ss -ltn 2>/dev/null | grep -q ':5557 '; then echo "sim_stream_probe: port 5557 in use (another sim runs here)"; exit 4; fi
REFS=(); for r in "$@"; do REFS+=("$(cd "$r" && pwd)"); done
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"; L="$OUT"; rm -rf "$L"/{sim.log,deploy.log,planner.log,motions.tsv,probe.json,stream_*,release_band*,planner_state.json,deploy}; mkdir -p "$L/deploy"
ZP="${AH_SIM_ZMQ_PORT:-$((20000 + $$ % 10000))}"
export AH_PLANNER_STATE="$L/planner_state.json"
if [ -z "${AH_SIM_GPU:-}" ]; then
  AH_SIM_GPU="$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 5 && $3 < 2000 {print $1; exit}')"
fi
[ -n "$AH_SIM_GPU" ] || { echo "sim_stream_probe: no idle GPU; set AH_SIM_GPU"; exit 3; }
FIRST="${AH_SIM_CORES%%-*}"; LAST="${AH_SIM_CORES##*-}"; SIM_CORE="$FIRST"; DEP_CORES="$((FIRST + 1))-$LAST"
HAND_FLAG=""
if [ "${AH_SIM_HAND_MASS:-0}" = 1 ]; then
  PYTHONPATH="$REPO/src" "$AH_PY" -m agentic_humanoids.real.hand_model --sim-payload "$L/hand_mass.json" || exit 2
  [ -f "$L/hand_mass.json" ] && HAND_FLAG="--hand-mass $L/hand_mass.json"
fi
S="ah_sprobe_$$"
T1="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1"
cleanup() { tmux kill-session -t "$S" 2>/dev/null; }
trap cleanup EXIT
echo "sim_stream_probe: ${#REFS[@]} motion(s), GPU $AH_SIM_GPU, port $ZP, hand mass ${AH_SIM_HAND_MASS:-0}, out $L"
tmux new-session -d -s "$S" -n sim -x 200 -y 50
tmux send-keys -t "$S:sim" "cd $AH_GR00T_WBC_DIR && $T1 MUJOCO_GL=egl taskset -c $SIM_CORE $AH_SIM_PY $HERE/sim/headless_sim.py --band-trigger $L/release_band --interface lo --record $L/qpos.npz --print-every 1 --stand-z 0.70 --slack-m 0.03 $HAND_FLAG > $L/sim.log 2>&1" Enter
for i in $(seq 60); do grep -q "\[sim\] t=" "$L/sim.log" 2>/dev/null && break; sleep 1; done
touch "$L/release_band.lower"
for i in $(seq 60); do grep -q "band lowered" "$L/sim.log" 2>/dev/null && break; sleep 1; done
grep -q "band lowered" "$L/sim.log" || { echo "PROBE FAIL sim did not start (see $L/sim.log)"; exit 1; }
tmux new-window -t "$S" -n deploy
tmux send-keys -t "$S:deploy" "cd $AH_SONIC_DEPLOY_DIR && source $AH_DEPLOY_ENV_SH && $T1 CUDA_VISIBLE_DEVICES=$AH_SIM_GPU taskset -c $DEP_CORES ./target/release/g1_deploy_onnx_ref lo policy/release/model_decoder.onnx $AH_SONIC_DEPLOY_DIR/reference/example/ --obs-config policy/release/observation_config.yaml --encoder-file policy/release/model_encoder.onnx --planner-file planner/target_vel/V2/planner_sonic.onnx --input-type zmq_manager --zmq-port $ZP --output-type zmq --disable-crc-check --soft-stop-seconds 3 --enable-csv-logs --logs-dir $L/deploy > $L/deploy.log 2>&1" Enter
for i in $(seq 120); do grep -q "Init Done" "$L/deploy.log" 2>/dev/null && break; sleep 1; done
grep -q "Init Done" "$L/deploy.log" || { echo "PROBE FAIL deploy did not initialise (see $L/deploy.log)"; exit 1; }
sleep 2; "$AH_SIM_PY" "$HERE/robot/sonic_planner.py" start --port "$ZP" > "$L/planner.log" 2>&1; sleep 4
touch "$L/release_band"
for i in $(seq 20); do grep -q "band released" "$L/sim.log" 2>/dev/null && break; sleep 1; done
sleep "${AH_SIM_STAND_S:-8}"
k=0
for R in "${REFS[@]}"; do
  N=$(( $(wc -l < "$R/joint_pos.csv") - 1 ))
  A=$(wc -l < "$L/sim.log")
  "$AH_SIM_PY" "$HERE/robot/stream_motion.py" "$R" --port "$ZP" --manager > "$L/stream_$k.log" 2>&1
  sleep "$(( N / 50 + ${AH_PROBE_SETTLE_S:-3} ))"
  B=$(wc -l < "$L/sim.log"); printf '%s\t%s\t%s\t%s\t%s\n' "$k" "$R" "$N" "$A" "$B" >> "$L/motions.tsv"
  k=$((k + 1))
done
tmux send-keys -t "$S:deploy" C-c; sleep 6
cleanup; trap - EXIT
PYTHONPATH="$REPO/src" "$AH_PY" - "$L" <<'EOF'
import json, math, re, sys
from pathlib import Path
L = Path(sys.argv[1]); lines = (L / "sim.log").read_text().splitlines()
pat = re.compile(r"\[sim\] t=([\d.]+)s .*xy=\(([-+\d.]+),([-+\d.]+)\) yaw=([-+\d.]+) pelvis_z=([\d.]+)")
out = []
for row in (L / "motions.tsv").read_text().splitlines():
    k, ref, n, a, b = row.split("\t"); a, b = int(a), int(b)
    win = lines[max(a - 1, 0):b]
    s = [m.groups() for m in (pat.search(x) for x in win) if m]
    fell = any("fallen" in x for x in win)
    if not s:
        out.append({"k": int(k), "ref": ref, "error": "no sim lines"}); continue
    x0, y0, yaw0 = float(s[0][1]), float(s[0][2]), float(s[0][3]); x1, y1, yaw1 = float(s[-1][1]), float(s[-1][2]), float(s[-1][3])
    c, si = math.cos(math.radians(-yaw0)), math.sin(math.radians(-yaw0)); dx, dy = x1 - x0, y1 - y0
    r = {"k": int(k), "ref": ref, "frames": int(n), "start_xy": [x0, y0], "start_yaw_deg": yaw0, "end_xy": [x1, y1], "end_yaw_deg": yaw1,
         "moved_m": [round(c * dx - si * dy, 3), round(si * dx + c * dy, 3)], "turned_deg": round((yaw1 - yaw0 + 180) % 360 - 180, 1),
         "min_pelvis_z_m": min(float(v[4]) for v in s), "end_pelvis_z_m": float(s[-1][4]), "fell": fell}
    out.append(r)
    print(f"motion {k} {Path(ref).name}: moved ({r['moved_m'][0]:+.3f}, {r['moved_m'][1]:+.3f}) m, turned {r['turned_deg']:+.1f} deg, "
          f"min pelvis z {r['min_pelvis_z_m']:.3f} m, end {r['end_pelvis_z_m']:.3f} m, fell: {'YES' if fell else 'no'}")
(L / "probe.json").write_text(json.dumps(out, indent=1))
EOF
echo "PROBE DONE"
