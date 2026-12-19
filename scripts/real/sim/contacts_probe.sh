#!/usr/bin/env bash
# One run of the contact-settings check (scripts/real/sim/README.md "Contact settings"): brings the sim robot + UI up
# with the given contact cone / impratio, presses Init in the UI (headless Chromium, scripts/real/sim/sim_shots.py:
# controller in tmux, 'yes', Init Done, planner start = stand, gantry released 3 s later), then sends the same planner
# commands every run, each marked in the sim record:
#   stand 60 s  ->  walk 1.0 m forward (open loop, configs/walk.yaml speed)  ->  turn +90 deg (open loop, 30 deg steps)
#   ->  squat (IDEL_SQUAT, 0.40 m) 6 s  ->  stand up 6 s  ->  walk tracking: 0.15 / 0.30 / 0.50 / 1.0 m forward and
#   0.20 m left, each as the task loop sends it (closed loop on leg odometry)
# then the report (contacts_report.py) and sim_ui.sh down. Open loop on purpose: the same commands for every setting,
# so the measured (ground-truth) motion shows what the contact solver changes.
#
#   scripts/real/sim/contacts_probe.sh stock_a pyramidal 1        # SONIC's own contact setting
#   scripts/real/sim/contacts_probe.sh elliptic_a                 # the scene default (elliptic, impratio 10: demo setting)
#   AH_PROBE_SWEEP=1 scripts/real/sim/contacts_probe.sh sweep_stock   # only: open-loop speed x duration walks
#     (AH_PROBE_SWEEP_LIST="0.3:0.5:0,0.35:0.9:90" = speed m/s : seconds : direction deg, + left, 180 back)
#   AH_PROBE_TRACK=1 scripts/real/sim/contacts_probe.sh walk_fixed      # only: the task loop's walks + turns, truth vs odometry
#
# Needs: the setup of README "Setting up a new machine", Playwright for sim_shots.py (PW_PY [.tmp/pw_venv/bin/python],
# PLAYWRIGHT_BROWSERS_PATH [.tmp/pw_browsers]). Output: logs/sim_robot/contacts/<label>/ (record, sim log, report.json,
# Init screenshots).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
LABEL="${1:?usage: contacts_probe.sh <label> [cone impratio]}"; CONE="${2:-}"; IMP="${3:-}"
OUT="$REPO/logs/sim_robot/contacts/$LABEL"; LOGS="$REPO/logs/sim_robot"
PW_PY="${PW_PY:-$REPO/.tmp/pw_venv/bin/python}"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$REPO/.tmp/pw_browsers}"
mkdir -p "$OUT"

AH_SIM_CONE="$CONE" AH_SIM_IMPRATIO="$IMP" "$HERE/sim_ui.sh" up | tee "$OUT/up.log"
SIMLOG="$(ls -t "$LOGS"/*.sim.log | head -1)"; REC="${SIMLOG%.sim.log}.npz"; MARKS="$REC.marks"
PROFILE="$REPO/configs/real/hosts.sim.env"
key() { grep -E "^$1=" "$PROFILE" | tail -1 | cut -d= -f2-; }
SIM_PY="$(key AH_ROBOT_SIM_PY)"; RDIR="$(key AH_ROBOT_DIR)"; PORT="$(key AH_ROBOT_ZMQ_PORT)"
PLAN=("$SIM_PY" "$RDIR/ah_tools/sonic_planner.py")
mark() { echo "$*" >> "$MARKS"; echo "[probe] $(date +%T) $*"; }
trap '"$HERE/sim_ui.sh" down >/dev/null 2>&1 || true' EXIT

# the same command files every run
PYTHONPATH="$REPO/src" "$REPO/.envs/sonic/bin/python" - "$OUT" <<'EOF'
import json, math, os, sys
from pathlib import Path
from agentic_humanoids.orchestrator.walk import load_walk_config, plan_walk
out = Path(sys.argv[1]); cfg = load_walk_config(); gx, gy = cfg.goal_xy_m
w = plan_walk([gx + 1.0, gy, 1.0], cfg); w.pop("closed_loop", None)   # 1.0 m forward, open loop
(out / "walk.json").write_text(json.dumps(w))
(out / "turn.json").write_text(json.dumps({"kind": "turn", "turn_deg": 90.0, "heartbeat_hz": cfg.heartbeat_hz}))
(out / "squat.json").write_text(json.dumps({"kind": "posture", "posture": "squat", "height_m": 0.40, "transition_s": 3.0}))
tracks = [(0.15, 0.0), (0.30, 0.0), (0.50, 0.0), (1.0, 0.0), (0.0, 0.20)]   # forward / left (m), closed loop
if os.environ.get("AH_PROBE_TRACK") == "1":   # walk-accuracy proof: short / sideways / backward walks and small turns
    tracks = [(0.15, 0.0), (0.30, 0.0), (0.50, 0.0), (0.0, 0.20), (0.0, -0.20), (-0.20, 0.0), (0.10, 0.0), (15.0, "turn"),
              (-30.0, "turn")]
for k, (dx, dy) in enumerate(tracks):
    if dy == "turn":   # the task loop's planner turn (configs/taskloop_motion.yaml walk.turn)
        t = {"kind": "turn", "turn_deg": dx, "mode": 0, "heartbeat_hz": 20.0, "step_deg": 30.0, "displacement_m": [0.0, 0.0],
             "closed_loop": {"tol_deg": 6.0, "settle_s": 1.0, "still_deg_s": 3.0, "step_max_s": 5.0, "min_correction_deg": 6.0,
                             "max_corrections": 1}}
        (out / f"track_{k}.json").write_text(json.dumps(t))
        continue
    (out / f"track_{k}.json").write_text(json.dumps(plan_walk([gx + dx, gy + dy, 1.0], cfg)))
if os.environ.get("AH_PROBE_SWEEP") == "1":   # open-loop planner commands from standstill: speed x duration (SLOW_WALK)
    sweep = [(0.12, 2.5, 0), (0.15, 2.0, 0), (0.20, 1.5, 0), (0.20, 0.8, 0), (0.30, 1.0, 0), (0.30, 0.5, 0), (0.20, 1.0, 90)]
    sweep = [[s] for s in sweep]
    if os.environ.get("AH_PROBE_SWEEP_LIST"):   # "speed:seconds:direction_deg[+speed:seconds:direction_deg],..."
        sweep = [[tuple(float(x) for x in sg.split(":")) for sg in it.split("+")]
                 for it in os.environ["AH_PROBE_SWEEP_LIST"].split(",")]
    for k, item in enumerate(sweep):
        segs, dx, dy = [], 0.0, 0.0
        for v, T, ang in item:
            u = [round(math.cos(math.radians(ang)), 6), round(math.sin(math.radians(ang)), 6), 0.0]
            segs.append({"name": "walk", "mode": cfg.planner_mode, "movement": u, "facing": list(cfg.facing), "speed": v,
                         "duration_s": T})
            dx, dy = dx + v * T * u[0], dy + v * T * u[1]
        segs.append({"name": "settle", "mode": 0, "movement": [0.0, 0.0, 0.0], "facing": list(cfg.facing), "speed": -1.0,
                     "duration_s": 2.0})
        (out / f"track_{k}.json").write_text(json.dumps({"displacement_m": [round(dx, 3), round(dy, 3)],
            "distance_m": math.hypot(dx, dy), "segments": segs, "heartbeat_hz": cfg.heartbeat_hz, "needed": True,
            "error": None, "sweep": [list(x) for x in item]}))
print("walk:", w["displacement_m"], [(s["name"], round(s["duration_s"], 2), s["speed"]) for s in w["segments"]])
EOF
[ -s "$OUT/walk.json" ] || { echo "contacts_probe: plan files failed"; exit 1; }

URL="http://127.0.0.1:${AH_SIM_UI_PORT:-8202}"
for _ in $(seq 120); do curl -s -o /dev/null "$URL" && break; sleep 1; done   # the UI needs ~10-30 s to serve
curl -s -o /dev/null "$URL" || { echo "contacts_probe: UI not up at $URL"; exit 1; }
mark "init (UI)"
"$PW_PY" "$HERE/sim_shots.py" --url "http://127.0.0.1:${AH_SIM_UI_PORT:-8202}" --out "$OUT/ui" --shot-dir "$LOGS/shots" \
  --name init --click '#btn-bringup' --every 10 --duration 240 --until "init: robot standing" --tail 2 > "$OUT/init.log" 2>&1
grep -q "page shows" "$OUT/init.log" || { echo "contacts_probe: Init did not reach 'robot standing' (see $OUT/init.log)"; exit 1; }
for _ in $(seq 30); do grep -q "gantry released" "$SIMLOG" && break; sleep 1; done
grep -q "gantry released" "$SIMLOG" || { echo "contacts_probe: gantry never released"; exit 1; }
if [ "${AH_PROBE_SWEEP:-0}" = 1 ]; then   # speed x duration sweep only (open loop; truth from the record)
  sleep 5
  for f in "$OUT"/track_*.json; do
    k="$(basename "$f" .json)"; k="${k#track_}"
    d="$("$SIM_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["displacement_m"])' "$f")"
    mark "track $k $d"; "${PLAN[@]}" walk "$f" --port "$PORT" > "$OUT/track_$k.log" 2>&1 || true; sleep 2
  done
  mark "end"; sleep 3; cp "$SIMLOG" "$OUT/sim.log"; sleep 2; cp "$REC" "$OUT/record.npz"
  "$SIM_PY" "$HERE/contacts_report.py" "$OUT/record.npz" --sim-log "$OUT/sim.log" --track-only --label "$LABEL" \
    --out "$OUT/report.json"
  exit 0
fi
if [ "${AH_PROBE_TRACK:-0}" = 1 ]; then sleep 5; else
mark "stand 60 s"; sleep 56
# the UI after ~60 s of free standing (head-camera panel, status) + a MuJoCo render of the same moment (shot dir)
"$PW_PY" "$HERE/sim_shots.py" --url "http://127.0.0.1:${AH_SIM_UI_PORT:-8202}" --out "$OUT/ui" --shot-dir "$LOGS/shots" \
  --name stood60 --every 1 --duration 0 --settle 3 --tail 0 > "$OUT/stood60.log" 2>&1 || true
sleep 1; cp "$LOGS/shots/stood60_00_mujoco.png" "$OUT/ui/" 2>/dev/null || true
mark "walk 1.0 m"; "${PLAN[@]}" walk "$OUT/walk.json" --port "$PORT" > "$OUT/walk.log" 2>&1; sleep 2
mark "turn +90 deg"; "${PLAN[@]}" walk "$OUT/turn.json" --port "$PORT" > "$OUT/turn.log" 2>&1; sleep 2
mark "squat 0.40 m"; "${PLAN[@]}" walk "$OUT/squat.json" --port "$PORT" > "$OUT/squat.log" 2>&1; sleep 6
mark "stand up"; "${PLAN[@]}" release --port "$PORT" > "$OUT/release.log" 2>&1; sleep 6
fi
# walk tracking: the task loop's own walk command (closed loop on leg odometry from rt/lowstate, committed steps below
# odom_commit_below_m), ground truth from the record against the odometry's own estimate (track_<k>_odom.json)
export AH_PROBE_MARKS="$MARKS"   # sonic_planner.py's own steps (pulse / steer / idle) into the record
for f in $(ls "$OUT"/track_[0-9]*.json | grep -v _odom | sort -V); do
  k="$(basename "$f" .json)"; k="${k#track_}"
  d="$("$SIM_PY" -c 'import json,sys; p=json.load(open(sys.argv[1])); print(p["displacement_m"] if p.get("kind") != "turn" else [0.0, 0.0])' "$f")"
  mark "track $k $d"
  CYCLONEDDS_HOME="$(key AH_ROBOT_CYCLONEDDS_HOME)" "${PLAN[@]}" walk "$f" --port "$PORT" \
    --odom-iface "$(key AH_ROBOT_IFACE)" --log "$OUT/track_${k}_odom.json" > "$OUT/track_$k.log" 2>&1 || true
  sleep 2
done
mark "end"; sleep 3
cp "$SIMLOG" "$OUT/sim.log"; sleep 2; cp "$REC" "$OUT/record.npz"
if [ "${AH_PROBE_TRACK:-0}" = 1 ]; then
  "$SIM_PY" "$HERE/contacts_report.py" "$OUT/record.npz" --sim-log "$OUT/sim.log" --track-only --label "$LABEL" --out "$OUT/report.json"
else
  "$SIM_PY" "$HERE/contacts_report.py" "$OUT/record.npz" --sim-log "$OUT/sim.log" --walk "$OUT/walk.json" \
    --label "$LABEL" --out "$OUT/report.json"
fi
