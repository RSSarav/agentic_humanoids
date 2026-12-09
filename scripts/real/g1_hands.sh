#!/usr/bin/env bash
# Hand part of scripts/real/g1_task.sh for pick plans. Sourced by it: uses its robot / server / sv / SCP / TOOLS and
# cmd_gripper. A pick step has <step>/hand_schedule.json on the planning machine (written by the planner); push copies
# it to <AH_ROBOT_DIR>/logs/ah_hand/<run>/ on the robot, where the hand log and result of the run land too.
# For a run without a schedule (a press) these functions only look: they change nothing and start nothing.
# How a pick run goes: docs/real_robot.md, "A pick run: the hands during the motion".

_hand_dir() { echo "$AH_ROBOT_DIR/logs/ah_hand/$1"; }

_hand_file() {  # _hand_file <robot|server> <file>: 0 = there, 1 = not there; stops everything if the machine did not answer
  local out; out="$("$1" "test -f $2 && echo yes || echo no")" || out=""
  case "$out" in yes) return 0 ;; no) return 1 ;; esac
  echo "could not check for $2 ($1 did not answer): stopping, a pick must not run without its hand schedule" >&2; exit 1
}

_has_hands() { _hand_file robot "$(_hand_dir "$1")/hand_schedule.json"; }  # the pushed run is a pick

_pick_stream() {  # _pick_stream <run> <stream_motion.py arguments>: set the schedule's 'before' hand states, then stream
  local hd b before; hd="$(_hand_dir "$1")"
  before="$(robot "python3 $TOOLS/hand_run.py before $hd/hand_schedule.json")" \
    || { echo "could not read $hd/hand_schedule.json on the robot: not streaming (scripts/real/g1_task.sh setup installs hand_run.py)"; return 1; }
  for b in $before; do  # <hand>:<open|close>
    echo "== ${b%%:*} hand ${b##*:} before the motion (hand schedule)"
    cmd_gripper "${b%%:*}" "${b##*:}" || { echo "could not ${b##*:} the ${b%%:*} hand: not streaming (the plan starts from that hand state)"; return 1; }
  done
  robot "python3 $TOOLS/stream_motion.py $2 --hands $hd/hand_schedule.json --hand-out $hd"
}

HAND_PUSHED=0
_push_hands() {  # _push_hands <run> <step dir on the planning machine>: copy the step's hand schedule to the robot
  local hs="$2/hand_schedule.json" hd; hd="$(_hand_dir "$1")"
  HAND_PUSHED=0
  if _hand_file server "$hs"; then
    robot "mkdir -p $hd"
    "${SCP[@]}" -3 "$(sv "$hs")" "$AH_ROBOT:$hd/hand_schedule.json"
    robot "test -s $hd/hand_schedule.json" || { echo "copy of the hand schedule to the robot failed"; return 1; }
    HAND_PUSHED=1
  elif _has_hands "$1"; then  # this run name was a pick before and is a press now: its old schedule must not play
    robot "rm -f $hd/hand_schedule.json"
  fi
}

_push_hands_note() {  # _push_hands_note <run> <step dir>: after push's READY text, what the hands will do and when
  [ "$HAND_PUSHED" = 1 ] || return 0
  local hd; hd="$(_hand_dir "$1")"
  echo
  echo "HANDS: this plan moves the hands (schedule on the robot: $hd/hand_schedule.json):"
  server "cd $AH_SERVER_REPO && PYTHONPATH=src $AH_PY -m agentic_humanoids.real.hand_review --describe $2/hand_schedule.json" | sed 's/^/  /' \
    || echo "  (could not list the actions: see $2/hand_schedule.json)"
  cat <<EOF
stream / run set the 'before' hand state, then fire the timed actions from the moment the motion is sent; log and
result: $hd/ on the robot (review fetches and checks them).
run_real.sh + T (the first way above) does not move the hands. By hand, NOT VERIFIED on the robot: set the 'before'
state from here (scripts/real/g1_task.sh gripper <hand> <open|close>), then in a second terminal on the robot, once
run_real.sh waits for keys and before pressing T:
  python3 $TOOLS/inspire_hand.py track --config $TOOLS/gripper.json --track $hd/hand_schedule.json --start-on '$AH_ROBOT_DIR/logs/real_*/motion_playing.csv' --yes --log $hd/hand_log.jsonl --result $hd/hand_result.json
EOF
}

_review_hands() {  # _review_hands <run> <step> <robot_logs dir on the planning machine>: a pick also reviews its hands
  local step="$AH_SERVER_REPO/runs/real/$1/$2" hd; hd="$(_hand_dir "$1")"
  _hand_file server "$step/hand_schedule.json" || return 0
  echo "== hand review: $AH_ROBOT:$hd -> planning machine $3/hand"
  server "mkdir -p $3/hand"
  "${SCP[@]}" -3 "$AH_ROBOT:$hd/hand_*" "$(sv "$3/hand/")" || echo "   no hand files under $hd on the robot"
  server "cd $AH_SERVER_REPO && PYTHONPATH=src $AH_PY -m agentic_humanoids.real.hand_review $step/hand_schedule.json $3/hand/hand_result.json --out $step/hand_review.json"
}
