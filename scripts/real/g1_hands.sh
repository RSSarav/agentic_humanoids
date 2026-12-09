#!/usr/bin/env bash
# Hand part of scripts/real/g1_task.sh. Sourced by it: uses its robot / server / sv / SCP / SPY / TOOLS, _press_hand
# and cmd_gripper. Three things a plan can ask of the hands:
#   - a hand schedule, <step>/hand_schedule.json next to a pick's motion: timed actions fired while the motion plays;
#   - hand steps, summary.json "hand_steps" with when "now" (close_hand / open_hand): hand_skill.py commands run on
#     their own, before or after the plan's motion, or alone when the plan has no motion (a hand-only plan);
#   - nothing (a press): these functions then only look; they change nothing and start nothing.
# push puts what the robot needs in <AH_ROBOT_DIR>/logs/ah_hand/<run>/ (hand_schedule.json, hand_steps.json, and the
# marker hand_only for a plan without a motion); logs and results of the run land there too.
# Guides: docs/real_robot.md "A pick run: the hands during the motion" and "Hand skills: close_hand / open_hand".

_hand_dir() { echo "$AH_ROBOT_DIR/logs/ah_hand/$1"; }
_hand_py() { echo "cd $AH_SERVER_REPO && PYTHONPATH=src $AH_PY -m agentic_humanoids.real.$1"; }  # a planning-machine module

_plan_kind() {  # <run>: read the plan once: PLAN_MOTION (step folder, - = hand-only), PLAN_STEPS (count), PLAN_SCHED (yes|no)
  [ "${PLAN_RUN:-}" = "$1" ] && return 0
  local out; out="$(server "$(_hand_py hand_steps) kind runs/real/$1")" || out=""
  read -r PLAN_MOTION PLAN_STEPS PLAN_SCHED <<< "$out" || true
  case "${PLAN_SCHED:-}" in yes|no) PLAN_RUN="$1"; return 0 ;; esac
  echo "could not read the hand part of plan $1 on the planning machine: stopping" >&2; exit 1
}
_hand_only_plan() { _plan_kind "$1"; [ "$PLAN_MOTION" = - ]; }  # the plan has hand steps and no motion

_hand_probe() {  # <run>: look once at what push left on the robot for this run: HAND_HAS (file names, space-separated)
  [ "${HAND_PROBED:-}" = "$1" ] && return 0
  local out hd; hd="$(_hand_dir "$1")"
  out="$(robot "cd $hd 2>/dev/null && ls hand_schedule.json hand_steps.json hand_only 2>/dev/null; echo checked")" || out=""
  case "$out" in *checked) HAND_HAS=" $(echo $out) "; HAND_PROBED="$1"; return 0 ;; esac
  echo "could not check $hd on the robot: stopping, a plan must not run without its hand part" >&2; exit 1
}
_hand_has() { case "$HAND_HAS" in *" $1 "*) return 0 ;; esac; return 1; }
_has_hands() { _hand_probe "$1"; _hand_has hand_schedule.json || _hand_has hand_steps.json; }  # a pick, or hand steps
_hand_only_run() { _hand_probe "$1"; _hand_has hand_only; }                                    # pushed without a motion

_hand_files() {  # refresh what every hand skill reads on the robot: the grasp library and the hand addresses
  local js
  js="$(server "$SPY -c 'import sys, json; sys.path.insert(0, \"src\"); from agentic_humanoids.real.grasp_library import load_grasp_library as l; print(json.dumps(l().robot_json()))'")" \
    || { echo "could not export the grasp library (configs/real/hand_grasps.yaml) on the planning machine: no hand skill run"; return 1; }
  echo "$js" | robot "cat > $TOOLS/hand_grasps.json.new && mv $TOOLS/hand_grasps.json.new $TOOLS/hand_grasps.json"
  # gripper.json: as cmd_gripper writes it
  js="$(server "$SPY -c 'import sys, json; sys.path.insert(0, \"src\"); from agentic_humanoids.real.config import load_real_config as l; print(json.dumps(l().gripper.robot_json()))'")" || js=""
  if [ -n "$js" ]; then echo "$js" | robot "cat > $TOOLS/gripper.json.new && mv $TOOLS/gripper.json.new $TOOLS/gripper.json"
  else echo "(could not read the gripper config on the planning machine: using the robot's last gripper.json / built-in defaults)"; fi
}

_hand_cmd() {  # g1_task.sh hand <hand_skill.py arguments>: the scripted hand skill on the robot, by hand
  local extra="" ok
  case "${1:-}" in
    list) ;;
    grasp|release|preshape)
      extra=" --config $TOOLS/gripper.json"
      case " $* " in *" --yes "*) ;; *)
        read -r -p "About to '$*' on the robot: the hand(s) move. Object in place, fingers and cables clear? Type 'yes': " ok
        [ "$ok" = "yes" ] || { echo "nothing moved"; return 1; }
        extra="$extra --yes" ;;
      esac ;;
    *) echo "usage: g1_task.sh hand list | grasp --type T --hand H | release --hand H | preshape --type T --hand H (docs/hand_skills.md)"; return 2 ;;
  esac
  _hand_files || return 1
  robot "python3 $TOOLS/hand_skill.py $(printf '%q ' "$@")--grasps $TOOLS/hand_grasps.json$extra"
}

_hand_steps_ask() {  # <run>: list the plan's hand steps (read on the robot) and ask before any of them moves a hand
  local list ok hd; hd="$(_hand_dir "$1")"
  list="$(robot "python3 $TOOLS/hand_run.py steps $hd/hand_steps.json --list" </dev/null)" \
    || { echo "could not read $hd/hand_steps.json on the robot: nothing run (scripts/real/g1_task.sh setup installs hand_run.py)"; return 1; }
  echo "Hand steps of plan $1 (hand_skill.py on the robot):"
  echo "$list" | sed 's/^/  /'
  read -r -p "The hand(s) will move. Object in place, fingers and cables clear, E-stop in hand? Type 'yes': " ok
  [ "$ok" = "yes" ] || { echo "not run"; return 1; }
}

_run_hand_steps() {  # <run>: a hand-only plan: run its hand steps in order (no controller needed, the body does not move)
  local hd; hd="$(_hand_dir "$1")"
  echo "== plan $1 has no motion: running its hand steps"
  _hand_steps_ask "$1" || return 1
  _hand_files || return 1
  robot "python3 $TOOLS/hand_run.py steps $hd/hand_steps.json --out $hd --yes"
}

_pick_stream() {  # <run> <stream_motion.py arguments>: a motion with a hand part: steps, hand state, stream, steps
  local hd b before="" hands=""; hd="$(_hand_dir "$1")"
  if _hand_has hand_steps.json; then _hand_steps_ask "$1" || return 1; fi
  _hand_files || return 1
  if _hand_has hand_schedule.json; then
    before="$(robot "python3 $TOOLS/hand_run.py before $hd/hand_schedule.json")" \
      || { echo "could not read $hd/hand_schedule.json on the robot: not streaming (scripts/real/g1_task.sh setup installs hand_run.py)"; return 1; }
    hands=" --hands $hd/hand_schedule.json --hand-out $hd"
  fi
  if _hand_has hand_steps.json; then  # plan order: a hand step before the motion runs before the motion's own hand state is set
    robot "python3 $TOOLS/hand_run.py steps $hd/hand_steps.json --phase before --out $hd --yes" \
      || { echo "a hand step before the motion did not succeed: not streaming"; return 1; }
  fi
  if [ -n "$hands" ]; then
    for b in $before; do  # <hand>:<open|close>
      echo "== ${b%%:*} hand ${b##*:} before the motion (hand schedule)"
      cmd_gripper "${b%%:*}" "${b##*:}" || { echo "could not ${b##*:} the ${b%%:*} hand: not streaming (the plan starts from that hand state)"; return 1; }
    done
  else
    _press_hand || return 1  # no schedule: the motion is treated as a press, as without hand steps
  fi
  robot "python3 $TOOLS/stream_motion.py $2$hands" || return $?
  if _hand_has hand_steps.json; then  # after the motion: hand_run.py waits until the motion has ended (plus its margin)
    robot "python3 $TOOLS/hand_run.py steps $hd/hand_steps.json --phase after --motion ${2%% *}${hands:+ --sent $hd/motion_sent.json} --out $hd --yes"
  fi
}

_push_hands() {  # <run> <step dir on the planning machine>: make the run's hand folder on the robot match the plan
  local hd f js want=""; hd="$(_hand_dir "$1")"
  _plan_kind "$1"; _hand_probe "$1"
  [ "$PLAN_SCHED" = yes ] && want="$want hand_schedule.json"
  [ "$PLAN_STEPS" != 0 ] && want="$want hand_steps.json"
  [ "$PLAN_MOTION" = - ] && want="$want hand_only"
  for f in hand_schedule.json hand_steps.json hand_only; do  # left by an earlier plan under this run name: must not play
    case "$want " in *" $f "*) ;; *) if _hand_has "$f"; then robot "rm -f $hd/$f"; HAND_PROBED=""; fi ;; esac
  done
  [ -n "$want" ] || return 0
  HAND_PROBED=""
  robot "mkdir -p $hd"
  if [ "$PLAN_SCHED" = yes ]; then
    "${SCP[@]}" -3 "$(sv "$2/hand_schedule.json")" "$AH_ROBOT:$hd/hand_schedule.json"
    robot "test -s $hd/hand_schedule.json" || { echo "copy of the hand schedule to the robot failed"; return 1; }
  fi
  if [ "$PLAN_STEPS" != 0 ]; then
    js="$(server "$(_hand_py hand_steps) export runs/real/$1")" || { echo "the plan's hand steps cannot be run as written: nothing pushed for them"; return 1; }
    echo "$js" | robot "cat > $hd/hand_steps.json.new && mv $hd/hand_steps.json.new $hd/hand_steps.json"
    robot "test -s $hd/hand_steps.json" || { echo "copy of the hand steps to the robot failed"; return 1; }
  fi
  if [ "$PLAN_MOTION" = - ]; then robot "touch $hd/hand_only"; fi
}

_push_hand_only() {  # <run>: push of a plan without a motion: no reference to copy, only its hand steps
  local hd; hd="$(_hand_dir "$1")"
  _push_hands "$1" "" || return 1
  echo
  echo "READY on the robot: the hand steps of plan $1 ($hd/hand_steps.json). No motion: the body does not move."
  server "$(_hand_py hand_steps) describe runs/real/$1" | sed 's/^/  /' || true
  cat <<EOF
Run them, object in place, E-stop in hand (asks for yes; no controller needed):  scripts/real/g1_task.sh run $1
Results: $hd/<step>_result.json on the robot.
Afterwards: scripts/real/g1_task.sh review $1
EOF
}

_push_hands_note() {  # <run> <step dir>: after push's READY text, what the hands will do and when
  local hd; hd="$(_hand_dir "$1")"
  _plan_kind "$1"
  if [ "$PLAN_SCHED" = yes ]; then
    echo
    echo "HANDS: this plan moves the hands (schedule on the robot: $hd/hand_schedule.json):"
    server "$(_hand_py hand_review) --describe $2/hand_schedule.json" | sed 's/^/  /' \
      || echo "  (could not list the actions: see $2/hand_schedule.json)"
    cat <<EOF
stream / run set the 'before' hand state, then fire the timed actions from the moment the motion is sent; log and
result: $hd/ on the robot (review fetches and checks them).
run_real.sh + T (the first way above) does not move the hands. By hand, NOT VERIFIED on the robot: set the 'before'
state from here (scripts/real/g1_task.sh gripper <hand> <open|close>), then in a second terminal on the robot, once
run_real.sh waits for keys and before pressing T:
  python3 $TOOLS/inspire_hand.py track --config $TOOLS/gripper.json --track $hd/hand_schedule.json --start-on '$AH_ROBOT_DIR/logs/real_*/motion_playing.csv' --yes --log $hd/hand_log.jsonl --result $hd/hand_result.json
EOF
  fi
  if [ "$PLAN_STEPS" != 0 ]; then
    echo
    echo "HAND STEPS: stream / run also run these on the robot (they ask for yes first; run_real.sh + T does not):"
    server "$(_hand_py hand_steps) describe runs/real/$1" | sed 's/^/  /' || true
    echo "A step after the motion starts once the motion's last frame is due plus a margin (hand_run.py --margin-s),"
    echo "counted from the send when the motion has a hand schedule, else from the return of the stream command."
  fi
}

_review_hands() {  # <run> <step> <robot_logs dir on the planning machine>: fetch and review what the hands did
  local step="$AH_SERVER_REPO/runs/real/$1/$2" rc=0 hd; hd="$(_hand_dir "$1")"
  _plan_kind "$1"
  [ "$PLAN_SCHED" = yes ] || [ "$PLAN_STEPS" != 0 ] || return 0
  echo "== hand review: $AH_ROBOT:$hd -> planning machine $3/hand"
  server "rm -rf $3/hand && mkdir -p $3/hand"
  "${SCP[@]}" -3 "$AH_ROBOT:$hd/*" "$(sv "$3/hand/")" || echo "   no hand files under $hd on the robot"
  if [ "$PLAN_SCHED" = yes ]; then
    server "$(_hand_py hand_review) $step/hand_schedule.json $3/hand/hand_result.json --out $step/hand_review.json" || rc=1
  fi
  if [ "$PLAN_STEPS" != 0 ]; then
    server "$(_hand_py hand_steps) review runs/real/$1 $3/hand --out runs/real/$1/hand_steps_review.json" || rc=1
  fi
  return $rc
}

_review_hand_only() { _review_hands "$1" - "$AH_SERVER_REPO/runs/real/$1/robot_logs"; }  # <run>: no motion logs to check
