#!/usr/bin/env bash
# Stand-in for `ssh` that runs the robot command on THIS computer: the sim robot profile (configs/real/hosts.sim.env,
# AH_ROBOT_SSH) points the real UI's robot link here, so every robot command (tmux + run_real.sh, sonic_planner.py,
# the lowstate stream, file copies into AH_ROBOT_DIR) runs locally against scripts/real/sim/sim_robot.py, unchanged.
# Takes ssh's argument form: options (dropped), the destination (ignored), the remote command (run with bash -c).
# A master request (-N) and control commands (-O exit / check) succeed at once: there is no connection to share.
#   local_ssh.sh -o BatchMode=yes sim@localhost 'echo hi'      # -> hi
master=0
while [ $# -gt 0 ]; do
  case "$1" in
    -o|-E|-p|-i|-l|-S|-F|-J|-L|-R|-D|-b|-c|-e|-m|-W|-w) shift 2 ;;
    -O) exit 0 ;;
    -N) master=1; shift ;;
    -*) shift ;;
    *) break ;;
  esac
done
[ $master = 1 ] && exit 0
shift   # the destination
# The robot's login shell has a python3 with numpy + pyzmq (the ah_tools scripts run as "python3 ..."): the sim profile
# puts gear_sonic's sim interpreter first on PATH as python3 (AH_SIM_ROBOT_BIN, set by sim_ui.sh for the UI process).
[ -n "${AH_SIM_ROBOT_BIN:-}" ] && export PATH="$AH_SIM_ROBOT_BIN:$PATH"
exec bash -c "$*"
