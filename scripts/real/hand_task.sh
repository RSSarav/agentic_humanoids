#!/usr/bin/env bash
# Workstation entry for the G1's Inspire hands: find them, read them, move the fingers. Walkthrough: docs/inspire_hands.md.
# It commands the hands only; it never touches the robot's body controller.
#
#   scripts/real/hand_task.sh net                        # this computer on the robot network? robot and hands answering?
#   scripts/real/hand_task.sh probe [--serial all]       # read-only: which hands answer, and their spec
#   scripts/real/hand_task.sh status                     # read-only: angles, forces, errors, temperatures
#   scripts/real/hand_task.sh wiggle [--delta 200]       # MOVES each finger a little and back, PASS/FAIL per joint
#   scripts/real/hand_task.sh move --pose open|half|close
#   scripts/real/hand_task.sh clear                      # clear latched faults
#   scripts/real/hand_task.sh calibrate                  # MOVES: opens the hands, zeroes the fingertip force sensors
#   scripts/real/hand_task.sh grasp                      # MOVES: opens, closes fingers then thumb; HELD or EMPTY
#   scripts/real/hand_task.sh track --at 12.5:right:grasp --at 20:right:release --start-on CSV
#                                                        # MOVES: timed actions from a reference playback's start
#
# Arguments after the command go to scripts/real/robot/inspire_hand.py. The hands come from configs/real/hosts.env:
#   AH_HAND_LEFT / AH_HAND_RIGHT   tcp:IP | serial:PORT | rtu:PORT   (default: Unitree's G1 Ethernet addresses)
#   AH_HAND_RUN_ON                 local (this computer reaches the hands: Ethernet hands, or an adapter plugged in here)
#                                  robot (run on AH_ROBOT over ssh: hands on the robot computer's USB serial ports)
# On the robot nothing is installed: the tool is piped to the robot's python3 over ssh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
HOSTS="${AH_HOSTS_FILE:-$REPO/configs/real/hosts.env}"   # AH_HOSTS_FILE: another profile (the sim robot)
if [ -f "$HOSTS" ]; then
  while IFS='=' read -r k v; do [ -n "${!k+set}" ] || export "$k=$v"; done < <(grep -E '^AH_[A-Z0-9_]+=' "$HOSTS" | sed 's/ *#.*//')
else
  echo "note: no configs/real/hosts.env, using defaults (Ethernet hands, run here)"
fi
AH_HAND_RUN_ON="${AH_HAND_RUN_ON:-local}"
AH_HAND_LEFT="${AH_HAND_LEFT-tcp:192.168.123.210}"      # set either to empty in hosts.env to leave that hand out
AH_HAND_RIGHT="${AH_HAND_RIGHT-tcp:192.168.123.211}"
AH_ROBOT="${AH_ROBOT:-}"
AH_ROBOT_NET="${AH_ROBOT_NET:-192.168.123}"
TOOL="$HERE/robot/inspire_hand.py"
SSH=(ssh -o ConnectTimeout=5 -o BatchMode=yes)
AH_ROBOT_KEY="${AH_ROBOT_KEY:-}"                          # private key for the robot login, when it is not a default one
[ -z "$AH_ROBOT_KEY" ] || SSH+=(-i "${AH_ROBOT_KEY/#\~/$HOME}" -o IdentitiesOnly=yes)

tool() {  # run inspire_hand.py where the hands are
  if [ "$AH_HAND_RUN_ON" = robot ]; then
    [ -n "$AH_ROBOT" ] || { echo "AH_HAND_RUN_ON=robot needs AH_ROBOT in configs/real/hosts.env"; exit 2; }
    local q; q="$(printf '%q ' "$@")"   # quoted for the robot's shell, so a glob or ~ reaches the tool as typed
    "${SSH[@]}" "$AH_ROBOT" "python3 - $q" < "$TOOL"
  else
    python3 "$TOOL" "$@"
  fi
}
H=()
[ -z "$AH_HAND_LEFT" ] || H+=(--hand "left=$AH_HAND_LEFT")
[ -z "$AH_HAND_RIGHT" ] || H+=(--hand "right=$AH_HAND_RIGHT")
need_hands() { [ ${#H[@]} -gt 0 ] || { echo "no hand configured (AH_HAND_LEFT / AH_HAND_RIGHT)"; exit 2; }; }
up() { if [ "$(uname)" = Darwin ]; then ping -c 1 -t 1 "$1" >/dev/null 2>&1; else ping -c 1 -W 1 "$1" >/dev/null 2>&1; fi; }

cmd_net() {
  echo "== this computer on $AH_ROBOT_NET.x"
  local mine; mine="$( (ifconfig 2>/dev/null || ip -4 addr) | grep -o "inet $AH_ROBOT_NET\.[0-9]*" | head -1 || true)"
  if [ -n "$mine" ]; then echo "  ok: ${mine#inet }"; else
    echo "  NO address on $AH_ROBOT_NET.x: plug the Ethernet cable into the robot and give the adapter a manual"
    echo "  address, e.g. $AH_ROBOT_NET.222, mask 255.255.255.0, no router (macOS: System Settings > Network)"
  fi
  echo "== robot network"
  for h in "161 G1 locomotion computer (PC1)" "164 G1 development computer (PC2)" "210 left hand (Ethernet)" "211 right hand (Ethernet)"; do
    if up "$AH_ROBOT_NET.${h%% *}"; then echo "  $AH_ROBOT_NET.${h%% *} answers   ${h#* }"; else echo "  $AH_ROBOT_NET.${h%% *} silent    ${h#* }"; fi
  done
  echo "== robot login ${AH_ROBOT:-(AH_ROBOT not set)}"
  if [ -n "$AH_ROBOT" ] && "${SSH[@]}" "$AH_ROBOT" true 2>/dev/null; then
    "${SSH[@]}" "$AH_ROBOT" 'echo "  ok: $(hostname), $(python3 --version 2>&1)";
      ls /dev/ttyUSB* /dev/ttyACM* 2>/dev/null | sed "s/^/  serial port /" || true; ls /dev/ttyUSB* /dev/ttyACM* >/dev/null 2>&1 || echo "  no USB serial ports";
      id -nG | grep -qw dialout && echo "  user in dialout (may open serial ports)" || echo "  user NOT in dialout: serial ports need sudo";
      pgrep -af "inspire_g1|inspire_h1|inspire_hand|Headless_driver" | grep -v pgrep | sed "s/^/  NOTE hand driver running (stop it before using a serial hand): /" || true'
  elif [ -n "$AH_ROBOT" ]; then
    echo "  no key login. Once, in your own terminal (asks for the robot password):  ssh-copy-id ${AH_ROBOT_KEY:+-i $AH_ROBOT_KEY.pub }$AH_ROBOT"
  fi
}

case "${1:-}" in
  net) cmd_net ;;
  probe) shift; tool probe "$@" ;;
  status | clear) c="$1"; shift; need_hands; tool "$c" "${H[@]}" "$@" ;;
  wiggle | move | calibrate | grasp | track)
    c="$1"; shift; need_hands
    case " $* " in *" --yes "*) ;; *)
      read -r -p "About to $c ${H[*]} (run on: $AH_HAND_RUN_ON). Hands clear of people, cables and the table? Type yes: " a
      [ "$a" = yes ] || { echo "not moved"; exit 2; }; set -- "$@" --yes ;;
    esac
    tool "$c" "${H[@]}" "$@" ;;
  *) sed -n '2,15p' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
