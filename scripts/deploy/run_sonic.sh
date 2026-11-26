#!/usr/bin/env bash
#
# Run SONIC's deployment binary with the released checkpoint through upstream's deploy.sh, after
# scripts/deploy/preflight.sh passes. Set up the machine first with scripts/deploy/setup_sonic.sh.
#
#   scripts/deploy/run_sonic.sh warmup          # nothing connected: convert the models to TensorRT engines
#   scripts/deploy/run_sonic.sh sim             # against run_sim_loop.py (MuJoCo) on this machine
#   scripts/deploy/run_sonic.sh real            # the G1 on the wired 192.168.123.x network
#   scripts/deploy/run_sonic.sh sim|real --stream [--zmq-host <publisher address>]
#                                               # track scripts/deploy/publish_reference.py instead of the keyboard
#
# Without --stream the binary plays upstream's example motions from the keyboard. `real` asks for a typed
# confirmation, because the binary moves the robot as soon as it starts.
# Environment (default): as scripts/deploy/preflight.sh.

set -uo pipefail

# shellcheck source=scripts/deploy/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
HERE="$(dirname "${BASH_SOURCE[0]}")"

usage() { sed -n '3,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }

MODE="${1:-}"
[[ "${MODE}" == warmup || "${MODE}" == sim || "${MODE}" == real ]] || usage
shift
STREAM=0
ZMQ_HOST="localhost"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stream) STREAM=1; shift ;;
    --zmq-host) ZMQ_HOST="${2:-}"; [[ -n "${ZMQ_HOST}" ]] || usage; shift 2 ;;
    *) usage ;;
  esac
done
[[ "${MODE}" == warmup && "${STREAM}" -eq 1 ]] && usage

case "${MODE}" in
  warmup) check=(build) ;;
  *) check=("${MODE}") ;;
esac
[[ "${STREAM}" -eq 1 ]] && check+=(--stream)
if ! "${HERE}/preflight.sh" "${check[@]}"; then
  echo "Not starting: fix the FAIL lines above." >&2
  exit 1
fi

deploy_args=(--input-type keyboard)
[[ "${STREAM}" -eq 1 ]] && deploy_args=(--input-type zmq --zmq-host "${ZMQ_HOST}")

echo
case "${MODE}" in
  warmup)
    cat << 'EOF'
WARMUP. No robot and no simulator are involved; nothing moves.
On its first launch the binary converts the three models to TensorRT engines for this GPU, which can take
minutes. Answer Y to deploy.sh. When the output stops and it waits for robot state, press O (or Ctrl-C).
EOF
    deploy_args+=(sim)
    ;;
  sim)
    echo "SIM. Start the simulator first, in another terminal:"
    echo "  (cd ${SONIC_DIR#"${AH_ROOT}"/} && source .venv_sim/bin/activate && python gear_sonic/scripts/run_sim_loop.py)"
    deploy_args+=(sim)
    ;;
  real)
    cat << EOF
REAL ROBOT on $(robot_links).
  * As soon as the binary receives robot state it releases Unitree's motion service and moves every joint to
    the standing pose over 3 s, before any key is pressed.
  * O stops it, and so does any error. After a stop the motors only damp: the robot does not hold itself up.
  * Keep the robot on the hoist for the launch and for the stop, and keep people out of its reach.
EOF
    read -r -p "Type hoist to confirm the robot is hanging on the hoist: " answer
    if [[ "${answer}" != hoist ]]; then
      echo "Not starting."
      exit 1
    fi
    deploy_args+=(real)
    ;;
esac

echo
if [[ "${STREAM}" -eq 1 ]]; then
  echo "Keys in this terminal:  ]  start the policy    Enter  follow the stream    O  stop"
  [[ "${MODE}" == sim ]] && echo "In the MuJoCo window:   9  drop the robot to the ground (after ])"
  echo "Publisher, in another terminal: ${PYTHON#"${AH_ROOT}"/} scripts/deploy/publish_reference.py --motion <CanonicalMotion .npz>"
elif [[ "${MODE}" != warmup ]]; then
  echo "Keys in this terminal:  ]  start the policy    T  play the current example motion    N / P  next / previous"
  echo "                        R  back to the motion's first frame    O  stop"
  [[ "${MODE}" == sim ]] && echo "In the MuJoCo window:   9  drop the robot to the ground (after ])"
fi
echo

export TensorRT_ROOT="${TRT}"
before="$(engine_count)"
(cd "${DEPLOY_DIR}" && bash deploy.sh "${deploy_args[@]}")
status=$?
stty sane 2> /dev/null || true

echo
echo "deploy.sh exited with ${status}"
if [[ "${MODE}" == warmup ]]; then
  after="$(engine_count)"
  if [[ "${after}" -ge 3 ]]; then
    echo "WARMUP DONE: ${after} TensorRT engines cached (${before} before)."
  else
    echo "WARMUP INCOMPLETE: ${after} of 3 TensorRT engines cached. Read the binary's output above for the error." >&2
    exit 1
  fi
fi
exit "${status}"
