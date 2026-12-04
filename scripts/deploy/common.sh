# Shared by the scripts in this directory. Source it; do not run it.
#
# Environment (default): SONIC_DIR (submodules/GR00T-WholeBodyControl), TensorRT_ROOT (~/TensorRT),
# PYTHON (.envs/deploy/bin/python), ROBOT_IP (192.168.123.164).

AH_ROOT="${AH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
SONIC_DIR="${SONIC_DIR:-${AH_ROOT}/submodules/GR00T-WholeBodyControl}"
DEPLOY_DIR="${SONIC_DIR}/gear_sonic_deploy"
TRT="${TensorRT_ROOT:-${HOME}/TensorRT}"
PYTHON="${PYTHON:-${AH_ROOT}/.envs/deploy/bin/python}"
ROBOT_IP="${ROBOT_IP:-192.168.123.164}"
HOST_IP_EXAMPLE="192.168.123.222"      # the address upstream's docs give the machine that runs the binary
BINARY="${DEPLOY_DIR}/target/release/g1_deploy_onnx_ref"
PINS="${AH_ROOT}/scripts/remote/clifford/submodules.pins"

# Files deploy.sh passes to the binary, relative to gear_sonic_deploy/.
MODEL_FILES=(policy/release/model_decoder.onnx policy/release/model_encoder.onnx
  planner/target_vel/V2/planner_sonic.onnx policy/release/observation_config.yaml)

# upstream's install_deps.sh puts `just` in /usr/local/bin; uv's installer uses ~/.local/bin.
export PATH="${HOME}/.local/bin:/usr/local/bin:${PATH}"

sonic_url() { awk '$1 == "GR00T-WholeBodyControl" {print $2}' "${PINS}"; }
sonic_pin() { awk '$1 == "GR00T-WholeBodyControl" {print $3}' "${PINS}"; }

# TensorRT versions upstream requires on this architecture; others give wrong inference.
trt_want() {
  case "$(uname -m)" in
    x86_64) echo "10.13" ;;
    *) echo "10.7 10.13" ;;   # Jetson Orin, Thor
  esac
}

# "major.minor" of the TensorRT under $1, empty if there is none.
trt_version() {
  local hdr
  hdr="$(find "$1" -name NvInferVersion.h -print -quit 2>/dev/null)"
  [[ -n "${hdr}" ]] || return 0
  awk '/#define NV_TENSORRT_MAJOR/ {a = $3} /#define NV_TENSORRT_MINOR/ {b = $3} END {print a "." b}' "${hdr}"
}

trt_version_ok() { [[ -n "$1" && " $(trt_want) " == *" $1 "* ]]; }

# One line "<file> missing" or "<file> is under 1 MB" per bad model file (an .onnx that small is a failed
# download or an LFS pointer); nothing if all are in place.
model_problems() {
  local f path
  for f in "${MODEL_FILES[@]}"; do
    path="${DEPLOY_DIR}/${f}"
    if [[ ! -f "${path}" ]]; then
      echo "${f} missing"
    elif [[ "${f}" == *.onnx && "$(wc -c < "${path}")" -lt 1000000 ]]; then
      echo "${f} is under 1 MB"
    fi
  done
}

# "ok", "missing" or "pointers" for the example motions deploy.sh plays unless --input-type zmq.
example_motions_state() {
  local csv
  csv="$(find "${DEPLOY_DIR}/reference/example" -name joint_pos.csv -print -quit 2>/dev/null)"
  if [[ -z "${csv}" ]]; then
    echo missing
  elif [[ "$(head -c 7 "${csv}")" == version ]]; then
    echo pointers
  else
    echo ok
  fi
}

# Number of TensorRT engines the binary has cached next to the models (it writes three on its first launch).
engine_count() { find "${DEPLOY_DIR}/policy" "${DEPLOY_DIR}/planner" -name '*.trt' 2>/dev/null | wc -l | tr -d ' '; }

# "<interface> <address/prefix>" for each interface on the G1's network.
robot_links() { ip -4 -o addr show 2>/dev/null | awk '$4 ~ /^192\.168\.123\./ {print $2 " " $4}'; }

# Wired interfaces that could be cabled to the robot, with their link state.
wired_interfaces() {
  ip -o link show 2>/dev/null | awk -F': ' '$2 ~ /^(en|eth)/ {
    state = ($0 ~ /LOWER_UP/) ? "cable connected" : "no cable"; print $2 " (" state ")" }'
}
