#!/usr/bin/env bash
#
# Read-only check that this Ubuntu machine can run the reference stream against SONIC's deployment binary.
# Installs and changes nothing. The setup it checks: docs/modules/deploy.md, "Bring-up on an Ubuntu machine".
#
#   scripts/deploy/preflight.sh sim     # binary and MuJoCo on this machine
#   scripts/deploy/preflight.sh real    # binary on this machine, G1 on the wired 192.168.123.x network
#
# Environment (default): PYTHON (.envs/deploy/bin/python), SONIC_DIR (submodules/GR00T-WholeBodyControl),
# TensorRT_ROOT (~/TensorRT), ROBOT_IP (192.168.123.164).
# One line per check, [OK  ] / [WARN] / [FAIL]; exit code 1 if any line is FAIL.

set -uo pipefail

AH_ROOT="${AH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
MODE="${1:-}"
if [[ "${MODE}" != sim && "${MODE}" != real ]]; then
  sed -n '3,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
  exit 2
fi

PYTHON="${PYTHON:-${AH_ROOT}/.envs/deploy/bin/python}"
SONIC_DIR="${SONIC_DIR:-${AH_ROOT}/submodules/GR00T-WholeBodyControl}"
TRT="${TensorRT_ROOT:-${HOME}/TensorRT}"
ROBOT_IP="${ROBOT_IP:-192.168.123.164}"
DEPLOY_DIR="${SONIC_DIR}/gear_sonic_deploy"
N_FAIL=0

ok() { echo "[OK  ] $*"; }
warn() { echo "[WARN] $*"; }
fail() { echo "[FAIL] $*"; N_FAIL=$((N_FAIL + 1)); }

# Publisher side: the interpreter that will run scripts/deploy/publish_reference.py.
if "${PYTHON}" -c 'import numpy, scipy, zmq, agentic_humanoids.deploy' 2>/dev/null; then
  ok "publisher: ${PYTHON} imports numpy, scipy, zmq, agentic_humanoids.deploy"
else
  fail "publisher: ${PYTHON} cannot import numpy, scipy, zmq, agentic_humanoids.deploy (pip install -e '.[deploy]')"
fi

# SONIC checkout at the commit the stream was written against.
pin="$(awk '$1 == "GR00T-WholeBodyControl" {print $3}' "${AH_ROOT}/scripts/remote/clifford/submodules.pins")"
head="$(git -C "${SONIC_DIR}" rev-parse HEAD 2>/dev/null)"
if [[ -z "${head}" ]]; then
  fail "sonic: no checkout at ${SONIC_DIR}"
elif [[ "${head}" != "${pin}" ]]; then
  fail "sonic: at ${head:0:10}, pinned ${pin:0:10}"
else
  ok "sonic: at ${head:0:10} (pin)"
fi

# Files deploy.sh passes to the binary. An .onnx under 1 MB is a failed download or an LFS pointer.
for f in policy/release/model_decoder.onnx policy/release/model_encoder.onnx \
  planner/target_vel/V2/planner_sonic.onnx policy/release/observation_config.yaml; do
  path="${DEPLOY_DIR}/${f}"
  if [[ ! -f "${path}" ]]; then
    fail "model: ${f} missing (python download_from_hf.py in the SONIC checkout)"
  elif [[ "${f}" == *.onnx && "$(wc -c < "${path}")" -lt 1000000 ]]; then
    fail "model: ${f} is under 1 MB"
  else
    ok "model: ${f}"
  fi
done

# Without --input-type zmq, deploy.sh plays reference/example/. Before `git lfs pull` its CSVs are LFS pointers.
csv="$(find "${DEPLOY_DIR}/reference/example" -name joint_pos.csv 2>/dev/null | head -1)"
if [[ -z "${csv}" ]]; then
  fail "motions: no joint_pos.csv under gear_sonic_deploy/reference/example"
elif [[ "$(head -c 7 "${csv}")" == version ]]; then
  fail "motions: reference/example holds Git LFS pointers (git lfs pull in the SONIC checkout)"
else
  ok "motions: reference/example"
fi

# Upstream requires these exact TensorRT versions: others give wrong inference.
case "$(uname -m)" in
  x86_64) trt_want="10.13" ;;
  *) trt_want="10.7 10.13" ;;   # Jetson Orin, Thor
esac
hdr="$(find "${TRT}" -name NvInferVersion.h 2>/dev/null | head -1)"
if [[ -z "${hdr}" ]]; then
  fail "tensorrt: no NvInferVersion.h under ${TRT} (set TensorRT_ROOT)"
else
  trt_ver="$(awk '/#define NV_TENSORRT_MAJOR/ {a = $3} /#define NV_TENSORRT_MINOR/ {b = $3} END {print a "." b}' "${hdr}")"
  if [[ " ${trt_want} " == *" ${trt_ver} "* ]]; then
    ok "tensorrt: ${trt_ver} at ${TRT}"
  else
    fail "tensorrt: ${trt_ver} at ${TRT}, upstream requires ${trt_want}"
  fi
fi

if gpu="$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1)" && [[ -n "${gpu}" ]]; then
  ok "gpu: ${gpu}"
else
  fail "gpu: nvidia-smi found no GPU (the binary runs the policy with TensorRT on CUDA)"
fi

if [[ -x "${DEPLOY_DIR}/target/release/g1_deploy_onnx_ref" ]]; then
  ok "binary: built"
else
  warn "binary: not built yet; deploy.sh builds it on first run (gear_sonic_deploy/scripts/install_deps.sh first)"
fi

if [[ "${MODE}" == sim ]]; then
  if [[ -x "${SONIC_DIR}/.venv_sim/bin/python" ]]; then
    ok "sim: .venv_sim present"
  else
    fail "sim: no .venv_sim in the SONIC checkout (bash install_scripts/install_mujoco_sim.sh)"
  fi
else
  # Upstream: a simulator left running conflicts with the robot on the same DDS topics.
  if pgrep -f run_sim_loop.py > /dev/null; then
    fail "robot: run_sim_loop.py is running; stop it before deploying to the robot"
  else
    ok "robot: no MuJoCo sim loop running"
  fi
  # deploy.sh real takes the interface holding a 192.168.123.x address and, finding none, any other one.
  link="$(ip -4 -o addr show 2>/dev/null | awk '$4 ~ /^192\.168\.123\./ {print $2 " " $4; exit}')"
  if [[ -z "${link}" ]]; then
    fail "robot: no interface on 192.168.123.x (give the wired interface a static address, e.g. 192.168.123.222/24)"
  else
    ok "robot: interface ${link}"
  fi
  if ping -c 1 -W 1 "${ROBOT_IP}" > /dev/null 2>&1; then
    ok "robot: ${ROBOT_IP} answers ping"
  else
    fail "robot: ${ROBOT_IP} does not answer ping"
  fi
fi

if [[ "${N_FAIL}" -eq 0 ]]; then
  echo "PREFLIGHT ${MODE}: PASS"
else
  echo "PREFLIGHT ${MODE}: FAIL (${N_FAIL})"
  exit 1
fi
