#!/usr/bin/env bash
#
# Read-only check that this machine can run SONIC's deployment binary. Installs and changes nothing.
# What it checks is set up by scripts/deploy/setup_sonic.sh (docs/modules/deploy.md, "Bring-up on an Ubuntu
# machine").
#
#   scripts/deploy/preflight.sh build             # the install: checkout, models, TensorRT, GPU, binary
#   scripts/deploy/preflight.sh sim               # build + the MuJoCo simulator environment
#   scripts/deploy/preflight.sh real              # build + the wired link to the G1
#   scripts/deploy/preflight.sh real --stream     # also the Python that runs scripts/deploy/publish_reference.py
#
# Environment (default): PYTHON (.envs/deploy/bin/python), SONIC_DIR (submodules/GR00T-WholeBodyControl),
# TensorRT_ROOT (~/TensorRT), ROBOT_IP (192.168.123.164).
# One line per check, [OK  ] / [WARN] / [FAIL]; exit code 1 if any line is FAIL.

set -uo pipefail

# shellcheck source=scripts/deploy/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

MODE="${1:-}"
STREAM=0
[[ "${2:-}" == --stream ]] && STREAM=1
if [[ "${MODE}" != build && "${MODE}" != sim && "${MODE}" != real ]] || [[ -n "${2:-}" && "${STREAM}" -eq 0 ]]; then
  sed -n '3,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
  exit 2
fi

N_FAIL=0
ok() { echo "[OK  ] $*"; }
warn() { echo "[WARN] $*"; }
fail() { echo "[FAIL] $*"; N_FAIL=$((N_FAIL + 1)); }

# SONIC checkout at the commit the stream was written against.
pin="$(sonic_pin)"
head="$(git -C "${SONIC_DIR}" rev-parse HEAD 2>/dev/null)"
if [[ -z "${head}" ]]; then
  fail "sonic: no checkout at ${SONIC_DIR}"
elif [[ "${head}" != "${pin}" ]]; then
  fail "sonic: at ${head:0:10}, pinned ${pin:0:10}"
else
  ok "sonic: at ${head:0:10} (pin)"
fi

problems="$(model_problems)"
if [[ -n "${problems}" ]]; then
  while IFS= read -r line; do
    fail "model: ${line} (python download_from_hf.py in the SONIC checkout)"
  done <<< "${problems}"
else
  ok "model: decoder, encoder, planner and observation config"
fi

case "$(example_motions_state)" in
  ok) ok "motions: reference/example" ;;
  pointers) fail "motions: reference/example holds Git LFS pointers (git lfs pull in the SONIC checkout)" ;;
  *) fail "motions: no joint_pos.csv under gear_sonic_deploy/reference/example" ;;
esac

trt_ver="$(trt_version "${TRT}")"
if [[ -z "${trt_ver}" ]]; then
  fail "tensorrt: no NvInferVersion.h under ${TRT} (set TensorRT_ROOT)"
elif ! trt_version_ok "${trt_ver}"; then
  fail "tensorrt: ${trt_ver} at ${TRT}, upstream requires $(trt_want)"
elif [[ -z "$(find -L "${TRT}/lib" -maxdepth 2 -name 'libnvinfer.so*' -print -quit 2> /dev/null)" ]]; then
  fail "tensorrt: ${trt_ver} headers at ${TRT} but no libnvinfer.so under ${TRT}/lib (incomplete unpack)"
else
  ok "tensorrt: ${trt_ver} at ${TRT}"
fi

if gpu="$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1)" && [[ -n "${gpu}" ]]; then
  ok "gpu: ${gpu}"
else
  fail "gpu: nvidia-smi found no GPU (the binary runs the policy with TensorRT on CUDA)"
fi

# deploy.sh starts upstream's installer (sudo, downloads) when one of these is missing.
missing_tools=""
for tool in just cmake clang git; do
  command -v "${tool}" > /dev/null 2>&1 || missing_tools+=" ${tool}"
done
if [[ -n "${missing_tools}" ]]; then
  fail "tools: not on PATH:${missing_tools} (scripts/deploy/setup_sonic.sh)"
else
  ok "tools: just, cmake, clang, git"
fi

if [[ -x "${BINARY}" ]]; then
  ok "binary: built"
else
  fail "binary: ${BINARY#"${AH_ROOT}"/} not built (scripts/deploy/setup_sonic.sh)"
fi

engines="$(engine_count)"
if [[ "${engines}" -ge 3 ]]; then
  ok "engines: ${engines} TensorRT engines cached"
else
  warn "engines: ${engines} of 3 cached; the next launch converts the models first (scripts/deploy/run_sonic.sh warmup)"
fi

if [[ "${STREAM}" -eq 1 ]]; then
  if "${PYTHON}" -c 'import numpy, scipy, zmq, agentic_humanoids.deploy' 2> /dev/null; then
    ok "publisher: ${PYTHON} imports numpy, scipy, zmq, agentic_humanoids.deploy"
  else
    fail "publisher: ${PYTHON} cannot import numpy, scipy, zmq, agentic_humanoids.deploy (pip install -e '.[deploy]')"
  fi
fi

if [[ "${MODE}" == sim ]]; then
  if [[ -x "${SONIC_DIR}/.venv_sim/bin/python" ]]; then
    ok "sim: .venv_sim present"
  else
    fail "sim: no .venv_sim in the SONIC checkout (bash install_scripts/install_mujoco_sim.sh)"
  fi
fi

if [[ "${MODE}" == real ]]; then
  # Upstream: a simulator left running conflicts with the robot on the same DDS topics.
  if pgrep -f run_sim_loop.py > /dev/null; then
    fail "robot: run_sim_loop.py is running; stop it before deploying to the robot"
  else
    ok "robot: no MuJoCo sim loop running"
  fi
  if pgrep -x g1_deploy_onnx_ref > /dev/null; then
    fail "robot: another g1_deploy_onnx_ref is already running"
  else
    ok "robot: no other deployment binary running"
  fi
  # The binary publishes its state on 5557; upstream's troubleshooting lists a bind failure when it is taken.
  listening="$(ss -ltnp 2> /dev/null)"
  if grep -q ':5557[[:space:]]' <<< "${listening}"; then
    fail "robot: TCP port 5557 is already in use ($(grep ':5557[[:space:]]' <<< "${listening}" | awk 'NR == 1 {print $NF}'))"
  else
    ok "robot: TCP port 5557 free"
  fi
  # deploy.sh real takes the interface holding a 192.168.123.x address and, finding none, any other one.
  links="$(robot_links)"
  n_links="$(grep -c . <<< "${links}" || true)"
  if [[ -z "${links}" ]]; then
    fail "robot: no interface on 192.168.123.x. Wired interfaces: $(wired_interfaces | paste -sd, - | sed 's/,/, /g')."
    echo "       Cable one to the G1, then: sudo ip addr add ${HOST_IP_EXAMPLE}/24 dev <interface>"
  elif [[ "${n_links}" -gt 1 ]]; then
    fail "robot: ${n_links} interfaces on 192.168.123.x ($(paste -sd, - <<< "${links}")); deploy.sh takes the first"
  elif [[ "${links#* }" == "${ROBOT_IP}/"* ]]; then
    fail "robot: interface ${links} has the robot's own address; use e.g. ${HOST_IP_EXAMPLE}"
  else
    ok "robot: interface ${links}"
  fi
  if ping -c 1 -W 1 "${ROBOT_IP}" > /dev/null 2>&1; then
    ok "robot: ${ROBOT_IP} answers ping"
  else
    fail "robot: ${ROBOT_IP} does not answer ping (robot powered on and booted? cable in the right port?)"
  fi
fi

if [[ "${N_FAIL}" -eq 0 ]]; then
  echo "PREFLIGHT ${MODE}: PASS"
else
  echo "PREFLIGHT ${MODE}: FAIL (${N_FAIL})"
  exit 1
fi
