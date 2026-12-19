#!/usr/bin/env bash
#
# Builds what the sim robot behind the real UI (scripts/real/sim/sim_ui.sh) needs on a new x86 Linux machine with an
# NVIDIA GPU, all under .envs/ (git-ignored) with no sudo:
#
#   sim_py     .envs/sonic_sim             Python 3.10 venv: MuJoCo, unitree_sdk2py + cyclonedds 0.10.2 (no wheels for
#                                          newer Pythons), pyzmq, gear_sonic[sim]'s dependencies (gear_sonic itself is
#                                          imported from the checkout: sim_robot.py --wbc-dir), huggingface_hub
#   toolchain  .envs/deploy_toolchain      conda-forge build deps (micromamba), TensorRT 10.13.3.9 (GR00T requires
#                                          exactly 10.13; the CUDA 12.9 tarball has Blackwell sm_120 kernels), ONNX
#                                          Runtime 1.16.3, and deploy_env.sh (AH_DEPLOY_ENV_SH)
#   deploy     .envs/gear_sonic_deploy     a COPY of submodules/GR00T-WholeBodyControl/gear_sonic_deploy (the submodule
#                                          is never modified), the SONIC models from Hugging Face (policy/release,
#                                          planner/target_vel/V2), the three local patches, the x86 build
#                                          (target/release/g1_deploy_onnx_ref)
#
# Usage: scripts/env/install_sim_robot_env.sh [sim_py] [toolchain] [deploy]     (no argument: all three, in order)
# Needs: submodules/GR00T-WholeBodyControl at the pinned commit (scripts/remote/clifford/submodules.pins), uv, curl,
#        cmake, g++, internet (PyPI, conda-forge, developer.download.nvidia.com, github.com releases, huggingface.co).
# sim_ui.sh finds all three at these default paths; a configs/real/hosts.env key (AH_SIM_PY, AH_DEPLOY_ENV_SH,
# AH_SONIC_DEPLOY_DIR, AH_GR00T_WBC_DIR) overrides one.

set -euo pipefail

# shellcheck source=scripts/env/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

readonly SIM_PY="${ENVS_DIR}/sonic_sim/bin/python"
readonly TOOLCHAIN="${ENVS_DIR}/deploy_toolchain"
readonly DEPLOY="${ENVS_DIR}/gear_sonic_deploy"
readonly TENSORRT_VERSION="10.13.3.9"
readonly TENSORRT_CUDA="12.9"
readonly ONNXRUNTIME_VERSION="1.16.3"
readonly MICROMAMBA_URL="https://micro.mamba.pm/api/micromamba/linux-64/latest"

step_sim_py() {
  make_venv sonic_sim 3.10
  log "sonic_sim: torch (CPU: the sim needs none on the GPU) + gear_sonic[sim] dependencies + unitree_sdk2py"
  "${UV}" pip install --python "${SIM_PY}" --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0"
  # gear_sonic/pyproject.toml (dependencies + [sim]); mujoco as on the server where the sim robot was tuned
  "${UV}" pip install --python "${SIM_PY}" "numpy==1.26.4" "scipy==1.15.3" joblib tqdm easydict loguru \
    "mujoco==3.16.0" tyro pin pyyaml pyzmq msgpack msgpack-numpy opencv-python huggingface_hub "imageio[ffmpeg]" \
    "cyclonedds==0.10.2"
  # unitree_sdk2py as a path entry (what an editable install does, without writing *.egg-info into the submodule; a
  # wheel of it misses subpackages: measured "cannot import name 'b2'"); its dependencies are installed above
  "${UV}" pip uninstall --python "${SIM_PY}" unitree_sdk2py 2>/dev/null || true
  local site; site="$("${SIM_PY}" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  realpath "${SONIC_DIR}/external_dependencies/unitree_sdk2_python" > "${site}/unitree_sdk2py.pth"
  "${SIM_PY}" -c "import mujoco, cyclonedds, unitree_sdk2py, zmq, cv2, yaml; print('sonic_sim ok: mujoco', mujoco.__version__)"
}

step_toolchain() {
  local opt="${TOOLCHAIN}/opt" dl="${TOOLCHAIN}/dl" mm="${TOOLCHAIN}/bin/micromamba"
  mkdir -p "${opt}" "${dl}" "${TOOLCHAIN}/bin"
  if [[ ! -x "${mm}" ]]; then
    log "micromamba -> ${mm}"
    curl -sSL "${MICROMAMBA_URL}" | tar -xj -C "${TOOLCHAIN}" bin/micromamba
  fi
  if [[ ! -d "${opt}/onnxruntime-linux-x64-${ONNXRUNTIME_VERSION}" ]]; then
    log "ONNX Runtime ${ONNXRUNTIME_VERSION}"
    curl -sSL "https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/onnxruntime-linux-x64-${ONNXRUNTIME_VERSION}.tgz" \
      | tar -xz -C "${opt}"
  fi
  if [[ ! -d "${opt}/TensorRT-${TENSORRT_VERSION}" ]]; then
    local tgz="${dl}/TensorRT-${TENSORRT_VERSION}.tar.gz"
    if [[ ! -s "${tgz}" ]] || ! gzip -t "${tgz}" 2>/dev/null; then
      log "TensorRT ${TENSORRT_VERSION} (CUDA ${TENSORRT_CUDA}, ~6 GB)"
      curl -sSL -o "${tgz}" "https://developer.download.nvidia.com/compute/machine-learning/tensorrt/${TENSORRT_VERSION%.*}/tars/TensorRT-${TENSORRT_VERSION}.Linux.x86_64-gnu.cuda-${TENSORRT_CUDA}.tar.gz"
    fi
    tar -xzf "${tgz}" -C "${opt}"
    rm -f "${tgz}"
  fi
  # msgpack-cxx includes boost/predef (measured: the build fails without libboost-headers)
  local pkgs=(eigen msgpack-cxx libboost-headers zeromq cppzmq gtest zlib nlohmann_json "cuda-version=${TENSORRT_CUDA}"
              cuda-cudart-dev "cuda-nvcc-dev_linux-64=${TENSORRT_CUDA}" cmake pkg-config)
  local verb=create; [[ -d "${TOOLCHAIN}/conda/conda-meta" ]] && verb=install
  log "conda-forge build dependencies (CUDA ${TENSORRT_CUDA} runtime + headers): micromamba ${verb}"
  MAMBA_ROOT_PREFIX="${TOOLCHAIN}/mamba" "${mm}" "${verb}" -y -p "${TOOLCHAIN}/conda" -c conda-forge "${pkgs[@]}"
  # the deploy's CMake expects the standard CUDA toolkit layout
  mkdir -p "${TOOLCHAIN}/cuda"
  ln -sfn ../conda/targets/x86_64-linux/include "${TOOLCHAIN}/cuda/include"
  ln -sfn ../conda/targets/x86_64-linux/lib "${TOOLCHAIN}/cuda/lib64"
  cat > "${TOOLCHAIN}/deploy_env.sh" <<EOF
#!/usr/bin/env bash
# Paths to build or run SONIC's C++ deploy (written by scripts/env/install_sim_robot_env.sh). Source it.
_t="\$(cd "\$(dirname "\${BASH_SOURCE[0]}")" && pwd)"
export TensorRT_ROOT="\${_t}/opt/TensorRT-${TENSORRT_VERSION}"
export onnxruntime_ROOT="\${_t}/opt/onnxruntime-linux-x64-${ONNXRUNTIME_VERSION}"
export CUDAToolkit_ROOT="\${_t}/cuda"
export CUDA_HOME="\${_t}/cuda"
export CMAKE_PREFIX_PATH="\${_t}/conda\${CMAKE_PREFIX_PATH:+:\${CMAKE_PREFIX_PATH}}"
export PKG_CONFIG_PATH="\${_t}/conda/lib/pkgconfig\${PKG_CONFIG_PATH:+:\${PKG_CONFIG_PATH}}"
export CMAKE_POLICY_VERSION_MINIMUM=3.5
export PATH="\${_t}/conda/bin:\${PATH}"
export LD_LIBRARY_PATH="\${TensorRT_ROOT}/lib:\${onnxruntime_ROOT}/lib:\${_t}/cuda/lib64:\${_t}/conda/lib\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}"
unset _t
EOF
  log "toolchain ok: ${TOOLCHAIN}/deploy_env.sh"
}

step_deploy() {
  [[ -x "${SIM_PY}" ]] || { log "run the sim_py step first (the model download uses its huggingface_hub)"; exit 1; }
  [[ -f "${TOOLCHAIN}/deploy_env.sh" ]] || { log "run the toolchain step first"; exit 1; }
  log "deploy copy ${DEPLOY} (from ${SONIC_DIR}/gear_sonic_deploy)"
  mkdir -p "${DEPLOY}"
  # --ignore-existing: a rerun keeps the copy's patched sources and downloaded models (no full rebuild)
  rsync -a --ignore-existing --exclude build --exclude target "${SONIC_DIR}/gear_sonic_deploy/" "${DEPLOY}/"
  if [[ ! -s "${DEPLOY}/policy/release/model_decoder.onnx" || ! -s "${DEPLOY}/planner/target_vel/V2/planner_sonic.onnx" ]]; then
    log "SONIC models from Hugging Face (nvidia/GEAR-SONIC: policy/release + planner/target_vel/V2)"
    "${SIM_PY}" "${SONIC_DIR}/download_from_hf.py" --output-dir "${DEPLOY}"
  fi
  bash "${AH_ROOT}/scripts/real/deploy_patches/apply_all.sh" "${DEPLOY}"
  (
    # shellcheck disable=SC1091
    source "${TOOLCHAIN}/deploy_env.sh"
    cmake -S "${DEPLOY}" -B "${DEPLOY}/build" -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
      -DCUDA_RUNTIME_LIBRARY="${TOOLCHAIN}/cuda/lib64/libcudart.so" -DCUDA_INCLUDE_DIR="${TOOLCHAIN}/cuda/include"
    cmake --build "${DEPLOY}/build" -j "$(nproc)" --target g1_deploy_onnx_ref
  )
  local bin="${DEPLOY}/target/release/g1_deploy_onnx_ref"
  [[ -x "${bin}" ]] || { log "build produced no ${bin}"; exit 1; }
  log "deploy ok: ${bin} (SoftStop $(grep -ac SoftStop "${bin}"), HistoryPad $(grep -ac HistoryPad "${bin}"))"
}

main() {
  local steps=("$@")
  [[ ${#steps[@]} -gt 0 ]] || steps=(sim_py toolchain deploy)
  for s in "${steps[@]}"; do
    case "${s}" in
      sim_py | toolchain | deploy) "step_${s}" ;;
      *) echo "unknown step ${s} (sim_py | toolchain | deploy)" >&2; exit 2 ;;
    esac
  done
}

main "$@"
