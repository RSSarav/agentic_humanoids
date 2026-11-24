#!/usr/bin/env bash
#
# Shell counterpart of agentic_humanoids.common.gpu: export the shared-host env vars for ONE GPU.
# Source it:  source scripts/env/host_env.sh [isaac|jax] [gpu_index]     (default: isaac, $AH_GPU or 0)
# Exports the same variables as isaac_env()/jax_env() in common/gpu.py; also restores the Isaac app-launcher
# lock to mode 666 (isaac mode).
_ah_kind="${1:-isaac}"
_ah_gpu="${2:-${AH_GPU:-0}}"
export CUDA_VISIBLE_DEVICES="${_ah_gpu}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ "${_ah_kind}" == "jax" ]]; then
  export XLA_PYTHON_CLIENT_PREALLOCATE=false
else
  export OMNI_KIT_ACCEPT_EULA=YES
  export WANDB_MODE=disabled
  # Legitimate absolute path: hard-coded by upstream SONIC/Isaac Lab (eval_agent_trl.py); kept mode 0666 for other users.
  touch /tmp/isaaclab_app_launcher.lock 2>/dev/null || true
  chmod 666 /tmp/isaaclab_app_launcher.lock 2>/dev/null || true
fi
unset _ah_kind _ah_gpu
