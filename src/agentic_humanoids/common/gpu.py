"""Shared-host GPU/process helpers (issue 126; rules from ``internal/01_environment_setup.md`` section 5/7).

Rules encoded here:

* Isaac processes must see **exactly one** GPU (``cudaErrorTooManyPeers`` otherwise):
  ``CUDA_VISIBLE_DEVICES=<n> CUDA_DEVICE_ORDER=PCI_BUS_ID OMNI_KIT_ACCEPT_EULA=YES``.
* GPUs 8 and 9 are the usable ones (GPU 8 is shared with another user -> keep memory modest).
* JAX must not preallocate (``XLA_PYTHON_CLIENT_PREALLOCATE=false``).
* ``/tmp/isaaclab_app_launcher.lock`` must stay mode 0666.
* ``AH_GPU=<n>`` overrides the choice.

Pure python (subprocess + stdlib); ``nvidia-smi`` is only invoked by :func:`query_gpus`.

Example:
    >>> from agentic_humanoids.common.gpu import parse_nvidia_smi_csv, pick_gpu, isaac_env
    >>> csv = "8, 9500, 49140, 50\\n9, 900, 49140, 10"
    >>> gpus = parse_nvidia_smi_csv(csv)
    >>> pick_gpu(min_free_gb=20, gpus=gpus)
    9
    >>> isaac_env(9)["CUDA_VISIBLE_DEVICES"]
    '9'
"""

from __future__ import annotations

import os
import stat
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from agentic_humanoids.common.errors import AHError, service_unavailable

__all__ = [
    "GpuInfo",
    "parse_nvidia_smi_csv",
    "query_gpus",
    "pick_gpu",
    "isaac_env",
    "jax_env",
    "apply_env",
    "ensure_isaac_lock_permissions",
    "ISAAC_LOCK_PATH",
    "DEFAULT_PREFERRED_GPUS",
]

# Legitimate absolute path: hard-coded by upstream SONIC/Isaac Lab (eval_agent_trl.py); kept mode 0666 for other users.
ISAAC_LOCK_PATH = "/tmp/isaaclab_app_launcher.lock"
DEFAULT_PREFERRED_GPUS = (8, 9)
_NVSMI_ARGS = [
    "nvidia-smi",
    "--query-gpu=index,memory.used,memory.total,utilization.gpu",
    "--format=csv,noheader,nounits",
]


@dataclass(frozen=True)
class GpuInfo:
    """One GPU's state (memory in MiB).

    Example:
        >>> GpuInfo(8, 9500, 49140, 50).free_gb > 38
        True
    """

    index: int
    mem_used_mb: float
    mem_total_mb: float
    util_pct: float

    @property
    def free_gb(self) -> float:
        """Free memory in GiB."""
        return (self.mem_total_mb - self.mem_used_mb) / 1024.0


def parse_nvidia_smi_csv(text: str) -> list[GpuInfo]:
    """Parse ``nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits``.

    Example:
        >>> [g.index for g in parse_nvidia_smi_csv("0, 1, 100, 0\\n1, 50, 100, 5")]
        [0, 1]
    """
    out = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        out.append(GpuInfo(int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3] or 0)))
    return out


def query_gpus(timeout_s: float = 10.0) -> list[GpuInfo]:
    """Run ``nvidia-smi`` and parse it.

    Raises:
        AHError: ``SERVICE_UNAVAILABLE`` if ``nvidia-smi`` is missing or fails.
    """
    try:
        r = subprocess.run(
            _NVSMI_ARGS, capture_output=True, text=True, timeout=timeout_s, check=True
        )
    except (OSError, subprocess.SubprocessError) as e:
        raise AHError(service_unavailable(f"nvidia-smi failed: {e}", stage="sim")) from e
    return parse_nvidia_smi_csv(r.stdout)


def pick_gpu(
    min_free_gb: float = 20.0,
    prefer: Iterable[int] = DEFAULT_PREFERRED_GPUS,
    *,
    gpus: list[GpuInfo] | None = None,
    environ: Mapping[str, str] | None = None,
) -> int:
    """Choose one GPU index.

    Order: ``AH_GPU`` override; else the preferred GPU with enough free memory and lowest memory use; else the
    least-loaded *other* GPU with enough free memory; else raise.

    Raises:
        AHError: ``SERVICE_UNAVAILABLE`` if no GPU has ``min_free_gb`` free.

    Example:
        >>> g = parse_nvidia_smi_csv("8, 9500, 49140, 50\\n9, 900, 49140, 10\\n3, 100, 49140, 0")
        >>> pick_gpu(20, prefer=[8, 9], gpus=g, environ={}), pick_gpu(20, prefer=[8, 9], gpus=g[:1] + g[2:], environ={})
        (9, 8)
        >>> pick_gpu(20, gpus=g, environ={"AH_GPU": "3"})
        3
    """
    env = os.environ if environ is None else environ
    if env.get("AH_GPU", "").strip():
        return int(env["AH_GPU"])
    gpus = query_gpus() if gpus is None else gpus
    ok = [g for g in gpus if g.free_gb >= min_free_gb]
    pref = list(prefer)
    cand = [g for g in ok if g.index in pref]
    if not cand:
        cand = ok
    if not cand:
        raise AHError(
            service_unavailable(
                f"no GPU with >= {min_free_gb} GB free",
                stage="sim",
                detail={"gpus": {g.index: round(g.free_gb, 1) for g in gpus}},
            )
        )
    return min(cand, key=lambda g: (g.mem_used_mb, g.util_pct, g.index)).index


def isaac_env(gpu: int, tmpdir: str | os.PathLike | None = None) -> dict[str, str]:
    """Env vars for an Isaac Sim / Isaac Lab process on one GPU.

    Example:
        >>> e = isaac_env(8); e["CUDA_VISIBLE_DEVICES"], e["CUDA_DEVICE_ORDER"], e["WANDB_MODE"]
        ('8', 'PCI_BUS_ID', 'disabled')
    """
    e = {
        "CUDA_VISIBLE_DEVICES": str(int(gpu)),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "OMNI_KIT_ACCEPT_EULA": "YES",
        "WANDB_MODE": "disabled",
    }
    if tmpdir is not None:
        e["TMPDIR"] = str(tmpdir)
    return e


def jax_env(gpu: int) -> dict[str, str]:
    """Env vars for a JAX/torch generation process on one GPU (no JAX preallocation).

    Example:
        >>> jax_env(9)["XLA_PYTHON_CLIENT_PREALLOCATE"]
        'false'
    """
    return {
        "CUDA_VISIBLE_DEVICES": str(int(gpu)),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }


def apply_env(env: Mapping[str, str]) -> None:
    """``os.environ.update(env)`` (call before importing torch/jax/isaac).

    Example:
        >>> apply_env({"AH_DEMO_VAR": "1"}); os.environ["AH_DEMO_VAR"]
        '1'
    """
    os.environ.update(env)


def ensure_isaac_lock_permissions(path: str | os.PathLike = ISAAC_LOCK_PATH) -> Path:
    """Create the Isaac app-launcher lock if needed and chmod it to 0666.

    Example:
        >>> import tempfile, os
        >>> p = ensure_isaac_lock_permissions(os.path.join(tempfile.mkdtemp(), "lock"))
        >>> oct(p.stat().st_mode & 0o777)
        '0o666'
    """
    p = Path(path)
    p.touch(exist_ok=True)
    try:
        os.chmod(
            p,
            stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IWGRP | stat.S_IROTH | stat.S_IWOTH,
        )
    except PermissionError:  # owned by another user; fine if it is already 0666
        if (p.stat().st_mode & 0o666) != 0o666:
            raise
    return p
