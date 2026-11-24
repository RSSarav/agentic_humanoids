"""Typed view of ``configs/experiments/sweep.yaml`` (runner settings for issue 094) + repo-relative path helpers.

Paths in the file are relative to the repo root (``$AH_ROOT`` or derived from this package's location); ``$AH_RUNS_DIR``
overrides ``runs_root``. No host-specific absolute path is stored anywhere.

Example:
    >>> c = load_sweep_config()
    >>> c.max_procs, c.jobs_per_gpu, c.runs_per_job, c.gpus, "execute_skill" in c.features
    (10, 2, 12, [4, 5, 6, 7, 9], True)
    >>> c.share_env(), SweepConfig(config_version=1, jobs_per_gpu=1).share_env()
    ({'AH_GPU_SHARE': '2', 'AH_GPU_MIN_FREE_MIB': '6000'}, {'AH_GPU_SHARE': ''})
    >>> c.abs_path(c.run_job).name
    'run_job.sh'
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic import Field

from agentic_humanoids.common.config import ConfigModel, load_config
from agentic_humanoids.common.runs import repo_root

__all__ = ["SweepConfig", "load_sweep_config", "runs_root"]


class SweepConfig(ConfigModel):
    """Runner settings.

    Example:
        >>> SweepConfig(config_version=1).per_run_timeout_s
        600.0
    """

    runs_root: str = "runs"
    python: str = ".envs/sonic/bin/python"
    run_job: str = "scripts/remote/clifford/run_job.sh"
    log_dir: str = "logs"
    log_prefix: str = "eval_"
    gpus: list[int] = [8]
    spare_gpus: list[int] = []
    max_procs: int = 2
    jobs_per_gpu: int = Field(default=2, ge=1)
    gpu_min_free_mib: int = Field(default=6000, ge=0)
    runs_per_job: int = 12
    poll_s: float = 10.0
    busy_retry_s: float = 60.0
    per_run_timeout_s: float = 600.0
    job_retries: int = 1
    isolate: str = ""
    features: dict[str, str] = {}
    backends: dict[str, dict[str, Any]] = {}

    def share_env(self) -> dict[str, str]:
        """Environment for ``run_job.sh``: ``jobs_per_gpu > 1`` -> ``AH_GPU_SHARE`` (at most that many of this checkout's
        jobs per GPU, every other process on it refused) + ``AH_GPU_MIN_FREE_MIB``; 1 -> ``AH_GPU_SHARE`` empty (idle
        GPUs only, also when the caller's shell exported it).

        Example:
            >>> SweepConfig(config_version=1, jobs_per_gpu=3, gpu_min_free_mib=8000).share_env()["AH_GPU_SHARE"]
            '3'
        """
        if self.jobs_per_gpu <= 1:
            return {"AH_GPU_SHARE": ""}
        return {"AH_GPU_SHARE": str(self.jobs_per_gpu), "AH_GPU_MIN_FREE_MIB": str(self.gpu_min_free_mib)}

    def abs_path(self, rel: str) -> Path:
        """Resolve a repo-relative path (absolute paths are returned unchanged).

        Example:
            >>> SweepConfig(config_version=1).abs_path("logs").name
            'logs'
        """
        p = Path(rel)
        return p if p.is_absolute() else repo_root() / p


def load_sweep_config(name: str = "experiments/sweep", overrides: list[str] | None = None) -> SweepConfig:
    """Load ``configs/<name>.yaml``.

    Example:
        >>> load_sweep_config(overrides=["max_procs=1"]).max_procs
        1
    """
    return load_config(name, overrides, model=SweepConfig)  # type: ignore[return-value]


def runs_root(cfg: SweepConfig | None = None) -> Path:
    """``$AH_RUNS_DIR`` if set, else ``<repo>/<cfg.runs_root>``.

    Example:
        >>> runs_root().name in ("runs", os.path.basename(os.environ.get("AH_RUNS_DIR", "runs")))
        True
    """
    env = os.environ.get("AH_RUNS_DIR")
    if env:
        return Path(env)
    c = cfg or load_sweep_config()
    return c.abs_path(c.runs_root)
