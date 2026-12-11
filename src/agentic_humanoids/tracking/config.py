"""Configuration for :class:`~agentic_humanoids.tracking.sonic_tracker.SonicTracker`.

Defaults live in ``configs/tracking.yaml`` (every key is a field of :class:`TrackerConfig`, nested
``guards`` keys are fields of :class:`~agentic_humanoids.tracking.guards.GuardConfig`); this module only
loads and validates them.  Pure python (+ pyyaml), no GPU.

The repository root is ``$AH_ROOT`` if set, else derived from this file's location.

Example:
    >>> cfg = TrackerConfig.load()                     # reads configs/tracking.yaml
    >>> cfg.use_encoder, cfg.domain_randomization, cfg.ground_fix_m
    ('g1', False, 0.0)
    >>> TrackerConfig.load(overrides={"gpu": 3}).gpu
    3
    >>> TrackerConfig.load().sonic_terminations, TrackerConfig.load().num_envs
    (True, 1)
    >>> TrackerConfig.load().dr_per_reset          # DR on: re-drawn on every reset(seed)
    True
    >>> TrackerConfig.load().hand_model, TrackerConfig.load(overrides={"hand_model": "dex3"}).hand_model
    ('fixed', 'dex3')
    >>> TrackerConfig.load(overrides={"hand_model": "rubber"}).hand_model, TrackerConfig.load(overrides={"hand_model": "inspire"}).hand_model
    ('fixed', 'inspire')
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path


def _repo_root() -> Path:
    env = os.environ.get("AH_ROOT")
    return Path(env).resolve() if env else Path(__file__).resolve().parents[3]


REPO = _repo_root()
SONIC_DIR = REPO / "submodules" / "GR00T-WholeBodyControl"
DEFAULT_YAML = REPO / "configs" / "tracking.yaml"


@dataclass
class TrackerConfig:
    """All knobs of the SONIC runtime.  See ``configs/tracking.yaml`` for documentation of each.

    Example:
        >>> TrackerConfig(gpu=3).gpu
        3
        >>> TrackerConfig().scene is None
        True
    """

    gpu: int | None = None
    seed: int = 0
    use_encoder: str = "g1"
    observation_corruption: bool = False
    domain_randomization: bool = False
    dr_per_reset: bool = True
    push_events: bool = False
    sonic_terminations: bool = True
    num_envs: int = 1
    deterministic_physics: bool = True
    reset_physics: bool = True
    settle_s: float = 0.0
    contact_force_threshold_n: float = 1.0
    enable_cameras: bool = False
    hand_model: str = "fixed"
    dr: dict = field(default_factory=dict)
    ground_fix_m: float = 0.0
    height_check: bool = True
    height_check_tol_m: float = 0.02
    end_hold_s: float = 20.0
    lead_in_s: float = 0.5
    placeholder_s: float = 4.0
    velocity_source: str = "loader"
    checkpoint: str = "submodules/GR00T-WholeBodyControl/sonic_release/last.pt"
    checkpoint_sha256: str | None = None
    scene: str | None = None
    props: list = field(default_factory=list)
    guards: dict = field(default_factory=dict)
    max_wall_s: float | None = None
    work_dir: str = "runs/tracking"
    log_dir: str = "logs"

    def __post_init__(self):
        if self.velocity_source not in ("loader", "analytic"):
            raise ValueError("velocity_source must be 'loader' or 'analytic'")
        if self.use_encoder not in ("g1", "smpl", "teleop"):
            raise ValueError("use_encoder must be g1|smpl|teleop")
        if self.hand_model == "rubber":  # alias: SONIC's own asset (fixed hand merged into the wrist)
            self.hand_model = "fixed"
        if self.hand_model not in ("fixed", "dex3", "inspire"):
            raise ValueError("hand_model must be fixed|rubber|dex3|inspire")
        if self.lead_in_s < 0 or self.end_hold_s < 0 or self.settle_s < 0:
            raise ValueError("lead_in_s, end_hold_s and settle_s must be >= 0")
        if int(self.num_envs) < 1:
            raise ValueError("num_envs must be >= 1 (env 0 is the one driven and recorded)")

    def path(self, p: str) -> str:
        """Resolve a repo-relative path to absolute (absolute paths pass through).

        Example:
            >>> TrackerConfig().path("logs") == str(REPO / "logs")
            True
        """
        return p if os.path.isabs(p) else str(REPO / p)

    def guard_config(self):
        """The :class:`~agentic_humanoids.tracking.guards.GuardConfig` built from ``guards``.

        Example:
            >>> TrackerConfig(guards={"fall_z_m": 0.4}).guard_config().fall_z_m
            0.4
        """
        from agentic_humanoids.tracking.guards import GuardConfig

        return GuardConfig(**(self.guards or {}))

    @classmethod
    def load(cls, yaml_path: str | None = None, overrides: dict | None = None) -> "TrackerConfig":
        """Load defaults from YAML, then apply ``overrides``.

        Args:
            yaml_path: alternative YAML file (default ``configs/tracking.yaml``).
            overrides: dict of field overrides (unknown keys raise ``ValueError``); a ``guards`` dict is
                merged key by key into the YAML's ``guards``.

        Example:
            >>> TrackerConfig.load(overrides={"domain_randomization": True}).domain_randomization
            True
            >>> TrackerConfig.load(overrides={"guards": {"fall_z_m": 0.3}}).guards["fall_z_m"]
            0.3
        """
        import yaml

        data: dict = {}
        p = Path(yaml_path) if yaml_path else DEFAULT_YAML
        if p.exists():
            data = yaml.safe_load(p.read_text()) or {}
        ov = dict(overrides or {})
        if "guards" in ov:
            g = dict(data.get("guards") or {})
            g.update(ov.pop("guards") or {})
            data["guards"] = g
        data.update(ov)
        known = {f.name for f in fields(cls)}
        bad = set(data) - known
        if bad:
            raise ValueError(f"unknown tracker config keys: {sorted(bad)}")
        cfg = cls(**data)
        cfg.guard_config()  # validate guard keys early
        return cfg
