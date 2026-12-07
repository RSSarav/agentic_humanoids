"""Configuration of the real-G1 path (``configs/real/g1_real.yaml``) and the host file (``configs/real/hosts.env``).

Example:
    >>> cfg = load_real_config()
    >>> cfg.agent.skill_id, cfg.export.slow_down_factor, cfg.perception.objects
    ('press_button_stand', 2.0, {'box': 'red+orange'})
    >>> parse_env_file("A=1\\n# c\\nB = two words\\n")
    {'A': '1', 'B': 'two words'}
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

__all__ = ["RealConfig", "load_real_config", "parse_env_file", "load_hosts", "REPO_ROOT"]

REPO_ROOT = Path(os.environ.get("AH_ROOT", Path(__file__).resolve().parents[3]))
DEFAULT_CONFIG = REPO_ROOT / "configs" / "real" / "g1_real.yaml"
DEFAULT_HOSTS = REPO_ROOT / "configs" / "real" / "hosts.env"


#: gear_sonic_deploy include/policy_parameters.hpp ``default_angles`` (MuJoCo order): the pose its INIT ramp goes to
_DEPLOY_DEFAULT_Q = (-0.312, 0.0, 0.0, 0.669, -0.363, 0.0, -0.312, 0.0, 0.0, 0.669, -0.363, 0.0, 0.0, 0.0, 0.0,
                     0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0, 0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0)


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RobotCfg(_M):
    """Sanity limits on the captured robot state."""

    min_pelvis_height_m: float = 0.60
    max_pelvis_height_m: float = 0.90
    max_tilt_deg: float = 15.0
    max_feet_height_diff_m: float = 0.03


class PerceptionCfg(_M):
    """Real-camera additions to the existing perception configs."""

    pitch_correction_deg: float = 0.0
    overrides: list[str] = []
    interop_overrides: list[str] = []
    objects: dict[str, str] = {"box": "red"}
    box_extents_m: list[float] = Field(default=[0.10, 0.10, 0.10], min_length=3, max_length=3)
    object_words: list[str] = []
    press_below_top_m: float = Field(default=0.03, ge=0.0)


class AgentCfg(_M):
    """The one skill the real robot runs and the extra words that select it."""

    skill_id: str = "press_button_stand"
    aliases: list[str] = []
    provider: Literal["claude_code", "mock"] = "mock"
    claude_command: str = "claude"
    claude_model: str | None = None
    claude_timeout_s: float = Field(default=120.0, gt=0.0)


class ExecutorCfg(_M):
    """Press point -> hand target, and the API-1 config overrides."""

    hand_contact_offset_m: float = 0.035
    press_depth_m: float = 0.02
    motiongen_overrides: dict[str, Any] = {}


class ExportCfg(_M):
    """SONIC reference-folder export."""

    slow_down_factor: float = Field(default=2.0, ge=1.0, le=3.0)
    start_pose: Literal["controller_default", "motion"] = "controller_default"
    controller_default_q_mj: list[float] = Field(default=list(_DEPLOY_DEFAULT_Q), min_length=29, max_length=29)
    pose_blend_s: float = Field(default=2.0, gt=0.0)
    start_hold_s: float = 1.0
    end_blend_s: float = 2.0
    end_hold_s: float = 1.0
    motion_name: str = "press_stand"


class SafetyCfg(_M):
    """Checks every exported motion must pass."""

    max_joint_speed_rad_s: float = 3.0
    max_leg_motion_rad: float = 0.001
    max_root_motion_m: float = 0.001
    start_end_match_rad: float = 0.001


class SimGateCfg(_M):
    """MuJoCo sim2sim gate thresholds."""

    enabled: bool = True
    timeout_s: float = 300.0
    window_s: float = 1.0
    max_reach_shortfall_m: float = 0.01
    max_aim_err_m: float = 0.05
    max_overshoot_m: float = 0.10
    max_arm_tracking_err_rad: float = 0.15
    max_leg_drift_rad: float = 0.6
    min_pelvis_height_m: float = 0.65


class ViewerCfg(_M):
    """Run viewer (``real.viewer``): one self-contained HTML page per run."""

    video: bool = True
    video_size: list[int] = Field(default=[560, 420], min_length=2, max_length=2)
    video_fps: float = Field(default=25.0, gt=0.0)
    pre_start_s: float = Field(default=3.0, ge=0.0)
    camera: dict[str, Any] = {"distance": 2.4, "azimuth": 140.0, "elevation": -18.0}
    mjcf_in_gr00t: str = "gear_sonic/data/assets/robot_description/mjcf/g1_29dof_rev_1_0.xml"
    hand: Literal["rubber", "dex3"] = "rubber"
    table_size_m: list[float] = Field(default=[0.6, 1.0], min_length=2, max_length=2)


class RealConfig(_M):
    """Whole ``configs/real/g1_real.yaml``."""

    config_version: int = 1
    robot: RobotCfg = RobotCfg()
    perception: PerceptionCfg = PerceptionCfg()
    agent: AgentCfg = AgentCfg()
    executor: ExecutorCfg = ExecutorCfg()
    export: ExportCfg = ExportCfg()
    safety: SafetyCfg = SafetyCfg()
    sim_gate: SimGateCfg = SimGateCfg()
    viewer: ViewerCfg = ViewerCfg()


def load_real_config(path: str | Path | None = None, overrides: dict | None = None) -> RealConfig:
    """Load and validate the real-robot config; ``overrides`` is merged one level deep.

    Example:
        >>> load_real_config(overrides={"export": {"slow_down_factor": 1.5}}).export.slow_down_factor
        1.5
    """
    data = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text())
    for k, v in (overrides or {}).items():
        data[k] = {**data.get(k, {}), **v} if isinstance(v, dict) else v
    return RealConfig.model_validate(data)


def parse_env_file(text: str) -> dict[str, str]:
    """``KEY=value`` lines (comments and blanks ignored; no shell expansion).

    Example:
        >>> parse_env_file("X=a=b")
        {'X': 'a=b'}
    """
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.split(" #")[0].strip()
    return out


def load_hosts(path: str | Path | None = None) -> dict[str, str]:
    """Host settings: ``configs/real/hosts.env`` (if present) overlaid by ``AH_*`` environment variables.

    Example:
        >>> isinstance(load_hosts("/nonexistent.env"), dict)
        True
    """
    p = Path(path or DEFAULT_HOSTS)
    vals = parse_env_file(p.read_text()) if p.exists() else {}
    vals.update({k: v for k, v in os.environ.items() if k.startswith("AH_")})
    return vals
