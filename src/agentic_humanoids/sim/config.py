"""Scene and detector configuration for the button-wall scene (issues 055/064/085).

All numbers live in ``configs/scenes/button.yaml`` (main tier) and ``configs/sim/button_tiers.yaml`` (tier overrides +
the penetration x stiffness sweep grid, see ``button_tiers.py``); this module only validates and loads them.

Example:
    >>> cfg = ButtonSceneConfig()
    >>> cfg.button.travel_m, cfg.detector.press_threshold_m
    (0.01, 0.005)
    >>> ButtonSceneConfig.from_yaml().button.radius_m
    0.04
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from .paths import repo_root

REPO_ROOT = repo_root()
DEFAULT_YAML = REPO_ROOT / "configs" / "scenes" / "button.yaml"


class WallConfig(BaseModel):
    """Static wall slab. ``below_m``/``above_m`` are measured from the button axis.

    Example:
        >>> WallConfig().width_m
        1.6
    """

    thickness_m: float = 0.10
    width_m: float = 1.60
    below_m: float = 2.50
    above_m: float = 1.50
    yaw_rad: float = 0.0


class ButtonConfig(BaseModel):
    """Spring-loaded prismatic button (cap on a prismatic joint with a position drive to 0).

    Example:
        >>> ButtonConfig().travel_m
        0.01
    """

    radius_m: float = Field(0.04, ge=0.008, le=0.05)  # main tier 40 mm; stress tier 10-19 mm
    cap_length_m: float = 0.03
    protrusion_m: float = 0.015
    travel_m: float = 0.01
    stiffness_n_per_m: float = 300.0
    damping_ns_per_m: float = 8.0
    cap_mass_kg: float = 0.05
    wall_mass_kg: float = 50.0

    @model_validator(mode="after")
    def _check(self) -> ButtonConfig:
        if self.travel_m >= self.protrusion_m:
            raise ValueError("travel_m must be < protrusion_m so the hand never bottoms on the wall first")
        return self


class DetectorConfig(BaseModel):
    """Parameters of :class:`agentic_humanoids.sim.detector.ButtonDetector`.

    Rules: ``require_contact: true`` (default) = **contact rule**: travel >= ``press_threshold_m`` for
    ``min_consecutive_steps`` steps AND on those steps the hand pushes the cap with >= ``contact_force_min_n``
    (PhysX contact sensor on the cap, filtered to the hand bodies) AND no non-hand body pushes it with
    >= ``non_hand_force_max_n``. ``require_contact: false`` = **legacy proximity rule** (085): the nearest robot body
    to the cap is a hand link within ``hand_attribution_max_m``. Both verdicts are always reported.
    ``missing_contact`` decides what the contact rule does when NO contact data exists at all (no physics in the
    process, e.g. a kinematic fake or a CPU replay of old telemetry): ``legacy`` = use the proximity verdict and flag
    it (``rule: proximity_fallback_no_contact_data``), ``fail`` = not pressed. A live simulator without the cap sensor
    never falls back (not pressed, ``contact_data: unavailable``). ``live_contact`` lets the detector read the cap
    sensor of the live ``ButtonSceneHandle`` itself when a caller passes no contact. ``offline_depth_tol_m``:
    geometric verifier (``contact_offline.py``) tolerance on hand depth vs cap travel.

    Example:
        >>> c = DetectorConfig(); c.min_consecutive_steps, c.require_contact, c.contact_force_min_n
        (3, True, 0.5)
        >>> DetectorConfig(require_contact=False).missing_contact
        'legacy'
    """

    press_threshold_m: float = 0.005
    min_consecutive_steps: int = Field(3, ge=1)
    hand_link_patterns: list[str] = ["*_wrist_yaw_link"]
    hand_attribution_max_m: float = 0.15
    require_contact: bool = True
    contact_force_min_n: float = Field(0.5, gt=0.0)
    non_hand_force_max_n: float = Field(0.5, gt=0.0)
    missing_contact: Literal["legacy", "fail"] = "legacy"
    live_contact: bool = True
    offline_depth_tol_m: float = Field(0.0015, ge=0.0)


class CapContactConfig(BaseModel):
    """PhysX contact sensor on the button cap (``cap_contact.py``): net force from ANY body + a force matrix filtered to
    the robot's hand bodies (each ``*_wrist_yaw_link`` carries its merged Dex3 palm + finger links).

    Example:
        >>> CapContactConfig().hand_bodies
        ['left_wrist_yaw_link', 'right_wrist_yaw_link']
    """

    enabled: bool = True
    robot_prim: str = "{ENV_REGEX_NS}/Robot"
    hand_bodies: list[str] = ["left_wrist_yaw_link", "right_wrist_yaw_link"]
    max_contacts_per_body: int = Field(64, ge=4)


class PlacementConfig(BaseModel):
    """How the button is placed from a motion's hand contact (see ``placement.py``).

    Example:
        >>> PlacementConfig().penetration_m
        0.0075
    """

    penetration_m: float = 0.0075
    patch_depth_m: float = 0.01


class ButtonSceneConfig(BaseModel):
    """Complete configuration of the button wall scene.

    Example:
        >>> ButtonSceneConfig(wall={"yaw_rad": 0.1}).wall.yaw_rad
        0.1
        >>> ButtonSceneConfig(button={"travel_m": 0.0025, "protrusion_m": 0.005}, detector={"press_threshold_m": 0.003})
        Traceback (most recent call last):
        ...
        pydantic_core._pydantic_core.ValidationError: 1 validation error for ButtonSceneConfig
          Value error, detector.press_threshold_m must be < button.travel_m ...
    """

    wall: WallConfig = WallConfig()
    button: ButtonConfig = ButtonConfig()
    detector: DetectorConfig = DetectorConfig()
    placement: PlacementConfig = PlacementConfig()
    contact: CapContactConfig = CapContactConfig()
    tier: str = "main"

    @model_validator(mode="after")
    def _check_threshold(self) -> ButtonSceneConfig:
        if self.detector.press_threshold_m >= self.button.travel_m:
            raise ValueError("detector.press_threshold_m must be < button.travel_m (the cap could never activate)")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_YAML) -> ButtonSceneConfig:
        """Load a config from YAML.

        Example:
            >>> ButtonSceneConfig.from_yaml().wall.thickness_m
            0.1
        """
        with open(path) as f:
            return cls(**(yaml.safe_load(f) or {}))
