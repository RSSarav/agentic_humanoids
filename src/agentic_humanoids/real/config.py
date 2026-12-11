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

from agentic_humanoids.real.hand_weight import HandWeightCfg
from agentic_humanoids.real.pick_bimanual_config import PickBimanualCfg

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
    motion_prompt: bool = False  # the agent may write the text DreamControl generates the press from (real.motion_prompt)


class ExecutorCfg(_M):
    """Press point -> hand target, and the API-1 config overrides."""

    hand_contact_offset_m: float = 0.035
    press_depth_m: float = 0.02
    motiongen_overrides: dict[str, Any] = {}
    generation_mode: Literal["bank_only", "live"] = "bank_only"
    api1_url: str | None = None
    api1_num_candidates: int = Field(default=8, ge=1, le=32)
    api1_timeout_s: float = Field(default=900.0, gt=0.0)
    aim_from_measured_pelvis: bool = False
    target_bias_m: list[float] = Field(default=[0.0, 0.0, 0.0], min_length=3, max_length=3)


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
    hand_weight: HandWeightCfg = HandWeightCfg()  # Inspire hand weight compensation (real.hand_weight; off by default)


class WholeBodySafetyCfg(_M):
    """Checks for clips that step or crouch (``export.sonic_arrays(..., whole_body=True)``), in place of "legs and pelvis
    still": root speed and travel, crouch depth, and no body but the feet near the floor.

    Example:
        >>> WholeBodySafetyCfg().min_pelvis_height_m
        0.45
    """

    max_root_lin_speed_m_s: float = 0.6
    max_root_ang_speed_rad_s: float = 2.0
    max_root_travel_m: float = 1.0
    min_pelvis_height_m: float = 0.45
    min_com_support_margin_m: float = 0.02  # static balance: CoM this far inside the feet's support polygon, every frame
    wrist_extra_mass_kg: float = 0.708  # Inspire hand minus the model's rubber hand, per wrist (URDF model, not weighed)
    wrist_extra_offset_m: float = 0.145  # ... its centre of mass along the wrist yaw link's x (real.hand_weight.added_load)
    min_body_floor_clearance_m: float = 0.05  # every SONIC body except the ankles (knees, wrists, ...) above the floor


class SafetyCfg(_M):
    """Checks every exported motion must pass."""

    max_joint_speed_rad_s: float = 3.0
    max_leg_motion_rad: float = 0.001
    max_root_motion_m: float = 0.001
    start_end_match_rad: float = 0.001
    whole_body: WholeBodySafetyCfg = WholeBodySafetyCfg()


class SimGateCfg(_M):
    """MuJoCo sim2sim check thresholds (off by default; advisory when on: see ``configs/real/g1_real.yaml``)."""

    enabled: bool = False
    timeout_s: float = 300.0
    window_s: float = 1.0
    max_reach_shortfall_m: float = 0.01
    max_aim_err_m: float = 0.05
    max_overshoot_m: float = 0.10
    max_arm_tracking_err_rad: float = 0.15
    max_leg_drift_rad: float = 0.6
    min_pelvis_height_m: float = 0.65
    max_walk_heading_deg: float = 15.0


class WalkRealCfg(_M):
    """``walk_to`` on the real G1 (``orchestrator.walk``): on/off, and ``configs/walk.yaml`` overrides (``key=value``).

    ``enabled`` also marks each object reachable / out of reach (API-1's stand reachability check of the planned hand
    target), so the agent walks first when it has to; off = the previous behaviour (reachable unknown, no walking).
    """

    enabled: bool = False
    skill_id: str = "walk_to"
    overrides: list[str] = []
    min_reach_margin_m: float = 0.03  # reachable by less than this = walk anyway (edge-of-reach presses track badly)


class HandAddrCfg(_M):
    """One Inspire hand on the robot network (Modbus TCP)."""

    ip: str
    port: int = 6000
    unit: int = 1


class GripperCfg(_M):
    """Inspire hands driven as parallel-jaw grippers (``real.gripper``) and their geometry for the table check.

    ``enabled`` = the hands are mounted on the wrists: the press then uses ``press_contact_offset_m`` (closed hand) in
    place of ``executor.hand_contact_offset_m`` (rubber fist), and the table check uses the hand's points.
    Hand points are in the ``*_wrist_yaw_link`` frame (x along the hand), metres; the check uses both envelopes.

    Example:
        >>> GripperCfg().hands["right"].ip, len(GripperCfg().points_open)
        ('192.168.123.211', 8)
    """

    enabled: bool = False
    hands: dict[str, HandAddrCfg] = {"left": HandAddrCfg(ip="192.168.123.210"), "right": HandAddrCfg(ip="192.168.123.211")}
    registers: dict[str, int] = {"hand_id": 1000, "angle_set": 1486, "force_set": 1498, "speed_set": 1522,
                                 "angle_act": 1546, "force_act": 1582}  # fmt: skip
    open: list[int] = [1000, 1000, 1000, 1000, 1000, 0]
    closed: list[int] = [0, 0, 0, 0, 200, 0]
    force_limit: list[int] = [500] * 6
    speed: list[int] = [600] * 6
    jaw_fingers: list[int] = [2, 3, 4]
    timeout_s: float = 2.0
    settle_tol: float = 0.05
    press_contact_offset_m: float = 0.09
    press_contact_side_m: list[float] = Field(default=[0.0, 0.0], min_length=2, max_length=2)  # [left, up] of the right hand's front point
    points_open: list[list[float]] = [[x, y, z] for x in (0.04, 0.20) for y in (-0.045, 0.045) for z in (-0.04, 0.04)]
    points_closed: list[list[float]] = [[x, y, z] for x in (0.04, 0.13) for y in (-0.045, 0.045) for z in (-0.04, 0.04)]
    table_clearance_m: float = 0.02
    table_check_min_x_m: float = 0.20  # fallback "over the table" boundary (motion frame x) when no box face is known
    table_edge_margin_m: float = 0.02  # table near edge assumed this far in front of the box's near face
    table_check_arms: list[str] = ["right"]
    contact_force: int = 150  # robot hand driver (inspire_hand.py grasp): fingertip force that counts as contact
    contact_poll_s: float = 0.03  # ... and its polling period while closing
    hand_skills: bool = True  # offer close_hand / open_hand to the agent (real.hand_step); needs ``enabled``
    dc_policy_skills: bool = False  # offer DreamControl's shipped policies (real.dc_policy_step); needs ``enabled``
    # pick (real.pick): grasp centre and closing axis in the right ``*_wrist_yaw_link`` frame (y mirrored for the left
    # hand), and the widest object the open hand takes. From Unitree's URDF via HD-05, not measured on our hands.
    grasp_center_offset_m: list[float] = Field(default=[0.216, 0.080, 0.029], min_length=3, max_length=3)
    grasp_axis_wrist: list[float] = Field(default=[0.0, 1.0, 0.0], min_length=3, max_length=3)
    max_grasp_width_m: float = Field(default=0.10, gt=0.0)

    def robot_json(self) -> dict:
        """What the robot's ``gripper.py`` reads (``gripper.json``).

        Example:
            >>> sorted(GripperCfg().robot_json())[:3]
            ['closed', 'contact_force', 'contact_poll_s']
        """
        return self.model_dump(include={"hands", "registers", "open", "closed", "force_limit", "speed", "jaw_fingers",
                                        "timeout_s", "settle_tol", "contact_force", "contact_poll_s"})  # fmt: skip

    def hand_driver_json(self) -> dict:
        """:meth:`robot_json` plus what the robot's hand driver (``inspire_hand.py`` ``grasp`` / ``track``) takes as
        ``--contact-force`` and ``--poll``.

        Example:
            >>> j = GripperCfg().hand_driver_json(); j["contact_force"], j["contact_poll_s"], j == GripperCfg().robot_json()
            (150, 0.03, True)
        """
        return self.robot_json()


class PickCfg(_M):
    """Stand-in-place pick with an Inspire hand (``real.pick``). Offered to the agent only when ``enabled`` and
    ``gripper.enabled`` are both true.

    Example:
        >>> PickCfg().skill_id, PickCfg().enabled, PickCfg().release
        ('pick_stand', False, False)
    """

    enabled: bool = False
    skill_id: str = "pick_stand"
    aliases: list[str] = ["pick up", "pick", "grab", "grasp", "take", "lift", "hold"]
    description: str = ("Stand in place and pick up a nearby object from a table with the Inspire hand (side grasp): "
                        "reach, close the hand, lift a few centimetres and keep holding.")
    motion_name: str = "pick_stand"
    dwell_s: float = Field(default=2.5, ge=0.0)  # arm still while the fingers close
    dwell_ease_s: float = Field(default=0.5, ge=0.0)  # playback speed 1 -> 0 before the dwell, 0 -> 1 after it
    hold_lifted_s: float = Field(default=1.0, ge=0.0)  # lifted hold before the hand goes back the way it came
    lift_settle_m: float = Field(default=0.005, gt=0.0)  # the lift is over when the hand is this close to its end position
    object_clearance_m: float = Field(default=0.02, ge=0.0)  # held object's bottom above the table, from the end of the lift
    table_margin_m: float = Field(default=0.005, ge=0.0)  # grasp height margin over gripper.table_clearance_m
    top_margin_m: float = Field(default=0.01, ge=0.0)  # the grasp point stays this far below the object's top
    # open-hand envelope for the pick's table check and grasp height (right wrist frame, y mirrored for the left hand)
    hand_points_open: list[list[float]] = [[x, y, z] for x in (0.04, 0.30) for y in (-0.025, 0.125) for z in (-0.05, 0.05)]
    grasp_tol_m: float = Field(default=0.005, gt=0.0)  # grasp centre vs grasp point after the IK
    refine_iters: int = Field(default=2, ge=0)  # re-plans: hand target moved by the grasp-centre error, or grasp raised
    max_approach_raise_m: float = Field(default=0.02, ge=0.0)  # how far a re-plan may raise the grasp over the lowest height
    release: bool = False  # true: a "release" action release_before_end_s before the exported motion ends
    release_before_end_s: float = Field(default=0.5, ge=0.0)


class PlantCfg(_M):
    """Tunables of :func:`plant_feet` (``configs/real/g1_real.yaml`` ``ground_pick.plant``).

    Example:
        >>> PlantCfg().grasp_hold_s
        1.0
    """

    crouch_start_dz_m: float = 0.02  # the window starts/ends where the clip's pelvis is this far below standing
    margin_s: float = 0.5  # extra clip time kept on each side of the window
    upper_ramp_s: float = 1.0  # waist/arm blend from (and back to) the standing pose
    grasp_hold_s: float = 1.0  # the grasp frame is held this long (time for the fingers to close)
    ik_iters: int = 40
    ik_damping: float = 1e-4
    ik_tol_m: float = 1e-4
    joint_margin_rad: float = 0.02
    balance: bool = True  # move the pelvis (back, height, pitch) so the CoM sits over the feet (real.balance)
    com_target_x_m: float = 0.035  # CoM target ahead of the ankles (support polygon: -0.051 .. +0.119 m)
    hand_z_tol_m: float = 0.03  # balance cost scale for the hand rising above the clip's grasp height
    hand_x_tol_m: float = 0.10  # ... and for the hand moving forward/back
    max_shift_m: float = 0.30  # largest pelvis shift the balance step may use
    min_pelvis_z_m: float = 0.50  # the balance step never puts the pelvis lower (safety.whole_body: 0.45)


class GroundPickCfg(_M):
    """Ground pick from DreamControl's top-grasp clip, feet planted (``real.planted``), after a SONIC planner walk.

    Example:
        >>> GroundPickCfg().plant.grasp_hold_s, GroundPickCfg().arm
        (1.0, 'right')
    """

    clip_npz: str = "runs/real/dc_ground_npz/Ground_Pick_Top_sim2.npz"  # build_ground_pick.py dump (DreamControl pkl)
    dc_task: str = "Ground_Pick_Top"
    arm: str = "right"
    plant: PlantCfg = PlantCfg()
    max_ik_correction_m: float = 0.10  # after the walk the box should be within this of the clip's grasp point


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
    walk: WalkRealCfg = WalkRealCfg()
    gripper: GripperCfg = GripperCfg()
    ground_pick: GroundPickCfg = GroundPickCfg()
    pick: PickCfg = PickCfg()
    pick_bimanual: PickBimanualCfg = PickBimanualCfg()  # two-hand variant of the pick (real.pick_bimanual)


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
    ``AH_HOSTS_FILE`` names another profile file to read instead (the sim robot's ``configs/real/hosts.sim.env``, made
    by ``scripts/real/sim/sim_ui.sh``): no key of the real ``hosts.env`` then leaks in.

    Example:
        >>> isinstance(load_hosts("/nonexistent.env"), dict)
        True
    """
    p = Path(path or os.environ.get("AH_HOSTS_FILE") or DEFAULT_HOSTS)
    vals = parse_env_file(p.read_text()) if p.exists() else {}
    vals.update({k: v for k, v in os.environ.items() if k.startswith("AH_")})
    return vals
