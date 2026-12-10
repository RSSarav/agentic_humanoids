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
from pydantic import BaseModel, ConfigDict, Field, model_validator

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


class ApproachCfg(_M):
    """Straight final approach along the face normal (``real.approach.shape_approach``), applied to the API-1 clip
    before export. Seconds are on the robot (after ``export.slow_down_factor``). ``corridor``: everywhere else the
    tip keeps ``standoff_m`` in front of the face plane, so the only way to the object (and over the table's edge in
    front of it) is the straight approach."""

    enabled: bool = False
    standoff_m: float = 0.06
    approach_s: float = 1.0
    retract_s: float = 0.8
    blend_s: float = 0.8
    dwell_s: float = 0.0
    align_hand: bool = True
    rot_weight_m: float = 0.1
    ik_iters: int = 30
    joint_margin_rad: float = 0.02
    max_tip_err_m: float = 0.003
    max_rot_err_deg: float = 5.0
    settle_s: float = 0.4  # hold at the standoff point before the straight approach (the hand's tracking lag settles)
    standoff_rise_m: float = 0.0  # the standoff point this much higher: a gently descending approach (arm sag near the body)
    table_edge_x_m: float = 0.22  # table's near edge (motion-frame x) when not perceived: just past the robot's toes
    edge_margin_m: float = 0.03  # the straight approach starts with the tool front this far behind that edge
    corridor: bool = True  # outside the straight approach / retract the tip stays >= standoff_m before the face plane
    corridor_smooth_m: float = 0.02  # smooth-max width of that limit (no kink where the clip's path meets it)
    near_m: float = 0.0  # > 0: hold this far before the contact point on the straight approach (reach servo's fine step)
    near_hold_s: float = 1.2
    near_approach_s: float = 0.6  # the last near_m, from the near hold to the contact
    clear_back_m: float = 0.0  # > 0: the settle hold is this much further back than the standoff point (n) ...
    clear_lift_m: float = 0.0  # ... and this much higher; then clear_move_s to the standoff point (the reach servo's
    clear_move_s: float = 0.6  # first hold, out of the table's way while the hand's error is still unmeasured)
    max_pad_s: float = 8.0  # a clip too short for the shaped window is padded by holding its first / last pose, up to this
    posture_gain: float = 0.3  # per IK step, toward the clip's own arm angles in the pose task's null space (0 = off)


class AimModelCfg(_M):
    """Feed-forward touch correction added to the aim (``executor.aim_point``): ``b + B (hand_target - t0)`` [m],
    the systematic error of the closed loop (SONIC tracking, pelvis lean, arm sag) predicted from the target, fitted by
    ``scripts/real/fit_touch_model.py`` from touch-bench (or robot) results. ``tilt_deg``: the hand orientation the
    straight approach commands (``executor.approach``) is turned this much nose-down / to the right, against the
    measured mean tilt at the touch. Zeros = no correction."""

    t0: list[float] = Field(default=[0.30, -0.15, 0.95], min_length=3, max_length=3)
    b: list[float] = Field(default=[0.0, 0.0, 0.0], min_length=3, max_length=3)
    B: list[list[float]] = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    tilt_deg: list[float] = Field(default=[0.0, 0.0], min_length=2, max_length=2)  # [pitch down, yaw right] pre-tilt
    source: str = ""


class ServoCfg(_M):
    """Reach servo (``real.reach_servo`` plans it, ``scripts/real/robot/reach_servo.py`` runs it next to
    ``stream_motion.py``): while the reference holds the hand at the standoff point (``approach.settle_s``, which must
    cover ``lag_settle_s + measure_s + lead_s + ramp_s``), measure the tool by forward kinematics of ``rt/lowstate``
    and re-send the rest of the motion shifted by ``-gain`` x the error, ramped in over ``ramp_s`` and faded out over
    the last ``fade_out_s``. An error above ``max_plausible_m`` is not corrected, one above ``max_correction_m`` is
    clipped, one below ``min_correction_m`` is left. ``lateral_only``: drop the component along the face normal.
    The error depends on the arm's pose (sim: 3.5 cm of sag at the standoff point, none at the face), so the servo also
    holds ``near_m`` before the face and corrects there; each hold runs ``iterations_*`` cycles of ``lag_settle_s`` +
    ``measure_s`` + ``lead_s`` + ``ramp_s`` (SONIC follows a joint change only partly at first: the cycles converge).
    Corrections add up and are always measured against the planned tool path."""

    enabled: bool = False
    gain: float = Field(default=1.0, ge=0.0, le=1.0)
    hold_speed_m_s: float = 0.01  # the reference tool slower than this = the hold
    lag_settle_s: float = 0.4  # after the hold starts, SONIC's tracking lag settles before measuring
    measure_s: float = 0.3
    lead_s: float = 0.1  # measurement end -> first frame overwritten (compute + send + merge)
    ramp_s: float = 0.3
    fade_out_s: float = 1.5
    latency_s: float = 0.03  # send -> the controller starts playing frame 0
    max_correction_m: float = 0.12
    max_plausible_m: float = 0.15
    min_correction_m: float = 0.003
    dls_lambda: float = 0.03
    rot_weight_m: float = 0.1
    lateral_only: bool = False
    near_m: float = 0.03  # the fine step's hold this far in front of the face (sets approach.near_m when the servo is on)
    clear_back_m: float = 0.0  # the first hold (unmeasured hand) this much behind the standoff point (sets
    clear_lift_m: float = 0.0  # approach.clear_*): ... and higher. Sim, +1 kg per hand: up to 11 cm low, 5 cm forward
    iterations_standoff: int = Field(default=1, ge=0, le=4)  # measure-and-correct cycles in the standoff hold
    iterations_near: int = Field(default=2, ge=0, le=4)  # ... and in the near hold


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
    approach: ApproachCfg = ApproachCfg()
    aim_model: AimModelCfg = AimModelCfg()
    servo: ServoCfg = ServoCfg()
    lean_gain: float = 0.0  # aim this fraction of the reach's CoM shift further (real.balance.com_shift_xy); 0 = off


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
    wrist_extra_mass_kg: float = 0.5  # Inspire hand vs the model's rubber hand, at each wrist (estimate, not weighed)
    min_body_floor_clearance_m: float = 0.05  # every SONIC body except the ankles (knees, wrists, ...) above the floor


class SafetyCfg(_M):
    """Checks every exported motion must pass."""

    max_joint_speed_rad_s: float = 3.0
    max_leg_motion_rad: float = 0.001
    max_root_motion_m: float = 0.001
    start_end_match_rad: float = 0.001
    whole_body: WholeBodySafetyCfg = WholeBodySafetyCfg()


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
    max_walk_heading_deg: float = 15.0
    # world-frame touch score from the sim's true state (real.touch_eval; sim_gate.sh writes state.csv)
    touch_gate: bool = True
    max_touch_err_m: float = 0.03


class TouchCfg(_M):
    """Touch scoring (``real.touch_eval``) and the touch bench (``scripts/real/touch_sim.py``).

    ``tool``: ``fist`` = the closed hand's flat front (``fist_half_size_m`` [y, z] around the press contact point, which
    is ``executor.hand_contact_offset_m`` / ``gripper.press_contact_offset_m`` ahead of the rubber-hand origin), or
    ``point`` = one point ``point_tool_wrist_m`` (right hand, wrist-yaw frame; y mirrored for the left), e.g. an
    extended fingertip for a button. ``hand_points_wrist_m``: the rest of the hand, which must not touch first.
    ``object_margin_m`` / ``table_clearance_m``: clearance the non-tool points / every point must keep before the
    touch (0 = no penetration). ``plan_check``: every press plan scores its own reference motion the same way, against
    the box moved by the plan's aim shift (where the reference itself is solved to); ``refuse`` = a reference whose
    hand or forearms meet the table or the box before the tool does is not exported.
    """

    tool: Literal["fist", "point"] = "fist"
    fist_half_size_m: list[float] = Field(default=[0.045, 0.04], min_length=2, max_length=2)
    point_tool_wrist_m: list[float] = Field(default=[0.1315, 0.0, 0.0], min_length=3, max_length=3)
    hand_points_wrist_m: list[list[float]] = [[0.0, 0.0, 0.0], [0.04, -0.045, -0.04], [0.04, -0.045, 0.04],
                                              [0.04, 0.045, -0.04], [0.04, 0.045, 0.04]]  # fmt: skip
    forearm_samples: int = 3
    object_margin_m: float = 0.0
    table_clearance_m: float = 0.0
    plan_check: Literal["off", "report", "refuse"] = "refuse"  # score the planned reference itself (touch_bench.check_reference)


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


class ChairSimCfg(_M):
    """The sim's office-chair stand-in (``real.sim_objects.chair_mjcf``). Every number is an assumption: no chair was
    measured. Chair frame: origin = centre of the caster ring on the floor, +x = the way the chair faces.

    Example:
        >>> ChairSimCfg().mass_kg, ChairSimCfg().backrest_face_m
        (12.0, 0.25)
    """

    mass_kg: float = 12.0
    mass_split: tuple[float, float, float] = (0.5, 0.3, 0.2)  # base (casters + hub + column), seat, backrest
    n_casters: int = 5
    base_radius_m: float = 0.28  # caster ring
    caster_radius_m: float = 0.03
    caster_phase_deg: float = 0.0  # 0: one caster straight ahead, so two straddle the robot's side
    slide_friction: float = 0.08  # casters are spheres that SLIDE with this coefficient (no rolling, no swivel)
    body_friction: float = 1.0  # seat / backrest / column against the hands
    column_radius_m: float = 0.03
    seat_size_m: tuple[float, float, float] = (0.45, 0.45, 0.06)  # depth, width, thickness
    seat_top_m: float = 0.46
    backrest_face_m: float = 0.25  # rear face (the hands push it) behind the chair centre
    backrest_width_m: float = 0.42
    backrest_thickness_m: float = 0.04
    backrest_z_m: tuple[float, float] = (0.50, 0.97)  # bottom, top


class PushTrialCfg(_M):
    """One chair-push sim trial, in the robot's stance frame at the start of the trial (x forward, y left).

    Example:
        >>> PushTrialCfg(marker_x_m=1.8).backrest_x_m
        0.57
    """

    backrest_x_m: float = 0.57  # chair distance: its backrest face ahead of the pelvis
    chair_y_m: float = 0.0  # lateral offset of the chair centre
    chair_yaw_deg: float = 0.0  # chair heading relative to the robot's
    marker_x_m: float  # marker centre
    marker_y_m: float = 0.0
    mass_kg: float | None = None  # None = sim.chair.mass_kg


class PushSuiteCfg(_M):
    """A list of chair-push trials run in one sim session (``scripts/real/push_sim.py --suite``).

    Example:
        >>> PushSuiteCfg(trials=[{"marker_x_m": 1.8}]).settle_s
        3.0
    """

    stand_s: float = 8.0  # after the band release, before the first trial
    settle_s: float = 3.0  # after the walk, before scoring
    between_s: float = 3.0
    trials: list[PushTrialCfg] = []


class PushSimCfg(_M):
    """Chair push in the MuJoCo sim (``real.sim_objects``, ``scripts/real/push_sim.py``): the chair, the score's
    thresholds, the suites.

    Example:
        >>> PushSimCfg().pass_tolerance_m, PushSimCfg().tip_deg
        (0.15, 15.0)
    """

    chair: ChairSimCfg = ChairSimCfg()
    hand_point_offset_m: float | None = 0.217  # the sim robot's hand front along the wrist x; None = the planner's
    marker_side_m: float = 0.5  # the marker "seen" is a square this wide
    pass_tolerance_m: float = 0.15  # reached: chair centre within this of the marker centre at the end
    tip_deg: float = 15.0  # chair tipped: its axis this far from vertical at any tick
    robot_fell_z_m: float = 0.5  # robot fell: pelvis below this at any tick
    contact_max_gap_m: float = 0.06  # a tick has contact: the nearer hand point within this of the backrest face
    contact_min_fraction: float = 0.8  # contact kept: this share of the walk's ticks have contact
    contact_skip_m: float = 0.05  # walk ticks: pelvis farther than this from its first and last position
    park_xy_m: tuple[float, float] = (0.0, 30.0)  # chairs not in use stand here (world), park_spacing_m apart in x
    park_spacing_m: float = 1.5
    place_settle_s: float = 1.0  # after placing the chair, before "perceiving" it
    place_tolerance_m: float = 0.03  # the placed chair must be within this of where it was put
    suites: dict[str, PushSuiteCfg] = {}


class PushChairCfg(_M):
    """Push a wheeled chair onto a floor marker (``real.push_chair``; ``configs/real/g1_real.yaml`` ``push_chair``).

    Example:
        >>> PushChairCfg().chair_depth_m
        0.25
    """

    max_depth_m: float = 4.0  # ignore depth beyond this
    chair_min_z_m: float = 0.15  # chair points: above this height (casters/base below are skipped)
    search_half_width_m: float = 0.8  # chair points: within this of the robot's centre line
    backrest_depth_m: float = 0.12  # backrest = chair points within this of the nearest one
    min_points: int = 400
    marker_min_brightness: int = 170  # marker pixels: every RGB channel above this (white tape on carpet)
    floor_tol_m: float = 0.12  # marker pixels: within this of the floor plane
    hidden_margin_m: float = 0.05  # marker near edge within this of the floor hidden behind the chair = hidden
    chair_depth_m: float = 0.25  # chair centre behind its backrest face (lands on the marker centre)
    hand_below_top_m: float = 0.12  # hands this far below the backrest top...
    hand_height_m: tuple[float, float] = (0.75, 0.90)  # ...within this range
    hand_spacing_m: float = 0.30
    contact_gap_m: float = 0.03  # hands start this short of the backrest (contact comes with the first step)
    hand_point_offset_m: float = 0.10  # hand contact point along the wrist_yaw link x (Inspire palm, estimate)
    ik_iters: int = 60
    ik_damping: float = 1e-3
    max_ik_residual_m: float = 0.02
    arm_ramp_s: float = 2.0  # arms from standing to the push pose (and back), robot standing
    arm_hold_s: float = 1.0  # hold the push pose before walking
    walk_overrides: list[str] = []  # configs/walk.yaml key=value for the push walk (after walk.overrides)
    sim: PushSimCfg = PushSimCfg()  # the MuJoCo test of the push (real.sim_objects)


class GroundLocateCfg(_M):
    """Where the object to pick from the ground is, from one RGB-D frame (``real.ground_object``): geometry only.

    Example:
        >>> GroundLocateCfg().near_radius_m, GroundLocateCfg().grasp_inset_m
        (0.3, 0.07)
    """

    min_height_m: float = 0.12  # object points: this far above the floor plane (z = 0)
    max_height_m: float = 1.2
    x_range_m: list[float] = Field(default=[0.25, 2.5], min_length=2, max_length=2)
    half_width_m: float = 0.8
    near_radius_m: float = 0.3  # with a point to search near: object points within this of it (xy)
    min_points: int = 300
    top_band_m: float = 0.06  # top face: points within this of the top (98th percentile of z)
    local_top_half_m: float = 0.04  # top height at the grasp point: median of top points within this (x)
    own_hand_radius_m: float = 0.06  # depth points this close to the robot's own hand envelope are ignored
    split_jump_m: float = 0.05  # neighbouring pixels further apart than this (3D) are not the same object
    grasp_inset_m: float = 0.07  # grasp point this far behind the top's near edge (or the top's centre if nearer)
    grasp_below_top_m: float = 0.03  # grasp point (the hand's grasp centre) this far below the top: fingers over the edge
    max_recheck_shift_m: float = 0.10  # after the walk: the measured point may differ this much from odometry's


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
    # real hand minus planned hand at the grasp, robot frame (x fwd, y left, z up); the plan aims grasp - offset
    tracking_offset_m: list[float] = Field(default=[0.0, 0.0, 0.0], min_length=3, max_length=3)
    # the same, measured at the Inspire hand's grasp centre: used when gripper.enabled (the plan then aims that point)
    tracking_offset_grasp_center_m: list[float] = Field(default=[0.0, 0.0, 0.0], min_length=3, max_length=3)
    locate: GroundLocateCfg = GroundLocateCfg()


class BimanualDcCfg(_M):
    """Two-hand box pick from DreamControl's released ``Bimanual_Pick_real`` clip, feet planted (``real.bimanual_dc``).

    Example:
        >>> BimanualDcCfg().dc_task, BimanualDcCfg().lift_hold_s
        ('Pick', 2.0)
    """

    clip_npz: str = "runs/real/dc_bimanual_npz/0_n_500.npz"  # measure_dc_bimanual.py dump (DreamControl pkl)
    dc_task: str = "Pick"
    dc_kind: str = "real"
    contact_shift_frames: int = 5  # DreamControl's grab_idx is 5 frames before the hands rest on the box
    lift_hold_s: float = 2.0  # hold the lifted box this long (robot seconds), then set it down the same way
    plant: PlantCfg = PlantCfg()
    max_ik_correction_m: float = 0.15  # each pad point at most this far from the clip's
    arm_ramp_s: float = 1.0  # the arm correction blends in before the squeeze and out after the set-down (clip s)
    ik_tol_m: float = 0.005
    ik_rot_tol_deg: float = 3.0
    tracking_offset_m: list[float] = Field(default=[0.0, 0.0, 0.0], min_length=3, max_length=3)  # real - planned pads
    min_platform_points: int = 300  # the box's support: object points outside the box top's footprint
    look_depth_frac: float = 0.8  # after the walk: bend this far into the squat (arms down) to see the box again
    look_hold_s: float = 4.0  # hold the bent pose this long (robot seconds); the capture runs in it
    look_capture_delay_s: float = 1.0  # start the capture this long into the hold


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


class EncoderCfg(_M):
    """Joint encoder zero corrections (``real.encoder_offsets``): what each encoder reads too much, in degrees, by
    joint name (MuJoCo names, e.g. ``left_ankle_pitch_joint``). Our readers of ``rt/lowstate`` subtract them; the
    controller does too when started with ``AH_JOINT_OFFSETS`` (``scripts/real/deploy_patches/apply_joint_offset_patch.py``,
    ``run_real.sh`` reads ``encoder_offsets.env``). Measure with ``scripts/real/calibrate_encoders.py``.

    Example:
        >>> EncoderCfg(offsets_deg={"left_ankle_pitch_joint": -3.0}).offsets_deg["left_ankle_pitch_joint"]
        -3.0
    """

    offsets_deg: dict[str, float] = {}
    # Foot reading change per Nm of that joint's torque (deflection between the encoder and the sole), removed before
    # estimating the offsets. Fitted on the 12-10 log (20 min, 2419 still samples, r 0.94 / 0.95).
    compliance_deg_per_nm: dict[str, float] = {"left_ankle_pitch_joint": 0.061, "right_ankle_pitch_joint": 0.179}
    # g1_task.sh check / calibrate_encoders.py --check: a standing state must read within this of flat after correction
    gate_deg: float = 0.8
    max_abs_deg: float = 6.0  # refuse larger values (a typo, or a mechanical fault that needs Unitree's calibration)

    @model_validator(mode="after")
    def _check(self) -> "EncoderCfg":
        from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES

        for k, v in self.offsets_deg.items():
            if k not in G1_JOINT_NAMES:
                raise ValueError(f"encoders.offsets_deg: unknown joint {k!r}")
            if abs(v) > self.max_abs_deg:
                raise ValueError(f"encoders.offsets_deg[{k}] = {v} deg is above max_abs_deg {self.max_abs_deg}")
        return self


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
    bimanual_dc: BimanualDcCfg = BimanualDcCfg()
    walk: WalkRealCfg = WalkRealCfg()
    gripper: GripperCfg = GripperCfg()
    ground_pick: GroundPickCfg = GroundPickCfg()
    push_chair: PushChairCfg = PushChairCfg()
    pick: PickCfg = PickCfg()
    pick_bimanual: PickBimanualCfg = PickBimanualCfg()  # two-hand variant of the pick (real.pick_bimanual)
    touch: TouchCfg = TouchCfg()
    encoders: EncoderCfg = EncoderCfg()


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
