"""DreamControl's shipped task policies as skills: the list (``configs/real/dc_policies.yaml``), the target frame, and
the "policy step" record a planner emits.

A policy step is a description, never an execution: it names the checkpoint, the target in the frame the policy's
observation uses, the hands and the operator command. ``scripts/real/dc_policy_run.py`` runs it in MuJoCo or
prints the real-robot command; a person starts anything on the robot. Guide: ``docs/dc_policy_skills.md``.

Example:
    >>> cfg = load_dc_policies()
    >>> sorted(cfg.policies)
    ['dc_bimanual_pick', 'dc_pick_side', 'dc_pick_side_ub', 'dc_pick_top_ub']
    >>> p = cfg.policies["dc_pick_side_ub"]
    >>> p.checkpoint, p.num_obs, p.num_actions, p.hands.policy, p.status.real
    ('Pick_UB.pt', 57, 17, ['right'], 'not_run')
    >>> step = make_policy_step(cfg, "dc_pick_side_ub", target_motion_m=(0.40, -0.15, 1.046), pelvis_height_m=0.753)
    >>> step.target_policy_m, step.ok, step.executed_on_robot
    ([0.4, -0.15, 0.293], True, False)
"""

from __future__ import annotations

import math
import os
import shlex
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["DcPoliciesCfg", "PolicyCfg", "PolicyStep", "load_dc_policies", "dc_dir", "motion_to_policy_target", "object_to_motion_target",
           "make_policy_step", "real_blockers", "real_command", "obs_layout", "REPO_ROOT"]

REPO_ROOT = Path(os.environ.get("AH_ROOT", Path(__file__).resolve().parents[3]))
DEFAULT_CONFIG = REPO_ROOT / "configs" / "real" / "dc_policies.yaml"
Side = Literal["left", "right"]

#: joints every policy leaves out of a 29-DoF G1 (held by ``waist_hold``); the 15 upper-body joints; the 12 leg joints
LEG_JOINTS = tuple(f"{s}_{j}_joint" for s in ("left", "right")
                   for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"))
ARM_JOINTS = tuple(f"{s}_{j}_joint" for s in ("left", "right")
                   for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch",
                             "wrist_yaw"))
UPPER_JOINTS = ("waist_yaw_joint", *ARM_JOINTS)
FULL_JOINTS = (*LEG_JOINTS, *UPPER_JOINTS)


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DreamControlCfg(_M):
    """Paths inside the DreamControl checkout and the constants its deploy scripts share."""

    mujoco_dir: str
    real_dir: str
    policies_dir: str
    robot_dir: str
    sim_step_s: float = Field(gt=0.0)
    action_scale: float = Field(gt=0.0)
    grasp_below: float
    hand_state_window_s: float = Field(gt=0.0)


class HandAdapterCfg(_M):
    """Settings of ``scripts/real/robot/dc_hand_adapter.py`` (register units of the Inspire hand)."""

    speed: int = Field(ge=1, le=1000)
    force: int = Field(ge=0, le=1000)
    contact_force: int = Field(gt=0)
    fingers: int = Field(ge=0, le=1000)
    thumb_rot: int = Field(ge=0, le=1000)
    thumb_bend: int = Field(ge=0, le=1000)
    poll_s: float = Field(gt=0.0)
    tol: int = Field(ge=0)
    timeout_s: float = Field(gt=0.0)
    debounce_ticks: int = Field(ge=1)


class WaistHoldCfg(_M):
    """PD hold of the joints a 27-DoF policy does not know about."""

    joints: list[str]
    kp: float = Field(gt=0.0)
    kd: float = Field(ge=0.0)


class HandsCfg(_M):
    """Which hands the policy's output drives, and the poses the real script sets before it starts."""

    policy: list[Side]
    closed_at_start: list[Side]
    open_at_start: list[Side]


class TargetCfg(_M):
    """The policy's 3-value target observation.

    ``pelvis_start``: x forward, y left from the pelvis at the moment the policy starts (yaw only), z above the
    pelvis origin. ``floor_height``: (0, 0, height above the floor). ``object_offset_m``: where training puts the
    object centre relative to the target (x, y); ``above_support_m``: the target's height above the support surface.
    """

    frame: Literal["pelvis_start", "floor_height"]
    base_height_m: float
    x_range_m: tuple[float, float]
    y_range_m: tuple[float, float]
    z_fixed_m: float | None = None
    z_range_m: tuple[float, float] | None = None
    z_tolerance_m: float | None = None
    object_offset_m: tuple[float, float] = (0.0, 0.0)
    above_support_m: float | None = None


class ObjectCfg(_M):
    """The object the policy was trained on."""

    shape: str
    size_m: tuple[float, float, float]
    mass_kg: tuple[float, float]
    support_top_m: float


class StatusCfg(_M):
    """What was verified: ``sim`` is the MuJoCo result on this repo's runner; ``real`` stays ``not_run`` until a trial."""

    sim: Literal["works", "partly", "fails", "not_run"]
    sim_note: str
    real: Literal["not_run", "works", "fails"]
    real_blockers: list[str] = []          # defects of DreamControl's real script for this policy


class PolicyCfg(_M):
    """One shipped checkpoint and everything its deploy script hard-codes."""

    checkpoint: str
    body: Literal["upper", "full"]
    mujoco_config: str
    real_script: str
    real_controller: str
    real_config: str
    num_obs: int
    num_actions: int
    control_dt_s: float = Field(gt=0.0)
    phase_period_s: float = Field(gt=0.0)
    pick_time_s: float
    policy_time_s: float = Field(gt=0.0)
    hand_state: Literal["step", "exp"]
    stand_still_checkpoint: str | None = None
    stand_still_s: float = 0.0
    hands: HandsCfg
    target: TargetCfg
    object: ObjectCfg
    status: StatusCfg

    @property
    def joints(self) -> tuple[str, ...]:
        """The joints the policy observes and commands, in its order (15 upper-body or 27 whole-body)."""
        return UPPER_JOINTS if self.body == "upper" else FULL_JOINTS

    @model_validator(mode="after")
    def _sizes(self) -> PolicyCfg:
        n = len(self.joints)
        if self.num_actions != n + 2 or self.num_obs != (3 if self.body == "full" else 0) + 3 + 3 * n + 2 + 2 + 3 + 2:
            raise ValueError(f"{self.checkpoint}: num_obs / num_actions do not match the {self.body}-body layout")
        return self


class BoxCfg(_M):
    """A box-shaped support: centre and full size in metres."""

    centre_m: tuple[float, float, float]
    size_m: tuple[float, float, float]


class SceneObjectCfg(_M):
    """The free box in a test scene; ``diaginertia`` null = from the shape.

    ``joint_*``: DreamControl's scene files give the object's free joint the robot's joint defaults (damping 0.001,
    armature 0.01, friction loss 0.1 on all six axes); a physical object has zeros.
    """

    size_m: tuple[float, float, float]
    mass_kg: float = Field(gt=0.0)
    friction: float = Field(gt=0.0)
    diaginertia: tuple[float, float, float] | None = None
    joint_damping: float = 0.0
    joint_armature: float = 0.0
    joint_frictionloss: float = 0.0


class SceneCfg(_M):
    """One MuJoCo test scene (robot at the origin facing +x).

    ``start_pose``: DreamControl's upper-body MuJoCo scripts start at the zero pose (forearms forward, fingertips at
    x 0.33 m, z 0.85 m) and settle to the default pose; with a platform edge nearer than that the hand starts inside
    the platform, so every other scene starts at the default pose, as the real script does.
    """

    robot_xml: str
    pelvis_z_m: float
    start_pose: Literal["zero", "default"]
    settle_steps: int = Field(ge=0)
    floor_friction: float = Field(gt=0.0)
    platform: BoxCfg
    object: SceneObjectCfg
    object_offset_m: tuple[float, float]
    object_xy_m: tuple[float, float] | None = None
    object_drop_z_m: float


class DcPoliciesCfg(_M):
    """``configs/real/dc_policies.yaml``."""

    config_version: int
    dreamcontrol: DreamControlCfg
    hand_adapter: HandAdapterCfg
    waist_hold: WaistHoldCfg
    policies: dict[str, PolicyCfg]
    scenes: dict[str, dict[str, SceneCfg]]


def load_dc_policies(path: str | Path | None = None) -> DcPoliciesCfg:
    """Load and validate the policy list.

    >>> cfg = load_dc_policies()
    >>> cfg.dreamcontrol.grasp_below, cfg.waist_hold.joints, cfg.policies["dc_pick_side"].joints[:2]
    (0.5, ['waist_roll_joint', 'waist_pitch_joint'], ('left_hip_pitch_joint', 'left_hip_roll_joint'))
    """
    with open(path or DEFAULT_CONFIG) as f:
        return DcPoliciesCfg.model_validate(yaml.safe_load(f))


def dc_dir(arg: str | Path | None = None) -> Path:
    """The DreamControl checkout: the argument, else ``AH_DC_DIR``.

    >>> dc_dir("some/DreamControl").name
    'DreamControl'
    """
    value = arg or os.environ.get("AH_DC_DIR")
    if not value:
        raise FileNotFoundError("DreamControl checkout not given: set AH_DC_DIR or pass --dc-dir")
    return Path(value).expanduser()


def obs_layout(policy: PolicyCfg) -> list[tuple[str, int]]:
    """The observation vector, in order, as (name, size).

    >>> cfg = load_dc_policies()
    >>> obs_layout(cfg.policies["dc_pick_side_ub"])
    [('projected_gravity', 3), ('joint_pos_minus_default', 15), ('joint_vel', 15), ('last_action', 17), ('phase', 1), ('sin_2pi_phase', 1), ('target', 3), ('hand_state', 1), ('hand_state_window', 1)]
    >>> sum(n for _, n in obs_layout(cfg.policies["dc_pick_side"]))
    96
    """
    n = len(policy.joints)
    head = [("base_ang_vel", 3)] if policy.body == "full" else []
    return [*head, ("projected_gravity", 3), ("joint_pos_minus_default", n), ("joint_vel", n),
            ("last_action", policy.num_actions), ("phase", 1), ("sin_2pi_phase", 1), ("target", 3),
            ("hand_state", 1), ("hand_state_window", 1)]


def motion_to_policy_target(policy: PolicyCfg, target_motion_m: tuple[float, float, float], pelvis_height_m: float,
                            pelvis_xy_m: tuple[float, float] = (0.0, 0.0), pelvis_yaw_rad: float = 0.0,
                            ) -> tuple[list[float], list[str]]:
    """A point in our motion frame -> the policy's target observation, plus the reasons it is unusable (if any).

    Motion frame (``real/README.md`` "Frames"): feet-anchored world, z = 0 at the soles, x = pelvis heading, pelvis
    over the origin in the stance pose. ``pelvis_start`` policies want the point relative to the pelvis origin, and
    every shipped script then overwrites z with one constant: the object must already be at that height.

    >>> p = load_dc_policies().policies["dc_pick_side_ub"]
    >>> motion_to_policy_target(p, (0.40, -0.15, 1.046), pelvis_height_m=0.753)
    ([0.4, -0.15, 0.293], [])
    >>> motion_to_policy_target(p, (0.40, -0.15, 0.80), pelvis_height_m=0.753)[1]
    ['grasp point is 0.047 m above the pelvis; the policy only knows 0.293 m (tolerance 0.04 m)']
    """
    t, problems = policy.target, []
    x, y, z = (float(v) for v in target_motion_m)
    if t.frame == "floor_height":
        out = [0.0, 0.0, round(z, 4)]
        if t.z_range_m and not t.z_range_m[0] <= z <= t.z_range_m[1]:
            problems.append(f"height {z:.3f} m is outside {t.z_range_m[0]}-{t.z_range_m[1]} m")
        return out, problems
    dx, dy = x - pelvis_xy_m[0], y - pelvis_xy_m[1]
    c, s = math.cos(pelvis_yaw_rad), math.sin(pelvis_yaw_rad)
    px, py, pz = c * dx + s * dy, -s * dx + c * dy, z - pelvis_height_m
    if not t.x_range_m[0] <= px <= t.x_range_m[1]:
        problems.append(f"x {px:.3f} m is outside {t.x_range_m[0]}-{t.x_range_m[1]} m")
    if not t.y_range_m[0] <= py <= t.y_range_m[1]:
        problems.append(f"y {py:.3f} m is outside {t.y_range_m[0]}-{t.y_range_m[1]} m")
    if t.z_fixed_m is not None:
        if t.z_tolerance_m is not None and abs(pz - t.z_fixed_m) > t.z_tolerance_m:
            problems.append(f"grasp point is {pz:.3f} m above the pelvis; the policy only knows {t.z_fixed_m} m "
                            f"(tolerance {t.z_tolerance_m} m)")
        pz = t.z_fixed_m
    return [round(px, 4), round(py, 4), round(pz, 4)], problems


def object_to_motion_target(policy: PolicyCfg, object_xy_m: tuple[float, float], support_top_m: float,
                            ) -> tuple[float, float, float]:
    """The target point (our motion frame) for an object standing at ``object_xy_m`` on a support at ``support_top_m``.

    >>> p = load_dc_policies().policies["dc_pick_side_ub"]
    >>> object_to_motion_target(p, (0.415, -0.135), 0.90)
    (0.4, -0.15, 1.046)
    """
    t = policy.target
    if t.above_support_m is None:
        raise ValueError(f"{policy.checkpoint}: no target height above the support is known")
    return (round(object_xy_m[0] - t.object_offset_m[0], 4), round(object_xy_m[1] - t.object_offset_m[1], 4),
            round(support_top_m + t.above_support_m, 4))


class PolicyStep(_M):
    """The record a planner emits for one policy skill (JSON with ``model_dump_json``).

    Example: see :func:`make_policy_step`.
    """

    kind: Literal["dc_policy_step"] = "dc_policy_step"
    skill_id: str
    checkpoint: str
    body: Literal["upper", "full"]
    target_motion_m: list[float]
    pelvis_height_m: float
    target_policy_m: list[float]
    target_frame: str
    hands: HandsCfg
    control_dt_s: float
    policy_time_s: float
    real_script: str
    real_controller: str
    real_config: str
    ok: bool
    problems: list[str]
    status: StatusCfg
    how_to_run: dict[str, str]
    executed_on_robot: Literal[False] = False


def make_policy_step(cfg: DcPoliciesCfg, skill_id: str, target_motion_m: tuple[float, float, float],
                     pelvis_height_m: float, pelvis_xy_m: tuple[float, float] = (0.0, 0.0),
                     pelvis_yaw_rad: float = 0.0) -> PolicyStep:
    """Describe one policy skill for a target given in our motion frame.

    >>> cfg = load_dc_policies()
    >>> s = make_policy_step(cfg, "dc_pick_side_ub", (0.40, -0.15, 1.046), pelvis_height_m=0.753)
    >>> s.target_policy_m, s.ok, s.hands.policy, s.how_to_run["sim"]
    ([0.4, -0.15, 0.293], True, ['right'], 'scripts/real/dc_policy_run.py sim --skill dc_pick_side_ub --target 0.4 -0.15 0.293')
    >>> make_policy_step(cfg, "dc_pick_side_ub", (0.60, -0.15, 1.046), pelvis_height_m=0.753).problems
    ['x 0.600 m is outside 0.34-0.44 m']
    """
    policy = cfg.policies[skill_id]
    target, problems = motion_to_policy_target(policy, target_motion_m, pelvis_height_m, pelvis_xy_m, pelvis_yaw_rad)
    args = f"--skill {skill_id} --target {target[0]} {target[1]} {target[2]}"
    return PolicyStep(
        skill_id=skill_id, checkpoint=policy.checkpoint, body=policy.body,
        target_motion_m=[round(float(v), 4) for v in target_motion_m], pelvis_height_m=pelvis_height_m,
        target_policy_m=target, target_frame=policy.target.frame, hands=policy.hands,
        control_dt_s=policy.control_dt_s, policy_time_s=policy.policy_time_s, real_script=policy.real_script,
        real_controller=policy.real_controller, real_config=policy.real_config, ok=not problems, problems=problems,
        status=policy.status,
        how_to_run={"sim": f"scripts/real/dc_policy_run.py sim {args}",
                    "real": f"scripts/real/dc_policy_run.py real {args}  (prints the operator command; "
                            "starts nothing)"})


def real_blockers(step: PolicyStep) -> list[str]:
    """Why no robot command is printed for this step (empty = it may be printed).

    >>> cfg = load_dc_policies()
    >>> real_blockers(make_policy_step(cfg, "dc_pick_side_ub", (0.40, -0.15, 1.046), pelvis_height_m=0.753))
    []
    >>> real_blockers(make_policy_step(cfg, "dc_pick_top_ub", (0.40, -0.15, 0.966), pelvis_height_m=0.753))[0]
    'simulation status is "fails", not "works"'
    """
    out = [] if step.status.sim == "works" else [f'simulation status is "{step.status.sim}", not "works"']
    out += step.status.real_blockers + step.problems
    if step.body != "upper":
        out.append("dc_policy_launch.py only runs the upper-body scripts (rt/arm_sdk)")
    return out


def real_command(cfg: DcPoliciesCfg, step: PolicyStep, iface: str = "<robot network interface>",
                 hands: dict[str, str] | None = None, tools_dir: str = "<folder with dc_policy_launch.py>",
                 python: str = "python3", dry_run: bool = False) -> str:
    """The command an operator runs on the robot's computer, inside DreamControl's ``deploy_real`` folder.

    ``dry_run=True``: the same command with ``--dry-run`` (no DDS: the policy runs on a fake robot state and only the
    hands move).

    >>> cfg = load_dc_policies()
    >>> step = make_policy_step(cfg, "dc_pick_side_ub", (0.40, -0.15, 1.046), pelvis_height_m=0.753)
    >>> print(real_command(cfg, step, iface="eth0", hands={"right": "tcp:10.0.0.2"}, tools_dir="ah_tools"))
    cd "$AH_DC_DIR/Sim2Real/deploy/deploy_real" && python3 ah_tools/dc_policy_launch.py --script deploy_real_Pick_UB.py --controller ControllerPick --checkpoint Pick_UB --config g1.yaml --iface eth0 --target 0.4 -0.15 0.293 --policy-time 11.0 --closed-at-start left --open-at-start right --hand right=tcp:10.0.0.2 --speed 300 --force 500 --contact-force 150 --debounce-ticks 5
    """
    a, hands = cfg.hand_adapter, hands or {}
    parts = [python, f"{tools_dir}/dc_policy_launch.py", "--script", step.real_script, "--controller",
             step.real_controller, "--checkpoint", step.checkpoint.removesuffix(".pt"), "--config", step.real_config,
             *([] if dry_run else ["--iface", iface]), "--target", *(str(v) for v in step.target_policy_m),
             "--policy-time", str(step.policy_time_s)]
    for flag, sides in (("--closed-at-start", step.hands.closed_at_start), ("--open-at-start", step.hands.open_at_start)):
        if sides:
            parts += [flag, *sides]
    for side, spec in hands.items():
        parts += ["--hand", f"{side}={spec}"]
    parts += ["--speed", str(a.speed), "--force", str(a.force), "--contact-force", str(a.contact_force),
              "--debounce-ticks", str(a.debounce_ticks)]
    if dry_run:
        parts.append("--dry-run")
    cmd = " ".join(p if k == 1 or p.startswith("<") else shlex.quote(p) for k, p in enumerate(parts))
    return f'cd "$AH_DC_DIR/{cfg.dreamcontrol.real_dir}" && {cmd}'
