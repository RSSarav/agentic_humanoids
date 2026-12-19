"""Fixed vocabulary of the task loop: the literal values the types, the plan graph and the tool catalogue share.

One place for every closed set (hands, explore move kinds, hand actions, grasp types, motion kinds, sensor kinds,
preconditions, gates), so the static plan check (R1 GaP), the tool catalogue (R10 CaP-X: no invented skills) and the
verifier rule (R11) agree by construction.

Example:
    >>> sorted(GATES)[:3], "target_fresh" in PRECONDITIONS, EXPLORE_KINDS[:3]
    (['C0_target_fresh', 'C1_stance', 'C2_pregrasp'], True, ('back', 'forward', 'sidestep'))
    >>> GATES["C4_closure"].sensor_kind
    'tactile'
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

__all__ = [
    "Hand", "ExploreKind", "HandAction", "GraspType", "MotionKind", "SensorKind", "Decision", "StopReason",
    "HANDS", "EXPLORE_KINDS", "HAND_ACTIONS", "GRASP_TYPES", "MOTION_KINDS", "SENSOR_KINDS", "PRIMARY_SENSOR_KINDS",
    "PRECONDITIONS", "GateDef", "GATES",
]  # fmt: skip

Hand = Literal["left", "right"]
#: small bounded explore moves (``walk`` = to a farther viewpoint); every one is a DreamControl motion with a card
ExploreKind = Literal["back", "forward", "sidestep", "turn", "look_lower", "stand_tall", "walk"]
HandAction = Literal["open", "close", "grasp", "release"]
GraspType = Literal["power", "pinch", "top", "touch"]
#: what a generated motion is for (the generator picks its DreamControl conditioning from it)
MotionKind = Literal["reach", "explore", "walk", "posture", "retract", "place"]
#: R11: proprioceptive / tactile / geometric sensors decide; visual / vlm / user votes are secondary
SensorKind = Literal["proprioceptive", "tactile", "geometric", "visual", "vlm", "user"]
#: R4 HERO decision on a measured palm-to-target error
Decision = Literal["pass", "ik_correct", "regenerate", "reapproach"]
StopReason = Literal["none", "rejected", "export_refused", "monitor", "soft_stop", "error", "cancelled"]

HANDS: tuple[str, ...] = get_args(Hand)
EXPLORE_KINDS: tuple[str, ...] = get_args(ExploreKind)
HAND_ACTIONS: tuple[str, ...] = get_args(HandAction)
GRASP_TYPES: tuple[str, ...] = get_args(GraspType)
MOTION_KINDS: tuple[str, ...] = get_args(MotionKind)
SENSOR_KINDS: tuple[str, ...] = get_args(SensorKind)
#: sensor kinds whose FAIL overrides a visual / VLM success (R11)
PRIMARY_SENSOR_KINDS: frozenset[str] = frozenset({"proprioceptive", "tactile", "geometric"})

#: preconditions a plan node may declare (checked statically against the nodes before it, and at run time)
PRECONDITIONS: dict[str, str] = {
    "target_fresh": "the node's object was located after the last robot motion (C0)",
    "stance_ok": "the object is inside the stance band from the current stance (C1, R5 Being-0)",
    "reachable": "pre-execution feasibility passed: reachable, IK solvable, joint limits (R7)",
    "hand_empty": "the node's hand holds nothing (finger angles / force)",
    "holding": "the node's hand holds the object (force / finger angles, C4-C5)",
    "grasp_planned": "a grasp of the node's object was planned from its perceived size / pose and passed (grasp_plan)",
}


@dataclass(frozen=True)
class GateDef:
    """One postcondition gate: what it checks and which sensor decides it (R11: the cheapest correct sensor).

    Example:
        >>> GATES["C2_pregrasp"].deciding_sensor
        'fk_palm_vs_reperceived_target'
    """

    gate_id: str
    checks: str
    deciding_sensor: str
    sensor_kind: SensorKind


GATES: dict[str, GateDef] = {g.gate_id: g for g in (
    GateDef("C0_target_fresh", "object located, unique, confident, after the last motion", "head_rgbd_locate", "geometric"),
    GateDef("C1_stance", "object inside the stance band from the measured stance", "fk_base_vs_target", "geometric"),
    GateDef("C2_pregrasp", "palm point at the target within tolerance (HERO window)", "fk_palm_vs_reperceived_target", "geometric"),
    GateDef("C3_contact", "contact on thumb + one finger", "inspire_finger_force", "tactile"),
    GateDef("C4_closure", "fingers stalled short of full closure under load", "inspire_finger_angles_force", "tactile"),
    GateDef("C5_lift", "object rises with the hand: finger force sustained AND the head camera re-locates it above its "
            "pre-grasp height", "inspire_finger_force", "tactile"),
    GateDef("C7_place", "object at the place target", "head_rgbd_locate", "geometric"),
    GateDef("C8_release", "hand empty, fingers open", "inspire_finger_angles_force", "tactile"),
    GateDef("motion_done", "SONIC played the motion with no monitor breach", "lowstate_monitors", "proprioceptive"),
    GateDef("grasp_planned", "a grasp fits the perceived object: hand aperture, approach, grasp point", "grasp_plan_on_perceived_object", "geometric"),
    GateDef("explore_found", "the object was found after an explore move", "head_rgbd_locate", "geometric"),
)}  # fmt: skip
