"""Left-hand presses by mirroring (pre-freeze round, fix 1; ``press.allow_left_mirror``).

Every reach source is right-handed: the DreamControl stand-in-place bank (``Button_Press_real2``), API-1's stand
generator and the IK-only reach use the right arm. For a button on the robot's left the clip is made for the
**mirrored** target ``(x, -y, z)`` with that right-handed source and then mirrored back across the robot's sagittal
plane (:func:`agentic_humanoids.motiongen.ik.mirror.mirror_motion`: left/right joints swapped, roll and yaw joints
negated, ``root_pos.y`` and the root yaw/roll negated; phases, contact frame and fps unchanged). That is the same rule
as motiongen's G2A / API-1 left-hand path (``motiongen.mirror``). The G1 is kinematically symmetric, so the mirrored
clip puts the left hand where the right hand was, mirrored. The left-hand plan then goes through the same press-frame
search, arm IK (left arm), stroke, clearance and contact gate as a right-hand plan.

Pieces:

* :class:`MirroredSource` wraps any :class:`~.regrounding.MotionSource`; right-hand requests pass through unchanged.
* :func:`press_hand` picks the hand once per request: ``press_button_stand`` = sign of the target's y in the request
  pelvis frame (left when ``y > press.left_min_y_m``); ``press_button`` (walk-up) = the button's lateral offset in the
  wall-facing frame at the request pose (left when it exceeds ``approach.left_min_lateral_m``), so the approach can aim
  for the mirrored standoff.
* :func:`side_standoff` / :func:`side_reach_box_y`: the approach geometry of a hand (left = y mirrored).

Example (pure numpy; a 3-frame right-hand clip comes back left-handed for a left target):
    >>> from agentic_humanoids.orchestrator.regrounding import ListSource
    >>> from agentic_humanoids.schemas import CanonicalMotion
    >>> src = MirroredSource(ListSource([CanonicalMotion.standing(3).copy(end_effector="right_rubber_hand", contact_frame=1)]))
    >>> (m, lab), = src.candidates(np.array([0.48, 0.17, 0.2]), "left", 1)
    >>> m.end_effector, lab, m.provenance["left_mirror"]["target_pelvis_mirrored"]
    ('left_rubber_hand', 'list:0', [0.48, -0.17, 0.2])
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.frames import Pose, quat_yaw
from agentic_humanoids.schemas import CanonicalMotion

__all__ = ["MirroredSource", "clip_side", "mirror_clip_to", "press_hand", "side_standoff", "side_reach_box_y"]


def clip_side(m: CanonicalMotion) -> str:
    """Hand of a press clip from its ``end_effector`` (default right).

    Example:
        >>> clip_side(CanonicalMotion.standing(2).copy(end_effector="left_rubber_hand")), clip_side(CanonicalMotion.standing(2))
        ('left', 'right')
    """
    return "left" if str(m.end_effector or "").startswith("left") else "right"


def mirror_clip_to(m: CanonicalMotion, side: str, *, target_pelvis_mirrored=None, by: str = "orchestrator") -> CanonicalMotion:
    """``m`` as a clip of hand ``side``: unchanged when it already is one, else mirrored (``mirror_motion``) with a
    ``provenance["left_mirror"]`` record (``by``, the mirrored request target).

    Example:
        >>> m = CanonicalMotion.standing(2).copy(end_effector="right_rubber_hand"); m.q[:, 23] = -0.3   # right shoulder roll
        >>> l = mirror_clip_to(m, "left"); l.end_effector, round(float(l.q[0, 16]), 2), l.provenance["left_mirror"]["by"]
        ('left_rubber_hand', 0.3, 'orchestrator')
        >>> mirror_clip_to(l, "left") is l
        True
    """
    if clip_side(m) == side:
        return m
    from agentic_humanoids.motiongen.ik.mirror import mirror_motion

    out = mirror_motion(m)
    rec = {"by": by, "from_side": clip_side(m), "to_side": side}
    if target_pelvis_mirrored is not None:
        rec["target_pelvis_mirrored"] = [round(float(x), 5) + 0.0 for x in np.asarray(target_pelvis_mirrored, dtype=np.float64)]
    return out.copy(provenance=dict(out.provenance) | {"left_mirror": rec})


class MirroredSource:
    """Left-hand candidates from a right-handed source: ask it for the mirrored target, mirror the clips back.

    ``name`` / ``last_error`` / ``served_by`` / ``errors`` / ``last_result`` are the wrapped source's (labels stay
    ``bank:<clip>`` / ``api1:<job>`` / ``ik:<...>``, so callers that check the label prefix keep working; the mirroring
    is recorded in ``motion.provenance["left_mirror"]``). A clip that already uses the requested hand (e.g. an API-1
    result API-1 mirrored itself) is passed through unchanged.

    Example:
        >>> from agentic_humanoids.orchestrator.regrounding import ListSource
        >>> s = MirroredSource(ListSource([CanonicalMotion.standing(3)])); s.name
        'list'
        >>> s.candidates(np.zeros(3), "right", 1)[0][0].end_effector is None      # right-hand request: unchanged
        True
    """

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    @property
    def name(self) -> str:
        """The wrapped source's name.

        Example:
            >>> from agentic_humanoids.orchestrator.regrounding import ListSource
            >>> MirroredSource(ListSource([])).name
            'list'
        """
        return str(getattr(self.inner, "name", ""))

    def __getattr__(self, item: str) -> Any:  # last_error, served_by, errors, last_result, bank, ...
        if item == "inner":
            raise AttributeError(item)
        return getattr(self.inner, item)

    def candidates(self, target_pelvis, side, k, *, seed=None, press_dir=None, **kw) -> list[tuple[CanonicalMotion, str]]:
        """Candidates for ``side``; ``left`` = the wrapped source's right-hand candidates for ``(x, -y, z)`` (press
        direction mirrored too), mirrored back.

        Example:
            >>> from agentic_humanoids.orchestrator.regrounding import ListSource
            >>> src = MirroredSource(ListSource([CanonicalMotion.standing(3).copy(end_effector="right_rubber_hand")]))
            >>> [m.end_effector for m, _ in src.candidates(np.array([0.5, 0.2, 0.2]), "left", 1, press_dir=[1.0, 0.1, 0.0])]
            ['left_rubber_hand']
        """
        if side != "left":
            return self.inner.candidates(target_pelvis, side, k, seed=seed, press_dir=press_dir, **kw)
        from agentic_humanoids.motiongen.ik.mirror import mirror_point

        tm = mirror_point(np.asarray(target_pelvis, dtype=np.float64))
        dm = None if press_dir is None else mirror_point(np.asarray(press_dir, dtype=np.float64))
        out = self.inner.candidates(tm, "right", k, seed=seed, press_dir=dm, **kw)
        return [(mirror_clip_to(m, "left", target_pelvis_mirrored=tm), lab) for m, lab in out]


def press_hand(cfg: Any, skill_walks: bool, face_world, press_dir_world, pelvis_req: Pose) -> dict[str, Any]:
    """Which hand presses (decided once per request, before anything moves).

    ``press.allow_left_mirror`` off -> right. Stand skill: the commanded contact point (face + penetration) in the
    yaw-only request pelvis frame; left when its y > ``press.left_min_y_m``. Walk-up skill: the button's lateral
    offset from the robot in the wall-facing frame (x along the press direction); left when it exceeds
    ``approach.left_min_lateral_m`` (the approach then aims for the mirrored standoff).

    Returns ``{"side", "rule", "y_m"}``.

    Example:
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> cfg = load_orchestrator_config()
        >>> press_hand(cfg, False, [0.45, 0.2, 1.0], [1, 0, 0], Pose([0, 0, 0.78]))["side"]
        'left'
        >>> press_hand(cfg, True, [1.6, 0.05, 1.0], [1, 0, 0], Pose([0, 0, 0.78]))["side"]       # 5 cm left: right-hand standoff
        'right'
        >>> press_hand(cfg, True, [1.6, 0.25, 1.0], [1, 0, 0], Pose([0, 0, 0.78]))["side"]
        'left'
        >>> press_hand(load_orchestrator_config(["press.allow_left_mirror=false"]), False, [0.45, 0.2, 1.0], [1, 0, 0], Pose())["rule"]
        'right_only'
    """
    d = np.asarray(press_dir_world, dtype=np.float64)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    face = np.asarray(face_world, dtype=np.float64).reshape(3)
    if not cfg.press.allow_left_mirror:
        return {"side": "right", "rule": "right_only", "y_m": None}
    if skill_walks:
        yaw = float(np.arctan2(d[1], d[0]))
        rel = face[:2] - np.asarray(pelvis_req.pos, dtype=np.float64)[:2]
        y = float(-np.sin(yaw) * rel[0] + np.cos(yaw) * rel[1])
        lim, rule = float(cfg.approach.left_min_lateral_m), "walkup_lateral"
    else:
        yaw = float(quat_yaw(pelvis_req.quat))
        tw = face + float(cfg.press.penetration_m) * d
        rel = tw[:2] - np.asarray(pelvis_req.pos, dtype=np.float64)[:2]
        y = float(-np.sin(yaw) * rel[0] + np.cos(yaw) * rel[1])
        lim, rule = float(cfg.press.left_min_y_m), "stand_pelvis_y"
    return {"side": "left" if y > lim else "right", "rule": rule, "y_m": round(y, 4) + 0.0, "limit_m": lim}


def side_standoff(cfg: Any, side: str) -> tuple[float, float]:
    """``approach.standoff_xy`` for the hand (left = y mirrored).

    Example:
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> side_standoff(load_orchestrator_config(), "left"), side_standoff(load_orchestrator_config(), "right")
        ((0.45, 0.2), (0.45, -0.2))
    """
    sx, sy = cfg.approach.standoff_xy
    return (float(sx), -float(sy) if side == "left" else float(sy))


def side_reach_box_y(cfg: Any, side: str) -> tuple[float, float]:
    """``approach.reach_box_y`` for the hand (left = mirrored interval).

    Example:
        >>> from agentic_humanoids.orchestrator.config import load_orchestrator_config
        >>> side_reach_box_y(load_orchestrator_config(), "left")
        (0.06, 0.33)
    """
    lo, hi = cfg.approach.reach_box_y
    return (-float(hi), -float(lo)) if side == "left" else (float(lo), float(hi))
