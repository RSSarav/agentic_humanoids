"""robot_base target <-> HumanML3D hint-frame transform (issue 031.1). Pure numpy.

Frames (ADR-06): ``robot_base`` = yaw-only frame at the pelvis xy projected to z=0, x = heading, captured at request time
(it coincides with DreamControl's generation world ``dc_gen`` at motion start). ``hml3d`` = HumanML3D (y-up, z-forward,
motion starts at the origin). The robot world is ``world = ROT_MAT @ hml`` with ``ROT_MAT = [[0,0,1],[1,0,0],[0,1,0]]``
(``submodules/DreamControl/TrajGen/sample/Button_Press_sim/retarget.py:62``), so ``hml = ROT_MAT.T @ robot`` i.e.
``hml = (robot_y, robot_z, robot_x)``.

Human-to-robot *scale* is not a frame transform (SMPL 1.74 m vs G1 1.32 m, ADR-06). It is a configurable
``human_from_robot`` map applied in robot_base axes before the permutation. Profiles
(``configs/motiongen/motiongen.yaml: hint_frame``):

* ``identity`` (the global default; with ``scale_xy``/``scale_z``/``offset_xyz``): hint = scale * target + offset, so
  the upstream numbers keep their meaning. The button skills override it per skill (below).
* ``shipped_affine_v0``: ``robot_hand = A @ hint_world + b`` fitted on the 96 shipped ``Button_Press_sim2`` samples
  (hint box -> retargeted ``right_rubber_hand``); the hint for a desired hand position is ``A^-1 (target - b)``.
* ``file``: a calibration YAML with ``A`` (3x3) and ``b`` (3) in the same convention; with ``calibration_key`` set, the
  map ``maps.<calibration_key>`` of a multi-map calibration set (031.2, ``configs/motiongen/hint_calibration.yaml``).
  The set is on by default for ``press_button`` only (``motiongen.yaml`` ``hint_frame.per_skill.press_button`` names its
  map); the other keys are switched on by :func:`agentic_humanoids.motiongen.calibration.calibration_overrides`. Such a
  map may carry ``hint_clip`` (``lo``/``hi``, robot axes): hints are clipped to the range it was measured on
  (``HintPoint.clipped``), so the inverse never extrapolates; :func:`from_hint_frame` stays the plain affine inverse.
  The round trip ``from_hint_frame(to_hint_frame(t).hint) == t`` therefore holds only while the hint is inside the
  clip box; a clipped hint maps back to the hand the map predicts at the box edge, not to ``t``.

``hint_frame.per_skill.<skill_id>`` overrides any of these keys for one skill. The default maps differ per skill: the
walk-up (``press_button``) uses the 031.2 set's affine map with ``hint_clip``; the stand-in-place skill
(``press_button_stand``) uses the provisional affine file ``configs/motiongen/calib_press_button_stand.yaml`` (no clip).

Clipping happens only for a calibration-set map with ``hint_clip``: the hint is clipped first, and ``in_box`` /
``box_distance_m`` then describe the clipped hint (``HintPoint.clipped`` marks targets that were moved into range).
Maps without ``hint_clip`` do not clamp: out-of-box targets are returned with ``in_box=False``.

Example:
    >>> import numpy as np
    >>> h = to_hint_frame([1.6, 0.1, 1.15], "robot_base")      # no skill: global identity map, hml = (y, z, x)
    >>> h.hint.round(3).tolist(), h.in_box
    ([0.1, 1.15, 1.6], True)
    >>> np.allclose(from_hint_frame(h.hint), [1.6, 0.1, 1.15])
    True
    >>> to_hint_frame([1.6, -0.15, 1.0], skill="press_button").hint.round(3).tolist()   # + per-skill map (031.2 set)
    [-0.186, 1.205, 1.577]
    >>> far = to_hint_frame([2.0, -0.15, 1.0], skill="press_button")    # beyond the measured hint range: clipped
    >>> far.clipped, far.in_box, (ROT_MAT @ far.hint).round(3).tolist()
    (True, True, [1.72, -0.183, 1.181])
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from agentic_humanoids.common.errors import AHError, invalid_request

from .config import load_config
from .registry import load_registry

__all__ = ["ROT_MAT", "FrameContext", "HintPoint", "to_hint_frame", "from_hint_frame", "hint_box", "hint_box_corners",
           "skill_map_config"]

#: robot world = ROT_MAT @ hml3d (test greps upstream retarget.py:62 for this matrix)
ROT_MAT = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def _quat_to_rot(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _yaw_rot(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass
class FrameContext:
    """Poses (in world) needed to express a target in ``robot_base``.

    ``base_pos``/``base_yaw`` describe ``robot_base`` (z = 0). ``pelvis_pos``/``pelvis_quat_wxyz`` describe ``pelvis``.

    Example:
        >>> ctx = FrameContext.from_pelvis_pose([2.0, 1.0, 0.75], [1, 0, 0, 0])
        >>> ctx.base_pos.tolist(), round(ctx.base_yaw, 3)
        ([2.0, 1.0, 0.0], 0.0)
    """

    base_pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    base_yaw: float = 0.0
    pelvis_pos: np.ndarray | None = None
    pelvis_quat_wxyz: np.ndarray | None = None

    @classmethod
    def from_pelvis_pose(cls, pos: Sequence[float], quat_wxyz: Sequence[float]) -> "FrameContext":
        """Derive ``robot_base`` from the pelvis pose (xy projected to z=0, yaw only).

        Example:
            >>> c = FrameContext.from_pelvis_pose([1.0, 0.5, 0.78], [0.7071068, 0, 0, 0.7071068])   # yaw +90 deg
            >>> c.base_pos.tolist(), round(c.base_yaw, 4)
            ([1.0, 0.5, 0.0], 1.5708)
        """
        pos = np.asarray(pos, dtype=float)
        R = _quat_to_rot(quat_wxyz)
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        return cls(base_pos=np.array([pos[0], pos[1], 0.0]), base_yaw=yaw, pelvis_pos=pos,
                   pelvis_quat_wxyz=np.asarray(quat_wxyz, dtype=float))

    @classmethod
    def from_base_pose(cls, pos_xy_yaw: Sequence[float]) -> "FrameContext":
        """``robot_base`` from ``(x, y, yaw)`` in world.

        Example:
            >>> FrameContext.from_base_pose([1.0, 2.0, 0.5]).base_yaw
            0.5
        """
        x, y, yaw = pos_xy_yaw
        return cls(base_pos=np.array([x, y, 0.0]), base_yaw=float(yaw))


@dataclass
class HintPoint:
    """Result of :func:`to_hint_frame`.

    Attributes: ``hint`` (3,) float64 HumanML3D xyz; ``robot_base`` (3,) the target in robot_base; ``in_box`` whether
    the hint lies inside the upstream sampling box of the skill (always True when the skill has no box);
    ``box_distance_m`` the largest per-axis distance of the hint outside that box (0 inside); ``profile`` the map
    profile used; ``clipped`` True when a calibration-set map's ``hint_clip`` moved the hint into its measured range
    (``in_box`` and ``box_distance_m`` then describe the clipped hint).

    Example:
        >>> h = to_hint_frame([1.6, 0.1, 1.15], "robot_base")
        >>> h.robot_base.tolist(), h.hint.round(3).tolist(), h.profile, h.clipped
        ([1.6, 0.1, 1.15], [0.1, 1.15, 1.6], 'identity', False)
    """

    hint: np.ndarray
    robot_base: np.ndarray
    in_box: bool
    skill: str | None = None
    profile: str = "identity"
    box_distance_m: float = 0.0
    clipped: bool = False


def _to_robot_base(target: np.ndarray, frame: str, ctx: FrameContext | None) -> np.ndarray:
    if frame == "robot_base":
        return target
    if ctx is None:
        raise AHError(invalid_request(f"frame '{frame}' needs a FrameContext", stage="request"))
    if frame == "world":
        return _yaw_rot(ctx.base_yaw).T @ (target - ctx.base_pos)
    if frame == "pelvis":
        if ctx.pelvis_pos is None or ctx.pelvis_quat_wxyz is None:
            raise AHError(invalid_request("frame 'pelvis' needs pelvis pose in FrameContext", stage="request"))
        p_world = _quat_to_rot(ctx.pelvis_quat_wxyz) @ target + ctx.pelvis_pos
        return _yaw_rot(ctx.base_yaw).T @ (p_world - ctx.base_pos)
    raise AHError(invalid_request(f"unsupported frame '{frame}' (robot_base|world|pelvis)", stage="request"))


def _from_robot_base(p_rb: np.ndarray, frame: str, ctx: FrameContext | None) -> np.ndarray:
    if frame == "robot_base":
        return p_rb
    if ctx is None:
        raise AHError(invalid_request(f"frame '{frame}' needs a FrameContext", stage="request"))
    p_world = _yaw_rot(ctx.base_yaw) @ p_rb + ctx.base_pos
    if frame == "world":
        return p_world
    if frame == "pelvis":
        return _quat_to_rot(ctx.pelvis_quat_wxyz).T @ (p_world - ctx.pelvis_pos)
    raise AHError(invalid_request(f"unsupported frame '{frame}'", stage="request"))


def skill_map_config(cfg: dict | None = None, skill: str | None = None) -> dict[str, Any]:
    """The ``hint_frame`` config block in effect for ``skill`` (global keys + ``per_skill.<skill>`` overrides).

    Example:
        >>> skill_map_config(skill="press_button")["calibration_key"], skill_map_config(skill="press_button_stand")["profile"]
        ('press_button', 'file')
        >>> skill_map_config()["offset_xyz"]
        [0.0, 0.0, 0.0]
    """
    hf = dict((cfg or load_config())["hint_frame"])
    over = (hf.pop("per_skill", None) or {}).get(skill) if skill else None
    if over:
        hf.update(over)
    return hf


def _map(cfg: dict | None = None, skill: str | None = None) -> tuple[np.ndarray, np.ndarray, str]:
    """Return ``(M, c, profile)`` with ``hint_world = M @ robot + c`` (robot_base axes, before permutation)."""
    M, c, profile, _ = _map_full(cfg, skill)
    return M, c, profile


def _map_full(cfg: dict | None = None, skill: str | None = None):
    """``(M, c, profile, clip)``; ``clip`` = ``(lo, hi)`` hint_world bounds of a 031.2 calibration-set map that has
    ``hint_clip`` (the hint range it was measured on), else ``None``."""
    hf = skill_map_config(cfg, skill)
    profile = hf.get("profile", "identity")
    clip = None
    if profile == "identity":
        M = np.diag([hf["scale_xy"], hf["scale_xy"], hf["scale_z"]]).astype(float)
        return M, np.asarray(hf["offset_xyz"], dtype=float), profile, clip
    if profile in ("shipped_affine_v0", "file"):
        if profile == "file":
            import yaml

            from .config import resolve_path

            with open(resolve_path(hf["calibration_file"])) as f:
                cal = yaml.safe_load(f)
            if hf.get("calibration_key") is not None:  # 031.2 multi-map set (motiongen/calibration.py): maps.<key>
                cal = cal["maps"][hf["calibration_key"]]
                if cal.get("hint_clip"):
                    clip = (np.asarray(cal["hint_clip"]["lo"], float), np.asarray(cal["hint_clip"]["hi"], float))
            A, b = np.asarray(cal["A"], float), np.asarray(cal["b"], float)
        else:
            A, b = np.asarray(hf["shipped_affine_v0"]["A"], float), np.asarray(hf["shipped_affine_v0"]["b"], float)
        Ainv = np.linalg.inv(A)
        return Ainv, -Ainv @ b, profile, clip
    raise AHError(invalid_request(f"unknown hint_frame.profile '{profile}'", stage="config"))


def _box_of(skill: str | None):
    if skill is None:
        return None
    spec = load_registry().get(skill)
    return spec.hint_box_hml


def to_hint_frame(target: Sequence[float], frame: str = "robot_base", frame_ctx: FrameContext | None = None,
                  skill: str | None = None, cfg: dict | None = None) -> HintPoint:
    """Convert a target to the HumanML3D coordinates the hint functions expect.

    Steps: (1) express the target in ``robot_base`` (world/pelvis need ``frame_ctx``), (2) apply the configured
    human_from_robot map, (2b) clip to the map's ``hint_clip`` when it has one (``HintPoint.clipped``), (3) permute
    robot axes to HumanML3D (``hml = (y, z, x)``).

    Args:
        target: xyz in metres in ``frame``.
        frame: ``robot_base`` | ``world`` | ``pelvis``.
        frame_ctx: poses needed for ``world``/``pelvis``.
        skill: registry id; selects the per-skill map (``hint_frame.per_skill``) and the hint box for ``in_box``.
        cfg: config override.

    Returns:
        :class:`HintPoint`.

    Example:
        >>> to_hint_frame([1.2, -0.15, 1.15]).hint.tolist()   # hml (y, z, x), global identity map
        [-0.15, 1.15, 1.2]
        >>> to_hint_frame([1.6, -0.15, 1.0], skill="press_button").hint.round(3).tolist()   # walk-up 031.2 calibration map
        [-0.186, 1.205, 1.577]
        >>> ctx = FrameContext.from_base_pose([5.0, 0.0, 0.0])
        >>> to_hint_frame([6.2, -0.15, 1.15], "world", ctx).hint.tolist()
        [-0.15, 1.15, 1.2000000000000002]
    """
    t = np.asarray(target, dtype=float).reshape(3)
    if not np.all(np.isfinite(t)):
        raise AHError(invalid_request("target contains non-finite values", stage="request"))
    p_rb = _to_robot_base(t, frame, frame_ctx)
    M, c, profile, clip = _map_full(cfg, skill)
    hint_world = M @ p_rb + c
    clipped = False
    if clip is not None:  # 031.2 set: never ask for a hint outside the range the map was measured on
        hw = np.clip(hint_world, clip[0], clip[1])
        clipped = bool(np.any(hw != hint_world))
        hint_world = hw
    hint = ROT_MAT.T @ hint_world
    box = _box_of(skill)
    in_box, dist = True, 0.0
    if box is not None:
        lo, hi = np.asarray(box.lo), np.asarray(box.hi)
        excess = np.maximum(lo - hint, 0.0) + np.maximum(hint - hi, 0.0)
        dist = float(np.max(excess))
        in_box = bool(dist <= 1e-9)
    return HintPoint(hint=hint, robot_base=p_rb, in_box=in_box, skill=skill, profile=profile, box_distance_m=dist,
                     clipped=clipped)


def from_hint_frame(hint: Sequence[float], frame: str = "robot_base", frame_ctx: FrameContext | None = None,
                    cfg: dict | None = None, skill: str | None = None) -> np.ndarray:
    """Inverse of :func:`to_hint_frame` (diagnostics): HumanML3D hint point -> target in ``frame``.

    Example:
        >>> from_hint_frame([-0.15, 1.15, 1.2]).tolist()
        [1.2, -0.15, 1.15]
        >>> from_hint_frame([-0.186, 1.205, 1.577], skill="press_button").round(2).tolist()
        [1.6, -0.15, 1.0]
    """
    h = np.asarray(hint, dtype=float).reshape(3)
    M, c, _ = _map(cfg, skill)
    p_rb = np.linalg.solve(M, ROT_MAT @ h - c)
    return _from_robot_base(p_rb, frame, frame_ctx)


def hint_box_corners(skill: str, cfg: dict | None = None) -> np.ndarray:
    """The 8 corners (8, 3) of the skill's upstream sampling box expressed in ``robot_base`` (through the skill's map,
    i.e. the targets whose hints fall on the box corners).

    Example:
        >>> hint_box_corners("press_button").shape
        (8, 3)
    """
    box = _box_of(skill)
    if box is None:
        raise AHError(invalid_request(f"skill '{skill}' has no hint box", stage="request"))
    lo, hi = np.asarray(box.lo), np.asarray(box.hi)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    return np.array([from_hint_frame(c, cfg=cfg, skill=skill) for c in corners])


def hint_box(skill: str, cfg: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Bounding box ``(lo, hi)`` in ``robot_base`` of the upstream sampling box.

    Example:
        >>> lo, hi = hint_box("press_button")      # hint box fwd 1.4..1.8, lat -0.4..0.4, up 1.1..1.2 through the map
        >>> lo.round(3).tolist(), hi.round(3).tolist()
        ([1.406, -0.366, 0.893], [1.862, 0.413, 1.016])
    """
    c = hint_box_corners(skill, cfg)
    return c.min(0), c.max(0)
