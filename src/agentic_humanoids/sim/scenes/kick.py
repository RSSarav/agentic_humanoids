"""Kick scene (issue 067.1): one dynamic ball placed from the reference foot at the kick frame.

DreamControl's ``kick_pos`` tag is mislabelled (it is the right-HAND position), so the ball pose comes from forward
kinematics of ``right_ankle_roll_link`` at the kick frame (``contact_frame`` of the imported CanonicalMotion):

* kick direction = 3D velocity of the foot body at the kick frame (central difference; pelvis heading if still);
* the ball centre lies on the ray from the foot-geometry centroid along that direction, at the distance where the
  closest foot point is ``clearance_m`` from the ball surface.

Measured on all 68 shipped Kick_sim2 imports (``scripts/sim/measure_kick_placements.py``): at the kick frame the
right_ankle_roll_link origin is 0.29-0.87 m above the ground (median 0.58 m; lowest foot-geometry point 0.24-0.82 m,
placed ball centre 0.17-0.96 m), a high kick at an aerial target, so the ball cannot rest on the ground (68/68 float).
The foot velocity there points steeply down in 39/68 clips (z component < -0.3), which is why ``KickDetector`` measures
the kick horizontally. Such a ball is **floating**: it spawns with gravity
disabled and the scene runner re-enables gravity once it has moved > ``release_disp_m`` (first touch). When the
placement would put the ball below the ground, it is put on the ground in front of the foot instead.
``place_ball_from_foot`` / ``place_ball_on_ground`` are pure numpy; ``kick_placement_from_motion`` adds MuJoCo FK.

Example:
    >>> import numpy as np
    >>> foot = np.array([[0.10, 0.0, 0.40], [0.22, 0.0, 0.41], [0.20, 0.03, 0.45]])
    >>> c, d = place_ball_from_foot(foot, np.array([1.0, 0.0, 0.0]), radius_m=0.07, clearance_m=0.005)
    >>> np.round(c, 3).tolist(), round(ball_foot_gap(foot, c, 0.07), 4)
    ([0.294, 0.01, 0.42], 0.005)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel

from ..paths import repo_root
from .base import SceneObjectSpec, SceneSpec

DEFAULT_YAML = repo_root() / "configs" / "sim" / "scenes" / "kick.yaml"


class KickBallConfig(BaseModel):
    """The ball.

    Example:
        >>> KickBallConfig().radius_m
        0.07
    """

    object_id: str = "ball_kick"
    radius_m: float = 0.07
    mass_kg: float = 0.3
    color_name: str = "orange"
    linear_damping: float = 0.3
    angular_damping: float = 0.5
    restitution: float = 0.3


class KickConfig(BaseModel):
    """Scene configuration (``configs/sim/scenes/kick.yaml``).

    Example:
        >>> KickConfig().clearance_m
        0.005
    """

    ball: KickBallConfig = KickBallConfig()
    foot_body: str = "right_ankle_roll_link"
    clearance_m: float = 0.005
    default_center_xy: tuple[float, float] = (0.30, -0.12)
    release_disp_m: float = 0.005

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_YAML) -> KickConfig:
        """Load the YAML config.

        Example:
            >>> KickConfig.from_yaml().foot_body
            'right_ankle_roll_link'
        """
        with open(path) as f:
            return cls(**yaml.safe_load(f))


def ball_foot_gap(foot_points: np.ndarray, center: np.ndarray, radius_m: float) -> float:
    """Smallest distance from any foot point to the ball surface (negative = penetration).

    Example:
        >>> ball_foot_gap(np.array([[0.0, 0, 0.07]]), np.array([0.1, 0, 0.07]), 0.07)
        0.03
    """
    return float(np.round(np.linalg.norm(np.asarray(foot_points) - center, axis=1).min() - radius_m, 12))


def _solve_along(pts: np.ndarray, base: np.ndarray, d: np.ndarray, radius_m: float, clearance_m: float) -> np.ndarray:
    """Centre ``base + s d`` with the smallest s in front of the closest approach whose gap is ``clearance_m``."""
    s0 = float(((pts - base) @ d).max())
    ss = np.arange(s0 - 3 * radius_m, s0 + 3 * radius_m + clearance_m, 0.001)
    g = np.array([ball_foot_gap(pts, base + d * s, radius_m) for s in ss])
    i = int(np.argmin(g))
    if g[i] >= clearance_m:                          # never that close: the closest possible spot
        return base + d * ss[i]
    j = i + int(np.argmax(g[i:] >= clearance_m))
    lo, hi = float(ss[j - 1]), float(ss[j])
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ball_foot_gap(pts, base + d * mid, radius_m) < clearance_m else (lo, mid)
    return base + d * hi


def place_ball_from_foot(foot_points: np.ndarray, direction: np.ndarray, radius_m: float,
                         clearance_m: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
    """Ball centre in front of the foot along the 3D ``direction`` (ray from the foot centroid).

    Returns:
        (centre (3,), unit direction (3,)).

    Example:
        >>> c, d = place_ball_from_foot(np.array([[0.2, 0.0, 0.4]]), np.array([1.0, 0, 0]), 0.07, 0.005)
        >>> c.round(3).tolist(), d.tolist()
        ([0.275, 0.0, 0.4], [1.0, 0.0, 0.0])
    """
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    pts = np.asarray(foot_points, float)
    return _solve_along(pts, pts.mean(axis=0), d, radius_m, clearance_m), d


def place_ball_on_ground(foot_points: np.ndarray, direction_xy: np.ndarray, radius_m: float,
                         clearance_m: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
    """Ball resting on the ground (centre z = radius) in front of the foot along the horizontal direction.

    Example:
        >>> foot = np.array([[0.10, 0.0, 0.03], [0.22, 0.0, 0.02], [0.20, 0.03, 0.05]])
        >>> c, _ = place_ball_on_ground(foot, np.array([1.0, 0.0]), 0.07)
        >>> np.round(c, 3).tolist()
        [0.275, 0.01, 0.07]
    """
    d = np.asarray(direction_xy, float)[:2]
    d = np.array([*(d / np.linalg.norm(d)), 0.0])
    pts = np.asarray(foot_points, float)
    m = pts.mean(axis=0)
    base = np.array([m[0], m[1], radius_m])
    return _solve_along(pts, base, d, radius_m, clearance_m), d


def kick_placement_from_motion(motion: dict, cfg: KickConfig | None = None, kin=None) -> dict:
    """Ball placement from an imported Kick CanonicalMotion (``load_canonical_npz`` dict).

    Returns:
        ``{center, direction, kick_frame, foot_gap_m, foot_pos, floating}``.

    Example (needs ``runs/import_dc``; run by ``tests/unit/test_sim_doctest_data.py``):
        >>> from agentic_humanoids.sim.kinematics import load_canonical_npz        # doctest: +SKIP
        >>> p = kick_placement_from_motion(load_canonical_npz(repo_root() / "runs/import_dc/Kick/11_n.npz"))  # doctest: +SKIP
        >>> round(p["foot_gap_m"], 3), p["floating"]                                 # doctest: +SKIP
        (0.005, True)
    """
    from ..kinematics import G1Kinematics

    cfg = cfg or KickConfig()
    kin = kin or G1Kinematics()
    q, rp, rq = motion["q"], motion["root_pos"], motion["root_quat"]
    k = int(motion["meta"]["contact_frame"])
    k0, k1 = max(k - 1, 0), min(k + 1, len(q) - 1)
    p0, p1 = (kin.body_pos(q[i], rp[i], rq[i], cfg.foot_body) for i in (k0, k1))
    v = p1 - p0
    if np.linalg.norm(v) < 1e-3:
        w, x, y, z = rq[k]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        v = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    pts = kin.body_points(q[k], rp[k], rq[k], cfg.foot_body)
    r = cfg.ball.radius_m
    c, d = place_ball_from_foot(pts, v, r, cfg.clearance_m)
    floating = bool(c[2] > r + 1e-3)
    if c[2] < r:
        c, d = place_ball_on_ground(pts, v[:2], r, cfg.clearance_m)
        floating = False
    return {"center": c, "direction": d, "kick_frame": k, "foot_gap_m": ball_foot_gap(pts, c, r),
            "foot_pos": kin.body_pos(q[k], rp[k], rq[k], cfg.foot_body), "floating": floating}


def build_kick(cfg: KickConfig, center: np.ndarray | None = None, direction: np.ndarray | None = None) -> SceneSpec:
    """Kick scene with the ball at ``center`` (default: ``default_center_xy`` on the ground).

    ``extras``: ``kick_direction`` (unit 3D), ``ball_radius_m``, ``floating`` (gravity off until first touch),
    ``release_disp_m``.

    Example:
        >>> s = build_kick(KickConfig.from_yaml())
        >>> s.get("ball_kick").pos, s.extras["kick_direction"], s.extras["floating"]
        ((0.3, -0.12, 0.07), [1.0, 0.0, 0.0], False)
    """
    b = cfg.ball
    c = np.asarray(center, float) if center is not None else np.array([*cfg.default_center_xy, b.radius_m])
    d = np.asarray(direction, float) if direction is not None else np.array([1.0, 0.0, 0.0])
    ball = SceneObjectSpec(object_id=b.object_id, class_name="ball", color_name=b.color_name, shape="sphere",
                           size=(b.radius_m, 0.0, 0.0), pos=tuple(float(x) for x in c), static=False,
                           mass_kg=b.mass_kg, linear_damping=b.linear_damping, angular_damping=b.angular_damping,
                           restitution=b.restitution, disable_gravity=bool(c[2] > b.radius_m + 1e-3))
    return SceneSpec(name="kick", objects=[ball],
                     extras={"kick_direction": [float(x) for x in d], "ball_radius_m": b.radius_m,
                             "floating": bool(c[2] > b.radius_m + 1e-3), "release_disp_m": cfg.release_disp_m})
