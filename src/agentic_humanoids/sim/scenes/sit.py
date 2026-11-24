"""Sit scene (issue 067.2): a static box chair placed under the reference pelvis of the Sit trajectory.

Placement (``chair_from_pelvis``): find the frame where the pelvis geometry is lowest; the seat top is
``clearance_m`` below that lowest point (acceptance: 0-3 cm), the chair faces the pelvis heading at that frame and
its seat centre is ``seat_back_offset_m`` behind the pelvis origin. The chair is a static compound object
(seat + back + 4 legs). Only one Sit trajectory ships with DreamControl, so this is a qualitative demo scene.

Example:
    >>> c = chair_from_pelvis(np.array([0.1, 0.0, 0.62]), pelvis_low_z=0.50, heading_yaw=0.0,
    ...                       cfg=SitConfig.from_yaml())
    >>> round(c["seat_top_z"], 3), np.round(c["seat_center_xy"], 3).tolist(), c["yaw"]
    (0.485, [0.05, 0.0], 0.0)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel

from ..paths import repo_root
from .base import PartSpec, SceneObjectSpec, SceneSpec

DEFAULT_YAML = repo_root() / "configs" / "sim" / "scenes" / "sit.yaml"


class ChairConfig(BaseModel):
    """Box chair geometry.

    Example:
        >>> ChairConfig().seat_size
        (0.42, 0.45, 0.04)
    """

    object_id: str = "chair"
    seat_size: tuple[float, float, float] = (0.42, 0.45, 0.04)
    back_height_m: float = 0.45
    back_thickness_m: float = 0.04
    leg_size_m: float = 0.04
    color_name: str = "gray"


class SitConfig(BaseModel):
    """Scene configuration (``configs/sim/scenes/sit.yaml``).

    Example:
        >>> SitConfig().seat_back_offset_m
        0.05
    """

    chair: ChairConfig = ChairConfig()
    clearance_m: float = 0.015
    seat_back_offset_m: float = 0.05
    default_seat_top_z: float = 0.45
    default_center_xy: tuple[float, float] = (-0.30, 0.0)
    pelvis_body: str = "pelvis"

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_YAML) -> SitConfig:
        """Load the YAML config.

        Example:
            >>> SitConfig.from_yaml().clearance_m
            0.015
        """
        with open(path) as f:
            return cls(**yaml.safe_load(f))


def chair_from_pelvis(pelvis_pos: np.ndarray, pelvis_low_z: float, heading_yaw: float, cfg: SitConfig) -> dict:
    """Chair pose from the pelvis origin, its lowest geometry point and heading at the sit frame.

    Returns:
        ``{seat_top_z, seat_center_xy (2,), yaw}``.

    Example:
        >>> c = chair_from_pelvis(np.array([1.0, 1.0, 0.57]), 0.41, np.pi / 2, SitConfig())
        >>> round(c['seat_top_z'], 3), np.round(c['seat_center_xy'], 3).tolist()
        (0.395, [1.0, 0.95])
    """
    d = np.array([np.cos(heading_yaw), np.sin(heading_yaw)])
    xy = np.asarray(pelvis_pos, float)[:2] - d * cfg.seat_back_offset_m
    return {"seat_top_z": float(pelvis_low_z - cfg.clearance_m), "seat_center_xy": xy, "yaw": float(heading_yaw)}


def chair_object(cfg: SitConfig, seat_top_z: float, seat_center_xy, yaw: float) -> SceneObjectSpec:
    """Compound chair (seat, back behind the seat along -facing, 4 legs); frame origin = bbox centre.

    Example:
        >>> o = chair_object(SitConfig(), 0.45, (0.0, 0.0), 0.0)
        >>> o.extents().round(3).tolist()
        [0.42, 0.45, 0.9]
    """
    c = cfg.chair
    sd, sw, st = c.seat_size
    top_z = seat_top_z + c.back_height_m          # bbox: z from 0 to top_z
    zc = top_z / 2
    leg_h = seat_top_z - st
    dx, dy = sd / 2 - c.leg_size_m / 2, sw / 2 - c.leg_size_m / 2
    parts = [PartSpec(name="seat", size=(sd, sw, st), offset=(0.0, 0.0, seat_top_z - st / 2 - zc)),
             PartSpec(name="back", size=(c.back_thickness_m, sw, c.back_height_m),
                      offset=(-sd / 2 + c.back_thickness_m / 2, 0.0, seat_top_z + c.back_height_m / 2 - zc))]
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        parts.append(PartSpec(name=f"leg{i}", size=(c.leg_size_m, c.leg_size_m, leg_h),
                              offset=(sx * dx, sy * dy, leg_h / 2 - zc)))
    return SceneObjectSpec(object_id=c.object_id, class_name="chair", color_name=c.color_name, shape="compound",
                           parts=parts, pos=(float(seat_center_xy[0]), float(seat_center_xy[1]), zc), yaw=yaw,
                           static=True)


def sit_placement_from_motion(motion: dict, cfg: SitConfig | None = None, kin=None) -> dict:
    """Chair placement from an imported Sit CanonicalMotion (``load_canonical_npz`` dict), MuJoCo FK (sonic env).

    Returns:
        ``{seat_top_z, seat_center_xy, yaw, sit_frame, pelvis_low_z, pelvis_pos}``.

    Example (needs ``runs/import_dc``; run by ``tests/unit/test_sim_doctest_data.py``):
        >>> from agentic_humanoids.sim.kinematics import load_canonical_npz        # doctest: +SKIP
        >>> p = sit_placement_from_motion(load_canonical_npz(repo_root() / "runs/import_dc/Sit/0_n.npz"))  # doctest: +SKIP
        >>> round(p["pelvis_low_z"] - p["seat_top_z"], 3)                         # doctest: +SKIP
        0.015
    """
    from ..kinematics import G1Kinematics

    cfg = cfg or SitConfig()
    kin = kin or G1Kinematics()
    q, rp, rq = motion["q"], motion["root_pos"], motion["root_quat"]
    lows = np.array([kin.body_points(q[i], rp[i], rq[i], cfg.pelvis_body)[:, 2].min() for i in range(len(q))])
    k = int(np.argmin(lows))
    w, x, y, z = rq[k]
    yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    out = chair_from_pelvis(rp[k], float(lows[k]), yaw, cfg)
    out.update(sit_frame=k, pelvis_low_z=float(lows[k]), pelvis_pos=rp[k].copy())
    return out


def build_sit(cfg: SitConfig, placement: dict | None = None) -> SceneSpec:
    """Sit scene; ``placement`` from :func:`sit_placement_from_motion` (default: chair behind the robot).

    ``extras``: ``seat_top_z``, ``yaw``, ``seat_aabb`` (world AABB of the seat slab), ``seat_box`` (the seat slab in its
    own frame: ``center_xy, yaw, size_xy (depth, width), top_z``; used by ``SeatedDetector``) and
    ``pelvis_above_seat_ref_m`` (reference pelvis ORIGIN above the seat top at the sit frame; None without a motion).

    Example:
        >>> s = build_sit(SitConfig.from_yaml())
        >>> s.extras["seat_top_z"], [round(v, 3) for v in s.extras["seat_aabb"][0]], s.extras["seat_box"]["size_xy"]
        (0.45, [-0.51, -0.225, 0.41], [0.42, 0.45])
        >>> p = {"seat_top_z": 0.40, "seat_center_xy": np.array([1.0, 0.9]), "yaw": -1.25, "pelvis_pos": [1.0, 0.95, 0.566]}
        >>> round(build_sit(SitConfig(), p).extras["pelvis_above_seat_ref_m"], 3)
        0.166
    """
    p = placement or {"seat_top_z": cfg.default_seat_top_z, "seat_center_xy": np.asarray(cfg.default_center_xy),
                      "yaw": 0.0}
    obj = chair_object(cfg, p["seat_top_z"], p["seat_center_xy"], p["yaw"])
    seat = obj.part_poses()[f"{obj.object_id}__seat"]
    sd, sw, st = cfg.chair.seat_size
    corners = np.array([[sx * sd / 2, sy * sw / 2, sz * st / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    w = seat.apply(corners)
    ref = None if p.get("pelvis_pos") is None else float(np.asarray(p["pelvis_pos"], float)[2] - p["seat_top_z"])
    seat_box = {"center_xy": [float(seat.pos[0]), float(seat.pos[1])], "yaw": float(p["yaw"]),
                "size_xy": [float(sd), float(sw)], "top_z": float(p["seat_top_z"])}
    return SceneSpec(name="sit", objects=[obj],
                     extras={"seat_top_z": float(p["seat_top_z"]), "yaw": float(p["yaw"]),
                             "seat_aabb": [w.min(axis=0).tolist(), w.max(axis=0).tolist()], "seat_box": seat_box,
                             "pelvis_above_seat_ref_m": ref})
