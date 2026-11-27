"""Punch scene (issue 160): one pad placed from the reference right-wrist path of a punch motion.

``place_pad_from_wrist`` (pure numpy) takes the wrist positions over the motion and a punch direction (default: the
horizontal direction from the first wrist position to the furthest one; pelvis heading +x if the wrist does not
move). The pad face centre is put ``contact_offset_m`` short of the wrist's furthest point along that direction, the
box centre ``depth_m / 2`` behind the face, yawed to face the robot. ``build_punch`` returns the
:class:`~agentic_humanoids.sim.scenes.base.SceneSpec`; ``extras["pad"]`` is the dict
:class:`~agentic_humanoids.sim.detectors.PunchDetector` takes (face centre, outward normal, face size).

Example:
    >>> import numpy as np
    >>> wrist = np.array([[0.10, -0.15, 1.00], [0.30, -0.15, 1.05], [0.50, -0.15, 1.05], [0.35, -0.15, 1.0]])
    >>> face, d = place_pad_from_wrist(wrist, contact_offset_m=0.02)
    >>> np.round(face, 3).tolist(), np.round(d, 3).tolist()
    ([0.48, -0.15, 1.05], [1.0, 0.0, 0.0])
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel

from ..paths import repo_root
from .base import SceneObjectSpec, SceneSpec

DEFAULT_YAML = repo_root() / "configs" / "sim" / "scenes" / "punch.yaml"


class PunchPadConfig(BaseModel):
    """The pad.

    Example:
        >>> PunchPadConfig().depth_m, PunchPadConfig().static
        (0.1, True)
    """

    object_id: str = "punch_pad"
    depth_m: float = 0.10
    width_m: float = 0.20
    height_m: float = 0.30
    color_name: str = "red"
    static: bool = True
    mass_kg: float = 1.0


class PunchConfig(BaseModel):
    """Scene configuration (``configs/sim/scenes/punch.yaml``).

    Example:
        >>> PunchConfig.from_yaml().wrist_body
        'right_wrist_yaw_link'
    """

    pad: PunchPadConfig = PunchPadConfig()
    wrist_body: str = "right_wrist_yaw_link"
    contact_offset_m: float = 0.02
    default_face_center: tuple[float, float, float] = (0.45, -0.15, 1.05)

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_YAML) -> PunchConfig:
        """Load the YAML config.

        Example:
            >>> PunchConfig.from_yaml().contact_offset_m
            0.02
        """
        with open(path) as f:
            return cls(**yaml.safe_load(f))


def _horizontal_unit(v, fallback=(1.0, 0.0, 0.0)) -> np.ndarray:
    v = np.array(v, float)
    v[2] = 0.0
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-3 else np.asarray(fallback, float)


def place_pad_from_wrist(wrist_path, direction=None, contact_offset_m: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """``(face_center (3,), punch direction (3,) horizontal unit)`` from the wrist path ``(T, 3)``.

    Example:
        >>> face, d = place_pad_from_wrist([[0, 0, 1.0], [0, 0, 1.0]])     # wrist still -> heading +x
        >>> d.tolist(), face.round(3).tolist()
        ([1.0, 0.0, 0.0], [-0.02, 0.0, 1.0])
    """
    p = np.asarray(wrist_path, float).reshape(-1, 3)
    if direction is None:
        far = int(np.argmax(np.linalg.norm((p - p[0])[:, :2], axis=1)))
        d = _horizontal_unit(p[far] - p[0])
    else:
        d = _horizontal_unit(direction)
    k = int(np.argmax(p @ d))
    return p[k] - contact_offset_m * d, d


def build_punch(cfg: PunchConfig, face_center=None, direction=None) -> SceneSpec:
    """Punch scene with the pad face at ``face_center`` (default ``default_face_center``), punched along ``direction``.

    ``extras``: ``pad`` (``PunchDetector`` input: face ``center``, outward ``normal``, ``size_yz``), ``punch_direction``.

    Example:
        >>> s = build_punch(PunchConfig.from_yaml())
        >>> s.get("punch_pad").pos, s.extras["pad"]["normal"], s.extras["pad"]["size_yz"]
        ((0.5, -0.15, 1.05), [-1.0, 0.0, 0.0], [0.2, 0.3])
    """
    pc = cfg.pad
    face = np.asarray(face_center if face_center is not None else cfg.default_face_center, float)
    d = _horizontal_unit(direction if direction is not None else (1.0, 0.0, 0.0))
    center = face + 0.5 * pc.depth_m * d
    yaw = float(np.arctan2(d[1], d[0]))
    pad = SceneObjectSpec(object_id=pc.object_id, class_name="pad", color_name=pc.color_name, shape="box",
                          size=(pc.depth_m, pc.width_m, pc.height_m), pos=tuple(round(float(x), 6) for x in center),
                          yaw=yaw, static=pc.static, mass_kg=pc.mass_kg)
    return SceneSpec(name="punch", objects=[pad],
                     extras={"pad": {"center": [round(float(x), 6) for x in face],
                                     "normal": [round(float(x), 6) + 0.0 for x in -d],
                                     "size_yz": [pc.width_m, pc.height_m]},
                             "punch_direction": [float(x) for x in d]})
