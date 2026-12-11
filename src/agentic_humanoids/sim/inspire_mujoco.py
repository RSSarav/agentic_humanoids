"""MuJoCo model of the real robot: SONIC's G1 with the Inspire RH56DFTP hands (for drawing and forward kinematics).

The model is the grafted URDF of :func:`agentic_humanoids.sim.inspire_hand.build_inspire_urdf` (SONIC's ``main.urdf``
with everything below each ``*_wrist_yaw_link`` replaced by Unitree's Inspire subtree; the 29-DoF body is untouched)
compiled by MuJoCo's URDF importer, plus a free joint on the pelvis. Visual meshes are kept (``discardvisual=false``:
contype / conaffinity 0, group 1), mesh paths stay absolute (``strippath=false``).

Joint order: MuJoCo numbers joints depth-first, so each hand's 12 finger joints come right after that arm's
``*_wrist_yaw_joint`` (``qpos`` is NOT ``[free 7, body 29, fingers 24]``). Address joints by name
(:func:`joint_qpos_index`); the 29 body joints keep their names (``schemas.g1_limits.MJCF_JOINT_NAMES``).

Example (needs ``mujoco``, the SONIC checkout and ``scripts/setup/fetch_inspire_hand.sh``)::

    >>> m = inspire_robot_spec().compile()                                       # doctest: +SKIP
    >>> m.nq, m.njnt                                                              # doctest: +SKIP
    (60, 54)
    >>> joint_qpos_index(m, ["left_hip_pitch_joint", "right_wrist_yaw_joint"])    # doctest: +SKIP
    [7, 47]
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any

from .inspire_hand import InspireHandConfig, build_inspire_urdf

__all__ = ["MUJOCO_COMPILER", "inspire_robot_spec", "joint_qpos_index"]

#: the ``<mujoco><compiler>`` block put into the URDF before MuJoCo reads it
MUJOCO_COMPILER = '<mujoco><compiler strippath="false" discardvisual="false" fusestatic="false"/></mujoco>'


def inspire_robot_spec(cfg: InspireHandConfig | None = None) -> Any:
    """``mujoco.MjSpec`` of the G1 + Inspire hands with a free joint on the root body (pelvis).

    Raises ``FileNotFoundError`` (naming ``scripts/setup/fetch_inspire_hand.sh``) when the Unitree files are not fetched.

    Example: see the module docstring.
    """
    import mujoco

    root = ET.fromstring(build_inspire_urdf(cfg).read_text())
    root.insert(0, ET.fromstring(MUJOCO_COMPILER))
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    spec.worldbody.first_body().add_freejoint()
    return spec


def joint_qpos_index(model: Any, names: list[str]) -> list[int]:
    """``qpos`` address of each named 1-DoF joint of a compiled model; ``KeyError`` names a missing joint.

    Example (any MuJoCo model)::

        >>> import mujoco
        >>> m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom size="0.1"/><body><joint name="a"/>'
        ...                                    '<geom size="0.1"/></body></body></worldbody></mujoco>')
        >>> joint_qpos_index(m, ["a"])
        [7]
    """
    out = []
    for n in names:
        try:
            out.append(int(model.jnt_qposadr[model.joint(n).id]))
        except KeyError:
            raise KeyError(f"joint {n!r} not in the model") from None
    return out
