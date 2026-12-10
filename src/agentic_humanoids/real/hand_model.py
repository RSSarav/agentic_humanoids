"""Geometry and mass of the Inspire RH56DFTP hands on the G1 wrists (``configs/real/inspire_hand_model.yaml``).

Module note. The numbers come from Unitree's robot model (``unitreerobotics/unitree_ros``,
``robots/g1_description/g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf``), derived by
``scripts/real/tools/inspire_hand_model.py`` (forward kinematics through the finger joints, mimic joints followed). They
were NOT measured on our hands (``measured: false``). Every vector is in that side's ``*_wrist_yaw_link`` frame: origin on
the wrist yaw joint, x along the hand towards the fingertips; the right palm faces +y, the left palm -y; the rubber
hand's origin is 0.0415 m along x. Fingertips are the fingertip tactile-pad frames and the boxes enclose frame origins and
link centres of mass: the hand's surface is outside them by the finger and palm thickness, which the URDF does not give.

What uses it: the sim gate. With ``gripper.enabled`` in ``configs/real/g1_real.yaml``, ``scripts/real/sim_gate.sh`` runs
``python -m agentic_humanoids.real.hand_model --sim-payload <json>`` and hands the file to the sim, which then gives
each wrist (wrist link + hand) the mass and centre of mass below (``scripts/real/sim/inspire_hand_mass.py``).
Against the rubber hand (0.170 kg) an Inspire hand adds 0.708 kg per wrist. The model gear_sonic's sim loop loads has
Dex3 hands (0.697 kg below each wrist link), so in the sim gate each wrist gains 0.182 kg and its centre of mass moves
from 0.099 m to 0.122 m (right) / 0.129 m (left) along the hand.
The planning geometry in ``g1_real.yaml`` (``gripper.points_*``, ``press_contact_offset_m``) is not read from here yet.

Example:
    >>> hm = load_hand_model()
    >>> hm.measured, hm.hands["right"].mass_kg, hm.hands["right"].added_mass_vs_rubber_kg
    (False, 0.8783, 0.7083)
    >>> hm.hands["right"].poses["open"].reach_x_m, hm.hands["right"].poses["closed"].reach_x_m
    (0.287147, 0.205988)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Annotated

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

from agentic_humanoids.real.config import REPO_ROOT, load_real_config

__all__ = ["HandModel", "HandSide", "load_hand_model", "write_sim_payload"]

DEFAULT_MODEL = REPO_ROOT / "configs" / "real" / "inspire_hand_model.yaml"

Vec3 = Annotated[list[float], Field(min_length=3, max_length=3)]
Sym6 = Annotated[list[float], Field(min_length=6, max_length=6)]  # ixx, iyy, izz, ixy, ixz, iyz


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Source(_M):
    """Where the numbers came from (file names only; the files are not in this repository)."""

    urdf: str
    urdf_sha256: str
    mjcf: str | None = None


class SimCfg(_M):
    """Which finger pose's centre of mass and inertia the sim gate puts on the wrist."""

    pose: str = "closed"


class Inertial(_M):
    """Mass, centre of mass and inertia about it (wrist yaw link frame)."""

    mass_kg: float = Field(gt=0.0)
    com_m: Vec3
    inertia_kgm2: Sym6


class RubberHand(Inertial):
    """The rubber hand of the MuJoCo G1 (its wrist body minus the URDF's wrist link) and where its mesh sits."""

    geom_pos_m: Vec3 | None = None


class Mount(_M):
    """The hand's base link in the wrist yaw link frame."""

    link: str
    xyz_m: Vec3
    rpy_rad: Vec3


class Pose(_M):
    """One finger pose: the hand's centre of mass and inertia, how far along x each part reaches, the box around all
    frame origins and link centres of mass, and the fingertip points."""

    com_m: Vec3
    inertia_kgm2: Sym6
    reach_x_m: float
    reach_part: str
    front_x_m: dict[str, float]
    box_min_m: Vec3
    box_max_m: Vec3
    fingertips_m: dict[str, Vec3]


class Grasp(_M):
    """Side grasp between the thumb tip and the midpoint of the index and middle tips, thumb opposed.
    ``table`` rows: closing fraction, width, centre x, y, z."""

    max_width_m: float
    centre_open_m: Vec3
    min_width_m: float
    closing_at_min_width: float
    table: list[Annotated[list[float], Field(min_length=5, max_length=5)]] = Field(min_length=2)


class HandSide(_M):
    """One hand: every link below ``wrist_link``."""

    wrist_link: str
    links: int
    mass_kg: float = Field(gt=0.0)
    mount: Mount
    wrist_link_inertial: Inertial
    rubber_hand: RubberHand | None = None
    added_mass_vs_rubber_kg: float | None = None
    palm_centre_m: Vec3 | None = None
    fingertip_links: dict[str, str]
    poses: dict[str, Pose]
    grasp: Grasp | None = None

    def grasp_at_width(self, width_m: float) -> tuple[float, list[float]]:
        """Closing fraction and grasp centre at which the thumb and index/middle tips are ``width_m`` apart
        (linear interpolation in ``grasp.table``, on its closing side up to the smallest width).

        Example:
            >>> closing, centre = load_hand_model().hands["right"].grasp_at_width(0.05)
            >>> round(closing, 3), [round(v, 3) for v in centre]
            (0.377, [0.216, 0.08, 0.029])
        """
        if self.grasp is None:
            raise ValueError(f"{self.wrist_link}: the model has no grasp table")
        t = np.array(self.grasp.table)
        t = t[: int(np.argmin(t[:, 1])) + 1][::-1]  # widths ascending
        if not t[0, 1] <= width_m <= t[-1, 1]:
            raise ValueError(f"width {width_m} m is outside the model's {t[0, 1]:.3f}-{t[-1, 1]:.3f} m")
        return (float(np.interp(width_m, t[:, 1], t[:, 0])),
                [float(np.interp(width_m, t[:, 1], t[:, k])) for k in (2, 3, 4)])

    def wrist_inertial(self, pose: str) -> dict:
        """Wrist yaw link and hand taken together, for one finger pose: what a simulated wrist has to carry.

        Example:
            >>> w = load_hand_model().hands["right"].wrist_inertial("closed")
            >>> round(w["mass_kg"], 4), [round(v, 4) for v in w["com_m"]]
            (0.9629, [0.1219, 0.0049, 0.0025])
        """
        parts = [(self.wrist_link_inertial.mass_kg, self.wrist_link_inertial.com_m, self.wrist_link_inertial.inertia_kgm2),
                 (self.mass_kg, self.poses[pose].com_m, self.poses[pose].inertia_kgm2)]
        mass = sum(m for m, _, _ in parts)
        com = sum(m * np.array(c) for m, c, _ in parts) / mass
        inertia = np.zeros((3, 3))
        for m, c, (xx, yy, zz, xy, xz, yz) in parts:
            d = np.array(c) - com
            inertia += np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) + m * (d @ d * np.eye(3) - np.outer(d, d))
        return {"mass_kg": float(mass), "com_m": com.tolist(),
                "inertia_kgm2": [float(inertia[i, j]) for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]}


class HandModel(_M):
    """Whole ``configs/real/inspire_hand_model.yaml``."""

    config_version: int = 1
    measured: bool
    source: Source
    sim: SimCfg = SimCfg()
    hands: dict[str, HandSide]

    def sim_payload(self) -> dict:
        """What ``scripts/real/sim/inspire_hand_mass.py`` applies: per wrist body, wrist link + hand in ``sim.pose``.

        Example:
            >>> p = load_hand_model().sim_payload()
            >>> p["pose"], sorted(p["bodies"]), round(p["bodies"]["left_wrist_yaw_link"]["mass_kg"], 4)
            ('closed', ['left_wrist_yaw_link', 'right_wrist_yaw_link'], 0.9629)
        """
        return {"pose": self.sim.pose, "measured": self.measured, "urdf": self.source.urdf,
                "bodies": {h.wrist_link: h.wrist_inertial(self.sim.pose) for h in self.hands.values()}}


def load_hand_model(path: str | Path | None = None) -> HandModel:
    """Load and validate the hand model.

    Example:
        >>> hm = load_hand_model()
        >>> hm.source.urdf, sorted(hm.hands), hm.hands["left"].palm_centre_m
        ('g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf', ['left', 'right'], [0.1611, -0.012296, 0.000368])
    """
    return HandModel.model_validate(yaml.safe_load(Path(path or DEFAULT_MODEL).read_text()))


def write_sim_payload(path: str | Path, enabled: bool | None = None, model: HandModel | None = None) -> bool:
    """Write the sim payload JSON when the hands are mounted (``enabled``; None = ``gripper.enabled`` of
    ``configs/real/g1_real.yaml``). Returns whether it wrote; not mounted = no file, so the sim stays as it is.

    Example:
        >>> import tempfile
        >>> out = Path(tempfile.mkdtemp()) / "hand_mass.json"
        >>> write_sim_payload(out, enabled=False), out.exists()
        (False, False)
        >>> write_sim_payload(out, enabled=True), sorted(json.loads(out.read_text()))
        (True, ['bodies', 'measured', 'pose', 'urdf'])
    """
    if enabled is None:
        enabled = load_real_config().gripper.enabled
    if not enabled:
        return False
    Path(path).write_text(json.dumps((model or load_hand_model()).sim_payload(), indent=1))
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspire hand model: write the sim gate's wrist-mass payload")
    ap.add_argument("--sim-payload", required=True, help="JSON to write (only when gripper.enabled)")
    a = ap.parse_args()
    if write_sim_payload(a.sim_payload):
        print(f"hand_model: gripper.enabled -> Inspire hand mass for the sim written to {a.sim_payload}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
