"""Inspire RH56DFTP hands on SONIC's G1 (tracking ``hand_model: inspire``): config, register mapping, URDF graft, frames.

Pure helpers (numpy / xml only): the Isaac side (env-cfg patch, finger PD driver) is :mod:`.inspire_isaac`, the
register-level hand that real-robot code drives unchanged is :mod:`.inspire_sim_hand`.

* **Joints.** Per hand 6 actuated joints in the real hand's register order (pinky, ring, middle, index, thumb_bend,
  thumb_rot -> ``little_1, ring_1, middle_1, index_1, thumb_2, thumb_1``) and 6 mimic joints (``thumb_3``, ``thumb_4``,
  ``*_2``). The graft strips ``<mimic>``; each mimic joint gets the PD target ``multiplier * parent target``.
* **Registers.** ``q = upper - r / 1000 * (upper - lower)``: 1000 = open (lower limit), 0 = closed; ``thumb_rot`` 0 =
  opposed (upper limit).
* **URDF graft** (:func:`graft_inspire`): SONIC's ``main.urdf`` with everything below each ``*_wrist_yaw_link`` (the
  merged Dex3 hand) replaced by Unitree's Inspire subtree; the 29-DoF body is untouched.
* **Frames** (:func:`inspire_frames`): pocket / palm-surface numbers for the pick planners, from
  ``configs/real/inspire_hand_model.yaml``.

Example:
    >>> c = InspireHandConfig.from_yaml()
    >>> actuated_joint_names("right", c)[:2], len(all_joint_names("left", c))
    (['right_little_1_joint', 'right_ring_1_joint'], 12)
    >>> [round(float(v), 4) for v in registers_to_radians([1000, 0, 1000, 1000, 500, 0], c)]
    [0.0, 1.4381, 0.0, 0.0, 0.2932, 1.1641]
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel

from .paths import repo_root, sonic_dir

DEFAULT_YAML = repo_root() / "configs" / "sim" / "inspire_hand.yaml"
SIDES = ("left", "right")
REGISTERS = ("pinky", "ring", "middle", "index", "thumb_bend", "thumb_rot")


class Actuated(BaseModel):
    """One actuated joint: URDF short name and limits (rad)."""

    joint: str
    lower: float
    upper: float


class Mimic(BaseModel):
    """One mimic joint: parent short name and multiplier."""

    parent: str
    multiplier: float


class InspireHandConfig(BaseModel):
    """``configs/sim/inspire_hand.yaml``.

    Example:
        >>> c = InspireHandConfig.from_yaml(); c.actuated["thumb_rot"].joint, c.mimic["thumb_4"].parent, c.stiffness
        ('thumb_1', 'thumb_3', 2.0)
    """

    source_repo: str = "unitreerobotics/unitree_ros"
    source_commit: str = ""
    source_subdir: str = "robots/g1_description"
    source_urdf: str = "g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf"
    sonic_urdf: str = "gear_sonic/data/assets/robot_description/urdf/g1/main.urdf"
    asset_dir: str = "assets/inspire_hand"
    out_dir: str = "assets/inspire_hand/g1_inspire"
    actuated: dict[str, Actuated] = {}
    mimic: dict[str, Mimic] = {}
    stiffness: float = 2.0
    damping: float = 0.1
    armature: float = 0.001
    effort_limit: float = 1.0
    velocity_limit: float = 6.0
    full_stroke_s: float = 0.8
    control_dt_s: float = 0.02
    open_registers: list[int] = [1000, 1000, 1000, 1000, 1000, 0]
    close_registers: list[int] = [0, 0, 0, 0, 200, 0]
    close_s: float = 0.6
    open_s: float = 0.4
    force_register_per_n: float = 101.97
    force_links: dict[str, list[str]] = {}
    palm_link: str = "wrist_yaw_link"
    filter_pairs: list[tuple[str, str]] = []
    frames: dict[str, float] = {}

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_YAML) -> InspireHandConfig:
        """Load the YAML config.

        Example:
            >>> InspireHandConfig.from_yaml().source_commit[:8]
            '7c40519e'
        """
        with open(path) as f:
            return cls(**(yaml.safe_load(f) or {}))

    def fetched_dir(self) -> Path:
        """Directory ``scripts/setup/fetch_inspire_hand.sh`` downloads into.

        Example:
            >>> InspireHandConfig.from_yaml().fetched_dir().relative_to(repo_root()).as_posix()[:21]
            'assets/inspire_hand/7'
        """
        return repo_root() / self.asset_dir / self.source_commit


# ------------------------------------------------------------------------------------------------------ joint map
def actuated_joint_names(side: str, cfg: InspireHandConfig) -> list[str]:
    """Actuated joints of ``side`` in register order.

    Example:
        >>> actuated_joint_names("left", InspireHandConfig.from_yaml())[-1]
        'left_thumb_1_joint'
    """
    return [f"{side}_{cfg.actuated[r].joint}_joint" for r in REGISTERS]


def mimic_joint_names(side: str, cfg: InspireHandConfig) -> list[str]:
    """Mimic joints of ``side`` (``cfg.mimic`` order).

    Example:
        >>> mimic_joint_names("right", InspireHandConfig.from_yaml())[:2]
        ['right_thumb_3_joint', 'right_thumb_4_joint']
    """
    return [f"{side}_{m}_joint" for m in cfg.mimic]


def all_joint_names(side: str, cfg: InspireHandConfig) -> list[str]:
    """Actuated then mimic joints of ``side`` (the order every finger tensor in the sim uses).

    Example:
        >>> len(all_joint_names("right", InspireHandConfig.from_yaml()))
        12
    """
    return actuated_joint_names(side, cfg) + mimic_joint_names(side, cfg)


def finger_link_names(side: str, cfg: InspireHandConfig) -> list[str]:
    """Isaac bodies of the fingers of ``side`` (child links of the 12 finger joints, after fixed-joint merging).

    Example:
        >>> finger_link_names("right", InspireHandConfig.from_yaml())[:3]
        ['right_little_1', 'right_ring_1', 'right_middle_1']
    """
    return [n[: -len("_joint")] for n in all_joint_names(side, cfg)]


def hand_body_names(side: str, cfg: InspireHandConfig) -> list[str]:
    """Every Isaac body of the hand of ``side``: palm (``wrist_yaw_link``, base link merged into it) + finger links.

    Example:
        >>> hand_body_names("left", InspireHandConfig.from_yaml())[:2]
        ['left_wrist_yaw_link', 'left_little_1']
    """
    return [f"{side}_{cfg.palm_link}"] + finger_link_names(side, cfg)


# ------------------------------------------------------------------------------------------------------ registers
def registers_to_radians(regs: Any, cfg: InspireHandConfig) -> np.ndarray:
    """Register angles (6, 0..1000, clipped) -> actuated joint angles (rad, register order).

    Example:
        >>> registers_to_radians([1000] * 5 + [0], InspireHandConfig.from_yaml()).round(4).tolist()
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.1641]
    """
    r = np.clip(np.asarray(regs, float), 0.0, 1000.0)
    lo = np.array([cfg.actuated[n].lower for n in REGISTERS])
    hi = np.array([cfg.actuated[n].upper for n in REGISTERS])
    return hi - r / 1000.0 * (hi - lo)


def radians_to_registers(q: Any, cfg: InspireHandConfig) -> list[int]:
    """Inverse of :func:`registers_to_radians` (rounded, clipped to 0..1000).

    Example:
        >>> radians_to_registers([0.0, 1.4381, 0.0, 0.0, 0.2932, 1.1641], InspireHandConfig.from_yaml())
        [1000, 0, 1000, 1000, 500, 0]
    """
    lo = np.array([cfg.actuated[n].lower for n in REGISTERS])
    hi = np.array([cfg.actuated[n].upper for n in REGISTERS])
    r = (hi - np.asarray(q, float)) / (hi - lo) * 1000.0
    return [int(v) for v in np.clip(np.rint(r), 0, 1000)]


def full_targets(q_act: Any, cfg: InspireHandConfig) -> np.ndarray:
    """Actuated targets (6, register order) -> all 12 joint targets (:func:`all_joint_names` order): each mimic joint
    gets ``multiplier * parent target`` (chains such as thumb_4 <- thumb_3 <- thumb_2 resolved in order).

    Example:
        >>> full_targets([0, 0, 0, 1.0, 0.5, 0], InspireHandConfig.from_yaml()).round(4).tolist()[6:]
        [0.4012, 0.3806, 1.0843, 0.0, 0.0, 0.0]
    """
    val = {cfg.actuated[r].joint: float(v) for r, v in zip(REGISTERS, np.asarray(q_act, float))}
    for m, spec in cfg.mimic.items():
        val[m] = spec.multiplier * val[spec.parent]
    return np.array([val[cfg.actuated[r].joint] for r in REGISTERS] + [val[m] for m in cfg.mimic])


def closure_registers(closure: float, cfg: InspireHandConfig) -> np.ndarray:
    """Registers at ``closure`` (0 = ``open_registers``, 1 = ``close_registers``, linear).

    Example:
        >>> closure_registers(0.5, InspireHandConfig.from_yaml()).tolist()
        [500.0, 500.0, 500.0, 500.0, 600.0, 0.0]
    """
    w = float(np.clip(closure, 0.0, 1.0))
    return (1 - w) * np.asarray(cfg.open_registers, float) + w * np.asarray(cfg.close_registers, float)


def forces_to_registers(force_n: dict[str, float], cfg: InspireHandConfig) -> list[int]:
    """Per-link contact force magnitudes (N, keyed by short link name e.g. ``index_2``) -> 6 force registers.

    Example:
        >>> forces_to_registers({"index_2": 1.0, "index_1": 0.5, "thumb_4": 2.0}, InspireHandConfig.from_yaml())
        [0, 0, 0, 153, 204, 0]
    """
    out = []
    for r in REGISTERS:
        f = sum(float(force_n.get(link, 0.0)) for link in cfg.force_links.get(r, []))
        out.append(int(min(32767, round(f * cfg.force_register_per_n))))
    return out


# ------------------------------------------------------------------------------------------------------ URDF graft
def _subtree(root: ET.Element, link: str) -> tuple[list[ET.Element], list[ET.Element]]:
    """Joints and links strictly below ``link``."""
    by_parent: dict[str, list[ET.Element]] = {}
    for j in root.findall("joint"):
        by_parent.setdefault(j.find("parent").get("link"), []).append(j)
    links = {lk.get("name"): lk for lk in root.findall("link")}
    joints, out_links, todo = [], [], [link]
    while todo:
        for j in by_parent.get(todo.pop(), []):
            c = j.find("child").get("link")
            joints.append(j)
            out_links.append(links[c])
            todo.append(c)
    return joints, out_links


def check_mimics(inspire_root: ET.Element, cfg: InspireHandConfig) -> None:
    """Raise ``ValueError`` if a ``<mimic>`` of the source URDF disagrees with ``cfg.mimic`` (both sides).

    Example:
        >>> r = ET.fromstring('<robot><joint name="right_index_2_joint" type="revolute"><mimic joint="right_index_1_joint" '
        ...                   'multiplier="1.0843"/></joint></robot>')
        >>> check_mimics(r, InspireHandConfig.from_yaml()) is None
        True
    """
    for j in inspire_root.findall("joint"):
        m = j.find("mimic")
        if m is None:
            continue
        side, short = j.get("name").split("_", 1)
        short = short[: -len("_joint")]
        spec = cfg.mimic.get(short)
        parent = m.get("joint").split("_", 1)[1][: -len("_joint")]
        if spec is None or spec.parent != parent or abs(spec.multiplier - float(m.get("multiplier", 1))) > 1e-6:
            raise ValueError(f"URDF mimic {j.get('name')} <- {m.get('joint')} x{m.get('multiplier')} disagrees with "
                             f"configs/sim/inspire_hand.yaml mimic.{short}")


def graft_inspire(sonic_text: str, inspire_text: str, cfg: InspireHandConfig, sonic_mesh_dir: str | None = None,
                  inspire_mesh_dir: str | None = None) -> tuple[str, dict]:
    """SONIC URDF text with each side's hand (everything below ``*_wrist_yaw_link``) replaced by the Inspire subtree.

    ``<mimic>`` is stripped (mimic joints become plain revolute joints, PD-driven); mesh paths are made absolute when the
    directories are given (``package://robot_description/`` for SONIC, ``meshes/`` for Unitree's file). Returns the new
    text and a report ``{removed_links, added_links, added_revolute, wrist_mass_kg}``.

    Example:
        >>> s = ('<robot name="g"><link name="right_wrist_yaw_link"/><link name="right_hand_palm_link"/>'
        ...      '<joint name="right_hand_palm_joint" type="fixed"><parent link="right_wrist_yaw_link"/>'
        ...      '<child link="right_hand_palm_link"/></joint></robot>')
        >>> i = ('<robot><link name="right_wrist_yaw_link"/><link name="right_index_1"/><joint name="right_index_1_joint" '
        ...      'type="revolute"><parent link="right_wrist_yaw_link"/><child link="right_index_1"/></joint></robot>')
        >>> t, rep = graft_inspire(s, i, InspireHandConfig.from_yaml()); rep["removed_links"], rep["added_revolute"]
        (1, 1)
        >>> "right_hand_palm_link" in t, "right_index_1_joint" in t
        (False, True)
    """
    s_root, i_root = ET.fromstring(sonic_text), ET.fromstring(inspire_text)
    check_mimics(i_root, cfg)
    rep = {"removed_links": 0, "added_links": 0, "added_revolute": 0, "wrist_mass_kg": {}}
    for side in SIDES:
        wrist = f"{side}_wrist_yaw_link"
        if s_root.find(f"link[@name='{wrist}']") is None:
            continue
        joints, links = _subtree(s_root, wrist)
        for e in joints + links:
            s_root.remove(e)
        rep["removed_links"] += len(links)
        ij, il = _subtree(i_root, wrist)
        for lk in il:
            s_root.append(lk)
        for j in ij:
            m = j.find("mimic")
            if m is not None:
                j.remove(m)
            s_root.append(j)
        rep["added_links"] += len(il)
        rep["added_revolute"] += sum(j.get("type") == "revolute" for j in ij)
        mass = s_root.find(f"link[@name='{wrist}']/inertial/mass")
        rep["wrist_mass_kg"][side] = None if mass is None else float(mass.get("value"))
    for m in s_root.iter("mesh"):
        f = m.get("filename", "")
        if sonic_mesh_dir and f.startswith("package://robot_description/"):
            m.set("filename", str(Path(sonic_mesh_dir) / f[len("package://robot_description/"):]))
        elif inspire_mesh_dir and f.startswith("meshes/"):
            m.set("filename", str(Path(inspire_mesh_dir) / f[len("meshes/"):]))
    return ET.tostring(s_root, encoding="unicode"), rep


def build_inspire_urdf(cfg: InspireHandConfig | None = None, out_root: Path | None = None) -> Path:
    """Write (once per source pair) the grafted G1 + Inspire URDF and return its path.

    Needs the SONIC checkout and the fetched Unitree files (``scripts/setup/fetch_inspire_hand.sh``); raises
    ``FileNotFoundError`` naming that script otherwise.

    Example (needs SONIC + fetched assets)::

        build_inspire_urdf().name        # 'g1_inspire.urdf' under assets/inspire_hand/g1_inspire/<hash>/
    """
    c = cfg or InspireHandConfig.from_yaml()
    src = sonic_dir() / c.sonic_urdf
    ins = c.fetched_dir() / c.source_urdf
    if not ins.exists():
        raise FileNotFoundError(f"{ins} missing: run scripts/setup/fetch_inspire_hand.sh")
    s_text, i_text = src.read_text(), ins.read_text()
    h = hashlib.sha1((s_text + i_text).encode()).hexdigest()[:10]  # noqa: S324 - content key, not security
    out = (out_root or repo_root() / c.out_dir) / h / "g1_inspire.urdf"
    if not out.exists():
        text, rep = graft_inspire(s_text, i_text, c, str(src.parents[2]), str(ins.parent / "meshes"))
        if rep["added_revolute"] != 2 * len(all_joint_names("right", c)):
            raise ValueError(f"expected {2 * len(all_joint_names('right', c))} Inspire finger joints, got {rep}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
    return out


# ------------------------------------------------------------------------------------------------------ frames
def inspire_frames(cfg: InspireHandConfig | None = None, model: Any = None, side: str = "right") -> dict[str, float]:
    """Pick-planner numbers for the Inspire hand, in the palm frame of ``configs/sim/grasp.yaml`` (``palm_offset_m``
    from the wrist; right hand, y mirrored on the left): ``pocket_x_m`` (object centre along the fingers = palm sensor
    + margin), ``palm_surface_m`` (palm skin along the palm normal), ``reach_closed_m`` / ``reach_open_m`` (finger
    front past the palm point; what must clear the table), ``palm_centre_wrist_x_m``.

    Example:
        >>> f = inspire_frames(); f["pocket_x_m"], f["palm_surface_m"], f["reach_closed_m"], f["reach_open_m"]
        (0.1196, 0.0193, 0.1645, 0.2456)
    """
    from agentic_humanoids.real.hand_model import load_hand_model
    from agentic_humanoids.sim.grasp import GraspConfig

    c = cfg or InspireHandConfig.from_yaml()
    hs = (model or load_hand_model()).hands[side]
    off = np.asarray(GraspConfig.from_yaml().palm_offset_m, float)
    palm = np.asarray(hs.palm_centre_m, float)
    sgn = 1.0 if side == "right" else -1.0
    return {
        "pocket_x_m": round(float(palm[0] - off[0] + c.frames.get("pocket_margin_m", 0.0)), 4),
        "palm_surface_m": round(float(sgn * palm[1] - sgn * off[1] + c.frames.get("palm_surface_margin_m", 0.0)), 4),
        "reach_closed_m": round(float(hs.poses["closed"].reach_x_m - off[0]), 4),
        "reach_open_m": round(float(hs.poses["open"].reach_x_m - off[0]), 4),
        "palm_centre_wrist_x_m": round(float(palm[0]), 4),
    }
