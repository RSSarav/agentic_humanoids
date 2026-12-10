#!/usr/bin/env python3
"""Hand geometry and mass from a robot URDF (Unitree's G1 + Inspire RH56DFTP): what is below ``*_wrist_yaw_link``.

Standard library + numpy; the URDF is only parsed as XML (no meshes are read). For each side it reports, in the
``<side>_wrist_yaw_link`` frame (metres, kg, kg m^2):

* the hand's mass, centre of mass and inertia (every link below the wrist yaw link) for three finger poses;
* fingertip points by forward kinematics (per finger: the outermost frame the URDF defines, for the FTP hand the
  fingertip tactile pad ``*_force_sensor_3`` / thumb ``_4``), how far along x the palm and each finger reach, and the
  box around every frame origin and link centre of mass (the hand's surface lies outside all of these by the finger
  and palm thickness, which is only in the meshes);
* the palm centre (the ``*palm*`` frame), and a side grasp between the thumb tip and the index/middle tips: opening
  and midpoint against the closing fraction, thumb opposed;
* with ``--mjcf``: the hand that a MuJoCo model carries on the same wrist (its wrist body minus the URDF's wrist link),
  so the added mass per wrist can be stated.

Poses (fraction of each joint's range; mimic joints follow their master, chains resolved):
``open`` = every joint at its lower limit, ``closed`` = every joint at its upper limit, ``open_opposed`` = the thumb's
first joint (rotation) at its upper limit, everything else open. The closing fraction is linear in joint angle.

Usage:
  python3 scripts/real/tools/inspire_hand_model.py <robot.urdf> [--mjcf <g1.xml>] [--json]
  python3 scripts/real/tools/inspire_hand_model.py <robot.urdf> --mjcf <g1.xml> --write-config configs/real/inspire_hand_model.yaml
Sample output (first lines):
  right hand (30 links below right_wrist_yaw_link): 0.8783 kg
    MJCF hand on that wrist: 0.17 kg, com [0.095113, -4.1e-05, 0.002154] -> added 0.7083 kg
    open         com [0.137952, 0.001249, 0.005408]  reach x 0.287147 (middle)  box [0.0415, -0.003106, -0.040414] .. [0.287147, 0.044896, 0.116049]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SIDES = ("left", "right")
POSES = ("open", "closed", "open_opposed")
GRASP_STEPS = 21  # closing fractions 0, 0.05, ... 1 in the grasp table


@dataclass
class Link:
    """One URDF link's inertial: mass (kg), centre of mass and inertia about it, both in the link frame."""

    name: str
    mass: float = 0.0
    com: np.ndarray = field(default_factory=lambda: np.zeros(3))
    inertia: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))


@dataclass
class Joint:
    """One URDF joint. ``mimic`` = (master joint, multiplier, offset) or None."""

    name: str
    type: str
    parent: str
    child: str
    xyz: np.ndarray
    rpy: np.ndarray
    axis: np.ndarray
    lower: float = 0.0
    upper: float = 0.0
    mimic: tuple[str, float, float] | None = None


@dataclass
class Urdf:
    """Parsed URDF: links and joints by name, and each link's child joints."""

    links: dict[str, Link]
    joints: dict[str, Joint]
    children: dict[str, list[Joint]]


def _vec(text: str | None, n: int = 3) -> np.ndarray:
    return np.array([float(v) for v in text.split()]) if text else np.zeros(n)


def rpy_matrix(rpy) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw -> rotation matrix (Rz(yaw) Ry(pitch) Rx(roll)).

    Example:
        >>> np.round(rpy_matrix([0, np.pi / 2, 0]) @ [0, 0, 1], 6).tolist()
        [1.0, 0.0, 0.0]
    """
    r, p, y = (float(v) for v in rpy)
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle_matrix(axis, angle: float) -> np.ndarray:
    """Rotation by ``angle`` (rad) about ``axis`` (Rodrigues).

    Example:
        >>> np.round(axis_angle_matrix([0, 0, 1], np.pi / 2) @ [1, 0, 0], 6).tolist()
        [0.0, 1.0, 0.0]
    """
    a = np.asarray(axis, float)
    n = np.linalg.norm(a)
    if n == 0.0:
        return np.eye(3)
    x, y, z = a / n
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def load_urdf(path: str | Path) -> Urdf:
    """Parse a URDF file (XML only).

    Example:
        >>> u = load_urdf("robot.urdf")                                  # doctest: +SKIP
        >>> u.links["right_base_link"].mass, u.joints["right_base_joint"].type   # doctest: +SKIP
        (0.62266, 'fixed')
    """
    root = ET.parse(str(path)).getroot()
    links: dict[str, Link] = {}
    for el in root.findall("link"):
        link = Link(el.get("name"))
        ine = el.find("inertial")
        if ine is not None:
            org, mass, ten = ine.find("origin"), ine.find("mass"), ine.find("inertia")
            link.mass = float(mass.get("value")) if mass is not None else 0.0
            link.com = _vec(org.get("xyz") if org is not None else None)
            if ten is not None:
                t = {k: float(ten.get(k, 0.0)) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")}
                i = np.array([[t["ixx"], t["ixy"], t["ixz"]], [t["ixy"], t["iyy"], t["iyz"]], [t["ixz"], t["iyz"], t["izz"]]])
                r = rpy_matrix(_vec(org.get("rpy") if org is not None else None))
                link.inertia = r @ i @ r.T
        links[link.name] = link
    joints: dict[str, Joint] = {}
    children: dict[str, list[Joint]] = {}
    for el in root.findall("joint"):
        org, axis, lim, mim = el.find("origin"), el.find("axis"), el.find("limit"), el.find("mimic")
        j = Joint(el.get("name"), el.get("type"), el.find("parent").get("link"), el.find("child").get("link"),
                  _vec(org.get("xyz") if org is not None else None), _vec(org.get("rpy") if org is not None else None),
                  _vec(axis.get("xyz")) if axis is not None else np.array([1.0, 0.0, 0.0]))
        if lim is not None:
            j.lower, j.upper = float(lim.get("lower", 0.0)), float(lim.get("upper", 0.0))
        if mim is not None:
            j.mimic = (mim.get("joint"), float(mim.get("multiplier", 1.0)), float(mim.get("offset", 0.0)))
        joints[j.name] = j
        children.setdefault(j.parent, []).append(j)
    return Urdf(links, joints, children)


def subtree_joints(urdf: Urdf, root: str) -> list[Joint]:
    """Every joint below link ``root``, parents before children.

    Example:
        >>> [j.child for j in subtree_joints(u, "right_wrist_yaw_link")][:2]     # doctest: +SKIP
        ['right_base_link', 'right_palm_force_sensor']
    """
    out, todo = [], [root]
    while todo:
        for j in urdf.children.get(todo.pop(0), []):
            out.append(j)
            todo.append(j.child)
    return out


def joint_angles(urdf: Urdf, joints: list[Joint], fraction) -> dict[str, float]:
    """Joint angles (rad) for a closing ``fraction`` of each independent joint's range; a float or ``{joint: fraction}``
    (missing = 0). Mimic joints are ``multiplier * master + offset`` (chains resolved), clipped to their own limits.

    Example:
        >>> q = joint_angles(u, subtree_joints(u, "right_wrist_yaw_link"), 1.0)   # doctest: +SKIP
        >>> round(q["right_index_1_joint"], 4), round(q["right_index_2_joint"], 4)  # doctest: +SKIP
        (1.4381, 1.5593)
    """
    q: dict[str, float] = {}

    def angle(j: Joint, depth: int = 0) -> float:
        if j.name in q:
            return q[j.name]
        if j.type == "fixed":
            v = 0.0
        elif j.mimic is not None:
            if depth > len(urdf.joints):
                raise ValueError(f"mimic loop at joint {j.name}")
            master, mult, off = j.mimic
            v = float(np.clip(mult * angle(urdf.joints[master], depth + 1) + off, j.lower, j.upper))
        else:
            f = fraction.get(j.name, 0.0) if isinstance(fraction, dict) else float(fraction)
            v = j.lower + f * (j.upper - j.lower)
        q[j.name] = v
        return v

    for j in joints:
        angle(j)
    return {j.name: q[j.name] for j in joints}


def forward_kinematics(urdf: Urdf, root: str, q: dict[str, float]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Pose ``(R, p)`` of every link below ``root`` in the ``root`` frame (``root`` itself = identity).

    Example:
        >>> fk = forward_kinematics(u, "right_wrist_yaw_link", {})               # doctest: +SKIP
        >>> np.round(fk["right_base_link"][1], 4).tolist()                         # doctest: +SKIP
        [0.0415, 0.0, 0.0]
    """
    poses = {root: (np.eye(3), np.zeros(3))}
    for j in subtree_joints(urdf, root):
        rp, pp = poses[j.parent]
        r = rp @ rpy_matrix(j.rpy)
        if j.type in ("revolute", "continuous"):
            r = r @ axis_angle_matrix(j.axis, q.get(j.name, 0.0))
        p = pp + rp @ j.xyz
        if j.type == "prismatic":
            p = p + r @ (j.axis * q.get(j.name, 0.0))
        poses[j.child] = (r, p)
    return poses


def composite_inertial(urdf: Urdf, poses: dict, names: list[str]) -> tuple[float, np.ndarray, np.ndarray]:
    """Mass, centre of mass and inertia about it (3x3, axes of the FK root frame) of links ``names`` taken together.

    Example:
        >>> m, c, i = composite_inertial(u, fk, ["right_base_link"])              # doctest: +SKIP
        >>> round(m, 5), np.round(c, 4).tolist()                                  # doctest: +SKIP
        (0.62266, [0.1137, -0.0031, -0.0])
    """
    mass = sum(urdf.links[n].mass for n in names)
    if mass <= 0.0:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    coms = {n: poses[n][1] + poses[n][0] @ urdf.links[n].com for n in names}
    com = sum(urdf.links[n].mass * coms[n] for n in names) / mass
    inertia = np.zeros((3, 3))
    for n in names:
        r, d, m = poses[n][0], coms[n] - com, urdf.links[n].mass
        inertia += r @ urdf.links[n].inertia @ r.T + m * (d @ d * np.eye(3) - np.outer(d, d))
    return mass, com, inertia


def find_fingers(urdf: Urdf, wrist: str) -> tuple[list[str], dict[str, list[Joint]], str | None]:
    """Hand structure below ``wrist``: palm links (reached through fixed joints only), fingers (name -> joints of the
    subtree behind each movable joint on the palm, the first one being that joint), and the palm-centre link (a palm link
    with "palm" in its name), if any. A finger is named after its first link without the side and trailing number.

    Example:
        >>> palm, fingers, centre = find_fingers(u, "right_wrist_yaw_link")       # doctest: +SKIP
        >>> sorted(fingers), centre                                                # doctest: +SKIP
        (['index', 'little', 'middle', 'ring', 'thumb'], 'right_palm_force_sensor')
    """
    palm, fingers, todo = [], {}, [wrist]
    side = wrist.split("_")[0]
    while todo:
        for j in urdf.children.get(todo.pop(0), []):
            if j.type == "fixed":
                palm.append(j.child)
                todo.append(j.child)
            else:
                name = j.child[len(side) + 1:] if j.child.startswith(side + "_") else j.child
                name = name.rstrip("0123456789").rstrip("_")
                fingers[name] = [j] + subtree_joints(urdf, j.child)
    centre = next((n for n in palm if "palm" in n), None)
    return palm, fingers, centre


def fingertip_link(urdf: Urdf, joints: list[Joint]) -> str:
    """The finger's tip: its leaf link farthest (straight line, all joints at 0) from the finger's first joint.

    Example:
        >>> fingertip_link(u, fingers["index"])                                    # doctest: +SKIP
        'right_index_force_sensor_3'
    """
    base = joints[0].parent
    fk = forward_kinematics(urdf, base, {})
    origin = fk[base][0] @ joints[0].xyz
    leaves = [j.child for j in joints if not urdf.children.get(j.child)]
    return max(leaves, key=lambda n: float(np.linalg.norm(fk[n][1] - origin)))


def hand_model(urdf: Urdf, side: str) -> dict:
    """Everything this tool derives for one hand, in the ``<side>_wrist_yaw_link`` frame (see the module docstring).

    Example:
        >>> h = hand_model(u, "right")                                             # doctest: +SKIP
        >>> round(h["mass_kg"], 3), h["poses"]["open"]["reach_part"]               # doctest: +SKIP
        (0.878, 'middle')
    """
    wrist = f"{side}_wrist_yaw_link"
    if wrist not in urdf.links:
        raise KeyError(f"{wrist} is not a link of this URDF")
    joints = subtree_joints(urdf, wrist)
    names = [j.child for j in joints]
    palm, fingers, centre = find_fingers(urdf, wrist)
    tips = {f: fingertip_link(urdf, js) for f, js in fingers.items()}
    thumb_rot = fingers["thumb"][0].name if "thumb" in fingers else None
    fractions = {"open": 0.0, "closed": 1.0, "open_opposed": {thumb_rot: 1.0} if thumb_rot else 0.0}
    out = {"wrist_link": wrist, "links": len(names), "mass_kg": sum(urdf.links[n].mass for n in names),
           "mount": {"link": joints[0].child, "xyz_m": joints[0].xyz, "rpy_rad": joints[0].rpy},
           "wrist_link_inertial": {"mass_kg": urdf.links[wrist].mass, "com_m": urdf.links[wrist].com,
                                   "inertia_kgm2": urdf.links[wrist].inertia},
           "fingertip_links": tips, "palm_centre_link": centre, "poses": {}}
    for pose in POSES:
        q = joint_angles(urdf, joints, fractions[pose])
        fk = forward_kinematics(urdf, wrist, q)
        mass, com, inertia = composite_inertial(urdf, fk, names)
        pts = {n: np.array([fk[n][1], fk[n][1] + fk[n][0] @ urdf.links[n].com]) for n in names}
        every = np.concatenate(list(pts.values()))
        parts = {"palm": palm, **{f: [j.child for j in js] for f, js in fingers.items()}}
        front = {part: float(max(pts[n][:, 0].max() for n in ns)) for part, ns in parts.items()}
        out["poses"][pose] = {"com_m": com, "inertia_kgm2": inertia, "front_x_m": front,
                              "reach_part": max(front, key=front.get), "reach_x_m": max(front.values()),
                              "box_min_m": every.min(axis=0), "box_max_m": every.max(axis=0),
                              "fingertips_m": {f: fk[n][1] for f, n in tips.items()}}
        if pose == "open" and centre:
            out["palm_centre_m"] = fk[centre][1]
    if "thumb" in tips and {"index", "middle"} <= set(tips):
        rows = []
        for s in np.linspace(0.0, 1.0, GRASP_STEPS):
            frac = {j.name: float(s) for j in joints}
            frac[thumb_rot] = 1.0
            fk = forward_kinematics(urdf, wrist, joint_angles(urdf, joints, frac))
            thumb = fk[tips["thumb"]][1]
            pad = 0.5 * (fk[tips["index"]][1] + fk[tips["middle"]][1])
            rows.append({"closing": float(s), "width_m": float(np.linalg.norm(thumb - pad)), "centre_m": 0.5 * (thumb + pad)})
        out["grasp"] = {"max_width_m": rows[0]["width_m"], "centre_open_m": rows[0]["centre_m"],
                        "min_width_m": min(r["width_m"] for r in rows),
                        "closing_at_min_width": min(rows, key=lambda r: r["width_m"])["closing"], "table": rows}
    return out


def mjcf_wrist_body(mjcf_path: str | Path, side: str) -> dict:
    """Inertial of body ``<side>_wrist_yaw_link`` in a MuJoCo XML (mass, centre of mass, full inertia about it, in the
    body frame) and the position of its ``<side>_rubber_hand`` mesh geom, if it has one. XML only, nothing is compiled.

    Example:
        >>> b = mjcf_wrist_body("g1_29dof_rev_1_0.xml", "right")                   # doctest: +SKIP
        >>> b["mass_kg"], b["rubber_hand_geom_pos_m"].tolist()                      # doctest: +SKIP
        (0.254576, [0.0415, -0.003, 0.0])
    """
    name = f"{side}_wrist_yaw_link"
    body = next((b for b in ET.parse(str(mjcf_path)).getroot().iter("body") if b.get("name") == name), None)
    if body is None:
        raise KeyError(f"no body {name} in {mjcf_path}")
    ine = body.find("inertial")
    w, x, y, z = _vec(ine.get("quat", "1 0 0 0"), 4)
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    geom = next((g for g in body.findall("geom") if g.get("mesh") == f"{side}_rubber_hand"), None)
    return {"mass_kg": float(ine.get("mass")), "com_m": _vec(ine.get("pos")),
            "inertia_kgm2": r @ np.diag(_vec(ine.get("diaginertia"))) @ r.T,
            "child_bodies": len(body.findall("body")),
            "rubber_hand_geom_pos_m": _vec(geom.get("pos")) if geom is not None else None}


def subtract_inertial(whole: dict, part: dict) -> dict:
    """``whole`` minus ``part`` (each ``mass_kg``, ``com_m``, ``inertia_kgm2`` about its own centre of mass, same frame).

    Example:
        >>> a = {"mass_kg": 3.0, "com_m": np.array([1.0, 0, 0]), "inertia_kgm2": 6.0 * np.diag([0.0, 1, 1])}
        >>> b = {"mass_kg": 1.0, "com_m": np.array([3.0, 0, 0]), "inertia_kgm2": np.zeros((3, 3))}
        >>> r = subtract_inertial(a, b)
        >>> r["mass_kg"], r["com_m"].tolist(), np.diag(r["inertia_kgm2"]).tolist()
        (2.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    """
    def about_origin(b: dict) -> np.ndarray:
        c = np.asarray(b["com_m"], float)
        return np.asarray(b["inertia_kgm2"], float) + b["mass_kg"] * (c @ c * np.eye(3) - np.outer(c, c))

    mass = whole["mass_kg"] - part["mass_kg"]
    com = (whole["mass_kg"] * np.asarray(whole["com_m"]) - part["mass_kg"] * np.asarray(part["com_m"])) / mass
    inertia = about_origin(whole) - about_origin(part) - mass * (com @ com * np.eye(3) - np.outer(com, com))
    return {"mass_kg": mass, "com_m": com, "inertia_kgm2": inertia}


def build(urdf_path: str | Path, mjcf_path: str | Path | None = None) -> dict:
    """The full result for both sides (plain Python types, rounded), ready for JSON or the YAML config.

    Example:
        >>> d = build("robot.urdf", "g1_29dof_rev_1_0.xml")                        # doctest: +SKIP
        >>> d["hands"]["right"]["added_mass_vs_mjcf_hand_kg"]                       # doctest: +SKIP
        0.7083
    """
    urdf = load_urdf(urdf_path)
    out = {"source": {"urdf": Path(urdf_path).name, "sha256": hashlib.sha256(Path(urdf_path).read_bytes()).hexdigest()},
           "hands": {}}
    if mjcf_path:
        out["source"]["mjcf"] = Path(mjcf_path).name
    for side in SIDES:
        h = hand_model(urdf, side)
        if mjcf_path:
            body = mjcf_wrist_body(mjcf_path, side)
            if body["child_bodies"]:
                raise ValueError(f"{side}_wrist_yaw_link has child bodies in {mjcf_path}: its hand is not one lumped body")
            h["mjcf_hand"] = subtract_inertial(body, h["wrist_link_inertial"])
            h["mjcf_hand"]["geom_pos_m"] = body["rubber_hand_geom_pos_m"]
            h["mjcf_wrist_body"] = {k: body[k] for k in ("mass_kg", "com_m")}
            h["added_mass_vs_mjcf_hand_kg"] = h["mass_kg"] - h["mjcf_hand"]["mass_kg"]
        out["hands"][side] = h
    return _plain(out)


def _plain(v, digits: int = 6):
    """numpy -> rounded plain Python (3x3 inertia -> [ixx, iyy, izz, ixy, ixz, iyz], 4 significant digits)."""
    if isinstance(v, dict):
        return {k: _plain(x, digits) for k, x in v.items()}
    if isinstance(v, np.ndarray) and v.shape == (3, 3):
        return [float(f"{x:.4g}") for x in (v[0, 0], v[1, 1], v[2, 2], v[0, 1], v[0, 2], v[1, 2])]
    if isinstance(v, (np.ndarray, list, tuple)):
        return [_plain(x, digits) for x in v]
    if isinstance(v, (float, np.floating)):
        return round(float(v), digits)
    return v


def to_yaml(d: dict) -> str:
    """``configs/real/inspire_hand_model.yaml`` text for a :func:`build` result.

    Example:
        >>> to_yaml(build("robot.urdf")).splitlines()[0]                           # doctest: +SKIP
        '# Inspire RH56DFTP hand on the G1 wrist, from Unitree's robot model. NOT MEASURED ON OUR HANDS.'
    """
    src = d["source"]
    out = ["# Inspire RH56DFTP hand on the G1 wrist, from Unitree's robot model. NOT MEASURED ON OUR HANDS.",
           "# Generated by scripts/real/tools/inspire_hand_model.py (do not edit by hand; rerun the tool), read by",
           "# src/agentic_humanoids/real/hand_model.py. Source: github.com/unitreerobotics/unitree_ros,",
           f"# robots/g1_description/{src['urdf']}. Lengths in metres, masses in kg, inertias in kg m^2",
           "# ([ixx, iyy, izz, ixy, ixz, iyz] about the centre of mass). Every vector is in that side's *_wrist_yaw_link",
           "# frame (origin on the wrist yaw joint, x along the hand towards the fingertips; the rubber hand's origin is",
           "# 0.0415 m along x). Fingertips = the fingertip tactile-pad frames, the outermost frames the URDF has; box =",
           "# around every frame origin and link centre of mass. The hand's surface is outside both by the finger and",
           "# palm thickness, which the URDF does not give (meshes only): add a margin where clearance matters.",
           "# Poses: open = all joints at their lower limit; closed = all at their upper limit; open_opposed = thumb",
           "# rotation at its upper limit, the rest open. grasp: thumb tip to the midpoint of the index and middle",
           "# tips, thumb opposed, closing = fraction of the joint ranges (linear in joint angle; not the 0-1000 register).",
           "config_version: 1", "measured: false", "source:",
           f"  urdf: {src['urdf']}", f"  urdf_sha256: {src['sha256']}"]
    if "mjcf" in src:
        out.append(f"  mjcf: {src['mjcf']}   # the model the rubber hand was read from (wrist body minus the URDF's wrist link)")
    out += ["sim:", "  pose: closed   # finger pose whose centre of mass and inertia the sim gate puts on the wrist", "hands:"]
    for side, h in d["hands"].items():
        out += [f"  {side}:", f"    wrist_link: {h['wrist_link']}", f"    links: {h['links']}",
                f"    mass_kg: {h['mass_kg']}",
                f"    mount: {{link: {h['mount']['link']}, xyz_m: {h['mount']['xyz_m']}, rpy_rad: {h['mount']['rpy_rad']}}}",
                f"    wrist_link_inertial: {_flow(h['wrist_link_inertial'])}   # the bare wrist yaw link in the URDF"]
        if "mjcf_hand" in h:
            out += [f"    rubber_hand: {_flow(h['mjcf_hand'])}",
                    f"    added_mass_vs_rubber_kg: {h['added_mass_vs_mjcf_hand_kg']}"]
        out += [f"    palm_centre_m: {h.get('palm_centre_m')}   # {h['palm_centre_link']}",
                f"    fingertip_links: {_flow(h['fingertip_links'])}", "    poses:"]
        for pose, p in h["poses"].items():
            out += [f"      {pose}:", f"        com_m: {p['com_m']}", f"        inertia_kgm2: {p['inertia_kgm2']}",
                    f"        reach_x_m: {p['reach_x_m']}", f"        reach_part: {p['reach_part']}",
                    f"        front_x_m: {_flow(p['front_x_m'])}",
                    f"        box_min_m: {p['box_min_m']}", f"        box_max_m: {p['box_max_m']}",
                    f"        fingertips_m: {_flow(p['fingertips_m'])}"]
        if "grasp" in h:
            g = h["grasp"]
            out += ["    grasp:", f"      max_width_m: {g['max_width_m']}", f"      centre_open_m: {g['centre_open_m']}",
                    f"      min_width_m: {g['min_width_m']}", f"      closing_at_min_width: {g['closing_at_min_width']}",
                    "      table:   # [closing, width_m, centre x, y, z]"]
            out += [f"        - {[r['closing'], r['width_m'], *r['centre_m']]}" for r in g["table"]]
    return "\n".join(out).replace("None", "null") + "\n"


def _flow(d: dict) -> str:
    return "{" + ", ".join(f"{k}: {v}" for k, v in d.items()) + "}"


def summary(d: dict) -> str:
    """Short human-readable report of a :func:`build` result.

    Example:
        >>> print(summary(build("robot.urdf")).splitlines()[0])                    # doctest: +SKIP
        right hand (30 links below right_wrist_yaw_link): 0.8783 kg
    """
    out = []
    for side in reversed(SIDES):
        h = d["hands"][side]
        out.append(f"{side} hand ({h['links']} links below {h['wrist_link']}): {h['mass_kg']} kg")
        if "mjcf_hand" in h:
            out.append(f"  MJCF hand on that wrist: {h['mjcf_hand']['mass_kg']} kg, com {h['mjcf_hand']['com_m']} "
                       f"-> added {h['added_mass_vs_mjcf_hand_kg']} kg")
        for pose, p in h["poses"].items():
            out.append(f"  {pose:<12} com {p['com_m']}  reach x {p['reach_x_m']} ({p['reach_part']})  "
                       f"box {p['box_min_m']} .. {p['box_max_m']}")
        out.append(f"  palm centre {h.get('palm_centre_m')} ({h['palm_centre_link']})")
        if "grasp" in h:
            g = h["grasp"]
            out.append(f"  grasp: max width {g['max_width_m']} at centre {g['centre_open_m']}; "
                       f"min width {g['min_width_m']} at closing {g['closing_at_min_width']}")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("urdf", help="robot URDF with the hands below *_wrist_yaw_link")
    ap.add_argument("--mjcf", default=None, help="MuJoCo XML of the same robot with the hand lumped into the wrist body")
    ap.add_argument("--json", action="store_true", help="print everything as JSON")
    ap.add_argument("--write-config", default=None, help="write the YAML config here")
    a = ap.parse_args()
    d = build(a.urdf, a.mjcf)
    print(json.dumps(d, indent=1) if a.json else summary(d))
    if a.write_config:
        Path(a.write_config).write_text(to_yaml(d))
        print(f"wrote {a.write_config}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
