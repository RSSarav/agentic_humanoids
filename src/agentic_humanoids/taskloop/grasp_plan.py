"""Grasp planner: from the PERCEIVED box (centre, extents, yaw) and the MEASURED Inspire hand opening, decide whether
and how one hand can hold it - never assume a grasp works.

Inputs:

* :class:`BoxTarget` - the loop's located object in ``robot_base`` (centre, full extents along the box's own axes,
  yaw about z, the support height under it); :func:`box_target_from_obs` builds it from a :class:`TargetObs`.
* :class:`HandModel` (:func:`hand_model`) - ``configs/sim/inspire_grasp_geometry.yaml``, measured on the sim robot's
  hand meshes by :mod:`agentic_humanoids.sim.grasp_rig` (thumb-to-finger gap along the closing axis per closure, pinch centre,
  hand extents along each wrist axis; right hand, the left is its y-mirror).
* :class:`GraspPlanConfig` - ``configs/taskloop_grasp.yaml``.

For every approach (``top``: fingers down; ``side``: fingers horizontal toward the box, index side down) and every
pair of box faces the planner computes (all in metres, measured geometry, no guesses):

1. **closing axis** = a box face normal (palm yaw aligned to the faces); ``aperture_needed_m`` = the box extent along
   it; the hand's ``aperture_max_m`` = thumb <-> index / middle opening at the open registers;
2. **contact closure** (the measured gap = box width), **pre-shape** (the closure <= contact whose open hand clears
   the box best while it comes in along the hand's x axis; >= ``approach_margin_m`` or refused) and **close target**
   (contact + ``squeeze_closure``: the finger PD presses with a force set by the overshoot, measured in the rig);
3. **support clearance**: lowest hand point over every closure between pre-shape and close target, with the pinch
   centre at the grasp point, must stay ``support_clearance_m`` above the floor / table under the box;
4. **pad overlap**: the pads must cover >= ``min_pad_overlap_m`` of the box faces (top grasp: from the box top down to
   the pinch; side grasp: the box height);
5. **contacts**: thumb + every finger whose pad lies within the box along the spread axis -> ``expected_contacts``
   (>= ``min_contacts``);
6. **force**: holding ``mass_kg`` by friction on two opposed faces needs a squeeze ``N >= m g x safety / (2 mu)``
   (``friction_assumed``, ``safety_factor``) <= the grip the hand really applies: the squeeze force MEASURED in the
   grasp rig at ``squeeze_closure`` (``squeeze_force_n``: min over a 3 s hold of min(thumb, sum of the fingers), the
   lowest over the frictions and contact solvers measured), capped by the most
   the hand's ``force_set`` register allows (``force_max_registers`` / ``force_register_per_n``). The plan's
   ``force_set_registers`` = the needed squeeze in registers, at least the driver's ``force_limit_registers``: the
   hand stops pressing there (the real RH56's force stop; the sim hand does the same).

How the hand closes (the loop's path, ``real.gripper.InspireHand`` over Modbus): the jaw closes from the pre-shape
and the driver's contact stop holds each finger where its force first reaches ``contact_force`` (C3); that alone
leaves the fingers at ~1-3 N (measured in the rig), so the plan carries ``squeeze_registers`` and :func:`squeeze_targets` turns the
MEASURED contact angles into the squeeze command (contact angle - squeeze, C4) - anchored on where the fingers really
met the box, not on the perceived width.

The first approach in ``approach_order`` that passes every check is the plan; otherwise ``feasible=False`` with every
reason. The plan carries the wrist pose that puts the measured pinch centre on the grasp point (``wrist_pos_rb``,
``wrist_rot_rb``), the register targets, and its numbers (``checks``).

Example:
    >>> hm, cfg = hand_model(), GraspPlanConfig.from_yaml()
    >>> p = plan_grasp(BoxTarget(center_rb=(0.45, 0.10, 0.0275), extents_m=(0.055, 0.055, 0.055), yaw_rad=0.2), hm, cfg)
    >>> p.feasible, p.approach, p.hand, p.grasp_type, round(p.aperture_needed_m, 3), p.expected_contacts
    (True, 'side', 'left', 'pinch', 0.055, ['thumb', 'index', 'middle'])
    >>> big = plan_grasp(BoxTarget(center_rb=(0.45, 0.0, 0.1), extents_m=(0.2, 0.2, 0.2)), hm, cfg)
    >>> big.feasible, big.reason.split(" | ")[0]
    (False, 'top: box face 0.200 m larger than the measured hand table (0.10 m)')
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, Field

from .vocab import GraspType, Hand

__all__ = ["BoxTarget", "HandModel", "GraspPlanConfig", "GraspPlan", "hand_model", "plan_grasp", "plan_grasp_forced",
           "squeeze_targets", "box_target_from_obs", "GRASP_YAML", "GEOMETRY_YAML"]  # fmt: skip

_ROOT = Path(__file__).resolve().parents[3]
GRASP_YAML = _ROOT / "configs" / "taskloop_grasp.yaml"
GEOMETRY_YAML = _ROOT / "configs" / "sim" / "inspire_grasp_geometry.yaml"
G = 9.81
Approach = Literal["top", "side"]
Vec3 = tuple[float, float, float]


class BoxTarget(BaseModel):
    """A perceived box in ``robot_base``: centre, full extents along its own (x, y, z) axes, yaw about z, and the
    height of the surface it rests on (floor 0; a table top).

    Example:
        >>> BoxTarget(center_rb=(0.5, 0, 0.03), extents_m=(0.06, 0.05, 0.06)).top_z_m
        0.06
    """

    center_rb: Vec3
    extents_m: Vec3
    yaw_rad: float = 0.0
    support_z_m: float | None = None  # None: centre z - half height (it rests on what is under it)
    mass_kg: float | None = None      # None: GraspPlanConfig.assumed_mass_kg (perception cannot weigh)

    @property
    def top_z_m(self) -> float:
        """Height of the box top (example: class docstring)."""
        return round(self.center_rb[2] + self.extents_m[2] / 2, 6)

    @property
    def support(self) -> float:
        """Height of the surface under the box (example: ``BoxTarget(...).support``)."""
        return self.center_rb[2] - self.extents_m[2] / 2 if self.support_z_m is None else self.support_z_m


def box_target_from_obs(obs: Any, yaw_rad: float = 0.0, support_z_m: float | None = None) -> BoxTarget:
    """A :class:`BoxTarget` from a :class:`~agentic_humanoids.taskloop.interfaces.TargetObs` (``point_rb`` = centre of
    the measured points, ``extents_m``; yaw from ``evidence["yaw_rad"]`` when perception gives it).

    Example:
        >>> from agentic_humanoids.taskloop.interfaces import TargetObs
        >>> o = TargetObs(phrase="box", point_rb=(0.5, 0.1, 0.03), extents_m=(0.05, 0.06, 0.055), confidence=0.9, frame_id="f", stamp=0)
        >>> box_target_from_obs(o).extents_m
        (0.05, 0.06, 0.055)
    """
    if obs.extents_m is None:
        raise ValueError("the located object has no extents: re-perceive (depth + segmentation) before planning a grasp")
    yaw = float(obs.evidence.get("yaw_rad", yaw_rad)) if isinstance(obs.evidence, dict) else yaw_rad
    return BoxTarget(center_rb=tuple(obs.point_rb), extents_m=tuple(obs.extents_m), yaw_rad=yaw, support_z_m=support_z_m)


class GraspPlanConfig(BaseModel):
    """``configs/taskloop_grasp.yaml`` (example: module docstring)."""

    approach_order: list[Approach] = ["top", "side"]
    squeeze_closure: float = Field(default=0.18, gt=0.0, le=1.0)
    approach_margin_m: float = Field(default=0.002, ge=0.0)
    min_width_m: float = Field(default=0.045, ge=0.0)
    support_clearance_m: float = Field(default=0.008, ge=0.0)
    min_pad_overlap_m: float = Field(default=0.02, gt=0.0)
    min_contacts: int = Field(default=2, ge=2)
    pad_margin_m: float = Field(default=0.004, ge=0.0)
    friction_assumed: float = Field(default=0.5, gt=0.0)
    safety_factor: float = Field(default=2.0, ge=1.0)
    squeeze_force_n: dict[float, float] = {0.06: 0.0, 0.12: 4.99, 0.18: 8.45, 0.24: 9.54, 0.3: 12.98}  # closure -> grip (N), rig
    force_limit_registers: int = Field(default=500, ge=1, le=1000)
    force_max_registers: int = Field(default=1000, ge=1, le=1000)
    force_register_per_n: float = Field(default=101.97, gt=0.0)
    assumed_mass_kg: float = Field(default=0.3, gt=0.0)
    standoff_m: dict[str, float] = {"top": 0.08, "side": 0.08}
    max_approach_yaw_deg: float = Field(default=60.0, gt=0.0)
    hand_by_side_y_m: float = 0.0
    grasp_types: dict[str, GraspType] = {"top": "pinch", "side": "pinch"}

    @classmethod
    def from_yaml(cls, path: str | Path = GRASP_YAML) -> GraspPlanConfig:
        """Load the YAML (``config_version`` ignored)."""
        raw = yaml.safe_load(Path(path).read_text()) or {}
        return cls(**{k: v for k, v in raw.items() if k != "config_version"})

    def grip_n(self, force_set: int | None = None) -> float:
        """Grip the hand applies at ``squeeze_closure``: the measured squeeze force (linear between measured
        closures, clamped at the ends), capped by ``force_set`` (default ``force_max_registers``).

        Example:
            >>> GraspPlanConfig(squeeze_force_n={0.1: 3.0, 0.2: 5.0}, squeeze_closure=0.15).grip_n()
            4.0
            >>> GraspPlanConfig(squeeze_force_n={0.1: 3.0, 0.2: 9.0}, squeeze_closure=0.2).grip_n(500)   # force_set 500
            4.903
        """
        ks = sorted(self.squeeze_force_n)
        f = float(np.interp(self.squeeze_closure, ks, [self.squeeze_force_n[k] for k in ks]))
        fs = self.force_max_registers if force_set is None else force_set
        return round(min(f, fs / self.force_register_per_n), 3)

    def force_set_for(self, need_n: float) -> int:
        """``force_set`` register for a needed squeeze: ``ceil(need_n x force_register_per_n)``, at least the
        driver's ``force_limit_registers``, at most ``force_max_registers``.

        Example:
            >>> c = GraspPlanConfig(); c.force_set_for(2.94), c.force_set_for(5.89), c.force_set_for(20.0)
            (500, 601, 1000)
        """
        need = int(math.ceil(need_n * self.force_register_per_n))
        return int(min(self.force_max_registers, max(self.force_limit_registers, need)))


class HandModel(BaseModel):
    """Measured opening of the Inspire hand (``configs/sim/inspire_grasp_geometry.yaml``, right-hand wrist frame).

    ``gap_m[s][i]``: at closure ``closure[i]``, the gap along the closing axis between the thumb and the rest of the
    hand inside an s x s footprint (the box's extents across the closing axis) around ``footprint_centre_m``; -1 = the
    thumb is not inside that footprint (it passes beside the box).

    Example:
        >>> hm = hand_model(); fp = hm.footprint(0.055); fp, round(hm.aperture_max_m(fp), 3)
        (0.06, 0.084)
        >>> round(hm.closure_for(0.055, fp), 3), hm.fingers_at(hm.closure_for(0.055, fp), fp)
        (0.271, ['index', 'middle'])
    """

    closure: list[float]
    footprints_m: list[float]
    footprint_centre_m: list[float]
    gap_m: dict[float, list[float]]
    pinch_fp_m: dict[float, list[list[float]]]
    fingers_fp: dict[float, list[list[str]]]
    sweep_planes_m: dict[float, list[list[float]]]
    extent_min_m: list[list[float]]
    extent_max_m: list[list[float]]
    registers_open: list[int]
    registers_close: list[int]

    def footprint(self, size_m: float) -> float | None:
        """Smallest tabulated footprint >= ``size_m`` (None: larger than the table: no measured grasp)."""
        fit = [s for s in self.footprints_m if s >= size_m - 1e-9]
        return min(fit) if fit else None

    def gaps(self, fp: float) -> np.ndarray:
        """Gap per closure for footprint ``fp`` (inf where the thumb is outside the footprint)."""
        g = np.asarray(self.gap_m[fp], float)
        return np.where(g <= -0.999, np.inf, g)  # -1 = thumb outside the footprint (a negative gap = crossed)

    def aperture_max_m(self, fp: float) -> float:
        """Widest box (along the closing axis) the thumb still reaches around, for footprint ``fp``."""
        g = np.asarray(self.gap_m[fp], float)
        return float(g[g > -0.999].max()) if (g > -0.999).any() else 0.0

    def closure_for(self, width_m: float, fp: float) -> float:
        """First closure at which the gap is down to ``width_m`` (linear between samples; the last closure if never).

        Example: see the class docstring.
        """
        c, g = np.asarray(self.closure), self.gaps(fp)
        for i in range(len(c)):
            if g[i] <= width_m:
                if i == 0 or not np.isfinite(g[i - 1]):
                    return float(c[i])
                f = (g[i - 1] - width_m) / max(1e-9, g[i - 1] - g[i])
                return float(c[i - 1] + f * (c[i] - c[i - 1]))
        return float(c[-1])

    def preshape_for(self, width_m: float, fp: float) -> float:
        """Last closure (from open) whose gap is still >= ``width_m`` (0 when even open is narrower)."""
        c, g = np.asarray(self.closure), self.gaps(fp)
        ok = [i for i in range(len(c)) if g[i] >= width_m and all(g[j] >= width_m for j in range(i + 1))]
        return float(c[max(ok)]) if ok else 0.0

    def approach_margin(self, closure: float, fp: float, band: tuple[float, float]) -> float:
        """Smallest clearance (m) between the box's y-band (wrist frame, right hand) and everything of the hand it passes
        on the way in along wrist x, with the fingers at ``closure`` (negative = the hand would hit the box)."""
        i = int(np.argmin(np.abs(np.asarray(self.closure) - closure)))
        y_f, y_t = self.sweep_planes_m[fp][i]
        return float(min(band[0] - y_f, y_t - band[1]))

    def _row(self, key: str, closure: float, fp: float | None = None) -> np.ndarray:
        c = np.asarray(self.closure)
        tab = np.asarray(getattr(self, key)[fp] if fp is not None else getattr(self, key), float)
        return np.array([np.interp(closure, c, tab[:, k]) for k in range(tab.shape[1])])

    def pinch_at(self, closure: float, fp: float) -> np.ndarray:
        """Where the box centre sits in the wrist frame at ``closure`` (midway between the two contact planes)."""
        return self._row("pinch_fp_m", closure, fp)

    def extents_at(self, closure: float) -> tuple[np.ndarray, np.ndarray]:
        """Hand mesh extents (min, max) along wrist x, y, z."""
        return self._row("extent_min_m", closure), self._row("extent_max_m", closure)

    def fingers_at(self, closure: float, fp: float) -> list[str]:
        """Fingers touching the box face at ``closure`` (nearest tabulated closure)."""
        i = int(np.argmin(np.abs(np.asarray(self.closure) - closure)))
        return list(self.fingers_fp[fp][i])

    def registers(self, closure: float) -> list[int]:
        """Registers at ``closure`` (linear between the open and close registers, as the sim's ``closure_registers``)."""
        o, k = np.asarray(self.registers_open, float), np.asarray(self.registers_close, float)
        return [int(round(v)) for v in (1 - closure) * o + closure * k]


def hand_model(path: str | Path = GEOMETRY_YAML) -> HandModel:
    """Load the measured hand geometry (example: :class:`HandModel`)."""
    raw = yaml.safe_load(Path(path).read_text())
    return HandModel(**{k: raw[k] for k in HandModel.model_fields})


class GraspPlan(BaseModel):
    """Interface (1) of the box pick: what the reach / hand steps execute, and why (``checks``, ``reason``).

    ``grasp_point_rb`` = where the measured pinch centre goes (box centre on the closing axis); ``palm_yaw_rad`` = yaw
    of the wrist y axis (closing axis, palm normal); ``wrist_pos_rb`` / ``wrist_rot_rb`` / ``wrist_quat_wxyz`` = the
    ``*_wrist_yaw_link`` pose that puts it there; ``standoff_m`` = pre-grasp distance back along the approach;
    ``close_targets`` = register targets per finger name (``preshape_registers`` before, ``close_registers`` to close).
    The loop's close: the driver's contact stop, then write ``force_set_registers`` to FORCE_SET and
    :func:`squeeze_targets` (contact angles - ``squeeze_registers``) to ANGLE_SET; ``grip_force_n`` = the squeeze that
    gives (measured in the grasp rig, capped by the force set).

    Example: see the module docstring.
    """

    feasible: bool
    reason: str
    hand: Hand = "right"
    grasp_type: GraspType = "pinch"
    approach: Approach = "top"
    grasp_point_rb: Vec3 = (0.0, 0.0, 0.0)
    palm_yaw_rad: float = 0.0
    approach_yaw_rad: float = 0.0
    box_yaw_rad: float = 0.0
    standoff_m: float = 0.0
    aperture_needed_m: float = 0.0
    aperture_max_m: float = 0.0
    close_targets: dict[str, int] = Field(default_factory=dict)
    preshape_registers: list[int] = Field(default_factory=list)
    contact_registers: list[int] = Field(default_factory=list)
    close_registers: list[int] = Field(default_factory=list)
    squeeze_registers: list[int] = Field(default_factory=list)
    grip_force_n: float = 0.0
    force_set_registers: list[int] = Field(default_factory=list)
    expected_contacts: list[str] = Field(default_factory=list)
    wrist_pos_rb: Vec3 = (0.0, 0.0, 0.0)
    wrist_rot_rb: list[list[float]] = Field(default_factory=lambda: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    wrist_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    checks: dict[str, Any] = Field(default_factory=dict)


REGISTER_NAMES = ("pinky", "ring", "middle", "index", "thumb_bend", "thumb_rot")


def _rot(approach: str, palm_yaw: float, approach_yaw: float) -> np.ndarray:
    """Wrist rotation (columns x, y, z) - same convention as ``sim.grasp_rig.wrist_rotation``."""
    y = np.array([math.cos(palm_yaw), math.sin(palm_yaw), 0.0])
    if approach == "top":
        x = np.array([0.0, 0.0, -1.0])
    else:
        x = np.array([math.cos(approach_yaw), math.sin(approach_yaw), 0.0])
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=1) + 0.0


def _quat_wxyz(r: np.ndarray) -> tuple[float, float, float, float]:
    w = math.sqrt(max(0.0, 1.0 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    if w > 1e-6:
        q = (w, (r[2, 1] - r[1, 2]) / (4 * w), (r[0, 2] - r[2, 0]) / (4 * w), (r[1, 0] - r[0, 1]) / (4 * w))
    else:  # 180 deg: largest diagonal
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(max(0.0, 1.0 + r[i, i] - r[j, j] - r[k, k])) * 2
        v = [0.0, 0.0, 0.0]
        v[i] = s / 4
        v[j] = (r[j, i] + r[i, j]) / s
        v[k] = (r[k, i] + r[i, k]) / s
        q = ((r[k, j] - r[j, k]) / s, *v)
    return tuple(round(float(x), 6) for x in q)  # type: ignore[return-value]


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _candidate(box: BoxTarget, hm: HandModel, cfg: GraspPlanConfig, approach: str, hand: str) -> GraspPlan:
    """Best face pair of one approach for one hand; ``feasible=False`` with the failed checks in ``reason``."""
    plans = [_face(box, hm, cfg, approach, hand, k) for k in range(4)]  # the four face normals of the box
    plans = [p for p in plans if p is not None]
    if not plans:
        return GraspPlan(feasible=False, reason=f"{approach}: no box face within {cfg.max_approach_yaw_deg:g} deg of the "
                                                f"robot's bearing to the box", approach=approach, hand=hand)  # fmt: skip
    ok = [p for p in plans if p.feasible]
    best = min(ok or plans, key=lambda p: p.checks["score"])
    if not best.feasible:
        best.reason = f"{approach}: {best.reason}"
    return best


def _face(box: BoxTarget, hm: HandModel, cfg: GraspPlanConfig, approach: str, hand: str, k: int) -> GraspPlan | None:
    """The plan closing across face pair ``k`` (0..3: box yaw + k x 90 deg), or None when that approach direction is
    not allowed from the robot."""
    mirror = -1.0 if hand == "left" else 1.0  # the left hand is the y-mirror of the measured right hand
    ex, c = np.asarray(box.extents_m, float), np.asarray(box.center_rb, float)
    bearing = math.atan2(c[1], c[0])
    n_yaw = _wrap(box.yaw_rad + k * math.pi / 2)
    across = float(ex[0] if k % 2 == 0 else ex[1])  # box extent along face normal k
    other = float(ex[1] if k % 2 == 0 else ex[0])
    if approach == "top":
        # closing axis along face normal k; preferred: wrist +y along +y_rb (both palms then face the robot's midline)
        palm_yaw, approach_yaw, width, spread_half = n_yaw, 0.0, across, other / 2
        score = abs(_wrap(palm_yaw - math.pi / 2))
    else:
        # fingers along face normal k toward the box, closing across the perpendicular pair, index side down
        approach_yaw, width = n_yaw, other
        if abs(_wrap(approach_yaw - bearing)) > math.radians(cfg.max_approach_yaw_deg):
            return None
        x = np.array([math.cos(approach_yaw), math.sin(approach_yaw), 0.0])
        y = np.cross(np.array([0.0, 0.0, -1.0]), x)
        palm_yaw, spread_half, score = math.atan2(y[1], y[0]), ex[2] / 2, abs(_wrap(approach_yaw - bearing))
    reasons: list[str] = []
    if width < cfg.min_width_m:
        reasons.append(f"box {width:.3f} m across < {cfg.min_width_m:.3f} m: narrower boxes were pushed, not pinched, in the "
                       f"grasp rig (configs/taskloop_grasp.yaml min_width_m)")
    # box extents across the closing axis = its footprint in the hand (wrist x and z)
    fp_size = max(float(ex[2]), spread_half * 2) if approach == "top" else max(float(across), float(ex[2]))
    fp = hm.footprint(fp_size)
    a_max = hm.aperture_max_m(fp) if fp is not None else 0.0
    if fp is None or width > a_max:
        why = (f"box face {fp_size:.3f} m larger than the measured hand table ({max(hm.footprints_m):.2f} m)" if fp is None
               else f"box {width:.3f} m across > hand opening {a_max:.3f} m around a {fp:.2f} m face")
        return GraspPlan(feasible=False, reason=why, hand=hand, approach=approach, aperture_needed_m=round(width, 5),
                         aperture_max_m=round(a_max, 5), checks={"score": score + 10.0})  # fmt: skip
    c_con = hm.closure_for(width, fp)
    c_cls = min(1.0, c_con + cfg.squeeze_closure)
    # pre-shape: the closure (<= contact) whose open hand clears the box best on the way in along wrist x
    py = float(hm.pinch_at(c_con, fp)[1])
    band = (py - width / 2, py + width / 2)
    cands = [float(q) for q in hm.closure if q <= c_con] or [0.0]
    margins = [hm.approach_margin(q, fp, band) for q in cands]
    c_pre, margin = cands[int(np.argmax(margins))], float(max(margins))
    if margin < cfg.approach_margin_m:
        reasons.append(f"the open hand passes {margin:.3f} m from the box on the way in (need {cfg.approach_margin_m:.3f}): "
                       f"it would push the box before closing")
    pinch = hm.pinch_at(c_con, fp) * np.array([1.0, mirror, 1.0])
    R = _rot(approach, palm_yaw, approach_yaw)
    down = -R[2, :]  # world down in wrist coordinates; the lowest hand point maximises v . down
    reach_below = -1e9
    for q in np.linspace(c_pre, c_cls, 12):
        lo, hi = hm.extents_at(float(q))
        if hand == "left":
            lo[1], hi[1] = -hi[1], -lo[1]
        reach_below = max(reach_below, float(np.sum(np.where(down > 0, hi * down, lo * down))))
    below_pinch = reach_below - float(pinch @ down)  # how far the hand reaches below its pinch centre (exact: down is a wrist axis)
    z_min = box.support + cfg.support_clearance_m + below_pinch
    z_grasp = max(float(c[2]), z_min)
    if approach == "top":  # pads reach from just below the pinch centre up: they cover the box from the top down to there
        overlap = min(float(ex[2]), box.top_z_m - z_grasp + cfg.pad_margin_m)
    else:  # pads centred on the pinch height
        overlap = max(0.0, min(float(ex[2]), 2 * (box.top_z_m - z_grasp)))
    if overlap < cfg.min_pad_overlap_m:
        reasons.append(f"hand reaches {below_pinch:.3f} m below its pinch centre, so the pinch must be >= {z_min:.3f} m "
                       f"(support {box.support:.3f} + clearance {cfg.support_clearance_m:.3f}): the pads would cover "
                       f"{max(0.0, overlap):.3f} m of the {ex[2]:.3f} m box face (need {cfg.min_pad_overlap_m:.3f})")
    contacts = ["thumb"] + hm.fingers_at(c_con, fp)
    if len(contacts) < cfg.min_contacts:
        reasons.append(f"only {contacts} would touch (need {cfg.min_contacts})")
    mass = box.mass_kg if box.mass_kg is not None else cfg.assumed_mass_kg
    need_n = mass * G * cfg.safety_factor / (2 * cfg.friction_assumed)
    grip = cfg.grip_n()
    force_set = cfg.force_set_for(need_n)
    if need_n > grip:
        reasons.append(f"holding {mass:.2f} kg needs {need_n:.1f} N squeeze at mu {cfg.friction_assumed} "
                       f"(x{cfg.safety_factor}) > grip {grip:.1f} N (measured at squeeze {cfg.squeeze_closure:g}, "
                       f"force_set <= {cfg.force_max_registers})")
    gp = np.array([c[0], c[1], z_grasp])
    wrist = gp - R @ pinch
    pre, con, cls = hm.registers(c_pre), hm.registers(c_con), hm.registers(c_cls)
    checks = {"footprint_m": fp, "approach_margin_m": round(margin, 4), "closure_preshape": round(c_pre, 3), "closure_contact": round(c_con, 3), "closure_target": round(c_cls, 3),
              "hand_below_pinch_m": round(below_pinch, 4), "grasp_z_min_m": round(z_min, 4), "pad_overlap_m": round(overlap, 4),
              "squeeze_needed_n": round(need_n, 2), "grip_n": grip, "force_set": force_set,
              "max_mass_kg": round(2 * cfg.friction_assumed * grip / (G * cfg.safety_factor), 3), "mass_kg": mass, "box_face_yaw_rad": round(n_yaw, 4),
              "score": round(score, 4)}  # fmt: skip
    return GraspPlan(feasible=not reasons, reason="; ".join(reasons) or f"{approach} pinch across {width:.3f} m",
                     hand=hand, grasp_type=cfg.grasp_types.get(approach, "pinch"), approach=approach,
                     grasp_point_rb=tuple(round(float(v), 5) for v in gp), palm_yaw_rad=round(palm_yaw, 5),
                     approach_yaw_rad=round(approach_yaw, 5), box_yaw_rad=box.yaw_rad,
                     standoff_m=cfg.standoff_m.get(approach, 0.08), aperture_needed_m=round(width, 5),
                     aperture_max_m=round(a_max, 5), close_targets=dict(zip(REGISTER_NAMES, cls)),
                     preshape_registers=pre, contact_registers=con, close_registers=cls,
                     squeeze_registers=[a - b for a, b in zip(hm.registers(0.0), hm.registers(cfg.squeeze_closure))],
                     grip_force_n=round(min(grip, force_set / cfg.force_register_per_n), 3),
                     force_set_registers=[force_set] * 6, expected_contacts=contacts,
                     wrist_pos_rb=tuple(round(float(v), 5) for v in wrist),
                     wrist_rot_rb=[[round(float(v), 6) for v in row] for row in R], wrist_quat_wxyz=_quat_wxyz(R),
                     checks=checks)  # fmt: skip


def _hand_for(box: BoxTarget, cfg: GraspPlanConfig) -> str:
    return "left" if box.center_rb[1] > cfg.hand_by_side_y_m else "right"


def plan_grasp(target: BoxTarget, hm: HandModel, cfg: GraspPlanConfig, hand: Hand | None = None) -> GraspPlan:
    """Interface (1): the first feasible approach of ``cfg.approach_order`` for ``hand`` (default: the hand on the
    box's side), else ``feasible=False`` with each approach's reason (example: module docstring)."""
    h = hand or _hand_for(target, cfg)
    tried = []
    for ap in cfg.approach_order:
        p = _candidate(target, hm, cfg, ap, h)
        if p.feasible:
            if tried:
                p.reason += " (refused: " + " | ".join(t.reason for t in tried) + ")"
            return p
        tried.append(p)
    out = tried[0].model_copy()
    out.reason = " | ".join(t.reason for t in tried)
    return out


def squeeze_targets(plan: GraspPlan, contact: dict[int, int], sent: list[int]) -> list[int]:
    """Squeeze command after the driver's contact stop: every finger that stopped on the box (``contact``: register
    index -> angle it was held at, ``real.gripper.InspireHand.contact``) goes ``plan.squeeze_registers`` further closed
    than where it met the box; every other finger keeps its command ``sent``. Registers clamp to 0..1000.

    Example:
        >>> p = GraspPlan(feasible=True, reason="", squeeze_registers=[120, 120, 120, 120, 96, 0])
        >>> squeeze_targets(p, {2: 610, 3: 620, 4: 820}, [0, 0, 0, 0, 200, 0])
        [0, 0, 490, 500, 724, 0]
    """
    out = [int(v) for v in sent]
    for i, a in contact.items():
        out[int(i)] = int(min(1000, max(0, int(a) - int(plan.squeeze_registers[int(i)]))))
    return out


def plan_grasp_forced(target: BoxTarget, hm: HandModel, cfg: GraspPlanConfig, approach: str, hand: Hand | None = None) -> GraspPlan:
    """The plan for one approach only, feasible or not (the rig uses it to show what a refused grasp does).

    Example:
        >>> p = plan_grasp_forced(BoxTarget(center_rb=(0.45, -0.1, 0.0275), extents_m=(0.055,) * 3), hand_model(),
        ...                       GraspPlanConfig.from_yaml(), "top")
        >>> p.feasible, p.approach, p.hand
        (False, 'top', 'right')
    """
    return _candidate(target, hm, cfg, approach, hand or _hand_for(target, cfg))
