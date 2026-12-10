"""Scripted grasp library for the Inspire hands: ``configs/real/hand_grasps.yaml`` -> validated models, grasp selection
and the JSON the robot-side skill (``scripts/real/robot/hand_skill.py --grasps``) reads.

Only the ``power`` grasp has been tried on the real hands; every other grasp type, every width range and every
selection number is a starting guess (``GraspCfg.status``, and the header of the YAML).

Example:
    >>> lib = load_grasp_library()
    >>> sorted(lib.grasps), lib.grasps["power"].status, lib.grasps["clamp"].hands
    (['clamp', 'hook', 'pinch', 'power', 'tripod'], 'tried', 'both')
    >>> select_grasp("cube", [0.025, 0.025, 0.025]).grasp_type
    'pinch'

CLI:
    python -m agentic_humanoids.real.grasp_library export --out hand_grasps.json
    python -m agentic_humanoids.real.grasp_library select --class cube --extents 0.05 0.05 0.05
Sample output (select):
    tripod (one hand): class 'cube' is a block; grip width 0.050 m (smallest extent); tripod is the first of [pinch, tripod, power, clamp] that fits
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from agentic_humanoids.common.errors import ErrorInfo, make_error
from agentic_humanoids.real.config import REPO_ROOT

__all__ = ["JOINTS", "ROBOT_FORMAT", "GraspCfg", "GraspLibrary", "GraspChoice", "load_grasp_library", "select_grasp",
           "grip_shape", "write_robot_json"]  # fmt: skip

#: Joint order of the hand's registers (``scripts/real/robot/inspire_hand.py`` ``FINGERS``).
JOINTS = ("pinky", "ring", "middle", "index", "thumb_bend", "thumb_rot")
#: ``format`` field of the exported JSON; the robot script refuses any other.
ROBOT_FORMAT = "hand_grasps/1"
DEFAULT_LIBRARY = REPO_ROOT / "configs" / "real" / "hand_grasps.yaml"

Joint = Literal["pinky", "ring", "middle", "index", "thumb_bend", "thumb_rot"]
Angle = Annotated[int, Field(ge=0, le=1000)]
Shape = Literal["block", "bar", "loop", "wide"]


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _full_pose(pose: dict[str, int], what: str) -> None:
    missing = [j for j in JOINTS if j not in pose]
    if missing:
        raise ValueError(f"{what} must give all six joints; missing {missing}")


class DefaultsCfg(_M):
    """Motion and contact-stop numbers shared by every grasp (units and provenance: the YAML comments).

    Example:
        >>> DefaultsCfg(speed=300, force_limit=500, contact_force=150, idle_force_max=100, tol=30, poll_s=0.03,
        ...             stage_timeout_s=4.0, stall_polls=5, stall_grace_s=0.4, settle_s=0.3,
        ...             reply_timeout_s=0.5).contact_force
        150
    """

    speed: int = Field(ge=1, le=1000)
    force_limit: int = Field(ge=0, le=1000)
    contact_force: int = Field(ge=1)
    idle_force_max: int = Field(ge=1)
    tol: int = Field(ge=1, le=200)
    poll_s: float = Field(gt=0.0, le=1.0)
    stage_timeout_s: float = Field(gt=0.0)
    stall_polls: int = Field(ge=1)
    stall_grace_s: float = Field(ge=0.0)
    settle_s: float = Field(ge=0.0)
    reply_timeout_s: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _idle_below_contact(self) -> DefaultsCfg:
        if self.idle_force_max >= self.contact_force:
            raise ValueError("idle_force_max must be below contact_force (else an idle hand reads as contact)")
        return self


class ReleaseCfg(_M):
    """The open hand: target of ``release`` and first step of every ``grasp``.

    Example:
        >>> ReleaseCfg(pose=dict.fromkeys(JOINTS, 1000), tol=30, operator_first="support the object").pose["index"]
        1000
    """

    pose: dict[Joint, Angle]
    tol: int = Field(ge=1, le=200)
    operator_first: str

    @model_validator(mode="after")
    def _check(self) -> ReleaseCfg:
        _full_pose(self.pose, "release.pose")
        return self


class StageCfg(_M):
    """One closing stage: the joints that move together and the angle each is commanded to.

    Example:
        >>> StageCfg(name="pinch", goals={"index": 400, "thumb_bend": 400}).goals["index"]
        400
    """

    name: str = Field(min_length=1)
    goals: dict[Joint, Angle] = Field(min_length=1)


class HeldRule(_M):
    """``at_least`` of ``joints`` must report contact.

    Example:
        >>> HeldRule(joints=["index", "middle"], at_least=1).holds({"index": True, "middle": False})
        True
    """

    joints: list[Joint] = Field(min_length=1)
    at_least: int = Field(ge=1)

    @model_validator(mode="after")
    def _check(self) -> HeldRule:
        if len(set(self.joints)) != len(self.joints) or self.at_least > len(self.joints):
            raise ValueError(f"held rule {self.joints}: joints must be distinct and at_least <= {len(self.joints)}")
        return self

    def holds(self, contact: dict[str, bool]) -> bool:
        """True if enough of the rule's joints are in contact.

        Example:
            >>> HeldRule(joints=["index"], at_least=1).holds({})
            False
        """
        return sum(bool(contact.get(j)) for j in self.joints) >= self.at_least


class GraspCfg(_M):
    """One grasp type: pre-shape, ordered closing stages, held rule, object width range, one hand or both.

    ``status``: ``tried`` = the staging has run on a real hand (see the YAML header for how far), ``guess`` = never.
    A grasp with no stage (the bimanual clamp) does not close: after the pre-shape the skill watches the forces for
    ``hold_wait_s`` while something else presses the hands onto the object.

    Example:
        >>> g = load_grasp_library().grasps["power"]
        >>> [s.name for s in g.stages], g.closing_joints(), g.held({"ring": True, "thumb_rot": True})
        (['fingers', 'thumb_rotation', 'thumb_bend'], ['pinky', 'ring', 'middle', 'index', 'thumb_bend', 'thumb_rot'], True)
    """

    status: Literal["tried", "guess"]
    use_for: str = Field(min_length=1)
    hands: Literal["one", "both"]
    width_m: tuple[float, float]
    preshape: dict[Joint, Angle]
    stages: list[StageCfg]
    hold_wait_s: float = Field(default=0.0, ge=0.0)
    held_when: list[HeldRule] = Field(min_length=1)
    contact_force: int | None = Field(default=None, ge=1)
    operator_first: str = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> GraspCfg:
        _full_pose(self.preshape, "preshape")
        lo, hi = self.width_m
        if not 0.0 < lo < hi:
            raise ValueError(f"width_m must be 0 < min < max, got {list(self.width_m)}")
        at = dict(self.preshape)
        for st in self.stages:
            for j, goal in st.goals.items():
                if goal > at[j]:
                    raise ValueError(f"stage '{st.name}' opens {j} ({at[j]} -> {goal}): stages may only close")
                at[j] = goal
        if bool(self.stages) == (self.hold_wait_s > 0.0):
            raise ValueError("give closing stages, or no stage and hold_wait_s > 0 (hands held still), not both")
        moved = set(self.closing_joints())
        for rule in self.held_when:
            idle = [j for j in rule.joints if j not in moved]
            if self.stages and idle:
                raise ValueError(f"held rule names {idle}, which no stage closes: they can never report contact")
        return self

    def closing_joints(self) -> list[str]:
        """Joints some stage closes, in register order.

        Example:
            >>> load_grasp_library().grasps["pinch"].closing_joints()
            ['index', 'thumb_bend']
        """
        moved = {j for st in self.stages for j in st.goals}
        return [j for j in JOINTS if j in moved]

    def held(self, contact: dict[str, bool]) -> bool:
        """The held verdict for one hand from its per-joint contact flags (every rule must hold).

        Example:
            >>> load_grasp_library().grasps["pinch"].held({"index": True})
            False
        """
        return all(rule.holds(contact) for rule in self.held_when)


class SelectionCfg(_M):
    """Numbers and tables of :func:`select_grasp`.

    Example:
        >>> load_grasp_library().selection.candidates["bar"]
        ['power', 'hook', 'clamp']
    """

    class_shape: dict[str, Shape]
    bar_min_aspect: float = Field(gt=1.0)
    wide_min_m: float = Field(gt=0.0)
    candidates: dict[Shape, list[str]]


class SkillCfg(_M):
    """Planner-side names of the skill (``real.hand_skill_plan``): ids, aliases, file names on the robot.

    Example:
        >>> sk = load_grasp_library().skill
        >>> sk.close_id, sk.open_id, sk.default_hand, sk.default_grasp
        ('close_hand', 'open_hand', 'right', 'power')
    """

    close_id: str
    open_id: str
    close_aliases: list[str]
    open_aliases: list[str]
    default_hand: Literal["left", "right"]
    default_grasp: str
    robot_tools_dir: str
    script: str
    grasps_file: str
    hands_file: str
    result_file: str
    operator_always: str


class GraspLibrary(_M):
    """Whole ``configs/real/hand_grasps.yaml``.

    Example:
        >>> lib = load_grasp_library()
        >>> lib.robot_json()["format"], sorted(lib.robot_json())
        ('hand_grasps/1', ['defaults', 'format', 'grasps', 'joints', 'release'])
    """

    config_version: int = 1
    defaults: DefaultsCfg
    release: ReleaseCfg
    grasps: dict[str, GraspCfg] = Field(min_length=1)
    selection: SelectionCfg
    skill: SkillCfg

    @model_validator(mode="after")
    def _check(self) -> GraspLibrary:
        if "open" in self.grasps:
            raise ValueError("'open' is the release pose, not a grasp type")
        for shape, names in self.selection.candidates.items():
            unknown = [n for n in names if n not in self.grasps]
            if unknown:
                raise ValueError(f"selection.candidates.{shape} names unknown grasp types {unknown}")
        if self.skill.default_grasp not in self.grasps or self.grasps[self.skill.default_grasp].hands != "one":
            raise ValueError(f"skill.default_grasp '{self.skill.default_grasp}' must be a one-hand grasp type of this library")
        for name, g in self.grasps.items():
            if (g.contact_force or self.defaults.contact_force) <= self.defaults.idle_force_max:
                raise ValueError(f"{name}: contact_force must be above defaults.idle_force_max")
        return self

    def robot_json(self) -> dict[str, Any]:
        """What ``hand_skill.py --grasps`` reads: the library without the planner-side blocks.

        Example:
            >>> load_grasp_library().robot_json()["grasps"]["pinch"]["stages"]
            [{'name': 'pinch', 'goals': {'index': 400, 'thumb_bend': 400}}]
        """
        body = self.model_dump(mode="json", include={"defaults", "release", "grasps"})
        return {"format": ROBOT_FORMAT, "joints": list(JOINTS), **body}


def load_grasp_library(path: str | Path | None = None) -> GraspLibrary:
    """Load and validate the grasp library (default ``configs/real/hand_grasps.yaml``); raises ``ValueError`` when the
    file does not validate.

    Example:
        >>> load_grasp_library().defaults.contact_force
        150
    """
    p = Path(path or DEFAULT_LIBRARY)
    try:
        return GraspLibrary.model_validate(yaml.safe_load(p.read_text()))
    except ValidationError as e:
        raise ValueError(f"{p.name}: {e}") from e


def write_robot_json(out: str | Path, library: GraspLibrary | None = None) -> Path:
    """Write :meth:`GraspLibrary.robot_json` to ``out`` (written whole, then renamed into place); returns the path.

    Example:
        >>> import json, tempfile
        >>> p = write_robot_json(Path(tempfile.mkdtemp()) / "hand_grasps.json")
        >>> sorted(json.loads(p.read_text())["grasps"])
        ['clamp', 'hook', 'pinch', 'power', 'tripod']
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps((library or load_grasp_library()).robot_json(), indent=1) + "\n")
    os.replace(tmp, out)
    return out


class GraspChoice(_M):
    """Result of :func:`select_grasp`: a grasp type and why, or ``error`` and why none fits.

    ``considered`` lists every candidate tried, in order: ``{"grasp", "hands", "width_m", "range_m", "fits", "why"}``.

    Example:
        >>> c = select_grasp("box", [0.30, 0.20, 0.25], both_hands=False)
        >>> c.ok, c.error.code.value, c.error.detail["reason"]
        (False, 'NO_FEASIBLE_CANDIDATE', 'NEEDS_BOTH_HANDS')
    """

    grasp_type: str | None = None
    hands: Literal["one", "both"] | None = None
    shape: Shape | None = None
    width_m: float | None = None
    rule: str = ""
    status: Literal["tried", "guess"] | None = None
    considered: list[dict[str, Any]] = []
    error: ErrorInfo | None = None

    @property
    def ok(self) -> bool:
        """True when a grasp type was chosen.

        Example:
            >>> select_grasp("handle", [0.03, 0.03, 0.12]).ok
            True
        """
        return self.grasp_type is not None


def grip_shape(class_name: str, extents_m: Sequence[float], sel: SelectionCfg) -> tuple[Shape, str]:
    """Shape family of an object and the reason: its class if listed in ``selection.class_shape``, else from its
    extents (bar: longest >= ``bar_min_aspect`` x middle; else wide: middle >= ``wide_min_m``; else block).

    Example:
        >>> sel = load_grasp_library().selection
        >>> grip_shape("handle", [0.03, 0.03, 0.05], sel)[0], grip_shape("thing", [0.03, 0.03, 0.12], sel)[0]
        ('bar', 'bar')
        >>> grip_shape("box", [0.30, 0.20, 0.25], sel), grip_shape("box", [0.05, 0.05, 0.05], sel)[0]
        (('wide', "middle extent 0.250 m >= 0.12 m, so 'box' is wide"), 'block')
    """
    key = class_name.strip().lower().replace(" ", "_").replace("-", "_")
    if key in sel.class_shape:
        shape = sel.class_shape[key]
        return shape, f"class '{class_name}' is a {shape}" if shape != "wide" else f"class '{class_name}' is wide"
    _, m, l = sorted(float(v) for v in extents_m)
    if l >= sel.bar_min_aspect * m:
        return "bar", f"longest extent {l:.3f} m >= {sel.bar_min_aspect} x middle {m:.3f} m, so '{class_name}' is a bar"
    if m >= sel.wide_min_m:
        return "wide", f"middle extent {m:.3f} m >= {sel.wide_min_m} m, so '{class_name}' is wide"
    return "block", f"'{class_name}' is a block (not a bar, middle extent {m:.3f} m < {sel.wide_min_m} m)"


def select_grasp(class_name: str, extents_m: Sequence[float], both_hands: bool = True,
                 library: GraspLibrary | None = None) -> GraspChoice:  # fmt: skip
    """Choose a grasp type for an object from its class name and extents (metres, any order).

    Rules, applied in this order (tables and numbers: ``selection`` and each grasp's ``width_m`` in the library):

    1. Extents must be three positive, finite numbers; sorted, they are ``s <= m <= l``.
    2. Shape (:func:`grip_shape`): the class's listed shape, else bar / wide / block from the extents.
    3. Grip width: a one-handed grasp closes around ``m`` for a bar or loop (its cross-section) and across ``s`` for a
       block (the operator presents the narrowest side); a bimanual grasp presses across ``m``.
    4. The shape's candidates are tried in their listed order; the first whose ``width_m`` range holds the grip width
       is chosen. A bimanual candidate is skipped when ``both_hands`` is false.
    5. If none fits: ``error`` (``NO_FEASIBLE_CANDIDATE``) with ``detail["reason"]`` = ``NEEDS_BOTH_HANDS`` when a
       bimanual candidate would have fitted, else ``NO_GRASP_FITS``. Bad extents: ``INVALID_REQUEST`` / ``BAD_EXTENTS``.

    Example:
        >>> [select_grasp("cube", [w] * 3).grasp_type for w in (0.025, 0.05, 0.08, 0.10)]
        ['pinch', 'tripod', 'power', 'clamp']
        >>> select_grasp("handle", [0.03, 0.12, 0.03]).grasp_type, select_grasp("pole", [0.10, 0.10, 1.0]).grasp_type
        ('power', 'hook')
        >>> c = select_grasp("tray", [0.40, 0.30, 0.03]); c.grasp_type, c.hands, c.width_m, c.status
        ('clamp', 'both', 0.3, 'guess')
        >>> select_grasp("box", [0.30, 0.20, 0.25]).rule
        "middle extent 0.250 m >= 0.12 m, so 'box' is wide; grip width 0.250 m (middle extent, between the hands); clamp is the first of [clamp] that fits"
        >>> select_grasp("box", [0.30, 0.20, 0.25], both_hands=False).error.detail["reason"]
        'NEEDS_BOTH_HANDS'
        >>> select_grasp("box", [0.6, 0.6, 0.6]).error.detail["reason"], select_grasp("cube", [0.05, 0, 0.05]).error.code.value
        ('NO_GRASP_FITS', 'INVALID_REQUEST')
    """
    lib = library or load_grasp_library()
    try:
        ext = [float(v) for v in extents_m]
    except (TypeError, ValueError):
        ext = []
    if len(ext) != 3 or not all(math.isfinite(v) and v > 0.0 for v in ext):
        msg = f"extents must be three positive numbers in metres, got {extents_m!r}"
        return GraspChoice(rule=msg, error=make_error("INVALID_REQUEST", msg, stage="real", detail={"reason": "BAD_EXTENTS"}))
    s, m, _ = sorted(ext)
    shape, why_shape = grip_shape(class_name, ext, lib.selection)
    names = lib.selection.candidates.get(shape, [])
    considered: list[dict[str, Any]] = []
    for name in names:
        g = lib.grasps[name]
        if g.hands == "both":
            w, across = m, "middle extent, between the hands"
        elif shape in ("bar", "loop"):
            w, across = m, "middle extent, the cross-section"
        else:
            w, across = s, "smallest extent"
        lo, hi = g.width_m
        fits = lo <= w <= hi
        why = "fits" if fits else f"grip width {w:.3f} m outside [{lo}, {hi}] m"
        if fits and g.hands == "both" and not both_hands:
            fits, why = False, "fits, but needs both hands"
        considered.append({"grasp": name, "hands": g.hands, "width_m": round(w, 4), "range_m": [lo, hi], "fits": fits, "why": why})
        if fits:
            rule = f"{why_shape}; grip width {w:.3f} m ({across}); {name} is the first of [{', '.join(names)}] that fits"
            return GraspChoice(grasp_type=name, hands=g.hands, shape=shape, width_m=round(w, 4), rule=rule,
                               status=g.status, considered=considered)  # fmt: skip
    need_both = any(c["why"] == "fits, but needs both hands" for c in considered)
    reason = "NEEDS_BOTH_HANDS" if need_both else "NO_GRASP_FITS"
    tried = "; ".join(f"{c['grasp']}: {c['why']}" for c in considered) or "no candidate grasp for this shape"
    msg = f"no scripted grasp fits '{class_name}' {[round(v, 3) for v in ext]} m: {why_shape}; {tried}"
    err = make_error("NO_FEASIBLE_CANDIDATE", msg, stage="real", retryable=False,
                     detail={"reason": reason, "shape": shape, "considered": considered})  # fmt: skip
    return GraspChoice(shape=shape, rule=msg, considered=considered, error=err)


def main(argv: list[str] | None = None) -> int:
    """CLI: ``export --out FILE`` writes the robot JSON; ``select --class C --extents X Y Z`` prints the choice.

    Example:
        >>> main(["select", "--class", "cube", "--extents", "0.05", "0.05", "0.05"])
        tripod (one hand): class 'cube' is a block; grip width 0.050 m (smallest extent); tripod is the first of [pinch, tripod, power, clamp] that fits
        0
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--library", default=None, help="grasp library YAML (default configs/real/hand_grasps.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("export", help="write the JSON that hand_skill.py --grasps reads")
    p.add_argument("--out", required=True)
    p = sub.add_parser("select", help="choose a grasp type for an object")
    p.add_argument("--class", dest="class_name", required=True)
    p.add_argument("--extents", type=float, nargs=3, required=True, metavar="M")
    p.add_argument("--one-hand", action="store_true", help="only one hand is available")
    a = ap.parse_args(argv)
    try:
        lib = load_grasp_library(a.library)
    except (OSError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if a.cmd == "export":
        print(f"wrote {write_robot_json(a.out, lib)} ({len(lib.grasps)} grasp types)")
        return 0
    c = select_grasp(a.class_name, a.extents, both_hands=not a.one_hand, library=lib)
    if not c.ok:
        print(f"NO GRASP ({c.error.detail['reason']}): {c.rule}")
        return 1
    print(f"{c.grasp_type} ({'both hands' if c.hands == 'both' else 'one hand'}): {c.rule}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
