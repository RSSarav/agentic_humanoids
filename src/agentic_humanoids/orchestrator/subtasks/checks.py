"""Subtask checks: plain code verifiers, one function per check, reading sensors through a ``SensorSource``.

Every verifier is ``fn(sensors, ctx, params) -> CheckResult``: ``ctx`` holds the plan facts (object id, hand, plan-time
target, the pre-grasp / grasp point relative to the object, the palm / object before the motion, container id, pick
config), ``params`` the thresholds of the YAML entry. :func:`run_check` runs it on the robot's sensors and again on the
simulator's privileged state (``gt_passed``), so every call records the check's verdict against ground truth.

| id | check | measured | passes when |
|---|---|---|---|
| C1 | ``target_fresh`` | object move since the plan (cm) | <= ``max_move_cm`` |
| C2 | ``stance`` | object in the robot frame, band reason, tilt | in the standing pick band, tilt <= ``max_tilt_deg`` |
| C4a | ``approach_window`` | palm to grasp point (cm) | inside [``min_cm``, ``max_cm``] (HERO goal-shift window) |
| C4 | ``palm_to_target`` | palm to fresh pre-grasp point (cm, along / lateral / vertical), hand angle | <= ``max_error_cm``, <= ``max_angle_deg`` |
| C5 | ``contact`` | fingers over ``min_force_n`` (or the attachment weld) | >= ``min_fingers`` |
| C6 | ``lift`` | object rise, palm-object rise lag (cm) | rise >= ``min_rise_cm``, lag <= ``max_lag_cm`` |
| C7 | ``in_hand`` | held id, palm-object distance (cm) | held and <= ``max_palm_object_cm`` |
| C8 | ``placed`` | object in the container footprint, released | inside and not held |

Example:
    >>> from agentic_humanoids.orchestrator.subtasks.sensors import FakeSensorSource
    >>> s = FakeSensorSource({"camera": {"pos": [0.5, 0.0, 0.93], "source": "camera"}})
    >>> r = CHECKS["target_fresh"](s, {"object_id": "c", "target_w": [0.5, 0.03, 0.93]}, {"max_move_cm": 2.0})
    >>> r.passed, r.measured["moved_cm"], r.message
    (False, 3.0, 'object moved 3.0 cm since the plan (limit 2.0 cm)')
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np

__all__ = ["CheckResult", "CHECKS", "run_check", "palm_error_words"]


@dataclass
class CheckResult:
    """One check verdict with its measured numbers.

    Example:
        >>> CheckResult("lift", True, {"rise_cm": 6.0}).to_dict()["gt_passed"] is None
        True
    """

    check: str
    passed: bool
    measured: dict[str, Any] = field(default_factory=dict)
    thresholds: dict[str, Any] = field(default_factory=dict)
    message: str = ""
    sensors: list[str] = field(default_factory=list)
    check_id: str = ""
    subtask: str = ""
    gt_passed: bool | None = None
    gt_measured: dict[str, Any] | None = None

    @property
    def agree(self) -> bool | None:
        """Verdict equals the ground-truth verdict (None = not graded).

        Example:
            >>> CheckResult("x", True, gt_passed=False).agree
            False
        """
        return None if self.gt_passed is None else bool(self.passed) == bool(self.gt_passed)

    def to_dict(self) -> dict[str, Any]:
        """JSON view (with ``agree``).

        Example:
            >>> sorted(CheckResult("x", True).to_dict())[:3]
            ['agree', 'check', 'check_id']
        """
        return asdict(self) | {"agree": self.agree}


def _cm(v: float) -> float:
    return round(100.0 * float(v), 1)


def _vec(v: Any) -> np.ndarray | None:
    return None if v is None else np.asarray(v, dtype=np.float64).reshape(3)


def _object(sensors: Any, ctx: dict) -> tuple[np.ndarray | None, str]:
    c = sensors.read("camera", object_id=ctx["object_id"])
    return _vec(c.get("pos")), str(c.get("source", ""))


def palm_error_words(err_w: Any, approach_w: Any) -> str:
    """Palm error in words in the approach frame (``left`` = +y of the approach heading, ``short`` = not far enough).

    Example:
        >>> palm_error_words([-0.023, 0.041, 0.0], [1.0, 0.0, 0.0])
        'palm 4.1 cm left, 2.3 cm short, 0.0 cm high'
    """
    e, a = np.asarray(err_w, float), np.asarray(approach_w, float)
    a = a / max(np.linalg.norm(a), 1e-9)
    left = np.cross([0.0, 0.0, 1.0], a)
    lat, al, z = float(e @ left), float(e @ a), float(e[2])
    return (f"palm {abs(_cm(lat))} cm {'left' if lat >= 0 else 'right'}, {abs(_cm(al))} cm {'past' if al > 0 else 'short'}, "
            f"{abs(_cm(z))} cm {'high' if z >= 0 else 'low'}")  # fmt: skip


def target_fresh(sensors: Any, ctx: dict, p: dict) -> CheckResult:
    """C1: the object has not moved more than ``max_move_cm`` since the plan.

    Example: see the module docstring.
    """
    pos, src = _object(sensors, ctx)
    if pos is None:
        return CheckResult("target_fresh", False, {"perceived": False, "source": src}, message=f"{ctx['object_id']} not perceived ({src})")
    moved = float(np.linalg.norm(pos - _vec(ctx["target_w"])))
    ok = moved <= p["max_move_cm"] / 100.0
    return CheckResult("target_fresh", ok, {"moved_cm": _cm(moved), "object_w": np.round(pos, 4).tolist(), "source": src},
                       message=f"object moved {_cm(moved)} cm since the plan (limit {p['max_move_cm']} cm)")  # fmt: skip


def stance(sensors: Any, ctx: dict, p: dict) -> CheckResult:
    """C2: object inside the reach band (``ctx["reach_fn"](pelvis, pos)`` -> ``{in_band, reason, object_rb, side}``, default
    ``pick.stance.stance_check``), pelvis tilt <= ``max_tilt_deg``.

    Example:
        >>> from agentic_humanoids.orchestrator.pick.config import load_pick_config
        >>> from agentic_humanoids.orchestrator.subtasks.sensors import FakeSensorSource
        >>> s = FakeSensorSource({"camera": {"pos": [0.62, 0.05, 0.91]}, "imu": {"tilt_deg": 2.0},
        ...                       "odometry": {"pelvis_w": [0, 0, 0.78], "quat_wxyz": [1, 0, 0, 0]}})
        >>> r = stance(s, {"object_id": "c", "pcfg": load_pick_config()}, {"max_tilt_deg": 10.0}); r.passed, r.measured["reason"]
        (False, 'too_far')
    """
    from agentic_humanoids.frames import Pose
    from agentic_humanoids.orchestrator.pick.stance import stance_check

    pos, src = _object(sensors, ctx)
    tilt = float(sensors.read("imu")["tilt_deg"])
    if pos is None:
        return CheckResult("stance", False, {"perceived": False, "tilt_deg": tilt}, message=f"{ctx['object_id']} not perceived ({src})")
    od = sensors.read("odometry")
    pel = Pose(np.asarray(od["pelvis_w"], float), np.asarray(od.get("quat_wxyz", [1, 0, 0, 0]), float))
    reach = ctx.get("reach_fn")  # the real robot passes its own reach box; default: the sim pick's standing band
    sc = reach(pel, pos) if callable(reach) else stance_check(pel, pos, ctx["pcfg"], side=ctx.get("side"))
    ok = bool(sc["in_band"]) and tilt <= p["max_tilt_deg"]
    b = sc["object_rb"]
    msg = (f"object at {_cm(b[0])} cm ahead, {_cm(b[1])} cm left in the robot frame: {sc['reason']}"
           + (f"; tilt {tilt:.1f} deg > {p['max_tilt_deg']}" if tilt > p["max_tilt_deg"] else ""))  # fmt: skip
    return CheckResult("stance", ok, {"object_rb_cm": [_cm(x) for x in b], "reason": sc["reason"], "tilt_deg": round(tilt, 2),
                                      "side": sc.get("side")}, message=msg)  # fmt: skip


def _palm(sensors: Any, ctx: dict) -> tuple[np.ndarray, np.ndarray]:
    j = sensors.read("joint_encoders", side=ctx.get("side") or "right")
    return _vec(j["palm_w"]), np.asarray(j.get("palm_rot", np.eye(3)), float)


def approach_window(sensors: Any, ctx: dict, p: dict) -> CheckResult:
    """C4a: palm to the fresh grasp point inside HERO's goal-shift window [``min_cm``, ``max_cm``].

    Example:
        >>> from agentic_humanoids.orchestrator.subtasks.sensors import FakeSensorSource
        >>> s = FakeSensorSource({"camera": {"pos": [0.5, 0, 0.9]}, "joint_encoders": {"palm_w": [0.42, 0, 0.9]}})
        >>> approach_window(s, {"object_id": "c", "grasp_rel_w": [0, 0, 0]}, {"min_cm": 2.0, "max_cm": 15.0}).passed
        True
    """
    pos, src = _object(sensors, ctx)
    if pos is None:
        return CheckResult("approach_window", False, {"perceived": False}, message=f"{ctx['object_id']} not perceived ({src})")
    palm, _ = _palm(sensors, ctx)
    d = float(np.linalg.norm(palm - (pos + _vec(ctx["grasp_rel_w"]))))
    ok = p["min_cm"] / 100.0 <= d <= p["max_cm"] / 100.0
    return CheckResult("approach_window", ok, {"palm_to_grasp_cm": _cm(d)},
                       message=f"palm {_cm(d)} cm from the grasp point (window {p['min_cm']}-{p['max_cm']} cm)")  # fmt: skip


def palm_to_target(sensors: Any, ctx: dict, p: dict) -> CheckResult:
    """C4: palm on the freshly perceived pre-grasp point (<= ``max_error_cm``), hand rotation within ``max_angle_deg``
    of the planned one (when ``ctx["rot_target_w"]`` is given).

    Example:
        >>> from agentic_humanoids.orchestrator.subtasks.sensors import FakeSensorSource
        >>> s = FakeSensorSource({"camera": {"pos": [0.5, 0, 0.9]}, "joint_encoders": {"palm_w": [0.397, 0.041, 0.9]}})
        >>> r = palm_to_target(s, {"object_id": "c", "pre_grasp_rel_w": [-0.08, 0, 0], "approach_w": [1, 0, 0]},
        ...                    {"max_error_cm": 3.0}); r.passed, r.message
        (False, 'palm 4.1 cm left, 2.3 cm short, 0.0 cm high: 4.7 cm from the pre-grasp point (limit 3.0 cm)')
    """
    pos, src = _object(sensors, ctx)
    if pos is None:
        return CheckResult("palm_to_target", False, {"perceived": False}, message=f"{ctx['object_id']} not perceived ({src})")
    palm, R = _palm(sensors, ctx)
    e = palm - (pos + _vec(ctx["pre_grasp_rel_w"]))
    err = float(np.linalg.norm(e))
    m: dict[str, Any] = {"error_cm": _cm(err), "error_w_cm": [_cm(x) for x in e]}
    ok = err <= p["max_error_cm"] / 100.0
    words = palm_error_words(e, ctx.get("approach_w", [1.0, 0.0, 0.0]))
    msg = f"{words}: {_cm(err)} cm from the pre-grasp point (limit {p['max_error_cm']} cm)"
    if ctx.get("rot_target_w") is not None and p.get("max_angle_deg") is not None:
        Rt = np.asarray(ctx["rot_target_w"], float)
        ang = float(np.degrees(np.arccos(np.clip((np.trace(Rt.T @ R) - 1.0) / 2.0, -1.0, 1.0))))
        m["angle_deg"] = round(ang, 1)
        if ang > p["max_angle_deg"]:
            ok = False
            msg += f"; hand turned {ang:.1f} deg from the approach (limit {p['max_angle_deg']})"
    return CheckResult("palm_to_target", ok, m, message=msg)


def contact(sensors: Any, ctx: dict, p: dict) -> CheckResult:
    """C5: at least ``min_fingers`` fingers above ``min_force_n`` (``min_force_raw`` for a reading in raw units, the
    real Inspire FORCE_ACT registers); without finger sensors the attachment weld is the
    only signal (``mode: attach_proxy``, disclosed in the message).

    Example:
        >>> from agentic_humanoids.orchestrator.subtasks.sensors import FakeSensorSource
        >>> s = FakeSensorSource({"hand_force": {"finger_forces_n": {"thumb": 2.0, "index": 0.1}, "attached": None}})
        >>> r = contact(s, {"object_id": "c"}, {"min_fingers": 2, "min_force_n": 0.5}); r.passed, r.measured["fingers_in_contact"]
        (False, 1)
    """
    h = sensors.read("hand_force", side=ctx.get("side") or "right")
    f = h.get("finger_forces_n")
    if f is None:
        ok = h.get("attached") == ctx["object_id"]
        return CheckResult("contact", ok, {"mode": "attach_proxy", "attached": h.get("attached")},
                           message=("attached" if ok else "not attached") + " (attachment grasp: the weld stands in for finger contact)")  # fmt: skip
    raw = h.get("unit") == "raw"  # Inspire FORCE_ACT registers (no calibrated newtons): min_force_raw
    thr = float(p["min_force_raw"] if raw else p["min_force_n"])
    n = sum(1 for v in f.values() if float(v) >= thr)
    ok = n >= p["min_fingers"]
    unit = "raw" if raw else "N"
    return CheckResult("contact", ok, {"mode": "finger_force", "fingers_in_contact": n, "forces": f, "unit": unit},
                       message=f"{n} finger(s) at or over {thr:g} {unit} (need {p['min_fingers']})")  # fmt: skip


def lift(sensors: Any, ctx: dict, p: dict) -> CheckResult:
    """C6: the object rose >= ``min_rise_cm`` and with the hand (palm rise - object rise <= ``max_lag_cm``).

    Example:
        >>> from agentic_humanoids.orchestrator.subtasks.sensors import FakeSensorSource
        >>> s = FakeSensorSource({"camera": {"pos": [0.5, 0, 0.96]}, "joint_encoders": {"palm_w": [0.45, 0, 1.0]}})
        >>> ctx = {"object_id": "c", "object_before_w": [0.5, 0, 0.9], "palm_before_w": [0.45, 0, 0.94]}
        >>> lift(s, ctx, {"min_rise_cm": 3.0, "max_lag_cm": 2.0}).measured
        {'object_rise_cm': 6.0, 'palm_rise_cm': 6.0, 'lag_cm': 0.0}
    """
    pos, src = _object(sensors, ctx)
    if pos is None:
        return CheckResult("lift", False, {"perceived": False}, message=f"{ctx['object_id']} not perceived ({src})")
    palm, _ = _palm(sensors, ctx)
    rise = float(pos[2] - _vec(ctx["object_before_w"])[2])
    prise = float(palm[2] - _vec(ctx["palm_before_w"])[2])
    lag = abs(prise - rise)
    ok = rise >= p["min_rise_cm"] / 100.0 and lag <= p["max_lag_cm"] / 100.0
    return CheckResult("lift", ok, {"object_rise_cm": _cm(rise), "palm_rise_cm": _cm(prise), "lag_cm": _cm(lag)},
                       message=f"object rose {_cm(rise)} cm, hand {_cm(prise)} cm (need >= {p['min_rise_cm']} cm, lag <= {p['max_lag_cm']} cm)")  # fmt: skip


def in_hand(sensors: Any, ctx: dict, p: dict) -> CheckResult:
    """C7: the object is still held (hand sensor) and near the palm (camera, when it sees the object).

    Example:
        >>> from agentic_humanoids.orchestrator.subtasks.sensors import FakeSensorSource
        >>> s = FakeSensorSource({"hand_force": {"attached": "c"}, "camera": {"pos": None}, "joint_encoders": {"palm_w": [0, 0, 1]}})
        >>> in_hand(s, {"object_id": "c"}, {"max_palm_object_cm": 12.0}).passed
        True
    """
    h = sensors.read("hand_force", side=ctx.get("side") or "right")
    held = h.get("attached") == ctx["object_id"]
    pos, src = _object(sensors, ctx)
    m: dict[str, Any] = {"held": held, "attached": h.get("attached")}
    ok, msg = held, ("object in the hand" if held else "object no longer in the hand")
    if pos is not None:
        palm, _ = _palm(sensors, ctx)
        d = float(np.linalg.norm(palm - pos))
        m["palm_object_cm"] = _cm(d)
        if d > p["max_palm_object_cm"] / 100.0:
            ok, msg = False, msg + f"; object {_cm(d)} cm from the palm (limit {p['max_palm_object_cm']} cm)"
    return CheckResult("in_hand", ok, m, message=msg)


def placed(sensors: Any, ctx: dict, p: dict) -> CheckResult:
    """C8: object centre inside the container's inner footprint (xy, shrunk by ``margin_cm``), below the rim, released.

    Example:
        >>> from agentic_humanoids.orchestrator.subtasks.sensors import FakeSensorSource
        >>> s = FakeSensorSource({"camera": {"pos": [0.3, -0.4, 0.05]}, "hand_force": {"attached": None},
        ...                       "container": {"inner_aabb": [[0.2, -0.5, 0.0], [0.4, -0.3, 0.15]]}})
        >>> placed(s, {"object_id": "c", "container_id": "b"}, {"margin_cm": 0.0}).passed
        True
    """
    h = sensors.read("hand_force", side=ctx.get("side") or "right")
    released = h.get("attached") != ctx["object_id"]
    box = sensors.read("container", container_id=ctx["container_id"]).get("inner_aabb")
    pos, src = _object(sensors, ctx)
    if pos is None or box is None:
        return CheckResult("placed", False, {"released": released, "perceived": pos is not None, "container_known": box is not None},
                           message=f"cannot verify: {'object not perceived (' + src + ')' if pos is None else 'container footprint unknown'}")  # fmt: skip
    lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
    mg = p.get("margin_cm", 0.0) / 100.0
    inside = bool(np.all(pos[:2] >= lo[:2] + mg) and np.all(pos[:2] <= hi[:2] - mg) and pos[2] <= hi[2])
    ctr = 0.5 * (lo[:2] + hi[:2])
    ok = inside and released
    return CheckResult("placed", ok, {"inside": inside, "released": released, "from_centre_cm": _cm(np.linalg.norm(pos[:2] - ctr)),
                                      "object_w": np.round(pos, 4).tolist()},
                       message=("inside the container" if inside else "outside the container footprint") + (", released" if released else ", still held"))  # fmt: skip


#: check name -> verifier
CHECKS: dict[str, Callable[[Any, dict, dict], CheckResult]] = {
    "target_fresh": target_fresh, "stance": stance, "approach_window": approach_window, "palm_to_target": palm_to_target,
    "contact": contact, "lift": lift, "in_hand": in_hand, "placed": placed}  # fmt: skip


def run_check(check_id: str, spec: Any, sensors: Any, ctx: dict, *, gt_sensors: Any = None, subtask: str = "") -> CheckResult:
    """Run one configured check on ``sensors``, grade it on ``gt_sensors`` (privileged). Never raises: a verifier that
    raises is a failed check with the exception in the message.

    Example:
        >>> from agentic_humanoids.orchestrator.subtasks.config import CheckSpec
        >>> from agentic_humanoids.orchestrator.subtasks.sensors import FakeSensorSource
        >>> spec = CheckSpec(check="target_fresh", sensors=["camera"], max_move_cm=2.0)
        >>> ctx = {"object_id": "c", "target_w": [0.5, 0, 0.9]}
        >>> r = run_check("target_fresh", spec, FakeSensorSource({"camera": {"pos": [0.5, 0, 0.9]}}), ctx,
        ...               gt_sensors=FakeSensorSource({"camera": {"pos": [0.5, 0.05, 0.9]}}))
        >>> r.passed, r.gt_passed, r.agree
        (True, False, False)
    """
    fn, params = CHECKS[spec.check], spec.params
    try:
        r = fn(sensors, ctx, params)
    except Exception as e:  # noqa: BLE001 - a verifier error is a failed check, never an exception across the API
        r = CheckResult(spec.check, False, {"error": type(e).__name__}, message=f"check error: {type(e).__name__}: {e}")
    if gt_sensors is not None:
        try:
            g = fn(gt_sensors, ctx, params)
            r.gt_passed, r.gt_measured = bool(g.passed), g.measured
        except Exception:  # noqa: BLE001
            r.gt_passed = None
    r.thresholds, r.sensors, r.check_id, r.subtask = dict(params), list(spec.sensors), check_id, subtask
    return r
