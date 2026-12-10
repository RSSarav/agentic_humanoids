"""Why an executed pick failed: one structured ``ErrorInfo`` per non-success pick, measured facts only.

``execute_pick_skill`` (:mod:`.execute`) returns ``TASK_FAILED`` when a pick ran to the end without PickDetector success.
That result carries :func:`pick_failure_error`: code ``TRACKING_FAULT`` (the executed motion did not produce the
detector's grasp + lift + hold; the same code ``orchestrator.wrist`` uses for a lost held object, and the code
``SkillToolEnv`` already reported for an error-less failed skill), stage ``execute``, a one-line message with the
measured numbers, and ``detail`` = flat scalars (``SkillToolEnv`` passes the scalars to the agent as
``data["error_detail"]``). No advice and no decision is added here: every value is a measurement of the run or a
threshold read from ``configs/sim/grasp.yaml`` / ``configs/sim/detectors.yaml``.

``detail.reason`` / ``detail.failed_phase``:

* ``no_attach`` / ``grasp``: the attachment grasp never held the target (``failure_mode`` ``grasp_window`` / ``tracking``
  / ``drift`` say which error term :func:`.execute.classify_failure` found larger);
* ``dropped`` / ``hold``: the PickDetector counted a drop: the object reached the detector's ``lift_m``, then fell
  below it while free (the detector counts a drop only after ``lift_m``, so this phase is always ``hold``);
* ``released`` / ``lift`` or ``hold``: attached, then not attached at the end of the pick, and no detector drop (e.g.
  lost below ``lift_m``): ``release_lift_m`` = its height above the pick-start height on the last attached step,
  measured from the executor's per-step attach state; ``lift`` = it never reached ``lift_m``, ``hold`` = it did;
* ``lift_short`` / ``lift`` or ``hold``: attached through the end of the pick, the detector's lift + hold not met.

``failure_mode`` stays :func:`.execute.classify_failure`'s label (``drop`` only for a detector drop, so a ``released``
pick has ``failure_mode`` ``lift_short``).

Example:
    >>> m = {"success": False, "attached": False, "dropped": False, "palm_obj_min_mm": 61.4, "palm_err_at_contact_mm": 85.6,
    ...      "attach_refused_region_steps": 80, "attach_refused_speed_steps": 0, "attach_refused_snap_steps": 0,
    ...      "drift_mm_at_grasp": 13.4, "max_lift_m": 0.0, "hold_time_s": 0.0}
    >>> facts = {"hand": "left", "object_x_rb_m": 0.285, "object_y_rb_m": 0.068, "failure_mode": "tracking",
    ...          **attach_limits("region", True)}
    >>> e = pick_failure_error("pick_side_table", "cube_blue", m, facts)
    >>> e.code.value, e.detail["reason"], e.detail["failed_phase"], e.detail["attach_refused_region_steps"]
    ('TRACKING_FAULT', 'no_attach', 'grasp', 80)
    >>> print(e.message)
    pick_side_table(cube_blue): no attach, left hand (region rule, face gap <= 25.0 mm); palm min 61.4 mm to object surface (not a region-rule test), 85.6 mm off grasp point at contact; refused window steps: region 80, speed 0, snap 0; object x 0.285 y 0.068 m (robot frame); pelvis drift at grasp 13.4 mm
"""

from __future__ import annotations

from typing import Any

from agentic_humanoids.common.errors import ErrorInfo, tracking_fault

__all__ = ["attach_limits", "failed_phase", "failure_reason", "pick_failure_error", "FAILURE_METRIC_KEYS"]

#: pick metrics copied into ``ErrorInfo.detail`` (when present in the result's metrics)
FAILURE_METRIC_KEYS = ("attached", "attached_other_object", "dropped", "released", "release_lift_m", "attached_at_end", "window_opened", "palm_obj_min_mm", "palm_err_at_contact_mm",
                       "palm_grasp_mm_at_grasp", "attach_refused_region_steps", "attach_refused_speed_steps",
                       "attach_refused_snap_steps", "hand_yaw_deg", "drift_mm_at_grasp", "drift_mm", "tracking_err_mm",
                       "obj_moved_before_attach_mm", "obj_tilt_before_attach_deg", "max_lift_m", "hold_time_s")  # fmt: skip


def attach_limits(attach_rule: str | None = None, snap: bool | None = None) -> dict[str, Any]:
    """The attach thresholds a pick was judged by, as flat scalars (``configs/sim/grasp.yaml`` with the pick's rule / snap,
    the same config ``set_grasp_side`` gives the simulator): ``surface`` compares the palm point's distance to the object
    surface with ``epsilon_m``; ``region`` needs the object centre inside ``region_palm_m`` (palm frame) and its near face
    within ``region_max_gap_m`` of the palm surface; both need a palm-object speed below ``max_rel_speed_mps``; with snap
    and ``snap_limit: refuse`` a weld whose snap exceeds ``max_snap_m`` / ``max_snap_deg`` is refused.

    Example:
        >>> attach_limits("surface", False)
        {'attach_rule': 'surface', 'attach_max_rel_speed_mps': 0.25, 'attach_epsilon_mm': 40.0}
        >>> a = attach_limits("region", True); a["attach_region_max_gap_mm"], a["attach_region_palm_mm"], a["attach_max_snap_mm"]
        (25.0, 'x 40..170, y 20..120, z -44..44', 50.0)
    """
    from agentic_humanoids.orchestrator.pick.runtime import grasp_config_for

    g = grasp_config_for(attach_rule, snap)
    out: dict[str, Any] = {"attach_rule": g.attach_rule, "attach_max_rel_speed_mps": g.max_rel_speed_mps}
    if g.attach_rule == "surface":
        out["attach_epsilon_mm"] = round(1000 * g.epsilon_m, 1)
    else:
        lo, hi = g.region_palm_m
        out["attach_region_palm_mm"] = ", ".join(f"{a} {1000 * lo[i]:.0f}..{1000 * hi[i]:.0f}" for i, a in enumerate("xyz"))
        out["attach_region_max_gap_mm"] = None if g.region_max_gap_m is None else round(1000 * g.region_max_gap_m, 1)
    if g.snap and g.snap_limit == "refuse":
        out["attach_max_snap_mm"] = None if g.max_snap_m is None else round(1000 * g.max_snap_m, 1)
        out["attach_max_snap_deg"] = g.max_snap_deg
    return out


def failure_reason(m: dict[str, Any]) -> str:
    """``no_attach`` | ``dropped`` | ``released`` | ``lift_short`` from a failed pick's metrics (``attached`` /
    ``dropped`` are the PickDetector's; ``released`` = attached, then not attached at the end of the pick, from the
    executor's per-step attach state).

    Example:
        >>> failure_reason({"attached": False}), failure_reason({"attached": True, "dropped": True, "released": True})
        ('no_attach', 'dropped')
        >>> failure_reason({"attached": True, "released": True}), failure_reason({"attached": True})
        ('released', 'lift_short')
    """
    if not m.get("attached"):
        return "no_attach"
    if m.get("dropped"):
        return "dropped"
    return "released" if m.get("released") else "lift_short"


def failed_phase(m: dict[str, Any], lifted: bool) -> str:
    """Phase of the pick that failed: ``grasp`` (never attached), ``lift`` (attached, the object never reached the
    detector's ``lift_m``), ``hold`` (it reached ``lift_m``, then fell, was released or was not held long enough).
    ``lifted`` = the PickDetector's ``first_lift_time_s`` is set (a detector drop implies it).

    Example:
        >>> failed_phase({"attached": False}, False), failed_phase({"attached": True}, False), failed_phase({"attached": True}, True)
        ('grasp', 'lift', 'hold')
    """
    if not m.get("attached"):
        return "grasp"
    return "hold" if lifted else "lift"


def _mm(v: Any) -> str:
    return "n/a" if v is None else f"{float(v):.1f} mm"


def _rule_text(f: dict[str, Any]) -> str:
    if f.get("attach_rule") == "surface":
        return f"surface rule, palm <= {_mm(f.get('attach_epsilon_mm'))} from surface"
    gap = f.get("attach_region_max_gap_mm")
    return "region rule" + ("" if gap is None else f", face gap <= {gap:.1f} mm")


def pick_failure_error(skill_id: str, object_id: str | None, m: dict[str, Any], facts: dict[str, Any]) -> ErrorInfo:
    """``TRACKING_FAULT`` for an executed pick without PickDetector success (module docstring).

    Args:
        skill_id / object_id: for the message prefix.
        m: the pick's metrics (``attached``, ``dropped``, ``palm_obj_min_mm``, ... ; keys of :data:`FAILURE_METRIC_KEYS`
            that are present are copied into ``detail``).
        facts: scalar context: ``hand``, ``object_x_rb_m`` / ``object_y_rb_m`` (object centre in the robot_base frame of
            the pick stance), ``failure_mode``, ``align_frac``, ``approach_in_reach``, :func:`attach_limits` keys,
            ``lift_required_m`` / ``hold_required_s`` (PickDetector thresholds) and ``lifted`` (bool, the object reached
            ``lift_required_m``). Non-scalar values are dropped.

    Example (a drop after the lift; then a release below the detector's lift_m):
        >>> m = {"attached": True, "dropped": True, "released": True, "release_lift_m": 0.12, "max_lift_m": 0.12, "hold_time_s": 0.3}
        >>> e = pick_failure_error("pick_side_table", "cube_red", m, {"hand": "right", "lifted": True, "lift_required_m": 0.1,
        ...                                                          "hold_required_s": 1.0, "failure_mode": "drop"})
        >>> e.detail["reason"], e.detail["failed_phase"], e.detail["dropped"], e.stage
        ('dropped', 'hold', True, 'execute')
        >>> print(e.message)
        pick_side_table(cube_red): attached to the right hand, then dropped at lift 0.120 m (hold phase); max lift 0.120 m, held 0.30 s (detector: lift >= 0.100 m held >= 1.00 s)
        >>> m = {"attached": True, "dropped": False, "released": True, "release_lift_m": 0.03, "max_lift_m": 0.031, "hold_time_s": 0.0}
        >>> e = pick_failure_error("pick_side_table", "cube_red", m, {"hand": "right", "lifted": False, "lift_required_m": 0.1,
        ...                                                          "hold_required_s": 1.0, "failure_mode": "lift_short"})
        >>> e.detail["reason"], e.detail["failed_phase"], e.detail["released"], e.detail["release_lift_m"]
        ('released', 'lift', True, 0.03)
        >>> print(e.message)
        pick_side_table(cube_red): attached to the right hand, then released at lift 0.030 m (lift phase; not attached at the end, no detector drop); max lift 0.031 m, held 0.00 s (detector: lift >= 0.100 m held >= 1.00 s)
    """
    reason = failure_reason(m)
    lifted = bool(facts.get("lifted"))
    phase = failed_phase(m, lifted)
    scal = (str, int, float, bool)
    detail: dict[str, Any] = {"reason": reason, "failed_phase": phase, "object_id": object_id}
    detail |= {k: v for k, v in facts.items() if k != "lifted" and (v is None or isinstance(v, scal))}
    detail |= {k: m[k] for k in FAILURE_METRIC_KEYS if k in m and (m[k] is None or isinstance(m[k], scal))}
    for k, nd in (("max_lift_m", 4), ("hold_time_s", 3), ("release_lift_m", 4)):  # the detector's raw floats, rounded for the reader
        if isinstance(detail.get(k), float):
            detail[k] = round(detail[k], nd)
    hand = facts.get("hand") or "?"
    head = f"{skill_id}({object_id})" if object_id else skill_id
    if reason == "no_attach":
        ref = [int(m.get(f"attach_refused_{k}_steps") or 0) for k in ("region", "speed", "snap")]
        parts = [f"no attach, {hand} hand ({_rule_text(facts)})"]
        if m.get("window_opened") is False:
            parts.append("grasp window never opened")
        # the region rule never compares the palm-surface distance (it tests the object centre in the palm box + face gap)
        tested = "" if facts.get("attach_rule") == "surface" else " (not a region-rule test)"
        parts.append(f"palm min {_mm(m.get('palm_obj_min_mm'))} to object surface{tested}, {_mm(m.get('palm_err_at_contact_mm'))} off grasp point at contact")
        parts.append(f"refused window steps: region {ref[0]}, speed {ref[1]}, snap {ref[2]}")
        if m.get("attached_other_object"):
            parts.append("another object attached")
        x, y = facts.get("object_x_rb_m"), facts.get("object_y_rb_m")
        if x is not None and y is not None:
            parts.append(f"object x {x:.3f} y {y:.3f} m (robot frame)")
        if m.get("drift_mm_at_grasp") is not None:
            parts.append(f"pelvis drift at grasp {_mm(m['drift_mm_at_grasp'])}")
        msg = "; ".join(parts)
    else:
        rl = m.get("release_lift_m")
        at = "" if rl is None else f" at lift {float(rl):.3f} m"
        what = {"dropped": f"then dropped{at} ({phase} phase)",
                "released": f"then released{at} ({phase} phase; not attached at the end, no detector drop)",
                }.get(reason, f"still attached at the end, lift + hold not met ({phase} phase)")
        lift, hold = m.get("max_lift_m"), m.get("hold_time_s")
        msg = (f"attached to the {hand} hand, {what}; max lift {'n/a' if lift is None else f'{float(lift):.3f} m'}, held "
               f"{'n/a' if hold is None else f'{float(hold):.2f} s'}")
        lr, hr = facts.get("lift_required_m"), facts.get("hold_required_s")
        if lr is not None and hr is not None:
            msg += f" (detector: lift >= {float(lr):.3f} m held >= {float(hr):.2f} s)"
    return tracking_fault(f"{head}: {msg}", stage="execute", detail=detail)
