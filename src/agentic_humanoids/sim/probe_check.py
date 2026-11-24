"""Verification of the button scene from a recorded probe run (issues 064 + 085 sim tests).

A probe run (``sonic_runner`` mode=probe) holds a standing robot, leaves the button alone for ``settle``
control steps (gravity-only check), then pushes a kinematic cube into the cap, holds, and retracts.
:func:`check_probe_run` turns the telemetry into pass/fail numbers:

  * ``gravity_max_travel_m``: max depression during the settle phase (must be < threshold; spec: no
    activation from gravity alone over 10 s),
  * ``press_max_travel_m``: max depression while pushed (must be >= threshold),
  * ``return_time_s``: time from the probe leaving contact until the cap is back below 10 % of the
    threshold (spec: < 0.5 s),
  * detector verdicts: probe configured as a "hand" -> pressed True; same trace attributed to the torso -> False.

Example:
    >>> import numpy as np
    >>> T = 900; travel = np.zeros(T); front = np.full(T, -0.25); travel[560:640] = 0.009; front[560:630] = 0.009
    >>> r = check_probe_run({"button_travel": travel, "probe_front": front, "valid": np.ones(T, bool),
    ...                      "button_pos": np.zeros(3), "button_yaw": 0.0}, settle=500)
    >>> r["gravity_max_travel_m"], round(r["press_max_travel_m"], 3), r["passed"]
    (0.0, 0.009, True)
"""

from __future__ import annotations

import numpy as np

from .config import DetectorConfig
from .detector import ButtonDetector, SimState


def check_probe_run(tel: dict, settle: int = 500, cfg: DetectorConfig | None = None) -> dict:
    """Evaluate one env of a probe run. See module docstring.

    Args:
        tel: telemetry mapping (button_travel (T,), probe_front (T,), valid (T,), button_pos (3,), button_yaw).
        settle: number of control steps with the probe parked.
        cfg: detector config.

    Returns:
        dict of numbers + booleans ``gravity_ok, press_ok, return_ok, detector_probe_ok, detector_torso_ok, passed``.

    Example:
        >>> T = 900; tr = np.zeros(T); fr = np.full(T, -0.25); tr[560:640] = 0.009; fr[560:630] = 0.009
        >>> check_probe_run({'button_travel': tr, 'probe_front': fr, 'valid': np.ones(T, bool), 'button_pos': np.zeros(3), 'button_yaw': 0.0})['passed']
        True
    """
    cfg = cfg or DetectorConfig()
    tr, front = np.asarray(tel["button_travel"], dtype=np.float64), np.asarray(tel["probe_front"], dtype=np.float64)
    thr = cfg.press_threshold_m
    grav = float(np.abs(tr[:settle]).max())
    after = np.nonzero(front[settle:] >= 0.0)[0]
    out = {"gravity_max_travel_m": grav, "press_max_travel_m": float(tr[settle:].max())}
    t_leave = None
    if len(after):
        pressed_idx = settle + after
        t_leave = int(pressed_idx[-1]) + 1  # first step with the probe front behind the rest face
        back = np.nonzero(tr[t_leave:] < 0.1 * thr)[0]
        out["return_time_s"] = float(back[0] * 0.02) if len(back) else None
    else:
        out["return_time_s"] = None
    btn = np.asarray(tel["button_pos"], dtype=np.float64)
    yaw = float(tel["button_yaw"])
    n = np.array([np.cos(yaw), np.sin(yaw), 0.0])

    def run(patterns, name):
        d = ButtonDetector(DetectorConfig(**{**cfg.model_dump(), "hand_link_patterns": patterns, "live_contact": False}))
        for k in range(len(tr)):
            if not bool(tel["valid"][k]):
                continue
            pos = btn + n * (front[k] - 0.05)  # probe centre
            st = d.update(SimState(k, float(tr[k]), btn, [name], pos[None]))
        return st.pressed

    out["detector_probe_ok"] = run(["probe"], "probe") is True       # probe treated as a hand
    out["detector_torso_ok"] = run(["*_wrist_yaw_link"], "torso_link") is False  # same trace, torso: no success
    out["gravity_ok"] = grav < thr
    out["press_ok"] = out["press_max_travel_m"] >= thr
    out["return_ok"] = out["return_time_s"] is not None and out["return_time_s"] < 0.5
    out["passed"] = bool(all(out[k] for k in ("gravity_ok", "press_ok", "return_ok", "detector_probe_ok", "detector_torso_ok")))
    return out
