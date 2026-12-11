"""The solid press target of the ``press_point`` sim bench: what ``scripts/real/sim/press_scene.py`` builds
(:func:`scene_spec`), where it is put for a trial (:func:`placement`), and the score of one press from the sim's
contact log (:func:`load_press_log`, :func:`score_press`).

The button is a cap plate on a spring in front of a fixed housing (``press_point.sim``); the hands are boxes of the
mounted Inspire hand's size in pose ``press_point.sim.hand_pose`` (``configs/real/inspire_hand_model.yaml``). A press
is scored from contacts, not from the planned path:

* ``touched``: the pressing hand's box met the cap; ``err_face_m``: the centre of that box's front face relative to the
  press point at that moment, in the face plane ([+left, +up] seen from the robot); ``err_m`` its length.
* ``valid``: that was the first contact of the trial (nothing met the housing, the table or the cap before);
  ``collisions``: every other contact (part, by, when, force).
* ``pressed``: the cap travelled at least ``pressed_fraction`` of its stroke; ``travel_max_m``, ``peak_force_n``.

Example:
    >>> from agentic_humanoids.real.config import load_real_config
    >>> cfg = load_real_config()
    >>> s = scene_spec(cfg)
    >>> sorted(s), s["button"]["travel_m"], [round(v, 3) for v in s["hands"]["right_wrist_yaw_link"]["box_max_m"]]
    (['button', 'contact_min_n', 'hands', 'table'], 0.015, [0.206, 0.047, 0.039])
    >>> placement((np.zeros(3), 0.0), [0.33, -0.15, 0.97], cfg, table_z=0.90, table_edge_dx=0.05)
    {'button': {'pos': [0.33, -0.15, 0.97], 'yaw': 0.0}, 'table': {'pos': [0.28, -0.15, 0.9], 'yaw': 0.0}}
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.real.config import RealConfig

__all__ = ["scene_spec", "placement", "load_press_log", "score_press"]

_PARTS = ("cap", "housing", "table")


def scene_spec(cfg: RealConfig) -> dict[str, Any]:
    """The JSON ``headless_sim.py --press-scene`` reads: button, table and one hand box per wrist."""
    from agentic_humanoids.real.hand_model import load_hand_model

    sc, hm = cfg.press_point.sim, load_hand_model()
    hands = {h.wrist_link: {"box_min_m": list(h.poses[sc.hand_pose].box_min_m), "box_max_m": list(h.poses[sc.hand_pose].box_max_m)}
             for h in hm.hands.values()}  # fmt: skip
    return {"button": {"size_m": list(cfg.press_point.button_extents_m), "cap_m": sc.cap_m, "travel_m": sc.travel_m,
                       "stiffness_n_m": sc.stiffness_n_m, "preload_n": sc.preload_n, "damping_ns_m": sc.damping_ns_m,
                       "cap_mass_kg": sc.cap_mass_kg},
            "table": {"size_m": list(cfg.viewer.table_size_m), "thickness_m": sc.table_thickness_m},
            "hands": hands, "contact_min_n": sc.contact_min_n}  # fmt: skip


def placement(frame: tuple[Any, float], point: Any, cfg: RealConfig, yaw_rad: float = 0.0, table_z: float | None = None,
              table_edge_dx: float | None = None) -> dict[str, Any]:  # fmt: skip
    """World poses of the button (origin = the press point, x into the face) and of the table (origin = middle of its
    near edge, or None) for a point given in the motion ``frame`` (origin, yaw). ``table_edge_dx``: the edge that far in
    front of the point (None: ``executor.approach.table_edge_x_m`` of the frame, as the planner assumes)."""
    o, fy = np.asarray(frame[0], float), float(frame[1])
    c, s = np.cos(fy), np.sin(fy)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    p = np.asarray(point, float)
    out: dict[str, Any] = {"button": {"pos": np.round(o + R @ p, 4).tolist(), "yaw": round(fy + float(yaw_rad), 5)}, "table": None}
    if table_z is not None:
        ex = cfg.executor.approach.table_edge_x_m if table_edge_dx is None else float(p[0] - table_edge_dx)
        out["table"] = {"pos": np.round(o + R @ np.array([ex, p[1], float(table_z)]), 4).tolist(), "yaw": round(fy, 5)}
    return out


def load_press_log(path: str | Path, t0: float, t1: float) -> dict[str, Any]:
    """Rows of ``press_scene.py``'s CSV with ``t0 <= wall_s <= t1``: ``wall``, ``travel``, ``force`` / ``by`` per part
    (cap, housing, table) and the two hands' front-face centres ``front`` (world)."""
    rows = []
    with open(path) as f:
        for r in csv.reader(f):
            if len(r) == 15 and r[0][:1].isdigit() and t0 <= float(r[0]) <= t1:
                rows.append(r)
    col = lambda i: np.array([float(r[i]) for r in rows])  # noqa: E731
    return {"wall": col(0), "travel": col(2), "force": {p: col(3 + 2 * i) for i, p in enumerate(_PARTS)},
            "by": {p: [r[4 + 2 * i] for r in rows] for i, p in enumerate(_PARTS)},
            "front": {"right": np.array([[float(v) for v in r[9:12]] for r in rows]).reshape(-1, 3),
                      "left": np.array([[float(v) for v in r[12:15]] for r in rows]).reshape(-1, 3)}}  # fmt: skip


def score_press(log: dict[str, Any], side: str, button: dict[str, Any], cfg: RealConfig, t_send: float = 0.0) -> dict[str, Any]:
    """Score one press (module doc) from a :func:`load_press_log` dict. ``button``: its world pose from :func:`placement`.

    Example (the right hand meets the cap 1 cm right of the point, 2 N, and pushes it 12 mm in):
        >>> from agentic_humanoids.real.config import load_real_config
        >>> n = 5
        >>> log = {"wall": np.arange(n) * 0.02, "travel": np.array([0, 0, 0.004, 0.012, 0.012]),
        ...        "force": {"cap": np.array([0, 0, 2.0, 4.0, 4.0]), "housing": np.zeros(n), "table": np.zeros(n)},
        ...        "by": {"cap": ["", "", "press_hand_right", "press_hand_right", "press_hand_right"], "housing": [""] * n, "table": [""] * n},
        ...        "front": {"right": np.tile([0.30, -0.16, 0.95], (n, 1)), "left": np.zeros((n, 3))}}
        >>> r = score_press(log, "right", {"pos": [0.30, -0.15, 0.95], "yaw": 0.0}, load_real_config())
        >>> r["touched"], r["valid"], r["pressed"], r["err_face_m"], r["travel_max_m"], r["peak_force_n"], r["collisions"]
        (True, True, True, [-0.01, 0.0], 0.012, 4.0, [])
    """
    sc = cfg.press_point.sim
    hand = f"press_hand_{side}"
    events = []  # first row of every (part, by) contact
    for part in _PARTS:
        seen: set[str] = set()
        for i, by in enumerate(log["by"][part]):
            if by and by not in seen:
                seen.add(by)
                events.append({"part": part, "by": by, "t_s": round(float(log["wall"][i] - t_send), 3), "i": i,
                               "peak_n": round(float(max(f for f, b in zip(log["force"][part], log["by"][part]) if b == by)), 1)})  # fmt: skip
    events.sort(key=lambda e: e["i"])
    touch = next((e for e in events if e["part"] == "cap" and e["by"] == hand), None)
    out: dict[str, Any] = {"touched": touch is not None, "valid": False, "t_touch_s": None, "err_face_m": None, "err_m": None,
                           "travel_max_m": round(float(log["travel"].max()), 4) if len(log["travel"]) else 0.0,
                           "peak_force_n": round(float(log["force"]["cap"].max()), 1) if len(log["wall"]) else 0.0}  # fmt: skip
    out["pressed"] = bool(out["travel_max_m"] >= sc.pressed_fraction * sc.travel_m)
    other = [e for e in events if e is not touch]
    if touch is not None:
        y = float(button["yaw"])
        left = np.array([-np.sin(y), np.cos(y), 0.0])
        d = log["front"][side][touch["i"]] - np.asarray(button["pos"], float)
        e = [round(float(d @ left), 4), round(float(d[2]), 4)]
        out.update(valid=not any(o["i"] < touch["i"] for o in other), t_touch_s=touch["t_s"], err_face_m=e,
                   err_m=round(float(np.hypot(*e)), 4))  # fmt: skip
    out["collisions"] = [{k: v for k, v in o.items() if k != "i"} | {"before_touch": touch is None or o["i"] < touch["i"]} for o in other]
    return out
