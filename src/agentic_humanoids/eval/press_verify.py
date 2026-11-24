"""Offline geometric press verification from telemetry (user requirement: a press counts only when the HAND pushes the cap).

The M4 sweeps ran with the legacy proximity detector (085: cap travel >= 5 mm for 3 consecutive 50 Hz steps AND the
nearest robot body to the cap is a hand link within 0.15 m). This module re-checks every run from what it recorded
(``<run>/orchestrator/telemetry.npz``: ``button_travel``, ``button_pos`` (cap rest-face centre), ``button_yaw``,
``hand_tip`` (left, right hand contact-patch markers); ``plan.json`` ``side``):

* a step is a **hand-contact step** when the cap is depressed by ``travel >= press_threshold_m`` AND the pressing hand's
  contact-patch marker is AT the depressed cap face: ``|depth - travel| <= depth_tol_m`` (depth = marker position past the
  rest face along the press direction) and ``lateral <= cap_radius_m + lateral_margin_m``;
* ``success_contact`` = the detector said pressed AND there are ``>= min_consecutive_steps`` consecutive hand-contact steps;
  ``unattributed_travel_steps`` counts depressed steps without the hand at the face (something else, or a slid hand).

It is a geometric proxy, not PhysX contact forces (none were recorded), and it only looks at the two hand markers: a cap
pushed by the forearm while the fingertips also touch it would still pass. Settings: ``configs/experiments/press_verify.yaml``.

Example:
    >>> import numpy as np, tempfile, json
    >>> d = Path(tempfile.mkdtemp()); (d / "orchestrator").mkdir()
    >>> tr = np.array([0, 0.006, 0.008, 0.009, 0.009, 0.0])
    >>> tip = np.zeros((6, 2, 3)); tip[:, 1] = [[0.45 + t - 0.005, -0.19, 1.0] for t in tr]; tip[:, 0] = [0.2, 0.3, 0.9]
    >>> np.savez(d / "orchestrator" / "telemetry.npz", button_travel=tr, hand_tip=tip, button_pos=np.array([0.45, -0.2, 1.0]),
    ...          button_yaw=np.array(0.0))
    >>> _ = (d / "orchestrator" / "plan.json").write_text(json.dumps({"side": "right"}))
    >>> v = verify_press(d, detector_success=True); v["success_contact"], v["contact_steps"], v["press_tip_lateral_mm"]
    (True, 4, 10.0)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np

from agentic_humanoids.common.config import ConfigModel, load_config

__all__ = ["PressVerifyCfg", "load_press_verify_config", "verify_press", "verify_rows", "max_run"]


class PressVerifyCfg(ConfigModel):
    """``configs/experiments/press_verify.yaml``.

    Example:
        >>> c = load_press_verify_config(); c.headline_success, c.min_consecutive_steps
        ('detector', 3)
    """

    headline_success: Literal["detector", "contact_verified"] = "detector"
    press_threshold_m: float = 0.005
    min_consecutive_steps: int = 3
    cap_radius_m: float = 0.04
    lateral_margin_m: float = 0.01
    depth_tol_m: float = 0.015
    force_threshold_n: float = 0.5      # press-contact stability: a press step "with force" (085 contact rule: >= 0.5 N)


def load_press_verify_config(name: str = "experiments/press_verify", overrides: list[str] | None = None) -> PressVerifyCfg:
    """Load the settings.

    Example:
        >>> load_press_verify_config(overrides=["depth_tol_m=0.02"]).depth_tol_m
        0.02
    """
    return load_config(name, overrides, model=PressVerifyCfg)  # type: ignore[return-value]


def max_run(mask: np.ndarray) -> int:
    """Longest run of consecutive True values.

    Example:
        >>> max_run(np.array([1, 1, 0, 1, 1, 1, 0], bool))
        3
    """
    best = cur = 0
    for m in np.asarray(mask, bool):
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def verify_press(run_dir: str | Path, detector_success: bool | None, cfg: PressVerifyCfg | None = None) -> dict[str, Any]:
    """Re-check one run (see module doc). Returns ``success_contact`` (``None`` = cannot be checked: the detector said pressed
    but there is no telemetry), ``contact_steps``, ``contact_run``, ``travel_steps``, ``unattributed_travel_steps``,
    ``press_tip_depth_err_mm`` / ``press_tip_lateral_mm`` (medians over the hand-contact steps, else over the depressed
    steps), ``verify_side`` and ``verify_reason``.

    Example:
        >>> verify_press("/nonexistent_run", detector_success=False)["success_contact"]
        False
        >>> verify_press("/nonexistent_run", detector_success=True)["verify_reason"]
        'no telemetry'
    """
    c = cfg or load_press_verify_config()
    rd = Path(run_dir)
    tel = rd / "orchestrator" / "telemetry.npz"
    out: dict[str, Any] = {"success_contact": None, "contact_steps": 0, "contact_run": 0, "travel_steps": 0, "unattributed_travel_steps": 0,
                           "press_tip_depth_err_mm": None, "press_tip_lateral_mm": None, "verify_side": None, "verify_reason": None}  # fmt: skip
    if not tel.exists():
        out["success_contact"] = False if detector_success is False else None
        out["verify_reason"] = "no telemetry"
        return out
    try:
        z = np.load(tel)
        tr = np.asarray(z["button_travel"], np.float64)
        tips = np.asarray(z["hand_tip"], np.float64)
        bp = np.asarray(z["button_pos"], np.float64).reshape(3)
        yaw = float(np.asarray(z["button_yaw"]))
    except (OSError, KeyError, ValueError) as e:
        out["success_contact"] = False if detector_success is False else None
        out["verify_reason"] = f"telemetry unreadable: {type(e).__name__}"
        return out
    d = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    deep = tr >= c.press_threshold_m
    out["travel_steps"] = int(deep.sum())

    def geo(i: int) -> tuple[np.ndarray, np.ndarray]:
        e = tips[:, i] - bp
        dep = e @ d
        return dep - tr, np.linalg.norm(e - np.outer(dep, d), axis=1)

    side = None
    try:
        side = json.loads((rd / "orchestrator" / "plan.json").read_text()).get("side")
    except (OSError, ValueError):
        side = None
    if side not in ("left", "right"):  # the hand whose marker is closer to the cap axis while it is depressed
        lat = [geo(i)[1][deep].mean() if deep.any() else np.inf for i in (0, 1)]
        side = ("left", "right")[int(np.argmin(lat))]
    out["verify_side"] = side
    derr, lat = geo(1 if side == "right" else 0)
    at_face = (np.abs(derr) <= c.depth_tol_m) & (lat <= c.cap_radius_m + c.lateral_margin_m)
    contact = deep & at_face
    out["contact_steps"] = int(contact.sum())
    out["contact_run"] = max_run(contact)
    out["unattributed_travel_steps"] = int((deep & ~at_face).sum())
    sel = contact if contact.any() else deep
    if sel.any():
        out["press_tip_depth_err_mm"] = round(1000.0 * float(np.median(derr[sel])), 2)
        out["press_tip_lateral_mm"] = round(1000.0 * float(np.median(lat[sel])), 2)
    ok_geo = out["contact_run"] >= c.min_consecutive_steps
    out["success_contact"] = bool(ok_geo and detector_success is not False)
    if detector_success is False:
        out["verify_reason"] = "detector: not pressed"
    elif not out["travel_steps"]:
        out["verify_reason"] = "no cap travel"
    elif not ok_geo:
        out["verify_reason"] = "cap depressed without the hand at the cap face"
    else:
        out["verify_reason"] = "hand at the depressed cap face"
    return out


def verify_rows(rows: list[dict], exp_dir: str | Path, cfg: PressVerifyCfg | None = None) -> list[dict]:
    """Add the :func:`verify_press` fields to every completed row (``run_status`` ok/error) and keep the detector's verdict as
    ``success_detector``. With ``headline_success: detector`` (default, amendment 2) ``success`` stays the detector's;
    with ``contact_verified`` it becomes ``success_contact`` (falling back to the detector when unverifiable);
    ``success_source`` says which.

    Example:
        >>> r = verify_rows([{"run_id": "x", "run_status": "ok", "success": False}], "/nonexistent")[0]
        >>> r["success"], r["success_detector"], r["success_source"]
        (False, False, 'detector')
        >>> cv = PressVerifyCfg(config_version=1, headline_success="contact_verified")
        >>> verify_rows([{"run_id": "x", "run_status": "ok", "success": False}], "/nonexistent", cv)[0]["success_source"]
        'contact_verified'
    """
    c = cfg or load_press_verify_config()
    ed = Path(exp_dir)
    out = []
    for row in rows:
        x = dict(row)
        if row.get("run_status") in ("ok", "error") and row.get("run_id"):
            v = verify_press(ed / str(row["run_id"]), row.get("success"), c)
            x.update(v)
            x["success_detector"] = row.get("success")
            if c.headline_success == "contact_verified":
                x["success"] = v["success_contact"] if v["success_contact"] is not None else row.get("success")
                x["success_source"] = "contact_verified" if v["success_contact"] is not None else "detector (unverifiable)"
            else:
                x["success_source"] = "detector"
        out.append(x)
    return out
