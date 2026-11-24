"""Offline analysis of a recorded sim run: detector replay + per-clip open-loop metrics (issue 060.1).

Input is ``runs/sim/<run>/<motion_key>/telemetry.npz`` (keys: t, q_ref, q, root_pos, root_quat,
bodies_pos, bodies_quat, ref_bodies_pos, ref_bodies_quat, button_travel, button_pos, valid, frame,
joint_names, body_names, cmd_body_names ...) and the clip's ``targets.json`` entry. Positions are in the
motion's world frame (env-local; env origin removed). Pure numpy, runs in any env.

Metrics (all from simulator state, never from the reference):
  * pressed / first_press_step / max_travel_m / activating_body: :class:`ButtonDetector` replay. Contact rule (085
    amended, default): with recorded cap-sensor columns (``cap_*``) the detector's contact rule decides; without them
    ``pressed`` = legacy replay AND the offline geometric verifier (``contact_offline.verify_press_offline``: the Dex3
    hulls at the recorded wrist pose reach the moved cap face for 3 steps); ``press_rule`` says which (``contact`` |
    ``offline_geometric`` | ``legacy`` | ``proximity_fallback_no_contact_data`` when the verifier cannot run),
    ``pressed_legacy`` keeps the 085 proximity verdict, ``activating_link`` / ``contact_verified_offline`` the evidence;
  * min_hand_dist_m: min over steps of the distance from the hand's contact point (rigid on the wrist) to the
    button's rest-face centre;
  * hand_world_err_m: |robot hand contact point - reference hand contact point| at the contact frame
    (world frame; the open-loop drift-dominated number);
  * hand_pelvis_rel_err_m: same error after subtracting each pelvis (joint-tracking-only error);
  * pelvis_drift_m: |robot pelvis xy - reference pelvis xy| at the contact frame (+ max over the run);
  * hand_to_button_at_contact_m: robot hand contact point to the button face at the contact frame;
  * eval contract fields: button_normal_w (unit, toward the robot), commanded_penetration_mm (the
    ``penetration_m`` the button was placed with, from ``targets.json``; None when the target does not record it),
    unintended_contacts (steps over threshold attributed to a non-hand body).

Example:
    >>> tel = synthetic_telemetry()
    >>> r = analyze_run(tel, synthetic_target())
    >>> bool(r["pressed"]), round(r["pelvis_drift_m"], 3), r["press_rule"]
    (True, 0.0, 'proximity_fallback_no_contact_data')
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .cap_contact import contacts_from_arrays
from .config import ButtonSceneConfig, DetectorConfig
from .detector import ButtonDetector, SimState
from .placement import quat_wxyz_to_matrix


def _pose(tel, bodies: str, names: str, link: str):
    i = [str(n) for n in tel[names]].index(link)
    return tel[bodies][:, i]


def analyze_run(tel: dict, target: dict, det_cfg: DetectorConfig | None = None) -> dict:
    """Compute the open-loop metrics for one clip.

    Args:
        tel: mapping/NpzFile with the telemetry arrays (see module docstring).
        target: the clip's entry from ``targets.json`` (needs side, contact_frame, contact_point,
            wrist_pos, wrist_quat_wxyz).
        det_cfg: detector config (defaults).

    Returns:
        dict with keys pressed (contact rule, see module docstring), press_rule, pressed_legacy, activating_link,
        contact_verified_offline, first_press_step, max_travel_m, activating_body, min_hand_dist_m,
        hand_world_err_m, hand_pelvis_rel_err_m, pelvis_drift_m, pelvis_drift_max_m,
        hand_to_button_at_contact_m, reached_contact (bool), terminated (bool), n_valid_steps,
        steps_to_contact (int or None), button_normal_w, commanded_penetration_mm, unintended_contacts.

    Example:
        >>> r = analyze_run(synthetic_telemetry(), synthetic_target()); sorted(r)[:3]
        ['activating_body', 'activating_link', 'button_normal_w']
        >>> r["commanded_penetration_mm"], analyze_run(synthetic_telemetry(), synthetic_target(0.02))["commanded_penetration_mm"]
        (None, 20.0)
    """
    valid = np.asarray(tel["valid"], dtype=bool)
    side = target["side"]
    wrist = f"{side}_wrist_yaw_link"
    wp, wq = _pose(tel, "bodies_pos", "body_names", wrist), _pose(tel, "bodies_quat", "body_names", wrist)
    rwp = _pose(tel, "ref_bodies_pos", "cmd_body_names", wrist)
    rwq = _pose(tel, "ref_bodies_quat", "cmd_body_names", wrist)
    # contact point rigid in the wrist_yaw frame (from the placement-time FK pose)
    Rw0 = quat_wxyz_to_matrix(np.asarray(target["wrist_quat_wxyz"]))
    c_wrist = Rw0.T @ (np.asarray(target["contact_point"]) - np.asarray(target["wrist_pos"]))

    def marker(pos, quat):
        R = np.stack([quat_wxyz_to_matrix(q) for q in quat])
        return pos + R @ c_wrist

    mk, ref_mk = marker(wp, wq), marker(rwp, rwq)
    pelvis = np.asarray(tel["root_pos"])
    ref_pelvis = _pose(tel, "ref_bodies_pos", "cmd_body_names", "pelvis")
    btn = np.asarray(tel["button_pos"], dtype=np.float64)
    yaw = float(np.asarray(tel.get("button_yaw", target.get("wall_yaw", 0.0))))

    cfg = (det_cfg or DetectorConfig()).model_copy(update={"live_contact": False})  # offline replay: never the live sim
    det = ButtonDetector(cfg)
    names = [str(n) for n in tel["body_names"]]
    contacts = contacts_from_arrays(tel) if "cap_hand_force_n" in tel else None  # recorded cap-sensor columns
    for s in np.nonzero(valid)[0]:
        det.update(SimState(step=int(s), button_travel=float(tel["button_travel"][s]), button_pos=btn,
                            body_names=names, body_pos=np.asarray(tel["bodies_pos"][s], dtype=np.float64),
                            extra_points={"hand_contact_point": mk[s]}, extra_owner={"hand_contact_point": wrist},
                            contact=contacts[s] if contacts else None))  # fmt: skip
    res = det.result()
    pressed, rule, off = res["success"], res["rule"], None
    if rule == "proximity_fallback_no_contact_data":  # no sensor data: the contact rule is checked geometrically
        try:
            from .contact_offline import verify_press_offline

            radius = (ButtonSceneConfig(**json.loads(str(tel["scene_json"]))) if "scene_json" in tel
                      else ButtonSceneConfig.from_yaml()).button.radius_m  # fmt: skip
            off = verify_press_offline(tel, cfg, radius, check_non_hand=False)
            pressed, rule = bool(res["success_legacy"] and off["contact_verified_offline"]), "offline_geometric"
        except Exception:  # noqa: BLE001 - telemetry without both wrist poses: keep the flagged legacy fallback
            off = None

    frames = np.asarray(tel["frame"])
    cands = np.nonzero(valid & (frames >= target["contact_frame"]))[0]
    out = {
        "pressed": pressed, "press_rule": rule, "pressed_legacy": res["success_legacy"],
        "activating_link": res["activating_link"] or (off or {}).get("activating_link", ""),
        "contact_verified_offline": None if off is None else off["contact_verified_offline"],
        "first_press_step": res["first_activation_step"],
        "max_travel_m": res["max_depression_m"], "activating_body": res["activating_body"],
        "min_hand_dist_m": res["min_hand_button_dist_m"], "n_valid_steps": int(valid.sum()),
        "terminated": bool(np.asarray(tel["terminated"]).any()), "reached_contact": bool(len(cands)),
        "hand_world_err_m": None, "hand_pelvis_rel_err_m": None, "pelvis_drift_m": None,
        "pelvis_drift_max_m": float(np.linalg.norm((pelvis - ref_pelvis)[valid][:, :2], axis=1).max())
        if valid.any() else None,
        "hand_to_button_at_contact_m": None, "steps_to_contact": None,
        "button_normal_w": [-float(np.cos(yaw)), -float(np.sin(yaw)), 0.0],
        "commanded_penetration_mm": None if target.get("penetration_m") is None
        else 1000.0 * float(target["penetration_m"]),
        "unintended_contacts": int(res["non_hand_activation_steps"]),
    }
    if len(cands):
        s = int(cands[0])
        out["steps_to_contact"] = s
        out["hand_world_err_m"] = float(np.linalg.norm(mk[s] - ref_mk[s]))
        out["hand_pelvis_rel_err_m"] = float(np.linalg.norm((mk[s] - pelvis[s]) - (ref_mk[s] - ref_pelvis[s])))
        out["pelvis_drift_m"] = float(np.linalg.norm((pelvis[s] - ref_pelvis[s])[:2]))
        out["hand_to_button_at_contact_m"] = float(np.linalg.norm(mk[s] - btn))
    return out


def analyze_dir(run_dir: str | Path, targets_json: str | Path, det_cfg: DetectorConfig | None = None) -> dict:
    """Analyze every ``<run_dir>/<motion_key>/telemetry.npz``; returns {motion_key: metrics}.

    Example (needs the open-loop run outputs; run by ``tests/unit/test_sim_doctest_data.py``):
        >>> from agentic_humanoids.sim.paths import resolve
        >>> r = analyze_dir(resolve("runs/sim/open_loop_v1"), resolve("runs/sim/clips_v1/targets.json"))  # doctest: +SKIP
        >>> sorted(r)[:2], r["bp_0"]["pressed"], r["bp_0"]["commanded_penetration_mm"]  # doctest: +SKIP
        (['bp_0', 'bp_10'], False, None)
    """
    targets = json.load(open(targets_json))
    out = {}
    for key, t in targets.items():
        p = Path(run_dir) / key / "telemetry.npz"
        if p.exists():
            out[key] = analyze_run(dict(np.load(p, allow_pickle=False)), t, det_cfg)
    return out


def synthetic_target(penetration_m: float | None = None) -> dict:
    """A tiny valid target dict for doctests (right hand, contact frame 5; ``penetration_m`` only when given).

    Example:
        >>> synthetic_target()["side"], synthetic_target(0.015)["penetration_m"]
        ('right', 0.015)
    """
    t = {"side": "right", "contact_frame": 5, "contact_point": [0.1, 0.0, 1.0],
         "wrist_pos": [0.0, 0.0, 1.0], "wrist_quat_wxyz": [1.0, 0.0, 0.0, 0.0]}
    if penetration_m is not None:
        t["penetration_m"] = penetration_m
    return t


def synthetic_telemetry(T: int = 10, press: bool = True) -> dict:
    """Synthetic perfect-tracking telemetry (robot == reference) pressing a button at (0.1, 0, 1).

    Example:
        >>> synthetic_telemetry(T=4)["bodies_pos"].shape
        (4, 3, 3)
    """
    names = np.array(["pelvis", "right_wrist_yaw_link", "torso_link"])
    pos = np.zeros((T, 3, 3))
    pos[:, 0] = [0, 0, 0.8]
    pos[:, 1] = [0.0, 0.0, 1.0]
    pos[:, 2] = [-0.3, 0, 1.0]
    quat = np.tile(np.array([1.0, 0, 0, 0]), (T, 3, 1))
    travel = np.zeros(T)
    if press:
        travel[4:] = 0.008
    return {
        "valid": np.ones(T, bool), "terminated": np.zeros(T, bool), "frame": np.arange(T),
        "body_names": names, "bodies_pos": pos, "bodies_quat": quat, "cmd_body_names": names,
        "ref_bodies_pos": pos.copy(), "ref_bodies_quat": quat.copy(), "root_pos": pos[:, 0].copy(),
        "button_travel": travel, "button_pos": np.array([0.1, 0.0, 1.0]),
    }
