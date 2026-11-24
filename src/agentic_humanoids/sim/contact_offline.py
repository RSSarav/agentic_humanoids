"""Offline (geometric) press verification for recorded runs that have no contact-sensor data.

Method (the one behind ``runs/demo/contact_check/analysis.json``): the Dex3 hand of SONIC's Isaac asset is rigid
(fixed fingers merged into ``*_wrist_yaw_link``), so its collision hulls (``dex3_hulls.py``) are placed at the recorded
wrist pose of every step. The cap face sits ``travel`` past its rest face, so whatever pushes it must reach that deep
inside the cap footprint (radius ``R`` around the press axis). A step is **hand-contact verified** when

    travel >= press_threshold   and   max_link depth_in_footprint >= travel - offline_depth_tol_m

and the run is ``contact_verified_offline`` when >= ``min_consecutive_steps`` consecutive control steps are verified
(the same N as the detector). Optionally (``check_non_hand``, needs mujoco) every non-hand robot body (MuJoCo FK of the
recorded ``q`` / root on the render MJCF, hand bodies excluded) is tested the same way; a step where a non-hand body
also reaches the cap face is not counted.

Reported depth numbers per run: ``first_verified_step``, ``activating_link``, ``depth_mm`` / ``travel_mm`` at that step,
``max_gap_mm`` (largest ``travel - hand depth`` over the threshold steps: > tol = the hand did not reach the moved cap
face there), ``min_gap_mm``, per-link deepest depth, and ``n_over_threshold`` / ``n_verified``.

Example (synthetic: a right hand whose index fingertip reaches 6 mm past the rest face while the cap travels 6 mm):
    >>> import numpy as np
    >>> T = 6; face = np.array([0.6, -0.2, 1.0])
    >>> wp = np.zeros((T, 2, 3)); wp[:, 1] = face - [0.217 - 0.006, -0.005, 0.028]; wp[:, 0] = [0, 0.3, 0.8]
    >>> wq = np.tile([1.0, 0, 0, 0], (T, 2, 1))
    >>> tel = {"step": np.arange(T), "button_travel": np.array([0, 0.006, 0.006, 0.006, 0.006, 0]),
    ...        "button_pos": face, "button_yaw": 0.0, "wrist_pos": wp, "wrist_quat": wq}
    >>> r = verify_press_offline(tel, check_non_hand=False)
    >>> r["contact_verified_offline"], r["activating_link"], r["first_verified_step"], r["depth_mm"]
    (True, 'right_hand_index_1_link', 1, 5.96)
    >>> wp[:, 1] -= [0.02, 0, 0]          # hand 20 mm short: the same travel cannot be the hand's
    >>> r = verify_press_offline(tel | {"wrist_pos": wp}, check_non_hand=False)
    >>> r["contact_verified_offline"], r["max_gap_mm"]
    (False, 20.04)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ButtonSceneConfig, DetectorConfig
from .dex3_hulls import HAND_BODIES, load_link_hulls
from .placement import quat_wxyz_to_matrix


@dataclass
class PressTrace:
    """Telemetry normalised for the verifier (env-local world frame, wxyz).

    Attributes:
        step: (T,) control step ids.
        travel: (T,) cap depression (m).
        face: (T, 3) rest-face centre.
        axis: (T, 3) unit press direction (into the wall).
        wrist_pos: (T, 2, 3) [left, right] ``*_wrist_yaw_link`` positions.
        wrist_quat: (T, 2, 4) their orientations.
        q, root_pos, root_quat: optional robot state for the non-hand check (MuJoCo joint order).
        legacy_pressed: optional (T,) per-step detector flag recorded by the run.

    Example:
        >>> PressTrace(np.arange(2), np.zeros(2), np.zeros((2, 3)), np.tile([1.0, 0, 0], (2, 1)),
        ...            np.zeros((2, 2, 3)), np.tile([1.0, 0, 0, 0], (2, 2, 1))).travel.shape
        (2,)
    """

    step: np.ndarray
    travel: np.ndarray
    face: np.ndarray
    axis: np.ndarray
    wrist_pos: np.ndarray
    wrist_quat: np.ndarray
    q: np.ndarray | None = None
    root_pos: np.ndarray | None = None
    root_quat: np.ndarray | None = None
    legacy_pressed: np.ndarray | None = None


def trace_from_telemetry(tel) -> PressTrace:
    """Normalise an orchestrator (``wrist_pos/wrist_quat``) or ``sim.sonic_runner`` (``bodies_pos/bodies_quat`` +
    ``body_names``, ``valid``) telemetry mapping.

    Example:
        >>> t = trace_from_telemetry({"button_travel": np.zeros(3), "button_pos": np.zeros(3), "button_yaw": np.pi / 2,
        ...                           "wrist_pos": np.zeros((3, 2, 3)), "wrist_quat": np.tile([1.0, 0, 0, 0], (3, 2, 1))})
        >>> t.step.tolist(), np.round(t.axis[0], 3).tolist()
        ([0, 1, 2], [0.0, 1.0, 0.0])
    """
    travel = np.maximum(np.asarray(tel["button_travel"], float).reshape(-1), 0.0)
    T = len(travel)
    if "wrist_pos" in tel:
        wp, wq = np.asarray(tel["wrist_pos"], float), np.asarray(tel["wrist_quat"], float)
    else:
        names = [str(n) for n in tel["body_names"]]
        idx = [names.index(b) for b in HAND_BODIES]
        wp, wq = np.asarray(tel["bodies_pos"], float)[:, idx], np.asarray(tel["bodies_quat"], float)[:, idx]
    step = np.asarray(tel["step"], int) if "step" in tel else np.arange(T)
    if "button_pose" in tel:  # tracker telemetry: per-step pose (xyz + wxyz)
        bp = np.asarray(tel["button_pose"], float)
        face, axis = bp[:, :3], np.stack([quat_wxyz_to_matrix(q)[:, 0] for q in bp[:, 3:7]])
    else:
        yaw = float(np.asarray(tel.get("button_yaw", 0.0)))
        face = np.tile(np.asarray(tel["button_pos"], float).reshape(3), (T, 1))
        axis = np.tile([np.cos(yaw), np.sin(yaw), 0.0], (T, 1))
    keep = np.asarray(tel["valid"], bool) if "valid" in tel else np.ones(T, bool)
    opt = {k: (np.asarray(tel[k], float)[keep] if k in tel else None) for k in ("q", "root_pos", "root_quat")}
    lp = np.asarray(tel["pressed"], bool)[keep] if "pressed" in tel else None
    return PressTrace(step[keep], travel[keep], face[keep], axis[keep], wp[keep], wq[keep], legacy_pressed=lp, **opt)


def _hand_clouds():
    """Per side: [(link name, surface samples, bounding-sphere centre, radius)] in the wrist frame."""
    hulls = load_link_hulls()
    out = {}
    for s, side in enumerate(("left", "right")):
        links = []
        for n, h in hulls.items():
            if h.side == side:
                c = 0.5 * (h.vertices.min(0) + h.vertices.max(0))
                links.append((n, h.samples, c, float(np.linalg.norm(h.vertices - c, axis=1).max())))
        out[s] = links
    return out


def depth_in_footprint(pts_w: np.ndarray, face: np.ndarray, axis: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Depth past the rest face along ``axis`` of each point and whether it lies inside the cap footprint.

    Example:
        >>> d, inside = depth_in_footprint(np.array([[0.01, 0.0, 0.0], [0.05, 0.2, 0.0]]), np.zeros(3),
        ...                                np.array([1.0, 0, 0]), 0.04)
        >>> np.round(d, 3).tolist(), inside.tolist()
        ([0.01, 0.05], [True, False])
    """
    rel = pts_w - face
    depth = rel @ axis
    rad = np.linalg.norm(rel - depth[:, None] * axis, axis=1)
    return depth, rad <= radius


def hand_link_depths(tr: PressTrace, k: int, radius: float, clouds=None) -> dict[str, float]:
    """Deepest point past the rest face inside the footprint, per hand link, at trace index ``k`` (m; links with no
    point in the footprint, or that end > 3 cm short of the moved cap face, are omitted).

    Example:
        >>> t = PressTrace(np.arange(1), np.zeros(1), np.array([[0.217, 0.0, 0.03]]), np.array([[1.0, 0, 0]]),
        ...                np.zeros((1, 2, 3)) + [[[0, 1.0, 0], [0, 0, 0]]], np.tile([1.0, 0, 0, 0], (1, 2, 1)))
        >>> d = hand_link_depths(t, 0, 0.04); max(d, key=d.get), round(1000 * d["right_hand_index_1_link"], 1) + 0.0
        ('right_hand_index_1_link', 0.0)
    """
    clouds = clouds or _hand_clouds()
    out: dict[str, float] = {}
    face, axis = tr.face[k], tr.axis[k]
    for s in (0, 1):
        if np.linalg.norm(tr.wrist_pos[k, s] - face) > 0.45:  # this hand cannot reach the cap
            continue
        R = quat_wxyz_to_matrix(tr.wrist_quat[k, s])
        for name, pts, c, r in clouds[s]:
            rel = tr.wrist_pos[k, s] + R @ c - face
            ax = rel @ axis
            if np.linalg.norm(rel - ax * axis) - r > radius or ax + r < tr.travel[k] - 0.03:
                continue  # bounding sphere outside the footprint, or > 3 cm short of the moved cap face
            depth, inside = depth_in_footprint(tr.wrist_pos[k, s] + pts @ R.T, face, axis, radius)
            if inside.any():
                out[name] = float(depth[inside].max())
    return out


class NonHandBodies:
    """MuJoCo FK of the render MJCF; mesh vertices of every robot body except the hand bodies (needs mujoco).

    Example:
        >>> nb = NonHandBodies()                                                   # doctest: +SKIP
        >>> max(nb.depths(np.zeros(29), [0, 0, 0.793], [1, 0, 0, 0], np.array([0.3, -0.15, 0.89]),
        ...               np.array([1.0, 0, 0]), 0.04).items(), key=lambda kv: kv[1])[0]   # doctest: +SKIP
        'right_wrist_pitch_link'
    """

    def __init__(self) -> None:
        import mujoco

        from agentic_humanoids.render.config import load_config, mjcf_path

        self._mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(mjcf_path(load_config()))
        self.d = mujoco.MjData(self.m)
        self.geoms = [g for g in range(self.m.ngeom) if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                      and self.m.body(self.m.geom_bodyid[g]).name not in HAND_BODIES
                      and "hand" not in self.m.body(self.m.geom_bodyid[g]).name]  # fmt: skip

    def depths(self, q, root_pos, root_quat, face, axis, radius) -> dict[str, float]:
        """Per non-hand body: deepest mesh point past the rest face inside the footprint (m).

        Example:
            >>> NonHandBodies().depths(np.zeros(29), [0, 0, 0.793], [1, 0, 0, 0], np.array([2.0, 0, 1]),
            ...                        np.array([1.0, 0, 0]), 0.04)                 # doctest: +SKIP
            {}
        """
        m, d = self.m, self.d
        d.qpos[:3], d.qpos[3:7], d.qpos[7:36] = root_pos, root_quat, q
        self._mj.mj_kinematics(m, d)
        out: dict[str, float] = {}
        for g in self.geoms:
            if np.linalg.norm(d.geom_xpos[g] - face) > 0.6:  # cannot reach the cap
                continue
            mid = m.geom_dataid[g]
            a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            w = d.geom_xpos[g] + m.mesh_vert[a:a + n].astype(float) @ d.geom_xmat[g].reshape(3, 3).T
            depth, inside = depth_in_footprint(w, face, axis, radius)
            if inside.any():
                b = m.body(m.geom_bodyid[g]).name
                out[b] = max(out.get(b, -np.inf), float(depth[inside].max()))
        return out


def verify_press_offline(tel, cfg: DetectorConfig | None = None, radius_m: float | None = None,
                         check_non_hand: bool = True, non_hand: NonHandBodies | None = None) -> dict:  # fmt: skip
    """Geometric contact verification of one recorded run (see module docstring).

    Args:
        tel: telemetry mapping (orchestrator or sim runner format, see :func:`trace_from_telemetry`).
        cfg: detector config (threshold, N, ``offline_depth_tol_m``); default the button scene YAML.
        radius_m: cap radius (default: the scene YAML's).
        check_non_hand: also test non-hand robot bodies (needs mujoco and ``q``/``root_*`` in the telemetry).
        non_hand: a shared :class:`NonHandBodies` (avoid reloading the MJCF per run).

    Returns:
        dict ``contact_verified_offline, first_verified_step, activating_link, depth_mm, travel_mm, gap_mm
        (travel - depth at that step), n_over_threshold, n_verified, n_non_hand_reach, max_gap_mm, min_gap_mm,
        max_travel_mm, link_max_depth_mm, non_hand_max_depth_mm, legacy_pressed_any, reason``.

    Example:
        >>> tel = {"button_travel": np.zeros(4), "button_pos": np.zeros(3), "wrist_pos": np.zeros((4, 2, 3)),
        ...        "wrist_quat": np.tile([1.0, 0, 0, 0], (4, 2, 1))}
        >>> verify_press_offline(tel, check_non_hand=False)["reason"]
        'travel never reached the threshold'
    """
    scene = ButtonSceneConfig.from_yaml()
    cfg = cfg or scene.detector
    radius = float(radius_m if radius_m is not None else scene.button.radius_m)
    thr, tol, N = cfg.press_threshold_m, cfg.offline_depth_tol_m, cfg.min_consecutive_steps
    tr = trace_from_telemetry(tel)
    over = np.nonzero(tr.travel >= thr)[0]
    out = {"contact_verified_offline": False, "first_verified_step": -1, "activating_link": "", "depth_mm": None,
           "travel_mm": None, "gap_mm": None, "n_over_threshold": int(len(over)), "n_verified": 0,
           "n_non_hand_reach": 0, "max_gap_mm": None, "min_gap_mm": None,
           "max_travel_mm": round(1e3 * float(tr.travel.max()), 2) if len(tr.travel) else 0.0,
           "link_max_depth_mm": {}, "non_hand_max_depth_mm": {},
           "legacy_pressed_any": None if tr.legacy_pressed is None else bool(tr.legacy_pressed.any()),
           "threshold_mm": round(1e3 * thr, 3), "tol_mm": round(1e3 * tol, 3), "radius_mm": round(1e3 * radius, 2)}  # fmt: skip
    if not len(over):
        out["reason"] = "travel never reached the threshold"
        return out
    clouds = _hand_clouds()
    use_nh = check_non_hand and tr.q is not None and tr.root_pos is not None and tr.root_quat is not None
    if use_nh and non_hand is None:
        non_hand = NonHandBodies()
    gaps, run, run_start, run_links, best_first = [], 0, -1, {}, None
    prev_step = None
    for k in over:
        links = hand_link_depths(tr, int(k), radius, clouds)
        for n, v in links.items():
            out["link_max_depth_mm"][n] = round(max(out["link_max_depth_mm"].get(n, -1e9), 1e3 * v), 2)
        best = max(links.values()) if links else -np.inf
        gaps.append(tr.travel[k] - best)
        ok = best >= tr.travel[k] - tol
        if ok and use_nh and out["first_verified_step"] < 0:  # non-hand bodies: checked on the activating run
            nh = non_hand.depths(tr.q[k], tr.root_pos[k], tr.root_quat[k], tr.face[k], tr.axis[k], radius)
            for n, v in nh.items():
                out["non_hand_max_depth_mm"][n] = round(max(out["non_hand_max_depth_mm"].get(n, -1e9), 1e3 * v), 2)
            if any(v >= tr.travel[k] - tol for v in nh.values()):
                out["n_non_hand_reach"] += 1
                ok = False
        out["n_verified"] += int(ok)
        contiguous = prev_step is not None and tr.step[k] == prev_step + 1
        prev_step = tr.step[k]
        if out["first_verified_step"] >= 0:
            continue
        if ok:
            if run == 0 or not contiguous:
                run, run_start, run_links = 0, int(k), {}
            run += 1
            for n, v in links.items():
                run_links[n] = max(run_links.get(n, -np.inf), v)
            if best_first is None or run == 1:
                best_first = (best, float(tr.travel[k]))
            if run >= N:
                out["first_verified_step"] = int(tr.step[run_start])
                out["activating_link"] = max(run_links, key=run_links.get)
                out["depth_mm"], out["travel_mm"] = round(1e3 * best_first[0], 2), round(1e3 * best_first[1], 2)
                out["gap_mm"] = round(1e3 * (best_first[1] - best_first[0]), 2)
                out["contact_verified_offline"] = True
        else:
            run, best_first = 0, None
    g = np.asarray(gaps)
    fin = g[np.isfinite(g)]
    out["max_gap_mm"] = round(1e3 * float(fin.max()), 2) if len(fin) else None
    out["min_gap_mm"] = round(1e3 * float(fin.min()), 2) if len(fin) else None
    if out["contact_verified_offline"]:
        out["reason"] = f"{out['activating_link']} reaches the moved cap face"
    elif not len(fin):
        out["reason"] = "no hand link inside the cap footprint while travel >= threshold"
    elif out["n_non_hand_reach"]:
        out["reason"] = "a non-hand robot body reaches the cap face on the hand-contact steps"
    elif out["n_verified"]:
        out["reason"] = f"hand reaches the cap face on {out['n_verified']} steps but never {N} consecutive"
    else:
        out["reason"] = f"hand short of the moved cap face by >= {out['min_gap_mm']} mm on every threshold step"
    return out
