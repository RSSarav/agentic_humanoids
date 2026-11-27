"""Per-run metrics from telemetry: tracking (088), end-effector (089), stability (090), jitter (091), reference quality (T1),
press-contact stability (from the cap travel / force / press-tip record, when the layout has it).

Every function takes a :class:`~agentic_humanoids.eval.telemetry.Telemetry` and returns plain JSON-able dicts
(scalars in millimetres with ``_mm`` suffix, angles in degrees/radians as named, vectors as lists in metres).
:func:`evaluate_run` runs all of them and :func:`flatten_metrics` builds the flat row the gates and aggregation consume.

Definitions (SONIC references are code lines read in this repo):

* ``mpjpe_g``: per-body world distance, mean over the 14 bodies, ``smpl_eval.py:71``.
* ``mpjpe_l``: distance after subtracting body 0 (pelvis) from both sets (translation only, no rotation alignment),
  ``smpl_eval.py:77-81``; ``mpjpe_pa``: Procrustes (scale + rotation + translation) after the same root subtraction, ``:98-118``.
* Subsets (``vr_3points``, ``legs``, ``other_upper_bodies``, ``foot``) are computed *inside the subset*, so the subset's first
  body is its root (``vr_3points`` is root-relative to ``torso_link``): ``im_eval_callback.py:553-640``.
* ``vel_dist`` / ``accel_dist``: mean over bodies of the norm of the first / second difference of (pred - gt) in mm per
  frame / frame^2, on world positions with no root subtraction (``smpl_eval.py:74-75``, ``:295-339``); per run SONIC sums
  the N-1 / N-2 values and divides by N, which :func:`tracking_metrics` copies (``tracking_per_frame`` returns the raw
  per-frame values).
* Per-run value = mean over the run's frames of the per-frame mean over bodies (``im_eval_callback.py:620``); averaging over
  runs is the caller's choice (macro per clip, or micro weighted by ``n_frames``).
* API-2's recorder (``api2`` layout) stores no reference root: there the reference is posed at the robot's measured pelvis
  pose, so ``mpjpe_l`` is the pelvis-frame joint-position error, not SONIC's (see :func:`telemetry_row`).

Example:
    >>> from agentic_humanoids.eval.telemetry import synthetic_telemetry
    >>> m = tracking_metrics(synthetic_telemetry(T=20))
    >>> m["mpjpe_l_mm"], m["mpjpe_g_mm"], m["n_frames"]
    (0.0, 0.0, 20)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from agentic_humanoids.frames import quat_to_mat, quat_yaw
from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES, joint_limit_violation

from .config import EeCfg, EvalGatesConfig, JitterCfg, StabilityCfg, load_eval_config
from .telemetry import SONIC_BODY_NAMES, Telemetry

__all__ = [
    "SUBSETS",
    "JOINT_GROUPS",
    "p_mpjpe",
    "tracking_per_frame",
    "tracking_metrics",
    "phase_masks",
    "contact_row",
    "estimate_press_normal",
    "ee_metrics",
    "stability_metrics",
    "jitter_ratio",
    "max_joint_speed",
    "jitter_metrics",
    "reference_quality",
    "evaluate_run",
    "flatten_metrics",
    "to_execution_metrics",
    "contact_stability_metrics",
    "REFERENCE_ROOT_DEGENERATE",
    "telemetry_row",
]

#: SONIC's metric subsets (im_eval_callback.py:553-562). The first body of each subset is its mpjpe_l root.
SUBSETS: dict[str, tuple[str, ...]] = {
    "vr_3points": ("torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link"),
    "legs": (
        "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
        "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
    ),
    "other_upper_bodies": (
        "pelvis", "left_shoulder_roll_link", "left_elbow_link", "right_shoulder_roll_link", "right_elbow_link",
    ),
    "foot": ("left_ankle_roll_link", "right_ankle_roll_link"),
}  # fmt: skip

#: Joint groups by index range in the MuJoCo/SDK order (legs 12, waist 3, left arm 7, right arm 7).
JOINT_GROUPS: dict[str, slice] = {
    "legs": slice(0, 12), "waist": slice(12, 15), "left_arm": slice(15, 22), "right_arm": slice(22, 29),
}  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------------
# 088 tracking
# ---------------------------------------------------------------------------------------------------------------------
def p_mpjpe(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Procrustes-aligned (scale + rotation + translation) per-joint error, same math as SONIC's ``p_mpjpe``.

    Args:
        pred, gt: (T, J, 3) metres. Returns: (T, J) metres.

    Example:
        >>> rng = np.random.default_rng(0); g = rng.normal(size=(2, 5, 3))
        >>> th = 0.7; R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
        >>> float(p_mpjpe(2.0 * g @ R + 3.0, g).max()) < 1e-9     # rotated + scaled + shifted copy
        True
        >>> p_mpjpe(np.zeros((1, 4, 3)), np.ones((1, 4, 3))).tolist()   # degenerate (coincident points): translation only
        [[0.0, 0.0, 0.0, 0.0]]
    """
    mu_x = gt.mean(axis=1, keepdims=True)
    mu_y = pred.mean(axis=1, keepdims=True)
    x0, y0 = gt - mu_x, pred - mu_y
    nx = np.sqrt((x0**2).sum(axis=(1, 2), keepdims=True))
    ny = np.sqrt((y0**2).sum(axis=(1, 2), keepdims=True))
    degenerate = ((nx < 1e-12) | (ny < 1e-12))[
        :, 0, 0
    ]  # all points coincide: no rotation/scale to fit, translation only
    fallback = np.linalg.norm(y0 - x0, axis=-1)
    nx, ny = np.where(nx < 1e-12, 1.0, nx), np.where(ny < 1e-12, 1.0, ny)
    x0, y0 = x0 / nx, y0 / ny
    h = x0.transpose(0, 2, 1) @ y0
    u, s, vt = np.linalg.svd(h)
    v = vt.transpose(0, 2, 1)
    r = v @ u.transpose(0, 2, 1)
    sign = np.sign(np.linalg.det(r))[:, None]
    v[:, :, -1] *= sign
    s[:, -1] *= sign[:, 0]
    r = v @ u.transpose(0, 2, 1)
    tr = s.sum(axis=1)[:, None, None]
    a = tr * nx / ny
    t = mu_x - a * (mu_y @ r)
    out = np.linalg.norm(a * (pred @ r) + t - gt, axis=-1)
    out[degenerate] = fallback[degenerate]
    return out


def _subset_errors(pred: np.ndarray, gt: np.ndarray) -> dict[str, np.ndarray]:
    """Per-frame (T,) mean-over-bodies g / l / pa errors (mm) for pred, gt of shape (T,B,3), root = body 0."""
    g = np.linalg.norm(pred - gt, axis=2) * 1000.0
    pl, gl = pred - pred[:, :1], gt - gt[:, :1]
    loc = np.linalg.norm(pl - gl, axis=2) * 1000.0
    pa = p_mpjpe(pl, gl) * 1000.0
    out = {"mpjpe_g": g.mean(1), "mpjpe_l": loc.mean(1), "mpjpe_pa": pa.mean(1)}
    if len(pred) >= 2:
        out["vel_dist"] = (
            np.linalg.norm(np.diff(pred, axis=0) - np.diff(gt, axis=0), axis=2).mean(1) * 1000.0
        )
    if len(pred) >= 3:
        out["accel_dist"] = (
            np.linalg.norm(np.diff(pred, 2, axis=0) - np.diff(gt, 2, axis=0), axis=2).mean(1)
            * 1000.0
        )
    return out


def tracking_per_frame(tel: Telemetry, mask: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Per-frame tracking errors (mm), one (n,) array per metric, over the rows selected by ``mask`` (default ``tel.valid``).

    Keys: ``mpjpe_g, mpjpe_l, mpjpe_pa, vel_dist, accel_dist`` plus ``<k>_<subset>`` for each subset in :data:`SUBSETS`
    and ``mpjpe_l_body`` (n,14) per-body root-relative error.

    Example:
        >>> from agentic_humanoids.eval.telemetry import synthetic_telemetry
        >>> pf = tracking_per_frame(synthetic_telemetry(T=5)); pf["mpjpe_l"].shape, pf["mpjpe_l_body"].shape
        ((5,), (5, 14))
    """
    mask = tel.valid if mask is None else mask
    rob, ref = tel.tracked14()
    rob, ref = rob[mask], ref[mask]
    out = _subset_errors(rob, ref)
    for name, bodies in SUBSETS.items():
        idx = [SONIC_BODY_NAMES.index(b) for b in bodies]
        for k, v in _subset_errors(rob[:, idx], ref[:, idx]).items():
            out[f"{k}_{name}"] = v
    out["mpjpe_l_body"] = np.linalg.norm((rob - rob[:, :1]) - (ref - ref[:, :1]), axis=2) * 1000.0
    return out


def phase_masks(
    tel: Telemetry, phases: Sequence[tuple[str, int, int]], phase_fps: float = 50.0
) -> dict[str, np.ndarray]:
    """Boolean row masks per phase, from CanonicalMotion phases ``(name, start, end)`` in frames at ``phase_fps`` ([start, end)).

    A row belongs to a phase when ``start*50/phase_fps <= frame < end*50/phase_fps`` (``frame`` = 50 Hz motion frame).
    Rows in no phase go to ``"unlabeled"``, so the masks partition all rows of the run (no overlap, first phase wins).

    Example:
        >>> from agentic_humanoids.eval.telemetry import synthetic_telemetry
        >>> m = phase_masks(synthetic_telemetry(T=20), [("approach", 0, 2), ("contact", 2, 3)], phase_fps=10.0)
        >>> {k: int(v.sum()) for k, v in m.items()}      # frames 1..20 -> [0,10), [10,15), rest
        {'approach': 9, 'contact': 5, 'unlabeled': 6}
    """
    scale = 50.0 / phase_fps
    out: dict[str, np.ndarray] = {}
    covered = np.zeros(tel.num_frames, bool)
    for name, s, e in phases:
        m = (tel.frame >= round(s * scale)) & (tel.frame < round(e * scale)) & ~covered
        out[name] = out.get(name, np.zeros(tel.num_frames, bool)) | m
        covered |= m
    out["unlabeled"] = ~covered
    return out


def tracking_metrics(
    tel: Telemetry,
    *,
    frames: str = "valid",
    phases: Sequence[tuple[str, int, int]] | None = None,
    phase_fps: float = 50.0,
) -> dict:
    """SONIC-comparable tracking metrics for one run (issue 088).

    Args:
        tel: the run. frames: ``"valid"`` (default; first pass, until termination, SONIC's convention) or ``"all"``.
        phases: optional CanonicalMotion phases for a per-phase breakdown (rows partition, so counts sum to ``n_frames``).

    Returns:
        dict with ``n_frames``; ``mpjpe_{l,g,pa}_mm`` (+ ``_median_mm``, ``_max_mm`` for l and g); the same ``_<subset>_mm``
        for vr_3points / legs / other_upper_bodies / foot; ``vel_dist_mm_per_frame``, ``accel_dist_mm_per_frame2``;
        ``per_body_mpjpe_l_mm`` {body: mm}; ``per_joint_rms_rad`` {joint: rad} (29); optional ``per_phase``.

    Example:
        >>> from agentic_humanoids.eval.telemetry import synthetic_telemetry
        >>> tel = synthetic_telemetry(T=20); tel.body_pos[:, 13, 0] += 0.010     # right wrist 10 mm off
        >>> m = tracking_metrics(tel); round(m["mpjpe_g_mm"], 3), round(m["mpjpe_l_mm"], 3), len(m["per_joint_rms_rad"])
        (0.714, 0.714, 29)
    """
    mask = np.ones(tel.num_frames, bool) if frames == "all" else tel.valid.copy()
    pf = tracking_per_frame(tel, mask)
    out: dict = {"n_frames": int(mask.sum())}
    if out["n_frames"] == 0:
        return out
    for k, v in pf.items():
        if k == "mpjpe_l_body" or len(v) == 0:
            continue
        sub = ""
        base = k
        for name in SUBSETS:
            if k.endswith("_" + name):
                base, sub = k[: -len(name) - 1], "_" + name
        unit = {"vel_dist": "_mm_per_frame", "accel_dist": "_mm_per_frame2"}.get(base, "_mm")
        # SONIC divides the vel/accel sums by the frame count N (not N-1 / N-2): im_eval_callback.py:620, mirrored here
        out[f"{base}{sub}{unit}"] = (
            float(v.sum() / out["n_frames"])
            if base in ("vel_dist", "accel_dist")
            else float(v.mean())
        )
        if base in ("mpjpe_l", "mpjpe_g") and not sub:
            out[f"{base}_median_mm"] = float(np.median(v))
            out[f"{base}_max_mm"] = float(v.max())
    out["per_body_mpjpe_l_mm"] = {
        n: float(x) for n, x in zip(SONIC_BODY_NAMES, pf["mpjpe_l_body"].mean(0), strict=True)
    }
    names = tel.joint_names or list(G1_JOINT_NAMES)
    rms = np.sqrt(((tel.q[mask] - tel.q_ref[mask]) ** 2).mean(0))
    out["per_joint_rms_rad"] = {n: float(x) for n, x in zip(names, rms, strict=True)}
    if phases:
        per: dict[str, dict] = {}
        for name, pm in phase_masks(tel, phases, phase_fps).items():
            pm = pm & mask
            if pm.any():
                p = tracking_per_frame(tel, pm)
                per[name] = {
                    "n_frames": int(pm.sum()),
                    "mpjpe_l_mm": float(p["mpjpe_l"].mean()),
                    "mpjpe_g_mm": float(p["mpjpe_g"].mean()),
                }
        out["per_phase"] = per
    return out


# ---------------------------------------------------------------------------------------------------------------------
# 089 end effector
# ---------------------------------------------------------------------------------------------------------------------
def contact_row(tel: Telemetry, contact_frame: int) -> int | None:
    """Index of the first valid row whose motion ``frame >= contact_frame`` (None if the run never got there).

    Example:
        >>> from agentic_humanoids.eval.telemetry import synthetic_telemetry
        >>> contact_row(synthetic_telemetry(T=10), 5), contact_row(synthetic_telemetry(T=10), 99)
        (4, None)
    """
    hit = np.nonzero(tel.valid & (tel.frame >= contact_frame))[0]
    return int(hit[0]) if len(hit) else None


def estimate_press_normal(tel: Telemetry, row: int, link: str, lookback: int = 15) -> np.ndarray:
    """PROXY press direction: unit vector of the reference wrist displacement over the ``lookback`` rows before ``row``.

    Same proxy as R3 section 3.3 (no wall exists in the compat runs). Prefer the real button normal when known.

    Example:
        >>> from agentic_humanoids.eval.telemetry import synthetic_telemetry
        >>> tel = synthetic_telemetry(T=20); tel.ref_body_pos[:, 13, 0] = np.linspace(0, 0.19, 20)
        >>> estimate_press_normal(tel, 19, "right_wrist_yaw_link", 10).round(3).tolist()
        [1.0, 0.0, 0.0]
    """
    ref = tel.body(link, ref=True)
    d = ref[row] - ref[max(0, row - lookback)]
    n = np.linalg.norm(d)
    return d / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])


def _marker(tel: Telemetry, link: str, offset: np.ndarray | None, ref: bool) -> np.ndarray:
    pos = tel.body(link, ref=ref)
    if offset is None or not np.any(offset):
        return pos
    q = tel.body_q(link, ref=ref)
    if q is None:
        raise ValueError(
            "hand_offset_wrist needs body quaternions, which this telemetry layout does not carry"
        )
    return pos + np.einsum("tij,j->ti", quat_to_mat(q), np.asarray(offset, float))


def _split(v: np.ndarray, n: np.ndarray | None) -> tuple[float | None, float | None]:
    """(signed along-normal, lateral norm) of vector(s) ``v`` w.r.t. unit ``n``; None when no normal is given."""
    if n is None:
        return None, None
    a = float(v @ n)
    return a, float(np.linalg.norm(v - a * n))


def ee_metrics(
    tel: Telemetry,
    contact_frame: int,
    *,
    side: str = "right",
    target_world: Sequence[float] | None = None,
    press_normal: Sequence[float] | None = None,
    press_normal_is_proxy: bool = False,
    hand_offset_wrist: Sequence[float] | None = None,
    interaction: tuple[int, int] | None = None,
    drift_start_frame: int | None = None,
    cfg: EeCfg | None = None,
) -> dict:
    """End-effector accuracy at the contact frame, decomposed into root drift and local tracking error (issue 089).

    With ``p`` = hand marker (wrist link, plus ``hand_offset_wrist`` expressed in the wrist frame), ``rob``/``ref`` the
    executed / reference runs and ``tgt`` the target (default: the reference hand at contact, i.e. ``gen = 0``)::

        e_world = p_rob - tgt          drift = pelvis_rob - pelvis_ref
        local   = (p_rob - pelvis_rob) - (p_ref - pelvis_ref)        gen = p_ref - tgt
        e_world = drift + local + gen                               (exact; ``decomposition_residual_mm`` ~ 1e-12)

    ``local`` uses world axes (this is the "pelvis-relative" error of ``experiment.md`` 3.1). When pelvis quaternions exist,
    ``ee_err_pelvis_at_contact_mm`` additionally rotates each hand into its own pelvis frame; without them it equals the
    world-axes value (``pelvis_frame_rotated`` says which).

    Args:
        contact_frame: reference contact frame (50 Hz motion frame, as in ``Telemetry.frame``).
        side: ``"right"``/``"left"`` hand. press_normal: unit vector pointing INTO the button (hand travel direction); error
            components along it are signed (negative = under-reach). ``press_normal_is_proxy`` just labels the output.
        interaction: ``(frame_start, frame_end)`` window for ``min_dist_to_target``; default contact -pre/+post seconds.
        drift_start_frame: motion frame defining the segment start for ``drift_since_start_mm`` (default first valid row).

    Returns:
        dict (mm for ``*_mm``, metres lists for vectors); ``reached_contact: False`` if the run never reached the frame.

    Example:
        >>> from agentic_humanoids.eval.telemetry import synthetic_telemetry
        >>> tel = synthetic_telemetry(T=20); tel.root_pos[:, 0] += 0.3; tel.body_pos[:, :, 0] += 0.3   # pure 0.3 m drift
        >>> r = ee_metrics(tel, contact_frame=10)
        >>> round(r["ee_err_world_at_contact_mm"]), round(r["ee_err_pelvis_at_contact_mm"], 6), round(r["root_drift_at_contact_mm"])
        (300, 0.0, 300)
    """
    cfg = cfg or load_eval_config().ee
    link = f"{side}_wrist_yaw_link"
    s = contact_row(tel, contact_frame)
    if s is None:
        return {"reached_contact": False, "hand_link": link}
    off = None if hand_offset_wrist is None else np.asarray(hand_offset_wrist, float)
    p_rob, p_ref = _marker(tel, link, off, False), _marker(tel, link, off, True)
    pel_rob, pel_ref = tel.pelvis(), tel.pelvis(ref=True)
    tgt = p_ref[s] if target_world is None else np.asarray(target_world, float)
    e_world = p_rob[s] - tgt
    drift = pel_rob[s] - pel_ref[s]
    local = (p_rob[s] - pel_rob[s]) - (p_ref[s] - pel_ref[s])
    gen = p_ref[s] - tgt
    n = (
        None
        if press_normal is None
        else np.asarray(press_normal, float) / np.linalg.norm(press_normal)
    )

    rotated = tel.root_quat is not None and tel.ref_root_quat is not None
    if rotated:
        r_rob, r_ref = quat_to_mat(tel.root_quat[s]), quat_to_mat(tel.ref_root_quat[s])
        e_pel = r_rob.T @ (p_rob[s] - pel_rob[s]) - r_ref.T @ (p_ref[s] - pel_ref[s])
        yaw_diff = float(
            np.degrees(_wrap(quat_yaw(tel.root_quat[s]) - quat_yaw(tel.ref_root_quat[s])))
        )
    else:
        e_pel, yaw_diff = local, None

    # interaction window and closest approach
    f = tel.frame
    if interaction is None:
        pre, post = round(cfg.interaction_pre_s * tel.hz), round(cfg.interaction_post_s * tel.hz)
        interaction = (contact_frame - pre, contact_frame + post)
    win = tel.valid & (f >= interaction[0]) & (f <= interaction[1])
    dist = np.linalg.norm(p_rob - tgt, axis=1)
    out_min = None
    if win.any():
        idx = np.nonzero(win)[0]
        k = int(idx[np.argmin(dist[idx])])
        out_min = (float(dist[k]) * 1000.0, float(tel.t[k] - tel.t[s]), k)

    # worst under-reach in +-w rows and dwell scatter of the pelvis-relative error
    local_all = (p_rob - pel_rob) - (p_ref - pel_ref)
    w0, w1 = max(0, s - cfg.underreach_window), min(tel.num_frames, s + cfg.underreach_window + 1)
    dw = int(round(cfg.dwell_s * tel.hz))
    dwell_rows = np.arange(s, min(tel.num_frames, s + max(dw, 1)))
    dwell_rows = dwell_rows[tel.valid[dwell_rows]]
    scatter = None
    if len(dwell_rows) >= 2:
        d = local_all[dwell_rows]
        scatter = float(np.sqrt(((d - d.mean(0)) ** 2).sum(1).mean())) * 1000.0
    s0 = (
        int(np.nonzero(tel.valid)[0][0])
        if drift_start_frame is None
        else (contact_row(tel, drift_start_frame) or 0)
    )
    drift0 = pel_rob[s0] - pel_ref[s0]

    along_w, lat_w = _split(e_world, n)
    along_l, lat_l = _split(local, n)
    ref_dist = np.linalg.norm(p_ref - p_ref[s], axis=1)
    out = {
        "reached_contact": True,
        "hand_link": link,
        "contact_row": s,
        "target_source": "reference_hand_at_contact" if target_world is None else "given",
        "ee_err_world_at_contact_mm": float(np.linalg.norm(e_world)) * 1000.0,
        "ee_err_pelvis_at_contact_mm": float(np.linalg.norm(e_pel)) * 1000.0,
        "local_err_at_contact_mm": float(np.linalg.norm(local)) * 1000.0,
        "pelvis_frame_rotated": bool(rotated),
        "root_drift_at_contact_mm": float(np.linalg.norm(drift[:2])) * 1000.0,
        "root_drift_3d_at_contact_mm": float(np.linalg.norm(drift)) * 1000.0,
        "root_drift_z_at_contact_mm": float(drift[2]) * 1000.0,
        "root_yaw_diff_at_contact_deg": yaw_diff,
        "drift_since_start_mm": float(np.linalg.norm((drift - drift0)[:2])) * 1000.0,
        "gen_err_at_contact_mm": float(np.linalg.norm(gen)) * 1000.0,
        "min_dist_to_target_mm": None if out_min is None else out_min[0],
        "contact_time_offset_s": None if out_min is None else out_min[1],
        "local_err_std_dwell_mm": scatter,
        "ref_dwell_s": _dwell_s(ref_dist[s:], cfg.dwell_radius_m, tel.hz),
        "decomposition": {
            "drift": drift.tolist(),
            "local": local.tolist(),
            "gen": gen.tolist(),
            "e_world": e_world.tolist(),
        },
        "decomposition_residual_mm": float(np.linalg.norm(e_world - (drift + local + gen)))
        * 1000.0,
    }
    if n is not None:
        if (
            target_world is not None
        ):  # reference-vs-target error is only meaningful for a real target
            along_g, lat_g = _split(gen, n)
            out.update(ref_lateral_err_mm=lat_g * 1000.0, ref_along_normal_err_mm=along_g * 1000.0)
        out.update(
            press_normal=n.tolist(),
            press_normal_is_proxy=bool(press_normal_is_proxy),
            world_along_normal_mm=along_w * 1000.0,
            world_lateral_mm=lat_w * 1000.0,
            local_along_normal_mm=along_l * 1000.0,
            local_lateral_mm=lat_l * 1000.0,
            underreach_at_contact_mm=max(0.0, -along_l) * 1000.0,
            local_along_min_window_mm=float(((local_all[w0:w1]) @ n).min()) * 1000.0,
        )
    return out


def _dwell_s(dist_from_contact_pose: np.ndarray, radius: float, hz: float) -> float:
    """Seconds the reference hand stays within ``radius`` of its contact pose, counted from the contact row."""
    out = np.nonzero(dist_from_contact_pose >= radius)[0]
    return float(out[0] if len(out) else len(dist_from_contact_pose)) / hz


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------------------------------------------------------------
# 090 stability
# ---------------------------------------------------------------------------------------------------------------------
def _first_pass_rows(tel: Telemetry) -> np.ndarray:
    """Rows up to and including the first termination flag (and before the first frame wrap)."""
    keep = np.ones(tel.num_frames, bool)
    if tel.terminated.any():
        keep[int(np.argmax(tel.terminated)) + 1 :] = False
    wrap = np.nonzero(np.diff(tel.frame) < 0)[0]
    if len(wrap):
        keep[wrap[0] + 1 :] = False
    return keep


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) index pairs of consecutive True runs."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(
        zip(np.nonzero(d == 1)[0].tolist(), (np.nonzero(d == -1)[0] - 1).tolist(), strict=True)
    )


def stability_metrics(tel: Telemetry, cfg: StabilityCfg | None = None) -> dict:
    """Fall, tilt, foot slip and unintended steps from state (issue 090).

    ``fell`` = pelvis z < ``fall_z_m`` or torso tilt > ``fall_tilt_deg`` continuously for > ``fall_hold_s``; ``fall_time_s`` is
    the start of the first such interval. Tilt = angle between the root z-axis and world z (needs root quaternions; otherwise
    only the height test is used and ``tilt_available`` is False). ``terminated_early`` is SONIC's own flag, reported
    separately. Foot slip: horizontal path length of a robot foot (ankle_roll_link) over consecutive rows where the
    reference foot is in stance (z < run-minimum reference foot z + margin and slow) and the robot foot is low.
    Unintended steps: contiguous runs where the robot foot is lifted > ``step_lift_m`` above its stance height while the
    reference foot is in stance.

    Example:
        >>> from agentic_humanoids.eval.telemetry import synthetic_telemetry
        >>> tel = synthetic_telemetry(T=100); tel.root_pos[50:, 2] = 0.30       # pelvis drops at row 50 (t = 1.0 s)
        >>> r = stability_metrics(tel); r["fell"], r["fall_time_s"], r["min_pelvis_z_m"]
        (True, 1.0, 0.3)
    """
    cfg = cfg or load_eval_config().stability
    rows = _first_pass_rows(tel)
    z = tel.root_pos[:, 2]
    tilt = None
    if tel.root_quat is not None:
        tilt = np.degrees(np.arccos(np.clip(quat_to_mat(tel.root_quat)[:, 2, 2], -1.0, 1.0)))
    bad = (z < cfg.fall_z_m) | ((tilt > cfg.fall_tilt_deg) if tilt is not None else False)
    bad = bad & rows
    hold = max(
        1, int(np.ceil(cfg.fall_hold_s * tel.hz - 1e-9)) + 1
    )  # strictly longer than fall_hold_s
    fall_start = next((a for a, b in _runs(bad) if b - a + 1 >= hold), None)
    out = {
        "fell": fall_start is not None,
        "fall_time_s": None if fall_start is None else float(tel.t[fall_start]),
        "terminated_early": bool(tel.terminated.any()),
        "max_tilt_deg": None if tilt is None else float(tilt[rows].max()),
        "min_pelvis_z_m": float(z[rows].min()),
        "tilt_available": tilt is not None,
        "thresholds": {
            "fall_z_m": cfg.fall_z_m,
            "fall_tilt_deg": cfg.fall_tilt_deg,
            "fall_hold_s": cfg.fall_hold_s,
        },
    }
    slip, steps = 0.0, 0
    per_foot = {}
    for side in ("left", "right"):
        name = f"{side}_ankle_roll_link"
        fr, fg = tel.body(name)[rows], tel.body(name, ref=True)[rows]
        speed = (
            np.linalg.norm(np.gradient(fg, 1.0 / tel.hz, axis=0), axis=1)
            if len(fg) > 2
            else np.zeros(len(fg))
        )
        stance = (fg[:, 2] < fg[:, 2].min() + cfg.stance_height_margin_m) & (
            speed < cfg.stance_speed_mps
        )
        if not stance.any():
            per_foot[side] = {"slip_m": 0.0, "steps": 0}
            continue
        z0 = float(np.percentile(fr[stance, 2], 10))
        low = fr[:, 2] < z0 + cfg.step_lift_m
        both = stance[1:] & stance[:-1] & low[1:] & low[:-1]
        sl = float(np.linalg.norm(np.diff(fr[:, :2], axis=0), axis=1)[both].sum())
        st = len(_runs(stance & ~low))
        per_foot[side] = {"slip_m": sl, "steps": st}
        slip += sl
        steps += st
    out.update(foot_slip_m=slip, unintended_steps=steps, per_foot=per_foot)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# 091 jitter and T1 reference quality
# ---------------------------------------------------------------------------------------------------------------------
def jitter_ratio(q: np.ndarray, dt: float) -> float:
    """``rms(accel) / rms(vel)`` in 1/s from finite differences of ``q`` (T,J) (R3 T1 smoothness; gate <= 20 1/s).

    Example:
        >>> t = np.arange(0, 4, 0.02); q = np.sin(2 * np.pi * 1.0 * t)[:, None]   # 1 Hz sinusoid: ratio -> 2*pi
        >>> round(jitter_ratio(q, 0.02), 1)
        6.3
    """
    v = np.diff(q, axis=0) / dt
    a = np.diff(v, axis=0) / dt
    rv = np.sqrt((v**2).mean())
    return float(np.sqrt((a**2).mean()) / rv) if rv > 1e-12 else 0.0


def max_joint_speed(q: np.ndarray, dt: float) -> float:
    """Largest |dq/dt| over frames and joints (rad/s).

    Example:
        >>> q = np.zeros((5, 29)); q[3:, 7] = 0.1; round(max_joint_speed(q, 0.02), 3)
        5.0
    """
    return float(np.abs(np.diff(q, axis=0)).max() / dt)


def _sg_coeffs(window: int, order: int, deriv: int, dt: float) -> np.ndarray:
    """Savitzky-Golay convolution weights for the ``deriv``-th derivative (centre of an odd window)."""
    half = window // 2
    x = np.arange(-half, half + 1, dtype=float)
    a = np.vander(x, order + 1, increasing=True)
    w = np.linalg.pinv(a)[deriv]
    fact = 1.0
    for i in range(2, deriv + 1):
        fact *= i
    return w * fact / dt**deriv


def _welch_hf_ratio(x: np.ndarray, hz: float, cutoff: float, nperseg: int) -> float:
    """Welch PSD power above ``cutoff`` Hz over total power (DC removed per segment), averaged over columns."""
    n = len(x)
    seg = min(nperseg, n)
    if seg < 8:
        return 0.0
    step = max(1, seg // 2)
    win = np.hanning(seg)
    freqs = np.fft.rfftfreq(seg, 1.0 / hz)
    ratios = []
    for j in range(x.shape[1]):
        acc = np.zeros(len(freqs))
        cnt = 0
        for st in range(0, n - seg + 1, step):
            s = x[st : st + seg, j]
            acc += np.abs(np.fft.rfft((s - s.mean()) * win)) ** 2
            cnt += 1
        tot = acc.sum()
        ratios.append(0.0 if tot < 1e-18 else float(acc[freqs > cutoff].sum() / tot))
    return float(np.mean(ratios))


def _group_stats(q: np.ndarray, hz: float, cfg: JitterCfg) -> dict:
    """Jerk RMS (Savitzky-Golay, interior samples only) and HF power ratio for one (T,J) block."""
    dt = 1.0 / hz
    w, p = cfg.savgol_window, cfg.savgol_polyorder
    out = {"jerk_rms": None, "hf_ratio": None}
    if len(q) >= w:
        k = _sg_coeffs(w, p, 3, dt)
        jerk = np.stack(
            [np.convolve(q[:, j], k[::-1], mode="valid") for j in range(q.shape[1])], axis=1
        )
        out["jerk_rms"] = float(np.sqrt((jerk**2).mean()))
    out["hf_ratio"] = _welch_hf_ratio(q, hz, cfg.hf_cutoff_hz, cfg.welch_nperseg)
    return out


def jitter_metrics(
    tel: Telemetry, cfg: JitterCfg | None = None, mask: np.ndarray | None = None
) -> dict:
    """Jitter of the reference and of the executed motion, per joint group, and what tracking added (issue 091).

    Per group in {legs, waist, left_arm, right_arm, all}: ``jerk_rms_{ref,robot}`` (rad/s^3, Savitzky-Golay window/order from
    the config), ``hf_ratio_{ref,robot}`` (Welch PSD power above ``hf_cutoff_hz`` over total), ``jitter_added_*`` =
    robot - ref, and ``action_rate_rms`` if ``tel.actions`` exists. Overall: ``{ref,robot}_accel_vel_ratio_1ps`` and
    ``{ref,robot}_max_joint_speed_rad_s``.

    Example:
        >>> from agentic_humanoids.eval.telemetry import synthetic_telemetry
        >>> tel = synthetic_telemetry(T=2000); tt = np.arange(2000) / 50.0
        >>> tel.q_ref[:, 22] = 0.1 * np.sin(2 * np.pi * 0.5 * tt); tel.q[:] = tel.q_ref   # one joint, 0.5 Hz, 0.1 rad
        >>> r = jitter_metrics(tel); analytic = 0.1 * (2 * np.pi * 0.5) ** 3 / np.sqrt(2) / np.sqrt(7)   # rms over 7 joints
        >>> round(r["groups"]["right_arm"]["jerk_rms_ref"] / analytic, 2)      # Savitzky-Golay bias grows with frequency
        0.99
        >>> r["groups"]["right_arm"]["hf_ratio_ref"] < 0.01
        True
    """
    cfg = cfg or load_eval_config().jitter
    mask = tel.valid if mask is None else mask
    qr, qg = tel.q[mask], tel.q_ref[mask]
    hz = tel.hz
    out: dict = {
        "ref_accel_vel_ratio_1ps": jitter_ratio(qg, 1 / hz),
        "robot_accel_vel_ratio_1ps": jitter_ratio(qr, 1 / hz),
        "ref_max_joint_speed_rad_s": max_joint_speed(qg, 1 / hz),
        "robot_max_joint_speed_rad_s": max_joint_speed(qr, 1 / hz),
        "groups": {},
    }
    groups = dict(JOINT_GROUPS, all=slice(0, 29))
    act = None if tel.actions is None else tel.actions[mask]
    for name, sl in groups.items():
        gr, gg = _group_stats(qr[:, sl], hz, cfg), _group_stats(qg[:, sl], hz, cfg)
        d = {
            "jerk_rms_ref": gg["jerk_rms"], "jerk_rms_robot": gr["jerk_rms"],
            "hf_ratio_ref": gg["hf_ratio"], "hf_ratio_robot": gr["hf_ratio"],
        }  # fmt: skip
        d["jitter_added_jerk_rms"] = (
            None if d["jerk_rms_ref"] is None else d["jerk_rms_robot"] - d["jerk_rms_ref"]
        )
        d["jitter_added_hf_ratio"] = d["hf_ratio_robot"] - d["hf_ratio_ref"]
        if act is not None and len(act) > 1:
            d["action_rate_rms"] = float(np.sqrt((np.diff(act[:, sl], axis=0) ** 2).mean()))
        out["groups"][name] = d
    return out


def reference_quality(tel: Telemetry, tol_rad: float = 1e-4) -> dict:
    """T1 kinematic checks on the reference alone: joint-limit violations, peak joint speed, smoothness ratio.

    ``ref_joint_limit_violations`` counts frames where any reference joint is outside the MJCF limits by more than ``tol_rad``.

    Example:
        >>> from agentic_humanoids.eval.telemetry import synthetic_telemetry
        >>> r = reference_quality(synthetic_telemetry(T=10)); r["ref_joint_limit_violations"], r["ref_max_joint_speed_rad_s"]
        (0, 0.0)
    """
    qg = tel.q_ref[tel.valid]
    viol = joint_limit_violation(qg)
    dt = 1.0 / tel.hz
    return {
        "ref_joint_limit_violations": int((viol.max(axis=1) > tol_rad).sum()),
        "ref_max_limit_violation_rad": float(viol.max()),
        "ref_max_joint_speed_rad_s": max_joint_speed(qg, dt),
        "ref_accel_vel_ratio_1ps": jitter_ratio(qg, dt),
    }


# ---------------------------------------------------------------------------------------------------------------------
# one-call evaluation + flattening
# ---------------------------------------------------------------------------------------------------------------------
def evaluate_run(
    tel: Telemetry,
    *,
    contact_frame: int | None = None,
    side: str = "right",
    target_world: Sequence[float] | None = None,
    press_normal: Sequence[float] | None = None,
    estimate_normal: bool = False,
    hand_offset_wrist: Sequence[float] | None = None,
    phases: Sequence[tuple[str, int, int]] | None = None,
    phase_fps: float = 50.0,
    cfg: EvalGatesConfig | None = None,
) -> dict:
    """Run tracking, stability, jitter, reference-quality and (if ``contact_frame``) end-effector metrics for one run.

    ``estimate_normal=True`` uses :func:`estimate_press_normal` when no ``press_normal`` is given (labelled as a proxy).

    Returns:
        ``{"key", "layout", "tracking", "stability", "jitter", "reference", "ee"}`` (``ee`` is None without a contact frame).

    Example:
        >>> from agentic_humanoids.eval.telemetry import synthetic_telemetry
        >>> r = evaluate_run(synthetic_telemetry(T=30), contact_frame=15)
        >>> sorted(r)[:4], r["stability"]["fell"], round(r["ee"]["ee_err_world_at_contact_mm"], 3)
        (['ee', 'jitter', 'key', 'layout'], False, 0.0)
    """
    cfg = cfg or load_eval_config()
    ee = None
    if contact_frame is not None:
        n, proxy = press_normal, False
        if n is None and estimate_normal:
            row = contact_row(tel, contact_frame)
            if row is not None:
                n, proxy = (
                    estimate_press_normal(
                        tel, row, f"{side}_wrist_yaw_link", cfg.ee.press_normal_lookback
                    ),
                    True,
                )
        ee = ee_metrics(
            tel, contact_frame, side=side, target_world=target_world, press_normal=n,
            press_normal_is_proxy=proxy, hand_offset_wrist=hand_offset_wrist, cfg=cfg.ee,
        )  # fmt: skip
    return {
        "key": tel.key,
        "layout": tel.layout,
        "tracking": tracking_metrics(tel, phases=phases, phase_fps=phase_fps),
        "stability": stability_metrics(tel, cfg.stability),
        "jitter": jitter_metrics(tel, cfg.jitter),
        "reference": reference_quality(tel),
        "ee": ee,
    }


def flatten_metrics(run: dict, extra: dict | None = None) -> dict:
    """Flatten :func:`evaluate_run` output into the scalar row that gates and aggregation use.

    Adds ``fell_int`` (1 if the state-based fall OR SONIC's termination flag fired), ``pressed_int`` (from ``extra['pressed']``)
    and copies ``extra`` (e.g. ``commanded_penetration_mm``, ``pressed``, ``unintended_contacts``) in.

    Example:
        >>> from agentic_humanoids.eval.telemetry import synthetic_telemetry
        >>> row = flatten_metrics(evaluate_run(synthetic_telemetry(T=30)), {"pressed": True})
        >>> row["fell_int"], row["pressed_int"], round(row["mpjpe_l_mm"], 3)
        (0, 1, 0.0)
    """
    row: dict = {"key": run["key"]}
    tr = run["tracking"]
    for k, v in tr.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            row[k] = v
    st = run["stability"]
    row["fell"] = bool(st["fell"])
    row["fell_int"] = int(st["fell"] or st["terminated_early"])
    for k in (
        "fall_time_s",
        "max_tilt_deg",
        "min_pelvis_z_m",
        "foot_slip_m",
        "unintended_steps",
        "terminated_early",
    ):
        row[k] = st[k]
    j = run["jitter"]
    for k in (
        "ref_accel_vel_ratio_1ps",
        "robot_accel_vel_ratio_1ps",
        "ref_max_joint_speed_rad_s",
        "robot_max_joint_speed_rad_s",
    ):
        row[k] = j[k]
    for name in ("legs", "waist", "left_arm", "right_arm", "all"):
        g = j["groups"][name]
        row[f"jerk_rms_robot_{name}"] = g["jerk_rms_robot"]
        row[f"jitter_added_jerk_rms_{name}"] = g["jitter_added_jerk_rms"]
        row[f"hf_ratio_robot_{name}"] = g["hf_ratio_robot"]
    row.update(run["reference"])
    ee = run.get("ee")
    if ee and ee.get("reached_contact"):
        for k, v in ee.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                row[k] = v
    if extra:
        row.update(extra)
        if "pressed" in extra:
            row["pressed_int"] = int(bool(extra["pressed"]))
    return row


def to_execution_metrics(run: dict) -> dict:
    """Map :func:`evaluate_run` output to ``ExecutionResult.metrics`` keys of the API-2 schema.

    Keys: ``mpjpe_l_mm, mpjpe_g_mm, ee_err_world_mm_at_contact, ee_err_pelvis_mm, min_ee_target_dist_mm, fell, duration_s``.

    Example:
        >>> from agentic_humanoids.eval.telemetry import synthetic_telemetry
        >>> m = to_execution_metrics(evaluate_run(synthetic_telemetry(T=50), contact_frame=20)); sorted(m)[:3]
        ['duration_s', 'ee_err_pelvis_mm', 'ee_err_world_mm_at_contact']
    """
    ee = run.get("ee") or {}
    return {
        "mpjpe_l_mm": run["tracking"].get("mpjpe_l_mm"),
        "mpjpe_g_mm": run["tracking"].get("mpjpe_g_mm"),
        "ee_err_world_mm_at_contact": ee.get("ee_err_world_at_contact_mm"),
        "ee_err_pelvis_mm": ee.get("ee_err_pelvis_at_contact_mm"),
        "min_ee_target_dist_mm": ee.get("min_dist_to_target_mm"),
        "fell": bool(run["stability"]["fell"] or run["stability"]["terminated_early"]),
        "duration_s": run["tracking"].get("n_frames", 0) / 50.0,
    }


# ---------------------------------------------------------------------------------------------------------------------
# press-contact stability + one flat row per run (API-2 runs)
# ---------------------------------------------------------------------------------------------------------------------
def contact_stability_metrics(tel: Telemetry, press_threshold_m: float = 0.005, force_threshold_n: float = 0.5,
                              side: str | None = None) -> dict:  # fmt: skip
    """How steady the press is, from the cap record (``button_travel``, ``button_force``) and the press tips (``hand_tip``).

    A press step = travel >= ``press_threshold_m``. Returns ``press_travel_max_mm``, ``press_steps`` (all press steps),
    ``press_episodes`` (separate runs of press steps: > 1 = the hand bounced or re-pressed), ``press_longest_s``,
    ``press_first_s`` (time of the first press step), ``press_force_peak_n``, ``press_force_mean_n`` and
    ``press_force_steps`` (press steps with force >= ``force_threshold_n``), and over the longest press run
    ``press_travel_std_mm`` and ``press_tip_scatter_mm`` (RMS distance of the pressing tip from its mean; the pressing tip is
    ``side``, else the tip nearer the cap at the deepest step). Values are None when the layout lacks the field.

    Example:
        >>> from agentic_humanoids.eval.telemetry import from_arrays, synthetic_api2_arrays
        >>> r = contact_stability_metrics(from_arrays(synthetic_api2_arrays(T=50)))
        >>> r["press_steps"], r["press_episodes"], r["press_longest_s"], r["press_force_mean_n"], round(r["press_tip_scatter_mm"], 6)
        (10, 1, 0.2, 2.0, 0.0)
    """
    out: dict = {k: None for k in ("press_travel_max_mm", "press_steps", "press_episodes", "press_longest_s", "press_first_s",
                                   "press_force_peak_n", "press_force_mean_n", "press_force_steps", "press_travel_std_mm",
                                   "press_tip_scatter_mm")}  # fmt: skip
    tr = tel.button_travel
    if tr is None or len(tr) == 0:
        return out
    tr = np.asarray(tr, float)
    on = tr >= press_threshold_m
    runs = _runs(on)
    out.update(press_travel_max_mm=float(tr.max()) * 1000.0, press_steps=int(on.sum()), press_episodes=len(runs))
    if not runs:
        return out
    a, b = max(runs, key=lambda r: (r[1] - r[0], -r[0]))
    out["press_longest_s"] = round((b - a + 1) / tel.hz, 6)
    out["press_first_s"] = float(tel.t[runs[0][0]])
    out["press_travel_std_mm"] = float(tr[a : b + 1].std()) * 1000.0
    if tel.button_force is not None:
        f = np.asarray(tel.button_force, float)
        out.update(press_force_peak_n=float(f.max()), press_force_mean_n=float(f[on].mean()),
                   press_force_steps=int((on & (f >= force_threshold_n)).sum()))  # fmt: skip
    if tel.hand_tip is not None:
        tips = np.asarray(tel.hand_tip, float)
        if side in ("left", "right"):
            i = 0 if side == "left" else 1
        else:
            cap = np.asarray(tel.meta.get("button_pos", tips[int(np.argmax(tr)), 1]), float)
            i = int(np.argmin(np.linalg.norm(tips[int(np.argmax(tr))] - cap, axis=1)))
        seg = tips[a : b + 1, i]
        out["press_tip_scatter_mm"] = float(np.sqrt(((seg - seg.mean(0)) ** 2).sum(1).mean())) * 1000.0
    return out


#: flat-row prefixes that are zero / undefined by construction when the telemetry has no reference root (``api2`` layout:
#: the reference is posed at the robot's measured pelvis), so :func:`telemetry_row` drops them there. The tracking columns
#: that stay are not SONIC's there (see :func:`telemetry_row`): ``mpjpe_l*`` (root-relative) is the pelvis-frame error,
#: ``vel_dist*`` / ``accel_dist*`` (world-frame, no root subtraction) leave out the pelvis velocity / acceleration error and
#: pick up the robot's pelvis motion, and ``mpjpe_pa*`` (rotation invariant) differs only by its rows.
REFERENCE_ROOT_DEGENERATE = ("mpjpe_g", "root_drift", "drift_since_start", "gen_err", "decomposition_residual", "root_yaw_diff",
                             "ee_err_world_at_contact", "ee_err_pelvis_at_contact", "min_dist_to_target", "contact_time_offset",
                             "ref_dwell_s")  # fmt: skip


def telemetry_row(tel: Telemetry, contact_frame: int | None = None, *, side: str = "right", press_threshold_m: float = 0.005,
                  force_threshold_n: float = 0.5, cfg: EvalGatesConfig | None = None) -> dict:  # fmt: skip
    """One flat row of telemetry metrics for a run: :func:`flatten_metrics` of :func:`evaluate_run` (088 tracking, 089 hand
    at ``contact_frame`` vs the reference hand, 090 stability, 091 jitter, T1 reference quality) + :func:`contact_stability_metrics`
    + ``jitter_rms_jerk`` (091 robot jerk RMS over all 29 joints, rad/s^3: H3's naturalness metric) + ``telemetry_layout``.
    For a layout without a reference root (``meta["reference_root"] == "robot"``) the :data:`REFERENCE_ROOT_DEGENERATE`
    keys are dropped (``local_err_at_contact_mm`` = pressing wrist vs the reference wrist in the pelvis frame stays).

    There (API-2's recorder) the tracking columns are different metrics from SONIC's 088 ones, and ``mpjpe_l_mm`` differs
    from API-2's own ``ExecutionResult.metrics["mpjpe_l_mm"]`` (``tracking.telemetry.mpjpe_l`` on the tracker's record; the
    column the reports use). (1) The reference is posed at the robot's measured pelvis POSE, so ``mpjpe_l_mm`` (with
    ``_median``, ``_max`` and the subsets) leaves out the robot-vs-reference pelvis orientation error that SONIC's
    translation-only root subtraction keeps. ``vel_dist`` / ``accel_dist`` have no root subtraction (world positions), so
    there they leave out the robot-vs-reference pelvis velocity / acceleration error and pick up the robot's own pelvis
    motion on the bodies that do not move with it. (2) ``n_frames`` counts every recorder row before the first termination,
    including the tracker's lead-in blend and end-hold rows that API-2 leaves out. ``mpjpe_pa`` is rotation invariant, so
    only (2) applies to it. The eval README "Definitions" gives the definitions and the measured gaps.

    Example:
        >>> from agentic_humanoids.eval.telemetry import from_arrays, synthetic_api2_arrays
        >>> r = telemetry_row(from_arrays(synthetic_api2_arrays(T=60)), contact_frame=30)
        >>> r["telemetry_layout"], r["mpjpe_l_mm"], r["fell_int"], r["press_episodes"], "mpjpe_g_mm" in r, r["local_err_at_contact_mm"]
        ('api2', 0.0, 0, 1, False, 0.0)
        >>> a = synthetic_api2_arrays(T=60); a["root_quat"][:] = [np.cos(0.0175), 0.0, np.sin(0.0175), 0.0]   # pelvis pitched 2 deg
        >>> r = telemetry_row(from_arrays(a)); r["mpjpe_l_mm"], r["n_frames"]   # joints exact: the tilt is not counted here
        (0.0, 60)
    """
    row = flatten_metrics(evaluate_run(tel, contact_frame=contact_frame, side=side, cfg=cfg))
    row.update(contact_stability_metrics(tel, press_threshold_m, force_threshold_n, side))
    row["jitter_rms_jerk"] = row.get("jerk_rms_robot_all")
    row["telemetry_layout"] = tel.layout
    if tel.meta.get("reference_root") == "robot":
        row = {k: v for k, v in row.items() if not k.startswith(REFERENCE_ROOT_DEGENERATE)}
    row.pop("key", None)
    return row
