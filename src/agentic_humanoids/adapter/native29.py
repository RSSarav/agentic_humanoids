"""Native free-waist 29-DOF retarget (issue 153, eval arm R29) and its transfer onto a pipeline reference.

The pipeline retargets DreamControl's human motion to the 27-DOF G1 (waist roll/pitch fixed) and zero-pads to 29. The
native alternative solves DreamControl's **unchanged** PyRoki objective (``retarget_helpers._utils.solve_retargeting``,
same weights, same keypoints, same pick point) with ``g1_29dof.urdf`` (identical links; waist roll/pitch revolute).

``DualRetargeter`` solves the same human motion with both models (A27, A29). A pipeline reference R27 is more than the
retarget: DreamControl's refine prepends a hold + blend, holds the grab frame (``freeze``), returns the arm after the
press; motiongen's stand pipeline additionally re-optimises the right arm and applies the target-correcting arm IK.
Instead of re-implementing every task's post-processing for 29 joints, R29 is R27 plus the free-waist difference of the
two solves on the frames the pipeline took from the retarget (:func:`transfer_delta`):

    R29[f] = R27[f] + w[f] * (A29[s(f)] - A27[s(f)])     (joints in ``transfer.joints``; root too for approach clips)

with ``s(f)`` the solver frame behind pipeline frame ``f`` (:func:`solver_frame_map`) and ``w`` the refine's own blend
weight (0 on the hold, linear over the blend, 1 after). Where the refine copied the retarget unchanged and A27 equals the
shipped solve, R29 is exactly the native 29-DOF solve. Native references keep a non-zero waist, so they bypass the
strict adapter exporter and go to tracking directly (adapter.md).

Pure-numpy helpers run anywhere; :class:`DualRetargeter` needs the trajgen env (jax, pyroki).

Example:
    >>> import numpy as np
    >>> s, w = solver_frame_map(30, pause=10, interp=10, start_from=0, bt=3, freeze=2, n_solver=12)
    >>> s[18:26].tolist(), w[[0, 9, 10, 14, 19, 20]].round(3).tolist()
    ([0, 0, 0, 1, 2, 3, 3, 3], [0.0, 0.0, 0.0, 0.444, 1.0, 1.0])
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

__all__ = [
    "load_native29_config", "to_mj29", "solver_frame_map", "alignment_residual", "choose_layout", "transfer_delta", "is_aligned",
    "DualRetargeter", "SMPL_TO_G1_LINKS",
]  # fmt: skip

#: SMPL joint -> G1 link pairs of the upstream retarget (``get_humanoid_retarget_indices_g1_27dof``)
SMPL_TO_G1_LINKS = (
    ("pelvis", "pelvis_contour_link"), ("left_hip", "left_hip_pitch_link"), ("right_hip", "right_hip_pitch_link"),
    ("left_knee", "left_knee_link"), ("right_knee", "right_knee_link"), ("left_ankle", "left_ankle_roll_link"),
    ("right_ankle", "right_ankle_roll_link"), ("left_shoulder", "left_shoulder_roll_link"),
    ("right_shoulder", "right_shoulder_roll_link"), ("left_elbow", "left_elbow_link"), ("right_elbow", "right_elbow_link"),
    ("left_wrist", "left_wrist_yaw_link"), ("right_wrist", "right_wrist_yaw_link"),
)  # fmt: skip
_LEGS = list(range(12))


def load_native29_config(overrides: list[str] | None = None) -> dict[str, Any]:
    """``configs/adapter/native29.yaml`` as a dict.

    Example:
        >>> c = load_native29_config(); c["layout"]["stand"]["start_from"], c["transfer"]["stand"]["joints"]
        (10, [12, 13, 14])
    """
    from agentic_humanoids.common.config import load_config_dict

    return load_config_dict("adapter/native29", overrides)


def to_mj29(q: np.ndarray, names: list[str]) -> np.ndarray:
    """Columns named ``names`` -> (T, 29) MuJoCo order; joints not in ``names`` (waist roll/pitch of the 27 model) = 0.

    Example:
        >>> from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES
        >>> names = [n for n in G1_JOINT_NAMES if n not in ("waist_roll_joint", "waist_pitch_joint")]
        >>> out = to_mj29(np.arange(27.0)[None], names); out.shape, out[0, 12:16].tolist()
        ((1, 29), [12.0, 0.0, 0.0, 13.0])
    """
    from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES

    q = np.asarray(q, dtype=np.float64)
    out = np.zeros((q.shape[0], 29))
    idx = {n: i for i, n in enumerate(G1_JOINT_NAMES)}
    for c, n in enumerate(names):
        out[:, idx[n]] = q[:, c]
    return out


def solver_frame_map(T_ref: int, *, pause: int, interp: int, start_from: int, bt: int, freeze: int,
                     n_solver: int) -> tuple[np.ndarray, np.ndarray]:
    """Solver frame ``s(f)`` behind every pipeline frame and the refine's blend weight ``w(f)``.

    Pipeline frame ``f >= pause + interp`` is retarget-output frame ``k = f - pause - interp + start_from``; the retarget
    post-process held the grab frame ``bt`` for ``freeze`` frames, so ``s = k`` before ``bt``, ``bt`` while frozen and
    ``k - freeze`` after. Hold frames map to the first motion frame with ``w = 0``; blend frames ramp ``w`` like the refine
    (``linspace(0, 1, interp)``). ``s`` is clipped to ``[0, n_solver - 1]``.

    Example:
        >>> s, w = solver_frame_map(25, pause=2, interp=3, start_from=1, bt=4, freeze=3, n_solver=40)
        >>> s[:9].tolist(), w[:6].tolist()
        ([1, 1, 1, 1, 1, 1, 2, 3, 4], [0.0, 0.0, 0.0, 0.5, 1.0, 1.0])
    """
    n0 = pause + interp
    f = np.arange(T_ref)
    k = np.maximum(f - n0, 0) + start_from
    s = np.where(k < bt, k, np.where(k < bt + freeze, bt, k - freeze))
    s = np.clip(s, 0, n_solver - 1).astype(int)
    w = np.ones(T_ref)
    w[:pause] = 0.0
    if interp > 1:
        w[pause:n0] = np.linspace(0.0, 1.0, interp)
    elif interp == 1:
        w[pause:n0] = 1.0
    return s, w


def alignment_residual(ref_q: np.ndarray, a_q: np.ndarray, s: np.ndarray, frames: np.ndarray,
                       joints: list[int] | None = None) -> float:
    """RMS joint difference (rad) between pipeline frames and the solver frames they map to (default: leg joints).

    Example:
        >>> a = np.random.default_rng(0).normal(size=(10, 29)); s = np.arange(10)
        >>> alignment_residual(a, a, s, np.arange(10))
        0.0
    """
    j = _LEGS if joints is None else list(joints)
    d = np.asarray(ref_q)[frames][:, j] - np.asarray(a_q)[s[frames]][:, j]
    return float(np.sqrt(np.mean(d * d)))


def choose_layout(ref_q: np.ndarray, a27_q: np.ndarray, contact_frame: int, kind: str,
                  cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Pick the frame layout (freeze length) that best aligns A27 with the pipeline reference.

    ``bt`` (grab frame of the retarget output) = ``contact_frame - pause - interp + start_from``. For ``approach`` clips
    the freeze candidates are scored by the leg-joint residual (the legs are copied unchanged by DreamControl's refine);
    ``stand`` references hold the legs at the default pose, so the configured layout is used and the waist-yaw residual is
    reported instead.

    Example:
        >>> rng = np.random.default_rng(1); a = rng.normal(size=(40, 29))
        >>> s, _ = solver_frame_map(45, pause=10, interp=10, start_from=0, bt=12, freeze=10, n_solver=40)
        >>> lay = choose_layout(a[s], a, contact_frame=32, kind="approach"); lay["freeze"], lay["residual_rad"]
        (10, 0.0)
    """
    cfg = cfg or load_native29_config()
    L = cfg["layout"]
    P, I = int(L["pause"]), int(L["interp"])
    lk = L[kind]
    st = int(lk["start_from"])
    bt = int(contact_frame) - P - I + st
    T = len(ref_q)
    frames = np.arange(P + I, T)
    best = None
    for F in lk["freeze_candidates"]:
        s, w = solver_frame_map(T, pause=P, interp=I, start_from=st, bt=bt, freeze=int(F), n_solver=len(a27_q))
        jj = _LEGS if kind == "approach" else [12]
        r = alignment_residual(ref_q, a27_q, s, frames, jj)
        if best is None or r < best["residual_rad"]:
            best = {"freeze": int(F), "bt": bt, "start_from": st, "s": s, "w": w, "residual_rad": r,
                    "residual_joints": "legs" if kind == "approach" else "waist_yaw"}
    best["warn"] = not is_aligned(best["residual_rad"], kind, cfg)
    return best


def is_aligned(residual_rad: float, kind: str, cfg: dict[str, Any] | None = None) -> bool:
    """True when the A27-vs-pipeline residual of a sample is within the configured tolerance for its layout ``kind``.

    Example:
        >>> is_aligned(0.07, "stand"), is_aligned(0.07, "approach"), is_aligned(0.2, "stand")
        (True, False, False)
    """
    tol = (cfg or load_native29_config()).get("alignment_warn_rad", 0.05)
    return bool(residual_rad <= float(tol[kind] if isinstance(tol, dict) else tol))


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)  # fmt: skip


def transfer_delta(ref: dict[str, np.ndarray], a27: dict[str, np.ndarray], a29: dict[str, np.ndarray], s: np.ndarray,
                   w: np.ndarray, joints: list[int] | str = "all", root: bool = True) -> dict[str, np.ndarray]:
    """``R29 = R27 + w * (A29[s] - A27[s])`` on ``joints`` (and the root when ``root``); see the module doc.

    ``ref``/``a27``/``a29``: dicts with ``q`` (T,29) MuJoCo order, ``root_pos`` (T,3), ``root_quat`` (T,4 wxyz). The root
    rotation difference is a world-frame rotation ``q29 * q27^-1`` scaled by ``w`` (slerp from identity).

    Example:
        >>> T = 4; z = lambda n: np.zeros((n, 29))
        >>> ref = {"q": z(T), "root_pos": np.zeros((T, 3)), "root_quat": np.tile([1.0, 0, 0, 0], (T, 1))}
        >>> a27 = {"q": z(2), "root_pos": np.zeros((2, 3)), "root_quat": np.tile([1.0, 0, 0, 0], (2, 1))}
        >>> a29 = {k: v.copy() for k, v in a27.items()}; a29["q"][:, 13] = 0.1; a29["root_pos"][:, 2] = 0.01
        >>> out = transfer_delta(ref, a27, a29, np.array([0, 0, 1, 1]), np.array([0.0, 0.5, 1.0, 1.0]))
        >>> out["q"][:, 13].tolist(), out["root_pos"][:, 2].round(3).tolist()
        ([0.0, 0.05, 0.1, 0.1], [0.0, 0.005, 0.01, 0.01])
    """
    from scipy.spatial.transform import Rotation

    q = np.array(ref["q"], dtype=np.float64, copy=True)
    dq = np.asarray(a29["q"])[s] - np.asarray(a27["q"])[s]
    jj = list(range(29)) if joints == "all" else list(joints)
    q[:, jj] += w[:, None] * dq[:, jj]
    pos = np.array(ref["root_pos"], dtype=np.float64, copy=True)
    quat = np.array(ref["root_quat"], dtype=np.float64, copy=True)
    if root:
        pos += w[:, None] * (np.asarray(a29["root_pos"])[s] - np.asarray(a27["root_pos"])[s])
        q27 = np.asarray(a27["root_quat"], dtype=np.float64)[s]
        q29 = np.asarray(a29["root_quat"], dtype=np.float64)[s]
        inv27 = q27 * np.array([1.0, -1.0, -1.0, -1.0])
        dR = Rotation.from_quat(_quat_mul(q29, inv27)[:, [1, 2, 3, 0]]).as_rotvec() * w[:, None]
        dq_w = Rotation.from_rotvec(dR).as_quat()[:, [3, 0, 1, 2]]
        quat = _quat_mul(dq_w, quat)
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    return {"q": q, "root_pos": pos, "root_quat": quat}


class DualRetargeter:
    """DreamControl's PyRoki retarget, imported unchanged, with the 27-DOF and the 29-DOF (free waist) G1 (trajgen env).

    Example (trajgen env; the first solve per model compiles for a few minutes, the XLA cache keeps it)::

        rt = DualRetargeter()
        a27 = rt.solve(motion_xyz, hint, "Button_Press", "27")     # motion_xyz (22,3,N) HumanML3D, hint (N,22,3)
        a29 = rt.solve(motion_xyz, hint, "Button_Press", "29")
        a29["q"].shape, float(abs(a29["q"][:, 13:15]).max()) > 0    # ((N-1, 29), True)
    """

    def __init__(self, cfg: dict[str, Any] | None = None):
        from agentic_humanoids.common.runs import repo_root
        from agentic_humanoids.motiongen.trajgen_env import ensure_retarget_helpers_on_path

        self.cfg = cfg or load_native29_config()
        ensure_retarget_helpers_on_path()
        import jax
        import pyroki as pk
        import yourdfpy
        from retarget_helpers._utils import create_conn_tree, get_humanoid_retarget_indices_g1_27dof

        cache = self.cfg.get("jax_cache_dir")
        if cache:
            d = repo_root() / cache
            d.mkdir(parents=True, exist_ok=True)
            jax.config.update("jax_compilation_cache_dir", str(d))
            jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
        self.models: dict[str, dict[str, Any]] = {}
        self.smpl_idx, g1_idx = get_humanoid_retarget_indices_g1_27dof()
        for key in ("27", "29"):
            urdf = yourdfpy.URDF.load(str(repo_root() / self.cfg[f"urdf_{key}"]))
            robot = pk.Robot.from_urdf(urdf)
            names = list(robot.links.names)
            idx = np.array([names.index(g) for _, g in SMPL_TO_G1_LINKS], dtype=np.int32)
            if not np.array_equal(idx, np.asarray(g1_idx)):
                raise RuntimeError(f"link indices of {key}-DOF model differ from upstream g1 list")
            self.models[key] = {"robot": robot, "coll": pk.collision.RobotCollision.from_urdf(urdf),
                                "mask": create_conn_tree(robot, g1_idx), "g1_idx": g1_idx,
                                "names": list(robot.joints.actuated_names)}  # fmt: skip

    def solve(self, motion_xyz: np.ndarray, hint: np.ndarray, weights: str | dict, which: str) -> dict[str, Any]:
        """Solve one human motion with the ``which`` ("27" | "29") model.

        Args:
            motion_xyz: (22, 3, N) HumanML3D joints (OmniControl output; ``results.npy['motion'][i]``).
            hint: (N, 22, 3) hint as the upstream retarget scripts read it (only the pick-point quirk uses it).
            weights: task name in ``cfg.weights`` or a RetargetingWeights dict.
            which: "27" (pipeline model) or "29" (free waist).

        Returns:
            ``{"q": (N-1, 29) MuJoCo order, "root_pos": (N-1, 3), "root_quat": (N-1, 4) wxyz, "solve_s"}`` in the
            retarget's world (before any grounding / freeze post-process).
        """
        import jax.numpy as jnp
        import jaxlie
        import pyroki as pk
        from retarget_helpers._utils import SMPL_JOINT_NAMES, RetargetingWeights, foot_detect, solve_retargeting

        m = self.models[which]
        c = self.cfg
        rot = np.array(c["rot_mat"], dtype=np.float64)
        kp_ = np.asarray(motion_xyz, dtype=np.float64).transpose(2, 0, 1)[None]          # (1, N, 22, 3)
        kp = np.einsum("ij,ankj->anki", rot, kp_)
        is_l, is_r = foot_detect(kp, thres=float(c["foot_thres"]))
        kp = kp[:, 1:]
        hm = pk.collision.Heightmap(pose=jaxlie.SE3.identity(), size=jnp.array([0.01, 0.01, 1.0]),
                                    height_data=np.zeros((100, 100), dtype=np.float32))
        K, T = kp.shape[:2]
        lf, rf = SMPL_JOINT_NAMES.index("left_foot"), SMPL_JOINT_NAMES.index("right_foot")
        lkp = hm.project_points(kp[..., lf, :].reshape(-1, 3)).reshape(K, T, 3)
        rkp = hm.project_points(kp[..., rf, :].reshape(-1, 3)).reshape(K, T, 3)
        wts = c["weights"][weights] if isinstance(weights, str) else weights
        pick = jnp.array([0.0, 0.0, 0.0])
        hi = int(c["right_hand_index"])
        for jp in np.asarray(hint)[1:]:                     # upstream quirk: raw hint, first frame with right hand z > 0
            if jp[hi][2] > 0.0:
                pick = jnp.array(jp[hi])
                break
        t0 = time.time()
        Ts, joints = solve_retargeting(
            robot=m["robot"], robot_coll=m["coll"], target_keypoints=kp[0], is_left_foot_contact=is_l[0],
            is_right_foot_contact=is_r[0], left_foot_keypoints=lkp[0], right_foot_keypoints=rkp[0],
            smpl_joint_retarget_indices=self.smpl_idx, g1_joint_retarget_indices=m["g1_idx"], smpl_mask=m["mask"],
            heightmap=hm, weights=RetargetingWeights(**wts), pick_point=pick)  # fmt: skip
        q = to_mj29(np.asarray(joints), m["names"])
        return {"q": q, "root_pos": np.asarray(Ts.translation(), dtype=np.float64),
                "root_quat": np.asarray(Ts.rotation().wxyz, dtype=np.float64), "solve_s": time.time() - t0}
