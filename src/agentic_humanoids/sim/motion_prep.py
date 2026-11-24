"""Convert DreamControl TrajGen motions into SONIC motion-lib PKLs and derive each motion's button target.

Adapted from internal/Investigations/Incompatibilty_test/scripts/dreamcontrol_to_sonic_motionlib.py
(27->29 DoF name mapping, pose_aa = axis*q, xyzw root quaternion, fps=20) and merge_motionlibs.py
(+0.035 m ground-height fix on root z; required, 0/14 clips survive without it).

Runs in the **trajgen** env (``.envs/trajgen``: needs torch/jaxlie unpickling, yourdfpy, joblib, scipy).
Its outputs (motion PKL + ``targets.json``) are plain numpy/JSON and are consumed in the sonic env.

For every motion it computes, by forward kinematics of the SONIC URDF (the exact robot the policy
controls) at the DreamControl ``grab_idx`` (the contact frame):
  * the hand (left/right) whose palm frame is closest to DreamControl's ``hit_pos``,
  * the hand's collision vertices in the world frame (merged Dex3 hand, see hand_geometry.py),
  * the button placement (see placement.py): ``hit_pos`` is *recomputed from FK*, not trusted from the pkl.

Example (CLI):
    JAX_PLATFORMS=cpu .envs/trajgen/bin/python -I scripts/sim/prepare_open_loop_clips.py \\
        --out runs/sim/clips_v1 --ids 0 10 11 12 7 15
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .config import REPO_ROOT, ButtonSceneConfig
from .hand_geometry import URDF as SONIC_URDF
from .hand_geometry import load_hand_vertices
from .placement import place_button_from_hand_vertices, transform_points

GROUND_FIX_M = 0.035
DC_FPS = 20
SONIC_FPS = 50
# DreamControl 27-DoF order (== SONIC MuJoCo order minus waist_roll / waist_pitch)
DC_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint",
    "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint",
    "right_ankle_roll_joint", "waist_yaw_joint", "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
SONIC_MJ_JOINTS = DC_JOINTS[:13] + ["waist_roll_joint", "waist_pitch_joint"] + DC_JOINTS[13:]
DOF_AXIS = np.array(
    [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0]] * 2
    + [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    + [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]] * 2,
    dtype=np.float32,
)
PALM_OFFSET = np.array([0.0415, -0.003, 0.0])  # palm (== DC rubber_hand) frame in wrist_yaw_link


def _np(x) -> np.ndarray:
    if hasattr(x, "wxyz_xyz"):
        return np.asarray(x.wxyz_xyz)
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def load_dc_pkl(path: str | Path) -> dict:
    """Unpickle a DreamControl ``*_n.pkl`` into plain numpy (trajgen env only).

    Returns:
        dict with ``joints`` (T,27), ``root`` (T,7 = wxyz + xyz), ``target`` (3,), ``grab_idx`` (int),
        ``target_key``.

    Example:
        >>> d = load_dc_pkl("runs/trajgen/baseline/TrajGen/sample/Button_Press_sim2/0_n.pkl")  # doctest: +SKIP
        >>> d["joints"].shape, d["root"].shape, d["target_key"]                                # doctest: +SKIP
        ((215, 27), (215, 7), 'hit_pos')
    """
    with open(path, "rb") as fh:
        d = pickle.load(fh)  # noqa: S301 (our own generated file)
    key = next(k for k in ("hit_pos", "grab_pos", "kick_pos", "sit_pos", "ground_grab_pos") if k in d)
    return {
        "joints": _np(d["joints"]).astype(np.float64),
        "root": _np(d["global_pose"]).astype(np.float64),
        "target": _np(d[key]).astype(np.float64),
        "grab_idx": int(_np(d["grab_idx"])),
        "target_key": key,
    }


def dc_to_sonic_arrays(dc: dict, z_offset: float = GROUND_FIX_M) -> dict:
    """DreamControl arrays -> SONIC-order arrays (29 DoF), with the ground-height fix applied.

    Args:
        dc: output of :func:`load_dc_pkl` (or any dict with ``joints`` (T,27) and ``root`` (T,7)).
        z_offset: added to root z (DreamControl's ankle-origin ground vs SONIC's foot-sole ground).

    Returns:
        dict ``dof`` (T,29 MuJoCo order, waist roll/pitch = 0), ``root_trans`` (T,3), ``root_quat_xyzw`` (T,4).

    Example:
        >>> dc = {"joints": np.zeros((2, 27)), "root": np.array([[1, 0, 0, 0, 0, 0, 0.74]] * 2)}
        >>> a = dc_to_sonic_arrays(dc); a["dof"].shape, float(a["root_trans"][0, 2])
        ((2, 29), 0.775)
    """
    j27 = np.asarray(dc["joints"], dtype=np.float32)
    gp = np.asarray(dc["root"], dtype=np.float64)
    dof = np.zeros((j27.shape[0], 29), dtype=np.float32)
    for i, n in enumerate(DC_JOINTS):
        dof[:, SONIC_MJ_JOINTS.index(n)] = j27[:, i]
    q = gp[:, [1, 2, 3, 0]]
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    trans = gp[:, 4:7].copy()
    trans[:, 2] += z_offset
    return {"dof": dof, "root_trans": trans, "root_quat_xyzw": q}


def make_motionlib_entry(arr: dict, fps: int = DC_FPS) -> dict:
    """SONIC motion-lib entry (root_trans_offset, root_rot xyzw, pose_aa (T,30,3), dof, fps).

    Example:
        >>> a = {"dof": np.zeros((3, 29), np.float32), "root_trans": np.zeros((3, 3)),
        ...      "root_quat_xyzw": np.array([[0, 0, 0, 1.0]] * 3)}
        >>> sorted(make_motionlib_entry(a))[:3], make_motionlib_entry(a)["pose_aa"].shape
        (['dof', 'fps', 'pose_aa'], (3, 30, 3))
    """
    dof, T = arr["dof"], arr["dof"].shape[0]
    pose_aa = np.zeros((T, 30, 3), dtype=np.float32)
    pose_aa[:, 1:, :] = DOF_AXIS[None] * dof[:, :, None]
    pose_aa[:, 0, :] = Rotation.from_quat(arr["root_quat_xyzw"]).as_rotvec()
    return {
        "root_trans_offset": arr["root_trans"].astype(np.float32),
        "pose_aa": pose_aa,
        "dof": dof.astype(np.float32),
        "root_rot": arr["root_quat_xyzw"].astype(np.float32),
        "smpl_joints": np.zeros((T, 24, 3), dtype=np.float32),
        "fps": fps,
    }


class SonicFK:
    """Forward kinematics of the SONIC G1 URDF (yourdfpy). Trajgen env only (yourdfpy is not in the sonic env).

    Example (trajgen env):
        >>> fk = SonicFK()                                           # doctest: +SKIP
        >>> pos, R = fk.link_pose("right_wrist_yaw_link", np.zeros(29), np.zeros(3), np.array([1., 0, 0, 0]))  # doctest: +SKIP
        >>> pos.shape, R.shape                                       # doctest: +SKIP
        ((3,), (3, 3))
    """

    def __init__(self) -> None:
        import yourdfpy

        self.urdf = yourdfpy.URDF.load(str(SONIC_URDF), build_scene_graph=True, load_meshes=False)

    def link_pose(self, link: str, dof29: np.ndarray, root_pos: np.ndarray, root_quat_wxyz: np.ndarray):
        """World pose (pos (3,), rotation matrix (3,3)) of ``link`` for a pelvis pose + 29 joints.

        Example (trajgen env):
            >>> p, R = SonicFK().link_pose('right_wrist_yaw_link', np.zeros(29), np.zeros(3), np.array([1., 0, 0, 0]))  # doctest: +SKIP
            >>> p.shape, R.shape  # doctest: +SKIP
            ((3,), (3, 3))
        """
        self.urdf.update_cfg(dict(zip(SONIC_MJ_JOINTS, np.asarray(dof29, dtype=np.float64))))
        T = self.urdf.get_transform(link, "pelvis")
        Rr = Rotation.from_quat(np.asarray(root_quat_wxyz)[[1, 2, 3, 0]]).as_matrix()
        return Rr @ T[:3, 3] + root_pos, Rr @ T[:3, :3]


def derive_button_target(
    dc: dict, arr: dict, fk: SonicFK, cfg: ButtonSceneConfig, face_robot: bool = True
) -> dict:
    """Recompute the motion's contact point by FK and place the button there.

    Args:
        dc: loaded DreamControl clip (``target`` in DreamControl world, ground at ankle origin).
        arr: output of :func:`dc_to_sonic_arrays` (SONIC world, +0.035 applied).
        fk: :class:`SonicFK`.
        cfg: scene config (placement parameters).
        face_robot: wall yaw = pelvis heading at the contact frame (wall faces the robot) else 0.

    Returns:
        JSON-serialisable dict: ``side``, ``contact_frame_dc`` (20 Hz), ``contact_frame`` (50 Hz),
        ``hit_pos_dc`` (+0.035 z), ``palm_at_contact``, ``palm_to_hit_m``, ``button_face_center``,
        ``wall_yaw``, ``contact_point`` (hand patch centroid), ``wrist_pos``/``wrist_quat_wxyz`` of the
        chosen hand at the contact frame, ``pelvis_at_contact`` and ``penetration_m`` (the commanded penetration the
        button was placed with, ``cfg.placement.penetration_m``; reported by ``analysis.analyze_run``).

    Example (a stub FK stands in for :class:`SonicFK`, so this runs in any env):
        >>> class StubFK:   # wrists 0.3 m ahead of the pelvis, 0.2 m to the side, identity rotation
        ...     def link_pose(self, link, dof29, root_pos, root_quat_wxyz):
        ...         return np.asarray(root_pos) + [0.3, -0.2 if link.startswith("right") else 0.2, 0.3], np.eye(3)
        >>> arr = dc_to_sonic_arrays({"joints": np.zeros((4, 27)), "root": np.array([[1, 0, 0, 0, 0, 0, 0.74]] * 4)})
        >>> t = derive_button_target({"target": np.array([0.35, -0.2, 1.1]), "grab_idx": 2}, arr, StubFK(),
        ...                          ButtonSceneConfig())
        >>> t["side"], t["contact_frame"], t["penetration_m"], round(t["palm_to_hit_m"], 3)
        ('right', 5, 0.0075, 0.061)
    """
    gi = int(dc["grab_idx"])
    rp, rq = arr["root_trans"][gi], arr["root_quat_xyzw"][gi][[3, 0, 1, 2]]
    hit = dc["target"] + np.array([0.0, 0.0, GROUND_FIX_M])
    best = None
    for side in ("left", "right"):
        wp, wR = fk.link_pose(f"{side}_wrist_yaw_link", arr["dof"][gi], rp, rq)
        palm = wp + wR @ PALM_OFFSET
        dist = float(np.linalg.norm(palm - hit))
        if best is None or dist < best[0]:
            best = (dist, side, wp, wR, palm)
    dist, side, wp, wR, palm = best
    wq_xyzw = Rotation.from_matrix(wR).as_quat()
    wq = wq_xyzw[[3, 0, 1, 2]]
    V = transform_points(load_hand_vertices(side), wp, wq)
    yaw = float(Rotation.from_quat(arr["root_quat_xyzw"][gi]).as_euler("zyx")[0]) if face_robot else 0.0
    pl = place_button_from_hand_vertices(V, yaw, cfg.placement.penetration_m, cfg.placement.patch_depth_m)
    return {
        "side": side,
        "contact_frame_dc": gi,
        "contact_frame": int(round(gi * SONIC_FPS / DC_FPS)),
        "hit_pos_dc": hit.tolist(),
        "palm_at_contact": palm.tolist(),
        "palm_to_hit_m": dist,
        "button_face_center": pl.face_center.tolist(),
        "wall_yaw": pl.yaw,
        "contact_point": pl.contact_point.tolist(),
        "wrist_pos": wp.tolist(),
        "wrist_quat_wxyz": wq.tolist(),
        "pelvis_at_contact": rp.tolist(),
        "penetration_m": float(cfg.placement.penetration_m),
    }


def prepare_clips(src_dir: str | Path, ids: list[int], out_dir: str | Path, cfg: ButtonSceneConfig | None = None,
                  face_robot: bool = True) -> Path:
    """Convert clips ``<src_dir>/<id>_n.pkl`` and write ``motions.pkl`` + ``targets.json`` to ``out_dir``.

    Returns:
        path of ``targets.json`` (dict: motion key -> {id, T, button target ...}). Motion keys are
        ``bp_<id>`` in the PKL; the SONIC loader keeps insertion order, so env i runs ``keys[i]``.

    Example (trajgen env; needs the generated Button_Press clips):
        >>> prepare_clips("runs/trajgen/baseline/TrajGen/sample/Button_Press_sim2", [0], "/tmp/x")  # doctest: +SKIP
        PosixPath('/tmp/x/targets.json')
    """
    import joblib

    cfg = cfg or ButtonSceneConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fk = SonicFK()
    motions, targets = {}, {}
    for i in ids:
        key = f"bp_{i}"
        dc = load_dc_pkl(Path(src_dir) / f"{i}_n.pkl")
        arr = dc_to_sonic_arrays(dc)
        motions[key] = make_motionlib_entry(arr)
        t = derive_button_target(dc, arr, fk, cfg, face_robot)
        t.update(id=i, T_dc=int(arr["dof"].shape[0]), src=str(Path(src_dir) / f"{i}_n.pkl"))
        targets[key] = t
    joblib.dump(motions, out / "motions.pkl", compress=True)
    (out / "targets.json").write_text(json.dumps(targets, indent=1))
    return out / "targets.json"


def make_standing_motion(dc_pkl: str | Path, seconds: float = 16.0, fps: int = SONIC_FPS) -> dict:
    """A static standing reference (frame 0 of a DreamControl clip, held) as a SONIC motion-lib entry.

    Used by sim tests (no false positive on N seconds of standing, scene probe tests).

    Example:
        >>> e = make_standing_motion("runs/trajgen/baseline/TrajGen/sample/Button_Press_sim2/0_n.pkl", 1.0)  # doctest: +SKIP
        >>> e["dof"].shape                                                                                    # doctest: +SKIP
        (50, 29)
    """
    dc = load_dc_pkl(dc_pkl)
    arr = dc_to_sonic_arrays(dc)
    n = int(seconds * fps)
    rep = {
        "dof": np.repeat(arr["dof"][:1], n, axis=0),
        "root_trans": np.repeat(arr["root_trans"][:1], n, axis=0),
        "root_quat_xyzw": np.repeat(arr["root_quat_xyzw"][:1], n, axis=0),
    }
    return make_motionlib_entry(rep, fps=fps)


__all__ = ["load_dc_pkl", "dc_to_sonic_arrays", "make_motionlib_entry", "prepare_clips", "SonicFK", "REPO_ROOT"]
_ = os  # keep import for CLI wrappers
