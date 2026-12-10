"""Articulated Dex3 hands on SONIC's G1 (physics grasp; tracking ``hand_model: dex3``).

SONIC's G1 asset (``main.urdf``) merges the Dex3 fingers into ``<side>_wrist_yaw_link`` (every hand joint is
``type="fixed"``). This module builds a variant of THAT URDF in which only the 14 finger joints become revolute
(:func:`build_dex3_urdf`; body links, masses, inertias and collision shapes unchanged), swaps it into SONIC's env cfg
at launch (:func:`install_dex3_patch`, an app hook: nothing under ``submodules/`` is edited) and drives the fingers
with their own implicit PD actuator (:class:`FingerDriver`).

What the patch changes in SONIC's env cfg (``ModularTrackingEnvCfg.override_settings`` is wrapped):

* ``scene.robot``: spawn the generated URDF; extra actuator group ``dex3_fingers`` (``configs/sim/dex3_hand.yaml``
  gains / effort limits), finger joints start at the ``open`` pose; the hand self-collision pairs of ``filter_pairs``
  (the palm hull overlaps thumb_1 at the open pose) are filtered on the spawned prims;
* ``actions.joint_pos.joint_names``: the 29 body joints by name (SONIC's Isaac Lab order), so the policy's 29 actions
  map to the same joints as before and never to a finger;
* every joint observation term (``joint_pos_rel``, ``joint_vel_rel``, ...): ``asset_cfg`` restricted to the 29 body
  joints by name (the policy input keeps its size and order);
* ``commands.motion.motion_lib_num_dof = 29`` and ``hand_default_positions`` = the open pose (SONIC's own
  motion-lib / robot DOF-mismatch path: resets write the 29 body joints from the motion, the fingers open).

Pure helpers (config, poses, URDF rewrite) run anywhere; the patch and the driver need the sonic env (Isaac Lab).

Example:
    >>> cfg = Dex3HandConfig.from_yaml()
    >>> finger_joint_names("right")[:2]
    ['right_hand_thumb_0_joint', 'right_hand_thumb_1_joint']
    >>> hand_pose(cfg, "left", 1.0)["left_hand_index_1_joint"], hand_pose(cfg, "right", 1.0)["right_hand_index_1_joint"]
    (-1.6, 1.6)
"""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel

from .paths import repo_root, sonic_dir

DEFAULT_YAML = repo_root() / "configs" / "sim" / "dex3_hand.yaml"
SIDES = ("left", "right")
#: joints whose closing direction flips on the left hand (URDF limits are mirrored: right index_1 [0, 1.745], left
#: index_1 [-1.745, 0]); thumb_0 (abduction about the palm y axis) has symmetric limits and keeps its sign
MIRRORED = ("thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
#: SONIC's 29 body joints in its Isaac Lab order (``gear_sonic.envs.env_utils.joint_utils.G1_ISAACLab_ORDER``)
BODY_JOINTS_IL = [
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint", "left_hip_roll_joint", "right_hip_roll_joint",
    "waist_roll_joint", "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint", "left_knee_joint",
    "right_knee_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint", "left_ankle_pitch_joint",
    "right_ankle_pitch_joint", "left_shoulder_roll_joint", "right_shoulder_roll_joint", "left_ankle_roll_joint",
    "right_ankle_roll_joint", "left_shoulder_yaw_joint", "right_shoulder_yaw_joint", "left_elbow_joint",
    "right_elbow_joint", "left_wrist_roll_joint", "right_wrist_roll_joint", "left_wrist_pitch_joint",
    "right_wrist_pitch_joint", "left_wrist_yaw_joint", "right_wrist_yaw_joint",
]  # fmt: skip
#: SONIC's hand-joint order for ``hand_default_positions`` (``joint_utils.G1_HAND_JOINTS``)
SONIC_HAND_ORDER = [f"{s}_hand_{n}_joint" for s in SIDES
                    for n in ("index_0", "index_1", "middle_0", "middle_1", "thumb_0", "thumb_1", "thumb_2")]
_JOINT_OBS = {"joint_pos_rel", "joint_vel_rel", "joint_pos", "joint_vel", "joint_pos_limit_normalized", "joint_effort"}


class Dex3HandConfig(BaseModel):
    """Finger actuators and poses (``configs/sim/dex3_hand.yaml``).

    Example:
        >>> c = Dex3HandConfig.from_yaml(); c.stiffness, c.effort("thumb_0"), c.effort("index_1")
        (3.0, 2.45, 1.4)
    """

    source_urdf: str = "gear_sonic/data/assets/robot_description/urdf/g1/main.urdf"
    out_dir: str = "assets/g1_dex3"
    finger_joints: list[str] = ["thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1"]
    stiffness: float = 3.0
    damping: float = 0.1
    armature: float = 0.001
    velocity_limit: float = 6.0
    effort_limit: dict[str, float] = {"thumb_0": 2.45, "default": 1.4}
    open: dict[str, float] = {}
    close: dict[str, float] = {}
    filter_pairs: list[tuple[str, str]] = []
    close_s: float = 0.5
    open_s: float = 0.3

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_YAML) -> Dex3HandConfig:
        """Load the YAML config.

        Example:
            >>> Dex3HandConfig.from_yaml().close_s
            0.5
        """
        with open(path) as f:
            return cls(**(yaml.safe_load(f) or {}))

    def effort(self, finger: str) -> float:
        """Effort limit (N m) of a finger joint short name.

        Example:
            >>> Dex3HandConfig().effort("thumb_1")
            1.4
        """
        return float(self.effort_limit.get(finger, self.effort_limit.get("default", 1.4)))


def finger_joint_names(side: str, cfg: Dex3HandConfig | None = None) -> list[str]:
    """Full joint names of one hand, in ``cfg.finger_joints`` order.

    Example:
        >>> finger_joint_names("left")[-1]
        'left_hand_middle_1_joint'
    """
    c = cfg or Dex3HandConfig()
    return [f"{side}_hand_{n}_joint" for n in c.finger_joints]


def hand_pose(cfg: Dex3HandConfig, side: str, closure: float) -> dict[str, float]:
    """Joint targets of ``side`` at ``closure`` (0 = open pose, 1 = close pose; right-hand numbers, mirrored left).

    Example:
        >>> c = Dex3HandConfig.from_yaml()
        >>> round(hand_pose(c, "right", 0.5)["right_hand_thumb_1_joint"], 3), hand_pose(c, "left", 0.0)["left_hand_thumb_0_joint"]
        (-0.5, 0.0)
    """
    w = float(np.clip(closure, 0.0, 1.0))
    out = {}
    for n in cfg.finger_joints:
        v = (1 - w) * float(cfg.open.get(n, 0.0)) + w * float(cfg.close.get(n, 0.0))
        out[f"{side}_hand_{n}_joint"] = -v if (side == "left" and n in MIRRORED) else v
    return out


# ------------------------------------------------------------------------------------------------------ URDF variant
def unfix_finger_joints(urdf_text: str, mesh_dir: str | None = None) -> tuple[str, list[str]]:
    """Switch every ``*_hand_<finger>_joint`` with a ``<limit>`` from fixed to revolute (``*_hand_palm_joint`` stays
    fixed); with ``mesh_dir`` the ``package://robot_description/`` mesh prefix becomes that absolute directory.

    Returns the new URDF text and the switched joint names.

    Example:
        >>> t = '<robot name="g"><joint name="right_hand_index_0_joint" type="fixed"><limit lower="0" upper="1"/></joint>' \\
        ...     '<joint name="right_hand_palm_joint" type="fixed"/></robot>'
        >>> new, names = unfix_finger_joints(t); names, 'type="revolute"' in new, new.count('type="fixed"')
        (['right_hand_index_0_joint'], True, 1)
    """
    root = ET.fromstring(urdf_text)
    names = []
    for j in root.findall("joint"):
        n = j.get("name", "")
        if re.fullmatch(r"(left|right)_hand_(thumb|index|middle)_\d_joint", n) and j.get("type") == "fixed" and j.find("limit") is not None:
            j.set("type", "revolute")
            names.append(n)
    if mesh_dir is not None:
        for m in root.iter("mesh"):
            f = m.get("filename", "")
            if f.startswith("package://robot_description/"):
                m.set("filename", str(Path(mesh_dir) / f[len("package://robot_description/"):]))
    return ET.tostring(root, encoding="unicode"), names


def build_dex3_urdf(cfg: Dex3HandConfig | None = None, out_root: Path | None = None) -> Path:
    """Write (once per source-URDF hash) the articulated-finger variant of SONIC's G1 URDF and return its path.

    The file lives under ``cfg.out_dir`` (git-ignored ``assets/``); mesh paths point into SONIC's checkout.

    Example (needs the SONIC checkout)::

        p = build_dex3_urdf(); p.name        # 'g1_dex3.urdf' under assets/g1_dex3/<hash>/
    """
    c = cfg or Dex3HandConfig.from_yaml()
    src = sonic_dir() / c.source_urdf
    text = src.read_text()
    h = hashlib.sha1(text.encode()).hexdigest()[:10]  # noqa: S324 - content key, not security
    out = (out_root or repo_root() / c.out_dir) / h / "g1_dex3.urdf"
    if not out.exists():
        mesh_dir = src.parents[2]  # .../robot_description (urdf/g1/main.urdf -> robot_description)
        new, names = unfix_finger_joints(text, str(mesh_dir))
        if len(names) != 14:
            raise ValueError(f"expected 14 Dex3 finger joints in {src}, found {len(names)}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(new)
    return out


# ------------------------------------------------------------------------------------------------------ SONIC patch
def _func_name(f: Any) -> str:
    return f.split(":")[-1] if isinstance(f, str) else getattr(f, "__name__", "")


def restrict_joint_terms(observations: Any, joint_names: list[str], entity_cfg: Any) -> list[str]:
    """Set ``asset_cfg`` of every joint observation term in every group to ``entity_cfg(joint_names)``.

    Returns ``"group.term"`` for each patched term.

    Example:
        >>> from types import SimpleNamespace as N
        >>> obs = N(policy=N(joint_pos=N(func="m:joint_pos_rel", params={}), command=N(func="m:cmd", params={})))
        >>> restrict_joint_terms(obs, ["a"], lambda **k: k), obs.policy.joint_pos.params
        (['policy.joint_pos'], {'asset_cfg': {'name': 'robot', 'joint_names': ['a'], 'preserve_order': True}})
    """
    done = []
    for gname, group in vars(observations).items():
        if group is None or gname.startswith("_"):
            continue
        for tname, term in vars(group).items():
            if term is None or not hasattr(term, "func") or _func_name(term.func) not in _JOINT_OBS:
                continue
            term.params = dict(term.params or {}) | {"asset_cfg": entity_cfg(name="robot", joint_names=list(joint_names), preserve_order=True)}
            done.append(f"{gname}.{tname}")
    return done


def filtered_link_pairs(cfg: Dex3HandConfig) -> list[tuple[str, str]]:
    """Link-name pairs (both sides) whose collisions are filtered (``cfg.filter_pairs`` suffixes).

    Example:
        >>> filtered_link_pairs(Dex3HandConfig(filter_pairs=[("wrist_yaw_link", "hand_thumb_1_link")]))[0]
        ('left_wrist_yaw_link', 'left_hand_thumb_1_link')
    """
    return [(f"{s}_{a}", f"{s}_{b}") for s in SIDES for a, b in cfg.filter_pairs]


def apply_filtered_pairs(root_path: str, pairs: list[tuple[str, str]], stage: Any = None) -> int:
    """Author ``UsdPhysics.FilteredPairsAPI`` between rigid-body prims named by each pair under every prim matching
    ``root_path`` (sonic env, before the simulation starts). Returns the number of pairs written.

    Example (sonic env)::

        apply_filtered_pairs("/World/envs/env_.*/Robot", [("right_wrist_yaw_link", "right_hand_thumb_1_link")])   # 1
    """
    import isaaclab.sim as sim_utils
    from pxr import Usd, UsdPhysics

    stage = stage or sim_utils.get_current_stage()
    n = 0
    for rp in sim_utils.find_matching_prim_paths(root_path):
        bodies = {p.GetName(): p for p in Usd.PrimRange(stage.GetPrimAtPath(rp)) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        for a, b in pairs:
            if a in bodies and b in bodies:
                UsdPhysics.FilteredPairsAPI.Apply(bodies[a]).CreateFilteredPairsRel().AddTarget(bodies[b].GetPath())
                n += 1
    return n


def _spawn_with_filters(spawn_func: Any, pairs: list[tuple[str, str]], report: dict | None = None) -> Any:
    def func(prim_path, cfg, *a, **k):
        prim = spawn_func(prim_path, cfg, *a, **k)
        n = apply_filtered_pairs(prim_path, pairs)
        if report is not None:
            report["filtered_pairs"] = n
        print(f"[sim.dex3_hand] filtered {n} hand collision pairs under {prim_path}", flush=True)
        return prim

    return func


def dex3_robot_cfg(base: Any, urdf: Path, cfg: Dex3HandConfig, report: dict | None = None) -> Any:
    """SONIC's robot ``ArticulationCfg`` with the articulated-finger URDF and the ``dex3_fingers`` actuator (sonic env).

    Example (sonic env)::

        rc = dex3_robot_cfg(g1.G1_CYLINDER_MODEL_12_DEX_CFG, build_dex3_urdf(), Dex3HandConfig.from_yaml())
        sorted(rc.actuators)[0]      # 'arms'
    """
    from isaaclab.actuators import ImplicitActuatorCfg

    names = [n for s in SIDES for n in finger_joint_names(s, cfg)]
    eff = {n: cfg.effort(n.split("_hand_")[1][: -len("_joint")]) for n in names}
    act = ImplicitActuatorCfg(joint_names_expr=names, stiffness=cfg.stiffness, damping=cfg.damping, armature=cfg.armature,
                              effort_limit_sim=eff, velocity_limit_sim=cfg.velocity_limit)  # fmt: skip
    jp = dict(base.init_state.joint_pos) | {k: v for s in SIDES for k, v in hand_pose(cfg, s, 0.0).items()}
    spawn = base.spawn.replace(asset_path=str(urdf))
    if cfg.filter_pairs:
        spawn = spawn.replace(func=_spawn_with_filters(base.spawn.func, filtered_link_pairs(cfg), report))
    return base.replace(spawn=spawn, init_state=base.init_state.replace(joint_pos=jp),
                        actuators=dict(base.actuators) | {"dex3_fingers": act})  # fmt: skip


def patch_env_cfg(env_cfg: Any, cfg: Dex3HandConfig, urdf: Path, report: dict | None = None) -> dict:
    """Apply the articulated-hand changes (module docstring) to a built ``ModularTrackingEnvCfg`` (sonic env).

    Returns a summary ``{"urdf", "obs_terms", "action_joints"}``.

    Example (sonic env)::

        patch_env_cfg(env_cfg, Dex3HandConfig.from_yaml(), build_dex3_urdf())["action_joints"]     # 29
    """
    from isaaclab.managers import SceneEntityCfg

    env_cfg.scene.robot = dex3_robot_cfg(env_cfg.scene.robot, urdf, cfg, report)
    a = env_cfg.actions.joint_pos
    a.joint_names = list(BODY_JOINTS_IL)
    a.preserve_order = True
    terms = restrict_joint_terms(env_cfg.observations, BODY_JOINTS_IL, SceneEntityCfg)
    m = env_cfg.commands.motion
    if not hasattr(m, "motion_lib_num_dof"):
        raise RuntimeError("SONIC's motion command cfg has no motion_lib_num_dof: articulated hands unsupported")
    m.motion_lib_num_dof = len(BODY_JOINTS_IL)
    pose = {k: v for s in SIDES for k, v in hand_pose(cfg, s, 0.0).items()}
    m.hand_default_positions = [float(pose.get(n, 0.0)) for n in SONIC_HAND_ORDER]
    m.hand_default_velocities = [0.0] * len(SONIC_HAND_ORDER)
    return {"urdf": str(urdf), "obs_terms": terms, "action_joints": len(a.joint_names)}


def install_dex3_patch(cfg: Dex3HandConfig | None = None, report: dict | None = None) -> None:
    """Wrap SONIC's ``ModularTrackingEnvCfg.override_settings`` so every env cfg gets :func:`patch_env_cfg`
    (call once after Kit started, before SONIC builds the env; ``tracking`` does it for ``hand_model: dex3``).
    ``report`` (optional dict) receives the :func:`patch_env_cfg` summary.

    Example (sonic env, inside an app hook)::

        install_dex3_patch()          # -> None; the Kit log shows "[sim.dex3_hand] articulated Dex3 hands: ..."
    """
    from gear_sonic.envs.manager_env import modular_tracking_env_cfg as mod

    c = cfg or Dex3HandConfig.from_yaml()
    urdf = build_dex3_urdf(c)
    orig = mod.ModularTrackingEnvCfg.override_settings

    def override_settings(env_cfg):
        orig(env_cfg)
        s = patch_env_cfg(env_cfg, c, urdf, report)
        if report is not None:
            report.update(s)
        print(f"[sim.dex3_hand] articulated Dex3 hands: {s}", flush=True)

    mod.ModularTrackingEnvCfg.override_settings = override_settings


# ------------------------------------------------------------------------------------------------------ finger driver
class FingerDriver:
    """PD targets of the 14 finger joints, with open / close ramps per hand (sonic env, articulated hands).

    ``set(side, closure, duration_s)`` starts a ramp from the current closure; ``step()`` (once per control step,
    before ``env.step``; the tracker calls it) advances the ramps and writes the targets. Targets persist between
    steps: SONIC's action term writes only the 29 body joints.

    Example (GPU)::

        fd = tr.hands; fd.set("right", 1.0)              # close over cfg.close_s
        tr.step(30); fd.closure("right"), fd.q("right")  # (1.0, array of 7 measured angles)
    """

    def __init__(self, robot: Any, cfg: Dex3HandConfig, dt_s: float = 0.02) -> None:
        import torch

        self.robot, self.cfg, self.dt = robot, cfg, float(dt_s)
        names = [str(n) for n in robot.joint_names]
        self.ids = {s: [names.index(n) for n in finger_joint_names(s, cfg)] for s in SIDES}
        self._ids_t = {s: torch.as_tensor(v, device=robot.device) for s, v in self.ids.items()}
        self._cur = {s: 0.0 for s in SIDES}
        self._ramp: dict[str, tuple[float, float, int, int]] = {}  # side -> (from, to, n_total, n_done)

    def reset(self) -> None:
        """Both hands open now (no ramp).

        Example (GPU)::

            fd.reset(); fd.closure("left")      # 0.0
        """
        self._cur = {s: 0.0 for s in SIDES}
        self._ramp = {}
        self._write()

    def set(self, side: str, closure: float, duration_s: float | None = None) -> None:
        """Ramp ``side`` to ``closure`` (1 = close pose) over ``duration_s`` (default ``close_s`` / ``open_s``).

        Example (GPU)::

            fd.set("right", 0.0)          # open over cfg.open_s
        """
        to = float(np.clip(closure, 0.0, 1.0))
        d = (self.cfg.close_s if to > self._cur[side] else self.cfg.open_s) if duration_s is None else float(duration_s)
        n = max(1, int(round(d / self.dt)))
        self._ramp[side] = (self._cur[side], to, n, 0)

    def closure(self, side: str) -> float:
        """Commanded closure of ``side`` (0..1).

        Example (GPU)::

            fd.closure("right")       # 0.42 mid-ramp
        """
        return float(self._cur[side])

    def busy(self, side: str) -> bool:
        """True while ``side`` is ramping.

        Example (GPU)::

            fd.busy("right")          # False
        """
        return side in self._ramp

    def step(self) -> None:
        """Advance ramps one control step and write all 14 targets.

        Example (GPU)::

            fd.step()
        """
        for s, (a, b, n, k) in list(self._ramp.items()):
            k += 1
            self._cur[s] = a + (b - a) * min(1.0, k / n)
            if k >= n:
                del self._ramp[s]
            else:
                self._ramp[s] = (a, b, n, k)
        self._write()

    def _write(self) -> None:
        import torch

        for s in SIDES:
            t = hand_pose(self.cfg, s, self._cur[s])
            v = torch.tensor([[t[n] for n in finger_joint_names(s, self.cfg)]], dtype=torch.float32, device=self.robot.device)
            n_env = self.robot.data.joint_pos.shape[0]
            self.robot.set_joint_position_target(v.repeat(n_env, 1), joint_ids=self._ids_t[s])

    def q(self, side: str) -> np.ndarray:
        """Measured finger angles of ``side`` (env 0, ``cfg.finger_joints`` order).

        Example (GPU)::

            fd.q("right").shape       # (7,)
        """
        return self.robot.data.joint_pos[0, self._ids_t[side]].detach().cpu().numpy().astype(np.float64)

    def target(self, side: str) -> np.ndarray:
        """Current PD targets of ``side`` (``cfg.finger_joints`` order).

        Example (GPU)::

            fd.target("right")[4]     # 1.6 once closed
        """
        t = hand_pose(self.cfg, side, self._cur[side])
        return np.array([t[n] for n in finger_joint_names(side, self.cfg)])
