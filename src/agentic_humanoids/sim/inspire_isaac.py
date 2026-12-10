"""Inspire hands in Isaac Lab (sonic env): SONIC env-cfg patch and the finger PD driver (tracking ``hand_model: inspire``).

Mirrors :mod:`.dex3_hand` (same patch points): ``scene.robot`` spawns the grafted URDF (:func:`.inspire_hand.
build_inspire_urdf`) with an ``inspire_fingers`` implicit actuator on the 24 finger joints (open pose at spawn, palm /
finger collision pairs filtered); SONIC's action and every joint observation are restricted to the 29 body joints by
name; ``commands.motion.motion_lib_num_dof = 29`` with the finger joints as the "extra" DOFs (SONIC looks those up by
Dex3 names, so its command module gets a ``joint_utils`` proxy that returns the Inspire finger indices instead; nothing
under ``submodules/`` is edited).

:class:`InspireFingerDriver` has the Dex3 ``FingerDriver`` API (``set(side, closure)``, ``closure``, ``busy``,
``step``, ``q``, ``target``, ``reset``, ``contact_links``) so the physics grasp drives it unchanged, and is the plant of
:class:`.inspire_sim_hand.SimInspireHand` (``hold_registers``, ``measured_registers``, ``force_registers``).

Example (sonic env, inside an app hook)::

    install_inspire_patch(report={})      # Kit log: "[sim.inspire_isaac] Inspire hands: {...}"
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from .dex3_hand import BODY_JOINTS_IL, apply_filtered_pairs, restrict_joint_terms
from .inspire_hand import (
    REGISTERS,
    SIDES,
    InspireHandConfig,
    all_joint_names,
    build_inspire_urdf,
    closure_registers,
    finger_link_names,
    forces_to_registers,
    full_targets,
    radians_to_registers,
    registers_to_radians,
)


def finger_joints_all(cfg: InspireHandConfig) -> list[str]:
    """Both hands' finger joints (left then right, :func:`all_joint_names` order): SONIC's "extra" DOF order.

    Example:
        >>> len(finger_joints_all(InspireHandConfig.from_yaml()))
        24
    """
    return [n for s in SIDES for n in all_joint_names(s, cfg)]


def open_pose(cfg: InspireHandConfig, margin: float = 1e-3) -> dict[str, float]:
    """Joint angles of both hands at ``open_registers``, actuated joints kept ``margin`` inside their limits (Isaac Lab
    rejects a default position on a limit: measured, thumb_1 at its upper limit 1.1641 read 1.164 not in [0, 1.164]).

    Example:
        >>> p = open_pose(InspireHandConfig.from_yaml()); round(p["right_thumb_1_joint"], 4), round(p["left_index_2_joint"], 4)
        (1.1631, 0.0011)
    """
    lo = np.array([cfg.actuated[r].lower for r in REGISTERS]) + margin
    hi = np.array([cfg.actuated[r].upper for r in REGISTERS]) - margin
    q = full_targets(np.clip(registers_to_radians(cfg.open_registers, cfg), lo, hi), cfg)
    return {n: float(v) for s in SIDES for n, v in zip(all_joint_names(s, cfg), q)}


def _robot_cfg(base: Any, urdf: Any, cfg: InspireHandConfig, report: dict | None) -> Any:
    from isaaclab.actuators import ImplicitActuatorCfg

    act = ImplicitActuatorCfg(joint_names_expr=finger_joints_all(cfg), stiffness=cfg.stiffness, damping=cfg.damping,
                              armature=cfg.armature, effort_limit_sim=cfg.effort_limit,
                              velocity_limit_sim=cfg.velocity_limit)  # fmt: skip
    jp = dict(base.init_state.joint_pos) | open_pose(cfg)
    spawn = base.spawn.replace(asset_path=str(urdf))
    pairs = [(f"{s}_{a}", f"{s}_{b}") for s in SIDES for a, b in cfg.filter_pairs]
    if pairs:
        orig = base.spawn.func

        def func(prim_path, scfg, *a, **k):
            prim = orig(prim_path, scfg, *a, **k)
            n = apply_filtered_pairs(prim_path, pairs)
            if report is not None:
                report["filtered_pairs"] = n
            return prim

        spawn = spawn.replace(func=func)
    return base.replace(spawn=spawn, init_state=base.init_state.replace(joint_pos=jp),
                        actuators=dict(base.actuators) | {"inspire_fingers": act})  # fmt: skip


def joint_utils_proxy(joint_utils: Any, names: list[str]) -> Any:
    """Stand-in for SONIC's ``joint_utils`` module whose ``get_hand_joint_indices`` returns ``names``' indices.

    Example:
        >>> ju = SimpleNamespace(get_hand_joint_indices=lambda a: "dex3", other=1)
        >>> p = joint_utils_proxy(ju, ["b"])
        >>> p.other, [int(i) for i in p.get_hand_joint_indices(SimpleNamespace(joint_names=["a", "b"], device="cpu"))]
        (1, [1])
    """

    def hand_idx(asset: Any) -> Any:
        idx = [list(asset.joint_names).index(n) for n in names]
        try:
            import torch

            return torch.tensor(idx, dtype=torch.long, device=asset.device)
        except ImportError:
            return idx

    p = SimpleNamespace(**{k: getattr(joint_utils, k) for k in dir(joint_utils) if not k.startswith("__")})
    p.get_hand_joint_indices = hand_idx
    return p


def patch_env_cfg(env_cfg: Any, cfg: InspireHandConfig, urdf: Any, report: dict | None = None) -> dict:
    """Apply the Inspire changes (module docstring) to a built ``ModularTrackingEnvCfg`` (sonic env).

    Example (sonic env)::

        patch_env_cfg(env_cfg, InspireHandConfig.from_yaml(), build_inspire_urdf())["action_joints"]     # 29
    """
    from isaaclab.managers import SceneEntityCfg

    env_cfg.scene.robot = _robot_cfg(env_cfg.scene.robot, urdf, cfg, report)
    a = env_cfg.actions.joint_pos
    a.joint_names, a.preserve_order = list(BODY_JOINTS_IL), True
    terms = restrict_joint_terms(env_cfg.observations, BODY_JOINTS_IL, SceneEntityCfg)
    m = env_cfg.commands.motion
    if not hasattr(m, "motion_lib_num_dof"):
        raise RuntimeError("SONIC's motion command cfg has no motion_lib_num_dof: articulated hands unsupported")
    m.motion_lib_num_dof = len(BODY_JOINTS_IL)
    pose = open_pose(cfg)
    names = finger_joints_all(cfg)
    m.hand_default_positions = [pose[n] for n in names]
    m.hand_default_velocities = [0.0] * len(names)
    return {"urdf": str(urdf), "obs_terms": terms, "action_joints": len(a.joint_names), "finger_joints": len(names)}


def install_inspire_patch(cfg: InspireHandConfig | None = None, report: dict | None = None) -> None:
    """Wrap SONIC's ``ModularTrackingEnvCfg.override_settings`` with :func:`patch_env_cfg` and give SONIC's motion
    command module the :func:`joint_utils_proxy` (call once after Kit started, before SONIC builds the env).

    Example (sonic env, inside an app hook)::

        install_inspire_patch()
    """
    from gear_sonic.envs.manager_env import modular_tracking_env_cfg as mod
    from gear_sonic.envs.manager_env.mdp import commands as cmd_mod

    c = cfg or InspireHandConfig.from_yaml()
    urdf = build_inspire_urdf(c)
    orig = mod.ModularTrackingEnvCfg.override_settings
    cmd_mod.joint_utils = joint_utils_proxy(cmd_mod.joint_utils, finger_joints_all(c))

    def override_settings(env_cfg):
        orig(env_cfg)
        s = patch_env_cfg(env_cfg, c, urdf, report)
        if report is not None:
            report.update(s)
        print(f"[sim.inspire_isaac] Inspire hands: {s}", flush=True)

    mod.ModularTrackingEnvCfg.override_settings = override_settings


class InspireFingerDriver:
    """PD targets for both Inspire hands, written every control step (sonic env).

    Targets live in register units per side (6 values, 1000 = open); :meth:`set` ramps them between
    ``open_registers`` and ``close_registers``, :meth:`hold_registers` sets them directly (``SimInspireHand``), and
    every target goes through ``registers -> radians -> mimic targets`` to all 12 joints of the side.

    Example (GPU)::

        fd = InspireFingerDriver(tr.robot, InspireHandConfig.from_yaml(), tr.contact_sensor)
        fd.set("right", 1.0); [fd.step() for _ in range(40)]; fd.measured_registers("right")   # [3, 2, 4, 1, 205, 0]
    """

    def __init__(self, robot: Any, cfg: InspireHandConfig, contact_sensor: Any = None) -> None:
        import torch

        self.robot, self.cfg, self.contact = robot, cfg, contact_sensor
        names = list(robot.data.joint_names)
        missing = [n for s in SIDES for n in all_joint_names(s, cfg) if n not in names]
        if missing:
            raise RuntimeError(f"Inspire finger joints missing from the robot: {missing[:4]}...")
        self._ids = {s: torch.tensor([names.index(n) for n in all_joint_names(s, cfg)], device=robot.device) for s in SIDES}
        self._act = {s: self._ids[s][: len(REGISTERS)] for s in SIDES}
        self._cidx: dict[str, list[int]] = {}
        if contact_sensor is not None:
            bn = [str(n) for n in contact_sensor.body_names]
            self._cidx = {s: [bn.index(n) if n in bn else -1 for n in finger_link_names(s, cfg)] for s in SIDES}
        self.hands: list[Any] = []  # SimInspireHand objects stepped with the driver
        self.reset()

    # ------------------------------------------------------------- FingerDriver API (physics grasp)
    def reset(self) -> None:
        """Both hands open now (no ramp)."""
        self._reg = {s: np.asarray(self.cfg.open_registers, float) for s in SIDES}
        self._cur = {s: 0.0 for s in SIDES}
        self._ramp: dict[str, tuple] = {}
        self._write()

    def set(self, side: str, closure: float) -> None:
        """Ramp ``side`` to ``closure`` (0 open .. 1 close) over ``close_s`` / ``open_s``."""
        dur = self.cfg.close_s if closure > self._cur[side] else self.cfg.open_s
        n = max(1, int(round(dur / self.cfg.control_dt_s)))
        self._ramp[side] = (self._cur[side], float(np.clip(closure, 0, 1)), n, 0)

    def closure(self, side: str) -> float:
        """Commanded closure of ``side``."""
        return float(self._cur[side])

    def busy(self, side: str) -> bool:
        """True while ``side`` ramps."""
        return side in self._ramp

    def contact_links(self, side: str) -> list[str]:
        """Finger bodies of ``side`` (for the physics-grasp contact sum)."""
        return finger_link_names(side, self.cfg)

    def step(self) -> None:
        """Advance ramps and attached ``SimInspireHand`` objects one control step; write all 24 targets."""
        for s, (a, b, n, k) in list(self._ramp.items()):
            k += 1
            self._cur[s] = a + (b - a) * min(1.0, k / n)
            self._reg[s] = closure_registers(self._cur[s], self.cfg)
            if k >= n:
                del self._ramp[s]
            else:
                self._ramp[s] = (a, b, n, k)
        for h in self.hands:
            h.step(self.cfg.control_dt_s)  # calls hold_registers
        self._write()

    def _write(self) -> None:
        import torch

        n_env = self.robot.data.joint_pos.shape[0]
        for s in SIDES:
            t = full_targets(registers_to_radians(self._reg[s], self.cfg), self.cfg)
            v = torch.tensor(t[None], dtype=torch.float32, device=self.robot.device).repeat(n_env, 1)
            self.robot.set_joint_position_target(v, joint_ids=self._ids[s])

    def q(self, side: str) -> np.ndarray:
        """Measured angles of the 12 joints of ``side`` (env 0)."""
        return self.robot.data.joint_pos[0, self._ids[side]].detach().cpu().numpy().astype(np.float64)

    def target(self, side: str) -> np.ndarray:
        """Current 12 PD targets of ``side``."""
        return full_targets(registers_to_radians(self._reg[side], self.cfg), self.cfg)

    # ------------------------------------------------------------- plant API (SimInspireHand)
    def hold_registers(self, side: str, regs: Any) -> None:
        """Set ``side``'s target registers directly (cancels a ramp)."""
        self._ramp.pop(side, None)
        self._reg[side] = np.clip(np.asarray(regs, float), 0, 1000)

    def measured_registers(self, side: str) -> list[int]:
        """Actuated joint angles of ``side`` as registers."""
        return radians_to_registers(self.q(side)[: len(REGISTERS)], self.cfg)

    def link_forces_n(self, side: str) -> dict[str, float]:
        """|net contact force| (N) per finger body of ``side`` (short names), env 0; empty without a sensor."""
        if not self._cidx:
            return {}
        f = self.contact.data.net_forces_w[0].norm(dim=-1).detach().cpu().numpy()
        return {n.split("_", 1)[1]: float(f[i]) for n, i in zip(finger_link_names(side, self.cfg), self._cidx[side]) if i >= 0}

    def force_registers(self, side: str) -> list[int]:
        """Force registers of ``side`` from the contact sensor (``force_register_per_n``)."""
        return forces_to_registers(self.link_forces_n(side), self.cfg)
