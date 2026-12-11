"""Grasp drivers in Isaac Lab (sonic env): attachment grasp (issue 141) and physics finger grasp (wave 6).

``grasp_mode: attach`` -> :class:`IsaacAttachDriver`; ``grasp_mode: physics`` -> :class:`IsaacFingerGraspDriver`, which
only commands the articulated Dex3 fingers (``dex3_hand.FingerDriver``) and never moves the object: the object is held by
finger/palm contact and friction alone, with gravity on.

Attachment grasp: kinematic follow + optional weight on the robot hand.

``IsaacAttachDriver.step`` runs one :class:`~agentic_humanoids.sim.grasp.AttachGrasp` per env. While an object is
attached, its gravity is switched off and every control step its pose is written to ``palm @ rel`` (attach-time
relative pose) with the palm's velocity, so it follows the palm; on detach gravity is restored and the release
velocity is written. With a robot hand (``weight_body`` = e.g. ``right_wrist_yaw_link``) the object's weight
``m g`` (world -z) is applied to that body while attached, so the controller feels the load. Each event is
returned (and logged by the caller) with ``grasp_mode="attach"``.

Example (sonic env, see scene_runner.py):
    >>> drv = IsaacAttachDriver(handle, [{"box_blue": ("box", (0.06, 0.06, 0.1))}], GraspConfig(), {"box_blue": 0.2})  # doctest: +SKIP
    >>> drv.step(150, np.array([True]), [Pose([0.7, -0.2, 0.98])], np.zeros((1, 3)))                     # doctest: +SKIP
    [[GraspEvent(step=150, kind='attach', object_id='box_blue', ...)]]
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.frames import Pose

from .grasp import AttachGrasp, GraspConfig, GraspEvent
from .scene_handle import PropSceneHandle

GRAVITY = 9.81


class IsaacAttachDriver:
    """Per-env attachment grasp acting on live props.

    Args:
        handle: prop handle (objects must be primitive props named by their object id).
        objects_per_env: per env, graspable object_id -> (shape, size).
        cfg: grasp config.
        masses: object_id -> kg (weight on the robot hand).
        robot: robot ``Articulation`` (only with ``weight_body``).
        weight_body: robot body that carries the weight, or None (scripted probe hands).
        side: grasping hand (``attach_rule: region`` and the snap pose mirror y for ``left``).

    Example:
        >>> drv = IsaacAttachDriver(handle, [{'box_blue': ('box', (0.06, 0.06, 0.1))}])  # doctest: +SKIP
        >>> drv.attached()  # doctest: +SKIP
        [None]
    """

    def __init__(self, handle: PropSceneHandle, objects_per_env: list[dict], cfg: GraspConfig | None = None,
                 masses: dict[str, float] | None = None, robot=None, weight_body: str | None = None, side: str = "right") -> None:
        self.h = handle
        self.cfg = cfg or GraspConfig()
        self.grasps = [AttachGrasp(self.cfg, objs, side=side) for objs in objects_per_env]
        self.masses = masses or {}
        self.robot = robot
        self.weight_body = None
        if robot is not None and weight_body:
            self.weight_body = robot.find_bodies(weight_body)[0][0]

    def attached(self) -> list[str | None]:
        """Attached object id per env (None = free hand).

        Example:
            >>> drv.attached()  # doctest: +SKIP
            ['box_blue', None]
        """
        return [g.attached for g in self.grasps]

    def step(self, step: int, grasp_active, palm_poses: list[Pose], palm_vels, release_vels=None) -> list[list[GraspEvent]]:
        """Update every env and write the attached objects' poses for the next physics steps.

        Args:
            step: control step.
            grasp_active: (N,) bool grasp windows.
            palm_poses: per env palm pose (env-local).
            palm_vels: (N,3) palm velocities (used for the relative-speed test and the follow velocity).
            release_vels: (N,3) velocity given to an object at detach (default ``palm_vels``).

        Returns:
            Per env list of events of this step.

        Example:
            >>> drv.step(150, np.array([True]), [Pose([0.7, -0.2, 0.98])], np.zeros((1, 3)))  # doctest: +SKIP
            [[GraspEvent(step=150, kind='attach', object_id='box_blue', distance_m=0.02, rel_speed_mps=0.0, grasp_mode='attach')]]
        """
        palm_vels = np.asarray(palm_vels, float).reshape(-1, 3)
        release_vels = palm_vels if release_vels is None else np.asarray(release_vels, float).reshape(-1, 3)
        cache: dict = {}
        out = []
        for e, g in enumerate(self.grasps):
            if not g.objects:
                out.append([])
                continue
            poses, vels = {}, {}
            for oid in g.objects:
                if oid not in cache:
                    cache[oid] = self.h.poses(oid)
                pos, quat, lv = cache[oid]
                poses[oid], vels[oid] = Pose(pos[e], quat[e]), lv[e]
            ev = g.update(step, bool(grasp_active[e]), palm_poses[e], palm_vels[e], poses, vels)
            for x in ev:
                if x.kind == "attach" and self.cfg.gravity_off_while_attached:
                    self.h.set_gravity_disabled(x.object_id, [e], 1)
                if x.kind == "detach":
                    self.h.set_gravity_disabled(x.object_id, [e], 0)
                    self.h.write_pose(x.object_id, [e], poses[x.object_id].pos[None], poses[x.object_id].quat[None],
                                      np.concatenate([release_vels[e], np.zeros(3)])[None])
            out.append(ev)
        by_obj: dict[str, list[int]] = {}
        for e, g in enumerate(self.grasps):
            if g.attached is not None:
                by_obj.setdefault(g.attached, []).append(e)
        for oid, envs in by_obj.items():
            tgt = [self.grasps[e].object_target(palm_poses[e]) for e in envs]
            v6 = np.concatenate([palm_vels[envs], np.zeros((len(envs), 3))], axis=1)
            self.h.write_pose(oid, envs, np.stack([p.pos for p in tgt]), np.stack([p.quat for p in tgt]), v6)
        self._apply_weight()
        return out

    def _apply_weight(self) -> None:
        if self.weight_body is None or not self.cfg.apply_weight:
            return
        import torch

        f = np.zeros((len(self.grasps), 1, 3), np.float32)
        for e, g in enumerate(self.grasps):
            if g.attached is not None:
                f[e, 0, 2] = -GRAVITY * self.masses.get(g.attached, 0.0)
        dev = self.h.device
        self.robot.set_external_force_and_torque(torch.as_tensor(f, device=dev), torch.zeros_like(torch.as_tensor(f, device=dev)),
                                                 body_ids=[self.weight_body], is_global=True)


class IsaacFingerGraspDriver:
    """Physics finger grasp in Isaac (``grasp_mode: physics``): closes / opens the articulated Dex3 fingers of one
    hand and reports the held object. It never writes an object pose, never changes gravity and applies no force.

    Args:
        handle: prop handle (graspable objects are props named by their object id).
        objects: graspable ``object_id -> (shape, size)`` (env 0).
        cfg: grasp config (physics keys).
        fingers: :class:`~agentic_humanoids.sim.dex3_hand.FingerDriver` (``SonicTracker.hands``).
        contact_sensor: the robot's ``ContactSensor`` (SONIC's ``contact_forces``: every robot body) or None.
        side: grasping hand.

    Example (GPU, tracking hand_model dex3)::

        drv = IsaacFingerGraspDriver(handle, {"cube_red": ("box", (0.06, 0.06, 0.06))}, cfg, tr.hands, contact, "right")
        drv.step(150, True, palm_pose)        # [GraspEvent(step=150, kind='close', ..., grasp_mode='physics')]
    """

    def __init__(self, handle: PropSceneHandle, objects: dict, cfg: GraspConfig, fingers, contact_sensor=None,
                 side: str = "right") -> None:
        from .finger_grasp import FingerGrasp

        self.h, self.cfg, self.fingers, self.side = handle, cfg, fingers, side
        self.fsm = FingerGrasp(cfg, objects, side)
        self.contact = contact_sensor
        self._cidx = None
        if contact_sensor is not None:
            names = [str(n) for n in contact_sensor.body_names]
            links = (fingers.contact_links(side) if hasattr(fingers, "contact_links")  # Inspire (sim.inspire_isaac)
                     else [f"{side}_hand_{n}_link" for n in fingers.cfg.finger_joints])
            self._cidx = [names.index(n) for n in links if n in names]
        self.last_contact_n = 0.0

    def attached(self) -> str | None:
        """Held object (friction grasp report, not an attachment) or None.

        Example (GPU)::

            drv.attached()        # 'cube_red'
        """
        return self.fsm.held

    def finger_contact_n(self) -> float:
        """Summed contact force (N) on the grasping hand's finger links (env 0); 0 without a sensor.

        Example (GPU)::

            drv.finger_contact_n()     # 6.3
        """
        if not self._cidx:
            return 0.0
        f = self.contact.data.net_forces_w[0, self._cidx]
        return float(f.norm(dim=-1).sum().item())

    def step(self, step: int, active: bool, palm_pose: Pose, obj_poses: dict | None = None) -> list[GraspEvent]:
        """Advance the state machine; a ``close`` / ``open`` command starts the finger ramp of ``side``.

        Example (GPU)::

            drv.step(200, False, palm_pose)   # [GraspEvent(kind='open', ...), GraspEvent(kind='lost', ...)]
        """
        if obj_poses is None:
            obj_poses = {}
            for oid in self.fsm.objects:
                p, q, _ = self.h.poses(oid)
                obj_poses[oid] = Pose(p[0], q[0])
        self.last_contact_n = self.finger_contact_n()
        ev, cmd = self.fsm.update(step, bool(active), palm_pose, obj_poses, self.last_contact_n)
        if cmd == "close":
            self.fingers.set(self.side, 1.0)
        elif cmd == "open":
            self.fingers.set(self.side, 0.0)
        return ev
