"""Runtime handle on the task-scene props of a live Isaac Lab scene (sonic env; issues 065/066/067, GT for 154).

``PropSceneHandle(scene, prop_names, robot)`` writes per-env layouts (``apply_layouts``), moves props, toggles
gravity per env, reads poses back and builds :class:`~agentic_humanoids.sim.ground_truth.SceneGroundTruth` from
the LIVE simulator state (``ground_truth(env, spec)``) - this is the accessor perception's ``gt`` backend uses
in-process; the scene runner also writes it to ``gt_step<k>.json`` for batch perception. All positions it takes or
returns are env-local (env origin removed), quaternions wxyz.

Example (inside the sonic env, after SONIC built the env; see scene_runner.py):
    >>> h = PropSceneHandle(env.scene, ["table__top", "box_blue"], robot=env.scene["robot"])   # doctest: +SKIP
    >>> h.apply_layouts([spec0, spec1])                                                       # doctest: +SKIP
    >>> h.ground_truth(0, spec0).get("box_blue").pos_w                                        # doctest: +SKIP
    [0.71, -0.26, 0.911]
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.frames import Pose

from .ground_truth import SceneGroundTruth, compute_ground_truth
from .scenes.base import SceneSpec

GRAVITY = 9.81


class PropSceneHandle:
    """See module docstring.

    Args:
        scene: Isaac Lab ``InteractiveScene`` (keys ``prop_<name>``).
        prop_names: names of the props to manage.
        robot: the robot ``Articulation`` (pelvis pose for ground truth), optional.

    Example:
        >>> h = PropSceneHandle(env.scene, ['ball_red'], robot=env.scene['robot'])  # doctest: +SKIP
        >>> h.n  # doctest: +SKIP
        4
    """

    def __init__(self, scene, prop_names: list[str], robot=None) -> None:
        import torch

        self._torch = torch
        self.scene = scene
        self.props = {n: scene[f"prop_{n}"] for n in prop_names}
        self.robot = robot
        self.origins = scene.env_origins
        self.device = self.origins.device
        self.n = int(self.origins.shape[0])
        self._gravity_off = {n: np.zeros((self.n, 1), np.uint8) for n in prop_names}

    def _ids(self, env_ids):
        return self._torch.as_tensor(list(env_ids), device=self.device, dtype=self._torch.long)

    def write_pose(self, name: str, env_ids, pos_local, quat_wxyz, vel6=None, set_vel: bool = True) -> None:
        """Teleport prop ``name`` in ``env_ids`` to env-local poses (k,3)+(k,4); velocity (k,6) [lin, ang] or 0
        (``set_vel=False`` for kinematic props, whose velocity PhysX ignores).

        Example:
            >>> h.write_pose('ball_red', [0], [[0.8, 0.3, 0.79]], [[1, 0, 0, 0]])  # doctest: +SKIP
        """
        t = self._torch
        ids = self._ids(env_ids)
        pos = t.as_tensor(np.asarray(pos_local, np.float32).reshape(-1, 3), device=self.device) + self.origins[ids]
        quat = t.as_tensor(np.asarray(quat_wxyz, np.float32).reshape(-1, 4), device=self.device)
        obj = self.props[name]
        obj.write_root_pose_to_sim(t.cat([pos, quat], dim=-1), env_ids=ids)
        if not set_vel:
            return
        v = np.zeros((len(ids), 6), np.float32) if vel6 is None else np.asarray(vel6, np.float32).reshape(-1, 6)
        obj.write_root_velocity_to_sim(t.as_tensor(v, device=self.device), env_ids=ids)

    def set_gravity_disabled(self, name: str, env_ids, disabled) -> None:
        """Per-env gravity switch of a dynamic prop (attached / floating objects).

        Implemented as a permanent external force ``+m g`` (world z) on the prop: PhysX's per-actor
        ``set_disable_gravities`` had no effect in this GPU-pipeline setup (measured: a "floating" ball fell at g).

        Example:
            >>> h.set_gravity_disabled('ball_kick', [2, 3], 1)  # doctest: +SKIP
        """
        t = self._torch
        flags = self._gravity_off[name]
        flags[list(env_ids), 0] = np.broadcast_to(np.asarray(disabled, np.uint8), (len(list(env_ids)),))
        obj = self.props[name]
        mass = obj.data.default_mass.reshape(self.n, -1)[:, 0].to(self.device)
        f = t.zeros(self.n, 1, 3, device=self.device)
        f[:, 0, 2] = t.as_tensor(flags[:, 0], dtype=t.float32, device=self.device) * mass * GRAVITY
        obj.set_external_force_and_torque(f, t.zeros_like(f), is_global=True)

    def apply_layouts(self, specs: list[SceneSpec]) -> None:
        """Write every env's layout (prop poses, zero velocity, gravity flags) from its :class:`SceneSpec`.

        Example:
            >>> h.apply_layouts([build_scene('ball_basket', seed=e) for e in range(h.n)])  # doctest: +SKIP
        """
        per_prop: dict[str, tuple[list, list, list, list]] = {}
        for e, spec in enumerate(specs):
            dyn = {n: o for o in spec.objects for n in o.prop_names()}
            for name, pose in spec.prop_poses().items():
                if name not in self.props:
                    continue
                ids, ps, qs, gs = per_prop.setdefault(name, ([], [], [], []))
                ids.append(e)
                ps.append(pose.pos)
                qs.append(pose.quat)
                gs.append(bool(dyn[name].disable_gravity))
        for name, (ids, ps, qs, gs) in per_prop.items():
            static = all(o.static for s in specs for o in s.objects if name in o.prop_names())
            self.write_pose(name, ids, np.stack(ps), np.stack(qs), set_vel=not static)
            if not static:
                self.set_gravity_disabled(name, ids, np.asarray(gs, np.uint8))

    def poses(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(pos_local (N,3), quat (N,4), lin_vel (N,3)) of a prop in all envs (numpy float64).

        Example:
            >>> pos, quat, vel = h.poses('ball_red'); pos.shape  # doctest: +SKIP
            (4, 3)
        """
        d = self.props[name].data
        pos = (d.root_pos_w - self.origins).detach().cpu().numpy().astype(np.float64)
        return pos, d.root_quat_w.detach().cpu().numpy().astype(np.float64), \
            d.root_lin_vel_w.detach().cpu().numpy().astype(np.float64)

    def object_poses(self, env: int, spec: SceneSpec, cache: dict | None = None) -> dict[str, Pose]:
        """Object-frame poses (env-local) of every object of ``spec`` in ``env`` from the live prop poses.

        Compound objects are recovered from their first part (``part = object @ offset``).

        Example:
            >>> sorted(h.object_poses(0, spec))[:2]  # doctest: +SKIP
            ['ball_blue', 'ball_green']
        """
        cache = cache if cache is not None else {}
        out = {}
        for o in spec.objects:
            name = o.prop_names()[0]
            if name not in self.props:
                continue
            if name not in cache:
                cache[name] = self.poses(name)
            pos, quat, _ = cache[name]
            part = Pose(pos[env], quat[env])
            out[o.object_id] = part if o.shape != "compound" else part @ Pose(-np.asarray(o.parts[0].offset))
        return out

    def pelvis_pose(self, env: int) -> Pose:
        """Robot pelvis (root) pose in env ``env`` (env-local).

        Example:
            >>> h.pelvis_pose(0).pos.round(2).tolist()  # doctest: +SKIP
            [-0.02, 0.03, 0.78]
        """
        d = self.robot.data
        p = (d.root_pos_w[env] - self.origins[env]).detach().cpu().numpy()
        return Pose(p, d.root_quat_w[env].detach().cpu().numpy())

    def ground_truth(self, env: int, spec: SceneSpec, step: int = 0, stamp_s: float = 0.0,
                     cache: dict | None = None) -> SceneGroundTruth:
        """Live ground truth of ``env`` (needs ``robot``).

        Example:
            >>> h.ground_truth(0, spec).scene  # doctest: +SKIP
            'ball_basket'
        """
        return compute_ground_truth(spec, self.object_poses(env, spec, cache), self.pelvis_pose(env), env_id=env,
                                    stamp_s=stamp_s, sim_step=step)
