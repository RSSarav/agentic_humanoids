"""Task-scene injection into SONIC's Isaac Lab env WITHOUT editing the submodule (issues 055 + 064).

How: after the Isaac app has started, :func:`install_scene_patch` wraps ``MySceneCfg.__init__`` from
``gear_sonic.envs.manager_env.modular_tracking_env_cfg`` (the scene logic at lines ~268-530). The wrapper
runs the original constructor and then appends

  * ``scene["button_scene"]``: ONE fixed-base articulation = wall slab + spring-loaded prismatic cap
    (URDF from ``button_urdf.py``; the spring is the implicit joint drive, target 0). Its root pose is
    written per environment (``ButtonSceneHandle.set_button``), so the same asset serves any button
    position / height / lateral offset / depth / wall yaw.
  * ``scene["button_cap_contact"]`` (when ``cfg.contact.enabled``): a PhysX contact sensor on the cap link, filtered
    to the robot's hand bodies (``cap_contact.py``); read with ``ButtonSceneHandle.cap_contact(env_id)``.
  * ``scene["prop_<name>"]``: optional primitive rigid props (box / cylinder; static = kinematic or
    dynamic) from :class:`PropSpec`.

Names deliberately avoid ``object``/``object_*`` so SONIC's object-reset code (commands.py:3099-3143,
which only touches those keys) never teleports our props.

Everything here needs the sonic env (Isaac Lab) except the pure-python dataclasses.

Example (inside the sonic env, after the app started; see sonic_runner.py):
    >>> cfg = ButtonSceneConfig()                                         # doctest: +SKIP
    >>> install_scene_patch(cfg, props=[PropSpec("box", "box", (0.2, 0.2, 0.2), (1, 0, 1.0), static=False)])  # doctest: +SKIP
    >>> # ... env is built by SONIC's eval script ...
    >>> h = ButtonSceneHandle(env.scene)                                  # doctest: +SKIP
    >>> h.set_button([0], [[0.6, 0.0, 1.2]])                              # doctest: +SKIP
    >>> float(h.button_depression()[0])                                   # doctest: +SKIP
    0.0
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .button_urdf import ASSET_PRIM, CAP_LINK, JOINT_NAME, write_button_urdf
from .cap_contact import SENSOR_KEY, CapContact, cap_contact_sensor_cfg, register_live_handle
from .config import REPO_ROOT, ButtonSceneConfig
from .placement import yaw_quat_wxyz

SCENE_KEY = "button_scene"
FAR_AWAY = (0.0, 0.0, -50.0)  # initial parking pose before the first set_button()


@dataclass
class PropSpec:
    """A primitive prop (055 scene-spec entry).

    Attributes:
        name: scene key becomes ``prop_<name>``.
        shape: "box" (size = x,y,z edge lengths), "cylinder" (size = radius, height, unused) or
            "sphere" (size = radius, unused, unused).
        size: shape size in metres.
        pos: env-local initial position of the body centre.
        static: True = kinematic (does not fall, not pushed), False = dynamic rigid body.
        collision: collisions enabled.
        mass: kg (dynamic props).
        color: RGB 0..1.
        quat: initial orientation (wxyz).
        friction: (static, dynamic) friction coefficients.
        restitution: bounciness 0..1.
        linear_damping / angular_damping: PhysX body damping (balls use angular damping to stop rolling).
        disable_gravity: spawn without gravity (a floating kick target; the runner re-enables it on first touch).

    Example:
        >>> PropSpec("ball", "sphere", (0.04, 0, 0), (0.6, 0, 0.9), static=False, mass=0.1).quat
        (1.0, 0.0, 0.0, 0.0)
    """

    name: str
    shape: str
    size: tuple[float, float, float]
    pos: tuple[float, float, float]
    static: bool = True
    collision: bool = True
    mass: float = 1.0
    color: tuple[float, float, float] = (0.6, 0.6, 0.6)
    extra: dict = field(default_factory=dict)
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    friction: tuple[float, float] = (0.8, 0.6)
    restitution: float = 0.0
    linear_damping: float = 0.0
    angular_damping: float = 0.05
    disable_gravity: bool = False


def _urdf_dir(cfg: ButtonSceneConfig) -> Path:
    h = hashlib.sha1(cfg.model_dump_json().encode()).hexdigest()[:10]  # noqa: S324
    return REPO_ROOT / "runs" / "sim" / "_assets" / f"button_{h}"


def add_scene_entities(scene_cfg, cfg: ButtonSceneConfig | None, props: list[PropSpec]) -> None:
    """Append the button assembly (+ props) to an Isaac Lab ``InteractiveSceneCfg`` instance.

    Args:
        scene_cfg: the ``MySceneCfg`` object being constructed.
        cfg: button scene config, or None for a scene without the button wall (tabletop, ball/basket, ...).
        props: extra primitive props.

    Example:
        >>> add_scene_entities(scene_cfg, None, [PropSpec('box', 'box', (0.1, 0.1, 0.1), (1, 0, 0.05))])  # doctest: +SKIP
        >>> scene_cfg.prop_box.prim_path  # doctest: +SKIP
        '{ENV_REGEX_NS}/Prop_box'
    """
    for p in props:
        setattr(scene_cfg, f"prop_{p.name}", prop_object_cfg(p))
    if cfg is None:
        return
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    b = cfg.button
    sense = bool(cfg.contact.enabled)
    urdf = write_button_urdf(cfg, _urdf_dir(cfg))
    scene_cfg.button_scene = ArticulationCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{ASSET_PRIM}",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=str(urdf),
            fix_base=True,
            merge_fixed_joints=False,
            force_usd_conversion=True,
            activate_contact_sensors=sense,
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.0),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=FAR_AWAY, joint_pos={JOINT_NAME: 0.0}),
        actuators={
            "button": ImplicitActuatorCfg(
                joint_names_expr=[JOINT_NAME],
                stiffness=b.stiffness_n_per_m,
                damping=b.damping_ns_per_m,
                effort_limit_sim=1000.0,
                velocity_limit_sim=2.0,
            )
        },
    )
    if sense:
        setattr(scene_cfg, SENSOR_KEY, cap_contact_sensor_cfg(cfg.contact, f"{{ENV_REGEX_NS}}/{ASSET_PRIM}/{CAP_LINK}"))
    for p in props:
        setattr(scene_cfg, f"prop_{p.name}", prop_object_cfg(p))


def prop_object_cfg(p: PropSpec):
    """Isaac Lab ``RigidObjectCfg`` for a :class:`PropSpec` (sonic env only).

    Example:
        >>> prop_object_cfg(PropSpec("box", "box", (0.1, 0.1, 0.1), (0, 0, 1)))   # doctest: +SKIP
        RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Prop_box', ...)
    """
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg

    common = dict(
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            kinematic_enabled=p.static, linear_damping=p.linear_damping, angular_damping=p.angular_damping,
            disable_gravity=p.disable_gravity),
        mass_props=sim_utils.MassPropertiesCfg(mass=p.mass),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=p.collision),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(p.color)),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=p.friction[0], dynamic_friction=p.friction[1], restitution=p.restitution),
    )
    if p.shape == "box":
        shape = sim_utils.CuboidCfg(size=tuple(p.size), **common)
    elif p.shape == "cylinder":
        shape = sim_utils.CylinderCfg(radius=p.size[0], height=p.size[1], **common)
    elif p.shape == "sphere":
        shape = sim_utils.SphereCfg(radius=p.size[0], **common)
    else:
        raise ValueError(f"unknown prop shape {p.shape!r}")
    return RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/Prop_{p.name}", spawn=shape,
                          init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(p.pos), rot=tuple(p.quat)))


def install_scene_patch(cfg: ButtonSceneConfig | None, props: list[PropSpec] | None = None) -> None:
    """Monkeypatch ``MySceneCfg.__init__`` (call once, after the Isaac app has started).

    ``cfg=None`` adds only the props (no button wall).

    Example:
        >>> install_scene_patch(ButtonSceneConfig())      # doctest: +SKIP
    """
    from gear_sonic.envs.manager_env import modular_tracking_env_cfg as m

    orig = m.MySceneCfg.__init__

    def init(self, config, **kwargs):
        orig(self, config, **kwargs)
        add_scene_entities(self, cfg, props or [])
        added = ([SCENE_KEY] if cfg is not None else []) + [f"prop_{p.name}" for p in props or []]
        added += [SENSOR_KEY] if cfg is not None and cfg.contact.enabled else []
        print(f"[sim.scene_builder] added {added}", flush=True)

    m.MySceneCfg.__init__ = init


class ButtonSceneHandle:
    """Runtime handle on the button assembly of a live Isaac Lab scene.

    Example:
        >>> h = ButtonSceneHandle(env.scene)                     # doctest: +SKIP
        >>> h.set_button([0, 1], [[0.6, 0.0, 1.2], [0.6, 0.1, 1.3]], yaws=[0.0, 0.0])   # doctest: +SKIP
        >>> h.button_world_pose().shape                          # doctest: +SKIP
        torch.Size([2, 7])
    """

    def __init__(self, scene) -> None:
        import torch

        self.scene = scene
        self.art = scene[SCENE_KEY]
        self.joint_idx = self.art.find_joints(JOINT_NAME)[0][0]
        self.device = self.art.device
        act = self.art.cfg.actuators["button"]
        n = self.art.num_instances
        self.stiffness = torch.full((n,), float(act.stiffness), device=self.device)
        self.damping = torch.full((n,), float(act.damping), device=self.device)
        self.contact_reader = None  # cap contact sensor (cap_contact.CapContactReader) when the scene has one
        try:
            sensor_present = SENSOR_KEY in list(scene.keys())
        except Exception:  # noqa: BLE001 - scene without keys(): probe by item access
            sensor_present = False
        if sensor_present:
            from .cap_contact import CapContactReader

            self.contact_reader = CapContactReader(scene)
        self._contact_error_logged = False
        register_live_handle(self)  # the detector reads this handle's cap sensor when its caller passes no contact

    @property
    def has_contact_sensor(self) -> bool:
        """True when the scene carries the cap contact sensor.

        Example:
            >>> h.has_contact_sensor              # doctest: +SKIP
            True
        """
        return self.contact_reader is not None

    def cap_contact(self, env_id: int = 0) -> CapContact:
        """Contact on env ``env_id``'s cap after the last physics step (``CapContact.unavailable()`` without a sensor).

        Example:
            >>> c = h.cap_contact(0); c.hand_push_n, c.top_link          # doctest: +SKIP
            (2.71, 'right_hand_index_1_link')
        """
        if self.contact_reader is None:
            return CapContact.unavailable()
        try:
            return self.contact_reader.read(env_id)
        except Exception as e:  # noqa: BLE001 - telemetry must not break the run; the contact rule then fails safe
            if not self._contact_error_logged:
                print(f"[sim.scene_builder] cap contact read failed: {type(e).__name__}: {e}", flush=True)
                self._contact_error_logged = True
            return CapContact.unavailable()

    def cap_contact_arrays(self, env_ids) -> dict:
        """Telemetry arrays of :func:`cap_contact.contact_arrays` for ``env_ids`` ({} without a sensor).

        Example:
            >>> sorted(h.cap_contact_arrays([0]))[:2]                     # doctest: +SKIP
            ['cap_hand_force_n', 'cap_link_force_n']
        """
        from .cap_contact import contact_arrays

        if self.contact_reader is None:
            return {}
        return contact_arrays([self.cap_contact(int(e)) for e in env_ids])

    def set_spring(self, env_ids, stiffness_n_per_m, damping_ns_per_m) -> None:
        """Change the cap spring per environment at run time (penetration x stiffness sweep).

        Args:
            env_ids: env indices.
            stiffness_n_per_m: (N,) or scalar stiffness.
            damping_ns_per_m: (N,) or scalar damping.

        Example:
            >>> h.set_spring([0, 1], [300.0, 1200.0], [7.7, 15.5])        # doctest: +SKIP
            >>> h.stiffness.tolist()[:2]                                  # doctest: +SKIP
            [300.0, 1200.0]
        """
        import torch

        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        k = torch.as_tensor(np.broadcast_to(np.asarray(stiffness_n_per_m, dtype=np.float32), (len(ids),)).copy(),
                            device=self.device)
        c = torch.as_tensor(np.broadcast_to(np.asarray(damping_ns_per_m, dtype=np.float32), (len(ids),)).copy(),
                            device=self.device)
        self.art.write_joint_stiffness_to_sim(k[:, None], joint_ids=[self.joint_idx], env_ids=ids)
        self.art.write_joint_damping_to_sim(c[:, None], joint_ids=[self.joint_idx], env_ids=ids)
        self.stiffness[ids], self.damping[ids] = k, c

    def set_button(self, env_ids, face_centers_local, yaws=None) -> None:
        """Place the button rest-face centre at env-local ``face_centers_local`` (N,3) for ``env_ids``.

        Args:
            env_ids: env indices (list/array/tensor).
            face_centers_local: (N,3) positions in the env's local (motion) frame, metres.
            yaws: (N,) wall yaw (rad) or None for 0.

        Example:
            >>> h.set_button([0], [[0.6, 0.0, 1.2]])             # doctest: +SKIP
        """
        import torch

        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        pos = torch.as_tensor(np.asarray(face_centers_local, dtype=np.float32), device=self.device)
        yaws = np.zeros(len(ids)) if yaws is None else np.asarray(yaws, dtype=np.float64)
        quat = torch.as_tensor(np.stack([yaw_quat_wxyz(y) for y in yaws]).astype(np.float32), device=self.device)
        origins = self.scene.env_origins[ids]
        self.art.write_root_pose_to_sim(torch.cat([pos + origins, quat], dim=-1), env_ids=ids)
        self.art.write_root_velocity_to_sim(torch.zeros(len(ids), 6, device=self.device), env_ids=ids)
        zeros = torch.zeros(len(ids), self.art.num_joints, device=self.device)
        self.art.write_joint_state_to_sim(zeros, zeros, env_ids=ids)

    def button_depression(self):
        """(num_envs,) cap depression in metres (0 = rest, travel_m = bottomed).

        Example:
            >>> h.button_depression()  # doctest: +SKIP
            tensor([0.], device='cuda:0')
        """
        return self.art.data.joint_pos[:, self.joint_idx]

    def button_world_pose(self):
        """(num_envs, 7) root (= rest face centre) pose in the world: xyz + wxyz.

        Example:
            >>> h.button_world_pose().shape  # doctest: +SKIP
            torch.Size([1, 7])
        """
        import torch

        return torch.cat([self.art.data.root_pos_w, self.art.data.root_quat_w], dim=-1)

    def button_contact_force(self):
        """(num_envs,) ESTIMATED spring+damper force on the cap (N): k*x + c*v from the stiffness stored in this handle.

        This is computed in Python, not read from PhysX; :meth:`button_joint_force_physx` is the simulator's number.

        Example:
            >>> h.button_contact_force()  # doctest: +SKIP
            tensor([0.], device='cuda:0')
        """
        d = self.art.data
        x, v = d.joint_pos[:, self.joint_idx], d.joint_vel[:, self.joint_idx]
        return self.stiffness * x + self.damping * v

    def button_joint_force_physx(self):
        """(num_envs,) force PhysX applied along the cap's slide joint in the last step (N; drive + joint-limit force).

        Read with ``root_physx_view.get_dof_projected_joint_forces()``; NaN if the tensor API is unavailable.

        Example:
            >>> h.button_joint_force_physx()  # doctest: +SKIP
            tensor([-1.35], device='cuda:0')
        """
        import torch

        try:
            f = self.art.root_physx_view.get_dof_projected_joint_forces()
            return torch.as_tensor(f, device=self.device)[:, self.joint_idx].float()
        except Exception:  # noqa: BLE001  (telemetry must not break the run)
            return torch.full((self.art.num_instances,), float("nan"), device=self.device)
