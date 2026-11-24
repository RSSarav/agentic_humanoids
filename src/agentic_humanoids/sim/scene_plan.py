"""Per-environment plan of a scene smoke run: scene spec + scripted probe + extra props (pure python).

``plan_env(scene, env_rc)`` turns one entry of a scene-run config (``scene_runner``) into an :class:`EnvPlan`;
``run_props(plans, scene)`` lists the Isaac props shared by all envs (every env has the same prop set; per-env
layouts are written at reset). Script types: ``idle``, ``grasp_lift`` / ``pass_by`` (tabletop, 141 + 086),
``carry_drop`` (ball_basket, 141 + 087), ``push`` (kick, 067.1), ``drop_proxy`` (sit, 067.2: a 10 kg pelvis-sized box
dropped on the seat or beside the chair). Probe / proxy geometry, drop height and script defaults come from the
``scripted`` block of ``configs/sim/m3a_smoke.yaml`` (:class:`~agentic_humanoids.sim.smoke_config.ScriptedConfig`).

Example:
    >>> p = plan_env("tabletop", {"seed": 0, "script": {"type": "grasp_lift", "object": "box_blue"}})
    >>> p.script.kind, p.spec.seed, p.grasp_objects
    ('grasp_lift', 0, ['mug_red', 'box_blue', 'ball_green'])
    >>> [x.name for x in run_props([p], "tabletop")][-1]
    'probe'
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np

from .scene_builder import PropSpec
from .scenes import build_scene
from .scenes.base import SceneSpec
from .scripted import PARK, HandScript, carry_drop_script, grasp_lift_script, idle_script, pass_by_script, push_script
from .smoke_config import ScriptedConfig, SmokeConfig


def scripted_config() -> ScriptedConfig:
    """The ``scripted`` block of ``configs/sim/m3a_smoke.yaml``.

    Example:
        >>> scripted_config().proxy_park
        (-0.8, 0.9, 0.061)
    """
    return SmokeConfig.from_yaml().scripted


@dataclass
class EnvPlan:
    """Everything one env needs.

    Attributes:
        spec: scene layout of this env.
        script: probe path (+ grasp window).
        grasp_objects: graspable object ids (attach candidates).
        proxy_start: (3,) start of the pelvis proxy (sit) or None.
        meta: numbers for the analysis (expected outcome, placement numbers).

    Example:
        >>> plan_env('kick', {'script': {'type': 'idle'}}).proxy_start is None
        True
    """

    spec: SceneSpec
    script: HandScript
    grasp_objects: list[str]
    proxy_start: np.ndarray | None = None
    meta: dict = field(default_factory=dict)


def _top_z(spec: SceneSpec, oid: str) -> float:
    o = spec.get(oid)
    return float(o.pos[2] + o.extents()[2] / 2)


def plan_env(scene: str, env_rc: dict, kin=None, cfg: ScriptedConfig | None = None) -> EnvPlan:
    """Build the plan of one env (see module docstring for ``env_rc`` keys: seed, script, placement).

    Example:
        >>> p = plan_env('ball_basket', {'seed': 1, 'script': {'type': 'carry_drop', 'object': 'ball_red'}})
        >>> p.script.kind, p.meta['release_ball_center']
        ('carry_drop', [0.75, -0.45, 0.312])
    """
    cfg = cfg or scripted_config()
    seed = int(env_rc.get("seed", 0))
    sc = env_rc.get("script", {"type": "idle"})
    kind = sc.get("type", "idle")
    meta: dict = {"expect": env_rc.get("expect")}
    kw: dict = {}
    if scene in ("kick", "sit") and env_rc.get("placement", "default") != "default":
        from .kinematics import G1Kinematics, load_canonical_npz
        from .paths import resolve

        kin = kin or G1Kinematics()
        motion = load_canonical_npz(resolve(env_rc["placement"]))
        if scene == "kick":
            from .scenes.kick import kick_placement_from_motion

            pl = kick_placement_from_motion(motion, kin=kin)
            kw = {"center": pl["center"], "direction": pl["direction"]}
            meta.update(kick_frame=pl["kick_frame"], foot_gap_m=pl["foot_gap_m"], floating=pl["floating"])
        else:
            from .scenes.sit import sit_placement_from_motion

            pl = sit_placement_from_motion(motion, kin=kin)
            kw = {"placement": pl}
            meta.update(sit_frame=pl["sit_frame"], pelvis_low_z=pl["pelvis_low_z"], seat_top_z=pl["seat_top_z"])
    spec = build_scene(scene, seed=seed, **kw)
    graspable = [o.object_id for o in spec.objects if o.graspable]
    proxy = None
    if kind == "idle":
        script = idle_script()
    elif kind == "grasp_lift":
        oid = sc["object"]
        script = grasp_lift_script(spec.get(oid).pos, _top_z(spec, oid), lift_m=sc.get("lift_m", cfg.lift_m),
                                   hold_s=sc.get("hold_s", cfg.hold_s))
        meta["object"] = oid
    elif kind == "pass_by":
        oid = sc["object"]
        o = spec.get(oid)
        script = pass_by_script(o.pos, _top_z(spec, oid), offset_m=sc.get("offset_m", cfg.pass_by_offset_m),
                                half_size=float(np.max(o.extents()[:2]) / 2))
        meta["object"] = oid
    elif kind == "carry_drop":
        oid = sc["object"]
        lo, hi = spec.extras["basket_inner_aabb"]
        r = spec.extras["ball_radius_m"]
        cxy = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2]
        script = carry_drop_script(spec.get(oid).pos, r, cxy, lo[2] + sc.get("drop_height_m", cfg.drop_height_m))
        meta.update(object=oid, **script.meta)
    elif kind == "push":
        oid = spec.objects[0].object_id
        d = np.asarray(spec.extras["kick_direction"], float)
        dh = d[:2] if np.linalg.norm(d[:2]) > 1e-3 else np.array([1.0, 0.0])
        script = push_script(spec.get(oid).pos, spec.extras["ball_radius_m"], [*dh, 0.0], push_m=sc.get("push_m", cfg.push_m),
                             probe_half_m=cfg.probe_size_m[0] / 2)
        meta.update(object=oid, push_direction=[*(dh / np.linalg.norm(dh)).tolist(), 0.0])
    elif kind == "drop_proxy":
        script = idle_script()
        lo, hi = (np.asarray(v) for v in spec.extras["seat_aabb"])
        c = (lo + hi) / 2
        if sc.get("where", "seat") == "seat":
            proxy = np.array([c[0], c[1], hi[2] + cfg.proxy_size_m[2] / 2 + cfg.proxy_drop_gap_m])
        else:                                     # on the floor beside the chair (along its width axis)
            yaw = spec.extras.get("yaw", 0.0)
            side = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
            proxy = np.array([c[0], c[1], cfg.proxy_size_m[2] / 2 + cfg.proxy_drop_gap_m]) + side * cfg.proxy_beside_m
        meta["proxy_where"] = sc.get("where", "seat")
    else:
        raise ValueError(f"unknown script type {kind!r}")
    return EnvPlan(spec, script, graspable, proxy, meta)


def run_props(plans: list[EnvPlan], scene: str, cfg: ScriptedConfig | None = None) -> list[PropSpec]:
    """Props shared by all envs: env 0's scene props + the kinematic probe (+ the pelvis proxy for ``sit``).

    The probe collides only in the kick scene (it pushes the ball); elsewhere it is a contact-free palm marker.

    Example:
        >>> [x.name for x in run_props([plan_env('sit', {'script': {'type': 'idle'}})], 'sit')][-2:]
        ['probe', 'pelvis_proxy']
    """
    cfg = cfg or scripted_config()
    # gravity of floating/attached objects is handled per env at run time (PropSceneHandle anti-gravity force), so no
    # prop spawns with gravity disabled (that would double the compensation in envs that float).
    props = [dataclasses.replace(p, disable_gravity=False) for p in plans[0].spec.prop_specs()]
    props.append(PropSpec("probe", "box", tuple(cfg.probe_size_m), PARK, static=True, collision=scene == "kick",
                          color=(0.1, 0.3, 0.9)))
    if scene == "sit":
        props.append(PropSpec("pelvis_proxy", "box", tuple(cfg.proxy_size_m), tuple(cfg.proxy_park), static=False,
                              mass=cfg.proxy_mass_kg, color=(0.2, 0.6, 0.9)))
    return props
