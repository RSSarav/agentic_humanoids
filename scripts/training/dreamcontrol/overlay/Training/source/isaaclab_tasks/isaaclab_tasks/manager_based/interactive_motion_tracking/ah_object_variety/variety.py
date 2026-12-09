"""Per-environment object size: configuration, size lookup, reset and lift reward.

The released tasks place the object and judge the lift with absolute heights that are only
right for the one released object. Here the same numbers are expressed relative to the
object's resting height (support surface + half the object's height), so they mean the same
thing for every size. At the released object size they reproduce the released values exactly.
"""

from __future__ import annotations

import os

import omni.usd
import torch
import yaml

import isaaclab.sim as sim_utils
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab_tasks.manager_based.interactive_motion_tracking.g1.motion_tracking_interactive_base_real import (
    object_above_threshold,
    reset_object_state,
)

_CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "object_variety.yaml")


def load_task_numbers(task: str) -> dict:
    """Returns the numbers of one task from ``object_variety.yaml``.

    Example::

        load_task_numbers("cube_top_pick")["edge_m"]   # -> [0.04, 0.07]
    """
    with open(_CONFIG_FILE, encoding="utf-8") as stream:
        return yaml.safe_load(stream)[task]


def scale_range(size_range_m: dict, nominal_size_m: tuple) -> dict:
    """Converts per-axis size ranges (metres) to scale ranges of a cuboid of the nominal size.

    Example::

        scale_range({"x": [0.03, 0.06], "z": [0.18, 0.30]}, (0.05, 0.05, 0.2))
        # -> {"x": (0.6, 1.2), "z": (0.9, 1.5)}   (an axis that is not listed keeps scale 1)
    """
    axes = {"x": 0, "y": 1, "z": 2}
    return {
        axis: (low / nominal_size_m[axes[axis]], high / nominal_size_m[axes[axis]])
        for axis, (low, high) in size_range_m.items()
    }


def object_size(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Returns the object's size in metres per environment, shape (num_envs, 3).

    It is the spawned cuboid size times the USD scale that ``randomize_rigid_body_scale`` wrote
    before the simulation started. Read from the stage once, then cached on the environment.

    Example::

        object_size(env)[0]   # -> tensor([0.0512, 0.0512, 0.0512]) for a 5.12 cm cube in env 0
    """
    cached = getattr(env, "_ah_object_size", None)
    if cached is not None:
        return cached
    asset = env.scene["object"]
    stage = omni.usd.get_context().get_stage()
    nominal = torch.tensor(asset.cfg.spawn.size, dtype=torch.float32)
    scales = []
    for prim_path in sim_utils.find_matching_prim_paths(asset.cfg.prim_path):
        scale = stage.GetPrimAtPath(prim_path).GetAttribute("xformOp:scale").Get()
        scales.append([1.0, 1.0, 1.0] if scale is None else [scale[0], scale[1], scale[2]])
    size = (torch.tensor(scales, dtype=torch.float32) * nominal).to(env.device)
    if size.shape[0] != env.num_envs:
        raise RuntimeError(f"found {size.shape[0]} object prims for {env.num_envs} environments")
    env._ah_object_size = size
    low, high = size.min(dim=0).values.tolist(), size.max(dim=0).values.tolist()
    print(f"[ah_object_variety] object size per axis (m): min {low} max {high}")
    return size


def rest_height(env: ManagerBasedRLEnv, surface_height: float) -> torch.Tensor:
    """Height of the object's centre when it stands on the surface, shape (num_envs,)."""
    return surface_height + 0.5 * object_size(env)[:, 2]


def reset_object_on_surface(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    offset: tuple[float, float],
    surface_height: float,
    drop_clearance: float,
):
    """Places the object like the released ``reset_object_state``, at its own resting height.

    The released term puts the object's centre at a fixed height; this one puts it
    ``drop_clearance`` above the resting height of the environment's own object.
    """
    if not hasattr(env, "start_motion_times"):
        return
    height = rest_height(env, surface_height)[env_ids] + drop_clearance
    reset_object_state(env, env_ids, offset=list(offset), height=height)


def object_lifted(
    env: ManagerBasedRLEnv, surface_height: float, lift_height: float, ramp: float
) -> torch.Tensor:
    """The released ``object_above_threshold`` with thresholds relative to the resting height.

    Full reward when the object's centre is ``lift_height`` above its resting height, a linear
    ramp over the last ``ramp`` metres below that; counted only while the reference says the hand
    is closed. Also feeds ``env.n_successes`` exactly as the released term does.
    """
    height_thres = rest_height(env, surface_height) + lift_height
    return object_above_threshold(env, height_thres=height_thres, fall_thres=height_thres - ramp)


def size_event(scale: tuple[float, float] | dict) -> EventTerm:
    """Event term that draws the object's scale per environment before the simulation starts.

    A tuple scales all three axes by the same factor (a cube stays a cube); a dict as returned
    by :func:`scale_range` scales the listed axes independently.
    """
    return EventTerm(
        func=mdp.randomize_rigid_body_scale,
        mode="prestartup",
        params={"scale_range": scale, "asset_cfg": SceneEntityCfg("object")},
    )


def mass_event(mass_range_kg: tuple[float, float]) -> EventTerm:
    """Event term that sets the object's mass per environment (uniform, absolute, kg)."""
    return EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "mass_distribution_params": tuple(mass_range_kg),
            "operation": "abs",
        },
    )


def friction_event(friction_range: tuple[float, float]) -> EventTerm:
    """Event term that draws the object's friction per environment (static = dynamic)."""
    return EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "static_friction_range": tuple(friction_range),
            "dynamic_friction_range": tuple(friction_range),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )


def make_lift_relative(cfg, reward_name: str) -> None:
    """Rewrites a released task's object reset and lift reward relative to the resting height.

    Reads the released absolute numbers from ``cfg`` (reset height, lift thresholds, platform
    and object size) and swaps in :func:`reset_object_on_surface` and :func:`object_lifted`
    with the equivalent relative numbers. Call it BEFORE changing ``cfg.scene.object``.
    Also turns off physics replication, which per-environment USD scaling requires.

    Example (released Pick-Top: platform top 0.9 m, object 0.08 m high, reset and lift at 1.05 m)::

        make_lift_relative(cfg, "object_above_threshold_val")
        cfg.events.reset_object.params
        # -> {"offset": [0.013, 0.0], "surface_height": 0.9, "drop_clearance": 0.11}
    """
    platform = cfg.scene.platform
    surface = platform.init_state.pos[2] + 0.5 * platform.spawn.size[2]
    released_rest = surface + 0.5 * cfg.scene.object.spawn.size[2]

    reset = cfg.events.reset_object
    reset.params = {
        "offset": list(reset.params["offset"]),
        "surface_height": surface,
        "drop_clearance": reset.params["height"] - released_rest,
    }
    reset.func = reset_object_on_surface

    reward = getattr(cfg.rewards, reward_name)
    reward.params = {
        "surface_height": surface,
        "lift_height": reward.params["height_thres"] - released_rest,
        "ramp": reward.params["height_thres"] - reward.params["fall_thres"],
    }
    reward.func = object_lifted

    cfg.scene.replicate_physics = False
