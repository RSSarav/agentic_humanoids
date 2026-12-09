"""Checks the per-environment object variety of a task: sizes, settled heights, mass, friction.

Builds the task, steps it with zero actions (arms hold their default pose, hands open) for a
short time, and prints what the physics engine actually holds. An object whose collision
shape was really scaled settles with its centre half its own height above the support
surface, so ``settle_error`` close to 0 for every environment shows that the size
randomisation reached the physics, not only the visuals.

Run from ``DreamControl/Training``::

    python scripts/reinforcement_learning/rsl_rl/ah_check_objects.py --headless --num_envs 64 \
        --task Isaac-Motion-Tracking-AH-Cube-Top-Pick-UB-Real-v0
    # last line: AH_OBJECT_CHECK {"task": "...", "size_min_m": [...], "size_max_m": [...], ...}
"""

import argparse
import json

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--task", required=True, help="Gym task id.")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--settle_s", type=float, default=1.0, help="Simulated time before measuring.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import isaaclab_tasks  # noqa: E402, F401
import torch  # noqa: E402
from isaaclab_tasks.manager_based.interactive_motion_tracking.ah_object_variety import (  # noqa: E402
    variety,
)
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402


def main() -> dict:
    """Runs the check and returns the result dictionary."""
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    unwrapped = env.unwrapped
    env.reset()
    actions = torch.zeros(
        unwrapped.num_envs, unwrapped.action_manager.total_action_dim, device=unwrapped.device
    )
    with torch.inference_mode():
        for _ in range(int(args_cli.settle_s / unwrapped.step_dt)):
            obs = env.step(actions)[0]

    obj = unwrapped.scene["object"]
    size = variety.object_size(unwrapped)
    surface = unwrapped.cfg.events.reset_object.params["surface_height"]
    settle_error = obj.data.root_pos_w[:, 2] - variety.rest_height(unwrapped, surface)
    friction = obj.root_physx_view.get_material_properties()[..., 0]
    mass = obj.root_physx_view.get_masses()

    robot = unwrapped.scene["robot"]

    def link_distance(a: str, b: str) -> float:
        ids, _ = robot.find_bodies([a, b], preserve_order=True)
        pos = robot.data.body_pos_w[0, ids]
        return round(float(torch.norm(pos[0] - pos[1])), 4)

    result = {
        "task": args_cli.task,
        "num_envs": unwrapped.num_envs,
        # The stepped observation, not the manager's declared size: before the motion library
        # exists the object term returns 7 numbers whatever its settings are.
        "obs_dim": int(obs["policy"].shape[1]),
        "action_dim": int(unwrapped.action_manager.total_action_dim),
        "size_min_m": [round(v, 4) for v in size.min(dim=0).values.tolist()],
        "size_max_m": [round(v, 4) for v in size.max(dim=0).values.tolist()],
        "distinct_heights": int(torch.unique(torch.round(size[:, 2] * 1e4)).numel()),
        "mass_kg_min_max": [round(float(mass.min()), 4), round(float(mass.max()), 4)],
        "friction_min_max": [round(float(friction.min()), 3), round(float(friction.max()), 3)],
        "settle_error_m_min_max": [
            round(float(settle_error.min()), 4),
            round(float(settle_error.max()), 4),
        ],
        "settled_within_5mm": int((settle_error.abs() < 0.005).sum().item()),
        "open_hand_thumb2_to_index1_link_m": link_distance(
            "right_hand_thumb_2_link", "right_hand_index_1_link"
        ),
        "open_hand_thumb2_to_middle1_link_m": link_distance(
            "right_hand_thumb_2_link", "right_hand_middle_1_link"
        ),
    }
    print("AH_OBJECT_CHECK " + json.dumps(result), flush=True)
    env.close()
    return result


if __name__ == "__main__":
    main()
    simulation_app.close()
