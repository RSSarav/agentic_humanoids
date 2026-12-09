"""Pick tasks with per-environment object variety (agentic_humanoids ticket HD-12).

Each task subclasses one released DreamControl "real" task and changes only the object:
its size is drawn per environment (USD scale, set before the simulation starts) and its mass
and friction are randomised. Rewards, actions and reference trajectories are the released
ones. The upper-body tasks observe the object position without the constant identity
quaternion, which is the 57-number layout that DreamControl's own deploy scripts and shipped
upper-body policies use. The numbers come from ``object_variety.yaml`` next to this file
(source of truth: ``configs/training/dc_object_variety.yaml`` in agentic_humanoids).

This package is an overlay: ``scripts/training/dreamcontrol/sync.sh`` copies it into a
DreamControl working copy. ``isaaclab_tasks`` imports every sub-package, which registers the
tasks below.

Example (from ``DreamControl/Training``)::

    ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
        --task=Isaac-Motion-Tracking-AH-Cube-Top-Pick-UB-Real-v0 --headless
    # -> logs/rsl_rl/g1/<time>-AH-Cube-Top-Pick-UB-Real-a/model_<iteration>.pt
"""

import gymnasium as gym

from ..g1 import agents

_TASKS = {
    "Isaac-Motion-Tracking-AH-Cube-Top-Pick-UB-Real-v0": "cube_top_pick_env:G1CubeTopPickUBRealEnvCfg",
    "Isaac-Motion-Tracking-AH-Side-Pick-UB-Real-v0": "side_pick_env:G1SidePickUBRealEnvCfg",
    "Isaac-Motion-Tracking-AH-Bimanual-Box-Pick-Real-v0": "bimanual_box_pick_env:G1BimanualBoxPickRealEnvCfg",
}

for _task_id, _entry in _TASKS.items():
    gym.register(
        id=_task_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{_entry}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FlatPPORunnerCfg",
            "skrl_cfg_entry_point": f"{agents.__name__}:skrl_flat_ppo_cfg.yaml",
        },
    )
