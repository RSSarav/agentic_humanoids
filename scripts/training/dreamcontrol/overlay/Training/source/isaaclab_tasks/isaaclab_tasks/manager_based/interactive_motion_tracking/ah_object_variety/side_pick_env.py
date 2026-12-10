"""Side pick of a tall thin object (handle-like) with randomised width and height.

Derived from the released ``Isaac-Motion-Tracking-Pick-UB-Real-v0`` (fixed base, upper body,
reference set ``Pick_real2``). Changed: the 5 x 5 x 20 cm object gets a per-environment width
(x and y drawn independently) and height; the object observation is position-only (57
numbers, the layout of ``deploy_*_Pick_UB.py``). The mass randomisation is the released one.
"""

from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.interactive_motion_tracking.g1.motion_tracking_pick_ub_real_env import (
    G1PickUBRealEnvCfg,
)

from . import variety


@configclass
class G1SidePickUBRealEnvCfg(G1PickUBRealEnvCfg):
    """Released Pick upper-body task with a tall object of random width and height."""

    def __post_init__(self):
        super().__post_init__()
        numbers = variety.load_task_numbers("side_pick")
        size_range = {"x": numbers["width_m"], "y": numbers["width_m"], "z": numbers["height_m"]}

        variety.make_lift_relative(self, "object_above_threshold")
        self.events.object_size = variety.size_event(
            variety.scale_range(size_range, self.scene.object.spawn.size)
        )
        self.observations.policy.rel_pose_object.params["only_pos"] = True
