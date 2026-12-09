"""Two-handed pick of a box with randomised size.

Derived from the released ``Isaac-Motion-Tracking-Bimanual-Pick-Real-v0`` (full body,
reference set ``Bimanual_Pick_real``). Changed: the 15 x 37 x 20 cm box gets a per-environment
depth (x), width between the hands (y) and height (z). Observations (96 numbers, the layout of
``deploy_*_Bimanual_Pick.py``) and the mass randomisation are the released ones.
"""

from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.interactive_motion_tracking.g1.motion_tracking_bimanual_pick_real_env import (
    G1BimanualPickRealEnvCfg,
)

from . import variety


@configclass
class G1BimanualBoxPickRealEnvCfg(G1BimanualPickRealEnvCfg):
    """Released Bimanual-Pick task with a box of random depth, width and height."""

    def __post_init__(self):
        super().__post_init__()
        numbers = variety.load_task_numbers("bimanual_box_pick")
        size_range = {"x": numbers["depth_m"], "y": numbers["width_m"], "z": numbers["height_m"]}

        variety.make_lift_relative(self, "object_above_threshold")
        self.events.object_size = variety.size_event(
            variety.scale_range(size_range, self.scene.object.spawn.size)
        )
