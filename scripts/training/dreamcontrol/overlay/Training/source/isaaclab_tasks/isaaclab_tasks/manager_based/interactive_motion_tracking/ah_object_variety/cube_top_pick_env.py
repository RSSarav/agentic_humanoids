"""Top pick of a small cube with a randomised edge, mass and friction.

Derived from the released ``Isaac-Motion-Tracking-Pick-Top-UB-Real-v0`` (fixed base, upper
body, reference set ``Pick_Top_real1``). Changed: the 5 x 15 x 8 cm box becomes a cube whose
edge is drawn per environment; its mass and friction are drawn per environment; the object
observation is position-only (57 numbers, the layout of ``deploy_*_Pick_Top_UB.py``).
"""

from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.interactive_motion_tracking.g1.motion_tracking_pick_top_ub_real_env import (
    G1PickTopUBRealEnvCfg,
)

from . import variety


@configclass
class G1CubeTopPickUBRealEnvCfg(G1PickTopUBRealEnvCfg):
    """Released Pick-Top upper-body task with a cube of random edge, mass and friction."""

    def __post_init__(self):
        super().__post_init__()
        numbers = variety.load_task_numbers("cube_top_pick")
        edge_low, edge_high = numbers["edge_m"]

        variety.make_lift_relative(self, "object_above_threshold_val")
        self.scene.object.spawn.size = (edge_low, edge_low, edge_low)
        self.events.object_size = variety.size_event((1.0, edge_high / edge_low))
        self.events.object_mass = variety.mass_event(numbers["mass_kg"])
        self.events.object_friction = variety.friction_event(numbers["friction"])
        self.observations.policy.rel_pose_object.params["only_pos"] = True
