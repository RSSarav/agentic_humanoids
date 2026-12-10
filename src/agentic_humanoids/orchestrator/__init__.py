from agentic_humanoids.orchestrator.executors.free_motion import register_free_motion
from agentic_humanoids.orchestrator.wrist import register_rotate_wrist

register_rotate_wrist()  # API-2 skill "rotate_wrist" (orchestrator.wrist) is available wherever the package is imported
register_free_motion()  # API-2 skill "free_motion" (orchestrator.executors.free_motion, M3), same mechanism
