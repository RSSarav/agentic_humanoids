from agentic_humanoids.orchestrator.pick.shift_stance import register_shift_stance
from agentic_humanoids.orchestrator.wrist import register_rotate_wrist

register_rotate_wrist()  # API-2 skill "rotate_wrist" (orchestrator.wrist) is available wherever the package is imported
register_shift_stance()  # API-2 skill "shift_stance" (orchestrator.pick.shift_stance): one walk-bank step, agent tool
