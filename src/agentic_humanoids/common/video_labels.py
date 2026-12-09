"""Labels burned into video frames that do not come from a physics-simulation camera (shared by ``render`` and
``sim.cameras``; plain strings, no dependencies).

Example:
    >>> REPLAY_LABEL, PREVIEW_LABEL
    ('KINEMATIC REPLAY - no physics', 'REFERENCE MOTION PREVIEW - not simulated')
"""

#: replay of recorded robot state (Isaac / SONIC telemetry) in MuJoCo: no physics, no collisions
REPLAY_LABEL = "KINEMATIC REPLAY - no physics"
#: MuJoCo preview of a generated / reference motion before SONIC tracks it
PREVIEW_LABEL = "REFERENCE MOTION PREVIEW - not simulated"
#: default label of any other MuJoCo render
KINEMATIC_LABEL = "MuJoCo kinematic render - no physics"

__all__ = ["REPLAY_LABEL", "PREVIEW_LABEL", "KINEMATIC_LABEL"]
