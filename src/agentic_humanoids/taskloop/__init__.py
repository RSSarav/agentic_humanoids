"""Generic task loop for ANY typed task on the real G1: Claude orchestrates a fixed tool catalogue through a statically
checked plan graph; code enforces limits, retries and approvals. Interfaces in :mod:`.interfaces` (see ``README.md``).

Example:
    >>> from agentic_humanoids.taskloop.interfaces import TOOLS
    >>> "dc_motion" in TOOLS
    True
"""
