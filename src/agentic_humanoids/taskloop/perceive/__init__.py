"""Track P of the task loop: head-camera perception in ``robot_base``, the robot state with palm points by FK, the
C0 / C1 / C2 perception gates (R4 HERO verify, R9 KnowNo, R11, R13) and the explore executor (R5). See ``README.md``.

Example:
    >>> from agentic_humanoids.taskloop.perceive import LivePerceiver, LowstateReader, PalmVerifier, ExploreSession
    >>> from agentic_humanoids.taskloop.interfaces import Perceiver, StateReader
    >>> isinstance(LivePerceiver(None, None), Perceiver), isinstance(LowstateReader(lambda: {}), StateReader)
    (True, True)
"""

from agentic_humanoids.taskloop.perceive.config import PerceiveConfig, load_perceive_config
from agentic_humanoids.taskloop.perceive.explore import ExploreOutcome, ExploreSession, handle_explore_tool
from agentic_humanoids.taskloop.perceive.hypotheses import ClaudeHypothesisRanker
from agentic_humanoids.taskloop.perceive.kinematics import BaseKinematics
from agentic_humanoids.taskloop.perceive.locate import LivePerceiver
from agentic_humanoids.taskloop.perceive.state import LowstateReader, capture_lowstate_source, hands_from_suite, npz_lowstate_source
from agentic_humanoids.taskloop.perceive.verify import PalmVerifier, ambiguity_question, check_stance, check_target, explain
from agentic_humanoids.taskloop.perceive.vlm_locate import ClaudeBoxLocator

__all__ = ["PerceiveConfig", "load_perceive_config", "ExploreOutcome", "ExploreSession", "handle_explore_tool",
           "ClaudeHypothesisRanker", "ClaudeBoxLocator", "BaseKinematics", "LivePerceiver", "LowstateReader", "capture_lowstate_source",
           "hands_from_suite", "npz_lowstate_source", "PalmVerifier", "ambiguity_question", "check_stance", "check_target",
           "explain"]  # fmt: skip
