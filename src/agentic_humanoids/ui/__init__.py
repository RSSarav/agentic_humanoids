"""Agent UI (ticket M8): a separate server process that shows a run's agentic decisions in the browser.

Replay mode: ``python -m agentic_humanoids.ui --replay runs/ui/<run>`` serves a vanilla-JS page (chat cards per tool
call with the arguments the model chose and the measured result, a "why?" toggle with the model's text, session
status, detector chips, a top-down 2D scene and the run video) and streams ``events.jsonl`` over a WebSocket in seq
order, resumable with ``resume_from``. The episode side only writes files (``common.events``); nothing here is
imported by it. Live mode (M9) watches a run while it is written; harness mode (``--harness``) is the chat page that
starts a sort run with Claude as the agent (``launcher``, ``harness``) and shows what Claude is sent and answers each
turn (``agent_prompt`` events). ``server`` needs ``fastapi`` / ``uvicorn`` (``.envs/sonic``); the other modules are pure Python.

Example:
    >>> from agentic_humanoids.ui import load_ui_config, replay_delays
    >>> load_ui_config().server.port, replay_delays([{"t_wall": 0.0}, {"t_wall": 9.0}], 1.0, 0.3, 2.5)
    (8200, [0.0, 2.5])
"""

from agentic_humanoids.ui.config import UIConfig, load_ui_config
from agentic_humanoids.ui.frames import frame_time_s, list_videos
from agentic_humanoids.ui.replay import ReplayControl, events_from, replay_delays
from agentic_humanoids.ui.tail import EventTail, load_run_events

__all__ = ["UIConfig", "load_ui_config", "EventTail", "load_run_events", "events_from", "replay_delays",
           "ReplayControl", "list_videos", "frame_time_s"]  # fmt: skip
