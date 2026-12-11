"""Settings of the real-robot bring-up (the UI's **Init** button, **Stand**, **Soft stop**): ``configs/ui.yaml``
``real.bringup``, validated here. Every timeout, pattern and connection setting of :mod:`~agentic_humanoids.real.robot_link`,
:mod:`~agentic_humanoids.real.robot_init` and :mod:`~agentic_humanoids.real.init_check` comes from this model.

Example:
    >>> c = BringupConfig()
    >>> c.tmux_session, c.init_done_timeout_s, c.check_timeout("network"), c.check_timeout("unknown_check")
    ('ah_sonic', 90.0, 10.0, 30.0)
    >>> BringupConfig(prompt_timeout_s=0)
    Traceback (most recent call last):
    ...
    pydantic_core._pydantic_core.ValidationError: 1 validation error for BringupConfig
    prompt_timeout_s
      Input should be greater than 0 [type=greater_than, input_value=0, input_type=int]
    ...
"""

from __future__ import annotations

import re

from pydantic import Field, field_validator

from agentic_humanoids.schemas.base import AHModel

__all__ = ["BringupConfig"]

_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


class BringupConfig(AHModel):
    """``real.bringup`` block of ``configs/ui.yaml`` (defaults below match the file).

    Connection (one multiplexed OpenSSH connection per run, :class:`~agentic_humanoids.real.robot_link.RobotLink`):
    ``connect_timeout_s`` (ssh ``ConnectTimeout``), ``server_alive_interval_s`` / ``server_alive_count_max`` (a dead
    link is noticed after their product), ``control_persist_s`` (the master exits by itself this long after its last
    client, so a crashed run leaves nothing behind), ``command_timeout_s`` (default per remote command),
    ``stream_close_grace_s`` (a stream's remote reader gets this long to exit after its stdin closes before the local
    ssh is killed).

    Controller start: ``tmux_session``; ``controller_log_dir`` (relative to ``AH_ROBOT_DIR`` on the robot; the tmux
    pane is mirrored there with ``pipe-pane``); ``prompt_patterns`` (run_real.sh asks for ``yes``), ``init_done_patterns``,
    ``fail_patterns`` (any of them in the controller output fails the step at once: the exact fatal messages of
    ``scripts/real/robot/run_real.sh`` and its exit marker, never bare words such as ``Error`` or ``lacks`` that also
    appear in non-fatal lines; a controller that dies for any other reason ends in ``Controller exited`` /
    ``AH_CONTROLLER_EXITED``), ``ignore_patterns`` (a line holding one is never a failure, e.g. run_real.sh's
    ``WARNING: binary lacks the history-pad patch``); ``prompt_timeout_s``, ``init_done_timeout_s``;
    ``controller_log_tail_lines`` copied into the run folder (``controller.log``).

    Stop: ``cancel_cleanup_s`` bounds the clean-up of a stopped run (soft stop of a controller it started, log copy);
    after it the run abandons the rest, closes its link and exits. It must be below ``real.stop_grace_s`` (checked in
    :class:`~agentic_humanoids.ui.config.RealUIConfig`), so the run writes its own close events before any SIGKILL.

    Steps: ``release_tries`` / ``release_timeout_s`` (built-in locomotion release), ``stand_timeout_s``,
    ``zmq_port_default`` (``AH_ROBOT_ZMQ_PORT`` when hosts.env has none), ``soft_stop_timeout_s``.

    Home button and Init's last step (``real.robot_home``, ``real.hand_open``): ``home_stand_timeout_s`` (``sonic_planner.py
    release && sonic_planner.py idle``), ``standing_height_m`` (the SONIC planner's default body height IDLE stands at;
    shown on the card next to the measured pelvis height; same value as ``configs/taskloop_motion.yaml``
    ``walk.squat.standing_height_m``), ``hand_open_angles`` (the six Inspire joints, 1000 = open: ``hand_task.sh move
    --pose open``), ``hand_open_tol`` (a joint within this of its target counts as open), ``hand_open_timeout_s`` and
    ``hand_open_poll_s`` (settle wait per hand), ``hand_connect_timeout_s`` (Modbus TCP connect / read timeout).

    Read-only checks: ``check_timeout_s`` (default) and ``check_timeouts`` (per check), ``ping_timeout_s``,
    ``rs_wait_s`` (rs_stream_server start), ``models_wait_s`` / ``models_poll_s`` (perception models loading).

    Approvals: ``approval_long_poll_s`` (one ``GET /api/approval/<id>/wait`` request), ``approval_connect_timeout_s``,
    ``approval_file_poll_s`` (file fallback when the UI server is not reachable).

    Robot tools (Init's ``robot_tools`` check, :mod:`~agentic_humanoids.real.robot_tools`): ``tool_requirements`` = tool
    in ``$AH_ROBOT_DIR/ah_tools`` -> the sub-commands / options this code sends it; its ``--help`` on the robot must name
    every one, or Init stops before anything moves (and offers to install this checkout's copy).

    Logging: ``max_field_bytes`` (one stdout / stderr field of ``commands.jsonl``), ``output_tail_lines`` (shown in a
    failure card).

    Example: see the module docstring.
    """

    tmux_session: str = "ah_sonic"
    connect_timeout_s: float = Field(default=5.0, gt=0.0, allow_inf_nan=False)
    server_alive_interval_s: int = Field(default=5, ge=1)
    server_alive_count_max: int = Field(default=3, ge=1)
    control_persist_s: int = Field(default=60, ge=1)
    command_timeout_s: float = Field(default=30.0, gt=0.0, allow_inf_nan=False)
    stream_close_grace_s: float = Field(default=2.0, ge=0.0, allow_inf_nan=False)

    controller_log_dir: str = "logs/ah_sonic"
    prompt_patterns: list[str] = Field(default_factory=lambda: ["Type 'yes'"], min_length=1)
    init_done_patterns: list[str] = Field(default_factory=lambda: ["Init Done"], min_length=1)
    fail_patterns: list[str] = Field(default_factory=lambda: ["Binary lacks the Ctrl-C soft-stop patch", "refusing to start",
                                                              "Motion folder", "needs the init-pose patch build",
                                                              "is the robot network up?", "Not started.", "Controller exited",
                                                              "AH_CONTROLLER_EXITED"])  # fmt: skip
    ignore_patterns: list[str] = Field(default_factory=lambda: ["WARNING:"])
    prompt_timeout_s: float = Field(default=30.0, gt=0.0, allow_inf_nan=False)
    init_done_timeout_s: float = Field(default=90.0, gt=0.0, allow_inf_nan=False)
    controller_log_tail_lines: int = Field(default=400, ge=1)

    release_tries: int = Field(default=5, ge=1)
    release_timeout_s: float = Field(default=45.0, gt=0.0, allow_inf_nan=False)
    stand_timeout_s: float = Field(default=30.0, gt=0.0, allow_inf_nan=False)
    zmq_port_default: int = Field(default=5556, ge=1, le=65535)
    soft_stop_timeout_s: float = Field(default=10.0, gt=0.0, allow_inf_nan=False)
    home_stand_timeout_s: float = Field(default=30.0, gt=0.0, allow_inf_nan=False)
    standing_height_m: float = Field(default=0.789, gt=0.0, allow_inf_nan=False)
    hand_open_angles: list[int] = Field(default_factory=lambda: [1000] * 6, min_length=6, max_length=6)
    hand_open_tol: int = Field(default=50, ge=0, le=1000)
    hand_open_timeout_s: float = Field(default=3.0, gt=0.0, allow_inf_nan=False)
    hand_open_poll_s: float = Field(default=0.05, gt=0.0, allow_inf_nan=False)
    hand_connect_timeout_s: float = Field(default=1.5, gt=0.0, allow_inf_nan=False)
    cancel_cleanup_s: float = Field(default=5.0, gt=0.0, allow_inf_nan=False)

    check_timeout_s: float = Field(default=30.0, gt=0.0, allow_inf_nan=False)
    check_timeouts: dict[str, float] = Field(default_factory=lambda: {"network": 10.0, "head_camera": 30.0, "lowstate": 90.0,
                                                                      "hands": 30.0, "perception": 200.0, "generation": 300.0,
                                                                      "controller": 20.0, "locomotion": 25.0,
                                                                      "robot_tools": 60.0})  # fmt: skip
    ping_timeout_s: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    rs_wait_s: float = Field(default=10.0, ge=0.0, allow_inf_nan=False)
    models_wait_s: float = Field(default=180.0, ge=0.0, allow_inf_nan=False)
    models_poll_s: float = Field(default=2.0, gt=0.0, allow_inf_nan=False)

    approval_long_poll_s: float = Field(default=20.0, gt=0.0, le=120.0, allow_inf_nan=False)
    approval_connect_timeout_s: float = Field(default=2.0, gt=0.0, allow_inf_nan=False)
    approval_file_poll_s: float = Field(default=0.2, gt=0.0, allow_inf_nan=False)

    tool_requirements: dict[str, list[str]] = Field(default_factory=lambda: {
        "sonic_planner.py": ["start", "walk", "idle", "stop", "release", "hold", "--port", "--odom-iface", "--log"],
        "stream_motion.py": ["--port", "--manager", "--hands"],
        "lowstate_stream.py": ["--hz", "--max-s"],
        "gripper.py": ["status", "open", "close", "width", "--hand"],
        "hand_skill.py": ["grasp"],  # its options belong to the sub-commands
        "inspire_hand.py": ["track", "calibrate"],
        "hand_run.py": []})  # fmt: skip

    max_field_bytes: int = Field(default=1_000_000, ge=1024)
    output_tail_lines: int = Field(default=12, ge=1)

    @field_validator("tmux_session")
    @classmethod
    def _session_name(cls, v: str) -> str:
        if not _SESSION_RE.match(v):
            raise ValueError(f"tmux_session must match {_SESSION_RE.pattern}, got {v!r}")
        return v

    @field_validator("hand_open_angles")
    @classmethod
    def _angles(cls, v: list[int]) -> list[int]:
        if any(not 0 <= a <= 1000 for a in v):
            raise ValueError(f"hand_open_angles must be in 0..1000, got {v}")
        return v

    @field_validator("tool_requirements")
    @classmethod
    def _known_tools(cls, v: dict[str, list[str]]) -> dict[str, list[str]]:
        from agentic_humanoids.real.robot_tools import TOOL_SOURCES

        unknown = sorted(set(v) - set(TOOL_SOURCES))
        if unknown:
            raise ValueError(f"tool_requirements: no source in this checkout for {unknown} (robot_tools.TOOL_SOURCES)")
        return v

    @field_validator("check_timeouts")
    @classmethod
    def _positive(cls, v: dict[str, float]) -> dict[str, float]:
        bad = {k: t for k, t in v.items() if not t > 0}
        if bad:
            raise ValueError(f"check_timeouts must be > 0: {bad}")
        return v

    def check_timeout(self, name: str) -> float:
        """Timeout of read-only check ``name`` (``check_timeouts``, else ``check_timeout_s``).

        Example: see the module docstring.
        """
        return float(self.check_timeouts.get(name, self.check_timeout_s))
