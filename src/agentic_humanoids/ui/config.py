"""UI server settings: the ``server``, ``replay``, ``live``, ``canvas``, ``harness``, ``skills``, ``sim3d`` and ``plan`` blocks of
``configs/ui.yaml`` (M8 replay, M9 live, harness: the chat page that starts a sort run).

The ``video`` block of the same file belongs to ``sim.cameras`` and the ``events`` block to ``common.events``; this
module reads only its own blocks.

Example:
    >>> c = load_ui_config(["replay.speed=2"])
    >>> c.server.port, c.replay.speed, c.canvas.footprint_m["cube"], c.live.max_frame_hz
    (8200, 2.0, 0.06, 25.0)
    >>> c.harness.gpus, c.skills.label_of("place")
    ([8, 9], 'IK motion')
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from agentic_humanoids.real.bringup_config import BringupConfig
from agentic_humanoids.schemas.base import AHModel

__all__ = ["ServerConfig", "ReplayConfig", "LiveConfig", "CanvasConfig", "HarnessConfig", "RealUIConfig", "RealAskConfig", "SkillKind", "ToolLabel",
           "SkillsConfig", "PlanConfig", "SceneViewConfig", "MeasuredStateConfig", "Sim3DConfig", "UIConfig", "load_ui_config"]


class ServerConfig(AHModel):
    """``server`` block: where the UI listens and which run video it shows first.

    Example:
        >>> ServerConfig().host
        '127.0.0.1'
    """

    host: str = "127.0.0.1"
    port: int = Field(default=8200, ge=1, le=65535)
    poll_s: float = Field(default=0.05, gt=0.0)
    video_order: list[str] = Field(default_factory=lambda: ["composite", "world_camera"])
    frame_jpeg_quality: int = Field(default=85, ge=1, le=100)
    frame_max_age_s: int = Field(default=3600, ge=0)
    shutdown_grace_s: float = Field(default=3.0, gt=0.0, le=60.0, allow_inf_nan=False)


class ReplayConfig(AHModel):
    """``replay`` block: pacing of a recorded run (see :func:`agentic_humanoids.ui.replay.replay_delays`).

    Example:
        >>> ReplayConfig().max_gap_s, ReplayConfig().min_speed
        (2.5, 0.05)
    """

    speed: float = Field(default=1.0, ge=0.0, allow_inf_nan=False)  # inf would reach the hello reply as Infinity
    min_speed: float = Field(default=0.05, gt=0.0, allow_inf_nan=False)  # smallest non-zero speed (1e-300 stalls a replay)
    min_gap_s: float = Field(default=0.3, ge=0.0)
    max_gap_s: float = Field(default=2.5, ge=0.0)
    speeds: list[float] = Field(default_factory=lambda: [0.5, 1.0, 2.0, 4.0, 0.0])
    frame_grab_timeout_ms: int = Field(default=8000, ge=0)

    @model_validator(mode="after")
    def _speeds_reach_min_speed(self) -> "ReplayConfig":
        from agentic_humanoids.ui.replay import valid_speed

        bad = [s for s in [self.speed, *self.speeds] if valid_speed(s, self.min_speed) is None]
        if bad:  # NaN in the menu would reach /api/run as bare NaN (invalid JSON); a negative is never accepted
            raise ValueError(f"replay speeds {bad} must be 0 or finite >= min_speed {self.min_speed}")
        return self


class LiveConfig(AHModel):
    """``live`` block (ticket M9): how often a live server looks for new events, state rows and camera frames.

    Example:
        >>> LiveConfig().poll_s, LiveConfig().camera_order[0]
        (0.02, 'world')
    """

    poll_s: float = Field(default=0.02, gt=0.0, allow_inf_nan=False)
    frame_poll_s: float = Field(default=0.02, gt=0.0, allow_inf_nan=False)
    max_frame_hz: float = Field(default=25.0, gt=0.0, allow_inf_nan=False)
    frame_recent: int = Field(default=64, ge=2)
    rescan_s: float = Field(default=0.2, ge=0.0, allow_inf_nan=False)
    wait_for_run_s: float = Field(default=1800.0, ge=0.0, allow_inf_nan=False)
    end_idle_s: float = Field(default=2.0, ge=0.0, allow_inf_nan=False)
    camera_order: list[str] = Field(default_factory=lambda: ["world", "closeup", "hand"])


class CanvasConfig(AHModel):
    """``canvas`` block: area and object footprints of the top-down 2D scene drawn by the page.

    Example:
        >>> CanvasConfig().x_range_m
        [-0.3, 1.2]
    """

    x_range_m: list[float] = Field(default_factory=lambda: [-0.3, 1.2], min_length=2, max_length=2)
    y_range_m: list[float] = Field(default_factory=lambda: [-0.9, 0.9], min_length=2, max_length=2)
    hand_offset_m: list[float] = Field(default_factory=lambda: [0.3, -0.2], min_length=2, max_length=2)
    footprint_m: dict[str, float] = Field(default_factory=lambda: {"default": 0.08})


class SceneViewConfig(AHModel):
    """``sim3d.scene_view`` block: the scene the 3D view rebuilds from the event stream (``static/scene_view.js``):
    perceived objects (box / cylinder of their extents), a table slab under each, and the target marker + arrow of
    every movement, with the measured palm and its error vector after a verify. Everything in ``robot_base``.

    Example:
        >>> c = SceneViewConfig(); c.table_size_m, c.palm_bodies["right"], c.colors["error"]
        ([0.6, 1.0, 0.03], 'right_wrist_yaw_link', '#dc2626')
    """

    enabled: bool = True
    table_size_m: list[float] = Field(default_factory=lambda: [0.6, 1.0, 0.03], min_length=3, max_length=3)  # depth x, width y, thickness
    table_front_from_object_m: float = Field(default=0.15, ge=0.0)   # near edge of the slab this far in front of the object
    default_extents_m: list[float] = Field(default_factory=lambda: [0.06, 0.06, 0.12], min_length=3, max_length=3)
    cylinder_words: list[str] = Field(default_factory=lambda: ["bottle", "cup", "can", "mug", "glass", "jar"])
    standing_pelvis_height_m: float = Field(default=0.793, gt=0.0)    # the standing G1 drawn when the run has no state rows
    pelvis_body: str = "pelvis"
    palm_bodies: dict[str, str] = Field(default_factory=lambda: {"left": "left_wrist_yaw_link", "right": "right_wrist_yaw_link"})
    palm_offset_m: list[float] = Field(default_factory=lambda: [0.16, 0.0, 0.0], min_length=3, max_length=3)  # wrist-yaw frame
    fallback_palm_rb: dict[str, list[float]] = Field(default_factory=lambda: {"left": [0.36, 0.15, 0.89], "right": [0.36, -0.15, 0.89]})
    camera_eye_m: list[float] = Field(default_factory=lambda: [0.9, -1.7, 1.55], min_length=3, max_length=3)  # no state rows:
    camera_target_m: list[float] = Field(default_factory=lambda: [0.3, 0.0, 0.85], min_length=3, max_length=3)  # closer view
    history_max: int = Field(default=40, ge=1)                        # movements kept in the view (older ones dropped)
    history_opacity: float = Field(default=0.4, ge=0.0, le=1.0)       # earlier targets are drawn this faded
    marker_radius_m: float = Field(default=0.025, gt=0.0)
    label_height_m: float = Field(default=0.05, gt=0.0)               # text height of the 3D labels
    colors: dict[str, str] = Field(default_factory=lambda: {
        "object": "#2563eb", "table": "#a8a29e", "reach": "#16a34a", "place": "#9333ea", "retract": "#0891b2",
        "walk": "#ea580c", "ik": "#ca8a04", "palm": "#111827", "error": "#dc2626", "failed": "#9ca3af"})


class MeasuredStateConfig(AHModel):
    """``sim3d.measured`` block: what a real run writes to ``<run>/state.jsonl`` so the 3D view shows the MEASURED robot
    (``real.measured_state``): joint angles + IMU from the run's read-only ``rt/lowstate`` stream, at ``hz``.

    Example:
        >>> c = MeasuredStateConfig(); c.enabled, c.hz, c.own_stream_kinds, c.hands
        (True, 10.0, ['home', 'stand'], True)
    """

    enabled: bool = True
    hz: float = Field(default=10.0, gt=0.0, le=50.0)   # rows per second (the stream itself runs at robot_io.stream_hz)
    #: run kinds of scripts/real/ui_run.py that open their OWN read-only lowstate stream for the view (the task loop
    #: shares its stream; init / bringup are left out: they restart the robot's processes)
    own_stream_kinds: list[str] = Field(default_factory=lambda: ["home", "stand"])
    stream_hz: float = Field(default=25.0, gt=0.0)    # robot-side reader rate of such an own stream
    hands: bool = True                                # finger angles from the task loop's own Inspire reads (no extra reads)


class Sim3DConfig(AHModel):
    """``sim3d`` block: the page's 3D simulation view (three.js; robot + scene from ``ui.sim3d``).

    ``hand_model``: ``inspire`` (the real robot's Inspire RH56DFTP hands, ``sim.inspire_mujoco``; falls back to Dex3 with
    a note in the view when ``scripts/setup/fetch_inspire_hand.sh`` has not been run), ``dex3`` (SONIC's stock G1, what
    the Isaac sim runs use) or ``auto`` (inspire on the real page, dex3 otherwise).

    Example:
        >>> c = Sim3DConfig(); c.enabled, c.poll_s, c.three_url.endswith("three.module.js"), c.scene_view.enabled
        (True, 0.2, True, True)
        >>> c.hand_model, c.resolved_hand_model(real=True), c.resolved_hand_model(real=False)
        ('auto', 'inspire', 'dex3')
    """

    enabled: bool = True
    three_url: str = "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js"
    addons_url: str = "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"
    poll_s: float = Field(default=0.2, gt=0)
    max_frames_per_fetch: int = Field(default=5000, ge=1)
    mesh_max_age_s: int = Field(default=86400, ge=0)
    follow_live: bool = True
    camera_eye_m: list[float] = Field(default_factory=lambda: [-1.3, -2.4, 1.8], min_length=3, max_length=3)
    camera_target_m: list[float] = Field(default_factory=lambda: [0.5, 0.0, 0.7], min_length=3, max_length=3)
    scene_view: SceneViewConfig = Field(default_factory=SceneViewConfig)
    hand_model: Literal["auto", "inspire", "dex3"] = "auto"
    mesh_cell_m: float = Field(default=0.0015, ge=0.0)        # vertex-clustering grid of the served meshes (0 = full meshes)
    mesh_simplify_min_faces: int = Field(default=4000, ge=0)  # only meshes with more faces than this are simplified
    measured: MeasuredStateConfig = Field(default_factory=MeasuredStateConfig)

    def resolved_hand_model(self, real: bool) -> str:
        """``inspire`` / ``dex3`` for this page (``auto``: inspire on the real page).

        Example: see the class docstring.
        """
        if self.hand_model == "auto":
            return "inspire" if real else "dex3"
        return self.hand_model


class HarnessConfig(AHModel):
    """``harness`` block: how the chat page starts a sort run (:mod:`agentic_humanoids.ui.launcher`).

    Example:
        >>> h = HarnessConfig(); h.gpus, h.agent, h.default_layout
        ([8, 9], 'claude_cli', 0)
    """

    gpus: list[int] = Field(default_factory=lambda: [8, 9], min_length=1)
    task: str = "t200_sort"
    layouts: list[int] = Field(default_factory=lambda: [0], min_length=1)
    default_layout: int = 0
    agent: str = "claude_cli"
    python: str = ".envs/sonic/bin/python"
    script: str = "scripts/ui/run_episode.py"
    run_job: str = "scripts/remote/clifford/run_job.sh"
    runs_subdir: str = "runs/ui/harness"
    isolate: str = "bwrap"
    run_timeout_s: float = Field(default=1800.0, ge=0.0, allow_inf_nan=False)
    extra_args: list[str] = Field(default_factory=list)
    max_instruction_chars: int = Field(default=500, ge=1)
    start_timeout_s: float = Field(default=60.0, gt=0.0, allow_inf_nan=False)
    stop_grace_s: float = Field(default=10.0, ge=0.0, allow_inf_nan=False)
    job_poll_s: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    example: str = "sort the cubes into the buckets by colour"

    @model_validator(mode="after")
    def _default_layout_offered(self) -> "HarnessConfig":
        if self.default_layout not in self.layouts:
            raise ValueError(f"harness.default_layout {self.default_layout} is not in harness.layouts {self.layouts}")
        return self


class RealAskConfig(AHModel):
    """``real.ask``: perception questions on the head camera (``real.ask``; primitives in
    ``library/perception.yaml``).

    Example:
        >>> a = RealAskConfig(); a.grounder, a.preload, a.sensor_cards
        ('owlv2', True, ['imu', 'joint_encoders'])
    """

    enabled: bool = True
    grounder: Literal["owlv2", "grounding_dino", "hsv"] = "owlv2"
    preload: bool = True
    hf_offline: bool = False
    device: str = "cuda"
    sensor_cards: list[str] = Field(default_factory=lambda: ["imu", "joint_encoders"])


class RealUIConfig(AHModel):
    """``real`` block: the live real-G1 page (``--real``; :mod:`agentic_humanoids.ui.real_launcher`).

    Example:
        >>> r = RealUIConfig(); r.script, r.execute, r.camera_fps, r.runs_subdir, r.ask.grounder, r.bringup.tmux_session
        ('scripts/real/ui_run.py', 'push', 5.0, 'runs/real', 'owlv2', 'ah_sonic')
    """

    python: str = ""
    script: str = "scripts/real/ui_run.py"
    runs_subdir: str = "runs/real"
    run_prefix: str = "ui_"
    execute: Literal["none", "push", "stream"] = "push"
    sim_gate: bool = False  # advisory sim check per run (header toggle); never blocks
    approval_default: bool = True
    extra_args: list[str] = Field(default_factory=list)
    camera_fps: float = Field(default=5.0, gt=0.0, le=30.0, allow_inf_nan=False)
    camera_jpeg_quality: int = Field(default=80, ge=1, le=100)
    camera_stale_s: float = Field(default=5.0, gt=0.0, allow_inf_nan=False)
    scene_camera_fps: float = Field(default=12.0, gt=0.0, le=30.0, allow_inf_nan=False)
    dashboard: Literal["auto", "on", "off"] = "auto"
    dry_run_frames: str = ""
    stop_grace_s: float = Field(default=10.0, ge=0.0, allow_inf_nan=False)
    max_instruction_chars: int = Field(default=500, ge=1)
    example: str = "touch the orange box"
    init_on_switch: bool = True
    ask: RealAskConfig = Field(default_factory=RealAskConfig)
    bringup: BringupConfig = Field(default_factory=BringupConfig)

    @model_validator(mode="after")
    def _cleanup_before_kill(self) -> "RealUIConfig":
        """A stopped run must finish its clean-up (``bringup.cancel_cleanup_s``) before Stop's SIGKILL (``stop_grace_s``).

        Example:
            >>> try:
            ...     RealUIConfig(stop_grace_s=4.0)
            ... except ValueError as e:
            ...     print("cancel_cleanup_s (5 s) must be below real.stop_grace_s (4 s)" in str(e))
            True
        """
        if self.stop_grace_s > 0 and self.bringup.cancel_cleanup_s >= self.stop_grace_s:
            raise ValueError(f"real.bringup.cancel_cleanup_s ({self.bringup.cancel_cleanup_s:g} s) must be below real.stop_grace_s "
                             f"({self.stop_grace_s:g} s): a stopped run is SIGKILLed after stop_grace_s")  # fmt: skip
        return self


class SkillKind(AHModel):
    """One kind of skill as the page names it (``label``) and what does the work (``how``).

    Example:
        >>> SkillKind(label="DC-SONIC motion", how="DreamControl generates, SONIC tracks").label
        'DC-SONIC motion'
    """

    label: str
    how: str = ""


class ToolLabel(AHModel):
    """A tool's kinds (in the order they run) and one line on what moves.

    Example:
        >>> ToolLabel(kinds=["dc_sonic", "ik"]).detail
        ''
    """

    kinds: list[str] = Field(min_length=1)
    detail: str = ""


class SkillsConfig(AHModel):
    """``skills`` block: the label of every tool call card (perception skill, DC-SONIC motion, IK motion, ...).

    Example:
        >>> s = SkillsConfig(kinds={"ik": SkillKind(label="IK motion")}, tools={"place": ToolLabel(kinds=["ik"])})
        >>> s.label_of("place"), s.label_of("fly")
        ('IK motion', None)
    """

    kinds: dict[str, SkillKind] = Field(default_factory=dict)
    tools: dict[str, ToolLabel] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _kinds_defined(self) -> "SkillsConfig":
        bad = sorted({k for t in self.tools.values() for k in t.kinds if k not in self.kinds})
        if bad:
            raise ValueError(f"skills.tools use kinds {bad} that skills.kinds does not define")
        return self

    def label_of(self, tool: str) -> str | None:
        """The tool's kinds as one label (``"DC-SONIC motion + IK motion"``), None for a tool without an entry.

        Example: see the class docstring.
        """
        t = self.tools.get(tool)
        return None if t is None else " + ".join(self.kinds[k].label for k in t.kinds)


class PlanConfig(AHModel):
    """``plan`` block: the Plan panel of a typed-task run (``ui.plan_view``, ``GET /api/run/<run>/plan``).

    Example:
        >>> PlanConfig().max_events, PlanConfig().refresh_ms
        (20000, 400)
    """

    max_events: int = Field(default=20000, ge=1)  # plan-relevant events kept per run (newest; graphs always)
    max_gate_rows: int = Field(default=5000, ge=1)  # gate_verdicts.jsonl rows kept (newest)
    cache_runs: int = Field(default=8, ge=1)  # run folders whose parsed files the server keeps (by size + mtime)
    refresh_ms: int = Field(default=400, ge=50)  # the page refetches the plan at most this often while events arrive


class UIConfig(AHModel):
    """The UI server's part of ``configs/ui.yaml``.

    Example:
        >>> UIConfig().replay.speed
        1.0
    """

    server: ServerConfig = Field(default_factory=ServerConfig)
    replay: ReplayConfig = Field(default_factory=ReplayConfig)
    live: LiveConfig = Field(default_factory=LiveConfig)
    canvas: CanvasConfig = Field(default_factory=CanvasConfig)
    harness: HarnessConfig = Field(default_factory=HarnessConfig)
    real: RealUIConfig = Field(default_factory=RealUIConfig)
    skills: SkillsConfig = Field(default_factory=SkillsConfig)
    sim3d: Sim3DConfig = Field(default_factory=Sim3DConfig)
    plan: PlanConfig = Field(default_factory=PlanConfig)


def load_ui_config(overrides: list[str] | None = None) -> UIConfig:
    """Validated ``server`` / ``replay`` / ``live`` / ``canvas`` / ``harness`` / ``skills`` / ``sim3d`` / ``plan`` blocks of ``configs/ui.yaml``
    (overrides like ``replay.speed=0``).

    Example:
        >>> load_ui_config(["server.port=8300"]).server.port
        8300
    """
    from agentic_humanoids.common.config import load_config_dict

    raw = load_config_dict("ui", overrides)
    return UIConfig(**{k: raw.get(k) or {} for k in ("server", "replay", "live", "canvas", "harness", "real", "skills", "sim3d", "plan")})
