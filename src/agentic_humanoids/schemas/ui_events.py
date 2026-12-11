"""UI event schema (ticket M7): what an episode writes to ``runs/ui/<run>/events.jsonl`` for the agent UI.

The stream shows the **agentic** part of a run: what the user asked, what the loop sent to the model each turn
(``agent_prompt``), what the agent said, which tool it called with
which arguments (and whether it is a retry), which skill API-2 ran, which perception backend / algorithm answered,
what the detectors decided, the pipeline stages of each skill call (``skill_stage``: perception, segmentation, 3D
localization, DreamControl generation, IK refinement, SONIC tracking, grasp, verification; numbers and optional pictures),
every sensor the agent's tools read (``sensor_call``: the camera image with the boxes / masks / points the perception
produced, drawn by the UI; non-image sensors as values), the typed-task loop's plan graph and the stages of every
attempt of each of its nodes (``plan_graph`` / ``plan_stage``, the UI's Plan panel) and how the task ended. Low-level robot state is *not* in this stream; it goes to
``state.jsonl`` (:class:`agentic_humanoids.common.events.StateSampler`).

Every event is one JSON line and carries the envelope ``{kind, run_id, seq, t_wall, t_sim, video_frame, call_id}``:

* ``seq``: 0, 1, 2, ... per run (gap-free; the UI orders and resumes by it);
* ``t_wall``: Unix time (s); ``t_sim``: simulator time (s) when a runtime is bound, else None;
* ``video_frame``: number of frames the current run video had captured when the event was emitted, i.e. the index of
  the next frame in the mp4 (None when nothing is recording). A UI shows frame ``video_frame - 1`` (or 0) for an
  event, so the chat and the video stay in step;
* ``call_id``: the agent tool call this event belongs to (None outside a tool call).

``UIEvent`` is a discriminated union on ``kind``; validate a line with :func:`parse_event`. The JSON golden is
``schemas/json/ui_events.json`` (``scripts/tools/export_json_schemas.py``).

Example:
    >>> ev = parse_event('{"kind": "agent_text", "run_id": "r1", "seq": 0, "t_wall": 1.0, "turn": 1, "text": "pick red"}')
    >>> type(ev).__name__, ev.t_sim, ev.thinking
    ('AgentText', None, None)
    >>> sorted(EVENT_KINDS)[:4]
    ['agent_prompt', 'agent_text', 'approval_request', 'approval_result']
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import Field, TypeAdapter, model_validator

from agentic_humanoids.schemas.base import AHModel

__all__ = ["UI_EVENTS_VERSION", "EventBase", "SessionState", "UserMessage", "AgentPrompt", "PromptMessage", "AgentText",
           "ToolCallStart",
           "ToolCallResult", "SkillStart", "SkillResult", "PerceptionResult", "PerceivedObject", "PerceptionTrace", "CompletionCheck", "GenerationStatus",
           "MotionProgress", "SkillStage", "StageImage", "STAGES", "SensorCall", "SensorMedia", "SensorOverlay", "OVERLAY_TYPES", "DetectorStatus", "VideoEvent", "ApprovalRequest", "ApprovalResult", "TaskComplete",
           "ErrorEvent", "PlanGraph", "PlanUse", "PlanStage", "PLAN_STAGE_STATUSES", "UIEvent", "EVENT_KINDS",
           "parse_event", "ui_event_adapter", "ui_events_json_schema"]  # fmt: skip

#: version of the event schema (bump on a breaking field change)
UI_EVENTS_VERSION = "1"


class EventBase(AHModel):
    """Envelope fields of every event (see module docstring).

    Example:
        >>> EventBase(run_id="r1", seq=3, t_wall=1.5).video_frame is None
        True
    """

    run_id: str
    seq: int = Field(ge=0)
    t_wall: float
    t_sim: float | None = None
    video_frame: int | None = Field(default=None, ge=0)
    call_id: str | None = None


class SessionState(EventBase):
    """Run lifecycle: ``running`` at the start, ``finished`` / ``failed`` / ``stopped`` at the end.

    Example:
        >>> SessionState(run_id="r", seq=0, t_wall=0.0, state="running").kind
        'session_state'
    """

    kind: Literal["session_state"] = "session_state"
    state: Literal["starting", "running", "paused", "stopped", "finished", "failed"]
    detail: str | None = None


class UserMessage(EventBase):
    """The instruction the user typed (first chat bubble).

    Example:
        >>> UserMessage(run_id="r", seq=1, t_wall=0.0, text="sort the cubes").text
        'sort the cubes'
    """

    kind: Literal["user_message"] = "user_message"
    text: str


class PromptMessage(AHModel):
    """One transcript message of an :class:`AgentPrompt` (``content`` cut to ``events.max_prompt_chars``).

    ``role``: ``system`` / ``user`` / ``assistant`` (the model's own earlier reply, echoed back) / ``tool`` (a tool
    result; ``name`` = the tool, ``tool_call_id`` = the call it answers). ``chars`` is the full length before the cut.

    Example:
        >>> m = PromptMessage(role="tool", content='{"ok": true}', name="place", tool_call_id="c3_0", chars=12)
        >>> m.truncated, m.tool_calls
        (False, None)
    """

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    chars: int = Field(default=0, ge=0)
    truncated: bool = False


class AgentPrompt(EventBase):
    """What the agent loop sends to the model in one turn, emitted just before the request (the UI shows "thinking"
    until the turn's ``agent_text`` / ``tool_call_start`` / ``error``).

    The loop resends the whole transcript every turn; ``messages`` holds only the messages added since the previous
    request (turn 1: the system prompt and the user message with the instruction and scene graph; later turns: the
    model's previous reply and the tool results), ``n_messages`` the length of the transcript actually sent.
    ``tools`` (name, description, argument schema) is filled when the tool list differs from the previous turn's
    (always on turn 1), else None; ``tool_names`` is always filled. ``chars`` = characters of the full request
    (all message contents + the tool specs as JSON). Provider-specific wrapping (e.g. ``claude_cli``'s reply-protocol
    text and JSON schema) is not included. ``model`` = the model name the loop requests (``request_model``).

    Example:
        >>> e = AgentPrompt(run_id="r", seq=2, t_wall=0.0, turn=1, n_messages=2, tool_names=["perceive"],
        ...                 messages=[{"role": "user", "content": "<instruction>sort</instruction>", "chars": 30}])
        >>> e.kind, e.messages[0].role, e.tools is None
        ('agent_prompt', 'user', True)
    """

    kind: Literal["agent_prompt"] = "agent_prompt"
    turn: int = Field(ge=0)
    messages: list[PromptMessage] = Field(default_factory=list)
    n_messages: int = Field(default=0, ge=0)
    tool_names: list[str] = Field(default_factory=list)
    tools: list[dict[str, Any]] | None = None
    chars: int = Field(default=0, ge=0)
    model: str | None = None
    provider: str | None = None


class AgentText(EventBase):
    """Text the model wrote in one turn (``thinking``: its reasoning summary when the provider returns one).

    Example:
        >>> AgentText(run_id="r", seq=2, t_wall=0.0, turn=1, text="I will pick the red cube first.").turn
        1
    """

    kind: Literal["agent_text"] = "agent_text"
    turn: int = Field(ge=0)
    text: str
    thinking: str | None = None


class ToolCallStart(EventBase):
    """The agent called a tool (``skill`` = tool name, ``args`` exactly as the model wrote them).

    ``tool_kind``: ``skill`` (a catalogue skill run through API-2), ``perception`` (``perceive``), ``state``
    (``get_state``), ``terminal`` (``done`` / ``report_infeasible``), ``unknown`` (not in the tool list).
    ``attempt``: 1 for the first call of this tool with these arguments, 2 for the first retry, ...
    ``retry_of``: ``call_id`` of the previous call with the same tool and arguments when that call failed (a retry),
    else None.
    ``catalogue_ref``: the registry entry that defines the tool (``skill:<id>`` / ``builtin:<name>``).
    ``model``: the model that wrote the reply with this call (e.g. ``claude-haiku-5-5``; for a replayed cassette the
    model it was recorded with), None when the provider is not a model (a mock or scripted policy) or did not say.

    Example:
        >>> e = ToolCallStart(run_id="r", seq=3, t_wall=0.0, call_id="c1_0", turn=1, skill="pick_side_table",
        ...                   args={"object_id": "cube_red"}, tool_kind="skill", attempt=1)
        >>> e.retry_of is None, e.catalogue_ref, e.model
        (True, None, None)
    """

    kind: Literal["tool_call_start"] = "tool_call_start"
    call_id: str
    turn: int = Field(ge=0)
    skill: str
    args: dict[str, Any] = Field(default_factory=dict)
    tool_kind: Literal["skill", "perception", "state", "terminal", "unknown"]
    attempt: int = Field(default=1, ge=1)
    retry_of: str | None = None
    catalogue_ref: str | None = None
    model: str | None = None


class ToolCallResult(EventBase):
    """What the tool returned to the model (``data``: the payload it saw; ``summary``: one line).

    ``status``: ``ok``; ``failed`` (the tool ran, or was validated, and failed); ``rejected`` (not executed: budget or
    calls-per-turn limit). ``why``: which path handled the call (``tool_kind``, ``catalogue_ref``, ``executor``, ...).

    Example:
        >>> ToolCallResult(run_id="r", seq=4, t_wall=0.0, call_id="c1_0", turn=1, skill="perceive", status="ok",
        ...                summary="scene perceived", duration_s=0.01).error_code is None
        True
    """

    kind: Literal["tool_call_result"] = "tool_call_result"
    call_id: str
    turn: int = Field(ge=0)
    skill: str
    status: Literal["ok", "failed", "rejected"]
    error_code: str | None = None
    summary: str = ""
    duration_s: float = Field(ge=0.0)
    data: dict[str, Any] = Field(default_factory=dict)
    why: dict[str, Any] = Field(default_factory=dict)


class SkillStart(EventBase):
    """API-2 ``execute_skill`` started (``request_id`` pairs it with its :class:`SkillResult`).

    Example:
        >>> SkillStart(run_id="r", seq=5, t_wall=0.0, request_id="call0_place", skill="place", object_id="basket").options
        {}
    """

    kind: Literal["skill_start"] = "skill_start"
    request_id: str
    skill: str
    object_id: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)
    target: dict[str, Any] | None = None


class SkillResult(EventBase):
    """API-2 ``execute_skill`` finished: ``status`` (``SUCCEEDED`` / ``TASK_FAILED`` / ``ABORTED`` / ``ERROR``),
    the typed error, the failure mode, scalar metrics, the grasp disclosure and ``why`` (executor path, motion source).

    Example:
        >>> SkillResult(run_id="r", seq=6, t_wall=0.0, request_id="call0_place", skill="place", status="SUCCEEDED",
        ...             duration_s=2.5).grasp_mode is None
        True
    """

    kind: Literal["skill_result"] = "skill_result"
    request_id: str
    skill: str
    status: str
    error_code: str | None = None
    message: str | None = None
    failure_mode: str | None = None
    duration_s: float = Field(ge=0.0)
    metrics: dict[str, Any] = Field(default_factory=dict)
    grasp_mode: str | None = None
    why: dict[str, Any] = Field(default_factory=dict)


class PerceivedObject(AHModel):
    """One object of a perception result (``xyz``: centroid in the scene graph's frame).

    Example:
        >>> PerceivedObject(id="cube_red", cls="cube", color="red", xyz=[0.4, 0.2, 0.8]).reachable is None
        True
    """

    id: str
    cls: str = Field(alias="class")
    color: str | None = None
    xyz: list[float]
    reachable: bool | None = None


class PerceptionResult(EventBase):
    """A perception call: which backend (``gt`` / ``oracle`` / ``learned`` / ...) and algorithm answered, for whom
    (``source``: ``perceive`` tool, ``loop_start``, ``skill_target``), how long it took and what it found.

    Example:
        >>> e = PerceptionResult(run_id="r", seq=7, t_wall=0.0, backend="gt", source="perceive", frame="robot_base",
        ...                      objects=[{"id": "cube_red", "class": "cube", "xyz": [0.4, 0.2, 0.8]}], n_objects=1)
        >>> e.objects[0].cls, e.n_objects
        ('cube', 1)
    """

    kind: Literal["perception_result"] = "perception_result"
    backend: str
    algorithm: str | None = None
    perceiver: str | None = None
    source: str
    frame: str | None = None
    duration_s: float | None = Field(default=None, ge=0.0)
    objects: list[PerceivedObject] = Field(default_factory=list)
    n_objects: int = Field(default=0, ge=0)
    image: str | None = None
    error_code: str | None = None


class PerceptionTrace(EventBase):
    """wave6: the files and numbers of one camera perception call (``source``: ``perceive`` / ``locate``), written by
    ``perception.trace.write_perception_trace`` under the run folder. Paths are relative to the run folder: ``files``
    (``frame`` RGB JPEG, ``depth`` JPEG, ``overlay`` all masks, ``trace`` the JSON record) and per object
    ``mask_image``. Per object (``objects``, dicts as in ``trace.json``): ``pixel_centroid_uv``,
    ``depth_at_centroid_m``, ``median_depth_m``, ``centroid_ray_point`` / ``estimate`` in ``camera`` / ``world`` /
    ``robot_base``, ``grasp`` (point, approach, yaw) and ``evaluation`` (simulator truth and error in mm,
    ``evaluation_only: true``: never shown to the agent). ``camera``: intrinsics ``K``, ``T_world_cam``,
    ``T_robot_base_cam``.

    Example:
        >>> e = PerceptionTrace(run_id="r", seq=3, t_wall=0.0, source="perceive", backend="hsv_ransac", call=0,
        ...                     files={"frame": "perception/perceive00/frame.jpg"}, objects=[{"object_id": "cube_red"}])
        >>> e.kind, e.files["frame"], e.n_objects
        ('perception_trace', 'perception/perceive00/frame.jpg', 0)
    """

    kind: Literal["perception_trace"] = "perception_trace"
    source: str
    backend: str
    algorithm: str | None = None
    call: int = Field(default=0, ge=0)
    frame_id: str | None = None
    files: dict[str, str] = Field(default_factory=dict)
    camera: dict[str, Any] = Field(default_factory=dict)
    robot_base_world: dict[str, Any] | None = None
    objects: list[dict[str, Any]] = Field(default_factory=list)
    n_objects: int = Field(default=0, ge=0)
    errors: list[str] = Field(default_factory=list)


class CompletionCheck(EventBase):
    """wave6: a camera completion check "is ``object_id`` inside ``container_id``?" (``perception.container_check``).
    ``trigger``: ``after_place`` (automatic, after a place that released the object), ``verify_placed`` (the agent's
    tool) or ``episode_end``. ``verdict``: ``inside`` / ``not_inside`` / ``unsure``; ``camera`` the camera used;
    ``files`` (``image`` = evidence overlay, ``frame`` = raw RGB, ``record`` = JSON; relative to the run folder);
    ``container`` / ``object`` the measured numbers (opening, rim, floor, point counts). ``evaluation`` (evaluation
    only, never shown to the agent): the simulator SortDetector's status of the object (``gt_status``,
    ``gt_container``), ``gt_inside`` and ``agree`` (None when the camera was unsure).

    Example:
        >>> e = CompletionCheck(run_id="r", seq=9, t_wall=0.0, object_id="cube_red", container_id="bucket_red",
        ...                     trigger="after_place", verdict="inside", camera="workspace_cam",
        ...                     evaluation={"gt_status": "correct", "gt_inside": True, "agree": True, "evaluation_only": True})
        >>> e.kind, e.verdict, e.evaluation["agree"]
        ('completion_check', 'inside', True)
    """

    kind: Literal["completion_check"] = "completion_check"
    object_id: str
    container_id: str
    trigger: str
    verdict: Literal["inside", "not_inside", "unsure"]
    reason: str | None = None
    method: str | None = None
    camera: str | None = None
    files: dict[str, str] = Field(default_factory=dict)
    container: dict[str, Any] | None = None
    object: dict[str, Any] | None = None
    evaluation: dict[str, Any] | None = None


class GenerationStatus(EventBase):
    """API-1 progress of a skill's motion request (``stage``: ``requested`` / ``done`` / ``failed``; the pick emits
    them, ``orchestrator.pick.motion_source``). wave6 fields (all optional): ``request_id`` (the API-2 request),
    ``mode`` asked (``live`` / ``cache_first`` / ``bank_only``), ``source`` that served (``live`` / ``cache`` /
    ``bank``), ``text`` = the text DreamControl sampled from (on ``requested``: the agent's prompt when one is sent),
    ``prompt_source`` (``request`` = the agent's text, ``skill`` = the catalogue / profile text), ``state``,
    ``error_code`` and ``fallback`` (True on the explicit bank re-request after a failed live request). The UI's
    generate stage and progress line show ``text`` / ``prompt_source`` when present.

    Example:
        >>> e = GenerationStatus(run_id="r", seq=8, t_wall=0.0, skill="pick_side_table", stage="done", elapsed_s=41.5,
        ...                      mode="live", source="live", text="a person reaches out and grabs the cup", prompt_source="request")
        >>> e.stage, e.source, e.fallback
        ('done', 'live', None)
    """

    kind: Literal["generation_status"] = "generation_status"
    skill: str
    stage: str
    elapsed_s: float = Field(ge=0.0)
    request_id: str | None = None
    mode: str | None = None
    source: str | None = None
    text: str | None = None
    prompt_source: str | None = None
    state: str | None = None
    error_code: str | None = None
    fallback: bool | None = None


class MotionProgress(EventBase):
    """Reference playback progress (``source``: bank / cache / generated / engineered / planner; reserved).

    Example:
        >>> MotionProgress(run_id="r", seq=9, t_wall=0.0, skill="place", source="engineered", frame=10, n_frames=80).phase
    """

    kind: Literal["motion_progress"] = "motion_progress"
    skill: str
    source: str
    frame: int = Field(ge=0)
    n_frames: int = Field(ge=0)
    phase: str | None = None


#: the pipeline stages a skill call can show (``SkillStage.stage``), in pipeline order
STAGES = ("perceive", "segment", "localize", "approach", "plan", "generate", "refine", "track", "grasp", "release",
          "verify", "execute")  # fmt: skip


class StageImage(AHModel):
    """One picture of a stage: a file in the run folder (``path``, relative to the run folder), or a frame of a run
    camera (``camera`` + ``video_frame``: the UI fetches ``/api/frame/<camera>/<video_frame>``). ``caption`` says what
    it shows; ``placeholder`` marks a slot that has no picture yet (the UI draws an empty box with the caption).

    Example:
        >>> StageImage(camera="hand", video_frame=310, caption="hand camera at the attach step").path is None
        True
    """

    path: str | None = None
    camera: str | None = None
    video_frame: int | None = Field(default=None, ge=0)
    caption: str = ""
    placeholder: bool = False


class SkillStage(EventBase):
    """One pipeline stage of a skill call (CaP-X-style per-step view): ``stage`` (see :data:`STAGES`), ``status``
    (``running`` when it starts, then ``ok`` / ``failed`` / ``skipped``), a one-line ``summary``, the measured
    ``numbers`` (scalars or short lists), optional ``series`` for a small plot (``{"x": [...], "<name>": [...]}``,
    <= ``events.stage_series_max`` points), ``images`` (optional; a missing picture is a ``placeholder``),
    ``frame_start`` / ``frame_end`` (run video frames the stage covers) and ``source`` (where the numbers come from:
    ``sim_privileged``, ``camera``, ``bank``, ``api1``, ``ik``, ``sonic``, ``detector``, ...). ``request_id`` ties it
    to the ``skill_start`` / ``skill_result`` of the same API-2 call (``call_id`` in the envelope to the tool call).

    Example:
        >>> ev = SkillStage(run_id="r", seq=7, t_wall=0.0, skill="pick_side_table", stage="generate", status="ok",
        ...                 numbers={"source": "bank", "bank_distance_m": 0.079})
        >>> ev.kind, ev.images, ev.title
        ('skill_stage', [], '')
    """

    kind: Literal["skill_stage"] = "skill_stage"
    request_id: str | None = None
    skill: str
    stage: Literal[STAGES]  # type: ignore[valid-type]  # one list: STAGES (app.js STAGE_ORDER is tested equal)
    status: Literal["running", "ok", "failed", "skipped"]
    title: str = ""
    summary: str = ""
    numbers: dict[str, Any] = Field(default_factory=dict)
    series: dict[str, list[float | None]] | None = None
    images: list[StageImage] = Field(default_factory=list)
    frame_start: int | None = Field(default=None, ge=0)
    frame_end: int | None = Field(default=None, ge=0)
    source: str | None = None
    duration_s: float | None = Field(default=None, ge=0.0)
    subtask: str | None = None  # subtask chain (orchestrator.subtasks): which subtask this stage event belongs to


#: overlay shapes a ``sensor_call`` image can carry (drawn by the UI over the image, never baked into the file)
OVERLAY_TYPES = ("box", "mask", "point", "text")


class SensorOverlay(AHModel):
    """One shape drawn over a sensor image, in that image's pixels (origin top-left, ``u`` right, ``v`` down):

    * ``box``: ``box = [u0, v0, u1, v1]``;
    * ``mask``: ``path`` = a PNG in the run folder, same size as the image, non-zero = the object;
    * ``point``: ``uv = [u, v]``;
    * ``text``: ``text`` at ``uv``.

    ``label`` names it (object id), ``color`` is a CSS colour (None: the UI picks one per label), ``xyz`` + ``frame``
    the 3D position the perception produced for it, ``score`` a detector score, ``source`` how it was obtained
    (e.g. ``mask bbox`` vs ``3D estimate projected``).

    Example:
        >>> SensorOverlay(type="box", box=[10, 20, 50, 60], label="cube_red", xyz=[0.31, -0.12, 0.91]).frame
        'robot_base'
        >>> try:
        ...     SensorOverlay(type="box", uv=[1, 2])
        ... except ValueError as e:
        ...     print("a box overlay needs box" in str(e))
        True
    """

    type: Literal[OVERLAY_TYPES]  # type: ignore[valid-type]
    label: str | None = None
    color: str | None = None
    box: list[float] | None = Field(default=None, min_length=4, max_length=4)
    uv: list[float] | None = Field(default=None, min_length=2, max_length=2)
    path: str | None = None
    text: str | None = None
    xyz: list[float] | None = Field(default=None, min_length=3, max_length=3)
    frame: str = "robot_base"
    score: float | None = None
    source: str | None = None

    @model_validator(mode="after")
    def _shape_has_its_geometry(self) -> "SensorOverlay":
        need = {"box": ("box", "box=[u0, v0, u1, v1]"), "mask": ("path", "path (a mask PNG)"), "point": ("uv", "uv=[u, v]"),
                "text": ("text", "text")}[self.type]  # fmt: skip
        if getattr(self, need[0]) is None or (self.type == "text" and self.uv is None):
            raise ValueError(f"a {self.type} overlay needs {need[1]}" + (" and uv" if self.type == "text" else ""))
        return self


class SensorMedia(AHModel):
    """One picture of a sensor call: a file in the run folder (``path``) or a run-camera frame (``camera`` +
    ``video_frame``), its pixel size, a caption and the overlays drawn on it.

    Example:
        >>> m = SensorMedia(path="sensors/s000/rgb.jpg", width=640, height=480, overlays=[{"type": "point", "uv": [320, 240]}])
        >>> m.kind, m.overlays[0].type
        ('image', 'point')
    """

    kind: Literal["image"] = "image"
    path: str | None = None
    camera: str | None = None
    video_frame: int | None = Field(default=None, ge=0)
    width: int | None = Field(default=None, ge=1)
    height: int | None = Field(default=None, ge=1)
    caption: str = ""
    overlays: list[SensorOverlay] = Field(default_factory=list)


class SensorCall(EventBase):
    """One read of a robot sensor by an agent tool (``perceive``, ``locate``, ``inspect``, ``verify_placed``, ...), shown
    inline in the tool's chat card. Generic over sensors: ``sensor`` names the device (``head_rgbd``, ``imu``,
    ``joint_states``, ``hand_tactile``, ``lidar``, or ``sim_scene_graph`` for the simulator's privileged state),
    ``sensor_kind`` its type (``camera``, ``depth``, ``lidar``, ``imu``, ``joint_states``, ``force_torque``,
    ``tactile``, ``scene_graph``, ...). Images go in ``media`` with their overlays (the UI draws them, so they can be
    toggled); any sensor's readings go in ``values`` (scalars, short lists, or one row per object).
    ``privileged`` marks data a real robot would not have.

    Example:
        >>> ev = SensorCall(run_id="r", seq=4, t_wall=0.0, tool="perceive", sensor="head_rgbd", sensor_kind="camera",
        ...                 backend="hsv_ransac", summary="3 objects", media=[{"path": "sensors/s000/rgb.jpg",
        ...                 "overlays": [{"type": "box", "box": [1, 2, 30, 40], "label": "cube_red"}]}])
        >>> ev.kind, ev.status, ev.media[0].overlays[0].label, ev.privileged
        ('sensor_call', 'ok', 'cube_red', False)
    """

    kind: Literal["sensor_call"] = "sensor_call"
    tool: str
    sensor: str
    sensor_kind: str
    backend: str | None = None
    privileged: bool = False
    request: dict[str, Any] = Field(default_factory=dict)
    status: Literal["ok", "failed"] = "ok"
    summary: str = ""
    media: list[SensorMedia] = Field(default_factory=list)
    values: dict[str, Any] = Field(default_factory=dict)
    duration_s: float | None = Field(default=None, ge=0.0)
    error_code: str | None = None


class DetectorStatus(EventBase):
    """A success detector's verdict for one skill (``passed``: None = undecided; ``value``: its scalar readings).

    Example:
        >>> DetectorStatus(run_id="r", seq=10, t_wall=0.0, name="pick", subject="cube_red", passed=True,
        ...                value={"max_lift_m": 0.12}).request_id is None
        True
    """

    kind: Literal["detector_status"] = "detector_status"
    name: str
    subject: str | None = None
    passed: bool | None = None
    value: dict[str, Any] = Field(default_factory=dict)
    thresholds: dict[str, Any] | None = None
    request_id: str | None = None
    # subtask-chain checks (name "check:<id>", orchestrator.subtasks): subtask, one-line verdict, sensors read, and
    # the simulator's ground-truth verdict (None on the real robot)
    subtask: str | None = None
    message: str = ""
    sensors: list[str] = Field(default_factory=list)
    gt_passed: bool | None = None


class VideoEvent(EventBase):
    """A run video started or stopped (``path``: its folder; ``mp4``: the encoded files at ``stop``).

    Example:
        >>> VideoEvent(run_id="r", seq=11, t_wall=0.0, action="start", path="runs/ui/r/video", fps=25.0).frames
    """

    kind: Literal["video"] = "video"
    action: Literal["start", "stop"]
    path: str | None = None
    source: str | None = None
    fps: float | None = None
    every_n_steps: int | None = None
    frames: int | None = None
    mp4: dict[str, Any] | None = None


class TaskComplete(EventBase):
    """End of the task (always the last event): ``status`` / ``stop_reason`` of the loop, the task verdict when the
    environment has one (``success``, ``per_object``), loop counters in ``metrics`` and the grasp disclosure.

    Example:
        >>> TaskComplete(run_id="r", seq=12, t_wall=0.0, status="done", success=True, per_object={"cube_red": "correct"}).kind
        'task_complete'
    """

    kind: Literal["task_complete"] = "task_complete"
    status: str
    stop_reason: str | None = None
    success: bool | None = None
    summary: str | None = None
    per_object: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    grasp_mode: str | None = None


class ApprovalRequest(EventBase):
    """Approval mode: the run is paused before an execution step until the user approves or rejects it in the page.

    ``approval_id`` names the request (the page answers ``POST /api/approval/<id>``); ``tool`` / ``args`` = the call
    about to run, ``summary`` one line, ``details`` what the user should see (plan text, target, DreamControl prompt,
    sim-gate result, ...).

    Example:
        >>> ApprovalRequest(run_id="r", seq=0, t_wall=0.0, approval_id="a1", tool="press_button_stand",
        ...                 args={"object_id": "box_1"}, summary="press box_1").kind
        'approval_request'
    """

    kind: Literal["approval_request"] = "approval_request"
    approval_id: str
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class ApprovalResult(EventBase):
    """The answer to an :class:`ApprovalRequest`: ``decision`` ``approved`` / ``rejected``, ``by`` ``user`` or
    ``approval off`` (the mode was switched off while it waited), the user's ``note``.

    Example:
        >>> ApprovalResult(run_id="r", seq=1, t_wall=0.0, approval_id="a1", decision="rejected", by="user", note="wrong box").decision
        'rejected'
    """

    kind: Literal["approval_result"] = "approval_result"
    approval_id: str
    decision: Literal["approved", "rejected"]
    by: str = "user"
    note: str | None = None
    wait_s: float | None = Field(default=None, ge=0.0)


class ErrorEvent(EventBase):
    """An error outside a tool result (provider failure, a reply without a tool call, an episode crash).

    Example:
        >>> ErrorEvent(run_id="r", seq=13, t_wall=0.0, code="AGENT_INVALID_OUTPUT", message="no tool call", recoverable=True).kind
        'error'
    """

    kind: Literal["error"] = "error"
    code: str
    message: str
    recoverable: bool


class PlanGraph(EventBase):
    """Task loop (``taskloop``): the subtask graph Claude declared (R1 GaP ``plan_graph`` tool) or a revision of it,
    for the UI's Plan panel. ``graph`` = ``TaskGraph.model_dump()`` (``task``, ``nodes`` with ``id`` / ``tool`` /
    ``inputs`` / ``gate`` / ``after`` / ``recovery``, ``version``, ``revisions``); ``version`` repeats
    ``graph["version"]``; ``reason`` why this revision was made (empty for version 1); ``accepted`` False when the static
    check refused it (``issues`` = the findings as text). Emit with :func:`agentic_humanoids.taskloop.trace.emit_plan`.

    Example:
        >>> e = PlanGraph(run_id="r", seq=0, t_wall=0.0, version=1, graph={"task": "pick the cup", "nodes": []})
        >>> e.kind, e.accepted, e.issues
        ('plan_graph', True, [])
    """

    kind: Literal["plan_graph"] = "plan_graph"
    graph: dict[str, Any]
    version: int = Field(default=1, ge=1)
    reason: str = ""
    accepted: bool = True
    issues: list[str] = Field(default_factory=list)


class PlanUse(AHModel):
    """What did the work in a plan stage (a "uses" chip in the Plan panel): ``k`` the component (``agent`` Claude,
    ``perc`` perception, ``dc`` DreamControl, ``sonic`` SONIC policy / planner, ``ours`` our code, ``user`` the
    person at the approval card, ``hand`` the Inspire hand, ``sim`` a simulator), ``t`` how exactly (one sentence).

    Example:
        >>> PlanUse(k="dc", t="NEW: DreamControl diffusion, 4 candidates").k
        'dc'
    """

    k: str = Field(pattern=r"^[a-z_]{1,16}$")
    t: str = ""


#: the statuses of a plan stage (``PlanStage.status``): the Plan panel's colours
PLAN_STAGE_STATUSES = ("running", "pending", "ok", "warn", "fail", "skip")


class PlanStage(EventBase):
    """Task loop: one stage of one attempt of one plan-graph node (``node_id``), for the UI's Plan panel. ``stage``
    names it (``locate``, ``explore``, ``feasibility``, ``generate``, ``ik``, ``export``, ``approval``, ``stream``,
    ``hand``, ``monitor``, ``verify``, ``ask``, ...; :data:`agentic_humanoids.ui.plan_view.PLAN_STAGES`; another name is
    shown as given); emit it ``running`` when it starts and again with its end status (``ok`` / ``warn`` / ``fail`` /
    ``skip``; ``pending`` = waiting on the user). ``numbers`` are the measured values (the panel shows them on click and
    words a few: ``norm_m`` + ``decision`` of a verify, ``source`` + ``candidates`` + ``gen_s`` of a generate, ...);
    ``uses`` what did the work; ``why`` / ``changed`` on the first stage of a retry: the failure that caused it and
    what this attempt changes (R12); ``approval_id`` ties an ``approval`` stage to its approval card. Emit with
    :func:`agentic_humanoids.taskloop.trace.emit_stage`.

    Example:
        >>> e = PlanStage(run_id="r", seq=3, t_wall=0.0, node_id="reach", attempt=2, stage="ik", status="ok",
        ...               numbers={"shift_m": 0.061}, uses=[{"k": "ours", "t": "PyRoki IK at the Inspire palm point"}],
        ...               why="C2_pregrasp ik_correct", changed="IK correction 6.1 cm")
        >>> e.kind, e.uses[0].k, e.approval_id
        ('plan_stage', 'ours', None)
    """

    kind: Literal["plan_stage"] = "plan_stage"
    node_id: str = Field(min_length=1, max_length=64)
    attempt: int = Field(default=1, ge=1)
    stage: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    status: Literal[PLAN_STAGE_STATUSES]  # type: ignore[valid-type]
    tool: str | None = None
    label: str = ""
    sub: str = ""
    uses: list[PlanUse] = Field(default_factory=list)
    numbers: dict[str, Any] = Field(default_factory=dict)
    why: str | None = None
    changed: str | None = None
    approval_id: str | None = None


UIEvent = Annotated[
    Union[SessionState, UserMessage, AgentPrompt, AgentText, ToolCallStart, ToolCallResult, SkillStart, SkillResult, PerceptionResult,
          PerceptionTrace, CompletionCheck, SkillStage, SensorCall, GenerationStatus, MotionProgress, DetectorStatus, VideoEvent, ApprovalRequest, ApprovalResult,
          TaskComplete, ErrorEvent, PlanGraph, PlanStage],
    Field(discriminator="kind"),
]  # fmt: skip

#: kind -> event class
EVENT_KINDS: dict[str, type[EventBase]] = {
    c.model_fields["kind"].default: c
    for c in (SessionState, UserMessage, AgentPrompt, AgentText, ToolCallStart, ToolCallResult, SkillStart, SkillResult, PerceptionResult,
              PerceptionTrace, CompletionCheck, SkillStage, SensorCall, GenerationStatus, MotionProgress, DetectorStatus, VideoEvent, ApprovalRequest, ApprovalResult,
              TaskComplete, ErrorEvent, PlanGraph, PlanStage)
}  # fmt: skip

_ADAPTER: TypeAdapter | None = None


def ui_event_adapter() -> TypeAdapter:
    """Cached ``TypeAdapter(UIEvent)``.

    Example:
        >>> ui_event_adapter().validate_python({"kind": "user_message", "run_id": "r", "seq": 0, "t_wall": 0.0, "text": "hi"}).text
        'hi'
    """
    global _ADAPTER
    if _ADAPTER is None:
        _ADAPTER = TypeAdapter(UIEvent)
    return _ADAPTER


def parse_event(line: str | bytes | dict) -> EventBase:
    """Validate one event (a JSON line or a dict); raises ``pydantic.ValidationError`` when it does not match.

    Example:
        >>> parse_event({"kind": "error", "run_id": "r", "seq": 1, "t_wall": 0.0, "code": "INTERNAL", "message": "x",
        ...              "recoverable": False}).code
        'INTERNAL'
    """
    a = ui_event_adapter()
    return a.validate_python(line) if isinstance(line, dict) else a.validate_json(line)


def ui_events_json_schema() -> dict:
    """JSON Schema of :data:`UIEvent` (the golden ``schemas/json/ui_events.json``).

    Example:
        >>> sorted(ui_events_json_schema()["discriminator"]["mapping"])[:2]
        ['agent_prompt', 'agent_text']
    """
    return ui_event_adapter().json_schema()
