"""Pick / place execution configuration (``configs/orchestrator_pick.yaml``) as a validated pydantic model.

Every number of :mod:`agentic_humanoids.orchestrator.pick` lives in that file (grasp style + offsets, the executed block
after the generated reach, the pick servo, the table approach, the place carry, scenes and the seeded task grids).

Example:
    >>> cfg = load_pick_config(["reference.lift_m=0.2"])
    >>> cfg.reference.lift_m, cfg.grasp.style, cfg.skills["pick_ground"], cfg.motion_source.mode
    (0.2, 'side_palm', 'ground', 'bank_only')
    >>> sorted(cfg.tasks), cfg.tasks["t061"].targets
    (['t061', 't062', 't062_stand26', 't082', 't083', 't200_sort', 't_sort_probe'], ['mug_red', 'box_blue', 'ball_green'])
"""

from __future__ import annotations

from typing import Any, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agentic_humanoids.common.config import ConfigModel, load_config

__all__ = ["PickConfig", "load_pick_config", "SourceCfg", "SourceSkillCfg", "GraspCfg", "ReferenceCfg", "PickServoCfg",
           "PickApproachCfg", "CorrectiveStepCfg", "PlaceCfg", "TaskCfg", "ScenesCfg", "SortCfg"]  # fmt: skip


class _Sub(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SourceSkillCfg(_Sub):
    """Per-skill overrides of the pick motion source (``motion_source.per_skill.<skill>``; None = the source's value).

    Example:
        >>> SourceSkillCfg(num_candidates=2).timeout_s is None
        True
    """

    num_candidates: int | None = Field(default=None, ge=1, le=32)
    timeout_s: float | None = Field(default=None, gt=0)


class SourceCfg(_Sub):
    """API-1 as the reference source (step 1 pick generation).

    ``mode``: ``bank_only`` (pre-generated pick bank, the default), ``cache_first`` or ``live`` (DreamControl generates
    the reach now; needs ``transport: http`` and a running API-1 service, or an in-process trajgen env). ``fallback``
    (wave6): ``none`` (default) = a failed live / cache_first request fails the pick; ``bank_only`` = ONE re-request
    from the pick bank when the error code is in ``fallback_on``. Every pick records which source served the clip
    (``provenance.extra.api1.source`` / ``.fallback``); there is no silent fallback.

    Example:
        >>> SourceCfg().mode, SourceCfg().variant, SourceCfg().fallback, SourceCfg().takes_prompt
        ('bank_only', 'stand', 'none', False)
        >>> SourceCfg(mode="live", transport="http").takes_prompt
        True
    """

    transport: Literal["library", "http"] = "library"
    mode: Literal["bank_only", "cache_first", "live"] = "bank_only"
    variant: str = "stand"
    url: str | None = None
    timeout_s: float = 900.0
    num_candidates: int = 4
    start_offset_iters: int = 2
    retreat_m: float = 0.05
    fallback: Literal["none", "bank_only"] = "none"
    fallback_on: list[str] = Field(default_factory=lambda: ["SERVICE_UNAVAILABLE", "TIMEOUT", "GENERATION_FAILED",
                                                            "NO_FEASIBLE_CANDIDATE", "INTERNAL"])
    per_skill: dict[str, SourceSkillCfg] = Field(default_factory=dict)

    def for_skill(self, skill_id: str) -> SourceCfg:
        """This source with ``per_skill[skill_id]``'s ``num_candidates`` / ``timeout_s`` applied (wave6: a live pick under
        load wants a small K and a long deadline; the bank ignores K).

        Example:
            >>> s = SourceCfg(per_skill={"pick_side_table": {"num_candidates": 2, "timeout_s": 1800}})
            >>> s.for_skill("pick_side_table").num_candidates, s.for_skill("pick_side_table").timeout_s, s.for_skill("pick_ground").num_candidates
            (2, 1800.0, 4)
        """
        o = self.per_skill.get(skill_id)
        if o is None:
            return self
        return self.model_copy(update={k: v for k, v in o.model_dump().items() if v is not None})

    @property
    def takes_prompt(self) -> bool:
        """True when the pick clip is generated (``live`` / ``cache_first``): only then can the agent's
        ``motion_prompt`` reach DreamControl (the bank holds clips sampled with the profile's own text).

        Example: see the class docstring.
        """
        return self.mode != "bank_only"


class GraspIkCfg(_Sub):
    """Waypoint IK (position + fingers + palm normal).

    Example:
        >>> GraspIkCfg().restarts
        24
    """

    w_finger: float = 0.6
    w_palm: float = 0.4
    iters: int = 200
    restarts: int = 24
    max_err_m: float = 0.01
    path_max_err_m: float = 0.03
    max_orient_err_rad: float = 0.6
    joint_margin_rad: float = 0.05
    w_posture: float = 0.03
    path_iters: int = 60
    stop_rel: float = 0.0


class GraspCfg(_Sub):
    """Grasp style and offsets (see the yaml header for the hand geometry behind ``side_back``).

    Example:
        >>> GraspCfg().back_offset_m, GraspCfg().pre_back_m
        (0.024, 0.12)
    """

    style: Literal["side_back", "side_back_down", "top_back", "side_palm"] = "side_back"
    mode: Literal["attach", "physics"] | None = None  # None = configs/sim/grasp.yaml grasp_mode (runtime-wide, fixed at launch)
    hand: Literal["auto", "right", "left"] = "auto"
    attach_rule: Literal["surface", "region"] = "surface"
    snap: bool = False
    palm_surface_m: float = 0.020
    pocket_x_m: float = 0.085
    align_to_faces: bool = False
    align_max_deg: float = 45.0
    align_fallback_fracs: list[float] = Field(default_factory=list)
    palm_height: Literal["support_clearance", "center"] = "support_clearance"
    support_clearance_m: float = 0.069
    max_height_frac: float = 0.9
    lateral_gap_m: float = -0.01
    lead_m: float = 0.02
    top_gap_m: float = -0.005
    lift_back_m: float = 0.0
    back_offset_m: float = 0.024
    side_split_y_m: float = 0.0
    pre_back_m: float = 0.12
    reach_x_m: float = 0.38
    max_short_m: float = 0.02
    stroke_up_m: float = 0.0
    pre_out_m: float = 0.025
    pre_up_m: float = 0.08
    api1_target: Literal["hi", "grasp"] = "grasp"
    after_dwell: Literal["ik_lift", "clip_retract"] = "ik_lift"
    window_open: Literal["inherit", "stroke_start", "contact"] = "inherit"
    finger_len_m: float = 0.176
    transit_margin_m: float = 0.03
    transit_pitch_deg: float = 50.0
    transit_pitches_deg: list[float] = Field(default_factory=lambda: [-40.0, -60.0, 50.0, 25.0, 0.0])
    ik: GraspIkCfg = GraspIkCfg()
    profiles: dict[str, dict[str, Any]] = Field(default_factory=dict)
    style_params: dict[str, dict[str, Any]] = Field(default_factory=dict)

    def for_profile(self, profile: str | None) -> GraspCfg:
        """This config with ``profiles[profile]`` merged over it, then ``style_params[<resulting style>]`` (numbers that
        belong to one grasp style, e.g. the lateral gap of ``side_palm``; a profile value wins over a style value).

        Example:
            >>> GraspCfg(profiles={"ground": {"style": "side_back_down", "pre_back_m": 0.0}}).for_profile("ground").style
            'side_back_down'
            >>> GraspCfg(style="side_palm", style_params={"side_palm": {"lead_m": 0.0}}).for_profile("table").lead_m
            0.0
        """
        ov = dict(self.profiles.get(profile or "", {}))
        st = ov.get("style", self.style)
        ov = {k: v for k, v in self.style_params.get(st, {}).items() if k not in ov} | ov
        if "ik" in ov:
            ov["ik"] = self.ik.model_copy(update=dict(ov["ik"]))
        return self.model_copy(update=ov | {"profiles": {}, "style_params": {}}) if ov else self


class ReferenceCfg(_Sub):
    """Executed block after the generated reach (settle, descent, stroke, dwell, lift, hold).

    Example:
        >>> ReferenceCfg().lift_m, ReferenceCfg().window_open
        (0.15, 'contact')
    """

    min_ramp_frames: int = 20
    transit_speed_mps: float = 0.25
    transit_rot_frac: float = 0.4
    transit_level_first: bool = False
    transit_level_rot_frac: float = 0.6
    transit_level_hold_s: float = 0.4
    transit_max_err_m: float = 0.025
    transit_blend_s: float = 0.4
    retract_blend_s: float = 0.5
    keepout_margin_x_m: float = 0.02
    cut_margin_x_m: float = 0.08
    keepout_margin_z_m: float = 0.03
    settle_s: float = 1.2
    descend_speed_mps: float = 0.10
    stroke_speed_mps: float = 0.08
    dwell_s: float = 0.5
    lift_m: float = 0.15
    lift_speed_mps: float = 0.08
    end_hold_s: float = 2.5
    window_open: Literal["stroke_start", "contact"] = "contact"
    skip_precheck_block: bool = False


class PickServoCfg(_Sub):
    """Pick servo: ``mode: settle`` re-solves the block from the measured pelvis + arm during the settle hold only (the
    earlier behaviour); ``mode: grasp`` is the closed-loop grasp (:mod:`.grasp_servo`: also through the descent, stroke
    and dwell until the object is attached, dwell extended while the palm is off the grasp point).

    Example:
        >>> PickServoCfg().max_updates, PickServoCfg().mode
        (3, 'settle')
    """

    enabled: bool = True
    mode: Literal["settle", "grasp"] = "settle"
    measure: Literal["fk", "sim"] = "fk"
    track_period_s: float = 0.4
    track_gain: float = 0.7
    lag_s: float = 0.10
    max_track_updates: int = 12
    track_swap_lead_s: float = 0.1
    grasp_tol_m: float = 0.015
    max_extra_dwell_s: float = 1.5
    extend_s: float = 0.5
    corr_speed_mps: float = 0.06
    ik_stride: int = 2
    ik_stop_rel: float = 1e-6
    rot_measured: bool = True
    wait_s: float = 0.4
    period_s: float = 0.3
    max_updates: int = 3
    gain: float = 1.0
    max_offset_m: float = 0.12
    min_update_m: float = 0.004
    max_ik_err_m: float = 0.03
    max_joint_jump_rad: float = 0.25
    swap_lead_s: float = 0.3


class CorrectiveStepCfg(_Sub):
    """Bounded corrective steps of ``approach.mode: corrective`` (:mod:`.stance`).

    Example:
        >>> CorrectiveStepCfg().max_step_m, CorrectiveStepCfg().backward
        (0.25, True)
    """

    max_step_m: float = 0.25
    min_step_m: float = 0.04
    min_turn_deg: float = Field(default=5.0, ge=0.0)  # a request turning at least this much is a step even with dx = dy = 0
    min_frac: float = 0.0
    max_match_cost_m: float = 0.10
    backward: bool = True
    hold_s: float = 0.8
    end_hold_s: float = 0.4
    probe_steps_m: list[float] = Field(default=[0.05, 0.10, 0.15, 0.20, 0.25])  # step_directions: sizes probed per direction
    probe_turns_deg: list[float] = Field(default=[10.0, 20.0, 30.0])
    probe_min_progress: float = Field(default=0.5, ge=0.0)  # a probe counts when the prefix moves >= this fraction of it


class PickApproachCfg(_Sub):
    """Walk-bank approach to the table pick stance: ``mode: walk_loop`` = forward walks until the object is in
    ``reach_box`` (the earlier behaviour); ``mode: corrective`` = first walk, then bounded corrective steps (forward or
    backward) until the object is in ``band_x`` x ``band_y_abs`` (:mod:`.stance`).

    Example:
        >>> PickApproachCfg().standoff_x_m, PickApproachCfg().mode
        (0.3, 'walk_loop')
    """

    enabled: bool = True
    mode: Literal["walk_loop", "corrective"] = "walk_loop"
    standoff_x_m: float = 0.30
    reach_box_x: tuple[float, float] = (0.28, 0.38)
    reach_box_y: tuple[float, float] = (-0.40, 0.40)
    max_iterations: int = 4
    min_walk_m: float = 0.08
    max_match_cost_m: float = 0.45
    settle_s: float = 0.8
    standoff_y_abs_m: float = 0.20
    band_x: tuple[float, float] = (0.27, 0.40)
    band_y_abs: tuple[float, float] = (0.10, 0.30)
    style_lateral: dict[str, dict[str, Any]] = Field(default_factory=dict)
    max_yaw_err_rad: float = 0.25
    face_heading: Literal["table", "current"] = "table"
    long_walk_min_m: float = 0.35
    first_walk_gain: float = 1.0
    corrective: CorrectiveStepCfg = CorrectiveStepCfg()
    walk_select: Literal["reference", "calibrated"] = "reference"
    walk_calibration: str | None = "runs/orchestrator/pick/walk_sonic_calibration.json"
    calib_min_n: int = 3
    calib_max_spread_m: float = 0.08
    calib_target_x_m: float = 0.33
    calib_pad_m: float = 0.01
    calib_min_gain_m: float = 0.03
    calib_w_lateral: float = 0.5
    calib_exclude: list[str] = []


class PlaceCfg(_Sub):
    """Engineering place (IK carry over a container + release); ``fallback: closest_reachable`` = when no ordered release
    point has an exact hand pose, release at the reachable point over the opening nearest its centre (:mod:`.place_search`).

    Example:
        >>> PlaceCfg().post_release_hold_s
        3.0
    """

    release_height_m: float = 0.55
    release_heights_m: list[float] = Field(default_factory=lambda: [0.55, 0.45, 0.35])
    opening_margin_m: float = 0.03
    move_s: float = 2.5
    pre_release_hold_s: float = 0.6
    post_release_hold_s: float = 3.0
    w_finger: float = 0.15
    w_palm: float = 0.10
    fallback: Literal["none", "closest_reachable"] = "none"
    search_grid: int = 3
    search_heights_m: list[float] = Field(default_factory=lambda: [0.55, 0.45, 0.35, 0.25])
    search_max_err_m: float = 0.05
    search_stop_rel: float = 1e-6
    min_clear_m: float = 0.05
    mode: Literal["open_loop", "closed_loop"] = "open_loop"
    release_clearances_m: list[float] = Field(default_factory=list)
    path_table_margin_m: float | None = None  # reject a release whose planned carry sweeps the held object into the table top
    path_container_margin_m: float | None = None  # ... or sweeps it into a container's walls (below rim + this over the walls)
    retreat_margin_m: float | None = None  # ... and retry it as a two-stage carry (retreat behind the table edge by this, then place)
    release_gate_max_err_m: float = 0.03
    release_gate_margin_m: float = 0.0
    max_release_corrections: int = 0
    release_outside_opening: bool = True  # False: never let go while the held object is not over the opening (keep it, fail)
    correction_move_s: float = 1.0
    correction_gain: float = 1.0
    # release correction (place_correct.py); model defaults = the earlier behaviour, the YAML sets the measured fix
    ik_joint_limits_deg: dict[str, list[float]] = Field(default_factory=dict)  # place IK box {arm joint suffix: [lo, hi] deg}
    correction_mode: Literal["resolve", "local"] = "resolve"  # resolve = re-solve the IK for plan - gain x tracking error
    correction_frozen_joints: list[str] = Field(default_factory=list)  # local: arm joints never moved by a correction
    correction_damping_m: float = 0.02
    correction_max_step_rad: float = 0.6
    correction_iters: int = 30
    correction_lower_z: bool = True  # False: a correction never commands the object below the planned release height
    release_keep_inside: bool = False  # True: never correct an over-the-opening object out of it (revert, see place_exec)
    settle_poll_s: float = 0.5
    settle_extra_s: float = 1.0
    settle_fallback_timeout_s: float = 5.0
    basket_window_fallback_s: float = 2.0
    basket_window_margin_s: float = 0.1
    fallback_container_half_m: float = 0.10
    fallback_container_floor_z_m: float = 0.0

    @field_validator("ik_joint_limits_deg")
    @classmethod
    def _known_joints_lo_le_hi(cls, v: dict[str, list[float]]) -> dict[str, list[float]]:
        """Arm joint suffixes only (``place_correct``), each ``[lo, hi]`` with ``lo <= hi`` (checked at load, not at place time)."""
        from agentic_humanoids.orchestrator.pick.place_correct import _suffix_index

        for name, b in v.items():
            _suffix_index(name)
            if len(b) != 2 or float(b[0]) > float(b[1]):
                raise ValueError(f"ik_joint_limits_deg.{name} must be [lo, hi] with lo <= hi, got {b}")
        return v

    @field_validator("correction_frozen_joints")
    @classmethod
    def _known_frozen_joints(cls, v: list[str]) -> list[str]:
        """Arm joint suffixes only (``place_correct``)."""
        from agentic_humanoids.orchestrator.pick.place_correct import _suffix_index

        for name in v:
            _suffix_index(str(name))
        return v


class ExecCfg(_Sub):
    """Holds around the planned segments. ``settle_pose``: what the holds track before any motion has executed
    (:mod:`.posture`): ``bank_frame0`` = frame 0 of a pick-bank clip (the pick posture; ``configs/orchestrator_pick.yaml``)
    | ``standing`` = all-zero joints (the model default, the behaviour before the wave4 posture fix, so a config without
    the key is unchanged). ``fake_settle_lean_m``: the CPU fake's (:class:`~.fakes.KinematicPickRuntime`) one-off forward
    pelvis move when it first holds pick-bank frame 0 (SONIC's measured move onto the bank legs; model default 0 = none,
    ``configs/orchestrator_pick.yaml`` sets the Isaac measurement). The Isaac runtime ignores it.

    Example:
        >>> ExecCfg().generation_hold_s, ExecCfg().settle_pose, ExecCfg().fake_settle_lean_m
        (1.0, 'standing', 0.0)
    """

    settle_pose: Literal["bank_frame0", "standing"] = "standing"
    fake_settle_lean_m: float = 0.0
    object_settle_s: float = 0.6
    generation_hold_s: float = 1.0
    max_segment_s: float = 40.0
    hold_after_s: float = 0.0


class ClearanceCfg(_Sub):
    """Kinematic plan pre-check.

    Example:
        >>> ClearanceCfg().gate
        False
    """

    gate: bool = False
    table_tol_m: float = 0.01
    decimate: int = 25
    max_replans: int = 0
    replan_raise_m: float = 0.01


class ScenesCfg(_Sub):
    """Scene pieces for the pick tasks (table, objects, platform, basket).

    Example:
        >>> ScenesCfg.model_validate({"table": {}, "objects": {}}).strip_x
        (0.045, 0.075)
    """

    table: dict[str, Any] = Field(default_factory=dict)
    strip_x: tuple[float, float] = (0.045, 0.075)
    min_gap_m: float = 0.05
    target_clear_m: float = 0.23
    yaw_range_rad: tuple[float, float] = (-0.6, 0.6)
    objects: dict[str, dict[str, Any]] = Field(default_factory=dict)
    platform: dict[str, Any] = Field(default_factory=lambda: {"size": [0.2, 0.2, 0.26], "color_name": "gray"})
    basket: dict[str, Any] = Field(default_factory=dict)
    basket_stand_m: float = 0.0


class TaskCfg(_Sub):
    """One seeded task grid (scripts/orchestrator/pick_run.py). A ``sort`` task takes its spawn from the ``sort:`` block
    (:func:`~.scenes.sort_spawn_xy_yaw`: ``sort.stance_xy_yaw`` moved back by ``sort.standoff_back_m``), so it may not set
    ``spawn_xy_yaw`` (one number for the standoff).

    Example:
        >>> TaskCfg(scene="table").seeds
        [0]
        >>> try:
        ...     TaskCfg(scene="sort", spawn_xy_yaw=(0.28, 0.0, 0.0))
        ... except ValueError as e:
        ...     "sort.standoff_back_m" in str(e)
        True
    """

    scene: Literal["table", "ground", "ball_basket", "sort"]
    objects: list[str] = Field(default_factory=list)
    targets: list[str] = Field(default_factory=list)
    target: str | None = None
    ball: str | None = None
    positions: list[list[float]] = Field(default_factory=list)
    floor_cells: list[list[float]] = Field(default_factory=list)
    layouts: list[int] = Field(default_factory=lambda: [0])
    seeds: list[int] = Field(default_factory=lambda: [0])
    y_range: tuple[float, float] = (-0.30, 0.30)
    ball_y_range: tuple[float, float] | None = None
    target_y_abs: tuple[float, float] = (0.06, 0.20)
    spawn_xy_yaw: tuple[float, float, float] = (0.0, 0.0, 0.0)
    case_id: str | None = None
    plan_only_case: str | None = None
    instruction: str | None = None
    perception_backend: str | None = None
    platform_height_m: float | None = None
    pick_hand: Literal["auto", "container"] = "auto"
    cross_body_max_m: float = 0.05

    @model_validator(mode="after")
    def _sort_spawn_from_sort_block(self) -> TaskCfg:
        if self.scene == "sort" and "spawn_xy_yaw" in self.model_fields_set:
            raise ValueError("a sort task spawns at sort.stance_xy_yaw moved back by sort.standoff_back_m "
                             "(scenes.sort_spawn_xy_yaw); do not set tasks.<task>.spawn_xy_yaw")
        return self


class SortAgentCfg(_Sub):
    """The agent-driven sort (plan M6, ``sort.agent``; :func:`~.sort.run_agent_sort`): the instruction, the
    ``configs/agent/loop.yaml`` overrides of the Isaac sort profile (``loop_set``, ``a.b=v``) and tool-description
    notes merged into ``tools.notes`` (disclosures the model must see).

    Example:
        >>> SortAgentCfg().instruction
        'Sort the cubes into the buckets by colour.'
    """

    instruction: str = "Sort the cubes into the buckets by colour."
    loop_set: list[str] = Field(default_factory=list)
    notes: dict[str, str] = Field(default_factory=dict)
    motion_prompt: Literal["auto"] | bool = "auto"  # wave6: the pick tool's motion_prompt argument; auto = offered when
    #                                                 motion_source generates live (SourceCfg.takes_prompt); true / false


class SortPerceptionCfg(_Sub):
    """Camera perception of the sort (P1, ``sort.perception``; ``sort_run.py --perception <backend>``): the perception
    config overrides of the live camera (``set``, e.g. the head-camera preset) and the classes that are static fixtures
    taken from the scene layout because the camera cannot see them from the sort stance (``fixture_classes``: the buckets
    stand beside and behind the robot). ``target_yaw``: pass the perceived box yaw to the pick (else the pick plans with
    the simulator's yaw). wave6: ``backend`` = the agent sort's camera backend in Isaac when ``--perception`` is not
    given; ``hide_sim_container_verdict`` = the model sees the camera's completion check of a place instead of the
    simulator container detector's verdict; ``workspace_camera.enabled=true`` in ``set`` adds the fixed camera of
    ``verify_placed``.

    Example:
        >>> SortPerceptionCfg().fixture_classes, SortPerceptionCfg().target_yaw, SortPerceptionCfg().backend
        (['basket'], True, 'hsv_ransac')
    """

    backend: str = "hsv_ransac"
    hide_sim_container_verdict: bool = True
    set: list[str] = Field(default_factory=lambda: ["camera_preset=g1_head_d435", "tabletop.reach_from=frame",
                                                         "tabletop.size_gate=true", "workspace_camera.enabled=true"])
    fixture_classes: list[str] = Field(default_factory=lambda: ["basket"])
    target_yaw: bool = True


class SortCfg(_Sub):
    """The 3-cube colour sort scene (plan M5, ``sort:``; :func:`~.scenes.sort_scene`). Bucket sites come from
    ``configs/sim/scenes/sort_bins.yaml`` ``layouts.candidates`` (robot_base of the sort stance ``stance_xy_yaw``; the
    buckets and the table stay there). The robot spawns ``standoff_back_m`` behind that stance along its heading
    (:func:`~.scenes.sort_spawn_xy_yaw`; model default 0 = the spawn at the stance, the behaviour before the wave4
    posture fix).

    Example:
        >>> SortCfg().stand_m, SortCfg().colors, SortCfg().standoff_back_m
        (0.5, ['red', 'green', 'blue'], 0.0)
    """

    stance_xy_yaw: tuple[float, float, float] = (0.28, 0.0, 0.0)
    standoff_back_m: float = 0.0
    stand_m: float = 0.5
    colors: list[str] = Field(default_factory=lambda: ["red", "green", "blue"])
    rotate_colors: bool = True
    cube_size: tuple[float, float, float] = (0.06, 0.06, 0.10)
    single_y_abs: tuple[float, float] = (0.08, 0.14)
    inner_y_abs: tuple[float, float] = (0.035, 0.06)
    outer_y_abs: tuple[float, float] = (0.195, 0.205)
    min_gap_m: float = 0.05
    stand_color_name: str = "gray"
    final_hold_s: float = 1.5
    agent: SortAgentCfg = Field(default_factory=SortAgentCfg)
    perception: SortPerceptionCfg = Field(default_factory=SortPerceptionCfg)


class ExperimentCfg(_Sub):
    """Spawn perturbation per seed (seed 0 nominal) and the runs directory.

    Example:
        >>> ExperimentCfg().rng_offset
        1000
    """

    perturb_xy_m: float = 0.05
    perturb_yaw_rad: float = 0.10
    rng_offset: int = 1000
    runs_dir: str = "runs/orchestrator/pick"


class PickConfig(ConfigModel):
    """Whole ``configs/orchestrator_pick.yaml``.

    Example:
        >>> load_pick_config().approach.reach_box_x
        (0.28, 0.38)
    """

    skills: dict[str, str]
    motion_source: SourceCfg = SourceCfg()
    grasp: GraspCfg = GraspCfg()
    reference: ReferenceCfg = ReferenceCfg()
    servo: PickServoCfg = PickServoCfg()
    approach: PickApproachCfg = PickApproachCfg()
    place: PlaceCfg = PlaceCfg()
    execution: ExecCfg = ExecCfg()
    clearance: ClearanceCfg = ClearanceCfg()
    scenes: ScenesCfg
    tasks: dict[str, TaskCfg] = Field(default_factory=dict)
    sort: SortCfg = SortCfg()
    experiment: ExperimentCfg = ExperimentCfg()


PRE_PLACE_FIX: list[str] = ["grasp.style=side_back", "grasp.attach_rule=surface", "grasp.snap=false", "place.mode=open_loop",
                            "clearance.gate=false", "tasks.t_sort_probe.pick_hand=auto"]
"""Overrides that restore the behaviour before the place fix (back-of-hand grasp, 4 cm surface weld without snap,
open-loop 083 place, report-only clearance, picking hand by the object's side): ``load_pick_config(PRE_PLACE_FIX)``,
or ``pick_run.py --set`` with these values."""


def load_pick_config(overrides: Sequence[str] | None = None) -> PickConfig:
    """Load ``configs/orchestrator_pick.yaml`` with dotted ``a.b=value`` overrides.

    Example:
        >>> load_pick_config(["servo.enabled=false"]).servo.enabled
        False
    """
    return load_config("orchestrator_pick", overrides, model=PickConfig)  # type: ignore[return-value]
