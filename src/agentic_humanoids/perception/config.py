"""Perception configuration (``configs/perception.yaml``), validated with pydantic.

Every tunable number of the module lives in the YAML; this file only declares types and defaults.

Example:
    >>> cfg = load_perception_config()
    >>> cfg.backend, cfg.camera.width, cfg.camera.fx
    ('oracle', 640, 615.0)
    >>> load_perception_config(["backend=gt"]).backend
    'gt'
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_humanoids.common.config import ConfigModel, load_config

#: ``hsv_ransac`` is opt-in (``backends.base.OPTIONAL_BACKENDS``): selectable here, not in ``available_backends()``.
BackendName = Literal["gt", "oracle", "learned", "hybrid", "hsv_ransac"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CameraConfig(_Strict):
    """Pinhole camera + mount on a robot link (shared by the RTX camera and the MuJoCo twin).

    Example:
        >>> CameraConfig().pitch_deg
        5.0
    """

    name: str = "torso_cam"
    parent_link: str = "torso_link"
    width: int = 640
    height: int = 480
    fx: float = 615.0
    fy: float = 615.0
    cx: float = 320.0
    cy: float = 240.0
    mount_pos: list[float] = Field(default_factory=lambda: [0.08, 0.0, 0.42], min_length=3, max_length=3)
    pitch_deg: float = Field(5.0, ge=-30.0, le=60.0)
    clip_near_m: float = 0.05
    clip_far_m: float = 20.0


class CaseCell(_Strict):
    """One special capture case (069 visibility cases, 154 multi-object scene), robot_base placement at capture time.

    ``image_u`` (optional) overrides ``lateral_m``: the button is moved along the wall so that its face centre projects
    to this image column (0 = left border -> half the cap out of view). ``props`` places perception props
    (``configs/perception.yaml: objects`` with a ``shape``) at robot_base ``[x, y, z]`` face centres facing the robot.
    ``occluder`` puts that prop between the camera and the button, ``occluder_gap_m`` in front of the button face,
    shifted sideways so that its edge passes through the camera ray of the button centre (about half the cap hidden).

    Example:
        >>> CaseCell(name="out_of_view", lateral_m=1.5).height_m
        1.1
    """

    name: str
    standoff_m: float = 1.25
    lateral_m: float = 0.0
    height_m: float = 1.1
    yaw_deg: float = 0.0
    image_u: float | None = None
    props: dict[str, list[float]] = Field(default_factory=dict)
    occluder: str | None = None
    occluder_gap_m: float = 0.25


class CalibCaptureConfig(_Strict):
    """068 calibration sets (frames ``sNNN`` standing, ``yNNN`` after a waist yaw): ``n`` seeded button scenes each,
    placed in the **camera-view frame** (pelvis xy, z = 0, heading = the torso camera's horizontal optical axis), so the
    button stays in view when the waist is turned. The pelvis-estimator landmark (``pelvis_estimator.marker``) is placed
    on the wall in every frame of these sets.

    Example:
        >>> CalibCaptureConfig().waist_yaw_deg, CalibCaptureConfig().n
        (30.0, 10)
    """

    n: int = Field(10, ge=0)
    seed: int = 1
    waist_yaw_deg: float = 30.0
    settle_steps: int = 150
    waist_yaw_iters: int = Field(4, ge=1)
    waist_yaw_tol_deg: float = Field(1.0, gt=0.0)
    max_waist_yaw_cmd_deg: float = Field(60.0, gt=0.0)
    standoff_m: list[float] = Field(default_factory=lambda: [1.0, 1.5], min_length=2, max_length=2)
    lateral_m: list[float] = Field(default_factory=lambda: [-0.25, 0.25], min_length=2, max_length=2)
    height_m: list[float] = Field(default_factory=lambda: [0.9, 1.3], min_length=2, max_length=2)
    wall_yaw_deg: list[float] = Field(default_factory=lambda: [-15.0, 15.0], min_length=2, max_length=2)


class PressStanceCaptureConfig(_Strict):
    """C3p press-stance set (frames ``qNNN``): the orchestrator's stand-in-place press geometry (button at robot_base
    ``x, y`` ranges around ``approach.standoff_xy`` of ``configs/orchestrator.yaml``), seeded, marker on the wall.

    Example:
        >>> PressStanceCaptureConfig().x_m
        [0.4, 0.46]
    """

    n: int = Field(10, ge=0)
    seed: int = 2
    x_m: list[float] = Field(default_factory=lambda: [0.40, 0.46], min_length=2, max_length=2)
    y_m: list[float] = Field(default_factory=lambda: [-0.23, -0.17], min_length=2, max_length=2)
    height_m: list[float] = Field(default_factory=lambda: [0.9, 1.25], min_length=2, max_length=2)


class CaptureConfig(_Strict):
    """RTX spike capture: reachable-band grid, seeded proposal-grid positions, special cases, appearance, labels.

    Example:
        >>> c = CaptureConfig()
        >>> len(c.heights_m), c.proposal_n, c.normals_frame
        (3, 30, 'world')
    """

    settle_steps: int = 100
    steps_per_capture: int = 12
    standoffs_m: list[float] = Field(default_factory=lambda: [1.0, 1.25, 1.5])
    lateral_m: list[float] = Field(default_factory=lambda: [-0.3, 0.0, 0.3])
    heights_m: list[float] = Field(default_factory=lambda: [0.9, 1.1, 1.3])
    extra_yaw_deg: list[float] = Field(default_factory=lambda: [-20.0, 20.0])
    proposal_n: int = Field(30, ge=0)
    proposal_seed: int = 0
    proposal_standoff_m: list[float] = Field(default_factory=lambda: [1.25, 1.5], min_length=2, max_length=2)
    proposal_lateral_m: list[float] = Field(default_factory=lambda: [-0.4, 0.4], min_length=2, max_length=2)
    proposal_height_m: list[float] = Field(default_factory=lambda: [1.0, 1.5], min_length=2, max_length=2)
    cases: list[CaseCell] = Field(default_factory=list)
    calib: CalibCaptureConfig = Field(default_factory=CalibCaptureConfig)
    press_stance: PressStanceCaptureConfig = Field(default_factory=PressStanceCaptureConfig)
    normals_frame: Literal["world", "camera"] = "world"
    cap_rgb: list[float] = Field(default_factory=lambda: [0.85, 0.08, 0.05], min_length=3, max_length=3)
    wall_rgb: list[float] = Field(default_factory=lambda: [0.80, 0.80, 0.76], min_length=3, max_length=3)
    key_light_intensity: float = 700.0
    key_light_down_deg: float = 35.0
    max_extrinsic_dev_deg: float = 0.05
    max_extrinsic_dev_mm: float = 1.0
    seg_labels: dict[str, str] = Field(default_factory=dict)


class ObjectMeta(_Strict):
    """Scene metadata of one task object (labels reach the oracle only through segmentation ids).

    ``extents`` is the bounding-box size in the OBJECT frame: x = press/view direction into the object (along
    ``-normal``), y = lateral, z = up (sim's ground-truth convention; button = (protrusion, 2r, 2r)). ``shape`` sets the
    front-face area used for ``visible_fraction`` (cylinder / sphere: ellipse ``pi*y*z/4``; box: ``y*z``) and the
    tabletop class rule (071: ``box`` top-face rectangle, ``cylinder`` top-disk centre, ``sphere`` sphere fit). ``rgb`` is
    the render colour of capture props and of the MuJoCo twin (objects without ``rgb`` are not perception props).

    Example:
        >>> m = ObjectMeta(class_name="button", shape="cylinder", extents=[0.015, 0.08, 0.08])
        >>> round(m.face_area_m2(), 6), ObjectMeta(class_name="block", extents=[0.06, 0.08, 0.1]).face_area_m2()
        (0.005027, 0.008)
    """

    class_name: str
    color_name: str | None = None
    extents: list[float] = Field(default_factory=lambda: [0.05, 0.05, 0.05], min_length=3, max_length=3)
    shape: Literal["box", "cylinder", "sphere"] = "box"
    rgb: list[float] | None = Field(None, min_length=3, max_length=3)

    def face_area_m2(self) -> float:
        """Area of the face that looks at the robot (m^2), see class doc.

        Example:
            >>> ObjectMeta(class_name="block", extents=[0.06, 0.1, 0.1]).face_area_m2()
            0.010000000000000002
        """
        y, z = self.extents[1], self.extents[2]
        return float(np.pi * y * z / 4.0) if self.shape in ("cylinder", "sphere") else float(y * z)


class LocalizeConfig(_Strict):
    """Robust 3D estimation parameters (issue 070).

    Example:
        >>> LocalizeConfig().min_pixels
        30
    """

    min_pixels: int = 30
    mad_k: float = 3.5
    plane_tol_m: float = 0.002
    plane_iters: int = 3
    erode_px: int = 1
    extent_pct: float = Field(0.5, ge=0.0, lt=50.0)
    min_visible_fraction: float = Field(0.7, ge=0.0, le=1.0)


class InstanceColorConfig(_Strict):
    """Colour of a multi-instance mask (``learned.instance_color``; :func:`~.color.dominant_color_name`): the median
    hue of the mask's saturated pixels (saturation >= ``min_sat``, value >= ``min_val``) when they are at least
    ``min_frac`` of the mask, else the plain median colour (a lit top face is pale and would read ``white``).

    Example:
        >>> InstanceColorConfig().min_sat, InstanceColorConfig().min_frac
        (0.15, 0.2)
    """

    min_sat: float = Field(0.15, ge=0.0, le=1.0)
    min_val: float = Field(0.15, ge=0.0, le=1.0)
    min_frac: float = Field(0.2, ge=0.0, le=1.0)


class LearnedConfig(_Strict):
    """Learned models (R5); loaded lazily from the local HF cache (``HF_HOME``), offline.

    Example:
        >>> LearnedConfig().detector
        'owlv2'
    """

    detector: Literal["owlv2", "grounding_dino"] = "owlv2"
    owlv2_model: str = "google/owlv2-base-patch16-ensemble"
    grounding_dino_model: str = "IDEA-Research/grounding-dino-tiny"
    sam_model: str = "facebook/sam2.1-hiera-small"
    depth_model: str = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
    use_sam: bool = True
    sam_multimask: bool = False
    min_mask_box_frac: float = Field(0.2, ge=0.0, le=1.0)
    inner_crop: float = Field(0.5, gt=0.0, le=1.0)
    score_threshold: float = 0.10
    prompts: dict[str, list[str]] = Field(default_factory=lambda: {"button": ["a red round button"]})
    default_classes: list[str] = Field(default_factory=lambda: ["button"])  # classes detected when no query is given
    device: str = "cuda"
    hf_offline: bool = True
    # P1 multi-instance ids: every detection of these classes becomes its own object ``<class>_<colour>`` (colour read from
    # the mask's pixels; ``_2``, ``_3`` for repeats, ``<class>_<k>`` without a colour). Other classes keep the single
    # instance ``<class>_1`` (button scenes, the C3p marker). Used by the learned / hybrid / grounder / hsv_ransac masks.
    multi_instance_classes: list[str] = Field(default_factory=list)
    max_instances: int = Field(6, ge=1)          # detections kept per multi-instance class (after NMS)
    nms_iou: float = Field(0.5, gt=0.0, le=1.0)  # box IoU above which two detections are one object (higher score kept)
    instance_color: InstanceColorConfig = Field(default_factory=InstanceColorConfig)


class HybridConfig(_Strict):
    """Which source supplies the mask and the depth in the ``hybrid`` backend (R5 2x2 factorial).

    Example:
        >>> HybridConfig().depth_source
        'sensor'
    """

    mask_source: Literal["oracle", "learned"] = "learned"
    depth_source: Literal["sensor", "mono"] = "sensor"


class TwinConfig(_Strict):
    """MuJoCo twin lighting (018.2). Colours come from ``capture.cap_rgb/wall_rgb`` and ``objects.*.rgb``; the key light
    shares ``capture.key_light_down_deg`` with the RTX key light.

    Example:
        >>> TwinConfig().key_diffuse
        0.5
    """

    headlight_ambient: float = 0.27
    headlight_diffuse: float = 0.25
    key_diffuse: float = 0.5
    specular: float = 0.0


class TabletopConfig(_Strict):
    """Tabletop localization (issue 071) and its RTX capture.

    Capture: the sim's ``build_scene(scene, seed)`` layouts (seeds ``seed0 .. seed0 + n_seeds - 1``) while SONIC stands at
    ``spawn_xy_yaw`` (env-local, behind the sim's pick spawn so the whole table is in view). Grasp rules: side-grasp point
    = object centre xy at ``table + grasp_height_frac * object height``, approach horizontal from the robot at
    ``pick_stance_xy_yaw`` (box: snapped to the box face normal nearest that direction); top grasp = top-face centre,
    approach straight down. 037 reachability is evaluated from ``pick_stance_xy_yaw``.

    Example:
        >>> c = TabletopConfig(); c.grasp_height_frac, c.graspable_classes
        (0.55, ['mug', 'box', 'ball'])
    """

    scene: str = "tabletop"
    n_seeds: int = Field(20, ge=1)
    seed0: int = 0
    spawn_xy_yaw: list[float] = Field(default_factory=lambda: [-0.5, 0.0, 0.0], min_length=3, max_length=3)
    pick_stance_xy_yaw: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    settle_steps: int = 100
    steps_per_capture: int = 60
    table_id: str = "table"
    table_class: str = "table"
    graspable_classes: list[str] = Field(default_factory=lambda: ["mug", "box", "ball"])
    grasp_height_frac: float = Field(0.55, gt=0.0, lt=1.0)
    table_band_m: float = Field(0.02, gt=0.0)
    table_bin_m: float = Field(0.005, gt=0.0)
    top_band_m: float = Field(0.004, gt=0.0)
    top_pct: float = Field(99.0, gt=50.0, le=100.0)
    box_yaw_step_deg: float = Field(0.5, gt=0.0)
    min_points: int = Field(30, ge=3)
    leak_radius_frac: float = Field(0.75, gt=0.0)
    reachability: bool = True
    # where the 037 reach check stands: ``config`` = pick_stance_xy_yaw (071 captures, perceive-then-approach);
    # ``frame`` = the robot_base of the frame's own pelvis (live perception from the stance the robot picks from)
    reach_from: Literal["config", "frame"] = "config"
    size_gate: bool = False      # P1 (sort: on via sort.perception.set): drop a detection whose height / footprint does not fit its class metadata
    size_tol_frac: float = Field(0.5, gt=0.0)
    size_footprint_pct: float = Field(98.0, gt=50.0, le=100.0)  # footprint radius = this percentile of the points' distance to the centre
    # An object resting on something raised (a stand, a shelf, another object): when its own lowest points
    # (``raised_bottom_pct`` percentile of its heights) are more than ``raised_min_gap_m`` above the table, its height
    # and centre are measured from that bottom instead of the table (``GraspTarget.support_z``). Off by default: a box
    # whose near face is hidden would look raised; the real robot turns it on (configs/real/g1_real.yaml).
    raised_support: bool = False
    raised_bottom_pct: float = Field(2.0, ge=0.0, lt=50.0)
    raised_min_gap_m: float = Field(0.05, gt=0.0)


class MarkerConfig(_Strict):
    """Placement of the pelvis-estimator fiducial on the button wall: ``lateral_m`` along the wall's +y (the robot's left
    when it faces the wall) from the button face centre, world height ``height_m``; it lies flat on the wall front face.

    Example:
        >>> MarkerConfig().object_id, MarkerConfig().height_m
        ('marker_1', 1.2)
    """

    object_id: str = "marker_1"
    lateral_m: float = 0.20
    height_m: float = 1.20


class PelvisEstimatorConfig(_Strict):
    """C3p ablation: pelvis pose from a known world landmark seen by the torso camera (``perception.pelvis_pose``).

    Yaw and xyz come from vision (landmark face centre + face normal in the camera frame, chained through waist FK and the
    camera mount); roll/pitch (gravity) come from the pelvis IMU (``gravity: imu`` = the simulator's pelvis orientation
    with its yaw removed). ``landmarks`` are tried by visible pixel count (most first).

    Example:
        >>> PelvisEstimatorConfig().landmarks, PelvisEstimatorConfig().gravity
        (['marker_1', 'button_1'], 'imu')
    """

    landmarks: list[str] = Field(default_factory=lambda: ["marker_1", "button_1"])
    gravity: Literal["imu", "level"] = "imu"
    min_pixels: int = Field(200, ge=3)
    max_normal_tilt_deg: float = Field(20.0, gt=0.0, le=90.0)
    marker: MarkerConfig = Field(default_factory=MarkerConfig)


class SceneGraphConfig(_Strict):
    """Scene-graph serialisation bounds (issue 143).

    Example:
        >>> SceneGraphConfig().max_json_bytes
        2048
    """

    max_json_bytes: int = 2048


class LocateToolConfig(_Strict):
    """Agent tool ``locate(phrase)`` (P1, plan section 4b): which mask source finds the phrase is configuration, never
    the agent's choice. ``grounder``: ``owlv2`` / ``grounding_dino`` (open-vocabulary box, SAM 2.1 mask) or ``hsv``
    (colour mask; needs a colour word). 3D point from the mask's sensor-depth points (MAD depth outliers dropped): for
    a class in ``tabletop.graspable_classes`` with ``objects`` metadata, the tabletop class-rule centre
    (``localize_tabletop.estimate_grasp_target``, table height from the object's lowest points); otherwise, or when
    that fails, the median of the visible surface points (not the object centre).

    Example:
        >>> LocateToolConfig().grounder, LocateToolConfig().min_confidence
        ('owlv2', 0.1)
    """

    grounder: Literal["owlv2", "grounding_dino", "hsv"] = "owlv2"
    min_confidence: float = Field(0.10, ge=0.0, le=1.0)
    id_prefix: str = "located"
    merge_radius_m: float = Field(0.05, ge=0.0)  # a located point this close to a known object of its class -> that id


class InspectToolConfig(_Strict):
    """Agent tool ``inspect(object_id, question)`` (P1): a vision-language model looks at the camera image (crop around
    the object, or the whole frame) and answers yes / no / unsure with a reason. Never a source of coordinates.
    ``provider: claude_cli`` = the local ``claude -p`` (image passed as a base64 content block).

    Example:
        >>> InspectToolConfig().provider, InspectToolConfig().crop_margin_px
        ('claude_cli', 60)
    """

    provider: Literal["claude_cli"] = "claude_cli"
    command: str = "claude"
    model: str | None = None
    timeout_s: float = Field(120.0, gt=0.0)
    crop: Literal["object", "frame"] = "object"
    crop_margin_px: int = Field(60, ge=0)
    min_crop_px: int = Field(160, ge=16)
    object_size_m: float = Field(0.1, gt=0.0)  # object size projected for the crop when its metadata is unknown


class WorkspaceCameraConfig(_Strict):
    """World-fixed RGB-D camera looking down on the workspace (wave6 completion check; ``configs/perception.yaml:
    workspace_camera``). The robot's head camera cannot see the sort buckets from the sort stance (they stand beside and
    behind the robot), so ``verify_placed`` looks through this fixed camera: an eye-to-hand camera above the robot,
    pose by look-at (``eye_m`` -> ``target_m``, image "up" toward ``up``), square pixels, principal point at the image
    centre (``fx = width / 2 / tan(hfov / 2)``). Positions are env-local world metres. Off unless ``enabled``.

    Example:
        >>> c = WorkspaceCameraConfig(); c.enabled, c.width, round(c.fx, 1)
        (False, 848, 615.2)
    """

    enabled: bool = False
    name: str = "workspace_cam"
    eye_m: tuple[float, float, float] = (0.25, 0.0, 2.4)
    target_m: tuple[float, float, float] = (0.25, 0.0, 0.0)
    up: tuple[float, float, float] = (1.0, 0.0, 0.0)
    width: int = Field(848, gt=0)
    height: int = Field(480, gt=0)
    hfov_deg: float = Field(69.15, gt=1.0, lt=179.0)
    clip_near_m: float = Field(0.05, gt=0.0)
    clip_far_m: float = Field(20.0, gt=0.0)

    @property
    def fx(self) -> float:
        """Focal length (px) from the horizontal field of view.

        Example: ``WorkspaceCameraConfig(width=640, hfov_deg=90.0).fx`` -> ``320.0``.
        """
        return float((self.width / 2.0) / np.tan(np.radians(self.hfov_deg) / 2.0))

    def K(self) -> np.ndarray:
        """3x3 intrinsics (square pixels, principal point at the image centre).

        Example:
            >>> WorkspaceCameraConfig(width=640, height=480, hfov_deg=90.0).K().round(3).tolist()
            [[320.0, 0.0, 320.0], [0.0, 320.0, 240.0], [0.0, 0.0, 1.0]]
        """
        f = self.fx
        return np.array([[f, 0.0, self.width / 2.0], [0.0, f, self.height / 2.0], [0.0, 0.0, 1.0]])


class VerifyPlacedToolConfig(_Strict):
    """Camera completion check ``verify_placed(object_id, container_id)`` (wave6; ``perception.container_check``).

    One workspace-camera RGB-D frame: colour masks (HSV, ``interop.yaml: hsv`` thresholds) of the container's and the
    object's colour -> 3D points (sensor depth) -> the container opening (rim = ``rim_pct`` percentile of the container
    points' height; outer rectangle of the points within ``rim_band_m`` below it, shrunk by ``wall_thickness_m``) and
    its floor (``floor_pct`` percentile of the points inside it) -> object points inside the opening between the floor
    and ``above_rim_tol_m`` over the rim (``interior_margin_m`` keeps the inner wall faces out; when object and
    container share a colour only points at least ``min_height_above_floor_m`` above the floor count as the object).
    Verdict ``inside`` (>= ``min_object_points`` such points), ``not_inside`` (the object is seen elsewhere), else
    ``unsure`` (container or object not seen: out of view or occluded). ``after_place``: run it after every place that
    released the object (``hold_s`` of simulated time first, so the object settles).

    Example:
        >>> c = VerifyPlacedToolConfig(); c.camera, c.segmenter, c.min_object_points, c.after_place
        ('workspace', 'hsv', 15, True)
    """

    camera: Literal["workspace"] = "workspace"
    segmenter: Literal["hsv"] = "hsv"
    wall_thickness_m: float = Field(0.012, ge=0.0)
    inner_height_m: float = Field(0.15, gt=0.0)  # floor fallback (rim - this) when no floor pixel is visible
    rim_pct: float = Field(99.0, gt=50.0, le=100.0)
    rim_band_m: float = Field(0.02, gt=0.0)
    floor_pct: float = Field(5.0, ge=0.0, lt=50.0)
    interior_margin_m: float = Field(0.015, ge=0.0)
    min_height_above_floor_m: float = Field(0.025, ge=0.0)
    above_rim_tol_m: float = Field(0.02, ge=0.0)
    min_object_points: int = Field(15, ge=1)
    min_container_points: int = Field(200, ge=10)
    after_place: bool = True
    hold_s: float = Field(0.3, ge=0.0)


class ArtifactsConfig(_Strict):
    """Per-call perception artifacts (wave6): every ``perceive`` / ``verify_placed`` writes its camera frame, mask
    overlays and numbers under the run folder (``perception.trace``, ``perception.container_check``).

    Example:
        >>> ArtifactsConfig().enabled, ArtifactsConfig().jpeg_quality
        (True, 90)
    """

    enabled: bool = True
    jpeg_quality: int = Field(90, ge=1, le=100)
    mask_alpha: float = Field(0.55, ge=0.0, le=1.0)


class PerceptionToolsConfig(_Strict):
    """Perception tools the agent can call besides ``perceive()`` (``configs/perception.yaml: tools``).

    Example:
        >>> PerceptionToolsConfig().locate.grounder, PerceptionToolsConfig().verify_placed.camera
        ('owlv2', 'workspace')
    """

    locate: LocateToolConfig = Field(default_factory=LocateToolConfig)
    inspect: InspectToolConfig = Field(default_factory=InspectToolConfig)
    verify_placed: VerifyPlacedToolConfig = Field(default_factory=VerifyPlacedToolConfig)
    artifacts: ArtifactsConfig = Field(default_factory=ArtifactsConfig)


class PerceptionConfig(ConfigModel):
    """Root config of the perception module.

    ``camera_preset`` (P1) names an entry of ``camera_presets`` whose fields replace those of ``camera`` (e.g. the real
    G1's head D435 mount for tabletop work, where the default 5 deg torso camera cannot see a table at arm's length).
    :func:`load_perception_config` applies the preset before the caller's ``camera.*`` overrides, so an explicit
    ``camera.width=640`` wins over the preset's width.

    Example:
        >>> c = PerceptionConfig(config_version=1)
        >>> c.backend, c.hybrid.mask_source
        ('oracle', 'learned')
        >>> c = PerceptionConfig(config_version=1, camera_presets={"down": {"pitch_deg": 40.0}}, camera_preset="down")
        >>> c.camera.pitch_deg, c.camera.width
        (40.0, 640)
    """

    backend: BackendName = "oracle"
    pelvis_source: Literal["sim", "perceived"] = "sim"  # "perceived" is rejected: C3p uses perception.pelvis_pose instead
    camera: CameraConfig = Field(default_factory=CameraConfig)
    camera_presets: dict[str, dict[str, Any]] = Field(default_factory=dict)
    camera_preset: str | None = None
    workspace_camera: WorkspaceCameraConfig = Field(default_factory=WorkspaceCameraConfig)
    tools: PerceptionToolsConfig = Field(default_factory=PerceptionToolsConfig)
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    objects: dict[str, ObjectMeta] = Field(
        default_factory=lambda: {"button_1": ObjectMeta(class_name="button", color_name="red", shape="cylinder",
                                                        extents=[0.015, 0.08, 0.08])}
    )
    localize: LocalizeConfig = Field(default_factory=LocalizeConfig)
    learned: LearnedConfig = Field(default_factory=LearnedConfig)
    hybrid: HybridConfig = Field(default_factory=HybridConfig)
    twin: TwinConfig = Field(default_factory=TwinConfig)
    tabletop: TabletopConfig = Field(default_factory=TabletopConfig)
    pelvis_estimator: PelvisEstimatorConfig = Field(default_factory=PelvisEstimatorConfig)
    scene_graph: SceneGraphConfig = Field(default_factory=SceneGraphConfig)

    @model_validator(mode="after")
    def _apply_camera_preset(self) -> PerceptionConfig:
        if self.camera_preset is not None:
            if self.camera_preset not in self.camera_presets:
                raise ValueError(f"camera_preset {self.camera_preset!r} is not in camera_presets {sorted(self.camera_presets)}")
            self.__dict__["camera"] = CameraConfig(**{**self.camera.model_dump(), **self.camera_presets[self.camera_preset]})
        return self

    def meta_for(self, object_id: str, class_name: str | None = None) -> ObjectMeta | None:
        """Scene metadata by object id, else the first object of ``class_name`` (learned masks), else None.

        Example:
            >>> c = PerceptionConfig(config_version=1)
            >>> c.meta_for("button_1").class_name, c.meta_for("x", "button").color_name, c.meta_for("x", "mug")
            ('button', 'red', None)
        """
        if object_id in self.objects:
            return self.objects[object_id]
        return next((m for m in self.objects.values() if class_name and m.class_name == class_name), None)


def _is_camera_override(ov: str) -> bool:
    """Whether a dotted override sets a ``camera`` field (applied after the camera preset).

    Example:
        >>> _is_camera_override("camera.width=640"), _is_camera_override("camera_preset=g1_head_d435")
        (True, False)
    """
    key = ov.split("=", 1)[0].strip()
    return key == "camera" or key.startswith("camera.")


def load_perception_config(overrides: list[str] | None = None) -> PerceptionConfig:
    """Load ``configs/perception.yaml`` with optional dotted overrides (``["backend=gt"]``).

    Order: the YAML, the non-camera overrides (``camera_preset=<name>`` among them), the preset's camera fields, then the
    caller's ``camera.*`` overrides (an explicit camera field always wins over the preset).

    Example:
        >>> load_perception_config(["camera.pitch_deg=0.0"]).camera.pitch_deg
        0.0
        >>> c = load_perception_config(["camera_preset=g1_head_d435", "camera.width=640"])
        >>> c.camera.width, c.camera.pitch_deg, c.camera_preset
        (640, 47.6, 'g1_head_d435')
    """
    from pydantic import ValidationError

    from agentic_humanoids.common.config import ConfigError, apply_overrides

    ovs = list(overrides or [])
    cam = [o for o in ovs if _is_camera_override(o)]
    cfg: PerceptionConfig = load_config("perception", [o for o in ovs if not _is_camera_override(o)], model=PerceptionConfig)  # type: ignore[assignment]
    if not cam:
        return cfg
    merged = apply_overrides({"camera": cfg.camera.model_dump(mode="json")}, cam)["camera"]
    try:
        camera = CameraConfig.model_validate(merged)
    except ValidationError as e:
        key = "camera." + ".".join(str(x) for x in e.errors()[0]["loc"])
        raise ConfigError(f"{e.errors()[0]['msg']} (key {key})", key=key) from e
    return cfg.model_copy(update={"camera": camera})
