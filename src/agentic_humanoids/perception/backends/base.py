"""Pluggable perception backends (ADR-14, issue 154): protocol, result type and registry.

Every backend implements ``observe(sim_state, query=None) -> SceneGraph`` (the agent-facing contract) and
``observe_detailed(...) -> PerceptionResult`` (scene graph + world-frame targets + diagnostics + typed errors).
``sim_state`` is a :class:`~agentic_humanoids.perception.types.PerceptionFrame`; ``query`` is an optional class
name (``"button"``) restricting which objects are returned. Missing/undetected objects are NOT exceptions: the
graph simply lacks them and ``PerceptionResult.errors`` says why (downstream raises ``PERCEPTION_FAILED`` via
``scene_graph.require_object``). A backend that cannot run at all (models missing, no RGB) raises
``AHError(PERCEPTION_FAILED)``.

``PerceptionResult.errors`` also carries non-fatal warnings (``detail.severity == "warning"``): the per-frame 068
extrinsics guard (FK camera vs the simulator's camera beyond ``capture.max_extrinsic_dev_*``) and partial visibility
(``visible_fraction < localize.min_visible_fraction`` or a mask cut by the image border: the centroid is biased).
``pelvis_source=perceived`` is rejected with ``INVALID_REQUEST``: backends always express targets with the simulator
pelvis; the C3p ablation estimates the pelvis separately (``perception.pelvis_pose``) and the orchestrator re-grounds on it.

Example:
    >>> from agentic_humanoids.perception.config import load_perception_config
    >>> from agentic_humanoids.perception.types import PerceptionFrame
    >>> import agentic_humanoids.perception.backends  # registers gt/oracle/learned/hybrid
    >>> sorted(available_backends())
    ['gt', 'hybrid', 'learned', 'oracle']
    >>> b = make_backend(load_perception_config(["localize.min_pixels=10"]), "oracle")
    >>> b.observe(PerceptionFrame.synthetic_example()).ids()
    ['button_1']
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from agentic_humanoids.common.errors import AHError, ErrorInfo, invalid_request, perception_failed
from agentic_humanoids.perception.config import PerceptionConfig
from agentic_humanoids.perception.localize import TargetEstimate
from agentic_humanoids.perception.scene_graph import build_scene_graph
from agentic_humanoids.perception.types import PerceptionFrame
from agentic_humanoids.schemas.scene import SceneGraph


class PerceptionResult(BaseModel):
    """Backend output: the agent-facing graph plus what evaluation and re-grounding need.

    Example:
        >>> PerceptionResult(backend="gt", frame_id="f000", scene_graph=SceneGraph(stamp_s=0.0)).objects
        {}
    """

    model_config = ConfigDict(extra="forbid")
    backend: str
    frame_id: str
    scene_graph: SceneGraph
    objects: dict[str, dict[str, Any]] = Field(default_factory=dict)  # object_id -> TargetEstimate.to_dict()
    errors: list[ErrorInfo] = Field(default_factory=list)
    latency_ms: float = 0.0
    timings_ms: dict[str, float] = Field(default_factory=dict)


@runtime_checkable
class PerceptionBackend(Protocol):
    """The interface every backend satisfies (structural typing).

    Example:
        >>> from agentic_humanoids.perception.config import PerceptionConfig
        >>> isinstance(make_backend(PerceptionConfig(config_version=1), "oracle"), PerceptionBackend)
        True
    """

    name: str

    def observe(self, sim_state: PerceptionFrame, query: str | None = None) -> SceneGraph:
        """Scene graph in ``robot_base`` for this frame.

        Example:
            >>> from agentic_humanoids.perception.config import PerceptionConfig
            >>> make_backend(PerceptionConfig(config_version=1), "gt").observe(PerceptionFrame.synthetic_example()).ids()
            ['button_1']
        """
        ...

    def observe_detailed(self, sim_state: PerceptionFrame, query: str | None = None) -> PerceptionResult:
        """Scene graph + world-frame targets + diagnostics + errors.

        Example:
            >>> from agentic_humanoids.perception.config import PerceptionConfig
            >>> b = make_backend(PerceptionConfig(config_version=1), "gt")
            >>> b.observe_detailed(PerceptionFrame.synthetic_example()).objects["button_1"]["position_w"]
            [0.99, 0.0, 1.0]
        """
        ...


def guard_warnings(frame: PerceptionFrame, cfg: PerceptionConfig) -> list[ErrorInfo]:
    """068 per-frame guard: a warning when the FK camera deviates from the simulator's own camera pose.

    Uses ``frame.extra["extrinsics_dev"]`` (written by the live grab) or recomputes it from ``sim_camera_w``.

    Example:
        >>> from agentic_humanoids.perception.config import PerceptionConfig
        >>> f = PerceptionFrame.synthetic_example()
        >>> f.extra["sim_camera_w"] = f.obs.T_world_cam.to_dict()
        >>> guard_warnings(f, PerceptionConfig(config_version=1))
        []
        >>> f.extra["extrinsics_dev"] = {"pos_mm": 3.2, "rot_deg": 0.6}
        >>> w = guard_warnings(f, PerceptionConfig(config_version=1))[0]
        >>> w.code.value, w.detail["kind"], w.detail["severity"]
        ('PERCEPTION_FAILED', 'extrinsics_guard', 'warning')
    """
    from agentic_humanoids.perception.calibration import extrinsics_check

    dev = frame.extra.get("extrinsics_dev") or extrinsics_check(frame)
    if not dev:
        return []
    cc = cfg.capture
    if dev["pos_mm"] <= cc.max_extrinsic_dev_mm and dev["rot_deg"] <= cc.max_extrinsic_dev_deg:
        return []
    return [perception_failed(
        f"camera extrinsics guard: FK camera differs from the simulator camera by {dev['pos_mm']} mm / "
        f"{dev['rot_deg']} deg (limits {cc.max_extrinsic_dev_mm} mm / {cc.max_extrinsic_dev_deg} deg)",
        stage="perception", detail={"kind": "extrinsics_guard", "severity": "warning", **dev})]


def visibility_warnings(ests: list[TargetEstimate], min_fraction: float) -> list[ErrorInfo]:
    """Warnings for partly visible objects (occluded or cut by the image border): their centroid is biased.

    Example:
        >>> import numpy as np
        >>> e = TargetEstimate("button_1", "button", np.zeros(3), None, visible_fraction=0.45)
        >>> w = visibility_warnings([e], 0.7)[0]
        >>> w.detail["kind"], w.detail["visible_fraction"], w.detail["truncated"]
        ('partial_visibility', 0.45, False)
    """
    out = []
    for e in ests:
        if e.visible_fraction < min_fraction or e.truncated:
            out.append(perception_failed(
                f"{e.object_id} only partly visible (visible_fraction {e.visible_fraction:.2f}, "
                f"cut by image border: {e.truncated}); target estimate is biased toward the visible part",
                stage="perception", detail={"kind": "partial_visibility", "severity": "warning",
                                            "object_id": e.object_id, "visible_fraction": round(e.visible_fraction, 3),
                                            "truncated": e.truncated}))
    return out


class BackendBase:
    """Shared plumbing: subclasses implement ``_estimate(frame, query, errors, timings) -> list[TargetEstimate]``.

    Example:
        >>> from agentic_humanoids.perception.backends.gt import GTBackend
        >>> from agentic_humanoids.perception.config import PerceptionConfig
        >>> GTBackend(PerceptionConfig(config_version=1)).observe(PerceptionFrame.synthetic_example()).ids()
        ['button_1']
    """

    name = "base"
    uses_camera = True

    def __init__(self, cfg: PerceptionConfig) -> None:
        if cfg.pelvis_source != "sim":
            raise AHError(invalid_request(
                f"pelvis_source={cfg.pelvis_source!r}: backends express targets with the simulator pelvis; the C3p "
                "perceived-pelvis ablation is perception.pelvis_pose.make_pelvis_pose_provider (orchestrator "
                "pose_source=perception)", stage="perception", detail={"pelvis_source": cfg.pelvis_source}))
        self.cfg = cfg

    def describe(self) -> str:
        """Human-readable tier label recorded in every TaskResult (overridden by each backend).

        Example:
            >>> from agentic_humanoids.perception.backends.gt import GTBackend
            >>> from agentic_humanoids.perception.config import PerceptionConfig
            >>> GTBackend(PerceptionConfig(config_version=1)).describe()
            'gt (privileged simulator state)'
        """
        return self.name

    def _estimate(self, frame: PerceptionFrame, query: str | None, errors: list[ErrorInfo],
                  timings: dict[str, float]) -> list[TargetEstimate]:
        raise NotImplementedError

    def observe_detailed(self, sim_state: PerceptionFrame, query: str | None = None) -> PerceptionResult:
        """See :class:`PerceptionBackend` (adds the 068 guard and partial-visibility warnings to ``errors``).

        Example:
            >>> from agentic_humanoids.perception.config import load_perception_config
            >>> b = make_backend(load_perception_config(["localize.min_pixels=10"]), "oracle")
            >>> r = b.observe_detailed(PerceptionFrame.synthetic_example())
            >>> r.backend, r.frame_id, r.scene_graph.ids(), r.errors
            ('oracle', 'syn000', ['button_1'], [])
        """
        t0 = time.perf_counter()
        errors: list[ErrorInfo] = []
        timings: dict[str, float] = {}
        if self.uses_camera:
            errors.extend(guard_warnings(sim_state, self.cfg))
        ests = self._estimate(sim_state, query, errors, timings)
        errors.extend(visibility_warnings(ests, self.cfg.localize.min_visible_fraction))
        graph = build_scene_graph(ests, sim_state.robot.pelvis_w, sim_state.obs.stamp_s)
        return PerceptionResult(backend=self.name, frame_id=sim_state.frame_id, scene_graph=graph,
                                objects={e.object_id: e.to_dict() for e in ests}, errors=errors,
                                latency_ms=round(1000.0 * (time.perf_counter() - t0), 2),
                                timings_ms={k: round(v, 2) for k, v in timings.items()})

    def observe(self, sim_state: PerceptionFrame, query: str | None = None) -> SceneGraph:
        """See :class:`PerceptionBackend`.

        Example:
            >>> from agentic_humanoids.perception.config import load_perception_config
            >>> g = make_backend(load_perception_config(["localize.min_pixels=10"]), "oracle").observe(
            ...     PerceptionFrame.synthetic_example())
            >>> g.frame, g.objects[0].object_id, g.objects[0].class_name, g.objects[0].color_name
            ('robot_base', 'button_1', 'button', 'red')
        """
        return self.observe_detailed(sim_state, query).scene_graph


_REGISTRY: dict[str, Callable[[PerceptionConfig], BackendBase]] = {}


def register_backend(name: str) -> Callable:
    """Class decorator adding a backend factory under ``name``.

    Example:
        >>> @register_backend("_doc_dummy")
        ... class Dummy(BackendBase):
        ...     name = "_doc_dummy"
        >>> "_doc_dummy" in _REGISTRY, "_doc_dummy" in available_backends()   # "_" names are hidden
        (True, False)
    """

    def deco(factory):
        _REGISTRY[name] = factory
        return factory

    return deco


#: Opt-in backends: selectable by name (``make_backend(cfg, name)`` / ``backend=<name>``) but imported only on first use
#: and never listed by :func:`available_backends`, so the backend sweeps and every default stay as they were.
#: name -> ``"module:factory"`` (factory: ``(PerceptionConfig) -> BackendBase``).
OPTIONAL_BACKENDS: dict[str, str] = {
    "hsv_ransac": "agentic_humanoids.perception.interop.hsv_ransac:make_hsv_ransac_backend",
}


def optional_backends() -> list[str]:
    """Names of the opt-in backends (:data:`OPTIONAL_BACKENDS`), sorted.

    Example:
        >>> optional_backends(), "hsv_ransac" in available_backends()
        (['hsv_ransac'], False)
    """
    return sorted(OPTIONAL_BACKENDS)


def available_backends() -> list[str]:
    """Public registered backend names, sorted (import ``agentic_humanoids.perception.backends`` first).

    Example:
        >>> "gt" in available_backends()
        True
    """
    return sorted(k for k in _REGISTRY if not k.startswith("_"))


def make_backend(cfg: PerceptionConfig, name: str | None = None) -> BackendBase:
    """Instantiate ``name`` (default: ``cfg.backend``).

    Raises:
        AHError: ``INVALID_REQUEST`` for an unknown backend name or ``pelvis_source != "sim"``.

    Opt-in names (:data:`OPTIONAL_BACKENDS`) are imported on first use and are not added to the registry.

    Example:
        >>> from agentic_humanoids.perception.config import PerceptionConfig
        >>> make_backend(PerceptionConfig(config_version=1), "gt").name
        'gt'
        >>> make_backend(PerceptionConfig(config_version=1), "hsv_ransac").name, available_backends()
        ('hsv_ransac', ['gt', 'hybrid', 'learned', 'oracle'])
    """
    import agentic_humanoids.perception.backends  # noqa: F401  (registers the built-ins)

    key = name or cfg.backend
    if key not in _REGISTRY and key in OPTIONAL_BACKENDS:  # opt-in: resolved lazily, not added to the registry
        import importlib

        mod, _, attr = OPTIONAL_BACKENDS[key].partition(":")
        return getattr(importlib.import_module(mod), attr)(cfg)
    if key not in _REGISTRY:
        raise AHError(invalid_request(f"unknown perception backend {key!r}", stage="perception",
                                      detail={"available": sorted(_REGISTRY), "optional": optional_backends()}))
    return _REGISTRY[key](cfg)
