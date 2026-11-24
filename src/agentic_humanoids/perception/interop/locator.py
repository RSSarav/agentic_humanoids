"""Their ``FrameSource`` and ``TargetLocator`` Protocols over our pipeline (the entry point their skill executor uses).

Adapted from humanoid_skill_execution@c14f5de (``perception/api/interfaces.py``: ``FrameSource``,
``TargetLocator``; ``schema.py``: ``TargetResult`` / ``TargetStatus``).

* :class:`SimFrameSource` -- ``get_frame() -> RGBDFrame`` over any of our ``() -> PerceptionFrame`` sources (saved
  Isaac RTX captures via ``frames_from_dir``, the live torso camera ``LiveTorsoCamera.grab``, synthetic frames).
* :class:`PipelineTargetLocator` -- ``locate(query, skill) -> TargetResult`` over any of our backends (``gt``, ``oracle``,
  ``hybrid``, ``learned``, or a ``GrounderBackend``): ``object`` mode = mask -> ``estimate_from_mask`` (buttons, props),
  ``tabletop`` mode = the 071 grasp targets (centroid / side grasp / top grasp). Status rule: no candidate -> NOT_FOUND;
  too few valid depth pixels or no plane inliers -> NO_DEPTH; score < ``min_confidence`` -> LOW_CONFIDENCE; adapted
  target outside ``skill.bounds`` -> OUT_OF_DISTRIBUTION (still carries ``target_base``); else OK. Never raises for
  perception failures. Points are in ``base`` (default ``pelvis``: their/DreamControl's base, so ``to_target_loc`` is
  right); ``debug["base_frame"]`` records it.
* :class:`ComposedTargetLocator` -- their own pipeline (FrameSource -> Grounder -> Lifter -> T_base_cam -> SkillSpec)
  from any components that satisfy the Protocols, theirs or ours.

Example (oracle backend on the synthetic button frame; the button is 1.07 m ahead -> outside the trained box):
    >>> from agentic_humanoids.perception.config import load_perception_config
    >>> from agentic_humanoids.perception.interop.config import load_interop_config
    >>> from agentic_humanoids.perception.types import PerceptionFrame
    >>> loc = PipelineTargetLocator("oracle", PerceptionFrame.synthetic_example, load_perception_config(["localize.min_pixels=10"]))
    >>> r = loc.locate("button", load_interop_config().skill_spec("button_press"))
    >>> r.status.value, np.round(r.raw_base, 3).tolist(), r.debug["base_frame"], r.detection.uv
    ('out_of_distribution', [1.07, 0.0, 0.24], 'pelvis', (31.5, 23.5))
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable

import numpy as np

from agentic_humanoids.common.errors import AHError, ErrorInfo
from agentic_humanoids.perception.config import PerceptionConfig, load_perception_config
from agentic_humanoids.perception.interop.config import InteropConfig, load_interop_config
from agentic_humanoids.perception.interop.convert import (
    candidate_to_detection2d,
    error_to_status,
    make_result,
    pose_of_base,
    to_rgbd_frame,
)
from agentic_humanoids.perception.interop.hse_schema import RGBDFrame, SkillSpec, TargetResult, TargetStatus
from agentic_humanoids.perception.types import PerceptionFrame


class SimFrameSource:
    """Their ``FrameSource`` over a ``() -> PerceptionFrame`` callable; ``last_frame`` keeps our frame.

    Example:
        >>> s = SimFrameSource(PerceptionFrame.synthetic_example, base="world")
        >>> f = s.get_frame()
        >>> f.depth_m.shape, f.camera_id, s.last_frame.frame_id
        ((48, 64), 'torso_cam', 'syn000')
    """

    def __init__(self, source: Callable[[], PerceptionFrame], base: str = "pelvis", camera_id: str = "torso_cam"):
        self.source, self.base, self.camera_id = source, base, camera_id
        self.last_frame: PerceptionFrame | None = None

    @classmethod
    def from_dir(cls, path: str, base: str = "pelvis", camera_id: str = "torso_cam") -> SimFrameSource:
        """Replay saved captures (``perceiver.frames_from_dir``, name order, cycling).

        Example:
            >>> import os, tempfile
            >>> d = tempfile.mkdtemp(); PerceptionFrame.synthetic_example().save(os.path.join(d, "f000.npz"))
            >>> SimFrameSource.from_dir(d).get_frame().intrinsics.cx
            31.5
        """
        from agentic_humanoids.perception.perceiver import frames_from_dir

        return cls(frames_from_dir(path), base, camera_id)

    def get_frame(self) -> RGBDFrame:
        """Next frame as their ``RGBDFrame`` (raises ``ValueError`` for a frame without RGB).

        Example:
            >>> SimFrameSource(PerceptionFrame.synthetic_example).get_frame().stamp
            0.0
        """
        f = self.source()
        self.last_frame = f
        return to_rgbd_frame(f, self.base, self.camera_id)


def _fail(errors: list[ErrorInfo]) -> ErrorInfo | None:
    hard = [e for e in errors if (e.detail or {}).get("severity") != "warning"]
    return hard[-1] if hard else None


def _r(a, nd: int = 4) -> list[float]:
    return [round(float(v), nd) + 0.0 for v in np.asarray(a).reshape(-1)]


class PipelineTargetLocator:
    """Their ``TargetLocator`` over one of our backends and a ``PerceptionFrame`` source (module doc).

    Args:
        backend: a backend instance or a registered name (``gt`` | ``oracle`` | ``hybrid`` | ``learned``).
        frame_source: ``() -> PerceptionFrame``.
        cfg / icfg: perception and interop configs (defaults: loaded from ``configs/``).
        base / mode / target / min_confidence: override ``icfg.base_frame`` and ``icfg.locator.*``.

    ``last_frame`` keeps the frame of the last query.

    Example (tabletop mode, side grasp of the mug on a synthetic layout, ``robot_base`` base):
        >>> from agentic_humanoids.perception.localize_tabletop import synthetic_tabletop_frame
        >>> cfg = load_perception_config(["camera.width=320", "camera.height=240", "camera.fx=307.5", "camera.fy=307.5",
        ...                               "camera.cx=160", "camera.cy=120", "tabletop.reachability=false"])
        >>> loc = PipelineTargetLocator("oracle", lambda: synthetic_tabletop_frame(3, cfg), cfg, base="robot_base",
        ...                             target="side_grasp")
        >>> r = loc.locate("red mug", load_interop_config().skill_spec("any"))
        >>> r.status.value, r.debug["class_name"], r.debug["mode"], round(r.debug["table_height_m"], 3)
        ('ok', 'mug', 'tabletop', 0.86)
    """

    def __init__(self, backend, frame_source: Callable[[], PerceptionFrame], cfg: PerceptionConfig | None = None,
                 icfg: InteropConfig | None = None, base: str | None = None, mode: str | None = None,
                 target: str | None = None, min_confidence: float | None = None) -> None:
        self.cfg = cfg or load_perception_config()
        self.icfg = icfg or load_interop_config()
        if isinstance(backend, str):
            from agentic_humanoids.perception.backends import make_backend

            backend = make_backend(self.cfg, backend)
        self.backend, self.frame_source = backend, frame_source
        self.base = base or self.icfg.base_frame
        lc = self.icfg.locator
        self.mode = mode or lc.mode
        self.target = target or lc.target
        self.min_confidence = lc.min_confidence if min_confidence is None else float(min_confidence)
        self.last_frame: PerceptionFrame | None = None

    def known_classes(self) -> set[str]:
        """Class names this locator can map a query to (scene metadata, prompts, tabletop classes).

        Example:
            >>> sorted(PipelineTargetLocator("gt", PerceptionFrame.synthetic_example).known_classes())[:4]
            ['ball', 'block', 'box', 'button']
        """
        c = self.cfg
        return ({m.class_name for m in c.objects.values()} | set(c.learned.prompts) | set(c.tabletop.graspable_classes)
                | {c.tabletop.table_class})

    def resolve_class(self, query: str) -> str:
        """Class of a query: the query itself if it is a class, else the last class word in it, else the raw text
        (a ``GrounderBackend`` grounds raw text as is).

        Example:
            >>> loc = PipelineTargetLocator("gt", PerceptionFrame.synthetic_example)
            >>> loc.resolve_class("button"), loc.resolve_class("the red mug"), loc.resolve_class("a lamp")
            ('button', 'mug', 'a lamp')
        """
        known = self.known_classes()
        q = query.strip()
        if q in known:
            return q
        for w in reversed(re.findall(r"[a-z_]+", q.lower())):
            if w in known:
                return w
        return q

    def locate(self, query: str, skill: SkillSpec) -> TargetResult:
        """Find ``query`` in the next frame and return a target for ``skill`` (module doc); never raises for perception
        failures (a backend that cannot run at all -> NOT_FOUND with ``debug["error"]``).

        Example:
            >>> from agentic_humanoids.perception.interop.config import load_interop_config
            >>> loc = PipelineTargetLocator("oracle", PerceptionFrame.synthetic_example,
            ...                             load_perception_config(["localize.min_pixels=10"]))
            >>> any_ = load_interop_config().skill_spec("any")
            >>> loc.locate("button", any_).status.value, loc.locate("mug", any_).status.value
            ('ok', 'not_found')
            >>> few = load_perception_config(["localize.min_pixels=100"])        # the 36-px cap is too small
            >>> PipelineTargetLocator("oracle", PerceptionFrame.synthetic_example, few).locate("button", any_).status.value
            'no_depth'
        """
        t0 = time.perf_counter()
        frame = self.frame_source()
        self.last_frame = frame
        cls = self.resolve_class(query)
        mode = self.mode
        if mode == "auto":
            mode = "tabletop" if cls in self.cfg.tabletop.graspable_classes else "object"
        debug = {"base_frame": self.base, "backend": self.backend.describe(), "frame_id": frame.frame_id,
                 "class_name": cls, "mode": mode}
        stamp = float(frame.obs.stamp_s)
        try:
            if mode == "tabletop":
                r = self._tabletop(frame, query, cls, skill, debug, stamp)
            else:
                r = self._object(frame, query, cls, skill, debug, stamp)
        except AHError as exc:
            debug["error"] = exc.info.message
            r = TargetResult(status=TargetStatus.NOT_FOUND, skill=skill.name, query=query, stamp=stamp, debug=debug)
        r.debug["latency_ms"] = round(1000.0 * (time.perf_counter() - t0), 2)
        return r

    # ------------------------------------------------------------------ modes
    def _none(self, status: TargetStatus, query: str, skill: SkillSpec, debug: dict, stamp: float,
              errors: list[ErrorInfo]) -> TargetResult:
        debug["errors"] = [e.message for e in errors]
        return TargetResult(status=status, skill=skill.name, query=query, stamp=stamp, debug=debug)

    def _object(self, frame, query, cls, skill, debug, stamp) -> TargetResult:
        from agentic_humanoids.perception.backends.base import guard_warnings
        from agentic_humanoids.perception.backends.sensing import SensingBackend
        from agentic_humanoids.perception.localize import estimate_from_mask

        inv = pose_of_base(frame, self.base).inverse()
        errors: list[ErrorInfo] = []
        b = self.backend
        if not isinstance(b, SensingBackend):  # gt: privileged positions, no detection
            res = b.observe_detailed(frame, cls)
            objs = [o for o in res.objects.values() if cls in (o["class_name"], o["object_id"])]
            if not objs:
                return self._none(error_to_status(_fail(res.errors)), query, skill, debug, stamp, res.errors)
            o = objs[0]
            debug.update(object_id=o["object_id"], position_w=o["position_w"])
            return make_result(inv.apply(np.asarray(o["position_w"])), skill, query, float(o["confidence"]),
                               self.min_confidence, None, stamp, debug)
        timings: dict[str, float] = {}
        errors.extend(guard_warnings(frame, self.cfg))
        cands = b.candidates(frame, cls, errors, timings)
        if not cands:
            return self._none(error_to_status(_fail(errors)), query, skill, debug, stamp, errors)
        depth = b.depth_image(frame, timings)
        T_bw = frame.robot.robot_base_w().inverse()
        for c in sorted(cands, key=lambda c: (-float(c.score), -int(c.mask.sum()))):
            meta = self.cfg.meta_for(c.object_id, c.class_name)
            try:
                e = estimate_from_mask(c.mask, depth, frame.obs.K, frame.obs.T_world_cam, self.cfg.localize,
                                       c.object_id, c.class_name, T_base_world=T_bw,
                                       face_area_m2=meta.face_area_m2() if meta else None)
            except AHError as exc:
                errors.append(exc.info)
                continue
            debug.update(object_id=c.object_id, color_name=c.color_name, position_w=_r(e.position_w),
                         normal_base=_r(inv.rotate(e.normal_w)), n_points=e.n_points, mask_px=e.mask_px,
                         visible_fraction=round(e.visible_fraction, 3), truncated=e.truncated,
                         sources={"mask": c.mask_kind, "depth": b.depth_source},
                         warnings=[x.message for x in errors], timings_ms={k: round(v, 2) for k, v in timings.items()})
            return make_result(inv.apply(e.position_w), skill, query, float(c.score), self.min_confidence,
                               candidate_to_detection2d(c), stamp, debug)
        return self._none(error_to_status(_fail(errors)), query, skill, debug, stamp, errors)

    def _tabletop(self, frame, query, cls, skill, debug, stamp) -> TargetResult:
        from agentic_humanoids.perception.localize_tabletop import localize_tabletop

        inv = pose_of_base(frame, self.base).inverse()
        res = localize_tabletop(frame, self.cfg, self.backend)
        ts = sorted((t for t in res.targets.values() if cls in (t.class_name, t.object_id)), key=lambda t: t.object_id)
        if res.table is not None:
            debug["table_height_m"] = round(res.table.height_m, 5)
        if not ts:
            mine = [e for e in res.errors if cls in str((e.detail or {}).get("class", "")) + str(
                (e.detail or {}).get("object_id", ""))]
            return self._none(error_to_status(_fail(mine)), query, skill, debug, stamp, res.errors)
        t = ts[0]
        p = {"centroid": t.center_w, "side_grasp": t.grasp_point_w, "top_grasp": t.top_grasp_point_w}[self.target]
        dets = getattr(self.backend, "last_detections", {}).get(cls) or []
        conf = float(dets[0].score) if dets else 1.0
        debug.update(object_id=t.object_id, color_name=t.color_name, target=self.target, center_w=_r(t.center_w),
                     approach_dir_base=_r(inv.rotate(t.approach_dir_w)), height_m=round(t.height_m, 4),
                     reachable=t.reachable, n_points=t.n_points, truncated=t.truncated, sources=t.sources,
                     warnings=[e.message for e in res.errors], timings_ms={k: round(v, 2) for k, v in res.timings_ms.items()})
        return make_result(inv.apply(p), skill, query, conf, self.min_confidence, dets[0] if dets else None, stamp, debug)


class ComposedTargetLocator:
    """Their pipeline from Protocol components: ``FrameSource -> Grounder -> Lifter -> T_base_cam -> SkillSpec``.

    The best detection (first) is lifted; status rule as :class:`PipelineTargetLocator` (no detection -> NOT_FOUND,
    lifter None -> NO_DEPTH, score < ``min_confidence`` -> LOW_CONFIDENCE, outside bounds -> OUT_OF_DISTRIBUTION).

    Example (our HSV grounder + our lifter on the synthetic frame, world base):
        >>> from agentic_humanoids.perception.interop.grounders import HsvGrounder
        >>> from agentic_humanoids.perception.interop.lifter import MaskPlaneLifter
        >>> from agentic_humanoids.perception.interop.config import load_interop_config
        >>> loc = ComposedTargetLocator(SimFrameSource(PerceptionFrame.synthetic_example, "world"), HsvGrounder(),
        ...                             MaskPlaneLifter(min_pixels=10))
        >>> r = loc.locate("a red button", load_interop_config().skill_spec("any"))
        >>> r.status.value, (np.round(r.raw_base, 3) + 0.0).tolist(), r.detection.label
        ('ok', [0.99, 0.0, 1.0], 'red')
    """

    def __init__(self, frame_source, grounder, lifter, min_confidence: float = 0.10) -> None:
        self.frame_source, self.grounder, self.lifter = frame_source, grounder, lifter
        self.min_confidence = float(min_confidence)

    def locate(self, query: str, skill: SkillSpec) -> TargetResult:
        """See class doc.

        Example:
            >>> from agentic_humanoids.perception.interop.lifter import MaskPlaneLifter
            >>> from agentic_humanoids.perception.interop.config import load_interop_config
            >>> class NoneGrounder:
            ...     def ground(self, rgb, q): return []
            >>> ComposedTargetLocator(SimFrameSource(PerceptionFrame.synthetic_example), NoneGrounder(),
            ...                       MaskPlaneLifter()).locate("x", load_interop_config().skill_spec("any")).status.value
            'not_found'
        """
        f = self.frame_source.get_frame()
        dets = list(self.grounder.ground(f.rgb, query))
        debug: dict = {"camera_id": f.camera_id, "n_detections": len(dets)}
        if not dets:
            return TargetResult(status=TargetStatus.NOT_FOUND, skill=skill.name, query=query, stamp=f.stamp, debug=debug)
        d = dets[0]
        lp = self.lifter.lift(f, d)
        if lp is None:
            return TargetResult(status=TargetStatus.NO_DEPTH, skill=skill.name, query=query, confidence=float(d.score),
                                detection=d, stamp=f.stamp, debug=debug)
        T = np.asarray(f.T_base_cam, np.float64)
        raw = T[:3, :3] @ np.asarray(lp.p_cam, np.float64) + T[:3, 3]
        debug.update(num_valid_px=int(lp.num_valid_px), depth_m=round(float(lp.depth_m), 5),
                     depth_std_m=round(float(lp.depth_std_m), 5))
        return make_result(raw, skill, query, float(d.score), self.min_confidence, d, f.stamp, debug)
