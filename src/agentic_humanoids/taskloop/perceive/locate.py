"""The task loop's :class:`~agentic_humanoids.taskloop.interfaces.Perceiver` on the live head camera, in ``robot_base``.

:meth:`LivePerceiver.locate_rb` = the skill library's perception primitives (``real.ask`` service:
``detect`` -> ``segment`` -> ``deproject``, or ``locate(method=colour)`` for the colour retry, or Claude's own box
(``method=claude``, :mod:`.vlm_locate`) -> ``segment(box=...)`` -> ``deproject``; nothing object-specific, no HSV box
detector of the old press pipeline) on ONE fresh frame, then:

1. **Freshness**: the frame's arrival time (``received``, else its ``stamp`` string, else ``frame.unknown_time``) must be
   within ``perception.max_age_s`` of now; a stale frame is refused (:class:`NotFound`, never an answer from an old frame).
2. **Extrinsics from the CURRENT joints**: one state read (:class:`.state.LowstateReader`, or any ``StateReader``)
   within ``state.max_skew_s`` of the frame; camera = torso FK on the measured waist joints x the D435 mount
   (:mod:`.kinematics`), pelvis attitude from the IMU, soles at z = 0.
3. **Per candidate**: the mask's depth points -> ``robot_base`` (MAD outliers dropped); point = the object centre
   (``locate.point: centre``, the standoff rule's reference: front-face x percentile + half the depth, y / z mid-span;
   ``surface``: the ``deproject`` median); ``extents_m`` = percentile spans (depth along the approach per ``extents.depth_policy``: measured when
   the top face is seen, a capped width guess for a front-only view). Rejected (and listed in ``evidence``): no depth, too little valid depth, outside the workspace.
4. **R9 self-verification**: duplicates within ``merge_radius_m`` merged; the best and the second score, the number of
   candidates and the candidate list (score, point, measured extents, image box: C0 merges the ones whose 3D boxes
   overlap, ``perceive.verify.distinct_candidates``) go into :class:`TargetObs` (``second_score``, ``n_candidates``, ``evidence``) so
   the C0 gate (:mod:`.verify`) can tell a second DISTINCT object from a second detection of the same one; real doubt is
   resolved by the task loop itself (a fresh frame, the Claude-vision locate, another viewpoint), never by guessing.

:meth:`hypotheses` (explore step 1) hands Claude the current view (first look only, R10) + the explore history as text;
:meth:`visual_diff` (R10 CaP-X) is a short text diff of two remembered frames instead of a second image.

Example (synthetic 160x120 frame of a red 8 x 8 x 12 cm box centred at (0.45, -0.10, 0.81); colour grounder, no model,
no robot; the 5-95 % spans lose ~1 cm at this resolution):
    >>> import asyncio, numpy as np
    >>> from agentic_humanoids.real.ask import LocalPerception, grounder_for
    >>> from agentic_humanoids.taskloop.perceive.kinematics import BaseKinematics
    >>> from agentic_humanoids.taskloop.perceive.state import LowstateReader
    >>> from agentic_humanoids.taskloop.perceive.synthetic import Box, render_rgbd, table_scene
    >>> now = 100.0
    >>> scene = table_scene([Box(lo=(0.41, -0.14, 0.75), hi=(0.49, -0.06, 0.87))])
    >>> frame = render_rgbd(BaseKinematics(np.zeros(29), (0, 0, 0)), scene, stamp=now - 0.2)
    >>> p = LivePerceiver(LocalPerception(lambda: frame, grounder_for("hsv")),
    ...                   LowstateReader(lambda: {"q": np.zeros(29), "imu_rpy": [0, 0, 0], "stamp": now}), clock=lambda: now)
    >>> t = asyncio.run(p.locate_rb("red box")); t.kind, [round(v, 2) for v in t.point_rb], [round(v, 2) for v in t.extents_m]
    ('target', [0.45, -0.1, 0.82], [0.07, 0.08, 0.11])
    >>> t.n_candidates, t.is_ambiguous(0.35, 0.1)
    (1, False)
    >>> p.clock = lambda: now + 5.0; asyncio.run(p.locate_rb("red box")).reason
    'head-camera frame is 5.2 s old (max_age_s 2): refused'
"""

from __future__ import annotations

import io
import math
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from agentic_humanoids.taskloop.config import TaskloopConfig
from agentic_humanoids.taskloop.interfaces import ExploreStep, LocationHypothesis, NotFound, RobotStateObs, TargetObs
from agentic_humanoids.taskloop.perceive.config import PerceiveConfig
from agentic_humanoids.taskloop.perceive.kinematics import BaseKinematics, camera_config, cam_points_to_rb
from agentic_humanoids.taskloop.perceive.state import call_source

__all__ = ["LivePerceiver", "frame_time", "measure_object", "png_of"]

_DEPTH_SOURCES = {None: "sensor", "head_rgbd": "sensor", "sensor": "sensor"}


def frame_time(rgbd: dict[str, Any]) -> float | None:
    """Wall-clock arrival time of a frame: ``received`` (``real.head_camera``), else its ``stamp`` when it is a
    ``%Y%m%d_%H%M%S`` local-time string (1 s resolution, e.g. the UI server's ``/api/perception/frame``), else None.

    Example:
        >>> frame_time({"received": 12.5}), frame_time({"stamp": "synthetic"})
        (12.5, None)
        >>> s = time.strftime("%Y%m%d_%H%M%S", time.localtime(1e9)); frame_time({"stamp": s})
        1000000000.0
    """
    r = rgbd.get("received")
    if isinstance(r, (int, float)):
        return float(r)
    s = rgbd.get("stamp")
    if isinstance(s, str):
        try:
            return float(time.mktime(time.strptime(s, "%Y%m%d_%H%M%S")))
        except ValueError:
            return None
    return float(s) if isinstance(s, (int, float)) else None


def measure_object(rgbd: dict[str, Any], mask: np.ndarray, T_rb_cam: Any, pcfg: PerceiveConfig) -> dict[str, Any]:
    """The mask's depth points in ``robot_base``: ``n_points``, ``extents_m`` (depth along x per ``depth_policy``,
    width y, height z; None below ``min_points``), the visible x span and ``centre_rb`` = (front x percentile + half
    the depth, y / z mid-span). ``auto`` depth: the measured x span when the top face is seen (camera above the
    object's top) or the span is at least ``min_visible_depth_m``; only a front-only view guesses the depth as the
    width, capped at ``max_assumed_depth_m``.

    Example:
        >>> from agentic_humanoids.frames import Pose
        >>> K = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]]); d = np.full((100, 100), 1.0, np.float32)
        >>> m = np.zeros((100, 100), bool); m[40:60, 45:55] = True
        >>> T = Pose.from_matrix(np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 1.0], [0, 0, 0, 1]]))  # camera looking along +x
        >>> r = measure_object({"depth_m": d, "K": K}, m, T, PerceiveConfig()); r["n_points"], r["extents_m"], r["centre_rb"]
        (200, [0.09, 0.09, 0.171], [1.045, 0.0, 1.0])
    """
    depth, K = np.asarray(rgbd["depth_m"], float), np.asarray(rgbd["K"], float)
    ys, xs = np.nonzero(mask)
    z = depth[ys, xs]
    ok = np.isfinite(z) & (z > 0.05) & (z < 10.0)
    e = pcfg.extents
    out: dict[str, Any] = {"n_points": int(ok.sum()), "extents_m": None, "visible_x_span_m": None, "centre_rb": None}
    if ok.sum() < e.min_points:
        return out
    z, u, v = z[ok], xs[ok] + 0.5, ys[ok] + 0.5
    med = float(np.median(z))
    mad = float(np.median(np.abs(z - med))) or 1e-3
    keep = np.abs(z - med) <= e.mad_k * 1.4826 * mad
    z, u, v = z[keep], u[keep], v[keep]
    pts = cam_points_to_rb(np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1), T_rb_cam)
    lo, hi = np.percentile(pts, e.lo_pct, 0), np.percentile(pts, e.hi_pct, 0)
    sx, sy, sz = (float(s) for s in hi - lo)
    top_seen = float(np.asarray(T_rb_cam.pos)[2]) > float(hi[2])  # camera above the object's top: top face measured
    if e.depth_policy == "visible" or top_seen or sx >= e.min_visible_depth_m:
        dx = sx
    else:  # front-only view: the depth is unseen; assume it is as deep as wide, capped
        dx = min(max(sx, sy), e.max_assumed_depth_m)
    centre = [float(lo[0]) + dx / 2, float(lo[1] + hi[1]) / 2, float(lo[2] + hi[2]) / 2]  # front face + half the depth
    out |= {"n_points": int(len(pts)), "extents_m": [round(dx, 3), round(sy, 3), round(sz, 3)], "visible_x_span_m": round(sx, 3),
            "centre_rb": [round(c, 3) + 0.0 for c in centre]}  # fmt: skip
    return out


def png_of(rgb: np.ndarray, max_side: int = 640) -> bytes:
    """PNG bytes of an RGB image, downscaled to ``max_side`` (Claude's first look).

    Example:
        >>> png_of(np.zeros((480, 640, 3), np.uint8), 64)[:4]
        b'\\x89PNG'
    """
    from PIL import Image

    im = Image.fromarray(np.asarray(rgb, np.uint8))
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((max(1, int(im.size[0] * s)), max(1, int(im.size[1] * s))))
    b = io.BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()


@dataclass
class _Memo:
    """What one frame left behind for :meth:`LivePerceiver.visual_diff` (small; no full images kept)."""

    stamp: float
    grey: np.ndarray
    depth_med_m: float | None
    yaw_deg: float
    pelvis_h_m: float
    located: dict[str, str] = field(default_factory=dict)


def _r3(v: Any) -> tuple[float, float, float]:
    return (round(float(v[0]), 3) + 0.0, round(float(v[1]), 3) + 0.0, round(float(v[2]), 3) + 0.0)


class LivePerceiver:
    """:class:`~agentic_humanoids.taskloop.interfaces.Perceiver` (module docstring).

    ``service``: ``real.ask`` ``PerceptionService`` / ``LocalPerception`` / ``HttpPerception`` (the UI server's loaded
    models): ``snapshot() -> (frame_id, rgbd)``, ``call(frame_id, tool, args, overrides)``. ``state``: a StateReader.
    ``ranker``: :class:`.hypotheses.ClaudeHypothesisRanker` (or any object with ``rank``); None -> no hypotheses.
    ``vlm``: :class:`.vlm_locate.ClaudeBoxLocator` for ``method="claude"``; None -> that method is a NotFound.

    Example: see the module docstring.
    """

    def __init__(self, service: Any, state: Any, cfg: TaskloopConfig | None = None, pcfg: PerceiveConfig | None = None,
                 ranker: Any = None, clock: Callable[[], float] = time.time, run_dir: str | Path | None = None,
                 vlm: Any = None) -> None:  # fmt: skip
        self.service, self.state, self.ranker, self.clock = service, state, ranker, clock
        self.vlm = vlm  # .vlm_locate.ClaudeBoxLocator (or any object with locate(rgb, phrase)); None: no method claude
        self.run_dir = Path(run_dir) if run_dir else None  # the located frame is saved under it (chat picture)
        self.cfg, self.pcfg = cfg or TaskloopConfig(), pcfg or PerceiveConfig()
        c = self.pcfg.camera
        self.cam_cfg = camera_config(c.mount, c.pitch_correction_deg, c.mount_offset_m)
        self.frames: OrderedDict[str, _Memo] = OrderedDict()
        self.looked: set[str] = set()  # phrases Claude has seen an image for (R10: text afterwards)
        self.last_frame_id: str | None = None
        self.last_note = ""

    # ------------------------------------------------------------------------------------------- helpers
    def _kin(self, s: RobotStateObs) -> BaseKinematics:
        return BaseKinematics(s.q, s.imu_rpy_rad, self.cam_cfg, self.pcfg.state.palm_from)

    def _remember(self, fid: str, rgbd: dict[str, Any], t: float, s: RobotStateObs, kin: BaseKinematics) -> None:
        st = self.pcfg.visual_diff.downsample
        rgb = np.asarray(rgbd["rgb"], np.float32)[::st, ::st]
        d = np.asarray(rgbd["depth_m"], float)
        valid = d[(d > 0.05) & np.isfinite(d)]
        self.frames[fid] = _Memo(stamp=t, grey=rgb.mean(-1), depth_med_m=float(np.median(valid)) if valid.size else None,
                                 yaw_deg=math.degrees(s.imu_rpy_rad[2]), pelvis_h_m=kin.pelvis_height_m)  # fmt: skip
        while len(self.frames) > self.pcfg.visual_diff.keep_frames:
            self.frames.popitem(last=False)
        self.last_frame_id = fid

    def _save_frame(self, fid: str, rgbd: dict[str, Any]) -> str | None:
        """The frame as ``perception/<fid>.jpg`` under ``run_dir`` (the chat's picture of this locate); its path relative
        to ``run_dir``, or None (no ``run_dir`` / no rgb / write error: the locate goes on without a picture).

        Example:
            >>> import tempfile
            >>> p = LivePerceiver(None, None, run_dir=tempfile.mkdtemp())
            >>> p._save_frame("f/1", {"rgb": np.zeros((4, 6, 3), np.uint8)}), LivePerceiver(None, None)._save_frame("f", {})
            ('perception/f_1.jpg', None)
        """
        if self.run_dir is None or rgbd.get("rgb") is None:
            return None
        rel = "perception/" + "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(fid)) + ".jpg"
        try:
            from PIL import Image

            (self.run_dir / "perception").mkdir(parents=True, exist_ok=True)
            out = self.run_dir / rel
            if not out.exists():
                Image.fromarray(np.asarray(rgbd["rgb"], np.uint8)).save(out, format="JPEG", quality=85)
        except Exception:  # noqa: BLE001 - a picture for the UI only; never fails the locate
            return None
        return rel

    async def _call(self, fid: str, tool: str, args: dict[str, Any], overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        from agentic_humanoids.real.robot_link import in_daemon_thread

        return await in_daemon_thread(self.service.call, fid, tool, args, overrides)

    async def _rows(self, fid: str, phrase: str, method: str, thr: float) -> tuple[list[dict[str, Any]], str]:
        """Detections with their mask and camera point: ``detect`` -> ``segment`` -> ``deproject`` (``detect``), or
        ``locate(method=colour)``. Returns (rows, error)."""
        n = self.pcfg.locate.max_n
        if method == "colour":
            r = await self._call(fid, "locate", {"phrase": phrase, "max_n": n, "method": "colour"})
            if "error" in r:
                return [], str(r["error"])
            masks = r.get("_masks") or {}
            return [d | {"_mask": masks.get(d.get("mask_id"))} for d in r.get("detections", []) if float(d.get("score", 0)) >= thr], ""
        det = await self._call(fid, "detect", {"phrase": phrase, "max_n": n}, {"min_score": round(thr, 4)})
        if "error" in det:
            return [], str(det["error"])
        rows = []
        for d in det.get("detections", []):
            s = await self._call(fid, "segment", {"det_id": d["det_id"]})
            if "error" in s:
                rows.append(d | {"_error": s["error"]})
                continue
            p = await self._call(fid, "deproject", {"mask_id": s["mask_id"]})
            rows.append(d | {"mask_id": s["mask_id"], "_mask": (s.get("_masks") or {}).get(s["mask_id"]),
                             **{k: p.get(k) for k in ("xyz_cam_m", "distance_m", "depth_valid_frac")}})  # fmt: skip
        return rows, ""

    async def _claude_rows(self, fid: str, rgbd: dict[str, Any], phrase: str) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
        """``method="claude"``: ONE Claude call for a box (:mod:`.vlm_locate`, within ``vlm_locate.timeout_s``), the
        detector's boxes on the same frame for comparison (``detect`` at ``perception.vlm_compare_min_score``; no
        segment), then ``segment(box=...)`` -> ``deproject`` on Claude's box. A service that refuses the box prompt
        (an older perception server) -> the inner ``vlm_locate.local_inner_crop`` of the box is the mask, deprojected
        here from the frame's own depth. Returns (rows, error, info for the evidence: Claude's reply + ``owl`` boxes)."""
        import asyncio

        from agentic_humanoids.real.robot_link import in_daemon_thread

        vc = self.pcfg.vlm_locate
        try:
            res = await asyncio.wait_for(in_daemon_thread(self.vlm.locate, rgbd["rgb"], phrase), timeout=vc.timeout_s)
        except asyncio.TimeoutError:
            return [], f"Claude box: no reply within {vc.timeout_s:g} s (vlm_locate.timeout_s)", {"error": "timeout"}
        except Exception as e:  # noqa: BLE001 - a NotFound with the reason, never an exception
            return [], f"Claude box failed: {type(e).__name__}: {e}"[:200], {"error": f"{type(e).__name__}: {e}"[:200]}
        info: dict[str, Any] = {k: res.get(k) for k in ("visible", "box", "point", "confidence", "score", "reason", "latency_s",
                                                         "model", "error")}  # fmt: skip
        det = await self._call(fid, "detect", {"phrase": phrase, "max_n": self.pcfg.locate.max_n},
                               {"min_score": round(self.cfg.perception.vlm_compare_min_score, 4)})  # fmt: skip
        info["owl"] = [{"box": [float(v) for v in d["box"]], "score": round(float(d.get("score") or 0.0), 3)}
                       for d in det.get("detections", []) if isinstance(d.get("box"), (list, tuple))]  # fmt: skip
        if res.get("error"):
            return [], f"Claude box: {res['error']}"[:200], info
        if not res.get("visible") or res.get("box") is None:
            return [], f"Claude: not visible ({res.get('reason') or 'no reason given'})"[:300], info
        box = info["box"] = [float(v) for v in res["box"]]
        if info.get("point") is not None:
            info["point"] = [float(v) for v in info["point"]]
        s = await self._call(fid, "segment", {"box": box})
        mask = None if "error" in s else (s.get("_masks") or {}).get(s.get("mask_id"))
        if mask is not None:
            p = await self._call(fid, "deproject", {"mask_id": s["mask_id"]})
            how = str(s.get("method", "SAM"))
        else:
            from agentic_humanoids.perception.backends.sensing import box_inner_mask
            from agentic_humanoids.real.ask import measure

            mask = np.asarray(box_inner_mask(np.asarray(rgbd["depth_m"]).shape[:2], box, vc.local_inner_crop), bool)
            p = await in_daemon_thread(measure, rgbd, mask, self.pcfg.extents.mad_k)
            how = f"inner box, local ({str(s.get('error', 'no mask'))[:80]})"
        info["mask_method"] = how
        row = {"det_id": "claude", "box": box, "score": float(res.get("score") or 0.0), "_mask": mask, "source": "claude",
               **{k: p.get(k) for k in ("xyz_cam_m", "distance_m", "depth_valid_frac")}}  # fmt: skip
        if "error" in p:
            row["_error"] = f"deproject: {p['error']}"
        return [row], "", info

    def _candidate(self, row: dict[str, Any], rgbd: dict[str, Any], kin: BaseKinematics) -> tuple[dict[str, Any] | None, str]:
        lc = self.pcfg.locate
        sc = float(row.get("score", 0.0))
        tag = f"{row.get('det_id', row.get('mask_id', '?'))} score {sc:.2f}"
        if row.get("_error"):
            return None, f"{tag}: {row['_error']}"[:120]
        if row.get("xyz_cam_m") is None or row.get("_mask") is None:
            return None, f"{tag}: no depth point"
        if float(row.get("depth_valid_frac") or 0.0) < lc.min_depth_valid_frac:
            return None, f"{tag}: valid depth {row.get('depth_valid_frac')} < {lc.min_depth_valid_frac}"
        T = kin.camera_pose()
        surf = cam_points_to_rb([row["xyz_cam_m"]], T)[0]
        m = measure_object(rgbd, np.asarray(row["_mask"], bool), T, self.pcfg)
        pt = np.asarray(m["centre_rb"], float) if lc.point == "centre" and m["centre_rb"] is not None else surf.copy()
        for ax, v, (lo, hi) in zip("xyz", pt, (lc.workspace_x_m, lc.workspace_y_m, lc.workspace_z_m)):
            if not lo <= v <= hi:
                return None, f"{tag}: {ax} {v:.2f} m outside the workspace [{lo:g}, {hi:g}] (depth error?)"
        return {"score": sc, "point_rb": _r3(pt), "surface_rb": _r3(surf), "extents_m": m["extents_m"], "n_points": m["n_points"],
                "box": row.get("box"), "distance_m": row.get("distance_m"), "depth_valid_frac": row.get("depth_valid_frac"),
                "mask_px": int(np.asarray(row["_mask"], bool).sum())}, ""  # fmt: skip

    # ------------------------------------------------------------------------------------------- Perceiver
    async def locate_rb(self, phrase: str, method: str | None = None, depth_source: str | None = None,
                        min_score: float | None = None) -> TargetObs | NotFound:  # fmt: skip
        """Locate ``phrase`` on one fresh frame, in ``robot_base`` (module docstring). ``method``: ``detect`` (default),
        ``colour``, or ``claude`` (Claude's own box -> SAM -> the same 3D path; :meth:`_claude_rows`; its score is the
        ``vlm_locate.scores`` value of Claude's label and is returned even below the threshold, so the C0 gate asks the
        user on ``unsure``; the detector's boxes on the same frame and their IoU with Claude's box go into
        ``evidence``: ``vlm_iou``, ``vlm_disagree`` when below ``perception.vlm_disagree_iou``); ``min_score``: the
        acceptance threshold (default ``perception.min_confidence``; explore step 0 lowers it).

        Example (Claude's box on the synthetic frame of the module docstring; a scripted Claude):
            >>> import asyncio
            >>> from agentic_humanoids.real.ask import LocalPerception, grounder_for
            >>> from agentic_humanoids.taskloop.perceive.state import LowstateReader
            >>> from agentic_humanoids.taskloop.perceive.synthetic import Box, render_rgbd, table_scene
            >>> scene = table_scene([Box(lo=(0.41, -0.14, 0.75), hi=(0.49, -0.06, 0.87))])
            >>> f = render_rgbd(BaseKinematics(np.zeros(29), (0, 0, 0)), scene, stamp=99.8)
            >>> ys, xs = np.nonzero((f["rgb"][..., 0] == 200) & (f["rgb"][..., 1] == 30))
            >>> class C:
            ...     def locate(self, rgb, phrase):
            ...         return {"visible": True, "box": [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], "confidence": "likely",
            ...                 "score": 0.3, "reason": "red box on the table"}
            >>> p = LivePerceiver(LocalPerception(lambda: f, grounder_for("hsv")),
            ...                   LowstateReader(lambda: {"q": np.zeros(29), "imu_rpy": [0, 0, 0], "stamp": 100.0}), clock=lambda: 100.0, vlm=C())
            >>> t = asyncio.run(p.locate_rb("red box", method="claude")); t.method, t.confidence
            ('claude(box)+segment+deproject', 0.3)
            >>> [round(v, 2) for v in t.point_rb]  # true centre (0.45, -0.10, 0.81); no SAM here: the box's inner half is the mask
            [0.42, -0.09, 0.84]
            >>> t.evidence["claude"]["reason"], t.evidence["vlm_iou"] > 0.8, t.evidence["vlm_disagree"]
            ('red box on the table', True, False)
        """
        from agentic_humanoids.real.robot_link import in_daemon_thread

        m = method or "detect"
        tried = [f"{m}{'' if min_score is None else f'@{min_score:g}'}"]
        if m not in ("detect", "auto", "colour", "claude"):
            return NotFound(phrase=phrase, reason=f"unknown method {m!r} (detect | colour | claude)", tried=tried)
        if m == "claude" and self.vlm is None:
            return NotFound(phrase=phrase, reason="method claude: no Claude box locator configured (no LLM backend)", tried=tried)
        if depth_source not in _DEPTH_SOURCES:
            return NotFound(phrase=phrase, reason=f"unknown depth_source {depth_source!r} (head_rgbd)", tried=tried)
        fid, rgbd = await in_daemon_thread(self.service.snapshot)
        if rgbd is None or fid is None:
            why = getattr(self.service, "error", None) or "no live head-camera frame"
            return NotFound(phrase=phrase, reason=f"no frame: {why}"[:200], tried=tried)
        now, t = self.clock(), frame_time(rgbd)
        if t is None:
            if self.pcfg.frame.unknown_time == "refuse":
                return NotFound(phrase=phrase, reason="frame has no arrival time (frame.unknown_time refuse)", tried=tried, frame_id=fid)
            t = now
        age = now - t
        if age < -self.pcfg.frame.max_future_s:
            return NotFound(phrase=phrase, reason=f"head-camera frame is stamped {-age:.1f} s in the future (max_future_s "
                            f"{self.pcfg.frame.max_future_s:g}; clock skew): refused", tried=tried, frame_id=fid)  # fmt: skip
        if age > self.cfg.perception.max_age_s:
            return NotFound(phrase=phrase, reason=f"head-camera frame is {age:.1f} s old (max_age_s {self.cfg.perception.max_age_s:g}): refused",
                            tried=tried, frame_id=fid)  # fmt: skip
        try:
            s = await self.state.read()
        except Exception as e:  # noqa: BLE001 - a failed joint read means no robot_base placement, reported
            return NotFound(phrase=phrase, reason=f"joint state unavailable: {type(e).__name__}: {e}"[:200], tried=tried, frame_id=fid)
        skew = abs(s.stamp - t)
        if skew > self.pcfg.state.max_skew_s:
            return NotFound(phrase=phrase, reason=f"joint state {skew:.1f} s away from the frame (max_skew_s {self.pcfg.state.max_skew_s:g})",
                            tried=tried, frame_id=fid)  # fmt: skip
        if skew > 0.25 and s.dq is not None and max((abs(v) for v in s.dq), default=0.0) > self.pcfg.state.still_max_dq_rad_s:
            mx = max(abs(v) for v in s.dq)
            return NotFound(phrase=phrase, reason=f"robot moving (|dq| {mx:.2f} > still_max_dq_rad_s {self.pcfg.state.still_max_dq_rad_s:g}) "
                            f"and the joint state is {skew:.2f} s away from the frame", tried=tried, frame_id=fid)  # fmt: skip
        kin = await in_daemon_thread(self._kin, s)
        self._remember(fid, rgbd, t, s, kin)
        accept = float(min_score if min_score is not None else self.cfg.perception.min_confidence)
        info: dict[str, Any] = {}
        if m == "claude":
            rows, err, info = await self._claude_rows(fid, rgbd, phrase)
        else:
            rows, err = await self._rows(fid, phrase, "colour" if m == "colour" else "detect", min(accept, self.pcfg.locate.candidate_min_score))
        if err and m != "claude":
            self.frames[fid].located[phrase] = "error"
            return NotFound(phrase=phrase, reason=f"perception error: {err}"[:200], tried=tried, frame_id=fid)
        cands, rejected, dets = [], [], []
        for row in sorted(rows, key=lambda r: -float(r.get("score", 0))):
            c, why = await in_daemon_thread(self._candidate, row, rgbd, kin)
            (cands.append(c) if c else rejected.append(why))
            if isinstance(row.get("box"), (list, tuple)) and len(row["box"]) == 4:  # every box, kept or why not (chat)
                dets.append({"box": [float(v) for v in row["box"]], "score": round(float(row.get("score", 0)), 3),
                             "kept": c is not None, "why": "" if c else why, **({"source": row["source"]} if row.get("source") else {})})  # fmt: skip
        shown: dict[str, Any] = {"detections": dets[:8], "threshold": accept}
        if m == "claude":  # Claude's box first, then the detector's boxes on the same frame (compared, not used)
            owl = info.pop("owl", [])
            shown["detections"] = dets[:1] + [{"box": o["box"], "score": o["score"], "kept": False, "why": "detector box (compared, not used)",
                                               "source": "detector"} for o in owl[:7]]  # fmt: skip
            shown["claude"] = {k: v for k, v in info.items() if v is not None}
            if info.get("box") is not None:
                rival = max((o for o in owl if o["score"] >= self.cfg.perception.vlm_compare_min_score), key=lambda o: o["score"], default=None)
                if rival is not None:
                    from agentic_humanoids.taskloop.perceive.vlm_locate import box_iou

                    iou = box_iou(info["box"], rival["box"])
                    shown |= {"vlm_iou": iou, "detector_box": rival["box"], "detector_score": rival["score"],
                              "vlm_disagree": iou < self.cfg.perception.vlm_disagree_iou}  # fmt: skip
                else:
                    shown |= {"vlm_iou": None, "vlm_disagree": False}
            if info.get("point") is not None:
                shown["uv"] = info["point"]
        img = await in_daemon_thread(self._save_frame, fid, rgbd)
        if img:
            shown["image"] = img
        if err:  # method claude: not visible / no reply / bad box
            self.frames[fid].located[phrase] = "not found (claude)"
            return NotFound(phrase=phrase, reason=err[:300], tried=tried, frame_id=fid, evidence=shown,
                            best_score=max((o["score"] for o in shown["detections"]), default=None))  # fmt: skip
        kept: list[dict[str, Any]] = []
        for c in cands:
            if all(math.dist(c["point_rb"], k["point_rb"]) > self.pcfg.locate.merge_radius_m for k in kept):
                kept.append(c)
        best_any = max((float(r.get("score", 0)) for r in rows), default=None)
        if m == "claude":
            accept = 0.0  # Claude's label score is returned as is: C0 (min_confidence) decides, and asks on unsure
        if not kept or kept[0]["score"] < accept:
            why = (f"best candidate score {kept[0]['score']:.2f} < {accept:g}" if kept else
                   f"no usable detection ({len(rows)} detections, {len(rejected)} rejected)")  # fmt: skip
            self.frames[fid].located[phrase] = "not found"
            return NotFound(phrase=phrase, reason=(why + ("; " + "; ".join(rejected[:2]) if rejected else ""))[:300], tried=tried,
                            best_score=None if best_any is None else round(best_any, 3), frame_id=fid, evidence=shown)  # fmt: skip
        b = kept[0]
        second = kept[1]["score"] if len(kept) > 1 else None
        obs = TargetObs(phrase=phrase, point_rb=b["point_rb"], extents_m=None if b["extents_m"] is None else tuple(b["extents_m"]),
                        confidence=round(b["score"], 3), second_score=None if second is None else round(second, 3), n_candidates=len(kept),
                        frame_id=fid, stamp=t, method={"colour": "locate(colour)+deproject",
                                                       "claude": "claude(box)+segment+deproject"}.get(m, "detect+segment+deproject"),
                        depth_source=depth_source or "head_rgbd",
                        evidence={"box": b["box"], "mask_px": b["mask_px"], "depth_valid_frac": b["depth_valid_frac"],
                                  "distance_m": b["distance_m"], "surface_rb": b["surface_rb"], "n_points": b["n_points"],
                                  "candidates": [{"score": round(k["score"], 3), "point_rb": k["point_rb"], "extents_m": k["extents_m"],
                                                  "box": k["box"]} for k in kept[:5]],
                                  "rejected": rejected[:5], "frame_age_s": round(age, 2), "state_skew_s": round(skew, 2),
                                  "pelvis_height_m": round(kin.pelvis_height_m, 3), "camera_rb": _r3(kin.camera_pose().pos),
                                  "point": self.pcfg.locate.point, **shown})  # fmt: skip
        amb = obs.is_ambiguous(self.cfg.perception.min_confidence, self.cfg.perception.ambiguity_margin)
        obs.evidence["ambiguous"] = amb
        p = obs.point_rb
        self.frames[fid].located[phrase] = (f"seen {obs.confidence:.2f} at ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})"
                                            + (f", {len(kept)} candidates" if len(kept) > 1 else ""))  # fmt: skip
        return obs

    async def hypotheses(self, phrase: str, history: list[ExploreStep]) -> list[LocationHypothesis]:
        """Explore step 1: Claude ranks where ``phrase`` likely is, from the current view (an image on the first look
        for this phrase only, R10) and the explore history as text. Without a ranker: [] (``last_note`` says why).

        Example:
            >>> import asyncio
            >>> p = LivePerceiver(None, None); asyncio.run(p.hypotheses("cup", [])), p.last_note
            ([], 'no hypothesis ranker configured')
        """
        from agentic_humanoids.real.robot_link import in_daemon_thread

        if self.ranker is None:
            self.last_note = "no hypothesis ranker configured"
            return []
        png = None
        if phrase not in self.looked or self.cfg.context.images_after_first_look:
            fid, rgbd = await in_daemon_thread(self.service.snapshot)
            if rgbd is not None:
                png = png_of(rgbd["rgb"], self.pcfg.hypotheses.image_max_side_px)
                self.looked.add(phrase)
        hist = history[-self.pcfg.hypotheses.max_history_steps :] if self.pcfg.hypotheses.max_history_steps else []
        return list(await call_source(lambda: self.ranker.rank(phrase, png, hist, self.cfg)))

    async def visual_diff(self, before_frame_id: str | None, after_frame_id: str) -> str:
        """R10: what changed between two remembered frames, as one short line (view change, depth, IMU yaw, pelvis
        height, what each locate found).

        Example:
            >>> import asyncio
            >>> p = LivePerceiver(None, None)
            >>> p.frames["a"] = _Memo(0.0, np.zeros((4, 4)), 1.8, 0.0, 0.79, {"cup": "not found"})
            >>> p.frames["b"] = _Memo(1.0, np.full((4, 4), 80.0), 1.1, 31.0, 0.79, {"cup": "seen 0.62 at (0.45, 0.12, 0.80)"})
            >>> asyncio.run(p.visual_diff("a", "b"))
            'view changed 100% of pixels; median depth 1.80 -> 1.10 m; turned +31 deg (IMU yaw); cup: not found -> seen 0.62 at (0.45, 0.12, 0.80)'
            >>> asyncio.run(p.visual_diff(None, "zz"))
            'frame zz not remembered'
        """
        b, a = self.frames.get(before_frame_id or ""), self.frames.get(after_frame_id)
        if a is None:
            return f"frame {after_frame_id} not remembered"
        dep = lambda m: "no depth" if m.depth_med_m is None else f"{m.depth_med_m:.2f}"  # noqa: E731
        if b is None:
            seen = "; ".join(f"{k}: {v}" for k, v in a.located.items())
            return f"first view: median depth {dep(a)} m, pelvis {a.pelvis_h_m:.2f} m" + (f"; {seen}" if seen else "")
        parts = []
        if a.grey.shape == b.grey.shape:
            ch = float((np.abs(a.grey - b.grey) > self.pcfg.visual_diff.pixel_change).mean())
            parts.append(f"view changed {100 * ch:.0f}% of pixels")
        parts.append(f"median depth {dep(b)} -> {dep(a)} m")
        dy = (a.yaw_deg - b.yaw_deg + 180.0) % 360.0 - 180.0
        if abs(dy) >= 1.0:
            parts.append(f"turned {dy:+.0f} deg (IMU yaw)")
        dh = a.pelvis_h_m - b.pelvis_h_m
        if abs(dh) >= 0.01:
            parts.append(f"pelvis {100 * dh:+.0f} cm")
        for k in sorted(set(a.located) | set(b.located)):
            parts.append(f"{k}: {b.located.get(k, 'not looked')} -> {a.located.get(k, 'not looked')}")
        return "; ".join(parts)
