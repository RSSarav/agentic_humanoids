"""Perception questions on the live head camera ("can you see the bottle?") through primitive perception tools.

No motion, no plan, no sim gate: the live UI (``python -m agentic_humanoids.ui --real``) sends each typed line to
``scripts/real/ui_run.py``, which grabs one head-camera frame and lets Claude call **perception primitives** on it, one
per turn, until it answers (or says the line is an action: then the normal plan -> API-1 -> sim gate -> approval path
runs). The primitives are entries of the skill library (texts, arguments, defaults: ``library/perception.yaml``; the
tool list Claude sees: ``library.tools.ask_tool_specs``; each call goes through ``library.registry.call_entry`` to the
real backends of ``real.library_backends``, which wrap :class:`Primitives`; nothing object-specific):

* ``detect(phrase, max_n)`` - open-vocabulary boxes + scores (OWLv2 / Grounding DINO; ``configs/perception.yaml``
  ``learned``) -> det ids;
* ``segment(det_id | box)`` - SAM 2.1 mask prompted with the detection's box, or with a given ``[x0, y0, x1, y1]``
  box (e.g. Claude's own box: ``taskloop.perceive.vlm_locate``) (inner box when SAM returns a fragment) -> mask id;
* ``deproject(mask_id)`` - 3D point from the D435i's aligned depth (camera frame), distance, valid-depth fraction;
* ``colour_of(mask_id)`` - dominant colour name of the mask;
* ``locate(phrase, max_n, method, depth_source)`` - the composition of the four; on a retry Claude may switch
  ``method`` (auto / detect_segment / colour: the real robot's colour grounder, :func:`real_colour_grounder`) and
  ``depth_source`` (sensor / mono).

Claude may also override a tool's bounded thresholds for one call (decision (b)): ``"overrides": {"min_score": 0.05}``
in its step (``detect.min_score``, ``segment.min_mask_box_frac``, ``deproject.mad_k``; the bounds are the entries'
``minimum`` / ``maximum``, refused outside them).

Every result carries ``_provenance`` (library + entry version, resolved-parameter hash, git sha, model ids); the
question loop moves it out of what Claude sees into the call record and the ``tool_call_result`` data.

Each call is one ``tool_call_start`` -> ``sensor_call`` (the frame with its boxes / masks / 3D labels, or the values)
-> ``tool_call_result`` in the chat; Claude's reasoning and answer are ``agent_text``. The models live in the UI server
process (:class:`PerceptionService`, loaded once at server start), reached over ``/api/perception/*``
(:class:`HttpPerception`); :class:`LocalPerception` runs the same in-process (dry run, tests).

Example (synthetic frame, colour grounder, the keyword stand-in for Claude; no model, no robot):
    >>> import tempfile
    >>> from agentic_humanoids.common.events import EventEmitter
    >>> svc = LocalPerception(lambda: synthetic_rgbd(), grounder_for("hsv"))
    >>> d = tempfile.mkdtemp(); em = EventEmitter.for_run(d, "ask")
    >>> r = answer_question("can you see the red box?", svc, KeywordAsker(), em, d)
    >>> r["intent"], [c["tool"] for c in r["calls"]], r["answer"]
    ('question', ['locate'], 'Yes, I see the red box about 0.7 m from the camera (score 1.0).')
    >>> evs = [json.loads(x) for x in open(d + "/events.jsonl")]
    >>> [e["kind"] for e in evs if e["kind"] in ("sensor_call", "tool_call_result")]
    ['tool_call_result', 'sensor_call', 'tool_call_result']
"""

from __future__ import annotations

import base64
import io
import json
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

import numpy as np

__all__ = ["STEP_SCHEMA", "load_tool_specs", "synthetic_rgbd", "frame_from_rgbd", "grounder_for", "real_colour_grounder",
           "models_of", "Primitives", "measure",
           "PerceptionService", "LocalPerception", "HttpPerception", "KeywordAsker", "ClaudeAsker", "answer_question",
           "encode_mask", "decode_mask"]  # fmt: skip

STEP_SCHEMA = {"type": "object", "properties": {
    "tool": {"type": "string"}, "arguments": {"type": "object"}, "overrides": {"type": "object"}, "answer": {"type": "string"},
    "reasoning": {"type": "string"}}, "required": ["tool"]}  # fmt: skip
SYSTEM = (
    "You are a Unitree G1 humanoid robot. The image is your head camera right now (the user sees it too). Answer the "
    "user's question about what you see by calling perception tools on this frame, one per reply, then answer. Reply "
    "with ONE JSON object: {\"tool\": \"<tool>\", \"arguments\": {...}, \"reasoning\": \"<one sentence>\"}; to answer: "
    "{\"tool\": \"answer\", \"answer\": \"<1-3 plain sentences>\"}. If the message asks you to DO something (move, touch, "
    "press, pick, wave, walk...) and is not a question about the scene, reply {\"tool\": \"plan_action\", \"reasoning\": "
    "\"...\"}. A tool's listed thresholds may be changed for one call with \"overrides\": {name: value} inside their "
    "bounds (e.g. a lower detect min_score after a call found nothing). Report distances in metres from the camera; say when a detection is weak (score < 0.3) or has no depth; "
    "never invent coordinates, they come only from the tools.")  # fmt: skip


def load_tool_specs(path: str | Path | None = None) -> dict[str, Any]:
    """The question tools: ``{"max_steps", "defaults", "tools" {name: {description, arguments, required}}}`` derived
    from the skill library (``library.tools.ask_tool_specs``: ``library/perception.yaml`` ``ask`` + entries, real
    backend). ``path``: a YAML file of that shape instead (tests, experiments).

    Example:
        >>> s = load_tool_specs(); sorted(s["tools"]), s["defaults"]["max_n"]
        (['colour_of', 'deproject', 'detect', 'locate', 'segment'], 3)
    """
    if path is not None:
        import yaml

        return yaml.safe_load(Path(path).read_text())
    from agentic_humanoids.library.tools import ask_tool_specs

    return ask_tool_specs(backend="real")


def synthetic_rgbd(w: int = 160, h: int = 120) -> dict[str, Any]:
    """A small frame for dry runs and tests: a grey table at 0.8 m with a red box at the centre (0.7 m).

    Example:
        >>> f = synthetic_rgbd(); f["rgb"].shape, round(float(f["depth_m"][60, 80]), 2), f["source"]
        ((120, 160, 3), 0.7, 'synthetic')
    """
    rgb = np.full((h, w, 3), 170, np.uint8)
    depth = np.full((h, w), 0.8, np.float32)
    rgb[h // 2 - 12 : h // 2 + 12, w // 2 - 16 : w // 2 + 16] = (200, 30, 25)
    depth[h // 2 - 12 : h // 2 + 12, w // 2 - 16 : w // 2 + 16] = 0.7
    f = 0.5 * w / np.tan(np.radians(34.5))
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    return {"rgb": rgb, "depth_m": depth, "K": K, "width": w, "height": h, "stamp": "synthetic", "source": "synthetic"}


def frame_from_rgbd(rgbd: dict[str, Any], frame_id: str = "live") -> Any:
    """``PerceptionFrame`` of one head-camera frame with the camera frame as "world" (identity extrinsics).

    Example:
        >>> fr = frame_from_rgbd(synthetic_rgbd()); fr.obs.rgb.shape, fr.obs.T_world_cam.pos.tolist(), fr.source
        ((120, 160, 3), [0.0, 0.0, 0.0], 'synthetic')
    """
    from agentic_humanoids.frames import Pose
    from agentic_humanoids.perception.types import PerceptionFrame, RobotState
    from agentic_humanoids.schemas.scene import SceneObservation

    d = np.asarray(rgbd["depth_m"], np.float32)
    obs = SceneObservation(stamp_s=time.time(), depth=d, instance_ids=np.zeros(d.shape, np.int32), K=np.asarray(rgbd["K"], float),
                           rgb=np.asarray(rgbd["rgb"], np.uint8), T_world_cam=Pose(), T_robot_base_cam=Pose())  # fmt: skip
    return PerceptionFrame(obs=obs, robot=RobotState(Pose(), np.zeros(29)), gt_objects=[], labels={},
                           source=str(rgbd.get("source", "rs_stream")), frame_id=frame_id)  # fmt: skip


def grounder_for(kind: str, *, offline: bool = True, device: str | None = None) -> Any:
    """The detector behind ``detect`` / ``segment``: ``hsv`` (colour masks, no model; dry runs), ``owlv2`` or
    ``grounding_dino`` (+ SAM 2.1 when ``configs/perception.yaml`` ``learned.use_sam``). Nothing is loaded here.

    Example:
        >>> grounder_for("hsv").name, grounder_for("owlv2", offline=False).name
        ('hsv', 'owlv2+sam')
    """
    from agentic_humanoids.perception.config import load_perception_config
    from agentic_humanoids.perception.interop.grounders import HsvGrounder, OpenVocabGrounder

    cfg = load_perception_config()
    if kind == "hsv":
        return HsvGrounder.from_config(cfg)
    lc = cfg.learned
    kw: dict[str, Any] = {"kind": kind, "model_id": lc.owlv2_model if kind == "owlv2" else lc.grounding_dino_model, "offline": offline}
    if device:
        kw["device"] = device
    return OpenVocabGrounder.from_config(cfg, **kw)


def real_colour_grounder(cfg: Any = None) -> Any:
    """The colour grounder of the real robot (``locate(method=colour)`` retries): ``real.runtime.union_grounder`` of
    ``configs/real/g1_real.yaml`` (its ``interop_overrides``, e.g. ``hsv.min_sat=0.40`` that keeps the wooden table out,
    and its ``objects`` colours such as ``box: red+orange``), not the sim thresholds of :func:`grounder_for` ``hsv``.

    Example:
        >>> g = real_colour_grounder(); g.name, g.min_sat, g.min_area_px, g.class_colors["box"]
        ('hsv', 0.4, 200, 'red')
    """
    from agentic_humanoids.real.config import load_real_config
    from agentic_humanoids.real.runtime import union_grounder

    return union_grounder(cfg or load_real_config())


def models_of(g: Any) -> Any:
    """What a grounder runs, for provenance: its model ids (detector, SAM when used), else its name.

    Example:
        >>> models_of(grounder_for("hsv")), models_of(grounder_for("owlv2", offline=False))
        ('hsv', ['google/owlv2-base-patch16-ensemble', 'facebook/sam2.1-hiera-small'])
    """
    m = [x for x in (getattr(g, "model_id", None), getattr(g, "sam_model", None) if getattr(g, "use_sam", False) else None) if x]
    return m or getattr(g, "name", type(g).__name__)


def measure(rgbd: dict[str, Any], mask: np.ndarray, mad_k: float = 3.0, min_points: int = 5) -> dict[str, Any]:
    """``deproject``: median 3D point of a mask's valid depth pixels in the camera frame (MAD outliers dropped).

    Example:
        >>> f = synthetic_rgbd(); m = np.zeros((120, 160), bool); m[50:70, 70:90] = True
        >>> r = measure(f, m); r["xyz_cam_m"], r["distance_m"], r["depth_valid_frac"]
        ([0.0, 0.0, 0.7], 0.7, 1.0)
    """
    depth, K = np.asarray(rgbd["depth_m"], float), np.asarray(rgbd["K"], float)
    ys, xs = np.nonzero(mask)
    z = depth[ys, xs]
    ok = np.isfinite(z) & (z > 0.05) & (z < 10.0)
    out: dict[str, Any] = {"depth_valid_frac": round(float(ok.mean()) if len(z) else 0.0, 3), "n_points": int(ok.sum()),
                           "xyz_cam_m": None, "distance_m": None, "frame": "camera (x right, y down, z forward, m)"}  # fmt: skip
    if ok.sum() < min_points:
        return out
    z, u, v = z[ok], xs[ok] + 0.5, ys[ok] + 0.5
    med = np.median(z)
    mad = float(np.median(np.abs(z - med))) or 1e-3
    keep = np.abs(z - med) <= mad_k * 1.4826 * mad
    z, u, v = z[keep], u[keep], v[keep]
    c = np.median(np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1), 0)
    return out | {"xyz_cam_m": [round(float(x), 3) + 0.0 for x in c], "distance_m": round(float(np.linalg.norm(c)), 3)}


def _inner(shape: tuple[int, int], box: list[float], frac: float = 0.5) -> np.ndarray:
    from agentic_humanoids.perception.backends.sensing import box_inner_mask

    return np.asarray(box_inner_mask(shape, box, frac), bool)


class Primitives:
    """The primitive tools on one frame (state: its detections ``d<k>`` and masks ``m<k>``). ``grounder``: an
    ``OpenVocabGrounder`` (its detector for ``detect``, its SAM for ``segment``) or ``HsvGrounder`` (colour components:
    ``segment`` returns the component).

    Example:
        >>> p = Primitives(synthetic_rgbd(), grounder_for("hsv"), load_tool_specs()["defaults"])
        >>> d = p.call("detect", {"phrase": "red box"}); d["detections"][0]["det_id"], [round(v) for v in d["detections"][0]["box"]]
        ('d1', [64, 48, 96, 72])
        >>> s = p.call("segment", {"det_id": "d1"}); s["mask_id"], s["area_px"]
        ('m1', 768)
        >>> p.call("deproject", {"mask_id": "m1"})["distance_m"], p.call("colour_of", {"mask_id": "m1"})["colour"]
        (0.7, 'red')
        >>> p.call("segment", {"det_id": "d9"})["error"], p.call("fly", {})["error"][:13]
        ('unknown det_id d9 (known: d1)', 'unknown tool ')
    """

    def __init__(self, rgbd: dict[str, Any], grounder: Any, defaults: dict[str, Any], colour_grounder: Any = None) -> None:
        self.rgbd, self.g, self.dflt = rgbd, grounder, dict(defaults)
        self.colour_g = colour_grounder  # locate(method=colour) retries (None: real_colour_grounder() on first use)
        self.rgb = np.asarray(rgbd["rgb"], np.uint8)
        self.dets: dict[str, dict[str, Any]] = {}
        self.masks: dict[str, np.ndarray] = {}

    def call(self, tool: str, args: dict[str, Any], overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run one library entry on this frame (``library.registry.call_entry``, real backend); errors are returned
        (``{"error": ...}``), never raised. ``overrides``: Claude's bounded threshold overrides (decision (b)). Masks
        made by the call come back under ``_masks`` (``{mask_id: bool array}``) for the card; ``_provenance`` says what
        produced the result (the models that actually ran: :func:`models_of`, or what the backend reports)."""
        from agentic_humanoids.library.registry import call_entry

        return call_entry(tool, "real", self, args or {}, overrides=overrides, model=models_of(self.g))

    def _param(self, name: str, given: Any, fallback: Any) -> Any:
        """A threshold: the call's value, else the library default (``self.dflt``), else ``fallback``."""
        return given if given is not None else self.dflt.get(name, fallback)

    def detect(self, phrase: str, max_n: int | None = None, min_score: float | None = None) -> dict[str, Any]:
        """Boxes + scores for ``phrase``; ``min_score`` is THE score threshold (the detector's own threshold is set to
        it, nothing is stacked on top)."""
        n = int(max_n or self.dflt.get("max_n", 3))
        g = self.g
        thr = float(self._param("min_score", min_score, getattr(g, "threshold", 0.0)))
        if hasattr(g, "_detector"):  # open vocabulary: the detector alone (SAM is segment's job)
            raw = [(list(map(float, d.box)), float(d.score), d.prompt, None) for d in
                   g._detector().detect(self.rgb, list(g.prompts.get(phrase) or [phrase]), thr)]  # fmt: skip
        else:  # colour components (their mask is the segmentation)
            raw = [(list(map(float, np.asarray(d.box) + 0.5)), float(d.score), d.label, np.asarray(d.mask, bool))
                   for d in g.ground(self.rgb, phrase)]  # fmt: skip
        raw = sorted([r for r in raw if r[1] >= thr], key=lambda r: -r[1])[:n]
        out = []
        for box, score, label, m in raw:
            did = f"d{len(self.dets) + 1}"
            self.dets[did] = {"det_id": did, "phrase": phrase, "label": str(label or phrase), "box": [round(v, 1) for v in box],
                              "score": round(score, 3), "_mask": m}  # fmt: skip
            out.append({k: v for k, v in self.dets[did].items() if k != "_mask"})
        return {"phrase": phrase, "n": len(out), "detections": out, "detector": getattr(g, "name", type(g).__name__)}

    def segment(self, det_id: str | None = None, min_mask_box_frac: float | None = None, box: Any = None) -> dict[str, Any]:
        """Mask of one detection (a SAM mask under ``min_mask_box_frac`` of its box -> the inner box). ``box``
        ``[x0, y0, x1, y1]`` (pixels) instead of ``det_id``: a box prompt from elsewhere (e.g. Claude's box,
        ``taskloop.perceive.vlm_locate``), clipped to the image and kept as detection ``b<k>`` (score None).

        Example:
            >>> p = Primitives(synthetic_rgbd(), grounder_for("hsv"), {})
            >>> s = p.segment(box=[60, 44, 100, 76]); s["det_id"], s["area_px"], s["method"]
            ('b1', 320, 'inner box (no SAM)')
            >>> p.segment(box=[5, 5, 5, 9])["error"], p.segment()["error"]
            ('box [5, 5, 5, 9] is empty or not [x0, y0, x1, y1] pixels', 'give det_id or box')
        """
        if det_id is None and box is None:
            return {"error": "give det_id or box"}
        if det_id is None:
            h, w = self.rgb.shape[:2]
            try:
                b = [float(v) for v in box]
                ok = len(b) == 4
                if ok:
                    b = [min(max(b[0], 0.0), w), min(max(b[1], 0.0), h), min(max(b[2], 0.0), w), min(max(b[3], 0.0), h)]
                    ok = b[2] - b[0] >= 1 and b[3] - b[1] >= 1
            except (TypeError, ValueError):
                ok = False
            if not ok:
                return {"error": f"box {box} is empty or not [x0, y0, x1, y1] pixels"}
            det_id = f"b{sum(k.startswith('b') for k in self.dets) + 1}"
            self.dets[det_id] = {"det_id": det_id, "phrase": "(box prompt)", "label": "box prompt", "box": [round(v, 1) for v in b],
                                 "score": None, "_mask": None}  # fmt: skip
        d = self.dets.get(det_id)
        if d is None:
            return {"error": f"unknown det_id {det_id} (known: {', '.join(self.dets) or 'none: call detect first'})"}
        box, shape = d["box"], self.rgb.shape[:2]
        if d["_mask"] is not None:
            m, how = d["_mask"], "colour component"
        elif getattr(self.g, "use_sam", False):
            sam, _ = self.g._segmenter().segment(self.rgb, box, getattr(self.g, "sam_multimask", False))
            full = _inner(shape, box, 1.0)
            sam = np.asarray(sam, bool) & full
            frac = float(self._param("min_mask_box_frac", min_mask_box_frac, getattr(self.g, "min_mask_box_frac", 0.2)))
            ok = sam.sum() >= frac * max(1, full.sum())
            m, how = (sam, "SAM 2.1") if ok else (_inner(shape, box, getattr(self.g, "inner_crop", 0.5)), "inner box (SAM fragment)")
        else:
            m, how = _inner(shape, box, getattr(self.g, "inner_crop", 0.5)), "inner box (no SAM)"
        mid = f"m{len(self.masks) + 1}"
        self.masks[mid] = m
        return {"mask_id": mid, "det_id": det_id, "area_px": int(m.sum()), "method": how, "_masks": {mid: m}}

    def deproject(self, mask_id: str, mad_k: float | None = None, min_points: int | None = None) -> dict[str, Any]:
        """3D point of a mask (depth outliers beyond ``mad_k`` robust sigmas dropped; fewer than ``min_points`` valid
        pixels -> no point)."""
        m = self.masks.get(mask_id)
        if m is None:
            return {"error": f"unknown mask_id {mask_id} (known: {', '.join(self.masks) or 'none: call segment first'})"}
        return {"mask_id": mask_id, **measure(self.rgbd, m, float(self._param("mad_k", mad_k, 3.0)),
                                              int(self._param("min_points", min_points, 5)))}  # fmt: skip

    def colour_of(self, mask_id: str) -> dict[str, Any]:
        """Colour name of a mask."""
        from agentic_humanoids.perception.color import dominant_color_name

        m = self.masks.get(mask_id)
        if m is None:
            return {"error": f"unknown mask_id {mask_id} (known: {', '.join(self.masks) or 'none: call segment first'})"}
        return {"mask_id": mask_id, "colour": dominant_color_name(self.rgb[m]) if m.any() else None}

    def locate(self, phrase: str, max_n: int | None = None) -> dict[str, Any]:
        """detect -> segment -> deproject -> colour_of per detection."""
        det = self.detect(phrase, max_n)
        rows, masks = [], {}
        for d in det["detections"]:
            s = self.segment(d["det_id"])
            masks.update(s.pop("_masks"))
            p = self.deproject(s["mask_id"])
            rows.append(d | {"mask_id": s["mask_id"], "mask_method": s["method"], "area_px": s["area_px"],
                             **{k: p[k] for k in ("xyz_cam_m", "distance_m", "depth_valid_frac")},
                             "colour": self.colour_of(s["mask_id"])["colour"]})  # fmt: skip
        return {"phrase": phrase, "n": len(rows), "detections": rows, "detector": det["detector"], "_masks": masks}


def encode_mask(m: np.ndarray) -> str:
    """Bool mask -> base64 PNG (for the HTTP route).

    Example:
        >>> m = np.zeros((4, 5), bool); m[1:3, 2:4] = True; bool((decode_mask(encode_mask(m)) == m).all())
        True
    """
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.asarray(m, np.uint8) * 255).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def decode_mask(s: str) -> np.ndarray:
    """Inverse of :func:`encode_mask`.

    Example: see :func:`encode_mask`.
    """
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(base64.b64decode(s)))) > 127


class PerceptionService:
    """Models + head camera shared by every run of one UI server (the models load once: :meth:`preload`). ``camera``:
    an object with ``latest_rgbd()`` (``real.head_camera``) or a callable returning the rgbd dict. Keeps the last
    ``keep`` frames (with their tool state) so a question's calls all use the frame Claude saw. One model call at a time.

    Example:
        >>> s = PerceptionService(lambda: synthetic_rgbd(), grounder_for("hsv")); s.preload(background=False)
        >>> s.describe()["state"], s.snapshot()[0]
        ('ready', 'f1')
        >>> s.call("f1", "locate", {"phrase": "red box"})["detections"][0]["distance_m"], s.call("f9", "detect", {})["error"]
        (0.7, 'unknown or expired frame f9')
    """

    def __init__(self, camera: Any, grounder: Any, keep: int = 8, defaults: dict[str, Any] | None = None,
                 colour_grounder: Any = None) -> None:  # fmt: skip
        self.camera, self.grounder, self.keep = camera, grounder, keep
        self.colour_grounder = colour_grounder  # locate(method=colour) retries; None: real_colour_grounder() when needed
        self.defaults = dict(defaults if defaults is not None else load_tool_specs()["defaults"])
        self._frames: OrderedDict[str, Primitives] = OrderedDict()
        self._n = 0
        self._lock = threading.Lock()
        self.state, self.error, self.load_s, self.last_call_s = "not loaded", None, None, None

    def _grab(self) -> dict[str, Any] | None:
        cam = self.camera
        if not hasattr(cam, "latest_rgbd"):
            return cam()
        f = cam.latest_rgbd()
        if f is not None and "source" not in f:  # say where the frame came from (robot stream / dry-run frames)
            f = dict(f) | {"source": str(cam.describe().get("source", "head camera"))}
        return f

    def preload(self, background: bool = True) -> None:
        """Load the detector and SAM (one call each on a blank image; downloads into the Hugging Face cache when the
        grounder is not ``offline``).

        Example: see the class docstring.
        """
        def run() -> None:
            self.state, t0 = "loading", time.time()
            try:
                with self._lock:
                    p = Primitives({"rgb": np.full((64, 64, 3), 128, np.uint8), "depth_m": np.ones((64, 64)), "K": np.eye(3)},
                                   self.grounder, {"min_score": 0.0})  # fmt: skip
                    p.detect("object")
                    if getattr(self.grounder, "use_sam", False):
                        self.grounder._segmenter().segment(p.rgb, [8.0, 8.0, 56.0, 56.0], False)
                self.state, self.load_s = "ready", round(time.time() - t0, 2)
            except Exception as e:  # noqa: BLE001 - reported on the page / init card
                self.state, self.error = "failed", f"{type(e).__name__}: {e}"[:400]

        if background:
            threading.Thread(target=run, name="perception-preload", daemon=True).start()
        else:
            run()

    def snapshot(self) -> tuple[str | None, dict[str, Any] | None]:
        """``(frame_id, rgbd)`` of the newest camera frame (kept for :meth:`call`); ``(None, None)`` without one.

        Example: see the class docstring.
        """
        f = self._grab()
        if f is None:
            return None, None
        self._n += 1
        fid = f"f{self._n}"
        self._frames[fid] = Primitives(f, self.grounder, self.defaults, self.colour_grounder)
        while len(self._frames) > self.keep:
            self._frames.popitem(last=False)
        return fid, f

    def call(self, frame_id: str, tool: str, args: dict[str, Any], overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        """One primitive on a kept frame (``overrides``: bounded threshold overrides, :meth:`Primitives.call`).

        Example: see the class docstring.
        """
        p = self._frames.get(frame_id)
        if p is None:
            return {"error": f"unknown or expired frame {frame_id}"}
        t0 = time.time()
        with self._lock:
            out = p.call(tool, args, overrides)
        self.last_call_s = round(time.time() - t0, 3)
        return out

    def describe(self) -> dict[str, Any]:
        """Detector / SAM model ids, device, load state and time, last call time.

        Example: see the class docstring.
        """
        g = self.grounder
        models = [getattr(g, "model_id", None), getattr(g, "sam_model", None) if getattr(g, "use_sam", False) else None]
        return {"grounder": getattr(g, "name", type(g).__name__), "models": [m for m in models if m],
                "device": getattr(g, "device", "cpu"), "state": self.state, "load_s": self.load_s, "error": self.error,
                "last_call_s": self.last_call_s, "depth": "D435i aligned sensor depth (no depth model)"}  # fmt: skip


class LocalPerception(PerceptionService):
    """:class:`PerceptionService` inside the run process (dry run, tests, no UI server).

    Example:
        >>> p = LocalPerception(lambda: synthetic_rgbd(), grounder_for("hsv")); fid, f = p.snapshot()
        >>> p.call(fid, "detect", {"phrase": "red"})["n"], p.describe()["where"]
        (1, 'in the run process')
    """

    def describe(self) -> dict[str, Any]:
        """See :meth:`PerceptionService.describe`."""
        return super().describe() | {"where": "in the run process"}


class HttpPerception:
    """Client of the UI server's ``/api/perception/{status,frame,call}`` (the models stay loaded there).

    Example (no server: reported, not raised):
        >>> h = HttpPerception("http://127.0.0.1:9", timeout_s=1.0); h.snapshot(), h.describe()["state"]
        ((None, None), 'unreachable')
    """

    def __init__(self, url: str, timeout_s: float = 120.0) -> None:
        self.url, self.timeout_s, self.error = url.rstrip("/"), timeout_s, None

    def _req(self, path: str, body: dict[str, Any] | None = None) -> bytes:
        import urllib.request

        req = urllib.request.Request(self.url + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"X-AH-UI": "1", "Content-Type": "application/json"},
                                     method="GET" if body is None else "POST")  # fmt: skip
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:  # noqa: S310 - the local UI server
            return r.read()

    def snapshot(self) -> tuple[str | None, dict[str, Any] | None]:
        """Newest frame as ``(frame_id, rgbd)``."""
        try:
            z = np.load(io.BytesIO(self._req("/api/perception/frame")))
            meta = json.loads(str(z["meta"]))
            return meta["frame_id"], {"rgb": z["rgb"], "depth_m": z["depth_m"], "K": z["K"], "stamp": meta.get("stamp"),
                                      "source": meta.get("source", "rs_stream")}  # fmt: skip
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"[:300]
            return None, None

    def call(self, frame_id: str, tool: str, args: dict[str, Any], overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        """One primitive (masks decoded)."""
        body = {"frame_id": frame_id, "tool": tool, "arguments": args} | ({"overrides": overrides} if overrides else {})
        try:
            r = json.loads(self._req("/api/perception/call", body))
        except Exception as e:  # noqa: BLE001
            return {"error": f"perception service: {type(e).__name__}: {e}"[:300]}
        if "_masks" in r:
            r["_masks"] = {k: decode_mask(v) for k, v in r["_masks"].items()}
        return r

    def describe(self) -> dict[str, Any]:
        """The server's ``PerceptionService.describe``."""
        try:
            return json.loads(self._req("/api/perception/status")) | {"where": f"UI server {self.url}"}
        except Exception as e:  # noqa: BLE001
            return {"state": "unreachable", "error": f"{type(e).__name__}: {e}"[:300], "where": f"UI server {self.url}"}


_ACTION = r"\b(press|touch|push|pick|grab|move|walk|raise|wave|stand|put|place|go|turn|lift|hold|release|sort|squat|point|bring)\b"
_STOP = {"the", "a", "an", "you", "can", "see", "is", "are", "there", "any", "where", "what", "how", "many", "do", "does",
         "on", "in", "of", "front", "me", "your", "camera", "find", "look", "for", "at", "it", "this", "that", "i"}  # fmt: skip


class KeywordAsker:
    """Stand-in for Claude in dry runs and tests: an imperative with an action verb -> ``plan_action``; else one
    ``locate`` of the question's content words, then an answer from its result.

    Example:
        >>> k = KeywordAsker()
        >>> k.next("Can you see the bottle?", b"", {}, [])["arguments"], k.next("touch the red box", b"", {}, [])["tool"]
        ({'phrase': 'bottle'}, 'plan_action')
    """

    name, model = "keyword", None

    def next(self, question: str, png: bytes, specs: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
        """The next step: ``{"tool", "arguments", "reasoning"}`` or ``{"tool": "answer", "answer"}``."""
        q = question.lower().strip()
        if not history:
            if re.search(_ACTION, q) and not q.endswith("?"):
                return {"tool": "plan_action", "reasoning": "an action verb and no question"}
            words = [w for w in re.findall(r"[a-z]+", q) if w not in _STOP]
            return {"tool": "locate", "arguments": {"phrase": " ".join(words) or "object"}, "reasoning": "find it in the frame"}
        r = history[-1]["result"]
        if not r.get("detections"):
            return {"tool": "answer", "answer": f"No, I do not see a {r.get('phrase', 'match')}."}
        d = r["detections"][0]
        where = f" about {d['distance_m']} m from the camera" if d.get("distance_m") else " (no depth on it)"
        return {"tool": "answer", "answer": f"Yes, I see the {r['phrase']}{where} (score {d['score']})."}


class ClaudeAsker:
    """The configured LLM with the head-camera image each turn (``agent.llm.backends.make_backend()`` ``ask_image`` with
    ``STEP_SCHEMA``; ``configs/llm.yaml``): the library's question tools (:func:`load_tool_specs`) and the calls so far in the text.

    Example (a stub stands in for the CLI):
        >>> class P:
        ...     model = "m"
        ...     def ask_image(self, png, q, system=None, schema=None): return {"tool": "detect", "arguments": {"phrase": "cup"}, "model": "m"}
        >>> ClaudeAsker(P()).next("is there a cup?", b"png", load_tool_specs(), [])["arguments"]
        {'phrase': 'cup'}
    """

    name = "claude_code"

    def __init__(self, provider: Any) -> None:
        self.provider, self.model = provider, getattr(provider, "model", None)

    @staticmethod
    def prompt(question: str, specs: dict[str, Any], history: list[dict[str, Any]]) -> str:
        """The user text of one turn.

        Example:
            >>> "locate(phrase" in ClaudeAsker.prompt("q", load_tool_specs(), [])
            True
        """
        def ovr(t: dict[str, Any]) -> str:
            o = t.get("overrides") or {}
            return (" [overrides: " + ", ".join(f"{k} {v['minimum']:g}..{v['maximum']:g}" + (f" (default {v['default']:g})" if v.get("default") is not None else "")
                                                for k, v in o.items()) + "]") if o else ""  # fmt: skip

        tools = "\n".join(f"- {n}({', '.join(t.get('arguments') or {})}): {t['description']}{ovr(t)}" for n, t in specs["tools"].items())
        calls = "\n".join(f"{i + 1}. {h['tool']}({json.dumps(h['arguments'])}" + (f", overrides {json.dumps(h['overrides'])}" if h.get("overrides") else "")
                          + f") -> {json.dumps(h['result'])[:1500]}" for i, h in enumerate(history))  # fmt: skip
        return (f"Tools:\n{tools}\n\nUser message: {question}\n\nYour calls so far on this frame:\n{calls or '(none)'}\n\n"
                "Reply with the next JSON object.")  # fmt: skip

    def next(self, question: str, png: bytes, specs: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
        """The next step (see :class:`KeywordAsker`). When ``claude`` fails (missing, timeout, error) the step comes
        from :class:`KeywordAsker` and ``reasoning`` says so (as the planner falls back to its keyword parser).

        Example:
            >>> class Broken:
            ...     def ask_image(self, *a, **k): raise RuntimeError("claude not found")
            >>> s = ClaudeAsker(Broken()).next("can you see a cup?", b"", load_tool_specs(), []); s["tool"], s["reasoning"][:30]
            ('locate', 'claude failed (RuntimeError: c')
        """
        try:
            r = self.provider.ask_image(png, self.prompt(question, specs, history), system=SYSTEM, schema=STEP_SCHEMA)
        except Exception as e:  # noqa: BLE001 - AHError (timeout / unavailable) or a missing binary
            s = KeywordAsker().next(question, png, specs, history)
            note = f"claude failed ({type(e).__name__}: {e})"[:200] + "; keyword stand-in used"
            return s | {"reasoning": note + (f"; {s['reasoning']}" if s.get("reasoning") else ""),
                        "answer": s.get("answer", "") + (f" [{note}]" if s.get("tool") == "answer" else "")}  # fmt: skip
        self.model = r.get("model") or self.model
        return {"tool": str(r.get("tool") or "answer"), "arguments": dict(r.get("arguments") or {}),
                "overrides": dict(r.get("overrides") or {}), "answer": str(r.get("answer") or ""),
                "reasoning": str(r.get("reasoning") or "")}  # fmt: skip


def _png(rgb: np.ndarray, max_side: int = 640) -> bytes:
    from PIL import Image

    im = Image.fromarray(np.asarray(rgb, np.uint8))
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _card(tool: str, args: dict[str, Any], res: dict[str, Any], rgbd: dict[str, Any], fid: str, masks: dict[str, np.ndarray],
          run_dir: str | Path, backend: str, dt: float) -> dict[str, Any]:  # fmt: skip
    """``sensor_call`` fields of one primitive call: the frame with the boxes / masks / 3D labels it produced."""
    from agentic_humanoids.orchestrator.sensor_calls import camera_sensor_call

    dets = res.get("detections") or []
    objs, mk = [], {}
    for d in dets:
        oid = d["det_id"] + ("" if not d.get("label") else f"_{re.sub(r'[^a-z0-9]+', '_', str(d['label']).lower()).strip('_')[:20]}")
        if d.get("mask_id") in masks:
            mk[oid] = masks[d["mask_id"]]
        objs.append({"object_id": oid, "class_name": d.get("phrase"), "color_name": d.get("colour"), "box": d["box"],
                     "box_source": "detector box", "score": d.get("score"), "xyz": d.get("xyz_cam_m")})  # fmt: skip
    if tool in ("segment", "deproject", "colour_of") and res.get("mask_id") in masks:
        mid = res["mask_id"]
        mk[mid] = masks[mid]
        objs.append({"object_id": mid, "xyz": res.get("xyz_cam_m"), "color_name": res.get("colour")})
    vals = {k: v for k, v in res.items() if not k.startswith("_") and k != "detections"} | {"frame": fid}
    if dets:
        vals["detections"] = {d["det_id"]: {k: d.get(k) for k in ("label", "score", "box", "mask_id", "xyz_cam_m", "distance_m",
                                                                  "colour", "depth_valid_frac") if d.get(k) is not None} for d in dets}  # fmt: skip
    err = res.get("error")
    summ = err or {"detect": f"{res.get('n')} x '{res.get('phrase')}'" + (f", best score {dets[0]['score']}" if dets else ""),
                   "locate": f"{res.get('n')} x '{res.get('phrase')}'" + (f": best score {dets[0]['score']}, " + (f"{dets[0]['distance_m']} m away"
                             if dets[0].get("distance_m") else "no depth") if dets else ""),
                   "segment": f"mask {res.get('mask_id')}: {res.get('area_px')} px ({res.get('method')})",
                   "deproject": f"{res.get('xyz_cam_m')} m (camera frame), {res.get('distance_m')} m away, depth valid {res.get('depth_valid_frac')}",
                   "colour_of": f"colour {res.get('colour')}"}.get(tool, tool)  # fmt: skip
    return camera_sensor_call(frame_from_rgbd(rgbd, fid), tool, objs, run_dir, backend=backend, masks=mk or None, request=args,
                              status="failed" if err else "ok", summary=str(summ)[:300], values=vals, duration_s=dt,
                              caption="head D435i colour; boxes: detector, masks: SAM 2.1, 3D: aligned depth (camera frame)")  # fmt: skip


def answer_question(question: str, perception: Any, asker: Any, em: Any, run_dir: str | Path, *,
                    specs: dict[str, Any] | None = None, sensor_cards: Callable[[], list[dict[str, Any]]] | None = None) -> dict[str, Any]:  # fmt: skip
    """Grab one frame, then Claude calls primitives on it until it answers (module docstring). Returns ``{"intent":
    question | action | no_frame, "calls": [{"tool", "arguments", "result"}], "answer", "frame_id"}``; ``action``:
    Claude said the line is an action (nothing else done; the caller plans it). ``sensor_cards()`` -> extra
    ``sensor_call`` fields (IMU / joints) emitted after the answer.

    Example: see the module docstring.
    """
    specs = specs or load_tool_specs()
    t0 = time.time()
    with em.call_scope("q0_look"):
        em.emit("tool_call_start", call_id="q0_look", turn=0, skill="look", tool_kind="perception", args={"camera": "head_rgbd"})
        fid, rgbd = perception.snapshot()
        ok = rgbd is not None
        em.emit("tool_call_result", call_id="q0_look", turn=0, skill="look", status="ok" if ok else "failed",
                error_code=None if ok else "SENSOR_NOT_CONNECTED", duration_s=time.time() - t0,
                summary=(f"head camera frame {fid}: {rgbd['rgb'].shape[1]}x{rgbd['rgb'].shape[0]} ({rgbd.get('source', 'rs_stream')})" if ok
                         else f"no head-camera frame: {getattr(perception, 'error', None) or 'camera not streaming'}"))  # fmt: skip
    if not ok:
        return {"intent": "no_frame", "calls": [], "answer": "I have no head-camera frame right now.", "frame_id": None}
    png = _png(rgbd["rgb"])
    backend = str(perception.describe().get("grounder", "?"))
    history: list[dict[str, Any]] = []
    em.emit("agent_prompt", turn=0, messages=[{"role": "system", "content": SYSTEM, "chars": len(SYSTEM)},
            {"role": "user", "content": f"[head camera frame {fid}] {question}", "chars": len(question)}], n_messages=2,
            tool_names=list(specs["tools"]) + ["answer", "plan_action"], chars=len(SYSTEM) + len(question),
            model=getattr(asker, "model", None), provider=getattr(asker, "name", "?"))  # fmt: skip
    answer = ""
    for turn in range(int(specs.get("max_steps", 8)) + 1):
        t1 = time.time()
        step = asker.next(question, png, specs, history) if turn < int(specs.get("max_steps", 8)) else {"tool": "answer", "answer": ""}
        tool, args, ovr = step.get("tool", "answer"), dict(step.get("arguments") or {}), dict(step.get("overrides") or {})
        if tool == "plan_action":
            em.emit("agent_text", turn=turn, text=f"On it: planning the task. {step.get('reasoning', '')}".strip(),
                    thinking=f"provider {getattr(asker, 'name', '?')}; {time.time() - t1:.1f} s")  # fmt: skip
            return {"intent": "action", "calls": history, "answer": "", "frame_id": fid}
        if tool == "answer":
            answer = step.get("answer") or "(no answer: the tool-call limit was reached)"
            em.emit("agent_text", turn=turn, text=answer, thinking=f"provider {getattr(asker, 'name', '?')}; {time.time() - t1:.1f} s")
            break
        if step.get("reasoning"):
            em.emit("agent_text", turn=turn, text=step["reasoning"], thinking=f"provider {getattr(asker, 'name', '?')}; {time.time() - t1:.1f} s")
        cid = f"q{turn + 1}_{tool}"
        with em.call_scope(cid):
            em.emit("tool_call_start", call_id=cid, turn=turn, skill=tool, tool_kind="perception", args=args | ({"overrides": ovr} if ovr else {}))
            t2 = time.time()
            if tool not in specs["tools"]:
                res = {"error": f"unknown tool {tool!r}"}
            else:
                res = perception.call(fid, tool, args, ovr) if ovr else perception.call(fid, tool, args)
            dt = time.time() - t2
            masks = res.pop("_masks", None) or {}
            prov = res.pop("_provenance", None)
            em.emit("sensor_call", **_card(tool, args, res, rgbd, fid, masks, run_dir, backend, dt))
            err = res.get("error")
            em.emit("tool_call_result", call_id=cid, turn=turn, skill=tool, status="failed" if err else "ok",
                    error_code="PERCEPTION_FAILED" if err else None, duration_s=dt,
                    summary=str(err or json.dumps({k: v for k, v in res.items() if k != "detections"} | (
                        {"detections": [{k: d.get(k) for k in ("det_id", "score", "distance_m", "colour")} for d in res["detections"]]}
                        if res.get("detections") is not None else {})))[:300], data={"provenance": prov} if prov else {})  # fmt: skip
        history.append({"tool": tool, "arguments": args, "result": res, "provenance": prov} | ({"overrides": ovr} if ovr else {}))
    for card in (sensor_cards() if sensor_cards else []):
        em.emit("sensor_call", **card)
    return {"intent": "question", "calls": history, "answer": answer, "frame_id": fid}
