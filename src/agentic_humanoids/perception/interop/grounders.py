"""Grounders (their ``Grounder`` Protocol: ``ground(rgb, query) -> [Detection2D]``) over our components.

* :class:`HsvGrounder` -- model-free colour masks (the teammate's planned "hsv" skill), pure numpy: the colour word of
  the query (or the class colour from ``configs/perception.yaml: objects``) selects hue intervals from
  ``perception.color.HUE_BINS``; saturation / value floors (s >= 0.15, v >= 0.15; ``perception.color`` calls s < 0.25
  grey, which drops the shaded side of a sphere);
  morphological opening; 4-connected components, largest first; optionally each mask shrunk by ``shrink_px``.
* :class:`OpenVocabGrounder` -- our OWLv2 / Grounding DINO detector (+ SAM 2.1 box prompts), loaded lazily on the first
  call (sonic env; GPU recommended). Detector / segmenter objects can be injected (tests, a shared model).

Adapted from humanoid_skill_execution@c14f5de (``perception/api/interfaces.py: Grounder``; their
commit message plans "dino, sam, hsv" grounders -- these are ours, offered through their interface).

Example:
    >>> import numpy as np
    >>> rgb = np.full((40, 60, 3), 200, np.uint8); rgb[10:20, 30:42] = (220, 40, 30)   # a red patch on grey
    >>> d = HsvGrounder().ground(rgb, "a red mug")[0]
    >>> d.label, d.uv, int(d.mask.sum()), d.box.tolist(), d.score
    ('red', (35.5, 14.5), 120, [29.5, 9.5, 41.5, 19.5], 1.0)
    >>> int(HsvGrounder(shrink_px=1).ground(rgb, "a red mug")[0].mask.sum())   # eroded by 1 px: 8 x 10
    80
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

import numpy as np

from agentic_humanoids.perception.color import HUE_BINS
from agentic_humanoids.perception.interop.hse_schema import Detection2D
from agentic_humanoids.perception.localize import erode


# ----------------------------------------------------------------------------- numpy image helpers
def rgb_to_hsv(rgb) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB (uint8, ``(..., 3)``) -> hue in degrees [0, 360), saturation and value in [0, 1].

    Example:
        >>> h, s, v = rgb_to_hsv(np.array([[230, 50, 25], [20, 40, 200], [128, 128, 128]], np.uint8))
        >>> np.round(h, 1).tolist(), np.round(s, 3).tolist(), np.round(v, 3).tolist()
        ([7.3, 233.3, 0.0], [0.891, 0.9, 0.0], [0.902, 0.784, 0.502])
    """
    x = np.asarray(rgb, np.float64) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(axis=-1), x.min(axis=-1)
    d = mx - mn
    h = np.zeros_like(mx)
    nz = d > 1e-12
    rm = nz & (mx == r)
    gm = nz & (mx == g) & ~rm
    bm = nz & ~rm & ~gm
    h[rm] = np.mod((g - b)[rm] / d[rm], 6.0)
    h[gm] = (b - r)[gm] / d[gm] + 2.0
    h[bm] = (r - g)[bm] / d[bm] + 4.0
    s = np.where(mx > 0, d / np.maximum(mx, 1e-12), 0.0)
    return np.mod(60.0 * h, 360.0), s, mx


def hue_intervals(color: str) -> list[tuple[float, float]]:
    """Hue intervals [lo, hi) in degrees of a colour name of ``perception.color.HUE_BINS`` (red wraps around 0).

    Example:
        >>> hue_intervals("red"), hue_intervals("green")
        ([(0.0, 15.0), (335.0, 360.0)], [(70.0, 160.0)])
    """
    out, lo = [], 0.0
    for hi, name in HUE_BINS:
        if name == color:
            out.append((float(lo), float(hi)))
        lo = hi
    if not out:
        raise ValueError(f"unknown colour {color!r}; known: {sorted({n for _, n in HUE_BINS})}")
    return out


def dilate(mask, px: int) -> np.ndarray:
    """Binary dilation with a (2px+1)^2 square (numpy only; outside the image counts as background).

    Example:
        >>> m = np.zeros((5, 5), bool); m[2, 2] = True
        >>> int(dilate(m, 1).sum())
        9
    """
    m = np.asarray(mask, bool)
    if px <= 0:
        return m.copy()
    h, w = m.shape
    pad = np.pad(m, px, constant_values=False)
    out = np.zeros_like(m)
    for dy in range(-px, px + 1):
        for dx in range(-px, px + 1):
            out |= pad[px + dy: px + dy + h, px + dx: px + dx + w]
    return out


def label_components(mask) -> tuple[np.ndarray, int]:
    """4-connected components of a boolean image (run-length union-find, numpy + a loop over runs).

    Returns ``(labels, n)``: int32 labels 1..n (0 = background), numbered in row-major order of first appearance.

    Example:
        >>> m = np.array([[1, 1, 0, 1], [0, 1, 0, 1], [1, 0, 0, 1]], bool)
        >>> lab, n = label_components(m)
        >>> n, lab.tolist()
        (3, [[1, 1, 0, 2], [0, 1, 0, 2], [3, 0, 0, 2]])
    """
    m = np.asarray(mask, bool)
    h, w = m.shape
    d = np.diff(np.pad(m.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    sr, sc = np.nonzero(d == 1)
    er, ec = np.nonzero(d == -1)          # same row-major order as the starts
    n_runs = len(sr)
    labels = np.zeros((h, w), np.int32)
    if n_runs == 0:
        return labels, 0
    parent = list(range(n_runs))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    row_start = np.searchsorted(sr, np.arange(h + 1))
    for r in range(1, h):
        a0, a1 = row_start[r - 1], row_start[r]
        b0, b1 = row_start[r], row_start[r + 1]
        i, j = a0, b0
        while i < a1 and j < b1:
            if sc[i] < ec[j] and sc[j] < ec[i]:   # runs [s, e) overlap in columns -> 4-connected
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
            if ec[i] < ec[j]:
                i += 1
            else:
                j += 1
    roots = np.array([find(i) for i in range(n_runs)])
    uniq, comp = np.unique(roots, return_inverse=True)   # roots are run indices: row-major first appearance
    for k in range(n_runs):
        labels[sr[k], sc[k]:ec[k]] = comp[k] + 1
    return labels, int(len(uniq))


# ----------------------------------------------------------------------------- HSV grounder
_COLORS = sorted({n for _, n in HUE_BINS})


def query_color(query: str, class_colors: Mapping[str, str] | None = None) -> str | None:
    """Colour of a query: its first colour word of ``HUE_BINS``, else the colour of a class named in it.

    Example:
        >>> query_color("a red round button"), query_color("mug", {"mug": "red"}), query_color("a brown table")
        ('red', 'red', None)
    """
    words = re.findall(r"[a-z]+", query.lower())
    for wd in words:
        if wd in _COLORS:
            return wd
    for wd in words:
        if class_colors and wd in class_colors and class_colors[wd] in _COLORS:
            return class_colors[wd]
    return None


class HsvGrounder:
    """Colour-threshold grounder (module doc). ``class_colors`` maps class names to colours for colour-less queries
    (``from_config`` reads them from ``configs/perception.yaml: objects``); thresholds from ``interop.yaml: hsv``.

    Detections: one per connected component of at least ``min_area_px`` pixels, largest first; ``score`` = component
    pixels / all matching pixels (so the dominant blob scores highest); ``label`` = the colour; ``box`` = the component's
    box and ``uv`` = the centroid of ``mask`` (their integer-centre pixel convention); ``mask`` = the component eroded by
    ``shrink_px`` (the component itself if erosion would empty it).

    Example:
        >>> rgb = np.full((30, 30, 3), 190, np.uint8); rgb[2:8, 2:8] = (30, 60, 210); rgb[20:28, 20:28] = (30, 60, 210)
        >>> [(d.label, int(d.mask.sum()), round(d.score, 2)) for d in HsvGrounder().ground(rgb, "box")]
        []
        >>> [(d.label, int(d.mask.sum()), round(d.score, 2)) for d in HsvGrounder({"box": "blue"}).ground(rgb, "box")]
        [('blue', 64, 0.64), ('blue', 36, 0.36)]
    """

    def __init__(self, class_colors: Mapping[str, str] | None = None, min_sat: float = 0.15, min_val: float = 0.15,
                 open_px: int = 1, close_px: int = 0, min_area_px: int = 30, max_detections: int = 5,
                 shrink_px: int = 0) -> None:
        self.class_colors = dict(class_colors or {})
        self.min_sat, self.min_val = float(min_sat), float(min_val)
        self.open_px, self.close_px = int(open_px), int(close_px)
        self.min_area_px, self.max_detections = int(min_area_px), int(max_detections)
        self.shrink_px = int(shrink_px)
        self.name = "hsv"
        self.needs_color = True  # P1: a query without a colour word finds nothing (multi-instance queries add one)

    @classmethod
    def from_config(cls, cfg=None, icfg=None) -> HsvGrounder:
        """From ``PerceptionConfig`` (class colours of ``objects``) and ``InteropConfig.hsv`` (defaults: loaded).

        Example:
            >>> g = HsvGrounder.from_config()
            >>> g.class_colors["mug"], g.class_colors["ball"], g.min_area_px
            ('red', 'green', 30)
        """
        from agentic_humanoids.perception.config import load_perception_config
        from agentic_humanoids.perception.interop.config import load_interop_config

        cfg = cfg or load_perception_config()
        icfg = icfg or load_interop_config()
        colors: dict[str, str] = {}
        for meta in cfg.objects.values():
            if meta.color_name and meta.class_name not in colors:
                colors[meta.class_name] = meta.color_name
        h = icfg.hsv
        return cls(colors, h.min_sat, h.min_val, h.open_px, h.close_px, h.min_area_px, h.max_detections, h.shrink_px)

    def color_mask(self, rgb, color: str) -> np.ndarray:
        """Pixels of ``color`` (hue bins, s >= min_sat, v >= min_val) after opening / closing.

        Example:
            >>> rgb = np.zeros((5, 5, 3), np.uint8); rgb[1:4, 1:4] = (220, 40, 30)
            >>> int(HsvGrounder(open_px=0).color_mask(rgb, "red").sum()), int(HsvGrounder().color_mask(rgb, "red").sum())
            (9, 9)
        """
        h, s, v = rgb_to_hsv(rgb)
        m = np.zeros(h.shape, bool)
        for lo, hi in hue_intervals(color):
            m |= (h >= lo) & (h < hi)
        m &= (s >= self.min_sat) & (v >= self.min_val)
        if self.open_px:
            m = dilate(erode(m, self.open_px), self.open_px)
        if self.close_px:
            m = erode(dilate(m, self.close_px), self.close_px)
        return m

    def ground(self, rgb: np.ndarray, query: str) -> Sequence[Detection2D]:
        """Detections of the query colour, largest component first (empty without a known colour).

        Example:
            >>> HsvGrounder().ground(np.zeros((4, 4, 3), np.uint8), "a red mug")
            []
        """
        color = query_color(query, self.class_colors)
        if color is None:
            return []
        m = self.color_mask(rgb, color)
        total = int(m.sum())
        if total < self.min_area_px:
            return []
        lab, n = label_components(m)
        sizes = np.bincount(lab.reshape(-1), minlength=n + 1)[1:]
        order = [int(k) for k in np.argsort(-sizes, kind="stable") if sizes[k] >= self.min_area_px]
        out = []
        for k in order[: self.max_detections]:
            comp = lab == k + 1
            rows, cols = np.nonzero(comp)
            box = np.array([cols.min() - 0.5, rows.min() - 0.5, cols.max() + 0.5, rows.max() + 0.5])
            if self.shrink_px:
                core = erode(comp, self.shrink_px)
                if core.any():
                    comp = core
                    rows, cols = np.nonzero(comp)
            out.append(Detection2D(uv=(float(cols.mean()), float(rows.mean())), score=float(sizes[k]) / total,
                                   label=color, box=box, mask=comp))
        return out


# ----------------------------------------------------------------------------- open-vocabulary grounder
class OpenVocabGrounder:
    """Our OWLv2 / Grounding DINO detector (+ SAM 2.1) as their ``Grounder``. Nothing is loaded at construction.

    ``query`` -> prompts: ``prompts[query]`` if the query is a known class (``learned.prompts``), else the query text
    itself. Masks: SAM 2.1 inside the box when ``use_sam`` (falls back to the inner box crop when SAM returns a fragment,
    as our learned backend does), else the inner crop. ``uv`` = mask centroid, ``box`` -0.5 px (their convention).

    Example (injected stand-in detector; no model):
        >>> from agentic_humanoids.perception.models.detector import Detection
        >>> class FakeDet:
        ...     def detect(self, rgb, prompts, threshold=0.1): return [Detection([10.0, 4.0, 30.0, 24.0], 0.62, prompts[0])]
        >>> g = OpenVocabGrounder(prompts={"button": ["a red round button"]}, use_sam=False, detector=FakeDet())
        >>> d = g.ground(np.zeros((40, 40, 3), np.uint8), "button")[0]
        >>> d.label, d.score, d.uv, d.box.tolist(), int(d.mask.sum())
        ('a red round button', 0.62, (19.5, 13.5), [9.5, 3.5, 29.5, 23.5], 100)
    """

    def __init__(self, kind: str = "owlv2", model_id: str | None = None, device: str = "cuda", offline: bool = True,
                 threshold: float = 0.10, prompts: Mapping[str, Sequence[str]] | None = None, use_sam: bool = True,
                 sam_model: str = "facebook/sam2.1-hiera-small", sam_multimask: bool = False, inner_crop: float = 0.5,
                 min_mask_box_frac: float = 0.2, max_detections: int = 3, detector=None, segmenter=None) -> None:
        self.kind = kind
        self.model_id = model_id or ("google/owlv2-base-patch16-ensemble" if kind == "owlv2"
                                     else "IDEA-Research/grounding-dino-tiny")
        self.device, self.offline, self.threshold = device, offline, float(threshold)
        self.prompts = {k: list(v) for k, v in (prompts or {}).items()}
        self.use_sam, self.sam_model, self.sam_multimask = use_sam, sam_model, sam_multimask
        self.inner_crop, self.min_mask_box_frac, self.max_detections = inner_crop, min_mask_box_frac, max_detections
        self._det, self._seg = detector, segmenter
        self.name = f"{kind}+sam" if use_sam else kind

    @classmethod
    def from_config(cls, cfg=None, **kw) -> OpenVocabGrounder:
        """From ``PerceptionConfig.learned`` (detector, models, threshold, prompts, SAM options); no model is loaded.

        Example:
            >>> g = OpenVocabGrounder.from_config()
            >>> g.kind, g.prompts["mug"], g._det is None
            ('owlv2', ['a red mug', 'a red cup'], True)
        """
        from agentic_humanoids.perception.config import load_perception_config

        lc = (cfg or load_perception_config()).learned
        model_id = lc.owlv2_model if lc.detector == "owlv2" else lc.grounding_dino_model
        args = dict(kind=lc.detector, model_id=model_id, device=lc.device, offline=lc.hf_offline,
                    threshold=lc.score_threshold, prompts=lc.prompts, use_sam=lc.use_sam, sam_model=lc.sam_model,
                    sam_multimask=lc.sam_multimask, inner_crop=lc.inner_crop, min_mask_box_frac=lc.min_mask_box_frac)
        args.update(kw)
        return cls(**args)

    def _detector(self):
        if self._det is None:
            from agentic_humanoids.perception.models.detector import OpenVocabDetector

            self._det = OpenVocabDetector(self.kind, self.model_id, self.device, self.offline)
        return self._det

    def _segmenter(self):
        if self._seg is None:
            from agentic_humanoids.perception.models.segmenter import BoxSegmenter

            self._seg = BoxSegmenter(self.sam_model, self.device, self.offline)
        return self._seg

    def ground(self, rgb: np.ndarray, query: str) -> Sequence[Detection2D]:
        """Detections for ``query`` (best first), pixel coordinates of ``rgb`` as passed in.

        Example:
            >>> class NoDet:
            ...     def detect(self, rgb, prompts, threshold=0.1): return []
            >>> OpenVocabGrounder(detector=NoDet(), use_sam=False).ground(np.zeros((8, 8, 3), np.uint8), "a mug")
            []
        """
        from agentic_humanoids.perception.backends.sensing import box_inner_mask

        prompts = self.prompts.get(query) or [query]
        dets = self._detector().detect(rgb, list(prompts), self.threshold)
        out = []
        for d in dets[: self.max_detections]:
            mask = box_inner_mask(rgb.shape[:2], d.box, self.inner_crop)
            if self.use_sam:
                sam, _ = self._segmenter().segment(rgb, d.box, self.sam_multimask)
                full = box_inner_mask(sam.shape, d.box, 1.0)
                sam = np.asarray(sam, bool) & full
                if sam.sum() >= self.min_mask_box_frac * max(1, full.sum()):
                    mask = sam
            rows, cols = np.nonzero(mask)
            box = np.asarray(d.box, np.float64) - 0.5
            uv = (float(cols.mean()), float(rows.mean())) if len(rows) else (float((box[0] + box[2]) / 2),
                                                                           float((box[1] + box[3]) / 2))
            out.append(Detection2D(uv=uv, score=float(np.clip(d.score, 0.0, 1.0)), label=d.prompt, box=box, mask=mask))
        return out
