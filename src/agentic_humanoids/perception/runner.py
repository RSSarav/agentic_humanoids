"""File-in/file-out perception batch step and the backend comparison harness (issue 154).

Perception runs as a separate sonic-env process (user decision): it reads ``PerceptionFrame`` ``.npz`` files written by
a capture, runs one backend, and writes one ``PerceptionResult`` JSON per frame plus ``errors.jsonl`` (per-object 3D
error vs ground truth) and ``summary.json``. ``compare_backends`` repeats this for several backends/variants.

Example:
    >>> import tempfile, os
    >>> from agentic_humanoids.perception.types import PerceptionFrame
    >>> from agentic_humanoids.perception.config import load_perception_config
    >>> d = tempfile.mkdtemp(); p = os.path.join(d, "syn000.npz"); PerceptionFrame.synthetic_example().save(p)
    >>> s = run_backend([p], "oracle", load_perception_config(["localize.min_pixels=10"]), os.path.join(d, "out"))
    >>> s["summary"]["detection_rate"], sorted(os.listdir(os.path.join(d, "out")))
    (1.0, ['errors.jsonl', 'summary.json', 'syn000.json'])
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from agentic_humanoids.common.errors import AHError
from agentic_humanoids.perception.backends import PerceptionResult, make_backend
from agentic_humanoids.perception.config import PerceptionConfig, load_perception_config
from agentic_humanoids.perception.evaluate import aggregate, object_errors
from agentic_humanoids.perception.types import PerceptionFrame
from agentic_humanoids.schemas.scene import SceneGraph

#: Variants of the comparison harness: label -> (backend name, config overrides). R5 2x2 factorial + references.
DEFAULT_VARIANTS: dict[str, tuple[str, list[str]]] = {
    "gt": ("gt", []),
    "oracle": ("oracle", []),
    "hybrid": ("hybrid", ["hybrid.mask_source=learned", "hybrid.depth_source=sensor"]),
    "hybrid_box": ("hybrid", ["hybrid.mask_source=learned", "hybrid.depth_source=sensor", "learned.use_sam=false"]),
    "hybrid_gdino": ("hybrid", ["hybrid.mask_source=learned", "hybrid.depth_source=sensor",
                                "learned.detector=grounding_dino"]),
    "oracle_mask+mono_depth": ("hybrid", ["hybrid.mask_source=oracle", "hybrid.depth_source=mono"]),
    "learned": ("learned", []),
}
#: Variants that need no learned model (CPU-only, used by tests and quick checks).
ORACLE_VARIANTS = {k: DEFAULT_VARIANTS[k] for k in ("gt", "oracle")}


def run_backend(frame_paths: list[str], backend: str, cfg: PerceptionConfig, out_dir: str,
                query: str | None = None, label: str | None = None) -> dict:
    """Run one backend over frames; write per-frame results, ``errors.jsonl``, ``summary.json``.

    A backend that cannot run on a frame (typed ``PERCEPTION_FAILED``) yields an empty graph with the error recorded;
    the batch never crashes on it.

    Example:
        >>> import tempfile, os
        >>> d = tempfile.mkdtemp(); p = os.path.join(d, "syn000.npz"); PerceptionFrame.synthetic_example().save(p)
        >>> s = run_backend([p], "gt", load_perception_config(), os.path.join(d, "gt"), label="gt_ref")
        >>> s["backend"], s["frames"], s["summary"]["detection_rate"], s["summary"]["err_mm"]["max"]
        ('gt_ref', 1, 1.0, 0.0)
        >>> json.loads(open(os.path.join(d, "gt", "errors.jsonl")).readline())["object_id"]
        'button_1'
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    b = make_backend(cfg, backend)
    rows: list[dict] = []
    t0 = time.perf_counter()
    for p in frame_paths:
        f = PerceptionFrame.load(p)
        try:
            r = b.observe_detailed(f, query)
        except AHError as exc:
            r = PerceptionResult(backend=b.name, frame_id=f.frame_id, scene_graph=SceneGraph(stamp_s=f.obs.stamp_s),
                                 errors=[exc.info])
        if label:
            r.backend = label
        (out / f"{f.frame_id}.json").write_text(r.model_dump_json(indent=1, by_alias=True))
        rows.extend(object_errors(r, f))
    with open(out / "errors.jsonl", "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    summary = {"backend": label or backend, "frames": len(frame_paths), "wall_s": round(time.perf_counter() - t0, 2),
               "summary": aggregate(rows), "config_backend": backend}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def compare_backends(frame_paths: list[str], out_dir: str, variants: dict[str, tuple[str, list[str]]] | None = None,
                     base_overrides: list[str] | None = None) -> dict:
    """Run every variant (label -> (backend, overrides)); returns ``{label: summary}`` and writes ``report.json``.

    Example:
        >>> import tempfile, os
        >>> d = tempfile.mkdtemp(); p = os.path.join(d, "s.npz"); PerceptionFrame.synthetic_example().save(p)
        >>> rep = compare_backends([p], os.path.join(d, "cmp"), {"gt": ("gt", []), "oracle": ("oracle", [])},
        ...                        ["localize.min_pixels=10"])
        >>> sorted(rep), rep["gt"]["summary"]["err_mm"]["median"]
        (['gt', 'oracle'], 0.0)
    """
    variants = variants or DEFAULT_VARIANTS
    report = {}
    for label, (backend, ov) in variants.items():
        cfg = load_perception_config([*(base_overrides or []), *ov])
        report[label] = run_backend(frame_paths, backend, cfg, str(Path(out_dir) / label), label=label)
    (Path(out_dir) / "report.json").write_text(json.dumps(report, indent=1))
    return report
