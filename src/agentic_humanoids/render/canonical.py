"""CanonicalMotion convenience wrappers (schema: ``agentic_humanoids.schemas.motion``)."""
from __future__ import annotations

from typing import List, Optional, Tuple

from .core import render_motion


def render_canonical(motion, out_path: str, scene_objects: Optional[List[dict]] = None, label: str = "",
                     **kw) -> str:
    """Render a ``CanonicalMotion`` (or anything with q/root_pos/root_quat/fps/phases attributes) to mp4.

    ``motion.phases`` ([start,end) frames) feed the phase overlay; ``motion.target['world']`` (if present and no
    ``scene_objects`` given) is drawn as a red target sphere.

    Example:
        >>> from agentic_humanoids.schemas.motion import CanonicalMotion        # doctest: +SKIP
        >>> import tempfile, os                                                # doctest: +SKIP
        >>> p = render_canonical(CanonicalMotion.standing(20), os.path.join(tempfile.mkdtemp(), "s.mp4"))  # doctest: +SKIP
        >>> p.endswith(".mp4")                                                 # doctest: +SKIP
        True
    """
    phases: List[Tuple[str, int, int]] = [(p.name, p.start, p.end) for p in (getattr(motion, "phases", None) or [])]
    tgt = (getattr(motion, "target", None) or {}).get("world") if hasattr(motion, "target") else None
    if scene_objects is None and tgt is not None:
        scene_objects = [{"name": "target", "type": "sphere", "pos": list(map(float, tgt)), "size": [0.035],
                          "rgba": [0.9, 0.1, 0.1, 1.0]}]
    return render_motion(motion.q, motion.root_pos, motion.root_quat, float(motion.fps), out_path,
                         scene_objects=scene_objects, label=label, phases=phases or None, **kw)
