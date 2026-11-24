"""Pick candidate dict -> :class:`CanonicalMotion` through the adapter importer (134), task ``Pick`` (tag ``grab_pos``).

Same as :func:`agentic_humanoids.motiongen.convert.candidate_to_motion` (27->29, the single +0.035 m sole fix, FK contact
target, 043/044 report) but with the pick tag and the pick phases of the refine step: ``hold, blend, approach, reach,
contact [grab, grab + freeze), retract`` (= the lift while holding). The simulator's attachment grasp window opens at
the ``contact`` phase (``sim.grasp.grasp_window_from_phases(phases, start_phase="contact")``).

Pure numpy; any env.

Example:
    >>> import numpy as np
    >>> T = 60
    >>> cand = {"q27": np.zeros((T, 27)), "root_pos": np.tile([0, 0, 0.743], (T, 1)), "contact_frame": 30,
    ...         "root_quat_wxyz": np.tile([1.0, 0, 0, 0], (T, 1)), "variant": "stand", "candidate_index": 1,
    ...         "hit_pos_retarget": np.array([0.3, -0.15, 0.9]),
    ...         "phases": [("hold", 0, 10), ("blend", 10, 20), ("reach", 20, 30), ("contact", 30, 40), ("retract", 40, 60)]}
    >>> m = pick_candidate_to_motion(cand, run_validation=False)
    >>> m.provenance["task"], m.provenance["variant"], [p.name for p in m.phases][-2:], m.contact_frame
    ('Pick', 'stand', ['contact', 'retract'], 30)
"""

from __future__ import annotations

from typing import Any

from agentic_humanoids.schemas import CanonicalMotion
from agentic_humanoids.schemas.motion import Phase

from ..convert import adapter_config, candidate_to_dc_dict

__all__ = ["pick_candidate_to_motion", "sole_reground"]


def sole_reground(m: CanonicalMotion, smooth_frames: int = 5) -> tuple[CanonicalMotion, float]:
    """Lift the root per frame so no foot-sole point is below the floor (044 PENETRATION) in crouching clips.

    DreamControl grounds every frame by the lowest LINK ORIGIN and the importer adds one constant +0.035 m sole fix, which
    is exact for flat feet only; in a crouch the tilted foot pushes toe/heel sole points 2.8-4.6 cm below the floor
    (measured on the shipped Ground_Pick_sim2 / Ground_Pick_Top_sim2 clips; 044 error bound 2 cm). The per-frame lift
    ``max(0, -lowest sole z)`` is spread with a running max + moving average over ``2 * smooth_frames + 1`` frames (never
    below the raw lift), so the root moves smoothly. Returns ``(motion, max lift in m)``.

    Example:
        >>> m = CanonicalMotion.standing(20, pelvis_height_m=0.7919 - 0.03)        # 3 cm too low everywhere
        >>> m2, lift = sole_reground(m); round(lift, 3), round(float(m2.root_pos[0, 2] - m.root_pos[0, 2]), 3)
        (0.03, 0.03)
    """
    import numpy as np

    from agentic_humanoids.adapter.fk import foot_sole_height

    q, rp, rq = (np.asarray(a, dtype=np.float64) for a in (m.q, m.root_pos, m.root_quat))
    h = foot_sole_height(q, rp, rq)
    lift = np.maximum(0.0, -np.minimum(h["left"], h["right"]))
    if not np.any(lift > 0):
        return m, 0.0
    w = int(smooth_frames)
    pad = np.pad(lift, w, mode="edge")
    mx = np.array([pad[i:i + 2 * w + 1].max() for i in range(len(lift))])
    pad2 = np.pad(mx, w, mode="edge")
    sm = np.maximum(np.convolve(pad2, np.ones(2 * w + 1) / (2 * w + 1), mode="valid"), lift)
    rp2 = rp.copy()
    rp2[:, 2] += sm
    return m.copy(root_pos=rp2.astype(m.root_pos.dtype)), float(lift.max())


def pick_candidate_to_motion(cand: dict[str, Any], run_validation: bool = True) -> CanonicalMotion:
    """Convert one pick candidate (generation world = robot_base at request time) to a CanonicalMotion.

    ``provenance.generation`` holds the generator provenance, ``candidate_index`` / ``variant`` / ``grasp_mode``
    (``attach``) are added; phases come from ``cand["phases"]`` when present (else the importer's);
    ``cand["sole_reground"]`` (ground profile) applies :func:`sole_reground` (``provenance.sole_reground_max_m``).

    Example:
        >>> import numpy as np
        >>> c = {"q27": np.zeros((30, 27)), "root_pos": np.tile([0, 0, 0.743], (30, 1)), "contact_frame": 20,
        ...      "root_quat_wxyz": np.tile([1.0, 0, 0, 0], (30, 1)), "variant": "approach"}
        >>> pick_candidate_to_motion(c, run_validation=False).provenance["grasp_mode"]
        'attach'
    """
    from agentic_humanoids.adapter.import_dc import import_dc_dict

    d = candidate_to_dc_dict(cand)
    d["grab_pos"] = d.pop("hit_pos")
    kind = "real" if cand.get("variant") == "stand" else "sim"
    m = import_dc_dict(d, task="Pick", kind=kind, source_path="motiongen.pick.pipeline", cfg=adapter_config(),
                       run_validation=run_validation)  # fmt: skip
    prov = dict(m.provenance)
    prov["generation"] = cand.get("provenance", {})
    prov["candidate_index"] = int(cand.get("candidate_index", 0))
    prov["grasp_mode"] = "attach"   # SONIC's G1 has fixed Dex3 fingers: attachment grasp (sim 141), disclosed
    kw: dict[str, Any] = {"provenance": prov}
    phases = cand.get("phases")
    if phases:
        T = m.num_frames
        kw["phases"] = [Phase(str(n), int(s), int(min(e, T))) for n, s, e in phases if int(s) < int(min(e, T))]
    m = m.copy(**kw)
    if cand.get("sole_reground"):
        m, lift = sole_reground(m, int(cand.get("sole_reground_smooth_frames", 5)))
        m.provenance["sole_reground_max_m"] = round(lift, 4)
    return m
