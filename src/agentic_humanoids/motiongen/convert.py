"""Pipeline candidate dict -> :class:`CanonicalMotion` (29-DoF, sole-grounded), via the adapter importer (issue 134).

The button pipeline (:mod:`.pipelines.button`) returns plain-numpy 27-DoF candidates in DreamControl's generation world
(``dc_gen`` = ``robot_base`` at request time, lowest link origin at z = 0). This module re-packs one candidate into the
DreamControl pickle layout and calls :func:`agentic_humanoids.adapter.import_dc.import_dc_dict`, which owns the 27->29
mapping (041, waist roll/pitch = 0), the single +0.035 m ground fix (042), phases, the FK contact target and the
043/044 validation report. Nothing is re-derived here.

Pure numpy (the adapter importer is duck-typed numpy); any env.

Example:
    >>> import numpy as np
    >>> T = 60
    >>> cand = {"q27": np.zeros((T, 27), np.float32), "root_pos": np.tile([0, 0, 0.757], (T, 1)).astype(np.float32),
    ...         "root_quat_wxyz": np.tile([1.0, 0, 0, 0], (T, 1)).astype(np.float32), "contact_frame": 40,
    ...         "hit_pos_retarget": np.array([0.3, -0.15, 0.9]), "variant": "stand", "provenance": {"seed": 0}}
    >>> m = candidate_to_motion(cand, run_validation=False)
    >>> m.q.shape, m.contact_frame, round(float(m.root_pos[0, 2]), 3), m.end_effector
    ((60, 29), 40, 0.792, 'right_rubber_hand')
"""

from __future__ import annotations

from typing import Any

import numpy as np

from agentic_humanoids.schemas import CanonicalMotion

__all__ = ["candidate_to_dc_dict", "candidate_to_motion", "free_candidate_to_motion", "place_motion", "ee_contact_point",
           "adapter_config"]


def candidate_to_dc_dict(cand: dict[str, Any]) -> dict[str, Any]:
    """Re-pack a pipeline candidate in the DreamControl ``*_n.pkl`` layout the importer reads.

    Example:
        >>> import numpy as np
        >>> c = {"q27": np.zeros((5, 27)), "root_pos": np.zeros((5, 3)), "root_quat_wxyz": np.tile([1.0, 0, 0, 0], (5, 1)),
        ...      "contact_frame": 2, "hit_pos_retarget": np.zeros(3)}
        >>> d = candidate_to_dc_dict(c); d["global_pose"].shape, int(d["grab_idx"])
        ((5, 7), 2)
    """
    quat = np.asarray(cand["root_quat_wxyz"], dtype=np.float64)
    pos = np.asarray(cand["root_pos"], dtype=np.float64)
    return {
        "global_pose": np.concatenate([quat, pos], axis=1),  # jaxlie wxyz_xyz layout
        "joints": np.asarray(cand["q27"], dtype=np.float64),
        "global_position": pos,
        "grab_idx": np.int64(cand["contact_frame"]),
        "hit_pos": np.asarray(cand.get("hit_pos_retarget", np.zeros(3)), dtype=np.float64),
    }


_ADAPTER_CFG: list = []


def adapter_config():
    """The adapter config, loaded ONCE per process (``configs/adapter/adapter.yaml``).

    A long-running generation process must not re-read the YAML on every request: if another workstream edits the
    adapter config schema while the process runs, the in-memory pydantic model and the new file disagree
    (``ConfigError``), which happened during the 049 run. Restart the process to pick up adapter config changes.

    Example:
        >>> adapter_config() is adapter_config()
        True
    """
    if not _ADAPTER_CFG:
        from agentic_humanoids.adapter.config import load_adapter_config

        _ADAPTER_CFG.append(load_adapter_config())
    return _ADAPTER_CFG[0]


def candidate_to_motion(cand: dict[str, Any], run_validation: bool = True) -> CanonicalMotion:
    """Convert one pipeline candidate into a CanonicalMotion in the generation world (= ``robot_base`` at request time).

    ``provenance`` gets the generator's provenance under ``generation`` plus ``candidate_index`` / ``variant``;
    ``target`` is the importer's FK contact point (callers overwrite it with the requested target).

    Example:
        >>> import numpy as np
        >>> T = 30
        >>> c = {"q27": np.zeros((T, 27)), "root_pos": np.tile([0, 0, 0.757], (T, 1)), "contact_frame": 25,
        ...      "root_quat_wxyz": np.tile([1.0, 0, 0, 0], (T, 1)), "variant": "approach", "candidate_index": 3}
        >>> m = candidate_to_motion(c, run_validation=False)
        >>> m.provenance["candidate_index"], m.provenance["variant"]
        (3, 'walk')
    """
    from agentic_humanoids.adapter.import_dc import import_dc_dict

    kind = "real" if cand.get("variant") == "stand" else "sim"
    m = import_dc_dict(candidate_to_dc_dict(cand), task="Button_Press", kind=kind, source_path="motiongen.pipelines.button",
                       cfg=adapter_config(), run_validation=run_validation)  # fmt: skip
    prov = dict(m.provenance)
    prov["generation"] = cand.get("provenance", {})
    prov["candidate_index"] = int(cand.get("candidate_index", 0))
    return m.copy(provenance=prov)


def free_candidate_to_motion(cand: dict[str, Any], run_validation: bool = True) -> CanonicalMotion:
    """Import a target-free candidate (M3 ``free_motion``; the ``Free`` import_task profile) with the adapter task
    ``Free`` (:data:`agentic_humanoids.adapter.import_dc.FREE_TASK`): adapter kind ``sim`` (no STAND_DRIFT check, free
    motions may move the feet); the contact frame and target are nominal (the adapter notes it in provenance).

    Example:
        >>> import numpy as np
        >>> T = 40
        >>> c = {"q27": np.zeros((T, 27)), "root_pos": np.tile([0, 0, 0.757], (T, 1)), "contact_frame": 20,
        ...      "root_quat_wxyz": np.tile([1.0, 0, 0, 0], (T, 1)), "candidate_index": 1,
        ...      "provenance": {"text_prompt": "a person bows"}}
        >>> m = free_candidate_to_motion(c, run_validation=False)
        >>> m.provenance["task"], m.provenance["variant"], m.provenance["generation"]["text_prompt"]
        ('Free', 'walk', 'a person bows')
    """
    from agentic_humanoids.adapter.import_dc import FREE_TASK, import_dc_dict

    m = import_dc_dict(candidate_to_dc_dict(cand), task=FREE_TASK, kind="sim", source_path="motiongen.free_motion",
                       cfg=adapter_config(), run_validation=run_validation)  # fmt: skip
    prov = dict(m.provenance)
    prov["generation"] = cand.get("provenance", {})
    prov["candidate_index"] = int(cand.get("candidate_index", 0))
    return m.copy(provenance=prov)


def place_motion(m: CanonicalMotion, pos: Any, quat_wxyz: Any) -> CanonicalMotion:
    """Rigidly move a motion: ``root_pos' = R p + t``, ``root_quat' = q (x) root_quat`` (e.g. ``robot_base`` -> world).

    ``target['world']`` (if present) is moved too; ``target['pelvis']``/``['robot_base']`` are frame-relative and kept.

    Example:
        >>> import numpy as np
        >>> from agentic_humanoids.frames import quat_from_yaw
        >>> m = CanonicalMotion.standing(2).copy(target={"world": [0.3, 0.0, 1.0]})
        >>> w = place_motion(m, [1.0, 2.0, 0.0], quat_from_yaw(np.pi / 2))
        >>> w.root_pos[0].astype(float).round(3).tolist(), np.round(w.target["world"], 3).tolist()
        ([1.0, 2.0, 0.793], [1.0, 2.3, 1.0])
    """
    from agentic_humanoids.frames import quat_mul, quat_to_mat

    t = np.asarray(pos, dtype=np.float64).reshape(3)
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    r = quat_to_mat(q)
    root_pos = m.root_pos.astype(np.float64) @ r.T + t
    root_quat = quat_mul(np.broadcast_to(q, m.root_quat.shape), m.root_quat.astype(np.float64))
    tgt = dict(m.target)
    if tgt.get("world") is not None:
        tgt["world"] = (r @ np.asarray(tgt["world"], dtype=np.float64) + t).tolist()
    return m.copy(root_pos=root_pos.astype(np.float32), root_quat=root_quat.astype(np.float32), target=tgt)


def ee_contact_point(m: CanonicalMotion, frame: int | None = None) -> np.ndarray:
    """FK position (world of the motion) of ``m.end_effector`` (rubber-hand origin) at ``frame`` (default contact).

    Example:
        >>> m = CanonicalMotion.standing(3).copy(end_effector="right_rubber_hand", contact_frame=1)
        >>> ee_contact_point(m).shape
        (3,)
    """
    from agentic_humanoids.adapter.fk import effector_pos

    c = int(m.contact_frame if frame is None else frame)
    return effector_pos(m.q[c : c + 1].astype(np.float64), m.root_pos[c : c + 1].astype(np.float64),
                        m.root_quat[c : c + 1].astype(np.float64), m.end_effector or "right_rubber_hand")[0]  # fmt: skip
