"""Map renderer segmentation ids (RTX prim paths / MuJoCo geom names) to our object indices. Pure numpy.

Rules are an ordered ``{substring: object_id}`` mapping (``configs/perception.yaml: capture.seg_labels``); the first
substring contained in a label wins. Object indices are assigned in rule order starting at 1; 0 = background.

Example:
    >>> import numpy as np
    >>> seg = np.array([[0, 5], [7, 9]])
    >>> names = {"5": "/World/envs/env_0/ButtonScene/button_cap/visuals", "7": "/World/envs/env_0/Robot/torso_link/x",
    ...          "9": "/World/envs/env_0/ButtonScene/button_base/visuals", "0": "BACKGROUND"}
    >>> idx, labels = map_segmentation(seg, names, {"button_cap": "button_1", "button_base": "wall_1", "/Robot/": "robot"})
    >>> idx.tolist(), labels
    ([[0, 1], [3, 2]], {1: 'button_1', 2: 'wall_1', 3: 'robot'})
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def object_indices(rules: Mapping[str, str]) -> dict[str, int]:
    """Object id -> index (1-based, rule order, duplicates share the first index).

    Example:
        >>> object_indices({"a": "x", "b": "y", "c": "x"})
        {'x': 1, 'y': 2}
    """
    out: dict[str, int] = {}
    for obj in rules.values():
        if obj not in out:
            out[obj] = len(out) + 1
    return out


def classify_label(label: str, rules: Mapping[str, str]) -> str | None:
    """Object id for one renderer label (prim path / geom name) or None.

    Example:
        >>> classify_label("/World/ground/Environment", {"/World/ground": "ground"})
        'ground'
    """
    for sub, obj in rules.items():
        if sub in label:
            return obj
    return None


def map_segmentation(seg, id_to_label: Mapping[str, str], rules: Mapping[str, str]) -> tuple[np.ndarray, dict[int, str]]:
    """Renderer id image + id->label dict -> (object index image int32, index->object id).

    Example:
        >>> idx, lab = map_segmentation(np.array([[3]]), {"3": "geom_button_cap"}, {"button_cap": "button_1"})
        >>> idx.tolist(), lab
        ([[1]], {1: 'button_1'})
    """
    seg = np.asarray(seg)
    index_of = object_indices(rules)
    lut_keys, lut_vals = [], []
    for k, label in id_to_label.items():
        obj = classify_label(str(label), rules)
        if obj is not None:
            lut_keys.append(int(k))
            lut_vals.append(index_of[obj])
    out = np.zeros(seg.shape, np.int32)
    for k, v in zip(lut_keys, lut_vals):
        out[seg == k] = v
    return out, {v: k for k, v in index_of.items()}
