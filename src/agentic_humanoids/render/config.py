"""Loads ``configs/render.yaml`` (defaults) with per-call overrides."""
from __future__ import annotations

import copy
import os
from typing import Any, Dict, Optional

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_DEFAULT: Dict[str, Any] = {
    "mjcf": "submodules/GR00T-WholeBodyControl/gear_sonic/data/assets/robot_description/mjcf/g1_29dof_rev_1_0.xml",
    "size": [320, 240], "out_fps": 25, "max_out_fps": 30, "crf": 28,
    "camera": {"track": True, "distance": 3.0, "azimuth": 135.0, "elevation": -15.0, "lookat_z": 0.8,
               "smooth_s": 0.5},
    "ghost": {"alpha": 0.35, "rgb": [0.2, 0.9, 0.3]},
    "overlay": {"font_size": 12, "text_rgb": [255, 255, 255]},
    "max_clip_bytes": 3000000,
}


def _merge(base: dict, over: Optional[dict]) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(overrides: Optional[dict] = None) -> Dict[str, Any]:
    """Return render config = built-in defaults < ``configs/render.yaml`` < ``overrides``.

    Example:
        >>> cfg = load_config({"size": [64, 48]})
        >>> cfg["size"], cfg["camera"]["distance"]
        ([64, 48], 3.0)
    """
    cfg = copy.deepcopy(_DEFAULT)
    path = os.path.join(REPO, "configs", "render.yaml")
    if os.path.exists(path):
        try:
            import yaml
            with open(path) as fh:
                cfg = _merge(cfg, yaml.safe_load(fh) or {})
        except Exception:  # noqa: BLE001  (yaml missing/corrupt -> built-in defaults)
            pass
    return _merge(cfg, overrides)


def mjcf_path(cfg: dict) -> str:
    """Absolute path of the robot MJCF named in ``cfg`` (relative paths resolve against the repo root)."""
    p = cfg["mjcf"]
    return p if os.path.isabs(p) else os.path.join(REPO, p)
