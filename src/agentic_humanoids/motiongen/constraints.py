"""Generic constraint builder (plan_generalist_mvp M1): constraint list + contact rule -> OmniControl control array.

Replaces the per-template hint functions (``hints.TEMPLATES``, kept as the parity oracle) with data: a
:class:`~agentic_humanoids.schemas.skill.ConstraintPreset` from ``configs/motiongen/constraint_presets.yaml``. The
output is bit-identical to the template functions (``tests/unit/test_motiongen_constraints_parity.py``): every value is
computed with the same floating-point operations in the same order (set the window to target + offset, then add the
ramp array in place). numpy + pydantic only (no torch/jax).

Axes: constraints use robot axes ``fwd``/``left``/``up``; the target and the output are in the generator frame,
HumanML3D for DreamControl (x lateral = left, y up, z forward), mapped by :data:`HML_AXES`.

Example:
    >>> p = load_presets()["wrist_press"]
    >>> ctl, ids, t = build_control(p, [0.1, 1.15, 1.6], name="wrist_press")
    >>> ctl.shape, ids.tolist(), t, ctl[0, t].tolist(), [round(float(v), 3) for v in ctl[0, t + 40]]
    ((1, 196, 3), [21], 80, [0.1, 1.15, 1.6], [0.1, 1.15, 1.4])
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from agentic_humanoids.common.errors import AHError, invalid_request
from agentic_humanoids.schemas.skill import ConstraintPreset

from .config import repo_root

__all__ = ["HML_AXES", "build_control", "load_presets", "preset_impl", "default_presets_path", "N_FRAMES"]

N_FRAMES = 196
#: robot axis -> index of the HumanML3D (generator) frame: x lateral (= robot left), y up, z forward.
HML_AXES: dict[str, int] = {"left": 0, "up": 1, "fwd": 2}


def default_presets_path() -> Path:
    """``configs/motiongen/constraint_presets.yaml``.

    Example:
        >>> default_presets_path().name
        'constraint_presets.yaml'
    """
    return repo_root() / "configs" / "motiongen" / "constraint_presets.yaml"


@lru_cache(maxsize=8)
def _load(path: str, mtime_ns: int) -> tuple[str, dict[str, ConstraintPreset]]:
    doc = yaml.safe_load(Path(path).read_text())
    impl = str(doc.get("preset_impl", "constraints"))
    if impl not in ("constraints", "legacy"):
        raise ValueError(f"{path}: preset_impl must be 'constraints' or 'legacy', got {impl!r}")
    return impl, {k: ConstraintPreset.model_validate(v) for k, v in (doc.get("presets") or {}).items()}


def load_presets(path: str | Path | None = None) -> dict[str, ConstraintPreset]:
    """Validated presets ``{name: ConstraintPreset}`` (cached per file modification time).

    Example:
        >>> sorted(load_presets())[:3]
        ['foot_kick', 'pelvis_squat', 'pelvis_squat_fixed']
        >>> load_presets()["wrist_hold_lift"].joint_ids
        [21, 19]
    """
    p = Path(path) if path else default_presets_path()
    return _load(str(p), os.stat(p).st_mtime_ns)[1]


def preset_impl(path: str | Path | None = None) -> str:
    """``constraints`` (default: hints are built by :func:`build_control`) or ``legacy`` (the template functions).

    Example:
        >>> preset_impl()
        'constraints'
    """
    p = Path(path) if path else default_presets_path()
    return _load(str(p), os.stat(p).st_mtime_ns)[0]


def _target_axes(target: np.ndarray, axis_map: dict[str, int]) -> dict[str, float]:
    return {ax: float(target[i]) for ax, i in axis_map.items()}


def _check(preset: ConstraintPreset, t: int, n_frames: int, name: str) -> None:
    tc = preset.t_contact
    if tc.check is None:
        return
    lo, hi = t + int(tc.check[0]), t + int(tc.check[1])
    if lo < 0 or hi > n_frames:
        msg = (f"{name}: contact frame {t} out of range for {n_frames} frames "
               f"(target z outside what the schedule supports)") if tc.check_message == "contact" else (
               f"{name}: hint window [{lo}, {hi}) outside {n_frames} frames")
        raise AHError(invalid_request(msg, stage="request"))


def build_control(preset: ConstraintPreset, target: Sequence[float], n_frames: int = N_FRAMES,
                  axis_map: dict[str, int] | None = None, name: str = "preset") -> tuple[np.ndarray, np.ndarray, int]:
    """Control array of a preset for one target (same contract as a ``hints.TEMPLATES`` function).

    Args:
        preset: constraints + contact rule.
        target: (3,) target in the generator frame (HumanML3D x lateral, y up, z forward; metres, human scale).
        n_frames: clip length (196 upstream).
        axis_map: robot axis -> generator index (default :data:`HML_AXES`).
        name: preset name for error messages.

    Returns:
        ``(control (J, n_frames, 3) float64, joint_ids (J,) int, t_contact)``; joints in first-appearance order.
        Frames a joint is not constrained on stay exactly 0 (upstream's mask convention). Raises ``AHError``
        ``INVALID_REQUEST`` when the contact rule's ``check`` window does not fit in ``n_frames``, or when a window
        would start before frame 0 or a ramp window would run past the clip (a defensive guard: the schema and the
        ``check`` rule normally refuse these first).

    Example:
        >>> ctl, ids, t = build_control(load_presets()["wrist_press_stand"], [-0.1, 1.125, 0.4])
        >>> ids.tolist(), t, int((ctl[0].sum(-1) != 0).sum()), float(ctl[1, 0, 1]), round(float(ctl[0, 20, 2]), 3)
        ([21, 0], 30, 30, 0.95, 0.35)
    """
    amap = axis_map or HML_AXES
    tgt = np.asarray(target, dtype=float).reshape(3)
    tax = _target_axes(tgt, amap)
    t = preset.t_contact.frame(tax)
    _check(preset, t, n_frames, name)
    ids = preset.joint_ids
    control = np.zeros((len(ids), n_frames, 3))
    for c in preset.constraints:
        arr = control[ids.index(c.joint_id)]
        a = c.window[0] + (t if c.rel == "contact" else 0)
        b = None if c.window[1] == "end" else c.window[1] + (t if c.rel == "contact" else 0)
        if a < 0 or (c.ramp and b > n_frames):   # schema + check rule should prevent this; never slice silently
            raise AHError(invalid_request(f"{name}: hint window [{a}, {b}) of {c.joint} outside {n_frames} frames "
                                          f"(contact frame {t})", stage="request"))
        point = [0.0, 0.0, 0.0]
        for ax, i in amap.items():
            src = c.pos if c.pos == "target" else c.pos.get(ax, 0.0)   # an omitted axis stays 0 (+ offset)
            v = tax[ax] if src == "target" else float(src)
            if ax in c.offset:
                v = v + float(c.offset[ax])
            point[i] = v
        if c.offset_polar is not None:
            r, deg, a1, a2 = c.offset_polar
            th = np.deg2rad(float(deg))
            point[amap[a1]] = point[amap[a1]] + float(r) * np.cos(th)
            point[amap[a2]] = point[amap[a2]] + float(r) * np.sin(th)
        arr[a:b] = point
        for ax, (start, stop, frames) in c.ramp.items():
            k = np.arange(int(frames))
            if c.ramp_form == "lerp":
                ramp = k * (float(stop) - float(start)) / int(frames)
                if float(start) != 0.0:
                    ramp = ramp + float(start)
            else:  # descend: start (1 - k / frames) -> 0
                ramp = float(start) * (1.0 - k / float(frames))
            arr[a:b, amap[ax]] += ramp
    return control, np.array(ids), int(t)
