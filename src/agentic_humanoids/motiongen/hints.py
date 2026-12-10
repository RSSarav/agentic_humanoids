"""Generic hint builder reproducing the upstream hint functions bit-exactly (issue 032.1). numpy only (no torch/jax).

ADAPTED FROM ``submodules/DreamControl/TrajGen/utils/text_control_example.py`` (DreamControl commit ``ec28b508``):

=================  ================================================  =====================================
template           upstream function (line)                          schedule (frames at 20 Hz, 196 total)
=================  ================================================  =====================================
``wrist_press``    ``wrist_press_button`` (:943)                     joint 21 = target on ``[t,t+20)``, and from
                                                                     ``t+40`` to the end = target with hml z - 0.2;
                                                                     ``t = 70 + int(20 (z-1.4)/0.4)``
``wrist_press_stand`` ``wrist_press_button_real`` (:991)             joint 21 = target on ``[30,50)`` plus a 10-frame
                                                                     ramp on ``[20,30)`` (z offset -0.05 -> -0.005);
                                                                     joint 0 (pelvis) = (0, 0.95, 0) for all frames
``wrist_hold_lift`` ``wrist_text_hold`` (:1173)                      joints 21 and 19 (elbow = wrist - 0.26(cos,sin)(pi/4)
                                                                     in x,z) on ``[t,t+20)``; wrist from ``t+40`` = target
                                                                     with y + 0.2; ``t = int(50 + (z-1) 10/0.2)``
``foot_kick``      ``foot_kick`` (:800)                              joint 11 = (0, y, z) on frames ``[17,40)``
``pelvis_squat``   ``pelvis_squat_real`` (:654), indices 0-4         joint 0 (pelvis) = target on ``[36,44)``; upstream
                                                                     targets (0, 0.4, z), z in {-0.2,...,0}
``pelvis_squat_short`` ``pelvis_squat_real`` (:654), indices 5-9     joint 0 = target on ``[38,42)``
``wrist_punch``    ``wrist_boxing`` (:1132)                          joint 21 = target on ``[20,40)``; upstream box
                                                                     x [-0.2,0], y [1.0,1.5], z [1.2,1.5]
``wrist_reach_hold`` (new, no upstream function)                     joint 21 = target on ``[t, 196)``, same ``t`` as
                                                                     ``wrist_press`` (press without the z - 0.2 retract)
``wrist_lift_stand`` / ``wrist_top_lift_stand`` / ``wrist_ground_pick``  pick templates (038/039/040), defined in
                                                                     :mod:`.pick.hint_templates` (``wrist_lift_stand``
                                                                     generalises ``wrist_text_lift_real`` :1227)
=================  ================================================  =====================================

Since M1 (plan_generalist_mvp) :func:`build_hint` builds the control array from the named **constraint preset** in
``configs/motiongen/constraint_presets.yaml`` (:func:`agentic_humanoids.motiongen.constraints.build_control`); the
template functions above stay as the bit-exact oracle (``tests/unit/test_motiongen_constraints_parity.py``) and as the
fallback selected by ``preset_impl: legacy`` in that file. A skill's ``hint_template`` is the preset name.

Templates are pure functions of the target (HumanML3D axes: x lateral, y up, z forward, metres); there is no RNG inside.
Normalisation uses ``dataset/humanml_spatial_norm/{Mean_raw,Std_raw}.npy`` exactly like upstream; the mask is
``control.sum(-1) != 0`` evaluated *before* normalisation. A hint whose three coordinates sum to exactly 0 would be
silently dropped by upstream, so such targets are rejected with ``INVALID_REQUEST``.

Example:
    >>> from agentic_humanoids.motiongen.registry import load_registry
    >>> r = build_hint(load_registry().get("press_button"), [0.1, 1.15, 1.6])
    >>> r.text.startswith("a person walks"), r.hint.shape, r.mask.shape, r.meta["t_contact"], r.meta["extrapolation"]
    (True, (196, 66), (196, 22), 80, False)
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from os.path import join as pjoin
from typing import Callable, Sequence

import numpy as np

from agentic_humanoids.common.errors import AHError, invalid_request

from .config import load_config, trajgen_root

__all__ = ["HintResult", "build_hint", "TEMPLATES", "denormalize_hint", "spatial_norm"]

N_FRAMES = 196
N_JOINTS = 22


@dataclass
class HintResult:
    """Output of :func:`build_hint`.

    ``text`` prompt; ``hint`` (n_frames, 66) float32 normalised control tensor (model input); ``mask`` (n_frames, 22)
    bool of controlled joint/frames; ``meta`` ``{template, t_contact, extrapolation, joint_ids, box_distance_m}``.

    Example:
        >>> from agentic_humanoids.motiongen.registry import load_registry
        >>> r = build_hint(load_registry().get("press_button"), [-0.15, 1.15, 1.2])
        >>> r.hint.shape, r.hint.dtype.name, r.mask.shape
        ((196, 66), 'float32', (196, 22))
    """

    text: str
    hint: np.ndarray
    mask: np.ndarray
    meta: dict


@lru_cache(maxsize=1)
def spatial_norm() -> tuple[np.ndarray, np.ndarray]:
    """``(raw_mean, raw_std)`` (66,) float32 from ``dataset/humanml_spatial_norm`` of the upstream tree.

    Example:
        >>> m, s = spatial_norm()
        >>> m.shape, s.shape, m.dtype
        ((66,), (66,), dtype('float32'))
    """
    base = trajgen_root(load_config()) / "dataset" / "humanml_spatial_norm"
    return np.load(pjoin(base, "Mean_raw.npy")), np.load(pjoin(base, "Std_raw.npy"))


def _normalise(control: np.ndarray, joint_id: np.ndarray, n_frames: int) -> np.ndarray:
    """Upstream normalisation block, verbatim semantics. ``control`` (J, n_frames, 3), ``joint_id`` (J,) or scalar."""
    raw_mean, raw_std = spatial_norm()
    control = control[None]                                            # leading sample axis like upstream
    control_full = np.zeros((1, n_frames, N_JOINTS, 3)).astype(np.float32)
    for i in range(len(control)):
        mask = control[i].sum(-1) != 0
        control_ = (control[i] - raw_mean.reshape(N_JOINTS, 1, 3)[joint_id]) / raw_std.reshape(N_JOINTS, 1, 3)[joint_id]
        control_ = control_ * mask[..., np.newaxis]
        control_full[i, :, joint_id, :] = control_
    return control_full.reshape((1, n_frames, -1))[0]


def _check_t(t: int, lo_len: int, n_frames: int, name: str) -> None:
    if t < 0 or t + lo_len > n_frames:
        raise AHError(invalid_request(f"{name}: contact frame {t} out of range for {n_frames} frames "
                                      f"(target z outside what the schedule supports)", stage="request"))


def _wrist_press(target: np.ndarray, n_frames: int):
    x, y, z = (float(v) for v in target)
    t = 70 + int(20 * (z - 1.4) / 0.4)
    _check_t(t, 40, n_frames, "wrist_press")
    pt = [t, x, y, z]
    hint = np.zeros((n_frames, 3))
    hint[pt[0]:pt[0] + 20] = pt[1:]
    hint[pt[0] + 40:] = pt[1:]
    hint[pt[0] + 40:, 2] -= 0.2
    return np.stack([hint]), np.array([21]), t


def _wrist_press_stand(target: np.ndarray, n_frames: int):
    x, y, z = (float(v) for v in target)
    pt = [30, x, y, z]
    hint = np.zeros((n_frames, 3))
    hint_pelvis = np.zeros((n_frames, 3))
    hint_pelvis[:, 1] = 0.95
    hint[pt[0]:pt[0] + 20] = pt[1:]
    hint[pt[0] - 10:pt[0]] = pt[1:]
    hint[pt[0] - 10:pt[0], 2] += np.arange(10) * 0.05 / 10. - 0.05
    return np.stack([hint, hint_pelvis]), np.array([21, 0]), 30


def _wrist_hold_lift(target: np.ndarray, n_frames: int):
    x, y, z = (float(v) for v in target)
    t = int(50 + (z - 1.) * 10 / 0.2)
    _check_t(t, 40, n_frames, "wrist_hold_lift")
    theta = np.pi / 4.
    pt = [t, x, y, z]
    pt_elbow = [pt[0], pt[1] - 0.26 * np.cos(theta), pt[2], pt[3] - 0.26 * np.sin(theta)]
    hint = np.zeros((n_frames, 3))
    hint_elbow = np.zeros((n_frames, 3))
    hint[pt[0]:pt[0] + 20] = pt[1:]
    hint_elbow[pt_elbow[0]:pt_elbow[0] + 20] = pt_elbow[1:]
    hint[pt[0] + 40:] = pt[1:]
    hint[pt[0] + 40:, 1] += 0.2
    return np.stack([hint, hint_elbow]), np.array([21, 19]), t


def _foot_kick(target: np.ndarray, n_frames: int):
    x, y, z = (float(v) for v in target)
    hint = np.zeros((n_frames, 3))
    hint[30] = [x, y, z]
    hint[17:40] = hint[30:31]
    return np.stack([hint]), np.array([11]), 30


def _wrist_reach_hold(target: np.ndarray, n_frames: int):
    x, y, z = (float(v) for v in target)
    t = 70 + int(20 * (z - 1.4) / 0.4)
    _check_t(t, 40, n_frames, "wrist_reach_hold")
    hint = np.zeros((n_frames, 3))
    hint[t:] = [x, y, z]
    return np.stack([hint]), np.array([21]), t


def _pelvis_squat_hold(half: int):
    def tmpl(target: np.ndarray, n_frames: int):
        hint = np.zeros((n_frames, 3))
        hint[40 - half:40 + half] = [float(v) for v in target]
        return np.stack([hint]), np.array([0]), 40
    return tmpl


def _wrist_punch(target: np.ndarray, n_frames: int):
    hint = np.zeros((n_frames, 3))
    hint[20:40] = [float(v) for v in target]
    return np.stack([hint]), np.array([21]), 30


#: template id -> function(target (3,), n_frames) -> (control (J,n,3), joint_ids (J,), t_contact)
TEMPLATES: dict[str, Callable] = {
    "wrist_press": _wrist_press,
    "wrist_press_stand": _wrist_press_stand,
    "wrist_hold_lift": _wrist_hold_lift,
    "foot_kick": _foot_kick,
    "wrist_reach_hold": _wrist_reach_hold,
    "pelvis_squat": _pelvis_squat_hold(4),        # 161 (upstream squat indices 0-4)
    "pelvis_squat_short": _pelvis_squat_hold(2),  # 161 (upstream squat indices 5-9)
    "wrist_punch": _wrist_punch,                  # 160
}

# pick templates (issues 038/039/040; numbers in configs/motiongen/pick.yaml): wrist_lift_stand, wrist_top_lift_stand,
# wrist_ground_pick -- see motiongen/pick/hint_templates.py for their schedules
from .pick.hint_templates import PICK_TEMPLATES  # noqa: E402

TEMPLATES.update(PICK_TEMPLATES)


def build_hint(skill_spec, target_hml3d: Sequence[float], n_frames: int = N_FRAMES) -> HintResult:
    """Build the OmniControl text + spatial hint for an arbitrary HumanML3D target.

    Args:
        skill_spec: a registry ``SkillSpec`` (provides prompt, preset/template id, hint box).
        target_hml3d: (x lateral, y up, z forward) metres in HumanML3D axes (use ``hint_frame.to_hint_frame``).
        n_frames: 196 (upstream hard-codes it).

    Returns:
        :class:`HintResult`. Targets outside the upstream sampling box are *not* an error: ``meta["extrapolation"]``
        is True (callers decide). Targets whose coordinates sum to exactly 0 raise ``INVALID_REQUEST``.

    Example:
        >>> from agentic_humanoids.motiongen.registry import load_registry
        >>> r = build_hint(load_registry().get("press_button_stand"), [-0.1, 1.125, 0.40])
        >>> r.meta["joint_ids"], r.meta["t_contact"], int(r.mask[:, 21].sum()), int(r.mask[:, 0].sum())
        ([21, 0], 30, 30, 196)
    """
    from .constraints import build_control, load_presets, preset_impl

    name = skill_spec.hint_template or ""
    if preset_impl() == "legacy":
        tmpl = TEMPLATES.get(name)
    else:  # data path: the named preset of configs/motiongen/constraint_presets.yaml (bit-identical, M1 parity test)
        preset = load_presets().get(name)
        tmpl = None if preset is None else (lambda tg, n: build_control(preset, tg, n, name=name))
    if tmpl is None:
        raise AHError(invalid_request(f"skill '{skill_spec.skill_id}' has no hint template "
                                      f"(hint_template={skill_spec.hint_template})", stage="request"))
    target = np.asarray(target_hml3d, dtype=float).reshape(3)
    if not np.all(np.isfinite(target)):
        raise AHError(invalid_request("target contains non-finite values", stage="request"))
    if float(target.sum()) == 0.0:
        raise AHError(invalid_request("target coordinates sum to exactly 0: upstream mask would drop it",
                                      stage="request"))
    control, joint_id, t_contact = tmpl(target, n_frames)
    hint = _normalise(control, joint_id, n_frames)
    mask = hint.reshape(n_frames, N_JOINTS, 3).sum(-1) != 0     # same rule the model's guide() applies
    box = skill_spec.hint_box_hml
    extrap, dist = False, 0.0
    if box is not None:
        lo, hi = np.asarray(box.lo), np.asarray(box.hi)
        dist = float(np.max(np.maximum(lo - target, 0.0) + np.maximum(target - hi, 0.0)))
        extrap = dist > 1e-9
    return HintResult(text=skill_spec.text_prompt or "", hint=hint.astype(np.float32), mask=mask,
                      meta={"template": skill_spec.hint_template, "t_contact": int(t_contact),
                            "extrapolation": bool(extrap), "joint_ids": [int(j) for j in joint_id],
                            "box_distance_m": dist})


def denormalize_hint(hint: np.ndarray) -> np.ndarray:
    """Normalised hint (N, 196, 66) -> absolute HumanML3D (N, 196, 22, 3), masked (upstream ``generate.py:150-157``).

    Example:
        >>> from agentic_humanoids.motiongen.registry import load_registry
        >>> h = build_hint(load_registry().get("press_button"), [0.1, 1.15, 1.6]).hint
        >>> d = denormalize_hint(h[None])
        >>> d.shape, bool(np.allclose(d[0, 80, 21], [0.1, 1.15, 1.6], atol=1e-6))
        ((1, 196, 22, 3), True)
    """
    raw_mean, raw_std = spatial_norm()
    hint = np.asarray(hint)
    n_f = hint.shape[1]
    mask = hint.reshape(hint.shape[0], n_f, N_JOINTS, 3).sum(-1) != 0
    out = hint * raw_std + raw_mean
    out = out.reshape(hint.shape[0], n_f, N_JOINTS, 3) * mask[..., None]
    return out
