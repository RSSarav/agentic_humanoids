"""M0e probe helpers: free-text (no spatial hint) OmniControl -> retarget -> adapter -> SONIC survival.

The probe asks one question: if the agent could say "a person waves with the right hand" and nothing else, how often
does the existing pipeline produce a motion that the adapter accepts and SONIC tracks without falling? The numbers live
in ``configs/motiongen/free_motion_probe.yaml`` (prompts, K, seeds, decision threshold); the stages run in
``scripts/motiongen/probe_free_motion.py``.

What is here:

* :func:`load_probe_config` - the validated probe config (pydantic, any env).
* :func:`make_free_postprocess` - the generic ``ButtonRetargeter.retarget`` hook: no grab detection, no freeze, no
  task filters; only the ground shift (lowest link origin at z = 0, the DreamControl convention the adapter expects)
  and a nominal contact frame (the adapter needs one). trajgen env only (torch, retarget helpers), imported lazily.
* :func:`issue_codes`, :func:`select_for_tracking`, :func:`key_frames`, :func:`tile_sheet`, :func:`summarize` - pure
  python/numpy bookkeeping, unit-tested on the CPU.

Example:
    >>> cfg = load_probe_config()
    >>> len(cfg.prompts), cfg.k, cfg.decision.go_survival_min
    (20, 4, 0.7)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

from .config import repo_root

__all__ = [
    "ProbeConfig", "load_probe_config", "make_free_postprocess", "issue_codes", "select_for_tracking",
    "key_frames", "tile_sheet", "summarize",
]  # fmt: skip


class TrackCfg(BaseModel):
    """SONIC tracking settings of the probe (see the YAML for meanings).

    Example:
        >>> TrackCfg().per_prompt
        2
    """

    model_config = ConfigDict(extra="forbid")
    per_prompt: int = Field(2, ge=1)
    seed: int = 0
    lead_in_s: float = Field(1.0, ge=0.0)
    extra_hold_s: float = Field(1.0, ge=0.0)
    max_extra_s: float = Field(10.0, ge=0.0)
    tracker_overrides: dict[str, Any] = Field(default_factory=dict)


class RenderCfg(BaseModel):
    """Contact-sheet settings.

    Example:
        >>> RenderCfg().n_cols
        6
    """

    model_config = ConfigDict(extra="forbid")
    n_cols: int = Field(6, ge=1)
    size: tuple[int, int] = (192, 160)
    fps_out: float = Field(5.0, gt=0.0)


class DecisionCfg(BaseModel):
    """Pre-registered GO rule.

    Example:
        >>> DecisionCfg().go_survival_min
        0.7
    """

    model_config = ConfigDict(extra="forbid")
    go_survival_min: float = Field(0.7, ge=0.0, le=1.0)


class ProbeConfig(BaseModel):
    """``configs/motiongen/free_motion_probe.yaml``.

    Example:
        >>> ProbeConfig(prompts=["a person bows"]).ground
        'per_frame'
    """

    model_config = ConfigDict(extra="forbid")
    config_version: int = 1
    out_dir: str = "runs/motiongen/free_probe/v1"
    seed: int = Field(0, ge=0)
    k: int = Field(4, ge=1, le=32)
    respacing: str | None = "ddim100"
    cfg_scale: float = Field(2.5, gt=0.0)
    retarget_weights: Literal["approach", "stand"] = "approach"
    ground: Literal["per_frame", "clip_min"] = "per_frame"
    contact_frame_fraction: float = Field(0.5, ge=0.0, le=1.0)
    adapter_task: str = "Button_Press"
    adapter_kind: Literal["sim", "real"] = "sim"
    track: TrackCfg = Field(default_factory=TrackCfg)
    render: RenderCfg = Field(default_factory=RenderCfg)
    decision: DecisionCfg = Field(default_factory=DecisionCfg)
    prompts: list[str] = Field(min_length=1)


def load_probe_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> ProbeConfig:
    """Load and validate the probe YAML (default ``configs/motiongen/free_motion_probe.yaml``); shallow overrides.

    Example:
        >>> load_probe_config(overrides={"k": 2, "prompts": ["a person bows"]}).k
        2
    """
    p = Path(path) if path else repo_root() / "configs" / "motiongen" / "free_motion_probe.yaml"
    with open(p) as f:
        raw = yaml.safe_load(f)
    raw.update(overrides or {})
    return ProbeConfig(**raw)


def make_free_postprocess(chain, hand_joint: int, ground: str = "per_frame",
                          contact_frame_fraction: float = 0.5) -> Callable[..., Any]:  # fmt: skip
    """Generic ``postprocess(i, global_position, global_orientation, joints)`` hook for ``ButtonRetargeter.retarget``.

    Unlike the button / pick hooks it detects nothing, freezes nothing and rejects nothing: the solve output is kept,
    only shifted so the lowest link origin sits at z = 0 (``per_frame``: every frame, the upstream convention;
    ``clip_min``: one constant shift, which keeps flight phases). ``grab_idx`` is a nominal frame
    (``contact_frame_fraction`` of the clip) and ``hit_pos`` the right rubber hand there, so the adapter importer's
    tag/FK target check is consistent. trajgen env only.

    Example (trajgen env, after ``rt = ButtonRetargeter()``)::

        post = make_free_postprocess(rt.chain, rt.rc["right_hand_joint_index"])
        outs = rt.retarget(motion_xyz, None, "approach", postprocess=post)    # text-only samples
        outs[0].joints.shape, outs[0].grab_idx, outs[0].reject_reason          # ((195, 27), 97, None)
    """
    if ground not in ("per_frame", "clip_min"):
        raise ValueError(f"ground must be per_frame|clip_min, got {ground}")
    import torch

    from ..trajgen_env import ensure_retarget_helpers_on_path

    ensure_retarget_helpers_on_path()
    from retarget_helpers._utils import get_keypts, transform_keypts

    from .upstream_adapted.button_retarget import JOINT_NAMES_27, RetargetOut

    def post(i: int, global_position, global_orientation, joints) -> RetargetOut:
        keypts = get_keypts(joints, JOINT_NAMES_27, pk2_robot=chain)
        gk = transform_keypts(keypts, global_orientation, global_position)
        min_z = torch.min(gk[:, :, 2], dim=1).values                  # (T,) lowest link origin per frame
        shift = min_z if ground == "per_frame" else torch.full_like(min_z, float(torch.min(min_z)))
        global_position[:, 2] -= shift
        T = int(joints.shape[0])
        c = int(min(T - 1, max(0, round(contact_frame_fraction * (T - 1)))))
        hit = gk[c, hand_joint, :].clone()
        hit[2] -= shift[c]
        return RetargetOut(global_position=global_position.numpy().astype(np.float32),
                           global_orientation=global_orientation.numpy().astype(np.float32),
                           joints=joints.numpy().astype(np.float32),
                           hit_pos=hit.detach().numpy().astype(np.float32), grab_idx=c, reject_reason=None,
                           meta={"ground": ground, "ground_shift_range_m": [float(shift.min()), float(shift.max())],
                                 "height_span_m": float(min_z.max() - min_z.min())})  # fmt: skip

    return post


def issue_codes(validation: dict[str, Any] | None) -> tuple[list[str], list[str]]:
    """Sorted unique (error codes, warning codes) of an adapter validation dict (``CanonicalMotion.validation``).

    Example:
        >>> issue_codes({"errors": [{"code": "JOINT_LIMIT"}, {"code": "JOINT_LIMIT"}], "warnings": [{"code": "SKATE"}]})
        (['JOINT_LIMIT'], ['SKATE'])
        >>> issue_codes(None)
        ([], [])
    """
    v = validation or {}
    errs = sorted({str(i.get("code")) for i in v.get("errors", [])})
    warns = sorted({str(i.get("code")) for i in v.get("warnings", [])})
    return errs, warns


def select_for_tracking(records: list[dict[str, Any]], per_prompt: int) -> list[dict[str, Any]]:
    """Pick the samples to track: per prompt, ``per_prompt`` samples, adapter-valid first (fewest warnings, then
    lowest sample index), topped up with invalid ones (fewest errors) so every prompt is tracked at least once.

    Records need ``prompt_idx``, ``sample_idx``, ``valid``, ``n_errors``, ``n_warnings``; records with
    ``motion_path`` None (import failed) are never picked.

    Example:
        >>> recs = [dict(prompt_idx=0, sample_idx=s, valid=v, n_errors=e, n_warnings=w, motion_path="x")
        ...         for s, v, e, w in [(0, False, 2, 0), (1, True, 0, 3), (2, True, 0, 1), (3, False, 1, 0)]]
        >>> [r["sample_idx"] for r in select_for_tracking(recs, 2)]
        [2, 1]
        >>> [r["sample_idx"] for r in select_for_tracking([r for r in recs if not r["valid"]], 1)]
        [3]
    """
    by_prompt: dict[int, list[dict[str, Any]]] = {}
    for r in records:
        if r.get("motion_path") is None:
            continue
        by_prompt.setdefault(int(r["prompt_idx"]), []).append(r)
    out: list[dict[str, Any]] = []
    for p in sorted(by_prompt):
        rs = sorted(by_prompt[p], key=lambda r: (not r["valid"], r["n_errors"], r["n_warnings"], r["sample_idx"]))
        out.extend(rs[:per_prompt])
    return out


def key_frames(n_frames: int, n_cols: int) -> list[int]:
    """``n_cols`` evenly spaced frame indices over ``[0, n_frames - 1]`` (first and last included).

    Example:
        >>> key_frames(50, 4)
        [0, 16, 33, 49]
        >>> key_frames(3, 5)
        [0, 0, 1, 2, 2]
    """
    if n_frames < 1:
        raise ValueError("n_frames must be >= 1")
    return [int(round(x)) for x in np.linspace(0, n_frames - 1, n_cols)]


def tile_sheet(rows: list[np.ndarray], label_h: int = 0, pad: int = 2) -> np.ndarray:
    """Tile per-prompt frame strips into one uint8 image.

    Args:
        rows: each (n_cols, H, W, 3) uint8 (same shape for all rows).
        label_h: blank band (white) above each row for a caption drawn by the caller.
        pad: white padding between tiles.

    Returns:
        (n_rows * (label_h + H + pad), n_cols * (W + pad), 3) uint8.

    Example:
        >>> s = tile_sheet([np.zeros((3, 4, 5, 3), np.uint8)] * 2, label_h=6, pad=1)
        >>> s.shape, int(s[0, 0, 0]), int(s[6, 0, 0])
        ((22, 18, 3), 255, 0)
    """
    if not rows:
        raise ValueError("no rows")
    n, h, w, _ = rows[0].shape
    rh, cw = label_h + h + pad, w + pad
    sheet = np.full((len(rows) * rh, n * cw, 3), 255, np.uint8)
    for i, r in enumerate(rows):
        if r.shape != rows[0].shape:
            raise ValueError(f"row {i} has shape {r.shape}, expected {rows[0].shape}")
        for j in range(n):
            y, x = i * rh + label_h, j * cw
            sheet[y:y + h, x:x + w] = r[j]
    return sheet


def _rate(num: int, den: int) -> float | None:
    return None if den == 0 else round(num / den, 4)


def summarize(gen: list[dict[str, Any]], track: list[dict[str, Any]], prompts: list[str],
              go_survival_min: float) -> dict[str, Any]:  # fmt: skip
    """Aggregate the generate and track records into the probe numbers and the GO / NO-GO decision.

    ``survival`` = tracked runs with ``status == 'ok'`` / tracked runs (the pre-registered rate); ``no_fall`` counts
    runs whose status is not ``fell`` (a fault or timeout is not a fall but is not a survival either).

    Example:
        >>> gen = [dict(prompt_idx=0, sample_idx=s, valid=s < 3, error_codes=[] if s < 3 else ["JOINT_VEL"])
        ...        for s in range(4)]
        >>> trk = [dict(prompt_idx=0, sample_idx=0, valid=True, status="ok"),
        ...        dict(prompt_idx=0, sample_idx=1, valid=True, status="fell")]
        >>> s = summarize(gen, trk, ["a person bows"], 0.7)
        >>> s["adapter_valid"], s["survival"], s["decision"]
        ({'n': 3, 'of': 4, 'rate': 0.75}, {'n': 1, 'of': 2, 'rate': 0.5}, 'NO-GO')
        >>> s["per_prompt"][0]["valid"], s["per_prompt"][0]["survived"], s["error_code_counts"]
        ('3/4', '1/2', {'JOINT_VEL': 1})
    """
    n_valid = sum(bool(r.get("valid")) for r in gen)
    ok = [r for r in track if r.get("status") == "ok"]
    fell = [r for r in track if r.get("status") == "fell"]
    tv = [r for r in track if r.get("valid")]
    codes: dict[str, int] = {}
    for r in gen:
        for c in r.get("error_codes", []):
            codes[c] = codes.get(c, 0) + 1
    statuses: dict[str, int] = {}
    for r in track:
        statuses[str(r.get("status"))] = statuses.get(str(r.get("status")), 0) + 1
    per = []
    for i, p in enumerate(prompts):
        g = [r for r in gen if r["prompt_idx"] == i]
        t = [r for r in track if r["prompt_idx"] == i]
        per.append({"prompt_idx": i, "prompt": p, "valid": f"{sum(bool(r.get('valid')) for r in g)}/{len(g)}",
                    "survived": f"{sum(r.get('status') == 'ok' for r in t)}/{len(t)}",
                    "statuses": [r.get("status") for r in t]})
    surv = _rate(len(ok), len(track))
    return {
        "adapter_valid": {"n": n_valid, "of": len(gen), "rate": _rate(n_valid, len(gen))},
        "prompts_with_valid": sum(1 for x in per if not x["valid"].startswith("0/")),
        "survival": {"n": len(ok), "of": len(track), "rate": surv},
        "no_fall": {"n": len(track) - len(fell), "of": len(track), "rate": _rate(len(track) - len(fell), len(track))},
        "survival_valid_only": {"n": sum(r.get("status") == "ok" for r in tv), "of": len(tv),
                                "rate": _rate(sum(r.get("status") == "ok" for r in tv), len(tv))},
        "status_counts": statuses,
        "error_code_counts": dict(sorted(codes.items())),
        "go_survival_min": go_survival_min,
        "decision": "n/a" if surv is None else ("GO" if surv >= go_survival_min else "NO-GO"),
        "per_prompt": per,
    }  # fmt: skip
