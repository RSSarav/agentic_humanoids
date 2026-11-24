"""Observation / target noise injection (issue 095) for the H4 study (E4, issue 096).

Layers: ``target`` (the target vector handed to generation / re-grounding; the E4 main curves), ``depth_image`` (Gaussian +
dropout) and ``extrinsics`` (small-angle rotation + translation of the camera pose); the last two are used only when the
perception stack consumes them. Success and EE error are always measured against the TRUE target; both values are recorded.

Pairing rule: the draw comes from ``numpy.random.default_rng([spec.seed, generation_seed, cell_hash(cell)])`` so a
(cell, seed) pair gets the same draw in every arm, and a different generation seed gets a different draw.

Example:
    >>> spec = NoiseSpec(layer="target", sigma_m=0.02, axis="iso", seed=95)
    >>> noisy, rec = apply_target_noise([0.3, -0.2, 1.0], spec, rng_for(spec, 0, "z1.00_y-0.20_d0.30"))
    >>> rec["layer"], rec["true_value"], noisy == rec["noisy_value"], noisy != rec["true_value"]
    ('target', [0.3, -0.2, 1.0], True, True)
    >>> apply_target_noise([0.3, -0.2, 1.0], NoiseSpec(layer="target", sigma_m=0.0), rng_for(spec, 0, "c"))[0]
    [0.3, -0.2, 1.0]
"""

from __future__ import annotations

import zlib
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

__all__ = ["NoiseSpec", "cell_hash", "rng_for", "apply_target_noise", "apply_depth_noise", "apply_extrinsic_noise", "load_noise_spec"]


class NoiseSpec(BaseModel):
    """Noise model (seeded). Units in the field names; ``axis`` applies to the target layer.

    ``axis``: ``iso`` (independent N(0, sigma) per axis), ``x``/``y``/``z`` (that axis only) or ``depth`` (camera forward
    projected on robot_base: ``depth_axis``, default x for the level torso camera).

    Example:
        >>> NoiseSpec(layer="target", sigma_m=0.04, axis="depth").depth_axis
        [1.0, 0.0, 0.0]
    """

    model_config = ConfigDict(extra="forbid")

    config_version: int = 1
    layer: Literal["target", "depth_image", "extrinsics"] = "target"
    kind: str = "gaussian"
    sigma_m: float = Field(default=0.0, ge=0)
    axis: Literal["iso", "x", "y", "z", "depth"] = "iso"
    depth_axis: list[float] = [1.0, 0.0, 0.0]
    sigma_depth_m: float = Field(default=0.0, ge=0)
    dropout_p: float = Field(default=0.0, ge=0, le=1)
    rot_sigma_deg: float = Field(default=0.0, ge=0)
    trans_sigma_m: float = Field(default=0.0, ge=0)
    seed: int = 95


def cell_hash(cell: str | None) -> int:
    """Stable 32-bit hash of a cell id (crc32), part of the RNG key.

    Example:
        >>> cell_hash("z1.00_y-0.20_d0.30") == cell_hash("z1.00_y-0.20_d0.30"), cell_hash(None)
        (True, 0)
    """
    return zlib.crc32(cell.encode()) if cell else 0


def rng_for(spec: NoiseSpec, generation_seed: int, cell: str | None) -> np.random.Generator:
    """The pairing RNG: identical in every arm for the same (spec seed, generation seed, cell).

    Example:
        >>> s = NoiseSpec(); float(rng_for(s, 1, "c").normal()) == float(rng_for(s, 1, "c").normal())
        True
    """
    return np.random.default_rng([spec.seed, int(generation_seed), cell_hash(cell)])


def _axis_vec(spec: NoiseSpec) -> np.ndarray | None:
    if spec.axis == "iso":
        return None
    if spec.axis == "depth":
        v = np.asarray(spec.depth_axis, float)
    else:
        v = np.eye(3)["xyz".index(spec.axis)]
    return v / np.linalg.norm(v)


def apply_target_noise(target, spec: NoiseSpec, rng: np.random.Generator) -> tuple[list[float], dict[str, Any]]:
    """Perturb a 3-D target (robot_base, m). Returns ``(noisy, record)``; ``sigma_m == 0`` is an exact identity.

    The record ``{layer, kind, params, seed, true_value, noisy_value}`` goes into ``result.json`` provenance.

    Example:
        >>> s = NoiseSpec(sigma_m=0.05, axis="z")
        >>> noisy, rec = apply_target_noise([0.3, 0.0, 1.1], s, rng_for(s, 0, "c"))
        >>> noisy[:2], rec["params"]["axis"]
        ([0.3, 0.0], 'z')
    """
    t = np.asarray(target, float).reshape(3)
    if spec.sigma_m == 0.0:
        noisy = t.copy()
    else:
        v = _axis_vec(spec)
        if v is None:
            noisy = t + rng.normal(0.0, spec.sigma_m, size=3)
        else:
            noisy = t + rng.normal(0.0, spec.sigma_m) * v
    rec = {"layer": "target", "kind": spec.kind, "params": {"sigma_m": spec.sigma_m, "axis": spec.axis},
           "seed": spec.seed, "true_value": t.tolist(), "noisy_value": noisy.tolist()}  # fmt: skip
    return noisy.tolist(), rec


def apply_depth_noise(depth: np.ndarray, spec: NoiseSpec, rng: np.random.Generator) -> np.ndarray:
    """Additive Gaussian depth noise (m), then Bernoulli dropout to 0 (invalid). Invalid input pixels stay 0.

    Example:
        >>> d = np.ones((4, 4), np.float32); s = NoiseSpec(layer="depth_image", sigma_depth_m=0.0, dropout_p=0.0)
        >>> bool(np.array_equal(apply_depth_noise(d, s, rng_for(s, 0, "c")), d))
        True
    """
    d = np.asarray(depth, dtype=np.float32)
    valid = d > 0
    out = d.copy()
    if spec.sigma_depth_m > 0:
        out = out + rng.normal(0.0, spec.sigma_depth_m, size=d.shape).astype(np.float32)
    if spec.dropout_p > 0:
        out[rng.random(d.shape) < spec.dropout_p] = 0.0
    out[~valid] = 0.0
    return out


def _small_rot(rvec: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(rvec))
    if th < 1e-12:
        return np.eye(3)
    k = rvec / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def apply_extrinsic_noise(T_cam: np.ndarray, spec: NoiseSpec, rng: np.random.Generator) -> np.ndarray:
    """Perturb a 4x4 camera pose: R <- R_noise @ R (axis-angle ~ N(0, rot_sigma_deg) per axis), t <- t + N(0, trans_sigma_m).

    Example:
        >>> s = NoiseSpec(layer="extrinsics"); bool(np.allclose(apply_extrinsic_noise(np.eye(4), s, rng_for(s, 0, "c")), np.eye(4)))
        True
    """
    T = np.asarray(T_cam, float).copy()
    rv = rng.normal(0.0, np.deg2rad(spec.rot_sigma_deg), size=3) if spec.rot_sigma_deg > 0 else np.zeros(3)
    dt = rng.normal(0.0, spec.trans_sigma_m, size=3) if spec.trans_sigma_m > 0 else np.zeros(3)
    T[:3, :3] = _small_rot(rv) @ T[:3, :3]
    T[:3, 3] = T[:3, 3] + dt
    return T


def load_noise_spec(name: str, sigma_m: float | None = None) -> NoiseSpec:
    """Load ``configs/<name>.yaml`` (e.g. ``experiments/noise/target_iso``), optionally overriding ``sigma_m``.

    Example:
        >>> load_noise_spec("experiments/noise/target_iso", sigma_m=0.02).sigma_m
        0.02
    """
    from agentic_humanoids.common.config import load_config

    spec: NoiseSpec = load_config(name[:-5] if name.endswith(".yaml") else name, model=NoiseSpec)  # type: ignore[assignment]
    return spec.model_copy(update={"sigma_m": sigma_m}) if sigma_m is not None else spec
