"""Validated sampling parameters (issue 033.1). Pure pydantic: no torch/jax import.

Every field takes effect (no silently ignored parameter):

| field | effect | range | default |
|---|---|---|---|
| ``seed`` | torch/numpy/random seeds before sampling | int >= 0 | 0 |
| ``num_candidates`` | sampler batch size K (one batch, chunked by VRAM guard) | 1..32 | 8 |
| ``respacing`` | DDIM-style striding of the 1000 diffusion steps (needs our ``make_diffusion`` copy) | ``ddimN`` or ``a,b,..`` | None (1000 steps) |
| ``guidance_scale`` | overrides spatial-guidance scale ``20/num_keyframes`` | (0, 10] | None (upstream) |
| ``guide_steps`` | spatial-guidance gradient steps per denoising step (``final_steps`` when respaced t < ``final_t_below``) | ints >= 0 | 10 / 500 / 10 |
| ``cfg_scale`` | classifier-free guidance s | (0, 20] | 2.5 |

Interaction: ``final_t_below`` keys on the *respaced* index, so with ``ddim50`` the last 10 of only 50 steps run 500
gradient steps each. Total guide gradient steps per sample: 990*10+10*500 = 14,900 (default), 90*10+10*500 = 5,900
(ddim100), 40*10+10*500 = 5,400 (ddim50) (computed, see ``total_guide_steps``).

Example:
    >>> p = SamplingParams(seed=3, num_candidates=4, respacing="ddim50")
    >>> p.num_candidates, p.effective()["n_denoise_steps"], p.effective()["total_guide_steps"]
    (4, 50, 5400)
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agentic_humanoids.common.errors import AHError, invalid_request

__all__ = ["GuideSteps", "SamplingParams", "ddim_n_steps", "total_guide_steps", "validate_params"]

_DDIM = re.compile(r"^ddim[1-9]\d{0,2}$")
_LIST = re.compile(r"^[1-9]\d*(,[1-9]\d*)*$")
TOTAL_STEPS = 1000


def ddim_n_steps(respacing: str | None, total: int = TOTAL_STEPS) -> int:
    """Number of denoising steps a respacing string yields (replicates upstream ``space_timesteps`` counting).

    Raises ``ValueError`` when ``ddimN`` has no integer stride on ``total`` steps.

    Example:
        >>> ddim_n_steps(None), ddim_n_steps("ddim50"), ddim_n_steps("10,20")
        (1000, 50, 30)
        >>> ddim_n_steps("ddim60")
        Traceback (most recent call last):
        ...
        ValueError: ddim60: no integer stride gives exactly 60 of 1000 steps
    """
    if not respacing:
        return total
    if respacing.startswith("ddim"):
        n = int(respacing[4:])
        for stride in range(1, total):
            if len(range(0, total, stride)) == n:
                return n
        raise ValueError(f"{respacing}: no integer stride gives exactly {n} of {total} steps")
    return sum(int(x) for x in respacing.split(","))


class GuideSteps(BaseModel):
    """Spatial-guidance gradient-step schedule (upstream: 10, and 500 when t < 10).

    Example:
        >>> GuideSteps().model_dump()
        {'steps': 10, 'final_steps': 500, 'final_t_below': 10}
    """

    model_config = ConfigDict(extra="forbid")
    steps: int = Field(10, ge=0, le=2000)
    final_steps: int = Field(500, ge=0, le=5000)
    final_t_below: int = Field(10, ge=0, le=1000)


class SamplingParams(BaseModel):
    """Validated generation parameters; validation failures raise ``AHError`` with ``INVALID_REQUEST``.

    Example:
        >>> SamplingParams().num_candidates
        8
        >>> try:
        ...     SamplingParams(num_candidates=33)
        ... except AHError as e:
        ...     e.code.value
        'INVALID_REQUEST'
    """

    model_config = ConfigDict(extra="forbid")
    seed: int = Field(0, ge=0)
    num_candidates: int = Field(8, ge=1, le=32)
    respacing: str | None = None
    guidance_scale: float | None = Field(None, gt=0.0, le=10.0)
    guide_steps: GuideSteps = Field(default_factory=GuideSteps)
    cfg_scale: float = Field(2.5, gt=0.0, le=20.0)

    def __init__(self, **data: Any):
        from pydantic import ValidationError

        try:
            super().__init__(**data)
        except ValidationError as exc:  # map to the canonical error type (ADR-10)
            raise AHError(invalid_request(f"invalid SamplingParams: {exc.errors()[0]['msg']}",
                                          stage="request",
                                          detail={"errors": [
                                              {"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]})
                          ) from None

    @field_validator("respacing")
    @classmethod
    def _check_respacing(cls, v: str | None) -> str | None:
        if v is None:
            return v
        if not (_DDIM.match(v) or _LIST.match(v)):
            raise ValueError("respacing must match ^ddim[1-9]\\d{0,2}$ or a comma-separated list of positive ints")
        ddim_n_steps(v)  # raises ValueError when impossible
        return v

    @model_validator(mode="after")
    def _check_guide(self) -> SamplingParams:
        n = ddim_n_steps(self.respacing)
        if self.guide_steps.final_t_below > n:
            raise ValueError(f"guide_steps.final_t_below ({self.guide_steps.final_t_below}) > number of steps ({n})")
        return self

    def effective(self) -> dict[str, Any]:
        """Effective parameters incl. derived step counts (stored in motion provenance).

        Example:
            >>> e = SamplingParams(respacing="ddim100").effective()
            >>> e["n_denoise_steps"], e["total_guide_steps"], e["guidance_scale"]
            (100, 5900, 'upstream: 20/num_keyframes')
        """
        n = ddim_n_steps(self.respacing)
        return {
            "seed": self.seed, "num_candidates": self.num_candidates, "respacing": self.respacing,
            "n_denoise_steps": n,
            "guidance_scale": self.guidance_scale if self.guidance_scale is not None
            else "upstream: 20/num_keyframes",
            "guide_steps": self.guide_steps.model_dump(), "cfg_scale": self.cfg_scale,
            "total_guide_steps": total_guide_steps(n, self.guide_steps),
        }


def total_guide_steps(n_steps: int, gs: GuideSteps) -> int:
    """Guide gradient evaluations per sample for ``n_steps`` denoising steps.

    Example:
        >>> total_guide_steps(1000, GuideSteps())
        14900
    """
    final = min(gs.final_t_below, n_steps)
    return (n_steps - final) * gs.steps + final * gs.final_steps


def validate_params(d: dict | SamplingParams | None) -> SamplingParams:
    """Coerce a dict (or None) into ``SamplingParams`` (errors -> ``AHError(INVALID_REQUEST)``).

    Example:
        >>> validate_params({"seed": 5}).seed
        5
        >>> validate_params(None).num_candidates
        8
    """
    if d is None:
        return SamplingParams()
    if isinstance(d, SamplingParams):
        return d
    return SamplingParams(**d)
