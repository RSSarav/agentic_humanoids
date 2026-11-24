"""Guided, re-spaceable diffusion built on top of the (unmodified) upstream classes.

ADAPTED FROM (read-only, never edited):
  * ``submodules/DreamControl/TrajGen/utils/model_util.py:52-86``  (``create_gaussian_diffusion``: here
    ``timestep_respacing`` is a parameter instead of a hard-coded local ``''``)
  * ``submodules/DreamControl/TrajGen/diffusion/gaussian_diffusion.py:443-497`` (``calc_grad_scale`` / ``guide``:
    here the guidance scale can be overridden and the guide-step schedule is configurable)
DreamControl commit ``ec28b508`` (see ``internal/Plans`` issue 003 for the license note).

Differences from upstream (numerics are identical with default parameters):
  1. ``make_diffusion(..., respacing=...)`` passes a ``"ddimN"`` / comma-list string to ``space_timesteps``.
  2. ``GuidedSpacedDiffusion.calc_grad_scale`` returns a constant tensor when ``guidance_scale`` is set
     (upstream inference ignores any scale and always uses ``20 / max_keyframes``).
  3. ``guide`` reads ``(steps, final_steps, final_t_below)`` instead of the constants ``(10, 500, 10)``;
     ``final_t_below`` is compared with the *respaced* step index ``t[0]``.
  4. Optional ``trace`` list records ``(t0, n_guide_steps, scale)`` for every guide call (used by tests).

Only importable inside the ``trajgen`` environment (needs torch).

Example:
    >>> from agentic_humanoids.motiongen.upstream_adapted.guided_diffusion import make_diffusion
    >>> d = make_diffusion(respacing="ddim50")          # doctest: +SKIP
    >>> d.num_timesteps                                  # doctest: +SKIP
    50
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from ..trajgen_env import ensure_trajgen_on_path, in_trajgen_cwd

ensure_trajgen_on_path()

import torch  # noqa: E402
from diffusion import gaussian_diffusion as gd  # noqa: E402
from diffusion.gaussian_diffusion import _extract_into_tensor  # noqa: E402
from diffusion.respace import SpacedDiffusion, space_timesteps  # noqa: E402

__all__ = ["GuidedSpacedDiffusion", "make_diffusion", "default_model_args"]


def default_model_args() -> SimpleNamespace:
    """Argument namespace equal to what ``generate_args()`` yields for the shipped checkpoint.

    The checkpoint directory has no ``args.json``, so the parser defaults apply
    (``utils/parser_util.py``): humanml, trans_enc, 8 layers, latent 512, cosine schedule, sigma_small.

    Example:
        >>> a = default_model_args()
        >>> a.dataset, a.layers, a.latent_dim, a.noise_schedule
        ('humanml', 8, 512, 'cosine')
    """
    return SimpleNamespace(
        dataset="humanml", arch="trans_enc", emb_trans_dec=False, layers=8, latent_dim=512,
        cond_mask_prob=0.1, cond_mode="both_text_spatial", lambda_rcxyz=0.0, lambda_vel=0.0,
        lambda_fc=0.0, noise_schedule="cosine", diffusion_steps=1000, sigma_small=True,
        unconstrained=False,
    )


class GuidedSpacedDiffusion(SpacedDiffusion):
    """``SpacedDiffusion`` with an overridable spatial-guidance scale and guide-step schedule.

    Args (beyond ``SpacedDiffusion``): ``guidance_scale`` (float | None; None = upstream ``20/max_keyframes``),
    ``guide_steps`` (dict with ``steps``, ``final_steps``, ``final_t_below``), ``trace`` (list | None).

    Example:
        >>> d = make_diffusion(guidance_scale=0.3)           # doctest: +SKIP
        >>> d.guidance_scale                                  # doctest: +SKIP
        0.3
    """

    def __init__(self, *args: Any, guidance_scale: float | None = None,
                 guide_steps: dict | None = None, trace: list | None = None, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.guidance_scale = guidance_scale
        self.guide_steps = dict(guide_steps or {"steps": 10, "final_steps": 500, "final_t_below": 10})
        self.trace = trace

    def calc_grad_scale(self, mask_hint):
        """Upstream ``20 / max_keyframes`` unless ``guidance_scale`` overrides it (same shape either way).

        Example:
            >>> import torch
            >>> d = make_diffusion(guidance_scale=0.3)                     # doctest: +SKIP
            >>> m = torch.zeros(2, 196, 22, 1, dtype=torch.bool); m[:, :4, 21] = True
            >>> d.calc_grad_scale(m).flatten().tolist()                    # doctest: +SKIP
            [0.30000001192092..., 0.30000001192092...]
        """
        scale = super().calc_grad_scale(mask_hint)
        if self.guidance_scale is None:
            return scale
        return torch.full_like(scale, float(self.guidance_scale))

    def guide(self, x, t, model_kwargs=None, t_stopgrad=-10, scale=.5, n_guide_steps=10, train=False,
              min_variance=0.01):
        """Spatial guidance; copy of upstream ``guide`` with a configurable step schedule (see module doc).

        ``x`` (N, 263, 1, 196) is the current denoised estimate, ``t`` (N,) the timestep; the hint and its mask come
        from ``model_kwargs["y"]["hint"]``. Runs ``n_guide_steps`` gradient steps on the joint-position loss and returns
        the updated ``x`` (same shape). Called by the sampler once per diffusion step.

        Example (trajgen env, GPU; the diffusion object comes from ``make_diffusion``)::

            d = make_diffusion(args, respacing="ddim100", guidance_scale=0.5)
            x2 = d.guide(x, torch.full((2,), 50, device=x.device), model_kwargs={"y": y}, n_guide_steps=10)
            x2.shape == x.shape        # True
        """
        n_joint = 22 if x.shape[1] == 263 else 21
        model_log_variance = _extract_into_tensor(self.posterior_log_variance_clipped, t, x.shape)
        model_variance = torch.exp(model_log_variance)

        if model_variance[0, 0, 0, 0] < min_variance:
            model_variance = min_variance

        if train:
            n_guide_steps = 100 if t[0] < 20 else 20
        else:
            gs = self.guide_steps
            n_guide_steps = gs["final_steps"] if t[0] < gs["final_t_below"] else gs["steps"]

        hint = model_kwargs['y']['hint'].clone().detach()
        mask_hint = hint.view(hint.shape[0], hint.shape[1], n_joint, 3).sum(dim=-1, keepdim=True) != 0
        if self.raw_std.device != hint.device:
            self.raw_mean = self.raw_mean.to(hint.device)
            self.raw_std = self.raw_std.to(hint.device)
            self.mean = self.mean.to(hint.device)
            self.std = self.std.to(hint.device)
        hint = hint * self.raw_std + self.raw_mean
        hint = hint.view(hint.shape[0], hint.shape[1], n_joint, 3) * mask_hint
        joint_ids = []
        for m in mask_hint:
            joint_id = torch.nonzero(m.sum(0).squeeze(-1) != 0).squeeze(1)
            joint_ids.append(joint_id)

        if not train:
            scale = self.calc_grad_scale(mask_hint)

        if self.trace is not None:
            self.trace.append((int(t[0]), int(n_guide_steps), float(scale.flatten()[0])
                               if torch.is_tensor(scale) else float(scale)))

        for _ in range(n_guide_steps):
            loss, grad = self.gradients(x, hint, mask_hint, joint_ids)
            grad = model_variance * grad
            if t[0] >= t_stopgrad:
                x = x - scale * grad
        return x.detach()


def make_diffusion(args: Any | None = None, respacing: str | None = None,
                   guidance_scale: float | None = None, guide_steps: dict | None = None,
                   trace: list | None = None) -> GuidedSpacedDiffusion:
    """Build the OmniControl diffusion exactly like ``create_gaussian_diffusion`` but with respacing/guidance knobs.

    Must run with the TrajGen dir as cwd while constructing (the base class reads ``./dataset/*`` files); this
    function handles that itself.

    Args:
        args: model/diffusion args (``default_model_args()`` when None).
        respacing: None for the full 1000 steps, ``"ddimN"`` (N must divide 1000 by an integer stride) or a
            comma-separated list of per-section step counts.
        guidance_scale: overrides ``20/num_keyframes`` when not None.
        guide_steps: ``{"steps": 10, "final_steps": 500, "final_t_below": 10}``.
        trace: list that receives ``(t0, n_guide_steps, scale)`` per guide call.

    Example:
        >>> d = make_diffusion(respacing="ddim50")           # doctest: +SKIP
        >>> d.num_timesteps, d.timestep_map[:3]               # doctest: +SKIP
        (50, [0, 20, 40])
    """
    args = args or default_model_args()
    steps = 1000
    betas = gd.get_named_beta_schedule(args.noise_schedule, steps, 1.0)
    timestep_respacing = respacing if respacing else [steps]
    with in_trajgen_cwd():
        return GuidedSpacedDiffusion(
            use_timesteps=space_timesteps(steps, timestep_respacing),
            betas=betas,
            model_mean_type=gd.ModelMeanType.START_X,           # predict_xstart = True upstream
            model_var_type=(gd.ModelVarType.FIXED_SMALL if args.sigma_small else gd.ModelVarType.FIXED_LARGE),
            loss_type=gd.LossType.MSE,
            rescale_timesteps=False,
            lambda_vel=args.lambda_vel, lambda_rcxyz=args.lambda_rcxyz, lambda_fc=args.lambda_fc,
            dataset=args.dataset,
            guidance_scale=guidance_scale, guide_steps=guide_steps, trace=trace,
        )
