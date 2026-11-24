"""In-process OmniControl sampler (issue 032.2 + parameter wiring of 033.1).

ADAPTED FROM (read-only upstream, never edited):
  * ``submodules/DreamControl/TrajGen/sample/generate.py`` (model build, CFG wrapper, ``p_sample_loop`` call,
    ``recover_from_ric`` decoding) -- same math, refactored into a long-lived object;
  * ``scripts/dreamcontrol/omnicontrol_launcher.py`` (``NullSmpl`` stand-in so no SMPL files / chumpy are needed:
    for the HumanML3D ``hml_vec`` representation the SMPL layer is constructed but never evaluated).
DreamControl commit ``ec28b508``.

The model is built and the checkpoint read **once** (``load_s`` is reported on the first call only); every
``sample`` call afterwards reuses it. The HumanML3D dataset object upstream loads only to call ``inv_transform`` is
replaced by the same ``Mean.npy/Std.npy`` arrays the diffusion object already holds.

Runs only in ``.envs/trajgen`` (torch + CLIP). One visible GPU (set by ``run_job.sh``).

Example (needs a GPU, ~7 min for the sampler default 1000-step schedule; generate_motion uses ddim100)::

    from agentic_humanoids.motiongen.sampler import OmniControlSampler
    from agentic_humanoids.motiongen.sampling import SamplingParams
    s = OmniControlSampler()
    motion, timings = s.sample([spec.text_prompt], hints,        # spec = registry.get("press_button")
                               SamplingParams(seed=0, num_candidates=1, respacing="ddim50"))
    motion.shape      # (1, 22, 3, 196)   HumanML3D xyz (x lateral, y up, z forward), metres
    timings           # {'load_s': 9.8, 'prep_s': 0.01, 'sample_s': 33.0, 'decode_s': 0.01, ...}
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config, resolve_path
from .sampling import SamplingParams, validate_params
from .trajgen_env import ensure_trajgen_on_path, in_trajgen_cwd

ensure_trajgen_on_path()

import torch  # noqa: E402

__all__ = ["OmniControlSampler", "NullSmpl"]


class NullSmpl(torch.nn.Module):
    """Parameter-free stand-in for TrajGen's SMPL layer (copied from ``omnicontrol_launcher.py``).

    Evaluating it raises, so a path that really needs SMPL fails loudly instead of silently.

    Example:
        >>> m = NullSmpl().eval()
        >>> try:
        ...     m()
        ... except RuntimeError as e:
        ...     "SMPL" in str(e)
        True
    """

    @property
    def num_betas(self):  # noqa: D401
        """Raises: non-xyz paths read this before calling the model.

        Example:
            >>> try:
            ...     NullSmpl().num_betas
            ... except RuntimeError as e:
            ...     print(str(e)[:22])
            NullSmpl was evaluated
        """
        self.forward()

    def forward(self, *args: Any, **kwargs: Any):
        """Always raises ``RuntimeError``.

        Example:
            >>> try:
            ...     NullSmpl().forward(None)
            ... except RuntimeError as e:
            ...     print("SMPL" in str(e))
            True
        """
        raise RuntimeError("NullSmpl was evaluated; this pose representation needs the real SMPL body model.")


class OmniControlSampler:
    """Long-lived OmniControl sampler (model loaded once, SMPL-free).

    Args:
        checkpoint: path to ``model_humanml3d.pt`` (default from ``configs/motiongen/motiongen.yaml``).
        device: torch device string; the one visible GPU is ``cuda:0``.
        cfg: optional config overrides (see ``motiongen.config.load_config``).

    Attributes:
        load_s: wall time to build the model and read the checkpoint (reported once; later calls report 0).
        timings_history: list of per-call timing dicts.

    Example (GPU)::

        s = OmniControlSampler()
        motion, t = s.sample(texts, hints, SamplingParams(seed=0, num_candidates=len(texts)))
        motion.shape                       # (N, 22, 3, 196)
        s.sample(texts, hints)[1]["load_s"]   # 0.0 -- second call reuses the model
    """

    def __init__(self, checkpoint: str | Path | None = None, device: str | None = None,
                 cfg: dict | None = None):
        self.cfg = load_config(cfg)
        self.n_frames = int(self.cfg["sampler"]["n_frames"])
        self.checkpoint = Path(checkpoint) if checkpoint else resolve_path(self.cfg["paths"]["checkpoint"])
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.load_s = 0.0
        self._pending_load_s = 0.0
        self.timings_history: list[dict[str, Any]] = []
        self._model = None
        self._load()

    # ------------------------------------------------------------------ build
    def _load(self) -> None:
        """Build the CMDM model with the SMPL stub and read the checkpoint (called once)."""
        t0 = time.time()
        from model import rotation2xyz  # noqa: E402

        rotation2xyz.SMPL = NullSmpl
        from model.cfg_sampler import ClassifierFreeSampleModel  # noqa: E402
        from model.cmdm import CMDM  # noqa: E402
        from utils.model_util import get_model_args, load_model_wo_clip  # noqa: E402

        from .upstream_adapted.guided_diffusion import default_model_args

        self.args = default_model_args()
        with in_trajgen_cwd():
            model = CMDM(**get_model_args(self.args, None))
            state_dict = torch.load(str(self.checkpoint), map_location="cpu")
            load_model_wo_clip(model, state_dict)
        model = ClassifierFreeSampleModel(model)
        model.to(self.device)
        model.eval()
        self._model = model
        self.load_s = time.time() - t0
        self._pending_load_s = self.load_s

    # ----------------------------------------------------------------- helpers
    def _chunk_size(self, n: int) -> int:
        """Largest batch that respects ``sampler.max_batch`` and a rough free-VRAM estimate."""
        cap = int(self.cfg["sampler"]["max_batch"])
        if self.device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(self.device)
            per = int(self.cfg["sampler"]["vram_mb_per_sample"]) * 2**20
            cap = max(1, min(cap, int(free // per)))
        return max(1, min(n, cap))

    @staticmethod
    def _fix_seed(seed: int) -> None:
        from utils.fixseed import fixseed  # upstream seeding (python/numpy/torch/cuda + cudnn flags)

        fixseed(seed)

    # -------------------------------------------------------------------- API
    def sample(self, texts: list[str], hints: np.ndarray | None, params: SamplingParams | dict | None = None,
               *, progress: bool = False, trace: list | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        """Sample HumanML3D joint positions for ``N = len(texts)`` prompts with spatial hints.

        Args:
            texts: N prompt strings.
            hints: (N, 196, 66) float32 normalised hint tensor from ``hints.build_hint`` (or None for text only).
            params: ``SamplingParams`` (seed, respacing, guidance_scale, guide_steps, cfg_scale). ``num_candidates``
                is *not* used here: the batch size is ``len(texts)``; callers replicate the prompt K times.
            progress: show upstream tqdm bar.
            trace: optional list that receives ``(t0, n_guide_steps, scale)`` per guide call.

        Returns:
            ``(motion, timings)``: ``motion`` float32 (N, 22, 3, 196) HumanML3D xyz in metres
            (x lateral, y up, z forward; root starts at the origin); ``timings`` has ``load_s`` (first call only),
            ``prep_s``, ``sample_s``, ``decode_s``, ``n_chunks``, ``chunk_size`` and ``effective`` parameters.

        Example (GPU)::

            m, t = s.sample([spec.text_prompt] * 2, hints,
                            SamplingParams(seed=1, respacing="ddim50"))
            m.shape, sorted(t)[:3]      # ((2, 22, 3, 196), ['chunk_size', 'decode_s', 'effective'])
        """
        from data_loaders.humanml.scripts.motion_process import recover_from_ric
        from data_loaders.tensors import collate

        from .upstream_adapted.guided_diffusion import make_diffusion

        p = validate_params(params)
        n = len(texts)
        t_prep = time.time()
        diffusion = make_diffusion(self.args, respacing=p.respacing, guidance_scale=p.guidance_scale,
                                   guide_steps=p.guide_steps.model_dump(), trace=trace)
        collate_args = [{"inp": torch.zeros(self.n_frames), "tokens": None, "lengths": self.n_frames}] * n
        collate_args = [dict(a, text=t) for a, t in zip(collate_args, texts)]
        if hints is not None:
            hints = np.asarray(hints, dtype=np.float32)
            if hints.shape != (n, self.n_frames, 66):
                raise ValueError(f"hints must be ({n},{self.n_frames},66), got {hints.shape}")
            collate_args = [dict(a, hint=h) for a, h in zip(collate_args, hints)]
        _, model_kwargs = collate(collate_args)
        for k, v in model_kwargs["y"].items():
            if torch.is_tensor(v):
                model_kwargs["y"][k] = v.to(self.device)
        prep_s = time.time() - t_prep

        chunk = self._chunk_size(n)
        self._fix_seed(p.seed)
        outs = []
        t_sample = time.time()
        for lo in range(0, n, chunk):
            hi = min(n, lo + chunk)
            y = {k: ([x for x in v[lo:hi]] if isinstance(v, list) else v[lo:hi])
                 for k, v in model_kwargs["y"].items()}
            y["scale"] = torch.ones(hi - lo, device=self.device) * p.cfg_scale
            with torch.no_grad():
                sample = diffusion.p_sample_loop(
                    self._model, (hi - lo, self._model.njoints, self._model.nfeats, self.n_frames),
                    clip_denoised=False, model_kwargs={"y": y}, skip_timesteps=0, init_image=None,
                    progress=progress, dump_steps=None, noise=None, const_noise=False)
            outs.append(sample)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        sample_s = time.time() - t_sample

        t_dec = time.time()
        sample = torch.cat(outs, 0)[:, :263]
        x = sample.detach().cpu().permute(0, 2, 3, 1)
        x = (x * diffusion.std.cpu() + diffusion.mean.cpu()).float()          # inv_transform (Mean/Std.npy)
        x = recover_from_ric(x, 22)
        x = x.view(-1, *x.shape[2:]).permute(0, 2, 3, 1)                      # (N, 22, 3, 196)
        motion = x.numpy().astype(np.float32)
        decode_s = time.time() - t_dec

        timings = {"load_s": self._pending_load_s, "prep_s": prep_s, "sample_s": sample_s,
                   "decode_s": decode_s, "n_chunks": len(outs), "chunk_size": chunk,
                   "effective": p.effective()}
        self._pending_load_s = 0.0
        self.timings_history.append(timings)
        return motion, timings
