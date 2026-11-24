"""Backends of the API-1 service: both run WS-motiongen's 047.1 library ``motiongen.api.generate_motion``.

* ``real``: the library with a warm ``ButtonEngine`` (OmniControl + JAX retargeter; trajgen env, one GPU).
* ``fake``: the SAME library, but the engine's diffusion/retarget step is replaced by :class:`~.fake.FakeEngine` (CPU,
  any env). Import, mirroring, IK, validation, ranking and saving are the library's real code, so contract tests run the
  service end to end without a GPU.

Cooperative cancellation uses only public surfaces: the sampler is injected through ``ButtonEngine(sampler=...)`` and the
engine is wrapped, so ``generate:start``, ``sample:start``, ``sample:end`` and ``generate:end`` are stage boundaries
where ``hook(stage)`` may raise :class:`~.errors.StageAbort`. ``ButtonEngine.run`` accepts ``stage_hook`` (added by
WS-motiongen); :class:`HookedEngine` detects it and passes the hook, adding ``retarget:start`` and ``refine:start`` (batched
stand refine) / ``refine:<i>`` (per-candidate refine). Consecutive repeats of a stage (``sample:start`` comes from both
the engine and the sampler proxy) are reported once.

Example:
    >>> from agentic_humanoids.schemas.api import MotionRequest
    >>> be = make_backend("fake"); _ = be.load()
    >>> req = MotionRequest(skill_id="press_button_stand", num_candidates=2, options={"out_dir": __import__("tempfile").mkdtemp()},
    ...                     target={"position": [0.3, -0.2, 0.8], "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}})
    >>> seen = []; res = be.generate(req, hook=seen.append)
    >>> res.state.value, seen
    ('SUCCEEDED', ['generate:start', 'sample:start', 'sample:end', 'retarget:start', 'refine:start', 'generate:end'])
"""

from __future__ import annotations

import inspect
import os
import time
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from agentic_humanoids.schemas.api import MotionRequest, MotionResult

__all__ = ["GenerationBackend", "LibraryBackend", "make_backend", "Hook", "HookedEngine", "HookedSampler",
           "enable_determinism", "DETERMINISM_ENV"]

Hook = Callable[[str], None]


@runtime_checkable
class GenerationBackend(Protocol):
    """What the service wrapper needs: ``load``, ``generate(request, hook) -> MotionResult`` and ``info``.

    Example:
        >>> isinstance(make_backend("fake"), GenerationBackend)
        True
    """

    kind: str

    def load(self, warmup: bool = False) -> dict[str, float]:
        """Load models once (idempotent); returns load timings in seconds.

        Example:
            >>> make_backend("fake").load()["load_s"] >= 0
            True
        """

    def generate(self, req: MotionRequest, hook: Hook) -> MotionResult:
        """Run the 047.1 library for one validated request, calling ``hook`` at stage boundaries.

        Example: see :meth:`LibraryBackend.generate`.
        """

    def info(self) -> dict[str, Any]:
        """Static facts for ``/healthz``.

        Example:
            >>> make_backend("fake").info()["kind"]
            'fake'
        """


class _HookOwner:
    """Holds the hook of the request currently running (one request at a time per process)."""

    def __init__(self) -> None:
        self._hook: Hook | None = None
        self._last_stage: str | None = None

    def call_hook(self, stage: str) -> None:
        """Forward ``stage`` to the current request's hook (no-op between requests; an immediate repeat is dropped).

        Example:
            >>> o = _HookOwner(); seen = []; o._hook = seen.append
            >>> for s in ("sample:start", "sample:start", "sample:end"): o.call_hook(s)
            >>> seen
            ['sample:start', 'sample:end']
        """
        if self._hook is not None and stage != self._last_stage:
            self._last_stage = stage
            self._hook(stage)


class HookedSampler:
    """Proxy around ``OmniControlSampler``: ``sample`` is bracketed by ``sample:start`` / ``sample:end`` boundaries;
    every other attribute is the inner sampler's.

    Example:
        >>> class S:
        ...     checkpoint = "ckpt.pt"
        ...     def sample(self, texts, hints, params): return len(texts)
        >>> o = _HookOwner(); seen = []; o._hook = seen.append
        >>> hs = HookedSampler(S(), o); hs.sample(["a", "b"], None, None), seen, hs.checkpoint
        (2, ['sample:start', 'sample:end'], 'ckpt.pt')
    """

    def __init__(self, inner: Any, owner: _HookOwner):
        self._inner = inner
        self._owner = owner

    def sample(self, *args: Any, **kwargs: Any):
        """Hook, delegate, hook (a ``StageAbort`` from the hook propagates).

        Example: see the class docstring.
        """
        self._owner.call_hook("sample:start")
        out = self._inner.sample(*args, **kwargs)
        self._owner.call_hook("sample:end")
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class HookedEngine:
    """Proxy around a ``ButtonEngine``-like object: ``run`` is bracketed by ``generate:start`` / ``generate:end``, and the
    owner's hook is passed as ``stage_hook`` when ``run`` accepts it (``stage_hook_supported``).

    Example:
        >>> class E:
        ...     def run(self, target, *, stage_hook=None):
        ...         stage_hook("retarget:start"); return "ok"
        >>> o = _HookOwner(); seen = []; o._hook = seen.append
        >>> he = HookedEngine(E(), o); he.stage_hook_supported, he.run([0, 0, 1]), seen
        (True, 'ok', ['generate:start', 'retarget:start', 'generate:end'])
    """

    def __init__(self, inner: Any, owner: _HookOwner):
        self._inner = inner
        self._owner = owner
        self.stage_hook_supported = "stage_hook" in inspect.signature(inner.run).parameters

    def run(self, *args: Any, **kwargs: Any):
        """Hook, delegate (with ``stage_hook`` when the engine supports it), hook.

        Example: see the class docstring.
        """
        self._owner.call_hook("generate:start")
        if self.stage_hook_supported:
            kwargs.setdefault("stage_hook", self._owner.call_hook)
        out = self._inner.run(*args, **kwargs)
        self._owner.call_hook("generate:end")
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class LibraryBackend(_HookOwner):
    """WS-motiongen's ``motiongen.api.generate_motion`` with warm models and stage hooks.

    Args:
        engine_factory: ``() -> engine`` (default: a ``ButtonEngine`` with a hooked OmniControl sampler, GPU).
        kind: label for ``/healthz`` and provenance (``real`` / ``fake``).

    Example (GPU, trajgen env)::

        be = LibraryBackend(); be.load()        # {'sampler_load_s': ~22, 'retarget_init_s': ~15, 'load_s': ~38}
    """

    kind = "real"

    def __init__(self, engine_factory: Callable[[_HookOwner], Any] | None = None, kind: str = "real",
                 deterministic: bool = False):  # fmt: skip
        super().__init__()
        self._factory = engine_factory
        self.kind = kind
        self.deterministic = deterministic
        self.models: Any = None
        self.load_timings: dict[str, float] = {}

    def _real_engine(self) -> Any:
        from agentic_humanoids.motiongen.config import load_config
        from agentic_humanoids.motiongen.pipelines.button import ButtonEngine
        from agentic_humanoids.motiongen.sampler import OmniControlSampler

        if self.deterministic:
            enable_determinism()
        t0 = time.time()
        mcfg = load_config(None)
        inner = OmniControlSampler(cfg=mcfg)
        t1 = time.time()
        eng = ButtonEngine(mcfg, sampler=HookedSampler(inner, self))
        _ = eng.retargeter  # PyRoki robot + JAX solver now; the JIT compiles on the first solve (persistent cache)
        self.load_timings.update(sampler_load_s=t1 - t0, retarget_init_s=time.time() - t1)
        return eng

    def load(self, warmup: bool = False) -> dict[str, float]:
        """Build the engine once and wrap it in the library's ``LoadedModels``; returns load timings (seconds).

        Example (fake engine; the real one takes ~40 s on a GPU):
            >>> be = make_backend("fake"); t = be.load(); sorted(t), be.load() == t   # second call: no reload
            (['load_s'], True)
        """
        if self.models is not None:
            return dict(self.load_timings)
        from agentic_humanoids.motiongen import api as lib

        t0 = time.time()
        eng = self._factory(self) if self._factory is not None else self._real_engine()
        self.models = lib.LoadedModels(engine=HookedEngine(eng, self), load_s=time.time() - t0)
        self.load_timings["load_s"] = time.time() - t0
        if warmup:
            t1 = time.time()
            req = MotionRequest(request_id="warmup", skill_id="press_button_stand", num_candidates=1, seed=0,
                                target={"position": [0.30, -0.15, 1.0], "frame": "robot_base",
                                        "frame_pose_world": {"pos": [0.0, 0.0, 0.0]}},
                                options={"sampling": {"respacing": "ddim10"}, "out_dir": "runs/motiongen/warmup"})  # fmt: skip
            self.generate(req, hook=lambda s: None)
            self.load_timings["warmup_s"] = time.time() - t1
        return dict(self.load_timings)

    def info(self) -> dict[str, Any]:
        """Backend facts (kind, loaded, stage-hook support, load timings).

        Example:
            >>> be = make_backend("fake"); _ = be.load(); i = be.info(); i["loaded"], i["stage_hook_supported"]
            (True, True)
        """
        eng = None if self.models is None else self.models.engine
        return {"kind": self.kind, "loaded": self.models is not None, "deterministic": self.deterministic,
                "stage_hook_supported": bool(getattr(eng, "stage_hook_supported", False)), **self.load_timings}  # fmt: skip

    def generate(self, req: MotionRequest, hook: Hook) -> MotionResult:
        """Call the 047.1 library with the hook installed (``StageAbort`` from the hook propagates).

        Example:
            >>> from agentic_humanoids.schemas.api import MotionRequest
            >>> import tempfile
            >>> req = MotionRequest(skill_id="press_button_stand", num_candidates=1, options={"out_dir": tempfile.mkdtemp()},
            ...                     target={"position": [0.3, -0.2, 0.8], "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}})
            >>> res = make_backend("fake").generate(req, hook=lambda stage: None)
            >>> res.state.value, len(res.candidates), res.provenance.extra["stage_timings"]["sample_s"] >= 0
            ('SUCCEEDED', 1, True)
        """
        from agentic_humanoids.motiongen import api as lib

        if self.models is None:
            self.load()
        self._hook = hook
        self._last_stage = None
        try:
            return lib.generate_motion(req, models=self.models)
        finally:
            self._hook = None


DETERMINISM_ENV = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "XLA_FLAGS": "--xla_gpu_deterministic_ops=true"}


def enable_determinism() -> dict[str, Any]:
    """Pin GPU nondeterminism: env for cuBLAS/XLA (effective when set before CUDA/XLA initialise, i.e. before the models
    load) + ``torch.use_deterministic_algorithms(True, warn_only=True)`` and deterministic cuDNN. Returns what was set.

    Example (trajgen)::

        enable_determinism()["torch"]        # 'deterministic algorithms on (warn_only)'
    """
    done: dict[str, Any] = {}
    for k, v in DETERMINISM_ENV.items():
        cur = os.environ.get(k, "")
        if v not in cur:
            os.environ[k] = f"{cur} {v}".strip() if k == "XLA_FLAGS" else v
        done[k] = os.environ[k]
    try:
        import torch

        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        done["torch"] = "deterministic algorithms on (warn_only)"
    except ImportError:
        done["torch"] = "not installed"
    return done


def make_backend(kind: str = "real", deterministic: bool = False) -> LibraryBackend:
    """Backend factory: ``real`` (GPU, trajgen) or ``fake`` (CPU engine, any env).

    Example:
        >>> make_backend("fake").kind
        'fake'
    """
    if kind == "real":
        return LibraryBackend(deterministic=deterministic)
    if kind == "fake":
        from .fake import FakeBackend

        return FakeBackend()
    raise ValueError(f"unknown backend {kind!r} (real | fake)")
