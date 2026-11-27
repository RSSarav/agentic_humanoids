"""CPU fake engine for contract tests and fault injection (no torch / jax; any env).

:class:`FakeEngine` replaces only the GPU part of WS-motiongen's ``ButtonEngine`` (diffusion sampling + retarget +
refine): ``run(...)`` returns a ``ButtonRun``-shaped dict whose candidates are the DreamControl hold pose
(``configs/motiongen/motiongen.yaml: refine.init_joint_angles``) standing in place with a seed-dependent right-shoulder
"reach" bump peaking at the contact frame. Everything after it (import, mirror, IK, validation, ranking, saving) is the
library's real code. The motion does not aim at the target; errors are computed honestly by the library.

Stage boundaries mirror the real pipeline: the backend owner's ``sample:start`` / ``sample:end`` (the role of the hooked
sampler) and, like ``ButtonEngine.run(stage_hook=...)``, ``sample:start``, ``retarget:start``, then ``refine:start`` (stand
variant with ``refine.stand.batched``) or ``refine:<i>`` per candidate. :class:`FakeEngineNoStageHook` is an engine
without the ``stage_hook`` keyword (only the sampler / engine-level boundaries), for testing that path.

Fault injection (request ``options.fake``, fake backend only):
``{"sleep_s": s}`` per stage, ``{"fail_stage": "sample"|"retarget"|"refine", "raise": "RuntimeError"}``,
``{"reject_all": true}`` (every candidate rejected), ``{"bad_shape": true}`` (corrupt candidate arrays),
``{"empty": true}`` (no candidates).

Example:
    >>> out = FakeEngine().run([0.4, -0.15, 1.1], "robot_base", "stand", 0, 2)
    >>> c = out["candidates"][0]
    >>> c["q27"].shape, c["contact_frame"], c["accepted"], round(float(c["root_pos"][0, 2]), 3)
    ((60, 27), 30, True, 0.743)
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from agentic_humanoids.schemas.api import MotionRequest, MotionResult

from .backends import Hook, LibraryBackend

__all__ = ["FakeEngine", "FakeEngineNoStageHook", "FakeBackend", "FAKE_EXCEPTIONS"]

#: exception classes ``options.fake.raise`` may name
FAKE_EXCEPTIONS: dict[str, type[BaseException]] = {
    "RuntimeError": RuntimeError,
    "MemoryError": MemoryError,
    "ValueError": ValueError,
    "KeyError": KeyError,
    "TimeoutError": TimeoutError,
}
_GZ = 0.035  # DreamControl ankle-on-floor -> sole-at-0 offset (same constant as the real pipeline)


class FakeEngine:
    """Deterministic CPU stand-in for ``ButtonEngine.run`` (same signature, incl. ``stage_hook``, and output keys).

    Example:
        >>> seen = []
        >>> out = FakeEngine().run([0.3, -0.2, 0.8], "robot_base", "approach", 0, 2, stage_hook=seen.append)
        >>> seen, len(out["candidates"]), sorted(out["timings"])[:3]
        (['sample:start', 'retarget:start', 'refine:0', 'refine:1'], 2, ['refine_s', 'retarget_s', 'sample_s'])

    Args:
        owner: object with ``call_hook(stage)`` (the backend); ``None`` = no hooks.
        num_frames: clip length T at 20 fps (contact at T // 2).
    """

    def __init__(self, owner: Any = None, num_frames: int = 60):
        self.owner = owner
        self.num_frames = int(num_frames)
        self.fault: dict[str, Any] = {}
        from agentic_humanoids.adapter.fk import foot_sole_height
        from agentic_humanoids.adapter.joint_map import map_27_to_29
        from agentic_humanoids.motiongen.config import load_config

        self.cfg = load_config()
        self.q0 = np.asarray(self.cfg["refine"]["init_joint_angles"], dtype=np.float64)
        h = foot_sole_height(map_27_to_29(self.q0[None].astype(np.float32)), np.zeros((1, 3)), np.array([[1.0, 0, 0, 0]]))
        self.root_z = -float(min(h["left"][0], h["right"][0])) - _GZ  # raw DC root height (lowest sole at -0.035 m)

    def _stage(self, name: str, hook: Any = "owner") -> None:
        """Boundary ``name``: call ``hook`` (default: the owner's, i.e. the hooked sampler's role; ``None``: no hook),
        then apply fault injection (``fail_stage`` prefix match, ``sleep_s``)."""
        if hook == "owner":
            if self.owner is not None:
                self.owner.call_hook(name)
        elif hook is not None:
            hook(name)
        f = self.fault
        if f.get("fail_stage") and name.startswith(str(f["fail_stage"])):
            raise FAKE_EXCEPTIONS.get(str(f.get("raise", "RuntimeError")), RuntimeError)(f"injected failure at {name}")
        if f.get("sleep_s"):
            time.sleep(float(f["sleep_s"]))

    def _candidate(self, i: int, seed: int, variant: str, target: np.ndarray) -> dict[str, Any]:
        from agentic_humanoids.adapter.fk import effector_pos
        from agentic_humanoids.adapter.joint_map import DC_JOINT_NAMES, map_27_to_29

        T, c = self.num_frames, self.num_frames // 2
        q = np.repeat(self.q0[None], T, axis=0)
        q[:, list(DC_JOINT_NAMES).index("right_shoulder_pitch_joint")] += (
            (-0.6 - 0.05 * (seed % 5) - 0.01 * i) * np.sin(np.linspace(0.0, np.pi, T)) ** 2
        )
        root = np.tile([0.0, 0.0, self.root_z], (T, 1))
        quat = np.tile([1.0, 0.0, 0.0, 0.0], (T, 1))
        hand_dc = effector_pos(map_27_to_29(q[c : c + 1]), root[c : c + 1], quat[c : c + 1], "right_rubber_hand")[0]
        hand_rb = hand_dc + np.array([0.0, 0.0, _GZ])
        reasons = ["fake_reject_all"] if self.fault.get("reject_all") else []
        q27 = q.astype(np.float32)[:, :20] if self.fault.get("bad_shape") else q.astype(np.float32)
        return {
            "candidate_index": i, "seed": int(seed), "variant": variant, "skill_id": "fake", "accepted": not reasons,
            "reject_reasons": reasons, "refined": True, "joint_names": list(DC_JOINT_NAMES), "q27": q27,
            "root_pos": root.astype(np.float32), "root_quat_wxyz": quat.astype(np.float32), "fps": 20.0,
            "contact_frame": c, "phases": [], "ground_offset_m": _GZ, "hand_pos_dc": hand_dc,
            "hand_pos_robot_base": hand_rb, "hand_error_m": float(np.linalg.norm(hand_rb - target)),
            "hit_pos_retarget": hand_dc, "target_robot_base": target, "hint_hml3d": np.zeros(3), "refine_s": 0.0,
            "n_iters": None,
            "provenance": {"skill_id": "fake", "text_prompt": "fake engine (no diffusion)", "seed": int(seed),
                           "candidate_index": i, "model_sha256": "fake", "registry_version": None},
        }  # fmt: skip

    def run(self, target_xyz, frame: str = "robot_base", variant: str = "approach", seed: int = 0,
            num_candidates: int = 8, *, frame_ctx: Any = None, params: Any = None, progress: bool = False,
            stage_hook: Any = None) -> dict:  # fmt: skip
        """``ButtonEngine.run`` look-alike: ``{"candidates", "timings", "meta"}``; ``stage_hook`` as in the real engine.

        Example:
            >>> out = FakeEngine().run([0.3, -0.2, 0.8], "robot_base", "stand", 1, 3)
            >>> len(out["candidates"]), out["meta"]["n_accepted"], out["candidates"][0]["q27"].shape
            (3, 3, (60, 27))
        """
        return self._run(target_xyz, variant, seed, num_candidates, params, stage_hook)

    def _run(self, target_xyz: Any, variant: str, seed: int, num_candidates: int, params: Any,
             stage_hook: Any) -> dict:  # fmt: skip
        target = np.asarray(target_xyz, dtype=np.float64).reshape(3)
        p = params if isinstance(params, dict) else (params.model_dump() if params is not None else {})
        t0 = time.time()
        if stage_hook is not None:
            stage_hook("sample:start")  # ButtonEngine.run's own boundary, before the (hooked) sampler's
        self._stage("sample:start")
        self._stage("sample:end")
        t1 = time.time()
        self._stage("retarget:start", stage_hook)
        t2 = time.time()
        cands = []
        batched = variant == "stand" and bool(self.cfg["refine"]["stand"].get("batched", True))
        if batched:
            self._stage("refine:start", stage_hook)
        for i in range(int(num_candidates)):
            if not batched:
                self._stage(f"refine:{i}", stage_hook)
            cands.append(self._candidate(i, int(seed), variant, target))
        if self.fault.get("empty"):
            cands = []
        t3 = time.time()
        return {
            "candidates": cands,
            "timings": {"sample_s": t1 - t0, "retarget_s": t2 - t1, "refine_s": t3 - t2, "total_s": t3 - t0,
                        "sampler_load_s": 0.0},
            "meta": {"hint": {"hml3d": [0.0, 0.0, 0.0], "robot_base": target.tolist(), "in_box": True,
                              "box_distance_m": 0.0, "t_contact": self.num_frames // 2, "extrapolation": False,
                              "clipped": False},
                     "n_accepted": sum(c["accepted"] for c in cands), "num_candidates": int(num_candidates),
                     "variant": variant, "sampling": {"seed": int(seed), "num_candidates": int(num_candidates), **p}},
        }  # fmt: skip


class FakeEngineNoStageHook(FakeEngine):
    """A :class:`FakeEngine` whose ``run`` has no ``stage_hook`` keyword (an engine predating it): the service then
    sees only the sampler and engine-level boundaries.

    Example:
        >>> import inspect
        >>> "stage_hook" in inspect.signature(FakeEngineNoStageHook().run).parameters
        False
    """

    def run(self, target_xyz, frame: str = "robot_base", variant: str = "approach", seed: int = 0,
            num_candidates: int = 8, *, frame_ctx: Any = None, params: Any = None, progress: bool = False) -> dict:  # fmt: skip
        """Same output as :meth:`FakeEngine.run`; no retarget / refine boundaries reach the service.

        Example:
            >>> len(FakeEngineNoStageHook().run([0.3, -0.2, 0.8], "robot_base", "stand", 0, 2)["candidates"])
            2
        """
        return self._run(target_xyz, variant, seed, num_candidates, params, None)


class FakeBackend(LibraryBackend):
    """The 047.1 library with :class:`FakeEngine` (CPU). ``options.fake`` configures fault injection per request.

    Args:
        num_frames: fake clip length (20 fps).
        stage_hook: ``False`` builds a :class:`FakeEngineNoStageHook` (engine without the ``stage_hook`` keyword).

    Example:
        >>> be = FakeBackend(); sorted(be.load()), be.info()["kind"], be.info()["stage_hook_supported"]
        (['load_s'], 'fake', True)
        >>> nb = FakeBackend(stage_hook=False); _ = nb.load(); nb.info()["stage_hook_supported"]
        False
    """

    def __init__(self, num_frames: int = 60, stage_hook: bool = True):
        self.fake_engine: FakeEngine | None = None
        cls = FakeEngine if stage_hook else FakeEngineNoStageHook

        def factory(owner: Any) -> FakeEngine:
            self.fake_engine = cls(owner, num_frames)
            return self.fake_engine

        super().__init__(engine_factory=factory, kind="fake")

    def generate(self, req: MotionRequest, hook: Hook) -> MotionResult:
        """Strip ``options.fake`` (fault injection for the engine), then run the library.

        Example:
            >>> import tempfile
            >>> be = FakeBackend(); seen = []
            >>> req = MotionRequest(skill_id="press_button_stand", num_candidates=1, options={"out_dir": tempfile.mkdtemp(),
            ...                     "fake": {"fail_stage": "retarget"}}, target={"position": [0.3, -0.2, 0.8],
            ...                     "frame": "robot_base", "frame_pose_world": {"pos": [0, 0, 0]}})
            >>> r = be.generate(req, hook=seen.append); r.state.value, seen[-2:]
            ('FAILED', ['sample:end', 'retarget:start'])
        """
        if self.models is None:
            self.load()
        opts = dict(req.options or {})
        fault = dict(opts.pop("fake", None) or {})
        self.fake_engine.fault = fault
        try:
            return super().generate(req.model_copy(update={"options": opts}), hook)
        finally:
            self.fake_engine.fault = {}
