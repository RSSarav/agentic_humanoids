"""``FakeGenerator``: deterministic CPU motions for API-1 contract tests (no diffusion, no retarget; any env).

Each candidate is the default standing pose with a right-shoulder-pitch reach (the API-1 service fake's motion) whose
peak — the contact frame — comes from the job's constraint preset: ``t_contact`` of the catalogue preset evaluated on
the target (robot axes as given), rescaled from the generator's 196 frames to the fake clip. So a skill that exists
only as data (prompt + preset + a profiles bundle) produces a candidate shaped by that data, and the whole API-1 post
(import with the bundle's importer, mirror, IK, validation, ranking) runs on it. Bundles with a ``pick_profile`` get
the pick candidate fields (``contact_end``, ``kind``, ``pelvis_z_contact_m`` ...) and phases. A target-free job (M3
``free_motion``: ``target_gen_rb`` None) gets the same shoulder motion with the contact frame in the middle of the clip,
``hand_error_m`` NaN and no target.

Example:
    >>> from agentic_humanoids.motiongen.generators.base import GenerationJob
    >>> job = GenerationJob(skill_id="press_button_stand", variant="stand", bundle="press_stand", seed=0, k=2,
    ...                     text="<the catalogue prompt>", preset="wrist_press_stand",
    ...                     target_gen_rb=(0.3, -0.15, 1.0))
    >>> seen = []
    >>> run = FakeGenerator().generate(job, stage_hook=seen.append)
    >>> len(run["candidates"]), run["candidates"][0]["q27"].shape, run["meta"]["hint"]["preset"], seen
    (2, (196, 27), 'wrist_press_stand', ['sample:start', 'retarget:start', 'refine:start'])
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .base import GenerationJob, GeneratorCaps, StageHook

__all__ = ["FakeGenerator"]

_GEN_FRAMES = 196    # the generator clip the presets' contact frames refer to


class FakeGenerator:
    """CPU stand-in for a motion generator (see module docs).

    Args:
        models: ignored (the factory signature of :func:`agentic_humanoids.motiongen.generators.get_generator`).
        cfg: motiongen config overrides (default pose ``refine.init_joint_angles``, ground offset
            ``retarget.ground_offset_m``, contact window ``fake_generator.contact_window_frames``).
        num_frames: clip length T at 20 fps (default 196 = the DreamControl clip; the importers' press / pick phase
            schedules need about 30 frames before the contact, so short clips only suit pure generator tests).

    Example:
        >>> FakeGenerator(num_frames=40).caps().max_frames
        40
    """

    name = "fake"

    def __init__(self, models: Any = None, cfg: dict[str, Any] | None = None, num_frames: int = 196):
        from agentic_humanoids.adapter.fk import foot_sole_height
        from agentic_humanoids.adapter.joint_map import map_27_to_29

        from ..config import load_config

        self.cfg = load_config(cfg)
        self.num_frames = int(num_frames)
        self.q0 = np.asarray(self.cfg["refine"]["init_joint_angles"], dtype=np.float64)
        self.gz = float(self.cfg["retarget"]["ground_offset_m"])   # DC ankle-on-floor -> sole-at-0 (as the real path)
        self.contact_frames = int(self.cfg["fake_generator"]["contact_window_frames"])
        h = foot_sole_height(map_27_to_29(self.q0[None].astype(np.float32)), np.zeros((1, 3)), np.array([[1.0, 0, 0, 0]]))
        self.root_z = -float(min(h["left"][0], h["right"][0])) - self.gz   # raw DC root height (lowest sole at -gz)
        self.calls: list[GenerationJob] = []

    def caps(self) -> GeneratorCaps:
        """Capabilities (fake clip length, 20 fps).

        Example:
            >>> FakeGenerator().caps().fps
            20.0
        """
        return GeneratorCaps(name=self.name, max_frames=self.num_frames, fps=20.0, text_only=True,
                             spatial_constraints=True)

    def load(self, cfg: dict[str, Any] | None = None) -> None:
        """Nothing to load.

        Example:
            >>> FakeGenerator().load() is None
            True
        """
        return None

    def contact_frame(self, job: GenerationJob) -> tuple[int, int | None]:
        """``(fake clip contact frame, preset t_contact or None)`` for a job.

        Example:
            >>> j = GenerationJob(skill_id="pick_side_table", variant="stand", bundle="pick_side_stand", seed=0, k=1,
            ...                   preset="wrist_lift_stand", target_gen_rb=(0.3, -0.15, 0.9))
            >>> FakeGenerator().contact_frame(j), FakeGenerator(num_frames=60).contact_frame(j)
            ((30, 30), (9, 30))
        """
        T = self.num_frames
        t = None
        if job.preset:
            from agentic_humanoids.skills import load_catalogue

            pr = load_catalogue().presets.get(job.preset)
            if pr is not None and job.target_gen_rb is not None:
                x, y, z = job.target_gen_rb
                t = int(pr.t_contact.frame({"fwd": x, "left": y, "up": z}))
            elif pr is not None and pr.t_contact.const is not None:
                t = int(pr.t_contact.const)
        if t is None:
            return T // 2, None
        return int(min(max(round(t * (T - 1) / (_GEN_FRAMES - 1)), 1), T - 2)), t

    def generate(self, job: GenerationJob, *, stage_hook: StageHook | None = None) -> dict[str, Any]:
        """K deterministic candidates for ``job`` (see module docs).

        Example:
            >>> j = GenerationJob(skill_id="pick_ground", variant="approach", bundle="pick_ground", seed=1, k=1,
            ...                   preset="wrist_ground_pick", target_gen_rb=(0.7, -0.15, 0.3))
            >>> c = FakeGenerator().generate(j)["candidates"][0]
            >>> c["kind"], c["contact_end"] - c["contact_frame"], c["provenance"]["generator"]
            ('ground', 5, 'fake')
            >>> f = FakeGenerator().generate(GenerationJob(skill_id="free_motion", variant="free", bundle="free", seed=0,
            ...                                            k=1, text="a person bows"))["candidates"][0]
            >>> f["contact_frame"], f["target_robot_base"] is None, np.isnan(f["hand_error_m"])
            (98, True, True)
        """
        from agentic_humanoids.adapter.fk import effector_pos
        from agentic_humanoids.adapter.joint_map import DC_JOINT_NAMES, map_27_to_29

        from ..profiles import load_profiles

        hook = stage_hook or (lambda _n: None)
        self.calls.append(job)
        bundle = load_profiles().bundles[job.bundle]
        pc = None
        if bundle.pick_profile:
            from ..pick.config import profile_cfg

            pc = profile_cfg(bundle.pick_profile)
        t0 = time.time()
        hook("sample:start")
        hook("retarget:start")
        hook("refine:start")
        T, w, gz = self.num_frames, self.contact_frames, self.gz
        c, t_gen = self.contact_frame(job)
        free = job.target_gen_rb is None          # target-free job (M3 free_motion): no target, nominal contact frame
        target = np.asarray(job.target_gen_rb if not free else (0.0, 0.0, 0.0), dtype=np.float64)
        sp = list(DC_JOINT_NAMES).index("right_shoulder_pitch_joint")
        cands = []
        for i in range(int(job.k)):
            q = np.repeat(self.q0[None], T, axis=0)
            ramp = np.sin(np.clip(np.arange(T) / max(c, 1), 0.0, 1.0) * np.pi / 2) ** 2   # 0 -> 1 at the contact
            q[:, sp] += (-0.6 - 0.05 * (job.seed % 5) - 0.01 * i) * ramp
            root = np.tile([0.0, 0.0, self.root_z], (T, 1))
            quat = np.tile([1.0, 0.0, 0.0, 0.0], (T, 1))
            hand_dc = effector_pos(map_27_to_29(q[c:c + 1]), root[c:c + 1], quat[c:c + 1], "right_rubber_hand")[0]
            hand_rb = hand_dc + np.array([0.0, 0.0, gz])
            phases = [("hold", 0, 1), ("reach", 1, c), ("contact", c, c + w), ("retract", c + w, T)]
            cand: dict[str, Any] = {
                "candidate_index": i, "seed": int(job.seed), "variant": bundle.variant, "skill_id": job.skill_id,
                "accepted": True, "reject_reasons": [], "refined": True, "joint_names": list(DC_JOINT_NAMES),
                "q27": q.astype(np.float32), "root_pos": root.astype(np.float32),
                "root_quat_wxyz": quat.astype(np.float32), "fps": 20.0, "contact_frame": c, "phases": phases,
                "ground_offset_m": gz, "hand_pos_dc": hand_dc, "hand_pos_robot_base": hand_rb,
                "hand_error_m": float("nan") if free else float(np.linalg.norm(hand_rb - target)),
                "hit_pos_retarget": hand_dc, "target_robot_base": None if free else target,
                "hint_hml3d": None if free else np.zeros(3),
                "provenance": {"generator": self.name, "skill_id": job.skill_id, "bundle": job.bundle,
                               "text_prompt": job.text, "preset": job.preset, "t_contact_generator": t_gen,
                               "seed": int(job.seed), "candidate_index": i, "model_sha256": "fake"},
            }  # fmt: skip
            if pc is not None:
                cand.update(profile=bundle.pick_profile, kind=pc["kind"], contact_end=c + w,
                            pelvis_z_contact_m=float(root[c, 2]) + gz, retarget_meta={"fake": True},
                            sole_reground=False,
                            sole_reground_smooth_frames=int(pc.get("sole_reground_smooth_frames", 5)))
            cands.append(cand)
        dt = time.time() - t0
        return {"candidates": cands,
                "timings": {"sample_s": dt, "retarget_s": 0.0, "refine_s": 0.0, "total_s": dt, "sampler_load_s": 0.0},
                "meta": {"hint": {"generator": self.name, "preset": job.preset, "t_contact": t_gen, "fake_contact": c,
                                  "robot_base": None if free else target.tolist(), "text_only": free},
                         "sampling": {"seed": int(job.seed), "num_candidates": int(job.k), **job.sampling},
                         "n_accepted": len(cands), "num_candidates": int(job.k), "variant": bundle.variant}}
