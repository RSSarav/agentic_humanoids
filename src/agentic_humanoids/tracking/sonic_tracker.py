"""SonicTracker: run the pretrained GEAR-SONIC whole-body policy closed-loop in Isaac Lab with a
reference motion that we supply at runtime and can replace mid-episode (issues 136, 051/052, 053, 054,
017, 056, 058, 137).  Runs only in the ``.envs/sonic`` environment (Isaac Sim 5.1 / Isaac Lab 2.3.2).

Design (ADR in ``internal/Docs/memory/tracking.md``): *hot-swap the motion library in place*.
SONIC's own ``eval_agent_trl.py`` is executed unmodified up to the point where it would start its
evaluation loop; an ``on_step_end`` hook on its ``ImEvalCallback`` captures the live ``env`` and
``model`` and aborts the rest, so the env, observation managers, policy history buffers and checkpoint
are exactly as SONIC builds them.  A reference is injected by overwriting the single entry of
``env.motion_command.motion_lib`` (``MotionLibBase.load_motions`` re-runs SONIC's own FK/velocity code on
it) and re-pointing the command's cursor to frame 0.  The robot is *not* reset, so segments chain.

Frames and orders at the public API: MuJoCo/SDK joint order (29), world z-up with the env origin
removed, quaternions wxyz, radians, metres; 50 Hz control.

Example (needs a GPU and ~60 s start-up; see ``README.md``)::

    from agentic_humanoids.tracking import SonicTracker
    tr = SonicTracker()                      # loads last.pt once, standing placeholder reference
    tr.reset(seed=0)                         # robot at the standing default pose
    s = tr.step(100)                         # 2 s
    s["status"], round(float(s["root_pos"][2]), 2)     # ('running', 0.76)
    out = tr.execute(motion)                 # CanonicalMotion, chained without reset
    out["status"], out["error"]              # ('ok', None)
    tr.save_telemetry("runs/tracking/run/telemetry.npz"); tr.close()
"""

from __future__ import annotations

import os
import runpy
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import numpy as np

from agentic_humanoids.common.errors import AHError, invalid_request, sim_error, tracking_fault
from agentic_humanoids.common.gpu import job_tmpdir
from agentic_humanoids.tracking.clock import MIN_HOLD_S, PlaybackClock, hold_extension_due
from agentic_humanoids.tracking.config import REPO, SONIC_DIR, TrackerConfig
from agentic_humanoids.tracking.dr import redraw_startup_dr, reset_plan
from agentic_humanoids.tracking.guards import GUARD_CODES, GuardEvent, GuardSet
from agentic_humanoids.tracking.launch import (
    config_hash,
    fds_to_file,
    fix_lock_mode,
    git_revision,
    gpu_env,
    hydra_overrides,
    install_app_hooks,
    verify_checkpoint,
)
from agentic_humanoids.tracking.readout import StateReader
from agentic_humanoids.tracking.reference import (
    Reference,
    align_to_pose,
    apply_ground_fix,
    blend_in,
    check_height_convention,
    constant_reference,
    hold_pad,
    resample_reference,
    standing_reference,
    to_motionlib_entry,
    yaw_of,
)
from agentic_humanoids.tracking.smpl import check_track, hold_track, smpl_track_for_reference, standing_smpl_record
from agentic_humanoids.tracking.telemetry import RUBBER_HAND_OFFSET, Telemetry, mpjpe_l

STEP_DT = 0.02
#: snapshot keys copied verbatim into the telemetry row (hands, contacts, scene)
_SNAP_TO_ROW = ("right_hand_pos", "left_hand_pos", "ref_right_hand_pos", "ref_left_hand_pos", "foot_contact",
                "hand_contact", "foot_contact_force_n", "hand_contact_force_n", "button_travel", "button_vel",
                "button_pose", "prop_pose", "cap_hand_force_n", "cap_total_force_n", "cap_non_hand_force_n",
                "cap_non_hand_push_n", "cap_link_force_n")
_STATUS = {"ROBOT_FELL": "fell", "TRACKING_FAULT": "fault", "TIMEOUT": "timeout", "INVALID_REQUEST": "invalid"}


def motion_source_id(provenance: dict) -> str | None:
    """Short, host-independent id of where a CanonicalMotion came from (telemetry ``source`` when no path is given):
    ``<source>:<task>:<file name>`` from its provenance (absolute host paths are reduced to the file name).

    Example:
        >>> motion_source_id({"source": "dreamcontrol", "task": "Kick", "source_path": "/old/host/Kick_sim2/11_n.pkl"})
        'dreamcontrol:Kick:11_n.pkl'
        >>> motion_source_id({}) is None
        True
    """
    sp = provenance.get("source_path") or provenance.get("path")
    parts = [provenance.get("source"), provenance.get("task"), Path(str(sp)).name if sp else provenance.get("name")]
    parts = [str(x) for x in parts if x]
    return ":".join(parts) if parts else None


class _Captured(BaseException):
    """Raised by the capture hook to unwind SONIC's ``main()`` once env/model exist."""


class SonicTracker:
    """Closed-loop SONIC runtime with a replaceable reference.

    The constructor launches Isaac Sim headless (about 60 s), builds the single-env tracking task (plus
    the ``sim`` task scene when ``cfg.scene`` is set), loads ``last.pt`` once and parks the robot on a
    standing placeholder reference.  One instance per process.

    Args:
        cfg: :class:`TrackerConfig` (default: ``configs/tracking.yaml``).
        app_hooks: callables (no arguments) run right after Kit starts and before SONIC builds the env, e.g. to
            add scene entities such as a torso camera (set ``cfg.enable_cameras`` for camera sensors).

    Example (GPU)::

        tr = SonicTracker(TrackerConfig.load(overrides={"scene": "configs/scenes/button.yaml"}))
        tr.reset(seed=0); tr.step(100)["status"]      # 'running'
    """

    # ------------------------------------------------------------------ construction
    def __init__(self, cfg: TrackerConfig | None = None, app_hooks: list[Callable] | None = None):
        self.cfg = cfg or TrackerConfig.load()
        self._app_hooks = list(app_hooks or [])
        self._t0 = time.time()
        self._work = Path(self.cfg.path(self.cfg.work_dir))
        self._work.mkdir(parents=True, exist_ok=True)
        Path(self.cfg.path(self.cfg.log_dir)).mkdir(parents=True, exist_ok=True)
        # one Kit/SONIC log per process (several trackers may run at once on different GPUs)
        self._launch_log = str(Path(self.cfg.path(self.cfg.log_dir)) / f"tracking_launch_{os.getpid()}.log")
        self._need_reset = True
        self._sim_steps = 0
        self._seg = -1
        self._segments: list[dict] = []
        self._cur_seg: dict | None = None
        self._clock = PlaybackClock()
        self._last_snap: dict | None = None
        self._obs = None
        self._dones = None
        self._seed = self.cfg.seed
        self._button: tuple[np.ndarray, float] | None = None
        self._callbacks: list[Callable] = []
        self._smpl_cur: dict | None = None
        self._n_resets = 0
        self._dr_draw: dict | None = None
        self.guards = GuardSet(self.cfg.guard_config())
        self.last_event: GuardEvent | None = None
        self.scene = None
        self.telemetry: Telemetry | None = None
        self._launch()

    def _launch(self) -> None:
        """Run SONIC's eval main() up to env/model creation and capture them (see module doc)."""
        c = self.cfg
        try:
            g = gpu_env(c.gpu)
        except ValueError as e:
            raise AHError(invalid_request(str(e), stage="tracking")) from e
        if g is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = g
        try:
            self.checkpoint_sha256 = verify_checkpoint(c.path(c.checkpoint), c.checkpoint_sha256)
        except (OSError, ValueError) as e:
            raise AHError(invalid_request(str(e), stage="tracking")) from e
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        os.environ.setdefault("WANDB_MODE", "disabled")
        os.environ["HYDRA_FULL_ERROR"] = "1"
        os.environ.setdefault("TMPDIR", str(job_tmpdir(REPO)))  # resolved <repo>/.tmp (snapshot-safe socket paths)
        fix_lock_mode()
        orig_cwd = os.getcwd()
        os.chdir(SONIC_DIR)
        sys.path.insert(0, str(SONIC_DIR))

        import joblib

        placeholder = str(self._work / "placeholder_stand.pkl")
        joblib.dump({"stand": to_motionlib_entry(standing_reference(c.placeholder_s))}, placeholder, compress=True)
        smpl_ph = None
        if c.use_encoder == "smpl":  # SONIC needs SMPL data for the placeholder when only the SMPL encoder is enabled
            smpl_ph = str(self._work / f"placeholder_smpl_{os.getpid()}.pkl")
            n_ph = standing_reference(c.placeholder_s).num_frames
            joblib.dump({"stand": standing_smpl_record(n_ph)}, smpl_ph, compress=True)

        cap: dict = {}
        with fds_to_file(self._launch_log):
            import isaaclab  # noqa: F401  (must precede torch in SONIC's scripts)
            from gear_sonic.trl.callbacks import im_eval_callback as imc

            def hook(_self, args, state, control, **kw):
                cap.update(kw)
                raise _Captured()

            imc.ImEvalCallback.on_step_end = hook
            hooks = list(self._app_hooks)
            self.hand_patch: dict = {}
            if c.hand_model == "dex3":  # articulated Dex3 fingers (sim.dex3_hand): SONIC keeps its 29 body joints
                from agentic_humanoids.sim.dex3_hand import install_dex3_patch

                hooks.insert(0, lambda: install_dex3_patch(report=self.hand_patch))
            elif c.hand_model == "inspire":  # Inspire RH56DFTP hands grafted on (sim.inspire_isaac); 29 body joints kept
                from agentic_humanoids.sim.inspire_isaac import install_inspire_patch

                hooks.insert(0, lambda: install_inspire_patch(report=self.hand_patch))
            install_app_hooks(c.deterministic_physics, c.path(c.scene) if c.scene else None, c.props, hooks)
            old_argv = sys.argv
            sys.argv = ["eval_agent_trl.py", *hydra_overrides(c, placeholder, str(self._work), smpl_ph)]
            try:
                runpy.run_path(str(SONIC_DIR / "gear_sonic" / "eval_agent_trl.py"), run_name="__main__")
            except _Captured:
                pass
            finally:
                sys.argv = old_argv
        if "env" not in cap:
            os.chdir(orig_cwd)
            raise AHError(sim_error(f"SONIC launch did not reach env creation; see {self._launch_log}",
                                    stage="tracking"))

        import torch

        self._torch = torch
        self.env = cap["env"]
        self.model = cap["model"]
        self.policy = self.model.policy
        self.policy.eval()
        if hasattr(self.policy, "eval_mode"):
            self.policy.eval_mode()
        self.env.set_is_evaluating(True)  # loads library for evaluation + reset_all (as SONIC's eval does)
        self.mc = self.env.motion_command
        self.ml = self.env._motion_lib
        self.robot = self.mc.robot
        self.device = self.mc.device
        mj2il = np.asarray(list(self.ml.m_cfg.mujoco_to_isaaclab_dof), dtype=np.int64)
        self._mj2il = mj2il  # q_il = q_mj[mj2il]
        self._il2mj = np.argsort(mj2il)  # q_mj = q_il[il2mj]
        self.body_names = [str(b) for b in self.mc.cmd_body_names]
        self.joint_names_il = [str(j) for j in self.robot.data.joint_names]
        self.hands = None  # sim.dex3_hand.FingerDriver with hand_model dex3
        if c.hand_model in ("dex3", "inspire"):
            from agentic_humanoids.sim.dex3_hand import BODY_JOINTS_IL, Dex3HandConfig, FingerDriver

            if self.joint_names_il[:29] != BODY_JOINTS_IL:  # readout / DR / il2mj index the first 29 joints
                os.chdir(orig_cwd)
                raise AHError(sim_error(f"articulated-hand robot: the first 29 Isaac Lab joints are not SONIC's body "
                                        f"joints ({self.joint_names_il[:31]})", stage="tracking"))
            if c.hand_model == "dex3":
                self.hands = FingerDriver(self.robot, Dex3HandConfig.from_yaml())
            else:
                from agentic_humanoids.sim.inspire_hand import InspireHandConfig
                from agentic_humanoids.sim.inspire_isaac import InspireFingerDriver

                sc = self.mc._env.scene
                self.hands = InspireFingerDriver(self.robot, InspireHandConfig.from_yaml(),
                                                 sc["contact_forces"] if "contact_forces" in sc.keys() else None)
        self._isaac_scene = self.mc._env.scene
        self._origin = self._isaac_scene.env_origins[0].detach().cpu().numpy().astype(np.float64)
        if c.scene:
            from agentic_humanoids.sim.scene_builder import ButtonSceneHandle

            self.scene = ButtonSceneHandle(self._isaac_scene)
        props = [(str(p["name"]), self._isaac_scene[f"prop_{p['name']}"]) for p in (c.props or [])]
        try:
            contact = self._isaac_scene["contact_forces"]
        except KeyError:
            contact = None
        self._reader = StateReader(self.mc, self.robot, contact, self._origin, self._il2mj, self.body_names,
                                   button=self.scene, props=props, contact_threshold_n=c.contact_force_threshold_n)
        self.telemetry = Telemetry(body_names=self.body_names, segments=self._segments,
                                   prop_names=self._reader.prop_names)
        os.chdir(orig_cwd)
        self._git = {"repo": git_revision(str(REPO)), "sonic": git_revision(str(SONIC_DIR))}
        self.launch_seconds = time.time() - self._t0

    # ------------------------------------------------------------------ reference handling
    def _smpl_for(self, ref: Reference, smpl: dict | None, src: dict | None, auto_hold: bool) -> dict | None:
        """SMPL record of the library entry: mapped from ``smpl`` (source rate) onto ``ref``'s timeline, a hold of the
        current track (auto hold), or None (SONIC's zero SMPL data; refused when the SMPL encoder is selected)."""
        if smpl is not None:
            try:
                check_track(smpl, int(src["n_src"]))
                ys = yaw_of(ref.root_quat[ref.n_lead_in]) - float(src["yaw0"])
                return smpl_track_for_reference(smpl, src_fps=float(src["fps"]), n_lead_in=ref.n_lead_in,
                                                n_motion=ref.n_motion, n_total=ref.num_frames,
                                                time_scale=float(src.get("time_scale", 1.0)), yaw_shift=ys)
            except ValueError as e:
                raise AHError(invalid_request(f"invalid SMPL track: {e}", stage="tracking")) from e
        if auto_hold and self._smpl_cur is not None:
            return hold_track(self._smpl_cur, ref.num_frames)
        if self.cfg.use_encoder == "smpl":
            raise AHError(invalid_request(
                "use_encoder=smpl needs a SMPL track for every reference (reset(reference={..., 'smpl': track}) or "
                "set_reference(..., smpl=track); adapter.smpl_converter.human_to_sonic_smpl makes one). Without it "
                "SONIC feeds its SMPL encoder zeros.", stage="tracking"))
        return None

    def _install(self, ref: Reference, name: str, time_scale: float = 1.0, auto_hold: bool = False,
                 source: str | None = None, smpl: dict | None = None, smpl_src: dict | None = None) -> None:
        """Overwrite the (single-entry) motion library with ``ref`` and point the cursor at frame 0.

        The robot is not touched.  This is the hot-swap.  ``smpl`` (source-rate SMPL track, ``smpl_src`` =
        ``{n_src, fps, yaw0, time_scale}`` of the robot source) fills SONIC's SMPL record for ``use_encoder=smpl``.
        """
        torch = self._torch
        ml, mc = self.ml, self.mc
        track = self._smpl_for(ref, smpl, smpl_src, auto_hold)
        entry = to_motionlib_entry(ref)
        ml._motion_data_list = np.array([entry], dtype=object)
        ml._motion_data_keys = np.array([name])
        ml._num_unique_motions = 1
        ml._sampling_prob = torch.ones(1, device=self.device)
        if ml.smpl_data is not None:  # one SMPL record per library entry; SONIC marks a motion "has SMPL" by its key
            ml.smpl_data = [None if track is None else dict(track)]
            ml.smpl_data_keys = set() if track is None else {name}
        self._smpl_cur = track
        with fds_to_file(self._launch_log):
            cwd = os.getcwd()
            ml.load_motions(random_sample=False, start_idx=0, num_motions_to_load=1, is_evaluation=True)
            os.chdir(cwd)
        if self.cfg.velocity_source == "analytic" and ref.qd is not None:
            ml.dof_vel = torch.as_tensor(ref.qd[:, self._mj2il], dtype=torch.float32, device=self.device)
        mc.motion_ids[:] = 0
        mc.motion_start_time_steps[:] = 0
        mc.time_steps[:] = 0
        mc.motion_num_steps[:] = ml.get_motion_num_steps(mc.motion_ids)
        self._ref = ref
        self._seg += 1
        self._cur_seg = {
            "name": name, "segment_id": self._seg, "start_step": self._sim_steps, "n_lead_in": int(ref.n_lead_in),
            "n_motion": int(ref.n_motion), "n_frames": int(ref.num_frames), "time_scale": float(time_scale),
            "auto_hold": bool(auto_hold), "source": source, "smpl": track is not None,
        }
        self._clock = PlaybackClock(slow_down=1.0 / time_scale, seg_start=self._sim_steps + int(ref.n_lead_in))
        self._segments.append(self._cur_seg)

    def _prepare(self, q, root_pos, root_quat, fps, ground_fix_m, time_scale=1.0) -> Reference:
        gf = self.cfg.ground_fix_m if ground_fix_m is None else ground_fix_m
        if not time_scale > 0:
            raise AHError(invalid_request("time_scale must be > 0", stage="tracking"))
        try:
            r = resample_reference(q, root_pos, root_quat, fps * time_scale)
        except ValueError as e:
            raise AHError(invalid_request(f"invalid reference: {e}", stage="tracking")) from e
        if gf:
            r = apply_ground_fix(r, gf)
        return r

    def set_reference(self, q, root_pos, root_quat, fps, *, align: bool = True, lead_in_s: float | None = None,
                      ground_fix_m: float | None = None, end_hold_s: float | None = None,
                      time_scale: float = 1.0, name: str | None = None, source: str | None = None,
                      smpl: dict | None = None) -> dict:
        """Replace the reference **without resetting the robot** (hot-swap).

        The reference is resampled to 50 Hz (clamped cubic spline / RotationSpline), shifted by the ground
        fix, optionally *re-grounded* (rigidly moved in xy/yaw so its first pelvis frame is where the robot's
        pelvis is now), prefixed by a quintic lead-in from the robot's measured pose, padded with an end
        hold, and written into SONIC's motion library.  The next ``step`` tracks it from its first frame.

        Args:
            q: (T, 29) joint angles, MuJoCo order, rad.
            root_pos: (T, 3) pelvis world position, m.
            root_quat: (T, 4) pelvis orientation, wxyz.
            fps: source frame rate.
            align: re-ground to the robot's current pelvis xy/yaw (needed: SONIC terminates when the
                reference anchor is > 0.25 m from the robot).
            lead_in_s: blend-in seconds (``None`` = ``cfg.lead_in_s``; ``0`` disables).
            ground_fix_m: metres added to pelvis z (``None`` = ``cfg.ground_fix_m`` = 0 for sole-at-0
                motions; ``0.035`` for raw DreamControl arrays).
            end_hold_s: seconds of last-frame hold appended (``None`` = ``cfg.end_hold_s``; at least
                ``clock.MIN_HOLD_S`` = 2 s is always padded); the tracker extends the hold automatically before it
                runs out, and only after the real motion has ended.
            time_scale: playback speed (``0.5`` = half speed: the clip is stretched to twice its duration).
            name: label stored in the telemetry segment table.
            source: where the motion came from (path or id), stored in the segment table and telemetry meta.
            smpl: SMPL track for ``use_encoder=smpl`` (``{pose_aa (T,72), smpl_joints (T,24,3), transl (T,3), fps}``,
                one frame per source frame of ``q``; ``adapter.smpl_converter.human_to_sonic_smpl``). It is put on the
                same 50 Hz timeline, lead-in, hold and re-grounding yaw as the robot reference (``tracking.smpl``).
                Required when ``cfg.use_encoder == "smpl"``, ignored by the other encoders.

        Returns:
            Segment dict ``{name, segment_id, start_step, n_lead_in, n_motion, n_frames, time_scale, auto_hold,
            source, smpl}``.

        Raises:
            AHError: ``INVALID_REQUEST`` (bad arrays), ``TRACKING_FAULT`` (no reset yet / reset required).

        Example (GPU)::

            seg = tr.set_reference(q, pos, quat, fps=20)    # chain; robot keeps standing/walking
            seg["n_lead_in"]                                 # 25 frames = 0.5 s
        """
        if self._last_snap is None or self._need_reset:
            raise AHError(tracking_fault("call reset() before set_reference() (first use, or after a guard "
                                         "trip / termination)", stage="tracking"))
        li = self.cfg.lead_in_s if lead_in_s is None else lead_in_s
        eh = self.cfg.end_hold_s if end_hold_s is None else end_hold_s
        r = self._prepare(q, root_pos, root_quat, fps, ground_fix_m, time_scale)
        st = self._state_from_snap(self._last_snap)
        if align:
            r = align_to_pose(r, st["root_pos"][:2], yaw_of(st["root_quat"]))
        if li > 0:
            r = blend_in(r, st["q"], st["root_pos"], st["root_quat"], li)
        r = hold_pad(r, max(eh, MIN_HOLD_S))
        src = {"n_src": len(q), "fps": fps, "yaw0": yaw_of(np.asarray(root_quat, dtype=np.float64)[0]),
               "time_scale": time_scale}
        self._install(r, name or f"seg{self._seg + 1}", time_scale=time_scale, source=source, smpl=smpl, smpl_src=src)
        return dict(self._cur_seg)

    def chain_reference(self, q, root_pos, root_quat, fps, **kw) -> dict:
        """Alias of :meth:`set_reference` (re-ground + lead-in, no reset).

        Example (GPU)::

            tr.chain_reference(q2, p2, quat2, fps=20)   # same as set_reference(...)
        """
        return self.set_reference(q, root_pos, root_quat, fps, **kw)

    def set_motion(self, motion, **kw) -> dict:
        """:meth:`set_reference` from a ``CanonicalMotion`` (checks the sole-at-0 height convention first).

        Args:
            motion: ``agentic_humanoids.schemas.CanonicalMotion`` (29 joints, MuJoCo order, wxyz).
            **kw: any :meth:`set_reference` keyword (``ground_fix_m`` defaults to ``cfg.ground_fix_m`` = 0).

        Returns:
            The segment dict of :meth:`set_reference`, plus ``contact_lib_frame`` (library frame of the motion's
            ``contact_frame``, or ``None``) and ``end_effector``.

        Raises:
            AHError: ``INVALID_REQUEST`` if the feet start below the floor (see ``reference.check_height_convention``).

        Example (GPU)::

            from agentic_humanoids.schemas.motion import load_npz
            seg = tr.set_motion(load_npz("runs/import_dc/Button_Press/0_n.npz"), name="press")
            seg["name"], seg["n_lead_in"], seg["n_motion"], seg["contact_lib_frame"]   # ('press', 25, 561, 282)
        """
        if self.cfg.height_check and not kw.get("ground_fix_m"):
            check_height_convention(motion, self.cfg.height_check_tol_m)
        prov = motion.provenance or {}
        if not kw.get("name") and isinstance(prov.get("name"), str):
            kw["name"] = prov["name"]
        if kw.get("source") is None:
            kw["source"] = motion_source_id(prov)
        self.set_reference(motion.q, motion.root_pos, motion.root_quat, motion.fps, **kw)
        cf = getattr(motion, "contact_frame", None)
        self._cur_seg["contact_lib_frame"] = None if cf is None else self.segment_frame(cf, motion.fps)
        self._cur_seg["end_effector"] = getattr(motion, "end_effector", None)
        return dict(self._cur_seg)

    def load_motion(self, path: str, **kw) -> dict:
        """:meth:`set_motion` from a CanonicalMotion ``.npz`` path (the path is recorded as the segment ``source``).

        Example (GPU)::

            seg = tr.load_motion("runs/import_dc/Kick/11_n.npz", name="kick")
            seg["name"], seg["source"]          # ('kick', 'runs/import_dc/Kick/11_n.npz')
        """
        from agentic_humanoids.schemas.motion import load_npz

        kw.setdefault("name", Path(path).stem)
        ap = Path(path).resolve()
        kw.setdefault("source", str(ap.relative_to(REPO)) if ap.is_relative_to(REPO) else str(path))
        return self.set_motion(load_npz(path), **kw)

    def _hold_at(self, q, root_pos, root_quat, name: str) -> None:
        r = constant_reference(q, root_pos, root_quat, max(self.cfg.end_hold_s, MIN_HOLD_S))
        self._install(r, name, auto_hold=True, source=(self._cur_seg or {}).get("source"))

    def segment_frame(self, src_frame: float, src_fps: float) -> int:
        """50 Hz library frame of the current segment that shows source frame ``src_frame`` (lead-in and
        ``time_scale`` included), e.g. a CanonicalMotion's ``contact_frame``.

        Example (GPU)::

            tr.set_motion(m); tr.segment_frame(m.contact_frame, m.fps)    # 25 + 103 * 2.5 = 282
        """
        seg = self._cur_seg
        return int(round(seg["n_lead_in"] + src_frame * 50.0 / (src_fps * seg["time_scale"])))

    def reference_body_pose(self, body: str, frame: int) -> tuple[np.ndarray, np.ndarray]:
        """Pose of a tracked body in the current segment's reference at library ``frame``: (pos (3) env-local m,
        quat (4) wxyz).  Read from SONIC's motion library (its own FK), i.e. the re-grounded reference.

        Example (GPU)::

            p, q = tr.reference_body_pose("right_wrist_yaw_link", tr.segment_frame(m.contact_frame, m.fps))
            p.shape, q.shape          # ((3,), (4,))
        """
        torch = self._torch
        bi = self.body_names.index(body)
        f = int(np.clip(frame, 0, self._cur_seg["n_frames"] - 1))
        mid = torch.zeros(1, dtype=torch.long, device=self.device)
        ft = torch.tensor([f], dtype=torch.long, device=self.device)
        p = self.ml.get_body_pos_w(mid, ft)[0, bi].detach().cpu().numpy().astype(np.float64)
        q = self.ml.get_body_quat_w(mid, ft)[0, bi].detach().cpu().numpy().astype(np.float64)
        return p, q

    # ------------------------------------------------------------------ scene
    def set_button(self, face_xyz, yaw: float = 0.0) -> None:
        """Place the button cap's rest-face centre at ``face_xyz`` (env-local m) with wall yaw ``yaw`` (rad).

        Needs ``cfg.scene``.  Re-applied after every :meth:`reset`.

        Example (GPU, scene)::

            tr.set_button([0.55, -0.20, 1.05], yaw=0.0); tr.button_travel()     # 0.0
        """
        if self.scene is None:
            raise AHError(invalid_request("no scene loaded (set tracking.scene)", stage="tracking"))
        self._button = (np.asarray(face_xyz, dtype=np.float64).reshape(3), float(yaw))
        self.scene.set_button([0], self._button[0][None], np.array([self._button[1]]))

    def button_travel(self) -> float | None:
        """Current cap depression (m), or ``None`` without a scene.

        Example (GPU, scene)::

            tr.button_travel()        # 0.0 at rest
        """
        if self.scene is None:
            return None
        return float(self.scene.button_depression()[0].item())

    def add_step_callback(self, fn: Callable) -> None:
        """Call ``fn(tracker, info)`` after every control step (``info`` = the step's telemetry row).

        Example (GPU)::

            seen = []; tr.add_step_callback(lambda t, row: seen.append(row["time_s"]))
            tr.step(2); seen          # [0.02, 0.04]   (after reset(); time_s counts from the reset)
        """
        self._callbacks.append(fn)

    # ------------------------------------------------------------------ reset / state
    def reset(self, seed: int | None = None, reference: dict | None = None, *,
              spawn_xy_yaw: tuple[float, float, float] | None = None, settle_s: float | None = None,
              dr_seed: int | None = None) -> dict:
        """Deterministic reset (issue 017): seed everything, restore the standing pose or the first
        frame of ``reference``, clear policy/observation history, guards, segments and telemetry, and put the button
        and every prop back to its configured pose.

        DR off: from the second reset on (``cfg.reset_physics``) the PhysX scene is re-created first, which makes a
        same-seed episode bitwise identical to the first episode of a fresh process (about 3 s extra per reset).
        DR on with ``cfg.dr_per_reset`` (default): EVERY reset re-creates the PhysX scene (drops the previous draw) and
        re-draws SONIC's startup DR from ``dr_seed`` (:func:`~agentic_humanoids.tracking.dr.redraw_startup_dr`), then
        re-seeds with ``seed`` for the episode; same seeds -> same draw and a bitwise-identical episode, different
        seeds -> independent draws.  The draw is in :meth:`dr_draw` and in telemetry meta (``dr``).

        Args:
            seed: RNG seed (``None`` = ``cfg.seed``).  Python, numpy and torch (CPU+CUDA) are seeded.
            reference: ``None`` -> standing placeholder at the origin.  Else a dict with ``q``,
                ``root_pos``, ``root_quat``, ``fps`` (and optional ``ground_fix_m``, ``end_hold_s``,
                ``time_scale``, ``name``, ``source``, ``smpl`` = SMPL track for ``use_encoder=smpl``, see
                :meth:`set_reference`); the robot is spawned *exactly* on its first frame (as SONIC's eval
                does; replay-benchmark mode) with no lead-in and no re-grounding.
            spawn_xy_yaw: env-local ``(x, y, yaw)`` to spawn at (the standing reference, or ``reference``, is moved
                rigidly there; SONIC's reset then writes the robot onto its first frame).  ``None`` = the origin /
                the reference's own pose.
            settle_s: standing resets only: seconds to step on the standing reference before returning
                (``None`` = ``cfg.settle_s``; recorded in telemetry as part of segment 0).
            dr_seed: seed of the DR draw (``None`` = ``seed``); only used with DR on and ``cfg.dr_per_reset``.

        Returns:
            :meth:`robot_state` after the reset (and settle).

        Raises:
            AHError: ``SIM_ERROR`` if the DR re-draw fails; ``INVALID_REQUEST`` for a bad reference / SMPL track, or a
                reference without ``smpl`` (and the standing reset) while ``cfg.use_encoder == "smpl"``.

        Example (GPU)::

            s = tr.reset(seed=0); round(float(s["root_pos"][2]), 2)     # 0.76
            s = tr.reset(seed=0, spawn_xy_yaw=(0.5, -0.3, 1.0), settle_s=1.0)
            np.round(s["root_pos"][:2], 2)                              # array([ 0.5, -0.3])
            # DR on (dr_per_reset): fresh draw per seed
            tr.reset(seed=3); tr.dr_draw()["seed"], tr.dr_draw()["mass_scale"]["torso_link"]   # (3, 1.23...)
        """
        torch = self._torch
        seed = self.cfg.seed if seed is None else int(seed)
        self._seed = seed
        self._seed_all(seed)
        c = self.cfg
        hard, redraw = reset_plan(c.domain_randomization, c.reset_physics, c.dr_per_reset, self._n_resets)
        if hard:
            # Re-create the PhysX scene (timeline stop/play): without it PhysX keeps solver/contact state from the
            # previous episode and a same-seed repeat in this process diverges by centimetres (spikes 6-8).  With DR
            # on it also drops the previous DR draw (masses/COMs/materials back to USD, nominal default joint pos).
            with fds_to_file(self._launch_log):
                self._isaac_scene_sim().reset(soft=False)
        if redraw:
            dseed = seed if dr_seed is None else int(dr_seed)
            self._seed_all(dseed)
            from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES

            try:
                with fds_to_file(self._launch_log):
                    d = redraw_startup_dr(self.mc._env, self.robot, self._il2mj, list(G1_JOINT_NAMES))
            except Exception as e:  # noqa: BLE001 - Isaac errors become a structured SIM_ERROR
                raise AHError(sim_error(f"domain-randomization re-draw failed: {e!r}", stage="tracking")) from e
            self._dr_draw = {"seed": dseed, "mode": "per_reset", **d}
            self._seed_all(seed)  # episode RNG stream independent of the DR draw
        self._n_resets += 1
        self._segments.clear()
        self.telemetry = Telemetry(body_names=self.body_names, segments=self._segments)
        self.guards.reset()
        self.last_event = None
        self._seg = -1
        self._sim_steps = 0
        src = None
        smpl = smpl_src = None
        if reference is None:
            ref, name, ts = standing_reference(self.cfg.placeholder_s), "stand", 1.0
            eh = self.cfg.end_hold_s
        else:
            eh = reference.get("end_hold_s", self.cfg.end_hold_s)
            ts = float(reference.get("time_scale", 1.0))
            ref = self._prepare(reference["q"], reference["root_pos"], reference["root_quat"], reference["fps"],
                                reference.get("ground_fix_m"), ts)
            name, src = reference.get("name", "ref0"), reference.get("source")
            smpl = reference.get("smpl")
            smpl_src = {"n_src": len(reference["q"]), "fps": reference["fps"], "time_scale": ts,
                        "yaw0": yaw_of(np.asarray(reference["root_quat"], dtype=np.float64)[0])}
        if spawn_xy_yaw is not None:
            ref = align_to_pose(ref, np.asarray(spawn_xy_yaw[:2], np.float64), float(spawn_xy_yaw[2]))
        self._smpl_cur = None
        self._install(hold_pad(ref, max(eh, MIN_HOLD_S)), name, time_scale=ts, source=src, smpl=smpl, smpl_src=smpl_src)
        with torch.no_grad():
            obs = self.env.reset_all()
        self.policy.init_rollout()
        self._reset_props()
        if getattr(self, "hands", None) is not None:  # absent on trackers built without __init__ (tests)
            self.hands.reset()  # both hands open
        self._obs = obs
        self._dones = torch.zeros(self.env.num_envs, dtype=torch.long, device=self.device)
        self._need_reset = False
        self._last_snap = self._gather()
        settle = self.cfg.settle_s if settle_s is None else float(settle_s)
        if reference is None and settle > 0:
            self.step(int(round(settle / STEP_DT)))
        return self._state_from_snap(self._last_snap)

    def _seed_all(self, seed: int) -> None:
        """Seed python, numpy and torch (CPU + every CUDA device)."""
        import random

        random.seed(seed)
        np.random.seed(seed)
        self._torch.manual_seed(seed)
        self._torch.cuda.manual_seed_all(seed)

    def dr_draw(self) -> dict | None:
        """The domain-randomization draw in effect (``None`` when DR is off or before the first reset).

        DR on with ``cfg.dr_per_reset``: the draw of the last :meth:`reset` (``seed``, ``mode='per_reset'``,
        ``terms``, ``mass_scale`` {body: x}, ``com_offset_m`` {body: [dx,dy,dz]}, ``joint_default_offset_rad``
        {joint: rad}, per-shape ``friction_static`` / ``friction_dynamic`` / ``restitution`` (+ ``*_range``),
        ``nominal_hash``, ``draw_hash``, ``action_offset_err_rad``).  DR on, legacy: ``{'mode': 'per_process'}`` (the
        launch-time draw is not read back).

        Example (GPU, DR on)::

            tr.reset(seed=1); d = tr.dr_draw(); d["seed"], d["draw_hash"]      # (1, '5c0e...')
        """
        if not self.cfg.domain_randomization:
            return None
        if not self.cfg.dr_per_reset:
            return {"mode": "per_process", "seed": None}
        return None if self._dr_draw is None else dict(self._dr_draw)

    def _reset_props(self) -> None:
        """Button back to its configured pose (cap at rest); props to their configured (default) root state."""
        if self._button is not None:
            self.scene.set_button([0], self._button[0][None], np.array([self._button[1]]))
        for _, obj in self._reader.props:
            st = obj.data.default_root_state.clone()
            st[:, :3] += self._isaac_scene.env_origins
            obj.write_root_pose_to_sim(st[:, :7])
            obj.write_root_velocity_to_sim(st[:, 7:] * 0.0)
            obj.reset()

    def _isaac_scene_sim(self):
        return self.mc._env.sim

    @property
    def isaac_scene(self):
        """The live Isaac Lab ``InteractiveScene`` (robot ``isaac_scene["robot"]``, sensors, the sim props).

        Example (GPU)::

            type(tr.isaac_scene).__name__, "contact_forces" in tr.isaac_scene.keys()      # ('InteractiveScene', True)
        """
        return self._isaac_scene

    @property
    def origin(self) -> np.ndarray:
        """World position (3,) of env 0's origin; every position this class returns has it subtracted.

        Example (GPU)::

            tr.origin            # array([0., 0., 0.])
        """
        return self._origin.copy()

    def body_poses(self) -> dict:
        """All robot bodies (incl. the merged Dex3 hand links), env-local: ``names``, ``pos (B,3)``, ``quat (B,4)`` wxyz.

        Example (GPU)::

            b = tr.body_poses(); b["pos"].shape, "right_wrist_yaw_link" in b["names"]     # ((B, 3), True)
        """
        d = self.robot.data
        pos = d.body_pos_w[0].detach().cpu().numpy().astype(np.float64) - self._origin
        quat = d.body_quat_w[0].detach().cpu().numpy().astype(np.float64)
        return {"names": [str(n) for n in self.robot.body_names], "pos": pos, "quat": quat}

    def _gather(self) -> dict:
        """One GPU->CPU transfer of everything telemetry needs (``readout.StateReader``)."""
        return self._reader.snapshot()

    def _state_from_snap(self, s: dict) -> dict:
        return {
            "q": s["robot_q"].copy(), "qd": s["robot_qd"].copy(), "root_pos": s["robot_root_pos"].copy(),
            "root_quat": s["robot_root_quat"].copy(), "body_pos": s["robot_body_pos"].copy(),
            "body_names": list(self.body_names), "ref_idx": s["ref_idx"],
        }

    def robot_state(self) -> dict:
        """Ground-truth robot state (MuJoCo joint order, env-local world frame, wxyz).

        Returns:
            dict ``q (29)``, ``qd (29)``, ``root_pos (3)``, ``root_quat (4)``, ``body_pos (14,3)``,
            ``body_names``, ``ref_idx`` (cursor in the current segment).

        Example (GPU)::

            s = tr.robot_state(); s["q"].shape, s["root_quat"].shape     # ((29,), (4,))
        """
        return self._state_from_snap(self._gather())

    # ------------------------------------------------------------------ stepping
    def _row(self, snap: dict, a: np.ndarray, *, terminated: bool, guard_code: int) -> dict:
        seg = self._cur_seg
        row = dict(
            time_s=self._sim_steps * STEP_DT, ref_time_s=self._clock.t_ref(self._sim_steps),
            segment_id=seg["segment_id"], ref_idx=snap["ref_idx"], ref_q=snap["ref_q"], robot_q=snap["robot_q"],
            robot_qd=snap["robot_qd"], ref_root_pos=snap["ref_body_pos"][0], robot_root_pos=snap["robot_root_pos"],
            ref_root_quat=snap["ref_body_quat"][0], robot_root_quat=snap["robot_root_quat"],
            robot_root_linvel=snap["robot_root_linvel"], robot_root_angvel=snap["robot_root_angvel"],
            ref_body_pos=snap["ref_body_pos"], robot_body_pos=snap["robot_body_pos"],
            ref_body_quat=snap["ref_body_quat"], robot_body_quat=snap["robot_body_quat"], actions=a,
            terminated=terminated, ref_done=snap["ref_idx"] >= seg["n_motion"], guard_code=guard_code,
        )
        for k in _SNAP_TO_ROW:
            if k in snap:
                row[k] = snap[k]
        return row

    def _info(self, steps: int, exhausted: bool = False, terminated: bool = False) -> dict:
        snap, seg, ev = self._last_snap, self._cur_seg, self.last_event
        out = self._state_from_snap(snap)
        out.update(
            time_s=self._sim_steps * STEP_DT, steps=steps, segment_id=seg["segment_id"],
            ref_time_s=self._clock.t_ref(self._sim_steps), ref_done=bool(snap["ref_idx"] >= seg["n_motion"]),
            terminated=terminated, ref_exhausted=exhausted, guard=None if ev is None else ev.as_dict(),
            status="running" if ev is None else _STATUS.get(ev.code, "fault"),
            action_norm=float(self._last_action_norm),
        )
        return out

    def step(self, n: int = 1) -> dict:
        """Advance ``n`` control steps (20 ms each; 50 Hz).  Stops early on a guard trip or SONIC termination.

        Returns:
            StepInfo dict: ``time_s``, ``steps`` (done), ``segment_id``, ``ref_time_s``, ``ref_done`` (real
            motion finished, robot holding the last pose), ``terminated`` (SONIC termination fired: the env
            auto-reset, so call :meth:`reset`), ``ref_exhausted``, ``guard`` (``None`` or the event dict),
            ``status`` (``running`` | ``fell`` | ``fault`` | ``timeout``), ``action_norm`` plus
            :meth:`robot_state` fields.

        Raises:
            AHError: ``TRACKING_FAULT`` if called before :meth:`reset` or after a stop-mode trip.

        Example (GPU)::

            s = tr.step(50); s["steps"], s["status"], round(s["time_s"], 2)    # (50, 'running', 1.0)
        """
        if self._need_reset or self._obs is None:
            raise AHError(tracking_fault("step() requires reset() (first use, or after a guard trip / "
                                         "termination)", stage="tracking"))
        torch = self._torch
        done_steps = 0
        self.last_event = None
        for _ in range(int(n)):
            if getattr(self, "hands", None) is not None:
                self.hands.step()  # finger PD targets (SONIC's action covers the 29 body joints only)
            with torch.no_grad():
                a = self.policy.act_inference(obs_dict=self._obs, cur_dones=self._dones, skip_episode_attnmask=True)
                obs, _rew, dones, extras = self.env.step({"actions": a})
            a_np = a[0].detach().float().cpu().numpy().astype(np.float64)[self._il2mj]
            self._last_action_norm = float(np.linalg.norm(a_np))
            tout = extras["time_outs"].bool().reshape(-1)
            died = dones.bool().reshape(-1) & ~tout
            self._sim_steps += 1
            done_steps += 1
            if bool(died.any()) or bool(tout.any()):
                terminated = bool(died.any())
                ev = (self.guards.sonic_termination(self._sim_steps) if terminated
                      else self.guards.timeout(self._sim_steps, "reference library exhausted (env auto-reset)"))
                self.last_event = ev
                self.telemetry.append(self._row(self._last_snap, a_np, terminated=True,
                                                guard_code=GUARD_CODES[ev.guard]))
                self._need_reset = True
                return self._info(done_steps, exhausted=not terminated, terminated=terminated)
            self._obs = obs
            self._dones = died.long()
            snap = self._gather()
            self._last_snap = snap
            ev = self.guards.check(dict(q=snap["robot_q"], qd=snap["robot_qd"], root_pos=snap["robot_root_pos"],
                                        root_quat=snap["robot_root_quat"], action=a_np,
                                        ref_root_pos=snap["ref_body_pos"][0], ref_root_quat=snap["ref_body_quat"][0]),
                                   self._sim_steps)
            row = self._row(snap, a_np, terminated=False, guard_code=0 if ev is None else GUARD_CODES[ev.guard])
            self.telemetry.append(row)
            for fn in self._callbacks:
                fn(self, row)
            if ev is not None:
                self.last_event = ev
                if self.guards.cfg.on_trip == "hold":
                    self._hold_at(snap["robot_q"], snap["robot_root_pos"], snap["robot_root_quat"], "guard_hold")
                    self.guards.reset()
                else:
                    self._need_reset = True
                break
            seg = self._cur_seg
            if hold_extension_due(snap["ref_idx"], seg["n_motion"], seg["n_frames"]):  # long wait: extend the hold
                self._hold_at(self._ref.q[-1], self._ref.root_pos[-1], self._ref.root_quat[-1],
                              f"{self._cur_seg['name'].split('/')[0]}/hold")
        return self._info(done_steps)

    _last_action_norm = 0.0

    def run_until_ref_done(self, max_s: float = 120.0, extra_hold_s: float = 0.0) -> dict:
        """Step until the current segment's real motion has finished (plus ``extra_hold_s``), a guard or
        termination fires, or the sim budget ``max_s`` / wall budget ``cfg.max_wall_s`` runs out (then
        ``status == 'timeout'``).

        Example (GPU)::

            s = tr.run_until_ref_done(max_s=30); s["status"], s["ref_done"]    # ('running', True)
        """
        n_max = int(round(max_s / STEP_DT))
        t_wall = time.time()
        done = 0
        s = self._info(0)
        while done < n_max:
            s = self.step(min(10, n_max - done))
            done += s["steps"]
            if s["status"] != "running":
                return s
            if s["ref_done"]:
                if extra_hold_s > 0:
                    s = self.step(int(round(extra_hold_s / STEP_DT)))
                return s
            if self.cfg.max_wall_s and time.time() - t_wall > self.cfg.max_wall_s:
                self.last_event = self.guards.timeout(self._sim_steps, f"wall budget {self.cfg.max_wall_s} s")
                return self._info(s["steps"])
        self.last_event = self.guards.timeout(self._sim_steps, f"sim budget {max_s} s before the reference ended")
        return self._info(s["steps"])

    def execute(self, motion, *, max_s: float = 120.0, extra_hold_s: float = 0.0,
                telemetry_path: str | None = None, **kw) -> dict:
        """Chain ``motion`` (CanonicalMotion, or dict ``q, root_pos, root_quat, fps``) and run it to the end.

        Never raises for runtime faults: they come back as ``status`` + ``error`` (an ``ErrorInfo`` dict).

        Args:
            motion: the reference.
            max_s: sim-time budget (s) -> ``TIMEOUT``.
            extra_hold_s: keep stepping this long after the motion ended (e.g. let a press dwell settle).
            telemetry_path: if given, save telemetry there at the end (also after a fault).
            **kw: :meth:`set_reference` keywords.

        Returns:
            RunSummary ``{status ('ok'|'fell'|'fault'|'timeout'|'invalid'), error, segment, steps, time_s,
            mpjpe_l_mm, pelvis_drift_m, telemetry_path}``.

        Example (GPU)::

            out = tr.execute(load_npz("runs/import_dc/Kick/11_n.npz"))
            out["status"], round(out["mpjpe_l_mm"])      # ('ok', 21)
        """
        start = self._sim_steps
        try:
            if isinstance(motion, dict):
                m = dict(motion)
                seg = self.set_reference(m.pop("q"), m.pop("root_pos"), m.pop("root_quat"), m.pop("fps"), **{**m, **kw})
            else:
                seg = self.set_motion(motion, **kw)
        except AHError as e:
            return dict(status=_STATUS.get(e.code.value, "fault"), error=e.info.model_dump(mode="json"), segment=None,
                        steps=0, time_s=self._sim_steps * STEP_DT, mpjpe_l_mm=float("nan"), pelvis_drift_m=float("nan"),
                        telemetry_path=None)
        s = self.run_until_ref_done(max_s=max_s, extra_hold_s=extra_hold_s)
        tel = self.telemetry_arrays()
        sel = (tel["segment_id"] == seg["segment_id"]) & ~tel["terminated"]
        drift = float("nan")
        if sel.any():
            i = np.nonzero(sel)[0][-1]
            drift = float(np.linalg.norm(tel["robot_root_pos"][i, :2] - tel["ref_root_pos"][i, :2]))
        ev = self.last_event
        if telemetry_path:
            self.save_telemetry(telemetry_path)
        return dict(status="ok" if s["status"] == "running" else s["status"],
                    error=None if ev is None else ev.to_error(), segment=seg, steps=self._sim_steps - start,
                    time_s=self._sim_steps * STEP_DT, mpjpe_l_mm=mpjpe_l(tel, seg=seg["segment_id"]),
                    pelvis_drift_m=drift, telemetry_path=telemetry_path)

    # ------------------------------------------------------------------ outputs
    def telemetry_arrays(self) -> dict:
        """All telemetry arrays recorded since the last :meth:`reset` (plus ``segments``).

        Example (GPU)::

            tel = tr.telemetry_arrays(); tel["robot_q"].shape        # (steps, 29)
        """
        d = self.telemetry.arrays()
        d["segments"] = [dict(s) for s in self._segments]
        return d

    def run_meta(self) -> dict:
        """Self-describing metadata for telemetry files (issue 056): config + its hash, seed, checkpoint + sha256, git
        SHAs (repo and SONIC submodule, with a dirty flag), motion sources of the recorded segments, joint names
        (MuJoCo order) and frame conventions, contact bodies, props, button pose, launch timing, and the DR draw
        (``dr``: :meth:`dr_draw`, ``None`` with DR off).

        Example (GPU)::

            m = tr.run_meta(); m["seed"], len(m["config_hash"]), len(m["joint_names"]), m["quat"]   # (0, 16, 29, 'wxyz')
        """
        from agentic_humanoids.schemas.g1 import G1_JOINT_NAMES

        cfg = asdict(self.cfg)
        return dict(config=cfg, config_hash=config_hash(cfg), seed=self._seed, checkpoint=self.cfg.checkpoint,
                    checkpoint_sha256=self.checkpoint_sha256, git=self._git,
                    motion_sources=[{"segment_id": g["segment_id"], "name": g["name"], "source": g.get("source")}
                                    for g in self._segments if not g.get("auto_hold")],
                    launch_log=os.path.relpath(self._launch_log, REPO),
                    launch_s=round(self.launch_seconds, 1), joint_order="mujoco", joint_names=list(G1_JOINT_NAMES),
                    quat="wxyz", frame="world_env_local", origin=self._origin.tolist(), control_hz=50,
                    num_envs=int(self.env.num_envs), recorded_env=0, contact_bodies=list(self._reader.contact_names),
                    contact_force_threshold_n=self.cfg.contact_force_threshold_n,
                    rubber_hand_offset={k: v.tolist() for k, v in RUBBER_HAND_OFFSET.items()},
                    prop_names=self._reader.prop_names, button=None if self._button is None else
                    {"face_xyz": self._button[0].tolist(), "yaw": self._button[1]}, dr=self.dr_draw(),
                    hand_model=self.cfg.hand_model, hand_patch=dict(getattr(self, "hand_patch", {}) or {}))

    def save_telemetry(self, path: str, meta: dict | None = None) -> str:
        """Write telemetry to a compressed ``.npz`` + ``.meta.json`` (see :mod:`agentic_humanoids.tracking.telemetry`).

        Works at any time, including after a guard trip or SONIC termination (telemetry lives in memory until
        :meth:`reset`), so an aborted run still produces a valid file.

        Returns:
            ``path`` (the sidecar is ``<path without .npz>.meta.json``).

        Example (GPU)::

            tr.save_telemetry("runs/tracking/run/telemetry.npz", meta={"exp": "demo"})   # 'runs/tracking/run/telemetry.npz'
        """
        m = self.run_meta()
        m.update(meta or {})
        return self.telemetry.save(path, meta=m)

    def close(self) -> None:
        """Release the env and restore the app-launcher lock mode (0666).

        Isaac Sim keeps its CUDA context until the process exits; to free the GPU fully run the
        tracker in a short-lived process (as the tests/demos do).

        Example (GPU)::

            tr.close()          # -> None; a later step() fails, the process can then exit and free the GPU
        """
        try:
            self.env.env.close()
        except Exception:  # noqa: BLE001
            pass
        fix_lock_mode()
