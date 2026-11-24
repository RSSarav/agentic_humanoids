"""Isaac RTX torso-camera capture during a SONIC stand (issue 018.1, RTX variant; sonic env + GPU).

``RtxCapture`` launches SONIC (via ``tracking.SonicTracker``) with the button wall, the torso camera and the perception
props (``isaac_scene.install_capture_patches``), keeps the robot standing under the SONIC policy, places the button
(and props) for every cell of ``grid.capture_plan`` and saves one ``PerceptionFrame`` per cell: RGB, z-depth, normals,
oracle instance indices, K, ``T_world_cam`` from waist FK (``camera.camera_pose_world``), the simulator robot state,
ground truth of every placed object and the simulator's own camera pose with the per-frame 068 guard result.

Cells with ``waist_yaw_deg`` (068 ``calib_yaw`` set) first switch SONIC to a constant standing reference with that
waist yaw (``set_reference``, no reset) and settle; cells with ``frame: view`` are placed in the camera-view frame
(``grid.view_base``); cells with ``marker: True`` put the C3p fiducial on the wall (``pelvis_pose.marker_landmark``).

Run it only through ``scripts/perception/capture_rtx_frames.py`` (inside ``run_job.sh`` with ``AH_ISOLATE=bwrap``).

Example (GPU)::

    cap = RtxCapture(load_perception_config(), ButtonSceneConfig.from_yaml(), "runs/perception/m3b/rtx")
    cap.run(capture_plan(cfg.capture))      # -> runs/perception/m3b/rtx/frames/f000.npz ... p000 ... c_visible ...
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from agentic_humanoids.frames import quat_from_yaw, quat_yaw
from agentic_humanoids.perception.camera import camera_pose_world
from agentic_humanoids.perception.capture.grid import (
    button_world_placement,
    lateral_for_image_u,
    occluder_face_center,
    view_base,
)
from agentic_humanoids.perception.capture.isaac_scene import (
    PARK_POS,
    install_capture_patches,
    perception_props,
    style_button_scene,
)
from agentic_humanoids.perception.capture.live import LiveTorsoCamera
from agentic_humanoids.perception.config import PerceptionConfig
from agentic_humanoids.perception.kinematics import WAIST_IDX
from agentic_humanoids.perception.pelvis_pose import marker_landmark
from agentic_humanoids.perception.types import GTObject, PerceptionFrame, RobotState


def log(msg: str) -> None:
    """Print a tagged progress line (goes to the run_job log).

    Example:
        >>> log("hello")
        [rtx_capture] hello
    """
    print(f"[rtx_capture] {msg}", flush=True)


class RtxCapture:
    """SONIC stand + button wall + perception props + torso RTX camera; saves frames.

    Args:
        cfg: perception config (camera, capture plan, labels, objects).
        button_cfg: ``sim.config.ButtonSceneConfig``.
        out_dir: output folder (``frames/`` is created inside).
        tracker_overrides: extra ``TrackerConfig`` overrides.

    Example (GPU, bwrap; numbers from the M3B run)::

        cap = RtxCapture(load_perception_config(), ButtonSceneConfig.from_yaml(), "runs/perception/m3b/rtx")
        # log: "[rtx_capture] SONIC + RTX scene launched in 42.4 s" (42-66 s measured)
    """

    def __init__(self, cfg: PerceptionConfig, button_cfg, out_dir: str, tracker_overrides: dict | None = None) -> None:
        self.cfg = cfg
        self.button_cfg = button_cfg
        self.waist_yaw_deg = 0.0
        self.out = Path(out_dir)
        (self.out / "frames").mkdir(parents=True, exist_ok=True)
        cc = cfg.capture
        self.props = perception_props(cfg)
        install_capture_patches(cfg.camera, button_cfg, (cc.key_light_intensity, cc.key_light_down_deg), self.props)
        if os.environ.get("AH_ISOLATE") == "bwrap":
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # bwrap namespace exposes exactly one GPU (ordinal 0)
        elif "CUDA_VISIBLE_DEVICES" not in os.environ:
            raise RuntimeError("no GPU pinned: run through scripts/remote/clifford/run_job.sh with AH_ISOLATE=bwrap")
        from agentic_humanoids.sim.scene_builder import ButtonSceneHandle
        from agentic_humanoids.sim.scene_handle import PropSceneHandle
        from agentic_humanoids.tracking.config import TrackerConfig
        from agentic_humanoids.tracking.sonic_tracker import SonicTracker

        ov = {"gpu": 0, "work_dir": "runs/perception/_tracker", "log_dir": "logs/perception"}
        ov.update(tracker_overrides or {})
        t0 = time.time()
        self.tr = SonicTracker(TrackerConfig.load(overrides=ov))
        log(f"SONIC + RTX scene launched in {time.time() - t0:.1f} s")
        self.live = LiveTorsoCamera(self.tr, cfg)
        self.scene = self.live.scene
        self.handle = ButtonSceneHandle(self.scene)
        self.prop_handle = PropSceneHandle(self.scene, [p.name for p in self.props]) if self.props else None
        style_button_scene(cc.cap_rgb, cc.wall_rgb)
        self.origin = self.live.origin

    def grab(self, frame_id: str, gt: list[GTObject], cell: dict) -> PerceptionFrame:
        """Read the camera buffers + robot state now and build a ``PerceptionFrame`` (see ``live.py``).

        Example (GPU)::

            cap.grab("f004", gt, {"step": 160}).extra["extrinsics_dev"]   # {'pos_mm': 0.006, 'rot_deg': 0.0, 'ok': True}
        """
        return self.live.grab(frame_id, gt, cell)

    # ------------------------------------------------------------------ waist yaw (068)
    def set_waist_yaw(self, deg: float) -> dict:
        """Switch SONIC (no reset) to a constant standing reference with a waist yaw and settle
        ``capture.calib.settle_steps``; the command is corrected by the measured shortfall (SONIC tracked 21.8 deg for a
        30 deg command) until the measured waist yaw is within ``calib.waist_yaw_tol_deg`` of ``deg`` (at most
        ``calib.waist_yaw_iters`` settles). Returns the tracker state (measured waist yaw = ``q[12]``).

        Example (GPU)::

            s = cap.set_waist_yaw(30.0); round(float(np.degrees(s["q"][12])), 1)      # within 1 deg of 30
        """
        from agentic_humanoids.tracking.reference import DEFAULT_STAND_Q, standing_reference

        k = self.cfg.capture.calib
        cmd = float(deg)
        for it in range(max(1, k.waist_yaw_iters)):
            q = DEFAULT_STAND_Q.copy()
            q[WAIST_IDX[0]] = np.radians(cmd)
            ref = standing_reference(4.0, q=q)
            self.tr.set_reference(ref.q, ref.root_pos, ref.root_quat, ref.fps, align=True, lead_in_s=1.0,
                                  ground_fix_m=0.0, name=f"waist_yaw_{cmd:.1f}", source="perception.capture waist yaw")
            s = self.tr.step(k.settle_steps)
            meas = float(np.degrees(s["q"][WAIST_IDX[0]]))
            log(f"waist yaw target {deg:g} deg, command {cmd:.2f} deg (iter {it}): measured {meas:.2f} deg, "
                f"terminated={s['terminated']}, pelvis_z={float(s['root_pos'][2]):.3f}")
            if abs(meas - deg) <= k.waist_yaw_tol_deg or s["terminated"]:
                break
            cmd = float(np.clip(cmd + (deg - meas), -k.max_waist_yaw_cmd_deg, k.max_waist_yaw_cmd_deg))
        self.waist_yaw_deg = float(deg)
        self.waist_yaw_cmd_deg = cmd
        return s

    # ------------------------------------------------------------------ placement
    def _place(self, robot: RobotState, cell: dict) -> tuple[np.ndarray, float, dict[str, np.ndarray]]:
        """Move the button and props for one cell; returns (button face, wall yaw, {prop: commanded face centre})."""
        cell = dict(cell)
        rb = robot.robot_base_w()
        heading = float(quat_yaw(rb.quat))
        T_wc = camera_pose_world(robot.pelvis_w, robot.q, self.cfg.camera)
        if cell.get("image_u") is not None:
            cell["lateral_m"] = lateral_for_image_u(T_wc, self.live.model.K, rb, cell["standoff_m"], cell["height_m"],
                                                    float(cell["image_u"]))
        base = view_base(T_wc, robot.pelvis_w) if cell.get("frame") == "view" else None
        pos, yaw = button_world_placement(robot.pelvis_w, cell, base)
        self.handle.set_button([0], pos[None, :], [yaw])
        faces: dict[str, np.ndarray] = {}
        if self.prop_handle is None:
            return pos, yaw, faces
        q = quat_from_yaw(heading)
        fwd = np.array([np.cos(heading), np.sin(heading), 0.0])
        marker_id = self.cfg.pelvis_estimator.marker.object_id
        if cell.get("marker") and marker_id in self.prop_handle.props:
            lm = marker_landmark(pos, yaw, self.cfg, float(self.button_cfg.button.protrusion_m))
            self.prop_handle.write_pose(marker_id, [0], [lm.prop_pose_w.pos], [lm.prop_pose_w.quat], set_vel=False)
            faces[marker_id] = lm.position_w
        for p in self.props:
            if p.name in faces:
                continue
            if p.name in (cell.get("props") or {}):
                xyz = cell["props"][p.name]
                face = rb.apply([xyz[0], xyz[1], 0.0]) + np.array([0.0, 0.0, xyz[2]])
            elif cell.get("occluder") == p.name:
                face = occluder_face_center(pos, T_wc.pos, heading, float(cell.get("occluder_gap_m", 0.25)),
                                            p.size[1] / 2)
            else:
                self.prop_handle.write_pose(p.name, [0], [PARK_POS], [[1.0, 0.0, 0.0, 0.0]], set_vel=False)
                continue
            faces[p.name] = face
            self.prop_handle.write_pose(p.name, [0], [face + fwd * p.size[0] / 2], [q], set_vel=False)
        return pos, yaw, faces

    def _ground_truth(self, yaw: float, faces: dict[str, np.ndarray]) -> list[GTObject]:
        """GT of the button (read back from the sim) and of every placed prop (read back, face centre)."""
        meta = self.cfg.objects["button_1"]
        bw = self.handle.button_world_pose()[0].detach().cpu().numpy().astype(np.float64)
        normal = [-float(np.cos(yaw)), -float(np.sin(yaw)), 0.0]
        gt = [GTObject(object_id="button_1", class_name=meta.class_name, color_name=meta.color_name,
                       position_w=(bw[:3] - self.origin).tolist(), normal_w=normal, extents=meta.extents)]
        for name in faces:
            m = self.cfg.objects[name]
            pos, quat, _ = self.prop_handle.poses(name)
            h = float(quat_yaw(quat[0]))
            fwd = np.array([np.cos(h), np.sin(h), 0.0])
            gt.append(GTObject(object_id=name, class_name=m.class_name, color_name=m.color_name,
                               position_w=(pos[0] - fwd * m.extents[0] / 2).tolist(), normal_w=(-fwd).tolist(),
                               extents=m.extents))
        return gt

    def run(self, plan: list[dict], seed: int = 0) -> dict:
        """Stand, place button/props for each cell of ``plan`` (``grid.capture_plan``), capture, save.

        Returns the capture summary (also written to ``capture_summary.json``).

        Example (GPU; numbers from the M3B run)::

            s = cap.run(capture_plan(cfg.capture))
            s["frames"], s["extrinsics_ok"], round(s["step_ms_mean"])      # 5 cases: (5, True, 102)
        """
        cc = self.cfg.capture
        self.tr.reset(seed=seed)
        s = self.tr.step(cc.settle_steps)
        log(f"stand settled: terminated={s['terminated']} pelvis_z={float(s['root_pos'][2]):.3f}")
        times, devs, flagged, n_ok, step = [], [], [], 0, cc.settle_steps
        for i, cell in enumerate(plan):
            wy = float(cell.get("waist_yaw_deg") or 0.0)
            if wy != self.waist_yaw_deg:
                self.set_waist_yaw(wy)
                step += self.cfg.capture.calib.settle_steps  # (approximate when the command loop iterates)
            pos, yaw, faces = self._place(self.live.robot(), cell)
            t0 = time.perf_counter()
            s = self.tr.step(cc.steps_per_capture)
            step_ms = 1000.0 * (time.perf_counter() - t0) / max(1, cc.steps_per_capture)
            step += cc.steps_per_capture
            if s["terminated"]:
                log(f"robot fell at cell {i}; resetting")
                self.tr.reset(seed=seed + i + 1)
                self.tr.step(cc.settle_steps)
                self.waist_yaw_deg = 0.0
                continue
            fid = cell.get("id", f"f{i:03d}")
            frame = self.grab(fid, self._ground_truth(yaw, faces),
                              {**cell, "step": step, "button_set_w": pos.tolist(), "wall_yaw": yaw})
            frame.extra["step_ms"] = step_ms
            frame.extra["waist_yaw_measured_deg"] = round(float(np.degrees(frame.robot.q[WAIST_IDX[0]])), 4)
            frame.extra["waist_yaw_command_deg"] = round(getattr(self, "waist_yaw_cmd_deg", 0.0), 3)
            frame.save(self.out / "frames" / f"{fid}.npz")
            dev = frame.extra.get("extrinsics_dev")
            if dev:
                devs.append(dev)
                if not dev["ok"]:
                    flagged.append(fid)
                    log(f"WARNING {fid}: FK camera deviates from the rendered Isaac camera {dev} (068 guard)")
            idx = frame.label_index("button_1")
            npx = int((frame.obs.instance_ids == idx).sum()) if idx else 0
            times.append(step_ms)
            n_ok += 1
            log(f"{fid} set={cell.get('set')} button_px={npx} step_ms={step_ms:.1f} rgb_mean={frame.obs.rgb.mean():.1f} "
                f"ext={dev}")
        worst = {"pos_mm": max((d["pos_mm"] for d in devs), default=None),
                 "rot_deg": max((d["rot_deg"] for d in devs), default=None)}
        ok = bool(devs) and all(d["ok"] for d in devs)
        summary = {"frames": n_ok, "plan": len(plan), "step_ms_mean": float(np.mean(times)) if times else None,
                   "fk_vs_isaac_camera_max": worst, "extrinsics_ok": ok,
                   "extrinsics_flagged": flagged,
                   "camera": self.cfg.camera.model_dump()}
        (self.out / "capture_summary.json").write_text(json.dumps(summary, indent=1))
        return summary

    def close(self) -> None:
        """Release the SONIC env (the CUDA context lives until the process exits).

        Example (GPU)::

            cap.close()
        """
        self.tr.close()
