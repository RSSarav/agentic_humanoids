"""Isaac RTX torso-camera capture of seeded tabletop layouts during a SONIC stand (issue 071; sonic env + GPU, bwrap).

``TabletopCapture`` launches SONIC with the sim module's tabletop props (``sim.scenes.build_scene("tabletop")`` ->
``SceneSpec.prop_specs()``: table top + legs, mug, box, ball) and the torso camera (``isaac_scene.install_capture_patches``
with no button wall), spawns the robot at ``tabletop.spawn_xy_yaw`` (behind the sim's pick spawn so the table is in view),
and for every seed writes the layout (``sim.scene_handle.PropSceneHandle.apply_layouts``), lets the dynamic objects settle,
reads the simulator ground truth (``PropSceneHandle.ground_truth`` -> ``frame.extra["sim_gt"]``, schema ``sim_gt/1``) and
saves one ``PerceptionFrame`` (``tNNN``). Segmentation labels come from the prop prim paths (``tabletop_seg_labels``).

Run it only through ``scripts/perception/capture_tabletop_frames.py`` (inside ``run_job.sh`` with ``AH_ISOLATE=bwrap``).

Example (GPU)::

    cap = TabletopCapture(load_perception_config(), "runs/perception/tabletop/rtx")
    cap.run(range(20))        # -> runs/perception/tabletop/rtx/frames/t000.npz ... t019.npz + capture_summary.json
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from agentic_humanoids.perception.capture.isaac_scene import install_capture_patches
from agentic_humanoids.perception.capture.live import LiveTorsoCamera
from agentic_humanoids.perception.config import PerceptionConfig
from agentic_humanoids.perception.localize_tabletop import gt_objects_from_sim_gt


def log(msg: str) -> None:
    """Print a tagged progress line (goes to the run_job log).

    Example:
        >>> log("hi")
        [tabletop_capture] hi
    """
    print(f"[tabletop_capture] {msg}", flush=True)


def tabletop_seg_labels(spec, robot_rules: dict[str, str] | None = None) -> dict[str, str]:
    """Segmentation rules ``{"/Prop_<prop>/": object_id}`` for every prop of a scene spec (longest names first so no
    prop name shadows another), then the robot / ground rules.

    Example:
        >>> from agentic_humanoids.sim.scenes import build_scene
        >>> r = tabletop_seg_labels(build_scene("tabletop", 0))
        >>> r["/Prop_table__leg0/"], r["/Prop_mug_red/"], list(r)[-2:]
        ('table', 'mug_red', ['/Robot/', '/World/ground'])
    """
    owner = spec.prop_owner()
    rules = {f"/Prop_{n}/": owner[n] for n in sorted(owner, key=len, reverse=True)}
    rules.update(robot_rules or {"/Robot/": "robot", "/World/ground": "ground"})
    return rules


class TabletopCapture:
    """SONIC stand + tabletop props + torso RTX camera; one frame per seeded layout.

    Args:
        cfg: perception config (camera, ``tabletop``, key light).
        out_dir: output folder (``frames/`` is created inside).
        tracker_overrides: extra ``TrackerConfig`` overrides.

    Example (GPU, bwrap)::

        cap = TabletopCapture(load_perception_config(), "runs/perception/tabletop/rtx")
        # log: "[tabletop_capture] SONIC + RTX tabletop scene launched in 45.0 s"
    """

    def __init__(self, cfg: PerceptionConfig, out_dir: str, tracker_overrides: dict | None = None) -> None:
        from agentic_humanoids.sim.scenes import build_scene

        tc = cfg.tabletop
        self.spec0 = build_scene(tc.scene, seed=tc.seed0)
        self.cfg = cfg.model_copy(deep=True)
        self.cfg.capture.seg_labels = tabletop_seg_labels(self.spec0)
        self.out = Path(out_dir)
        (self.out / "frames").mkdir(parents=True, exist_ok=True)
        cc = cfg.capture
        self.props = self.spec0.prop_specs()
        install_capture_patches(cfg.camera, None, (cc.key_light_intensity, cc.key_light_down_deg), self.props)
        if os.environ.get("AH_ISOLATE") == "bwrap":
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # bwrap namespace exposes exactly one GPU (ordinal 0)
        elif "CUDA_VISIBLE_DEVICES" not in os.environ:
            raise RuntimeError("no GPU pinned: run through scripts/remote/clifford/run_job.sh with AH_ISOLATE=bwrap")
        from agentic_humanoids.sim.scene_handle import PropSceneHandle
        from agentic_humanoids.tracking.config import TrackerConfig
        from agentic_humanoids.tracking.sonic_tracker import SonicTracker

        ov = {"gpu": 0, "work_dir": "runs/perception/_tracker", "log_dir": "logs/perception"}
        ov.update(tracker_overrides or {})
        t0 = time.time()
        self.tr = SonicTracker(TrackerConfig.load(overrides=ov))
        log(f"SONIC + RTX tabletop scene launched in {time.time() - t0:.1f} s")
        self.live = LiveTorsoCamera(self.tr, self.cfg)
        self.handle = PropSceneHandle(self.live.scene, [p.name for p in self.props], robot=self.tr.robot)

    def run(self, seeds, reset_seed: int = 0) -> dict:
        """Stand at ``tabletop.spawn_xy_yaw``; per seed: write the layout, settle, capture, save ``t<seed>.npz``.

        Returns the capture summary (also ``capture_summary.json``).

        Example (GPU)::

            s = cap.run(range(2)); s["frames"], s["extrinsics_ok"]       # (2, True)
        """
        from agentic_humanoids.sim.scenes import build_scene

        tc, cc = self.cfg.tabletop, self.cfg.capture
        self.tr.reset(seed=reset_seed, spawn_xy_yaw=tuple(tc.spawn_xy_yaw), settle_s=0.0)
        s = self.tr.step(tc.settle_steps)
        log(f"stand settled at {np.round(s['root_pos'], 3).tolist()}: terminated={s['terminated']}")
        step, frames, devs, flagged, fell = tc.settle_steps, [], [], [], 0
        for seed in seeds:
            spec = build_scene(tc.scene, seed=int(seed))
            self.handle.apply_layouts([spec])
            t0 = time.perf_counter()
            s = self.tr.step(tc.steps_per_capture)
            step_ms = 1000.0 * (time.perf_counter() - t0) / max(1, tc.steps_per_capture)
            step += tc.steps_per_capture
            if s["terminated"]:
                fell += 1
                log(f"robot fell at seed {seed}; resetting")
                self.tr.reset(seed=reset_seed + fell, spawn_xy_yaw=tuple(tc.spawn_xy_yaw), settle_s=0.0)
                self.tr.step(tc.settle_steps)
                continue
            gt = self.handle.ground_truth(0, spec, step=step, stamp_s=step * 0.02)
            sim_gt = gt.model_dump(mode="json")
            fid = f"t{int(seed):03d}"
            frame = self.live.grab(fid, gt_objects_from_sim_gt(sim_gt, self.cfg),
                                   {"set": "tabletop", "seed": int(seed), "step": step})
            frame.extra.update(sim_gt=sim_gt, step_ms=step_ms)
            frame.save(self.out / "frames" / f"{fid}.npz")
            dev = frame.extra.get("extrinsics_dev")
            if dev:
                devs.append(dev)
                if not dev["ok"]:
                    flagged.append(fid)
                    log(f"WARNING {fid}: FK camera deviates from the rendered Isaac camera {dev} (068 guard)")
            px = {oid: int((frame.obs.instance_ids == idx).sum()) for idx, oid in frame.labels.items()
                  if oid not in ("robot", "ground")}
            frames.append(fid)
            log(f"{fid} px={px} step_ms={step_ms:.1f} ext={dev}")
        summary = {"frames": len(frames), "seeds": [int(x) for x in seeds], "fell": fell,
                   "fk_vs_isaac_camera_max": {"pos_mm": max((d["pos_mm"] for d in devs), default=None),
                                              "rot_deg": max((d["rot_deg"] for d in devs), default=None)},
                   "extrinsics_ok": bool(devs) and all(d["ok"] for d in devs), "extrinsics_flagged": flagged,
                   "spawn_xy_yaw": list(tc.spawn_xy_yaw), "seg_labels": self.cfg.capture.seg_labels}
        (self.out / "capture_summary.json").write_text(json.dumps(summary, indent=1))
        return summary

    def close(self) -> None:
        """Release the SONIC env.

        Example (GPU)::

            cap.close()
        """
        self.tr.close()
