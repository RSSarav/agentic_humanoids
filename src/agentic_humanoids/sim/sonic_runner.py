#!/usr/bin/env python3
"""Run SONIC's UNMODIFIED eval entry (gear_sonic/eval_agent_trl.py) with our scene + telemetry recorder.

Pattern copied from internal/Investigations/Incompatibilty_test/scripts/sonic_eval_patched.py (outside-
the-submodule monkeypatching, installed right after ``AppLauncher`` starts the app). It adds:

  1. the button wall scene (``scene_builder.install_scene_patch``),
  2. per-env button placement before the first policy step (clips mode: each clip's own target;
     probe mode: grid points) incl. an automatic *frame-alignment* check against SONIC's motion lib,
  3. a per-step recorder writing ``<out_dir>/<motion_key>/telemetry.npz`` with keys
     t, q_ref, q, root_pos, root_quat, bodies_pos, button_travel (+ extras listed in README; with the cap contact
     sensor also cap_hand_force_n, cap_total_force_n, cap_non_hand_force_n, cap_non_hand_push_n, cap_link_force_n).
  4. (probe mode) a scripted kinematic probe cube that pushes the button, for scene verification.

Configuration comes from a JSON file whose path is in ``$AH_SIM_RUN_CFG``:
  {"mode": "clips"|"probe"|"scene", "out_dir": "...", "targets": "<targets.json>", "scene": {...}, "probe": {...},
   "tier": "main"|"stress" (optional: button tier from configs/sim/button_tiers.yaml), "button": {overrides}}
Relative paths are relative to the repo root. Mode ``scene`` (task scenes, scripted probes, attachment grasp) is
implemented in ``scene_runner.py``. Probe mode accepts per-env ``stiffness_per_env`` / ``damping_per_env`` /
``press_depth_per_env`` lists (penetration x stiffness sweep). Clips/probe modes also write the button's ground
truth (``gt_step0000.json``, schema ``sim_gt/1``) next to each telemetry file.

Launch via ``scripts/sim/run_sim_eval.sh`` (pins GPU/env vars), never directly.

Example (what the wrapper runs, sonic env; GPU pinned by scripts/remote/clifford/run_job.sh):
    AH_SIM_RUN_CFG=run.json .envs/sonic/bin/python -m agentic_humanoids.sim.sonic_runner \\
        +checkpoint=sonic_release/last.pt +headless=True ++eval_callbacks=im_eval ...
"""

from __future__ import annotations

import json
import os
import runpy
import sys

from agentic_humanoids.sim.paths import resolve, sonic_dir

SONIC = str(sonic_dir())
STEP_DT = 0.02  # 50 Hz control (decimation 4 x 5 ms)


def log(msg: str) -> None:
    """Print a flushed, prefixed log line.

    Example:
        >>> log("placed 4 buttons")
        [sim_runner] placed 4 buttons
    """
    print(f"[sim_runner] {msg}", flush=True)


def probe_front_depth(k: int, p: dict, press_depth: float | None = None) -> float:
    """Scripted probe front-face position along the press axis relative to the rest face (m).

    Positive = pressing into the cap. Schedule (control steps): idle ``settle`` steps parked at
    ``-park`` m, approach at ``approach_speed``, hold ``hold`` steps at ``press_depth``, retract at
    ``retract_speed``, park again.

    Example:
        >>> p = dict(settle=500, park=0.25, approach_speed=0.15, press_depth=0.009, hold=25, retract_speed=0.5)
        >>> [round(probe_front_depth(k, p), 3) for k in (0, 499, 600, 700)]
        [-0.25, -0.25, 0.009, -0.25]
    """
    dt = STEP_DT
    if k < p["settle"]:
        return -p["park"]
    t = (k - p["settle"]) * dt
    t_app = (p["park"] + p["press_depth"]) / p["approach_speed"]
    if t < t_app:
        return -p["park"] + p["approach_speed"] * t
    t2 = t - t_app
    if t2 < p["hold"] * dt:
        return p["press_depth"]
    t3 = t2 - p["hold"] * dt
    return max(-p["park"], p["press_depth"] - p["retract_speed"] * t3)


def install_isaac_patches(rc: dict) -> None:
    """Install scene + recorder patches for modes ``clips`` / ``probe`` (needs the running Isaac app).

    Example:
        >>> install_isaac_patches({"mode": "probe", "tier": "stress", "out_dir": "runs/sim/x", "probe": {}})  # doctest: +SKIP
    """
    import numpy as np
    import torch
    from gear_sonic.trl.callbacks import im_eval_callback as imc

    from agentic_humanoids.frames import Pose
    from agentic_humanoids.sim.button_tiers import tier_config
    from agentic_humanoids.sim.config import ButtonSceneConfig
    from agentic_humanoids.sim.ground_truth import button_scene_spec, compute_ground_truth
    from agentic_humanoids.sim.motion_prep import SONIC_MJ_JOINTS
    from agentic_humanoids.sim.scene_builder import ButtonSceneHandle, PropSpec, install_scene_patch

    if rc.get("tier"):
        cfg = tier_config(rc["tier"], **rc.get("button", {}))
    else:
        cfg = ButtonSceneConfig(**rc.get("scene", {}))
    mode = rc["mode"]
    props = [PropSpec(**p) for p in rc.get("props", [])]
    probe_cfg = rc.get("probe", {})
    if mode == "probe":
        props.append(PropSpec("probe", "box", (0.10, 0.10, 0.10), (0.0, 0.0, -40.0), static=True,
                              color=(0.1, 0.3, 0.9)))
    install_scene_patch(cfg, props)
    out_dir = resolve(rc["out_dir"])
    state: dict = {"buf": {}, "meta": {}, "step": 0}
    targets = json.load(open(resolve(rc["targets"]))) if rc.get("targets") else {}

    orig_pre = imc.ImEvalCallback._pre_evaluate_policy
    orig_post = imc.ImEvalCallback._post_eval_env_step
    orig_save = imc.ImEvalCallback.save_metrics_eval

    def pre(self, *a, **k):
        out = orig_pre(self, *a, **k)
        mc = self.env.motion_command
        scene = self.env.env.scene
        h = ButtonSceneHandle(scene)
        ml = mc.motion_lib
        keys = [str(x) for x in getattr(ml, "_motion_data_keys", getattr(ml, "curr_motion_keys", []))]
        mids = mc.motion_ids.detach().cpu().numpy()
        n = len(mids)
        env_keys = [keys[int(m)] for m in mids]
        faces, yaws, info = np.zeros((n, 3)), np.zeros(n), {}
        if mode == "clips":
            for e, key in enumerate(env_keys):
                t = targets[key]
                faces[e], yaws[e] = t["button_face_center"], t["wall_yaw"]
            # frame-alignment check: motion-lib reference wrist vs the FK wrist used for placement
            dev = mc.device
            body_names = list(mc.cmd_body_names)
            for e, key in enumerate(env_keys):
                t = targets[key]
                bi = body_names.index(f"{t['side']}_wrist_yaw_link")
                f_lo, f_hi = int(np.floor(t["contact_frame_dc"] * 2.5)), int(np.ceil(t["contact_frame_dc"] * 2.5))
                pos = []
                for f in {f_lo, f_hi}:
                    pos.append(ml.get_body_pos_w(torch.tensor([mids[e]], device=dev),
                                                 torch.tensor([f], device=dev))[0, bi].cpu().numpy())
                lib_wrist = np.mean(pos, axis=0)
                delta = lib_wrist - np.asarray(t["wrist_pos"])
                info[key] = {"wrist_lib_minus_fk_m": delta.tolist(), "norm_m": float(np.linalg.norm(delta))}
                faces[e] += delta  # keep the button on the hand's actual contact point in the lib frame
        else:  # probe grid
            pts = probe_cfg["points"]
            for e in range(n):
                faces[e] = pts[e % len(pts)]
        if rc.get("park_button"):  # control run: button parked far below the floor, same code path
            parked = faces.copy()
            parked[:, 2] = -40.0
            h.set_button(list(range(n)), parked, yaws)
        else:
            h.set_button(list(range(n)), faces, yaws)
        state.update(handle=h, mc=mc, env_keys=env_keys, faces=faces, yaws=yaws, align=info,
                     body_names=[str(b) for b in mc.robot.data.body_names],
                     joint_names=[str(j) for j in mc.robot.data.joint_names], origins=scene.env_origins.clone())
        jn = state["joint_names"]
        state["jperm"] = np.array([jn.index(j) for j in SONIC_MJ_JOINTS])
        state["cmd_body_names"] = [str(b) for b in mc.cmd_body_names]
        log(f"placed {n} buttons; alignment: " + json.dumps({k: round(v['norm_m'] * 1000, 2) for k, v in info.items()}))
        if mode == "probe":
            scene["prop_probe"].write_root_velocity_to_sim(torch.zeros(n, 6, device=mc.device))
            ks, cs = probe_cfg.get("stiffness_per_env"), probe_cfg.get("damping_per_env")
            if ks is not None:
                h.set_spring(list(range(n)), [ks[e % len(ks)] for e in range(n)], [cs[e % len(cs)] for e in range(n)])
            pdl = probe_cfg.get("press_depth_per_env")
            state["press_depth"] = [pdl[e % len(pdl)] for e in range(n)] if pdl else [probe_cfg["press_depth"]] * n
            log(f"probe springs k={h.stiffness.tolist()} c={h.damping.tolist()} depth={state['press_depth']}")
        return out

    def rec(name, val):
        state["buf"].setdefault(name, []).append(val.detach().cpu().numpy().astype(np.float32))

    def post(self, actor_state):
        mc, h, o = state["mc"], state["handle"], state["origins"]
        data = mc.robot.data
        rec("q_ref", mc.joint_pos[:, state["jperm"]])
        rec("q", mc.robot_joint_pos[:, state["jperm"]])
        rec("root_pos", data.root_pos_w - o)
        rec("root_quat", data.root_quat_w)
        rec("bodies_pos", data.body_pos_w - o[:, None, :])
        rec("bodies_quat", data.body_quat_w)
        rec("ref_bodies_pos", mc.body_pos_w - o[:, None, :])
        rec("ref_bodies_quat", mc.body_quat_w)
        rec("button_travel", h.button_depression())
        rec("button_force", h.button_contact_force())          # estimate k*x + c*v
        rec("button_force_physx", h.button_joint_force_physx())  # PhysX slide-joint force
        if h.has_contact_sensor:  # cap contact sensor: hand / total / non-hand force, per Dex3 link (sim.cap_contact)
            for name, v in h.cap_contact_arrays(range(len(state["env_keys"]))).items():
                state["buf"].setdefault(name, []).append(v.astype(np.float32))
        state["buf"].setdefault("frame", []).append(
            (mc.motion_start_time_steps + mc.time_steps).detach().cpu().numpy())
        for p in props:
            if p.name != "probe":
                rec(f"prop_{p.name}_pos", self.env.env.scene[f"prop_{p.name}"].data.root_pos_w - o)
        res = orig_post(self, actor_state)
        state["buf"].setdefault("terminated", []).append(self.terminate_state.detach().cpu().numpy().astype(bool))
        k = state["step"]
        if mode == "probe":
            pc = probe_cfg
            f = np.array([probe_front_depth(k, pc, d) for d in state["press_depth"]])
            half = 0.05
            faces, yaws = state["faces"], state["yaws"]
            nrm = np.stack([np.cos(yaws), np.sin(yaws), np.zeros_like(yaws)], 1)
            ctr = faces + nrm * (f - half)[:, None]
            dev = mc.device
            pose = torch.cat([torch.as_tensor(ctr, dtype=torch.float32, device=dev) + o,
                              torch.as_tensor(np.stack([[np.cos(y / 2), 0, 0, np.sin(y / 2)] for y in yaws]),
                                              dtype=torch.float32, device=dev)], dim=-1)
            self.env.env.scene["prop_probe"].write_root_pose_to_sim(pose)
            state["buf"].setdefault("probe_front", []).append(f.astype(np.float32))
        state["step"] = k + 1
        return res

    def save(self, metrics_eval):
        orig_save(self, metrics_eval)
        arrs = {k: np.stack(v) for k, v in state["buf"].items()}
        T = arrs["frame"].shape[0]
        n = arrs["frame"].shape[1]
        for e in range(n):
            key = state["env_keys"][e]
            fr, term = arrs["frame"][:, e], arrs["terminated"][:, e]
            valid = ~term
            wraps = np.nonzero(np.diff(fr) < 0)[0]
            if len(wraps):
                valid[wraps[0] + 1:] = False
            d = out_dir / (key if len(set(state["env_keys"])) == n else f"{key}_env{e}")
            d.mkdir(parents=True, exist_ok=True)
            payload = {k: v[:, e] for k, v in arrs.items() if k not in ("terminated",)}
            payload.update(
                t=np.arange(T, dtype=np.float32) * STEP_DT, valid=valid, terminated=term,
                button_pos=state["faces"][e].astype(np.float32), button_yaw=np.float32(state["yaws"][e]),
                joint_names=np.array(SONIC_MJ_JOINTS), body_names=np.array(state["body_names"]),
                cmd_body_names=np.array(state["cmd_body_names"]), motion_key=key,
                alignment_json=json.dumps(state["align"].get(key, {})), mode=mode,
                scene_json=cfg.model_dump_json(), button_stiffness=np.float32(state["handle"].stiffness[e].item()),
                button_damping=np.float32(state["handle"].damping[e].item()))
            np.savez_compressed(d / "telemetry.npz", **payload)
            spec, normals = button_scene_spec(state["faces"][e], float(state["yaws"][e]), cfg.button.radius_m,
                                              cfg.button.protrusion_m)
            pelvis = Pose(arrs["root_pos"][0, e], arrs["root_quat"][0, e])
            compute_ground_truth(spec, {}, pelvis, env_id=e, stamp_s=STEP_DT, sim_step=0, normals_w=normals,
                                 extras={"tier": cfg.tier}).save_json(d / "gt_step0000.json")
        log(f"saved telemetry for {n} envs, {T} steps -> {out_dir}")

    imc.ImEvalCallback._pre_evaluate_policy = pre
    imc.ImEvalCallback._post_eval_env_step = post
    imc.ImEvalCallback.save_metrics_eval = save


def main() -> None:
    """Entry point (``python -m agentic_humanoids.sim.sonic_runner <hydra overrides>``; config in ``$AH_SIM_RUN_CFG``).

    Example:
        >>> main()  # inside scripts/sim/run_sim_eval.sh, with $AH_SIM_RUN_CFG set  # doctest: +SKIP
    """
    rc = json.load(open(resolve(os.environ["AH_SIM_RUN_CFG"])))
    for key in ("out_dir", "targets"):  # make relative paths repo-relative before chdir
        if rc.get(key):
            rc[key] = str(resolve(rc[key]))
    os.chdir(SONIC)
    sys.path.insert(0, SONIC)
    import isaaclab  # noqa: F401
    from isaaclab.app import AppLauncher

    orig = AppLauncher.__init__

    def patched(self, *a, **k):
        orig(self, *a, **k)
        if rc["mode"] == "scene":
            from agentic_humanoids.sim.scene_runner import install_scene_mode

            install_scene_mode(rc)
        else:
            install_isaac_patches(rc)

    AppLauncher.__init__ = patched
    log(f"mode={rc['mode']} out={rc['out_dir']}")
    script = os.path.join(SONIC, "gear_sonic/eval_agent_trl.py")
    sys.argv = [script] + sys.argv[1:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
