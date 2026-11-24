"""Scene mode of ``sonic_runner`` (issues 065/066/067.x/141/086/087): task scenes + scripted probes + telemetry + GT.

SONIC's unmodified eval runs the robot on the given motion PKL (``standing.pkl`` for the smoke tests, an imported
Kick/Sit clip for demos) while this module adds the scene props, writes each env's own layout before the first
policy step, drives the scripted kinematic probe / attachment grasp every control step, records telemetry and
writes ground truth. Run config (JSON, ``$AH_SIM_RUN_CFG``)::

    {"mode": "scene", "scene": "tabletop", "out_dir": "runs/sim/scenes_v1/tabletop",
     "envs": [{"seed": 0, "script": {"type": "grasp_lift", "object": "box_blue"}, "expect": "attach"}, ...],
     "gt_steps": [0, 99]}

Outputs per env ``<out_dir>/env<e>/``: ``telemetry.npz`` (t, root_pos, root_quat, q (29, MuJoCo order), prop_<name>_pos
/ _quat / _vel for dynamic props, probe_pos, grasp_active, attached (object index+1, 0 = none), terminated),
bodies_pos (robot bodies, ``body_names``), ``events.json`` (attach / detach with ``grasp_mode``), ``gt_step<k>.json`` + ``gt_final.json`` (``sim_gt/1``),
``plan.json`` (scene spec, script, expectations). Needs the running Isaac app (installed by ``sonic_runner``).

Example (what scripts/sim/run_m3a_smoke.sh launches):
    AH_SIM_RUN_CFG=runs/sim/scenes_v1/tabletop.json scripts/sim/run_sim_eval.sh ... standing.pkl ... 8
"""

from __future__ import annotations

import json
from pathlib import Path

STEP_DT = 0.02


def install_scene_mode(rc: dict) -> None:
    """Install scene + recorder patches (needs the running Isaac app).

    Example:
        >>> install_scene_mode(load_run_config('runs/sim/scenes_m3a/kick.json'))  # doctest: +SKIP
    """
    import numpy as np
    from gear_sonic.trl.callbacks import im_eval_callback as imc

    from agentic_humanoids.frames import Pose

    from .grasp import GraspConfig
    from .grasp_isaac import IsaacAttachDriver
    from .motion_prep import SONIC_MJ_JOINTS
    from .paths import resolve
    from .scene_builder import install_scene_patch
    from .scene_handle import PropSceneHandle
    from .scene_plan import plan_env, run_props, scripted_config

    scene_name = rc["scene"]
    plans = [plan_env(scene_name, e) for e in rc["envs"]]
    props = run_props(plans, scene_name)
    install_scene_patch(None, props)
    out_dir = resolve(rc["out_dir"])
    gt_steps = set(int(s) for s in rc.get("gt_steps", [0, 99]))
    dyn_props = [p.name for p in props if not p.static and p.name != "probe"]
    state: dict = {"buf": {}, "step": 0, "events": None, "gt": {}}
    orig_pre = imc.ImEvalCallback._pre_evaluate_policy
    orig_post = imc.ImEvalCallback._post_eval_env_step
    orig_save = imc.ImEvalCallback.save_metrics_eval

    def plan_of(e: int):
        return plans[e % len(plans)]

    def pre(self, *a, **k):
        out = orig_pre(self, *a, **k)
        mc = self.env.motion_command
        sc = self.env.env.scene
        h = PropSceneHandle(sc, [p.name for p in props], robot=mc.robot)
        n = h.n
        h.apply_layouts([plan_of(e).spec for e in range(n)])
        h.write_pose("probe", range(n), np.tile([0.0, 0.0, -20.0], (n, 1)), np.tile([1.0, 0, 0, 0], (n, 1)),
                     set_vel=False)
        if "pelvis_proxy" in h.props:
            starts = [plan_of(e).proxy_start if plan_of(e).proxy_start is not None else np.asarray(scripted_config().proxy_park)
                      for e in range(n)]
            h.write_pose("pelvis_proxy", range(n), np.stack(starts), np.tile([1.0, 0, 0, 0], (n, 1)))
        objs = [{oid: (plan_of(e).spec.get(oid).shape, plan_of(e).spec.get(oid).size)
                 for oid in plan_of(e).grasp_objects} if plan_of(e).script.grasp_window else {} for e in range(n)]
        masses = {o.object_id: o.mass_kg for o in plan_of(0).spec.objects}
        cfg = GraspConfig.from_yaml()
        cfg = cfg.model_copy(update={"palm_offset_m": (0.0, 0.0, 0.0)})   # the probe centre is the palm point
        drv = IsaacAttachDriver(h, objs, cfg, masses)
        jn = [str(j) for j in mc.robot.data.joint_names]
        floating = {e: plan_of(e).spec.objects[0].object_id for e in range(n)
                    if scene_name == "kick" and plan_of(e).spec.extras.get("floating")}
        spawn = {e: np.asarray(plan_of(e).spec.objects[0].pos) for e in floating}
        state.update(h=h, mc=mc, n=n, drv=drv, jperm=np.array([jn.index(j) for j in SONIC_MJ_JOINTS]),
                     events=[[] for _ in range(n)], floating=floating, spawn=spawn,
                     oid_index={oid: i + 1 for i, oid in enumerate(sorted(masses))})
        print(f"[scene_runner] {scene_name}: {n} envs, props {[p.name for p in props]}, floating {sorted(floating)}",
              flush=True)
        return out

    def rec(name, arr):
        state["buf"].setdefault(name, []).append(np.asarray(arr, np.float32))

    def post(self, actor_state):
        h, mc, n, k = state["h"], state["mc"], state["n"], state["step"]
        t_now = (k + 1) * STEP_DT
        d = mc.robot.data
        o = h.origins
        rec("q", mc.robot_joint_pos[:, state["jperm"]].detach().cpu().numpy())
        rec("root_pos", (d.root_pos_w - o).detach().cpu().numpy())
        rec("root_quat", d.root_quat_w.detach().cpu().numpy())
        rec("bodies_pos", (d.body_pos_w - o[:, None, :]).detach().cpu().numpy())
        cache: dict = {}
        for name in dyn_props + ["probe"]:
            cache[name] = h.poses(name)
            rec(f"prop_{name}_pos", cache[name][0])
            rec(f"prop_{name}_quat", cache[name][1])
            rec(f"prop_{name}_vel", cache[name][2])
        rec("attached", [state["oid_index"].get(a, 0) if a else 0 for a in state["drv"].attached()])
        if k in gt_steps:
            for e in range(n):
                state["gt"][(e, k)] = h.ground_truth(e, plan_of(e).spec, k, t_now).model_dump()
        res = orig_post(self, actor_state)
        state["buf"].setdefault("terminated", []).append(self.terminate_state.detach().cpu().numpy().astype(bool))
        # actions for the next physics steps: probe pose, grasp, floating balls
        ppos = np.stack([plan_of(e).script.pos(t_now) for e in range(n)])
        pvel = np.stack([plan_of(e).script.vel(t_now) for e in range(n)])
        active = np.array([plan_of(e).script.grasp_active(t_now) for e in range(n)])
        h.write_pose("probe", range(n), ppos, np.tile([1.0, 0, 0, 0], (n, 1)), set_vel=False)
        rec("grasp_active", active)
        evs = state["drv"].step(k, active, [Pose(p) for p in ppos], np.zeros((n, 3)), release_vels=pvel)
        for e, ev in enumerate(evs):
            state["events"][e].extend(x.to_dict() | {"t_s": t_now} for x in ev)
        if k == 0:
            # SONIC resets the env after _pre_evaluate_policy, which clears external-force buffers (anti-gravity of
            # floating objects); re-write the layouts (pose, zero velocity, gravity forces) once at the first step.
            h.apply_layouts([plan_of(e).spec for e in range(n)])
        for e, oid in list(state["floating"].items()):
            if k == 0:
                continue
            if np.linalg.norm(cache[oid][0][e] - state["spawn"][e]) > plan_of(e).spec.extras.get("release_disp_m", 0.005):
                h.set_gravity_disabled(oid, [e], 0)
                state["events"][e].append({"step": k, "t_s": t_now, "kind": "gravity_on", "object_id": oid})
                del state["floating"][e]
        state["step"] = k + 1
        return res

    def save(self, metrics_eval):
        orig_save(self, metrics_eval)
        h, n = state["h"], state["n"]
        arrs = {k: np.stack(v) for k, v in state["buf"].items()}
        T = arrs["q"].shape[0]
        cache: dict = {}
        for e in range(n):
            d = out_dir / f"env{e}"
            d.mkdir(parents=True, exist_ok=True)
            p = plan_of(e)
            payload = {k: v[:, e] for k, v in arrs.items()}
            payload.update(t=(np.arange(T, dtype=np.float32) + 1) * STEP_DT, joint_names=np.array(SONIC_MJ_JOINTS),
                           body_names=np.array([str(b) for b in state["mc"].robot.data.body_names]),
                           scene=scene_name, object_index_json=json.dumps(state["oid_index"]))
            np.savez_compressed(d / "telemetry.npz", **payload)
            (d / "events.json").write_text(json.dumps(state["events"][e], indent=1))
            for (ee, k), gt in state["gt"].items():
                if ee == e:
                    (d / f"gt_step{k:04d}.json").write_text(json.dumps(gt, indent=1))
            h.ground_truth(e, p.spec, T - 1, T * STEP_DT, cache).save_json(d / "gt_final.json")
            (d / "plan.json").write_text(json.dumps({
                "scene": scene_name, "env_rc": rc["envs"][e % len(rc["envs"])], "spec": p.spec.model_dump(),
                "script": {"kind": p.script.kind, "times": p.script.times.tolist(), "points": p.script.points.tolist(),
                           "grasp_window": p.script.grasp_window, "meta": p.script.meta},
                "proxy_start": None if p.proxy_start is None else p.proxy_start.tolist(), "meta": p.meta,
                "grasp_mode": "attach"}, indent=1, default=float))
        print(f"[scene_runner] saved {n} envs x {T} steps -> {out_dir}", flush=True)

    imc.ImEvalCallback._pre_evaluate_policy = pre
    imc.ImEvalCallback._post_eval_env_step = post
    imc.ImEvalCallback.save_metrics_eval = save


def load_run_config(path: str | Path) -> dict:
    """Read a scene-run JSON config.

    Example:
        >>> import tempfile, os
        >>> p = os.path.join(tempfile.mkdtemp(), "c.json"); open(p, "w").write('{"mode": "scene", "scene": "kick"}')
        34
        >>> load_run_config(p)["scene"]
        'kick'
    """
    return json.loads(Path(path).read_text())
