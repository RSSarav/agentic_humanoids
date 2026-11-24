#!/usr/bin/env python3
"""Contact-rule sim probe (Isaac Lab, headless, ONE GPU): who really pushes the button cap?

A fixed-base SONIC G1 (the same ``main.urdf`` asset and importer settings SONIC uses: merged Dex3 hand, convex hulls;
gravity off, stiff joint drives holding q = 0, i.e. both forearms horizontal with the fingers pointing forward) stands
in four envs, each with the button cap of the main tier (radius 40 mm, travel 10 mm, k 300 N/m) on a SMALL wall plate
(so only the intended body can touch it) and the cap contact sensor of ``sim.cap_contact``:

  env 0 ``hand``      plate in front of the right index finger; the plate moves onto the finger (closed loop on travel)
  env 1 ``forearm``   plate beside the right forearm (press axis -y); the forearm pushes the cap
  env 2 ``box_near_hand``  a kinematic 2 cm box sits between the right fingertips (15 mm gap) and the cap; the plate
                      moves onto the box: the box pushes the cap while the hand's press-tip marker is ~4 cm away
  env 3 ``untouched`` plate 30 mm in front of the fingers, nothing moves

Every control step (50 Hz, 4 x 5 ms physics) feeds ``sim.ButtonDetector`` (contact rule; env 0 through the LIVE path,
i.e. ``SimState.contact=None`` -> the detector reads the handle's sensor itself) with the same inputs the orchestrator
uses (30 body origins + the PRESS_TIP_LOCAL markers), and records the cap forces. The expected activating link of
env 0 is computed independently with the offline verifier (deepest hull in the cap footprint at max travel).

Run (writes ``<out>/results.json`` + ``<out>/env<e>_<name>.npz``):
  scripts/remote/clifford/run_job.sh <gpu> logs/sim_contact_probe.log \\
      .envs/sonic/bin/python scripts/sim/contact_probe_sim.py --out runs/sim/contact_probe
Example last line:
  CONTACT_PROBE hand=pressed(right_hand_index_1_link, 2.6 N) forearm=not_pressed box_near_hand=not_pressed(legacy:pressed) untouched=not_pressed
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO / "src"))
SONIC = REPO / "submodules/GR00T-WholeBodyControl"
SCENARIOS = ("hand", "forearm", "box_near_hand", "untouched")


def main() -> int:
    """Run the four scenarios and write the results (see module docstring).

    Example:
        >>> # main() -> 0; prints "CONTACT_PROBE hand=pressed(...) ..."
    """
    from isaaclab.app import AppLauncher

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="runs/sim/contact_probe")
    ap.add_argument("--steps", type=int, default=150, help="control steps per episode (50 Hz)")
    AppLauncher.add_app_launcher_args(ap)
    a = ap.parse_args()
    a.headless = True
    launcher = AppLauncher(a)  # noqa: F841 - keeps the headless app alive (closed by os._exit at the end)

    import numpy as np
    import torch

    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg

    sys.path.insert(0, str(SONIC))
    from gear_sonic.envs.manager_env.robots import g1

    from agentic_humanoids.orchestrator.isaac_runtime import PRESS_TIP_LOCAL
    from agentic_humanoids.sim.cap_contact import contact_arrays
    from agentic_humanoids.sim.config import ButtonSceneConfig
    from agentic_humanoids.sim.contact_offline import PressTrace, hand_link_depths
    from agentic_humanoids.sim.detector import ButtonDetector, SimState
    from agentic_humanoids.sim.placement import quat_wxyz_to_matrix, yaw_quat_wxyz
    from agentic_humanoids.sim.scene_builder import ButtonSceneHandle, PropSpec, add_scene_entities

    out = (REPO / a.out) if not Path(a.out).is_absolute() else Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = ButtonSceneConfig.from_yaml()
    bcfg = ButtonSceneConfig(**{**base.model_dump(), "wall": {"thickness_m": 0.04, "width_m": 0.12, "below_m": 0.07,
                                                              "above_m": 0.07, "yaw_rad": 0.0},
                                "contact": {**base.contact.model_dump(), "enabled": True}})  # fmt: skip
    det_cfg = bcfg.detector.model_copy(update={"require_contact": True})
    n_env = len(SCENARIOS)

    rob = g1.G1_CYLINDER_MODEL_12_DEX_CFG
    robot_cfg = rob.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=rob.spawn.replace(asset_path=str(SONIC / "gear_sonic/data/assets/robot_description/urdf/g1/main.urdf"),
                                fix_base=True, rigid_props=rob.spawn.rigid_props.replace(disable_gravity=True)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.82), joint_pos={".*": 0.0}, joint_vel={".*": 0.0}),
        actuators={"all": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=4000.0, damping=80.0,
                                              effort_limit_sim=1000.0, velocity_limit_sim=50.0)},
    )  # fmt: skip
    scfg = InteractiveSceneCfg(num_envs=n_env, env_spacing=4.0)
    scfg.robot = robot_cfg
    add_scene_entities(scfg, bcfg, [PropSpec("probe", "box", (0.02, 0.06, 0.06), (0.0, 0.0, -20.0), static=True)])
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.005, render_interval=4, device="cuda:0"))
    scene = InteractiveScene(scfg)
    sim.reset()
    dt = sim.get_physics_dt()
    robot, box = scene["robot"], scene["prop_probe"]
    h = ButtonSceneHandle(scene)
    assert h.has_contact_sensor, "cap contact sensor missing"
    origins = scene.env_origins.detach().cpu().numpy().astype(np.float64)
    names = [str(n) for n in robot.body_names]
    wi = {s: names.index(f"{s}_wrist_yaw_link") for s in ("left", "right")}
    zeros = torch.zeros_like(robot.data.default_joint_pos)

    def physics(n_sub=4):
        robot.set_joint_position_target(zeros)
        scene.write_data_to_sim()
        for _ in range(n_sub):
            sim.step(render=False)
            scene.update(dt)

    robot.write_joint_state_to_sim(zeros, zeros)
    box.write_root_pose_to_sim(torch.tensor([[0, 0, -20.0, 1, 0, 0, 0]] * n_env, device=sim.device) + torch.tensor(
        np.c_[origins, np.zeros((n_env, 4))], dtype=torch.float32, device=sim.device))
    h.set_button(list(range(n_env)), [[0.0, 3.0, -10.0]] * n_env, [0.0] * n_env)
    for _ in range(25):
        physics()
    bp = robot.data.body_pos_w.detach().cpu().numpy().astype(np.float64) - origins[:, None]
    bq = robot.data.body_quat_w.detach().cpu().numpy().astype(np.float64)
    wr, wq = bp[0, wi["right"]], bq[0, wi["right"]]
    Rr = quat_wxyz_to_matrix(wq)
    tip = wr + Rr @ np.array([0.217, -0.005, 0.028])  # index_1 front (wrist frame x 0.217; index finger z 0.015..0.041)
    fore = bp[0, names.index("right_wrist_roll_link")]
    # per scenario: (rest-face start position, wall yaw, approach direction = -press axis, probe-box centre or None)
    plan = {
        "hand": (tip + [0.020, 0, 0], 0.0, None),
        "forearm": (np.array([fore[0] - 0.015, fore[1] - 0.09, fore[2]]), -np.pi / 2, None),
        "box_near_hand": (tip + [0.050, 0, 0], 0.0, tip + [0.025, 0, 0]),
        "untouched": (tip + [0.030, 0, 0], 0.0, None),
    }
    faces = np.stack([plan[s][0] for s in SCENARIOS])
    yaws = np.array([plan[s][1] for s in SCENARIOS])
    axes = np.stack([[np.cos(y), np.sin(y), 0.0] for y in yaws])  # press direction (into the wall)
    quats = np.stack([yaw_quat_wxyz(y) for y in yaws])
    h.set_button(list(range(n_env)), faces, yaws)
    bx = np.tile([0.0, 0.0, -20.0], (n_env, 1))
    bx[2] = plan["box_near_hand"][2]
    box.write_root_pose_to_sim(torch.tensor(np.c_[bx + origins, np.tile([1.0, 0, 0, 0], (n_env, 1))], dtype=torch.float32,
                                            device=sim.device))  # fmt: skip
    dets = [ButtonDetector(det_cfg, env_id=e) for e in range(n_env)]
    offset = np.zeros(n_env)  # how far each plate moved toward the robot (m)
    phase = ["approach" if s != "untouched" else "idle" for s in SCENARIOS]
    hold = np.zeros(n_env, int)
    rec: dict[str, list] = {k: [] for k in ("travel", "face", "wrist_pos", "wrist_quat", "contacts")}
    target, step_m, max_off, hold_steps = 0.0085, 0.0006, 0.08, 25
    tip_local = {"left": np.array(PRESS_TIP_LOCAL["left"]), "right": np.array(PRESS_TIP_LOCAL["right"])}
    for k in range(a.steps):
        physics()
        travel = np.maximum(h.button_depression().detach().cpu().numpy().astype(np.float64), 0.0)
        bp = robot.data.body_pos_w.detach().cpu().numpy().astype(np.float64) - origins[:, None]
        bq = robot.data.body_quat_w.detach().cpu().numpy().astype(np.float64)
        contacts = [h.cap_contact(e) for e in range(n_env)]
        cur_face = faces - axes * offset[:, None]
        for e in range(n_env):
            tips = {s: bp[e, wi[s]] + quat_wxyz_to_matrix(bq[e, wi[s]]) @ tip_local[s] for s in ("left", "right")}
            dets[e].update(SimState(step=k, button_travel=float(travel[e]), button_pos=cur_face[e], body_names=names,
                                    body_pos=bp[e], extra_points={"left_tip": tips["left"], "right_tip": tips["right"]},
                                    extra_owner={"left_tip": "left_wrist_yaw_link", "right_tip": "right_wrist_yaw_link"},
                                    contact=None if e == 0 else contacts[e]))  # fmt: skip
            if phase[e] == "approach":
                if travel[e] >= target or offset[e] >= max_off:
                    phase[e] = "hold"
                else:
                    offset[e] += step_m
            elif phase[e] == "hold":
                hold[e] += 1
                phase[e] = "retract" if hold[e] >= hold_steps else "hold"
            elif phase[e] == "retract":
                offset[e] = max(0.0, offset[e] - 4 * step_m)
        rec["travel"].append(travel)
        rec["face"].append(cur_face.copy())
        rec["wrist_pos"].append(bp[:, [wi["left"], wi["right"]]])
        rec["wrist_quat"].append(bq[:, [wi["left"], wi["right"]]])
        rec["contacts"].append(contacts)
        new_face = faces - axes * offset[:, None]
        h.art.write_root_pose_to_sim(torch.tensor(np.c_[new_face + origins, quats], dtype=torch.float32, device=sim.device))

    results = {}
    radius = bcfg.button.radius_m
    trav = np.stack(rec["travel"])
    for e, s in enumerate(SCENARIOS):
        r = dets[e].result()
        k_max = int(np.argmax(trav[:, e]))
        tr = PressTrace(np.arange(len(trav)), trav[:, e], np.stack(rec["face"])[:, e], np.tile(axes[e], (len(trav), 1)),
                        np.stack(rec["wrist_pos"])[:, e], np.stack(rec["wrist_quat"])[:, e])  # fmt: skip
        depths = hand_link_depths(tr, k_max, radius)
        arr = contact_arrays([c[e] for c in rec["contacts"]])
        results[s] = {"detector": r, "max_travel_mm": round(1e3 * float(trav[:, e].max()), 2),
                      "expected_link_geometric": max(depths, key=depths.get) if depths else "",
                      "hand_link_depth_at_max_travel_mm": {n: round(1e3 * v, 2) for n, v in depths.items()},
                      "peak_cap_total_force_n": round(float(arr["cap_total_force_n"].max()), 3),
                      "peak_cap_non_hand_push_n": round(float(arr["cap_non_hand_push_n"].max()), 3),
                      "peak_cap_hand_force_n": [round(float(v), 3) for v in arr["cap_hand_force_n"].max(0)],
                      "plate_offset_mm_final": round(1e3 * float(offset[e]), 1), "live_contact_path": e == 0}  # fmt: skip
        np.savez_compressed(out / f"env{e}_{s}.npz", travel=trav[:, e], face=tr.face, wrist_pos=tr.wrist_pos,
                            wrist_quat=tr.wrist_quat, button_axis=axes[e], **arr,
                            **{f"det_{k}": v for k, v in dets[e].contact_trace().items()})  # fmt: skip
    meta = {"scenarios": list(SCENARIOS), "button": bcfg.button.model_dump(), "wall": bcfg.wall.model_dump(),
            "detector": det_cfg.model_dump(), "steps": a.steps, "control_dt_s": 4 * dt}  # fmt: skip
    (out / "results.json").write_text(json.dumps({"meta": meta, "results": results}, indent=1))

    def verdict(s):
        r = results[s]["detector"]
        v = f"pressed({r['activating_link']}, {r['peak_hand_force_n']:.1f} N)" if r["success"] else "not_pressed"
        return v + ("(legacy:pressed)" if r["success_legacy"] and not r["success"] else "")

    print("CONTACT_PROBE " + " ".join(f"{s}={verdict(s)}" for s in SCENARIOS), flush=True)
    sys.stderr.flush()
    os._exit(0)  # SimulationApp.close() can hang after a headless run; all outputs are written and flushed
    return 0  # unreachable; keeps the signature honest


if __name__ == "__main__":
    sys.exit(main())
