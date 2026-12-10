"""Run one DreamControl task policy in MuJoCo, headless, the way DreamControl's ``deploy_mujoco_*.py`` scripts do.

The control loop is a line-by-line port of those scripts (observation layout, PD torques, policy rate, hand targets),
so a run with the script's own settings reproduces the script. What it adds: scenes built from
``configs/real/dc_policies.yaml`` (DreamControl's files are only read), a fixed episode with measurements (does the
robot stay up, does the hand reach the object, is the object lifted and held), the real deploy's hand rule calling a
hand object with ``grasp`` / ``release`` / ``publish_cmd`` (our adapter on the fake hand), a 29-DoF robot with the
waist held (that model gets the 27-DoF model's joint damping, armature, friction and finger force limits: as shipped
it has none and the arms are unstable under the deploy gains), and a slow-hand emulation.

Needs torch, mujoco (3.2 or newer) and a DreamControl checkout; imported lazily, so importing this module needs neither.

Example (about 5 s of CPU):
    cfg = load_dc_policies()
    res = run_policy_sim(cfg, "dc_pick_side_ub", dc_dir(), target=(0.39, -0.15, 0.293), scene_name="training")
    res["summary"]["lift_end_m"], res["summary"]["held_at_end"]     # -> (0.064, True)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from agentic_humanoids.real.dc_policy import DcPoliciesCfg, PolicyCfg, SceneCfg

__all__ = ["SimOptions", "build_model", "hand_states", "run_policy_sim", "summarize", "gravity_in_body"]

_RIGHT_TIPS = ("right_hand_thumb_2_link", "right_hand_middle_1_link", "right_hand_index_1_link")


@dataclass
class SimOptions:
    """How one episode is run; ``None`` = the policy's value from the config.

    >>> SimOptions().hand_source, SimOptions(robot_dof=29).robot_dof
    ('policy', 29)
    """

    duration_s: float | None = None        # policy time simulated
    control_dt_s: float | None = None
    phase_period_s: float | None = None
    pick_time_s: float | None = None
    robot_dof: int = 27                    # 29: same robot with waist roll/pitch joints, held by waist_hold
    hand_source: str = "policy"            # "policy": fingers follow the policy output, as shipped; "ramp": slow hand
    hand_close_s: float = 2.0              # "ramp": seconds from the debounced grasp command to fully closed
    realtime: bool = False                 # pace the loop to wall time (needed when a threaded hand adapter listens)
    object_xy: tuple[float, float] | None = None   # where the object really is (default: target + scene offset)


def gravity_in_body(quat_wxyz: Any) -> np.ndarray:
    """Unit gravity direction in the body frame (DreamControl's ``get_gravity_orientation``).

    >>> gravity_in_body([1.0, 0.0, 0.0, 0.0]).tolist()
    [0.0, -0.0, -1.0]
    """
    qw, qx, qy, qz = quat_wxyz
    return np.array([2 * (-qz * qx + qw * qy), -2 * (qz * qy + qw * qx), 1 - 2 * (qw * qw + qz * qz)])


def hand_states(policy: PolicyCfg, t: float, pick_time_s: float, window_s: float) -> tuple[float, float]:
    """The two hand observations at policy time ``t`` (a function of time only, never of the object).

    >>> from agentic_humanoids.real.dc_policy import load_dc_policies
    >>> cfg = load_dc_policies(); p = cfg.policies["dc_pick_side_ub"]
    >>> hand_states(p, 4.0, 4.75, 0.7), hand_states(p, 4.5, 4.75, 0.7), hand_states(p, 6.0, 4.75, 0.7)
    ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0))
    """
    if policy.hand_state == "exp":
        return float(np.exp(-abs(t - 0.475))), float(np.exp(-0.5 * abs(t - 0.475)))
    return float(t > pick_time_s), float(pick_time_s - window_s < t < pick_time_s + window_s)


def build_model(cfg: DcPoliciesCfg, scene: SceneCfg, dc: Path, robot_dof: int = 27, fixed_base: bool = False):
    """Robot + floor + platform + free box as a compiled ``mujoco.MjModel`` (the object's free joint comes last).

    Example:
        m = build_model(cfg, cfg.scenes["dc_pick_side_ub"]["training"], dc_dir(), fixed_base=True)
        m.nq, m.nu      # -> (48, 41): 41 robot joints + the object's 7
    """
    import mujoco

    robot_dir = dc / cfg.dreamcontrol.robot_dir
    xml = scene.robot_xml if robot_dof == 27 else "g1_29dof_with_hand.xml"
    spec = mujoco.MjSpec.from_file(str(robot_dir / xml))
    free = [j for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_FREE]
    if fixed_base and free:
        spec.delete(free[0])
    spec.option.timestep = cfg.dreamcontrol.sim_step_s
    spec.option.gravity = [0.0, 0.0, -9.81]
    spec.body("pelvis").pos = [0.0, 0.0, scene.pelvis_z_m]
    wb, friction = spec.worldbody, [scene.floor_friction, 0.005, 0.0001]
    floor = next((g for g in wb.geoms if g.name == "floor"), None)
    if floor is None:
        wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], friction=friction)
    else:
        floor.friction = friction
    plat = wb.add_body(name="platform", pos=list(scene.platform.centre_m))
    plat.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[v / 2 for v in scene.platform.size_m])
    obj = wb.add_body(name="object", pos=[0.4, 0.0, 1.3])
    obj.add_freejoint()
    geom = obj.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[v / 2 for v in scene.object.size_m],
                        friction=[scene.object.friction, 0.005, 0.0001])
    if scene.object.diaginertia is None:
        geom.mass = scene.object.mass_kg
    else:
        obj.mass, obj.inertia, obj.explicitinertial = scene.object.mass_kg, list(scene.object.diaginertia), True
        obj.ipos = [0.0, 0.0, 0.0]
    m = spec.compile()
    if robot_dof == 29:
        _copy_joint_properties(m, mujoco.MjModel.from_xml_path(str(robot_dir / scene.robot_xml)))
    dofs = slice(m.nv - 6, m.nv)              # the object's free joint (set on the model: the spec field types
    m.dof_damping[dofs] = scene.object.joint_damping          # differ between MuJoCo versions)
    m.dof_armature[dofs] = scene.object.joint_armature
    m.dof_frictionloss[dofs] = scene.object.joint_frictionloss
    mujoco.mj_setConst(m, mujoco.MjData(m))
    return m


def _copy_joint_properties(m, ref) -> None:
    """Give a 29-DoF model the joint damping, armature, friction loss and force limits of the 27-DoF model.

    DreamControl's ``g1_29dof_with_hand.xml`` has none of the first three and 10x the finger force limit; with the
    deploy gains its arms are unstable. The two waist joints take the waist-yaw values.
    """
    import mujoco

    for j in range(m.njnt):
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        name = m.joint(j).name
        r = mujoco.mj_name2id(ref, mujoco.mjtObj.mjOBJ_JOINT, name)
        if r < 0:
            r = mujoco.mj_name2id(ref, mujoco.mjtObj.mjOBJ_JOINT, "waist_yaw_joint")
        else:
            m.jnt_actfrcrange[j] = ref.jnt_actfrcrange[r]
        dm, dr = m.jnt_dofadr[j], ref.jnt_dofadr[r]
        m.dof_damping[dm], m.dof_armature[dm] = ref.dof_damping[dr], ref.dof_armature[dr]
        m.dof_frictionloss[dm] = ref.dof_frictionloss[dr]


class _Index:
    """qpos / qvel / actuator addresses of named joints."""

    def __init__(self, m, names):
        import mujoco

        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
        missing = [n for n, j in zip(names, jid, strict=True) if j < 0]
        if missing:
            raise KeyError(f"joints not in the model: {missing}")
        self.q, self.v = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
        self.u = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in names])


def _body_ids(m, pred) -> set[int]:
    return {i for i in range(m.nbody) if pred(m.body(i).name)}


def run_policy_sim(cfg: DcPoliciesCfg, skill_id: str, dc: Path, target: tuple[float, float, float],
                   scene_name: str = "training", scene: SceneCfg | None = None, opts: SimOptions | None = None,
                   hands: Any = None) -> dict[str, Any]:
    """One episode of one policy. Returns {"meta", "rows" (one per control tick), "hand_events", "summary"}.

    ``target`` is the policy's target observation (its frame; see ``dc_policy.TargetCfg``). ``hands``: an object with
    ``grasp(side)``, ``release(side)``, ``publish_cmd()`` called with the real deploy's rule on every tick (pass
    ``SimOptions(realtime=True)`` with a threaded adapter).

    Example:
        res = run_policy_sim(load_dc_policies(), "dc_pick_side_ub", dc_dir(), (0.39, -0.15, 0.293))
        res["summary"]["stays_up"], res["summary"]["lift_end_m"]       # -> (True, 0.064)
    """
    import mujoco
    import torch

    opts = opts or SimOptions()
    policy, dcc = cfg.policies[skill_id], cfg.dreamcontrol
    scene = scene or cfg.scenes[skill_id][scene_name]
    with open(dc / dcc.mujoco_dir / "configs" / policy.mujoco_config) as f:
        dcfg = yaml.safe_load(f)
    names = [n.replace("_link", "_joint") if "_hand_" in n else n for n in dcfg["joint_names"]]
    kps, kds = np.array(dcfg["kps"], float), np.array(dcfg["kds"], float)
    default = np.array(dcfg["default_angles"], float)
    fixed = policy.body == "upper"
    m = build_model(cfg, scene, dc, opts.robot_dof, fixed_base=fixed)
    d = mujoco.MjData(m)
    ix = _Index(m, names)
    waist = _Index(m, cfg.waist_hold.joints) if opts.robot_dof == 29 else None
    act = np.array([names.index(n) for n in policy.joints])
    lh = np.array([names.index(n.replace("_link", "_joint")) for n in dcfg["left_hand_joint_names"]])
    rh = np.array([names.index(n.replace("_link", "_joint")) for n in dcfg["right_hand_joint_names"]])
    l_closed = np.array(dcfg["left_hand_closed_joint_angles"], float)
    r_closed = np.array(dcfg["right_hand_closed_joint_angles"], float)
    pol_dir = dc / dcc.policies_dir
    net = torch.jit.load(str(pol_dir / policy.checkpoint))
    control_dt = opts.control_dt_s or policy.control_dt_s
    decim = int(round(control_dt / dcc.sim_step_s))
    period = opts.phase_period_s or policy.phase_period_s
    pick_time = policy.pick_time_s if opts.pick_time_s is None else opts.pick_time_s
    duration = opts.duration_s or policy.policy_time_s
    target = np.array(target, float)
    n_act, n_obs = policy.num_actions, policy.num_obs

    # ---- bodies used for measurements
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
    b_obj, b_plat, b_pel = bid("object"), bid("platform"), bid("pelvis")
    tips = [bid(n) for n in _RIGHT_TIPS]
    hand_r = _body_ids(m, lambda n: n.startswith("right_hand") or n == "right_wrist_yaw_link")
    hand_l = _body_ids(m, lambda n: n.startswith("left_hand") or n == "left_wrist_yaw_link")
    b_floor = 0

    # ---- initial state (as the shipped scripts set it)
    qo = m.jnt_qposadr[m.body_jntadr[b_obj]]
    oxy = opts.object_xy or scene.object_xy_m or (target[0] + scene.object_offset_m[0],
                                                   target[1] + scene.object_offset_m[1])
    if scene.start_pose == "default":
        d.qpos[ix.q] = default
    if not fixed:
        d.qpos[0:3], d.qpos[3:7] = [0.0, 0.0, scene.pelvis_z_m], [1.0, 0.0, 0.0, 0.0]
    d.qpos[qo:qo + 7] = [oxy[0], oxy[1], scene.object_drop_z_m, 1.0, 0.0, 0.0, 0.0]
    q_des = default.copy()

    def torques():
        d.ctrl[:] = 0.0
        d.ctrl[ix.u] = (q_des - d.qpos[ix.q]) * kps - d.qvel[ix.v] * kds
        if waist is not None:
            d.ctrl[waist.u] = -d.qpos[waist.q] * cfg.waist_hold.kp - d.qvel[waist.v] * cfg.waist_hold.kd

    if scene.settle_steps:
        for _ in range(scene.settle_steps):
            torques()
            mujoco.mj_step(m, d)
    else:
        mujoco.mj_step(m, d)

    action = np.zeros(n_act, np.float32)

    def observe(t: float, zero_task: bool = False) -> np.ndarray:
        qj = d.qpos[ix.q][act] - default[act]
        dqj = d.qvel[ix.v][act]
        if fixed:
            head = [gravity_in_body([1.0, 0.0, 0.0, 0.0])]            # the shipped script feeds an upright base
        else:
            head = [d.qvel[3:6], gravity_in_body(d.qpos[3:7])]
        phase = min(t, period) / period
        hs = hand_states(policy, t, pick_time, dcc.hand_state_window_s)
        task = np.array([phase, np.sin(2 * np.pi * phase), *target, *hs])
        obs = np.concatenate([*head, qj, dqj, action, task * (0.0 if zero_task else 1.0)]).astype(np.float32)
        assert obs.shape == (n_obs,), obs.shape
        return obs

    # ---- balance first (whole-body scripts that ship a stand-still phase)
    if policy.stand_still_checkpoint and policy.stand_still_s > 0:
        still = torch.jit.load(str(pol_dir / policy.stand_still_checkpoint))
        for k in range(1, int(policy.stand_still_s / dcc.sim_step_s) + 1):
            torques()
            mujoco.mj_step(m, d)
            if k % decim == 0:
                action = still(torch.from_numpy(observe(k * dcc.sim_step_s, zero_task=True))[None]).detach().numpy()[0]
                q_des[act] = action[:-2] * dcc.action_scale + default[act]
                q_des[lh], q_des[rh] = l_closed, r_closed

    # ---- start-up hand poses, as the real scripts set them before the policy
    driven = policy.hands.policy
    if hands is not None:
        for side in policy.hands.closed_at_start:
            hands.grasp(side)
        for side in policy.hands.open_at_start:
            hands.release(side)
        hands.publish_cmd(now=True)
        hands.wait_idle()
    events0 = len(getattr(hands, "events", []))

    rows: list[dict[str, Any]] = []
    closure, ramp_want, ramp_cand, ramp_n = 0.0, "release", None, 0
    tick, wall0 = 0, time.monotonic()
    clock0 = hands.clock() if hands is not None and hasattr(hands, "clock") else None
    n_ticks = int(round(duration / control_dt))
    late_max = 0.0
    while tick < n_ticks:
        for _ in range(decim):
            torques()
            mujoco.mj_step(m, d)
        tick += 1
        t = tick * control_dt
        action = net(torch.from_numpy(observe(t))[None]).detach().numpy()[0]
        q_des[act] = action[:-2] * dcc.action_scale + default[act]
        if not driven:                                   # Bimanual_Pick: both hands stay closed
            q_des[lh], q_des[rh] = l_closed, r_closed
        else:                                            # as shipped: closure = -action, not clipped
            q_des[lh] = -action[-2] * l_closed
            q_des[rh] = -action[-1] * r_closed
        want = {s: ("grasp" if action[-1 if s == "right" else -2] < dcc.grasp_below else "release") for s in driven}
        if hands is not None:
            for s, w in want.items():
                (hands.grasp if w == "grasp" else hands.release)(s)
            hands.publish_cmd()
        if opts.hand_source == "ramp" and "right" in want:
            if want["right"] == ramp_want:
                ramp_cand = None
            else:
                ramp_n = ramp_n + 1 if ramp_cand == want["right"] else 1
                ramp_cand = want["right"]
                if ramp_n >= cfg.hand_adapter.debounce_ticks:
                    ramp_want, ramp_cand = want["right"], None
            step = control_dt / max(opts.hand_close_s, control_dt)
            closure = min(1.0, closure + step) if ramp_want == "grasp" else max(0.0, closure - step)
            q_des[rh] = closure * r_closed

        row: dict[str, Any] = {"t": round(t, 4), "sim_t": round(float(d.time), 4),
                               "a_hand": [round(float(action[-2]), 4), round(float(action[-1]), 4)],
                               "pelvis": np.round(d.xpos[b_pel], 4).tolist(),
                               "pelvis_up": round(float(d.xmat[b_pel].reshape(3, 3)[2, 2]), 4),
                               "grip": np.round(np.mean([d.xpos[i] for i in tips], axis=0), 4).tolist(),
                               "obj": np.round(d.xpos[b_obj], 4).tolist(),
                               "obj_up": round(float(d.xmat[b_obj].reshape(3, 3)[2, 2]), 4)}
        c_r = c_l = c_plat = c_floor = False
        for c in d.contact[: d.ncon]:
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if b_obj in (b1, b2):
                other = b2 if b1 == b_obj else b1
                c_r, c_l = c_r or other in hand_r, c_l or other in hand_l
                c_plat, c_floor = c_plat or other == b_plat, c_floor or other == b_floor
        row.update(c_hand=c_r, c_left=c_l, c_plat=c_plat, c_floor=c_floor)
        if opts.hand_source == "ramp":
            row["closure"] = round(closure, 3)
        if clock0 is not None:
            row["hand_clock"] = round(hands.clock() - hands.t0, 4)
        rows.append(row)
        if opts.realtime:
            lag = wall0 + tick * control_dt - time.monotonic()
            late_max = max(late_max, -lag)
            if lag > 0:
                time.sleep(lag)

    if hands is not None:
        hands.wait_idle()
    meta = {"skill_id": skill_id, "checkpoint": policy.checkpoint, "scene": scene.model_dump(),
            "target": target.tolist(), "object_xy": [float(oxy[0]), float(oxy[1])], "robot_dof": opts.robot_dof,
            "control_dt_s": control_dt, "phase_period_s": period, "pick_time_s": pick_time, "duration_s": duration,
            "hand_source": opts.hand_source, "hand_close_s": opts.hand_close_s, "num_obs": n_obs, "num_actions": n_act,
            "nq": int(m.nq), "nu": int(m.nu), "fixed_base": fixed,
            "robot_mass_kg": round(float(m.body_mass.sum() - m.body_mass[b_obj] - m.body_mass[b_plat]), 3),
            "loop_late_max_s": round(late_max, 4)}
    events = [dict(e) for e in list(getattr(hands, "events", []))[events0:]] if hands is not None else []
    if events and clock0 is not None and rows:      # adapter clock -> policy time
        hc, tt = [r["hand_clock"] for r in rows], [r["t"] for r in rows]
        for e in events:                            # an event after the last tick keeps counting in wall time
            e["t_policy"] = round(float(np.interp(e["t"], hc, tt)) + max(0.0, e["t"] - hc[-1]), 3)
    out = {"meta": meta, "rows": rows, "hand_events": events}
    out["summary"] = summarize(out, cfg.dreamcontrol.grasp_below)
    return out


def summarize(result: dict[str, Any], grasp_below: float = 0.5) -> dict[str, Any]:
    """The measurements of one episode.

    >>> row = lambda t, z, hand, plat: {"t": t, "a_hand": [0.0, 1.0 if t < 4.8 else -2.0], "pelvis": [0, 0, 0.75],
    ...     "pelvis_up": 1.0, "grip": [0.4, -0.15, 1.0], "obj": [0.4, -0.15, z], "obj_up": 1.0, "c_hand": hand,
    ...     "c_left": False, "c_plat": plat, "c_floor": False}
    >>> rows = [row(0.02 * k, 1.0 if k < 300 else min(1.1, 1.0 + 0.002 * (k - 300)), k > 240, k < 300) for k in range(1, 551)]
    >>> s = summarize({"meta": {"fixed_base": True}, "rows": rows, "hand_events": []})
    >>> s["t_grasp_cmd"], s["lift_end_m"], s["held_at_end"], s["stays_up"]
    (4.8, 0.1, True, True)
    """
    rows = result["rows"]
    t = np.array([r["t"] for r in rows])
    pel = np.array([r["pelvis"] for r in rows])
    up = np.array([r["pelvis_up"] for r in rows])
    a = np.array([r["a_hand"] for r in rows])
    obj = np.array([r["obj"] for r in rows])
    grip = np.array([r["grip"] for r in rows])
    tilt = float(np.degrees(np.arccos(np.clip(up.min(), -1, 1))))
    s: dict[str, Any] = {
        "pelvis_z_min": round(float(pel[:, 2].min()), 3), "pelvis_z_end": round(float(pel[-1, 2]), 3),
        "pelvis_tilt_max_deg": round(tilt, 1),
        "pelvis_xy_drift_end_m": round(float(np.linalg.norm(pel[-1, :2] - pel[0, :2])), 3)}
    s["stays_up"] = bool(pel[:, 2].min() > 0.5 and tilt < 30.0)
    grasp = a[:, 1] < grasp_below
    flips = np.flatnonzero(np.diff(grasp.astype(int)) != 0)
    s["hand_cmd_changes"] = [[round(float(t[k + 1]), 2), "grasp" if grasp[k + 1] else "release"] for k in flips]
    s["hand_cmd_first"] = "grasp" if grasp[0] else "release"
    last_grasp = [c for c in s["hand_cmd_changes"] if c[1] == "grasp"]
    s["t_grasp_cmd"] = last_grasp[-1][0] if last_grasp else None
    pre = (t > 1.5) & (t < 3.0)
    rest = obj[pre].mean(0) if pre.any() else obj[0]
    dz = obj[:, 2] - rest[2]
    s["obj_rest"] = np.round(rest, 3).tolist()
    up_rest = np.mean([r["obj_up"] for r, p in zip(rows, pre, strict=True) if p] or [rows[0]["obj_up"]])
    s["obj_tilt_at_rest_deg"] = round(float(np.degrees(np.arccos(np.clip(up_rest, -1, 1)))), 1)
    s["obj_on_platform_at_rest"] = bool(np.mean([r["c_plat"] for r, p in zip(rows, pre, strict=True) if p] or [0]) > 0.5)
    s["lift_max_m"] = round(float(dz[t > 3.0].max()), 3) if (t > 3.0).any() else 0.0
    s["t_lift_max"] = round(float(t[t > 3.0][dz[t > 3.0].argmax()]), 2) if (t > 3.0).any() else None
    s["lift_end_m"] = round(float(dz[-1]), 3)
    s["lift_by_time_m"] = [[float(sec), round(float(dz[np.searchsorted(t, sec)]), 3)]
                           for sec in np.arange(5.0, float(t[-1]) + 1e-6, 1.0)]
    s["t_off_platform"] = next((round(float(tt), 2) for tt, r, z in zip(t, rows, dz, strict=True)
                                if tt > 3.0 and not r["c_plat"] and z > 0.005), None)
    end = rows[-1]
    s["held_at_end"] = bool((end["c_hand"] or end["c_left"]) and not end["c_plat"] and not end["c_floor"] and dz[-1] > 0.01)
    s["in_hand_at_end"] = bool(end["c_hand"] or end["c_left"])
    s["obj_tilt_end_deg"] = round(float(np.degrees(np.arccos(np.clip(end["obj_up"], -1, 1)))), 1)
    dist = np.linalg.norm(grip - obj, axis=1)
    k = int(dist.argmin())
    s["grip_obj_min_dist_m"], s["t_min_dist"] = round(float(dist[k]), 3), round(float(t[k]), 2)
    touch = [float(tt) for tt, r in zip(t, rows, strict=True) if r["c_hand"]]
    s["t_first_hand_contact"] = round(touch[0], 2) if touch else None
    kk = int(np.searchsorted(t, s["t_grasp_cmd"])) if s["t_grasp_cmd"] else len(t) - 1
    kk = min(kk, len(t) - 1)
    s["obj_pushed_before_grasp_m"] = round(float(np.linalg.norm(obj[kk, :2] - rest[:2])), 3)
    s["grip_at_grasp_cmd"] = np.round(grip[kk], 3).tolist()
    ev = {}
    for e in result.get("hand_events", []):
        if e["side"] == "right" and e["action"] == "grasp" and e["event"] in ("request", "commit", "start", "done"):
            ev[f"t_adapter_grasp_{e['event']}"] = e.get("t_policy", e["t"])
            if e["event"] == "done":
                ev["adapter_grasp_held"], ev["adapter_grasp_took_s"] = e.get("held"), e.get("took_s")
    s.update(ev)
    return s
