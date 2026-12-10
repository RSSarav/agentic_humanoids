"""Headless gear_sonic MuJoCo sim loop for sim2sim tests, without modifying upstream code.

Adds what the viewer normally provides (its 7/8/9 keys do nothing headless):
  * when ``<band-trigger>.lower`` appears, the elastic band (virtual gantry) is lowered
    1 cm per 0.1 s until the pelvis is at or below --stand-z, or stops sinking (the feet carry the robot),
    then --slack-m further (a real gantry rope with slack; 0 = stop right there), band still on;
    with --slack-on-trigger the slack is added only when ``<band-trigger>.slack`` appears (after the policy runs);
  * when ``<band-trigger>`` appears, the band is released.
Prints once per second, flushed: real-time factor, pelvis height, band state and length.
With --state-log FILE: one CSV row per --state-every sim steps (default 4 = 50 Hz at the 200 Hz sim) with the TRUE
state: wall clock (time.time(), to line up with what a driver sent), sim time, pelvis position + quaternion (wxyz) and
the 29 joint angles in MuJoCo order (real.touch_eval scores touches from it).
With --scene-objects FILE (JSON: {"objects": [{"name", "type": "chair", "spec", "pose"}], "meshdir": null}): free
objects are added to the scene. A wrapper MJCF (FILE with .xml) that includes the upstream scene and appends the objects
after the robot is written and loaded instead (real.sim_objects.wrapper_scene; the robot's joints, qpos addresses and
actuators are unchanged). --object-log FILE: one CSV row per --state-every sim steps with each object's pose
(wall_s, sim_s, then px,py,pz,qw,qx,qy,qz per object). --object-place FILE: when FILE appears ({"<name>": [x, y, z,
qw, qx, qy, qz]}), those objects are teleported there at rest and FILE is renamed FILE.done.

Run from the GR00T-WholeBodyControl root with the sonic_sim interpreter:
    python headless_sim.py --band-trigger /path/release_band --interface lo
Sample output line:
    [sim] t=12.0s rtf=1.00 steps/s=200 xy=(+0.012,-0.003) yaw=+0.4 pelvis_z=0.785 band=off len=-0.18 qd_max=0.21 fastest=left_knee_joint
"""
import argparse
import os
import sys
import threading
import time

sys.path.insert(0, os.getcwd())
from gear_sonic.scripts.run_sim_loop import SimWrapper, ArgsConfig  # noqa: E402
from gear_sonic.data.robot_model.instantiation.g1 import instantiate_g1_robot_model  # noqa: E402


def _fastest_joint(env) -> str:
    """Name of the hinge joint with the largest |qvel| (free root excluded), e.g. 'left_knee_joint'."""
    import mujoco
    m, d = env.mj_model, env.mj_data
    best, name = -1.0, "?"
    for j in range(m.njnt):
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        v = abs(float(d.qvel[m.jnt_dofadr[j]]))
        if v > best:
            best, name = v, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
    return name


def _yaw_deg(env) -> float:
    """Pelvis heading (deg) from the free-joint quaternion (wxyz), e.g. 0.0 at the start."""
    import math
    w, x, y, z = (float(v) for v in env.mj_data.qpos[3:7])
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _sim_objects():
    """real.sim_objects loaded by path (numpy + stdlib at module level; this interpreter has no agentic_humanoids)."""
    import importlib.util

    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "..", "..", "..", "src", "agentic_humanoids", "real", "sim_objects.py")
    spec = importlib.util.spec_from_file_location("ah_sim_objects", os.path.normpath(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OBJECT_JOINTS: list = []  # free joints of --scene-objects (never counted as robot joints)


def _apply_sensor_offsets(env, path: str) -> None:
    """Make the published lowstate read truth + offset (``--sensor-offsets``), by wrapping ``prepare_obs`` (state out)
    and ``compute_body_torques`` (the motor PD: tau = kp (q_cmd - (q + offset)), as a mis-zeroed encoder acts on the
    robot). The physics and ``--state-log`` stay true. Example file: ``{"imu_pitch_deg": -1.3}``."""
    import json
    import math
    import mujoco
    import numpy as np

    cfg = json.load(open(path))
    m = env.mj_model
    jn = [(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j), int(m.jnt_qposadr[j])) for j in range(m.njnt)]
    body = [n for n, _ in _sim_objects().robot_joints(jn, OBJECT_JOINTS)]  # the 29 motors, SDK order
    off = np.zeros(len(body))
    for name, deg in (cfg.get("joint_offsets_deg") or {}).items():
        off[body.index(name)] = math.radians(float(deg))
    p, r = math.radians(float(cfg.get("imu_pitch_deg", 0.0))), math.radians(float(cfg.get("imu_roll_deg", 0.0)))
    qb = np.array([math.cos(r / 2), math.sin(r / 2), 0, 0])  # body-frame tilt of the IMU: roll, then pitch
    qp = np.array([math.cos(p / 2), 0, math.sin(p / 2), 0])

    def qmul(a_, b_):
        w1, x1, y1, z1 = a_
        w2, x2, y2, z2 = b_
        return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                         w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])

    dq = qmul(qp, qb)
    prep, torques = env.prepare_obs, env.compute_body_torques

    def prepare_obs():
        obs = dict(prep())
        obs["body_q"] = np.asarray(obs["body_q"], float) + off
        fb = np.array(obs["floating_base_pose"], float)
        fb[3:7] = qmul(fb[3:7], dq)
        obs["floating_base_pose"] = fb
        return obs

    def compute_body_torques():
        tau = torques()
        cmd = getattr(env.unitree_bridge, "low_cmd", None)
        if cmd is not None and getattr(env.unitree_bridge, "low_cmd_received", False):
            for i in np.flatnonzero(off):
                tau[i] -= cmd.motor_cmd[i].kp * off[i]
        return tau

    env.prepare_obs, env.compute_body_torques = prepare_obs, compute_body_torques
    print(f"[sim] sensor offsets: imu pitch {math.degrees(p):+.2f} roll {math.degrees(r):+.2f} deg, joints "
          + ", ".join(f"{body[i]} {math.degrees(off[i]):+.2f}" for i in np.flatnonzero(off)), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--band-trigger", required=True)
    ap.add_argument("--interface", default="lo")
    ap.add_argument("--stand-z", type=float, default=0.80, help="pelvis height (m) at which lowering stops")
    ap.add_argument("--slack-m", type=float, default=0.0, help="extra band lowering once the feet carry the robot")
    ap.add_argument("--slack-on-trigger", action="store_true", help="add --slack-m only when <band-trigger>.slack exists")
    ap.add_argument("--print-every", type=int, default=10, help="status line every N x 0.1 s (10 = 1 Hz)")
    ap.add_argument("--state-log", default=None, help="optional: CSV of the true pelvis pose + joints (see module doc)")
    ap.add_argument("--state-every", type=int, default=4, help="sim steps per --state-log row")
    ap.add_argument("--hand-mass", default=None, help="optional: wrist-mass JSON (inspire_hand_mass.py); absent = upstream model")
    ap.add_argument("--sensor-offsets", default=None,
                    help='optional JSON: {"imu_pitch_deg": d, "imu_roll_deg": d, "joint_offsets_deg": {"<joint>": d}}: '
                         "what the robot reads = truth + offset (a mis-zeroed encoder or a tilted IMU). Encoder "
                         "offsets also act in the motor PD, as on the robot")
    ap.add_argument("--scene-objects", default=None, help="optional JSON of free objects to add (see module doc)")
    ap.add_argument("--object-log", default=None, help="optional: CSV of the objects' true poses (needs --scene-objects)")
    ap.add_argument("--object-place", default=None, help="optional: teleport objects when this JSON file appears")
    a = ap.parse_args()
    cfg = ArgsConfig(interface=a.interface, enable_onscreen=False, enable_offscreen=False)
    wbc = cfg.load_wbc_yaml()
    wbc["ENV_NAME"] = cfg.env_name
    so, names = _sim_objects(), []
    if a.scene_objects:  # the wrapper MJCF next to the JSON; an absolute ROBOT_SCENE replaces upstream's relative one
        from gear_sonic.utils.mujoco_sim.base_sim import GEAR_SONIC_ROOT

        scene = so.load_scene_objects(a.scene_objects)
        names = [o["name"] for o in scene["objects"]]
        OBJECT_JOINTS.extend(so.joint_name(n) for n in names)
        xml = os.path.splitext(os.path.abspath(a.scene_objects))[0] + ".xml"
        with open(xml, "w") as xf:
            xf.write(so.wrapper_scene(os.path.join(str(GEAR_SONIC_ROOT), wbc["ROBOT_SCENE"]), scene["objects"], scene["meshdir"]))
        wbc["ROBOT_SCENE"] = xml
        print(f"[sim] scene objects: {','.join(names)} ({xml})", flush=True)
    elif a.object_log or a.object_place:
        sys.exit("[sim] --object-log / --object-place need --scene-objects")
    sim = SimWrapper(robot_model=instantiate_g1_robot_model(), env_name=cfg.env_name, config=wbc,
                     onscreen=False, offscreen=False, enable_image_publish=False).sim
    env = sim.sim_env
    if a.hand_mass:  # opt-in (HD-05): the Inspire hands' mass on the wrists; see inspire_hand_mass.py next to this file
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from inspire_hand_mass import apply_file
        print(apply_file(env.mj_model, env.mj_data, a.hand_mass), flush=True)
    if a.sensor_offsets:
        _apply_sensor_offsets(env, a.sensor_offsets)
    steps = [0]
    orig = env.sim_step

    log = None
    if a.state_log:
        log = open(a.state_log, "w", buffering=1)
        log.write("wall_s,sim_s,px,py,pz,qw,qx,qy,qz," + ",".join(f"j{i}" for i in range(29)) + "\n")
        import json
        import mujoco

        # The 29 body joints by name (the gear_sonic model also has 7 finger joints per hand, between the left and the
        # right arm in qpos): model order of the rest = the SDK / MuJoCo order the readers expect
        m = env.mj_model
        jn = [(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j), int(m.jnt_qposadr[j])) for j in range(m.njnt)]
        body = so.robot_joints(jn, OBJECT_JOINTS)
        if len(body) != 29:
            sys.exit(f"[sim] expected 29 body joints, got {len(body)}: {[n for n, _ in body]}")
        qcols = [0, 1, 2, 3, 4, 5, 6] + [adr for _, adr in body]
        with open(a.state_log + ".joints.json", "w") as jf:
            json.dump([n for n, _ in body], jf)
        print("[sim] state-log joints: " + ",".join(n for n, _ in body), flush=True)

    olog, oadr, nv_robot = None, {}, None  # objects: log file, name -> (qpos address, dof address), robot dof count
    if names:
        import json
        import mujoco

        m = env.mj_model
        for n in names:
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, so.joint_name(n))
            oadr[n] = (int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]))
        nv_robot = min(d for _, d in oadr.values())  # objects come after the robot
        if a.object_log:
            olog = open(a.object_log, "w", buffering=1)
            olog.write(so.object_log_header(names) + "\n")

    def place():
        """--object-place: teleport the objects named in the file (sim thread, between steps), then FILE -> FILE.done."""
        try:
            with open(a.object_place) as pf:
                done = so.apply_placement(env.mj_data.qpos, env.mj_data.qvel, json.load(pf), oadr)
            print(f"[sim] placed {','.join(done)} at sim t={float(env.mj_data.time):.2f}", flush=True)
        except (ValueError, KeyError) as e:
            print(f"[sim] --object-place refused: {e}", flush=True)
        os.replace(a.object_place, a.object_place + ".done")

    def counted():
        steps[0] += 1
        if a.object_place and names and steps[0] % a.state_every == 0 and os.path.exists(a.object_place):
            place()
        r = orig()
        if steps[0] % a.state_every == 0:
            d = env.mj_data
            if log is not None:
                log.write(f"{time.time():.4f},{float(d.time):.4f}," + ",".join(f"{float(d.qpos[c]):.5f}" for c in qcols) + "\n")
            if olog is not None:
                olog.write(so.object_log_row(time.time(), float(d.time), d.qpos, [q for q, _ in oadr.values()]) + "\n")
        return r

    env.sim_step = counted

    def monitor():
        t0 = last_t = time.monotonic()
        last_c, tick, lowered = 0, 0, False
        hist, extra = [], None  # pelvis heights while lowering; remaining slack ticks once the feet carry the robot
        slack_left = None  # --slack-on-trigger: remaining slack ticks after <band-trigger>.slack
        while True:
            time.sleep(0.1)
            tick += 1
            band = getattr(env, "elastic_band", None)
            pelvis_z = float(env.mj_data.qpos[2])
            if band is not None and band.enable:
                if os.path.exists(a.band_trigger):
                    band.enable = False
                    print(f"[sim] elastic band released at pelvis_z={pelvis_z:.3f}", flush=True)
                elif not lowered and os.path.exists(a.band_trigger + ".lower"):
                    hist.append(pelvis_z)
                    stalled = len(hist) > 5 and hist[-6] - pelvis_z < 0.002
                    if extra is None and (pelvis_z <= a.stand_z or stalled):
                        extra = 0 if a.slack_on_trigger else int(round(a.slack_m / 0.01))
                        print(f"[sim] feet carry the robot at pelvis_z={pelvis_z:.3f}; adding "
                              f"{0.0 if a.slack_on_trigger else a.slack_m:.2f} m slack", flush=True)
                    if extra is None:
                        band.length -= 0.01
                    elif extra > 0:
                        band.length -= 0.01
                        extra -= 1
                    else:
                        lowered = True
                        print(f"[sim] band lowered: len={band.length:.2f} pelvis_z={pelvis_z:.3f}", flush=True)
            if (band is not None and band.enable and lowered and a.slack_on_trigger and slack_left is None
                    and os.path.exists(a.band_trigger + ".slack")):
                slack_left = int(round(a.slack_m / 0.01))
                print(f"[sim] adding {a.slack_m:.2f} m slack now", flush=True)
            if slack_left:
                band.length -= 0.01
                slack_left -= 1
                if slack_left == 0:
                    print(f"[sim] slack added: len={band.length:.2f} pelvis_z={pelvis_z:.3f}", flush=True)
            if tick % a.print_every:
                continue
            now, c = time.monotonic(), steps[0]
            rate = (c - last_c) / (now - last_t)
            state = "on" if band is not None and band.enable else "off"
            length = band.length if band is not None else float("nan")
            print(f"[sim] t={now - t0:.1f}s rtf={rate * sim.sim_dt:.2f} steps/s={rate:.0f} "
                  f"xy=({float(env.mj_data.qpos[0]):+.3f},{float(env.mj_data.qpos[1]):+.3f}) yaw={_yaw_deg(env):+.1f} "
                  f"pelvis_z={pelvis_z:.3f} band={state} len={length:.2f} "
                  f"qd_max={float(abs(env.mj_data.qvel[6:nv_robot]).max()):.2f} "
                  f"fastest={_fastest_joint(env)}", flush=True)
            last_t, last_c = now, c

    threading.Thread(target=monitor, daemon=True).start()

    try:
        sim.start()
    finally:
        sim.close()


if __name__ == "__main__":
    main()
