"""Headless gear_sonic MuJoCo sim loop for sim2sim tests, without modifying upstream code.

Adds what the viewer normally provides (its 7/8/9 keys do nothing headless):
  * when ``<band-trigger>.lower`` appears, the elastic band (virtual gantry) is lowered
    1 cm per 0.1 s until the pelvis is at or below --stand-z, or stops sinking (the feet carry the robot),
    then --slack-m further (a real gantry rope with slack; 0 = stop right there), band still on;
    with --slack-on-trigger the slack is added only when ``<band-trigger>.slack`` appears (after the policy runs);
  * when ``<band-trigger>`` appears, the band is released: at once, or with --release-ramp-s its position and
    orientation gains fade linearly to zero over that many seconds first (a gantry eased off, not cut: the instant
    release dropped the robot in 4 of 5 planner probes, s1-s5).
Prints once per second, flushed: real-time factor, pelvis height, band state and length.
With ``--record <path.npz>`` it also records the full qpos at ``--record-hz`` (default 30) for replay in a viewer
(scripts/real/sim/replay_viewer.py), plus timestamped step marks: every line appended to ``<path>.marks`` (by the
probe) is stored with the sim time it appeared. Saved every 2 s and at exit (``t``, ``qpos``, ``mark_t``, ``mark_text``).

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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--band-trigger", required=True)
    ap.add_argument("--interface", default="lo")
    ap.add_argument("--stand-z", type=float, default=0.80, help="pelvis height (m) at which lowering stops")
    ap.add_argument("--release-ramp-s", type=float, default=0.0, help="fade the band's gains to zero over this long")
    ap.add_argument("--slack-m", type=float, default=0.0, help="extra band lowering once the feet carry the robot")
    ap.add_argument("--slack-on-trigger", action="store_true", help="add --slack-m only when <band-trigger>.slack exists")
    ap.add_argument("--print-every", type=int, default=10, help="status line every N x 0.1 s (10 = 1 Hz)")
    ap.add_argument("--hand-mass", default=None, help="optional: wrist-mass JSON (inspire_hand_mass.py); absent = upstream model")
    ap.add_argument("--record", default=None, help="optional: save qpos at --record-hz to this .npz (replay_viewer.py)")
    ap.add_argument("--record-hz", type=float, default=30.0)
    a = ap.parse_args()
    cfg = ArgsConfig(interface=a.interface, enable_onscreen=False, enable_offscreen=False)
    wbc = cfg.load_wbc_yaml()
    wbc["ENV_NAME"] = cfg.env_name
    sim = SimWrapper(robot_model=instantiate_g1_robot_model(), env_name=cfg.env_name, config=wbc,
                     onscreen=False, offscreen=False, enable_image_publish=False).sim
    env = sim.sim_env
    if a.hand_mass:  # opt-in (HD-05): the Inspire hands' mass on the wrists; see inspire_hand_mass.py next to this file
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from inspire_hand_mass import apply_file
        print(apply_file(env.mj_model, env.mj_data, a.hand_mass), flush=True)
    steps = [0]
    orig = env.sim_step

    def counted():
        steps[0] += 1
        return orig()

    env.sim_step = counted

    def monitor():
        t0 = last_t = time.monotonic()
        last_c, tick, lowered = 0, 0, False
        hist, extra = [], None  # pelvis heights while lowering; remaining slack ticks once the feet carry the robot
        slack_left = None  # --slack-on-trigger: remaining slack ticks after <band-trigger>.slack
        ramp = None  # (start time, original gains) while --release-ramp-s fades the band out
        while True:
            time.sleep(0.1)
            tick += 1
            band = getattr(env, "elastic_band", None)
            pelvis_z = float(env.mj_data.qpos[2])
            if band is not None and band.enable:
                if os.path.exists(a.band_trigger) and a.release_ramp_s > 0:
                    if ramp is None:
                        ramp = (time.monotonic(), {k: getattr(band, k) for k in ("kp_pos", "kd_pos", "kp_ang", "kd_ang")})
                        print(f"[sim] band release: fading over {a.release_ramp_s:.1f} s from pelvis_z={pelvis_z:.3f}",
                              flush=True)
                    f = max(0.0, 1.0 - (time.monotonic() - ramp[0]) / a.release_ramp_s)
                    for k, v in ramp[1].items():
                        setattr(band, k, v * f)
                    if f <= 0.0:
                        band.enable = False
                        print(f"[sim] elastic band released at pelvis_z={pelvis_z:.3f} (faded)", flush=True)
                elif os.path.exists(a.band_trigger):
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
                  f"qd_max={float(abs(env.mj_data.qvel[6:]).max()):.2f} "
                  f"fastest={_fastest_joint(env)}", flush=True)
            last_t, last_c = now, c

    threading.Thread(target=monitor, daemon=True).start()
    rec = None
    if a.record:
        import numpy as np

        rec = {"t": [], "qpos": [], "mark_t": [], "mark_text": [], "t0": time.monotonic()}

        def save():
            tmp = a.record + ".tmp.npz"
            np.savez_compressed(tmp, t=np.asarray(rec["t"]), qpos=np.asarray(rec["qpos"], np.float32),
                                mark_t=np.asarray(rec["mark_t"]), mark_text=np.asarray(rec["mark_text"], dtype=str))
            os.replace(tmp, a.record)

        def recorder():
            last_save, seen = time.monotonic(), 0
            while True:
                time.sleep(1.0 / a.record_hz)
                now = time.monotonic() - rec["t0"]
                rec["t"].append(now)
                rec["qpos"].append(env.mj_data.qpos.copy())
                try:
                    with open(a.record + ".marks") as f:
                        lines = f.read().splitlines()
                except OSError:
                    lines = []
                for ln in lines[seen:]:
                    rec["mark_t"].append(now)
                    rec["mark_text"].append(ln)
                seen = len(lines)
                if time.monotonic() - last_save > 2.0:
                    save()
                    last_save = time.monotonic()

        threading.Thread(target=recorder, daemon=True).start()

    try:
        sim.start()
    finally:
        if rec is not None and rec["t"]:
            save()
        sim.close()


if __name__ == "__main__":
    main()
