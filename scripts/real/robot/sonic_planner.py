#!/usr/bin/env python3
"""Drive a RUNNING gear_sonic_deploy started with --input-type zmq_manager (run_real.sh WALK=1) over ZMQ.

zmq_manager has no "]" key: control starts with the 'command' topic, the walking planner takes 'planner' messages
(mode, movement, facing, speed; IDLE after 1 s without one) and planned motions arrive on 'pose' (stream_motion.py
--manager). Subcommands:
  start              start control in planner mode: the robot stands (IDLE)            (replaces "]")
  walk <walk.json>.. send each walk plan's segments (orchestrator.walk.plan_walk) at heartbeat_hz, then IDLE.
                     With --odom-iface: closed loop. Leg odometry from rt/lowstate (leg_odometry.py) measures the
                     walked distance; the planner is steered toward the target and stopped there (timed fallback if
                     no lowstate arrives). Needs unitree_sdk2py (+ CYCLONEDDS_HOME), as capture_lowstate.py.
                     Every closed-loop walk first waits until the legs are still (settle_dq_rad_s); a walk shorter
                     than pulse_below_m is a series of pulses instead (walk_pulses: a step speed SONIC walks at, a
                     calibrated time, measured once settled, repeated on the remainder); longer walks are corrected
                     by pulses; a leg joint faster than unstable_dq_rad_s (stumble) stops the walk: IDLE, no more.
                     A plan with "kind": "turn" turns in place (IDLE, facing in <= 30 deg steps; closed loop on the IMU yaw from
                     rt/lowstate with --odom-iface); "kind": "posture" squats to a body height (SONIC's IDEL_SQUAT mode,
                     height 0.2-0.8 m) and leaves a detached `hold` process sending it (zmq_manager returns to IDLE 1 s
                     after the last planner message), or stands back up ("posture": "stand").
  idle               back to planner mode (standing IDLE) after a streamed motion
  stop               stop control (the controller's soft stop / damping, as its O key)
  release            stop a squat holder and stand (IDLE, default height) before a streamed motion; no-op without one
  hold               (internal) keep sending one posture until terminated, or for at most --hold-max-s
Facing: the planner's facing / movement directions are in the planner frame (fixed when control starts). After a turn
the robot faces facing_deg in that frame, so every later command rotates its directions by it. facing_deg, the held
posture and the holder pid live in planner_state.json next to this file (AH_PLANNER_STATE overrides); `start` resets it.
Every command stops a running holder before it binds the port (a soft stop `idle` included).
Wire format: gear_sonic/utils/teleop/zmq/zmq_planner_sender.py ([topic][1280-byte JSON header][fields]).
Needs numpy + pyzmq (the Orin's system python3 has both). Usage:
  python3 sonic_planner.py start [--port 5556]
  python3 sonic_planner.py walk step0/walk.json [--port 5556]
  CYCLONEDDS_HOME=... <sdk python> sonic_planner.py walk step0/walk.json --odom-iface enP8p1s0 [--log odom.json]
Sample output (closed loop):
  sonic_planner walk: 0.50 m (+0.50, +0.00), closed loop (leg odometry on enP8p1s0, max 6.0 s) -> tcp://127.0.0.1:5556
  odometry: walk -> at (+0.47, +0.01) of (+0.50, +0.00) (reached)
  odometry: final (+0.48, +0.01) for target (+0.50, +0.00), error 0.022 m, 0 correction(s), 7 steps
"""
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stream_motion import command_message, pack  # noqa: E402  (same folder on the robot: ah_tools/)


#: the robot's facing in the planner frame (degrees, + left); set from planner_state.json by main()
FRAME = {"facing_deg": 0.0}


def rotz(v, deg):
    """``v`` (3,) rotated about z by ``deg``: robot-frame direction -> planner frame.

    >>> [round(float(x), 3) for x in rotz([1.0, 0.0, 0.0], 90.0)]
    [0.0, 1.0, 0.0]
    """
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return [c * v[0] - s * v[1], s * v[0] + c * v[1], float(v[2]) if len(v) > 2 else 0.0]


def facing_vec(deg):
    """Unit facing direction at ``deg`` in the planner frame."""
    return [math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0.0]


def wrap_deg(a):
    """Angle wrapped to (-180, 180].

    >>> wrap_deg(190.0), wrap_deg(-190.0)
    (-170.0, 170.0)
    """
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def state_path():
    return os.environ.get("AH_PLANNER_STATE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "planner_state.json")


def load_state():
    """``{"facing_deg", "posture", "holder_pid"}`` (defaults when the file is missing or unreadable)."""
    st = {"facing_deg": 0.0, "posture": None, "holder_pid": None}
    try:
        with open(state_path()) as fh:
            st.update(json.load(fh))
    except (OSError, ValueError):
        pass
    return st


def save_state(st):
    tmp = state_path() + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(st, fh)
    os.replace(tmp, state_path())


def _is_holder(pid):
    """True if ``pid`` is a running ``sonic_planner.py hold`` (never signal anything else)."""
    try:
        with open(f"/proc/{int(pid)}/cmdline", "rb") as fh:
            argv = fh.read().split(b"\0")
    except (OSError, ValueError, TypeError):
        return False
    return any(a.endswith(b"sonic_planner.py") for a in argv) and b"hold" in argv


def stop_holder(st):
    """Terminate the posture holder recorded in ``st`` (if it is one); returns True if one was running."""
    pid = st.get("holder_pid")
    st["holder_pid"] = None
    if not pid or not _is_holder(pid):
        return False
    os.kill(int(pid), signal.SIGTERM)
    t0 = time.monotonic()
    while _is_holder(pid) and time.monotonic() - t0 < 2.0:
        time.sleep(0.05)
    if _is_holder(pid):
        os.kill(int(pid), signal.SIGKILL)
        time.sleep(0.2)
    return True


def planner_message(mode, movement, facing, speed=-1.0, height=-1.0, rotate=True):
    """zmq_manager 'planner' topic: LocomotionMode, movement / facing direction, speed, height. With ``rotate`` the
    directions are robot-frame and turned into the planner frame by ``FRAME["facing_deg"]``."""
    if rotate and FRAME["facing_deg"]:
        movement, facing = rotz(movement, FRAME["facing_deg"]), rotz(facing, FRAME["facing_deg"])
    f = lambda v, n: np.asarray(v, np.float32).reshape(n)
    return pack({"mode": np.array([int(mode)], np.int32), "movement": f(movement, 3), "facing": f(facing, 3),
                 "speed": f([speed], 1), "height": f([height], 1)}, "planner")


def send_walk(sock, plan, hz):
    """Send one plan's segments at ``hz``; returns the number of planner messages sent."""
    n = 0
    for seg in plan.get("segments") or []:
        t_end = time.monotonic() + float(seg["duration_s"])
        msg = planner_message(seg["mode"], seg["movement"], seg["facing"], seg["speed"])
        while time.monotonic() < t_end:
            sock.send(msg)
            n += 1
            time.sleep(1.0 / hz)
    return n


class LowStateOdometry:
    """Leg odometry fed by rt/lowstate callbacks (unitree_sdk2py), thread-safe ``xy()``."""

    def __init__(self, iface, domain=0, switch_margin_m=0.01):
        import threading

        try:
            from leg_odometry import LegOdometry  # robot: copied next to this file
        except ImportError:  # repo checkout (sim gate): the module lives in the package
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
            from agentic_humanoids.real.leg_odometry import LegOdometry
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

        self.lock, self.n, self._xy = threading.Lock(), 0, np.zeros(2)
        self._dq = []  # (monotonic time, fastest leg joint |dq| rad/s), last 2 s: settled / stumbling
        self._yaw, self._q, self._quat = 0.0, np.zeros(29), [1.0, 0.0, 0.0, 0.0]
        self.odo = LegOdometry(switch_margin_m)
        ChannelFactoryInitialize(domain, iface)
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self._on_state, 10)

    def _on_state(self, msg):
        q = [msg.motor_state[i].q for i in range(12)] + [0.0] * 17
        dq = max(abs(float(msg.motor_state[i].dq)) for i in range(12))
        quat = list(msg.imu_state.quaternion)
        w, x, y, z = quat
        with self.lock:
            self._xy = self.odo.update(q, quat)
            self._yaw = math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
            self._q, self._quat = np.asarray(q, float), quat
            now = time.monotonic()
            self._dq.append((now, dq))
            while self._dq and now - self._dq[0][0] > 2.0:
                self._dq.pop(0)
            self.n += 1

    def reset(self, switch_margin_m):
        with self.lock:
            self.odo = type(self.odo)(switch_margin_m)
            self.n = 0

    def xy(self):
        with self.lock:
            return np.array(self._xy, float), self.n, self.odo.switches

    def yaw(self):
        """(IMU yaw in degrees, number of lowstate messages so far)."""
        with self.lock:
            return self._yaw, self.n

    def pelvis_height(self):
        """Pelvis height above the lower foot (leg FK rotated by the IMU attitude), metres."""
        try:
            from leg_odometry import foot_positions, quat_to_rot
        except ImportError:
            from agentic_humanoids.real.leg_odometry import foot_positions, quat_to_rot
        with self.lock:
            q, quat = self._q.copy(), list(self._quat)
        R = quat_to_rot(quat)
        return float(max(-(R @ p)[2] for p in foot_positions(q)))

    def leg_dq_max(self, window_s):
        """Fastest leg joint speed (rad/s) over the last ``window_s`` seconds (0.0 before any message)."""
        with self.lock:
            now = time.monotonic()
            v = [d for t, d in self._dq if now - t <= window_s]
        return max(v) if v else 0.0

    def wait_settled(self, dq_max, window_s, max_s):
        """Wait until every leg joint stayed slower than ``dq_max`` for ``window_s`` (at most ``max_s``):
        (settled, seconds waited, fastest leg joint speed in the last window)."""
        t0 = time.monotonic()
        time.sleep(min(window_s, max_s))
        while True:
            v = self.leg_dq_max(window_s)
            if v < dq_max or time.monotonic() - t0 >= max_s:
                return v < dq_max, round(time.monotonic() - t0, 2), round(v, 2)
            time.sleep(0.05)

    def wait(self, n_min=3, max_s=2.0):
        t0 = time.monotonic()
        while self.n < n_min and time.monotonic() - t0 < max_s:
            time.sleep(0.01)
        return self.n >= n_min


def mark(text):
    """Append ``cmd <text>`` to $AH_PROBE_MARKS (sim probes: the recorder timestamps it, replay_viewer.py shows it);
    no-op when unset (the robot)."""
    p = os.environ.get("AH_PROBE_MARKS")
    if p:
        try:
            with open(p, "a") as f:
                f.write(f"cmd {text}\n")
        except OSError:
            pass


def steer(target, est, speed, cl):
    """Planner command toward ``target`` from ``est`` (start frame): (movement unit vector, speed, progress, done)."""
    target, est = np.asarray(target, float), np.asarray(est, float)
    dist = float(np.linalg.norm(target))
    u = target / dist
    progress = float(est @ u)  # distance covered along the planned direction
    left = dist - progress
    if left <= float(cl.get("stop_lead_m", 0.03)):
        return u, 0.0, progress, True
    rem = target - est
    move = rem / (np.linalg.norm(rem) or 1.0)
    r = float(cl.get("slow_radius_m", 0.1))
    v = speed if left >= r or r <= 0 else max(float(cl.get("speed_min_m_s", 0.12)), speed * left / r)
    return move, v, progress, False


def _drive(sock, seg, hz, odom, origin, target, cl, speed, max_s, trace, t00):
    """One approach: steer from ``origin`` toward ``target`` (start frame) until the predicted stop reaches it."""
    t0, hist, n, last = time.monotonic(), [], 0, None
    rel = target - origin
    u = rel / (np.linalg.norm(rel) or 1.0)
    while time.monotonic() - t0 < max_s:
        est, _, _ = odom.xy()
        now = time.monotonic()
        hist.append((now, est))
        while hist and now - hist[0][0] > 0.3:
            hist.pop(0)
        v = float((est - hist[0][1]) @ u / (now - hist[0][0])) if now - hist[0][0] > 0.1 else 0.0
        move, cmd, progress, done = steer(rel, est - origin, speed, cl)
        trace.append([round(now - t00, 3), *[round(float(x), 4) for x in est], round(cmd, 3), round(v, 3)])
        if done or progress + max(v, 0.0) * float(cl.get("brake_s", 0.0)) >= np.linalg.norm(rel) - float(cl.get("stop_lead_m", 0.03)):
            mark("stop (odometry says reached)")
            return "reached", n
        if hasattr(odom, "leg_dq_max") and odom.leg_dq_max(0.1) > float(cl.get("unstable_dq_rad_s", 1e9)) and now - t0 > 0.2:
            mark("STUMBLE: stop, no corrections")
            return "unstable", n
        ang = math.degrees(math.atan2(move[1], move[0]))
        if last is None or abs(cmd - last[0]) > 0.04 or abs((ang - last[1] + 180) % 360 - 180) > 20 or now - last[2] > 1.0:
            mark(f"steer {cmd:.2f} m/s toward {ang:+.0f} deg (odom at {est[0]:+.2f},{est[1]:+.2f})")
            last = (cmd, ang, now)
        sock.send(planner_message(seg["mode"], [move[0], move[1], 0.0], seg["facing"], cmd))
        n += 1
        time.sleep(1.0 / hz)
    return "timeout", n


def _idle(sock, facing, seconds, hz):
    mark(f"idle {seconds:.1f} s")
    msg, n, t_end = planner_message(0, [0.0, 0.0, 0.0], facing, -1.0), 0, time.monotonic() + seconds
    while time.monotonic() < t_end:
        sock.send(msg)
        n += 1
        time.sleep(1.0 / hz)
    return n


#: measured pulse library (MuJoCo sim sweeps, scripts/real/sim/README.md "Short walks"): direction in the robot frame
#: (deg, + left), the planner commands sent ([speed m/s, seconds] each, SLOW_WALK, then IDLE) and the displacement they
#: produced once the legs were still. configs/walk.yaml odom_pulse_library overrides it (plan["closed_loop"]).
PULSES = [{"name": "forward", "dir_deg": 0.0, "segments": [[0.5, 0.4]], "expect_m": 0.06},
          {"name": "back", "dir_deg": 180.0, "segments": [[0.3, 0.8]], "expect_m": 0.06},
          {"name": "left", "dir_deg": 90.0, "segments": [[0.6, 0.5]], "expect_m": 0.12},
          {"name": "right", "dir_deg": -90.0, "segments": [[0.6, 0.5]], "expect_m": 0.12}]


def choose_pulse(rem, library, drive_above_m=0.2):
    """What to send for the remaining displacement ``rem`` (robot start frame, m): ``("drive", unit vector)`` when it is
    at least ``drive_above_m`` (a closed-loop drive gets there faster), else the library pulse whose expected landing
    leaves the least error, or None when no pulse would reduce the error by 5 mm or more (done: within half a pulse).

    >>> lib = PULSES
    >>> choose_pulse([0.40, 0.0], lib)[0], choose_pulse([0.07, 0.0], lib)["name"], choose_pulse([-0.05, 0.01], lib)["name"]
    ('drive', 'forward', 'back')
    >>> choose_pulse([0.02, 0.0], lib) is None, choose_pulse([0.0, -0.11], lib)["name"], choose_pulse([0.0, 0.04], lib) is None
    (True, 'right', True)
    """
    rem = np.asarray(rem, float)
    d = float(np.linalg.norm(rem))
    if d >= drive_above_m:
        return ("drive", rem / d)
    best, best_err = None, d - 0.005
    for p in library:
        a = math.radians(float(p["dir_deg"]))
        err = float(np.linalg.norm(rem - float(p["expect_m"]) * np.array([math.cos(a), math.sin(a)])))
        if err < best_err:
            best, best_err = p, err
    return best


def _pulse(sock, seg, hz, odom, pulse, cl, trace, t00):
    """Send one library pulse (its SLOW_WALK segments, open loop) and return (why, messages, seconds); stops early
    only on a stumble (leg joint > unstable_dq_rad_s)."""
    a = math.radians(float(pulse["dir_deg"]))
    u = [math.cos(a), math.sin(a), 0.0]
    dur = sum(float(T) for _, T in pulse["segments"])
    mark(f"pulse {pulse['name']} {pulse['segments']} (expect {pulse['expect_m']:.2f} m)")
    t0, n, unstable = time.monotonic(), 0, float(cl.get("unstable_dq_rad_s", 15.0))
    for v, T in pulse["segments"]:
        msg = planner_message(int(seg["mode"]), u, seg["facing"], float(v))
        t1 = time.monotonic()
        while time.monotonic() - t1 < float(T):
            est, _, _ = odom.xy()
            dq = odom.leg_dq_max(0.1)
            trace.append([round(time.monotonic() - t00, 3), *[round(float(x), 4) for x in est], float(v), round(dq, 2)])
            if dq > unstable and time.monotonic() - t0 > 0.2:
                mark(f"STUMBLE (leg joint {dq:.0f} rad/s): stop, no more pulses")
                return "unstable", n, dur
            sock.send(msg)
            n += 1
            time.sleep(1.0 / hz)
    return "timed", n, dur


def pulse_to_target(sock, plan, hz, odom, trace, stops, t00, max_pulses):
    """Feedback to the target: each round measures the odometry once the legs are still and sends what
    :func:`choose_pulse` picks (a closed-loop drive for a large remainder, else the best library pulse), until it is
    within ``pulse_tol_m``, no pulse improves it, or ``max_pulses`` rounds. Returns (why, messages): "reached",
    "best reachable" (within half a pulse), "max_pulses", "unstable" or "not settled"."""
    cl = plan.get("closed_loop") or {}
    seg, settle = plan["segments"][0], plan["segments"][-1]
    target = np.asarray(plan["displacement_m"], float)
    sargs = (float(cl.get("settle_dq_rad_s", 2.0)), float(cl.get("settle_window_s", 0.5)), float(cl.get("settle_max_s", 4.0)))
    tol, lib, n = float(cl.get("pulse_tol_m", 0.03)), cl.get("pulse_library") or PULSES, 0
    drive_above = float(cl.get("pulse_drive_above_m", 0.2))
    for k in range(max_pulses + 1):
        est = odom.xy()[0]
        rem = target - est
        if float(np.linalg.norm(rem)) <= tol:
            return "reached", n
        if k == max_pulses:
            return "max_pulses", n
        pick = choose_pulse(rem, lib, drive_above)
        if pick is None:
            return "best reachable", n
        if isinstance(pick, tuple):  # large remainder: closed-loop drive at a speed SONIC steps at
            u = pick[1]
            ang = abs(math.degrees(math.atan2(u[1], u[0])))
            v = float(cl.get("drive_speed_side_m_s", 0.35)) if 45.0 < ang < 135.0 else float(seg["speed"])
            why, m = _drive(sock, seg, hz, odom, est, target, cl, v, float(cl.get("max_s", 6.0)), trace, t00)
            name, dur = "drive", None
        else:
            why, m, dur = _pulse(sock, seg, hz, odom, pick, cl, trace, t00)
            name = pick["name"]
        n += m
        n += _idle(sock, settle["facing"], 0.3, hz)
        ok, waited, dq = odom.wait_settled(*sargs)
        est2 = odom.xy()[0]
        stops.append({"after": f"pulse {sum(1 for s in stops if s['after'].startswith('pulse')) + 1}", "kind": name,
                      "xy_m": [round(float(x), 4) for x in est2], "moved_m": [round(float(x), 4) for x in est2 - est],
                      "why": why, "cmd_s": dur, "settled": ok, "settle_wait_s": waited, "leg_dq_max": dq})
        print(f"pulse {name}: ({est[0]:+.3f}, {est[1]:+.3f}) -> ({est2[0]:+.3f}, {est2[1]:+.3f}) of ({target[0]:+.2f}, "
              f"{target[1]:+.2f}) ({why}; settled {ok} after {waited} s, leg dq {dq})", flush=True)
        if why == "unstable":
            return "unstable", n
        if not ok:
            return "not settled", n
    return "max_pulses", n


def walk_pulses(sock, plan, hz, odom, log, settled0):
    """Short walk (below ``pulse_below_m``): pulses only (:func:`pulse_to_target`), then IDLE for the settle time.

    Why pulses: SONIC's planner takes no step from standstill at a slow command (sim sweep: 0.12 / 0.15 m/s for 2-2.5 s
    and 0.2 m/s sideways for 1 s moved 0.000-0.003 m), and what a short command moves is quantised by its steps and
    finishes after IDLE (0.3 m/s for 0.4 / 0.6 / 0.8 / 1.0 s moved 0.001 / 0.05-0.07 / 0.29 / 0.29 m). So the walk is
    fed back: measure once the legs are still, then a drive or the library pulse that best reduces the remainder."""
    cl = plan.get("closed_loop") or {}
    settle = plan["segments"][-1]
    target = np.asarray(plan["displacement_m"], float)
    trace, stops, t00 = [], [], time.monotonic()
    why, n = pulse_to_target(sock, plan, hz, odom, trace, stops, t00, int(cl.get("pulse_max", 5)))
    n += _idle(sock, settle["facing"], float(settle["duration_s"]), hz)
    end_xy, _, steps = odom.xy()
    err = float(np.linalg.norm(target - end_xy))
    print(f"odometry: final ({end_xy[0]:+.2f}, {end_xy[1]:+.2f}) for target ({target[0]:+.2f}, {target[1]:+.2f}), "
          f"error {err:.3f} m, {len(stops)} pulse(s), {steps} steps, pulses ({why})", flush=True)
    if log:
        with open(log, "w") as f:
            json.dump({"mode": "pulses", "target_m": target.tolist(), "settled_before": settled0, "stops": stops,
                       "after_settle_m": end_xy.tolist(), "error_m": round(err, 4), "stop_reason": why,
                       "corrections": max(0, len(stops) - 1), "steps": steps,
                       "trace": {"columns": ["t_s", "x_m", "y_m", "speed_cmd", "leg_dq_max"], "rows": trace}}, f)
    return n


def walk_closed_loop(sock, plan, hz, odom, log):
    """Walk until the leg odometry says the target is reached (braking predicted from the measured speed), settle,
    then up to ``max_corrections`` slow correction walks (backwards if it overshot); then IDLE for the settle time."""
    cl = plan.get("closed_loop") or {}
    seg, settle = plan["segments"][0], plan["segments"][-1]
    target = np.asarray(plan["displacement_m"], float)
    odom.reset(float(cl.get("switch_margin_m", 0.01)))
    t0 = time.monotonic()
    while odom.xy()[1] < 3 and time.monotonic() - t0 < 2.0:
        time.sleep(0.01)
    if odom.xy()[1] < 3:
        print("odometry: no rt/lowstate (interface? CYCLONEDDS_HOME?): timed walk instead", flush=True)
        return send_walk(sock, plan, hz)
    mark("settling: wait until the legs are still")
    ok, waited, dq = (odom.wait_settled(float(cl.get("settle_dq_rad_s", 2.0)), float(cl.get("settle_window_s", 0.5)),
                                        float(cl.get("settle_max_s", 4.0)))
                      if hasattr(odom, "wait_settled") else (True, 0.0, 0.0))  # no joint speeds: no wait
    print(f"settle before walking: {'settled' if ok else 'NOT settled'} after {waited} s (leg dq max {dq} rad/s)", flush=True)
    mark(f"{'settled' if ok else 'NOT settled'} after {waited} s (leg joints max {dq} rad/s)")
    if not ok and dq > float(cl.get("unstable_dq_rad_s", 1e9)):  # stumbling or down: walking now would make it worse
        mark("REFUSED: not standing still (stumbling or fallen); no walk")
        print(f"odometry: refused: legs at {dq} rad/s after {waited} s (above unstable_dq_rad_s); no walk", flush=True)
        n = _idle(sock, plan["segments"][-1]["facing"], 0.5, hz)
        if log:
            with open(log, "w") as f:
                json.dump({"mode": "refused", "target_m": target.tolist(), "stop_reason": "unstable_before_walk",
                           "settled_before": {"settled": ok, "wait_s": waited, "leg_dq_max": dq}, "stops": [], "corrections": 0}, f)
        return n
    odom.reset(float(cl.get("switch_margin_m", 0.01)))  # odometry origin = the settled pose
    while odom.xy()[1] < 3 and time.monotonic() - t0 < 2.0 + waited:
        time.sleep(0.01)
    if float(np.linalg.norm(target)) < float(cl.get("pulse_below_m", 0.0)):
        return walk_pulses(sock, plan, hz, odom, log, {"settled": ok, "wait_s": waited, "leg_dq_max": dq})
    trace, stops, n, t00 = [], [], 0, time.monotonic()
    why, k = _drive(sock, seg, hz, odom, np.zeros(2), target, cl, float(seg["speed"]), float(cl.get("max_s", 6.0)), trace, t00)
    n += k
    n += _idle(sock, settle["facing"], 0.3, hz)
    odom.wait_settled(float(cl.get("settle_dq_rad_s", 2.0)), float(cl.get("settle_window_s", 0.5)), float(cl.get("settle_max_s", 4.0)))
    est = odom.xy()[0]
    stops.append({"after": "walk", "xy_m": [round(float(x), 4) for x in est], "why": why})
    print(f"odometry: walk -> at ({est[0]:+.2f}, {est[1]:+.2f}) of ({target[0]:+.2f}, {target[1]:+.2f}) ({why})", flush=True)
    if why != "unstable":  # corrections: pulses at a speed SONIC steps at (a slow drive takes no step: walk_pulses)
        why2, k = pulse_to_target(sock, plan, hz, odom, trace, stops, t00, int(cl.get("max_corrections", 0)))
        n += k
        why = why if why2 == "reached" else why2
    n += _idle(sock, settle["facing"], float(settle["duration_s"]), hz)
    end_xy, _, steps = odom.xy()
    print(f"odometry: final ({end_xy[0]:+.2f}, {end_xy[1]:+.2f}) for target ({target[0]:+.2f}, {target[1]:+.2f}), "
          f"error {np.linalg.norm(target - end_xy):.3f} m, {len(stops) - 1} correction(s), {steps} steps", flush=True)
    if log:
        with open(log, "w") as f:
            json.dump({"target_m": target.tolist(), "stops": stops, "after_settle_m": end_xy.tolist(),
                       "error_m": round(float(np.linalg.norm(target - end_xy)), 4), "stop_reason": why, "corrections": len(stops) - 1, "steps": steps,
                       "trace": {"columns": ["t_s", "x_m", "y_m", "speed_cmd", "speed_meas"], "rows": trace}}, f)
    return n


def _send_for(sock, msg_fn, seconds, hz):
    n, t0 = 0, time.monotonic()
    while time.monotonic() - t0 < seconds:
        sock.send(msg_fn(time.monotonic() - t0))
        n += 1
        time.sleep(1.0 / hz)
    return n


def turn_in_place(sock, plan, hz, odom, st, log=None):
    """Turn ``plan["turn_deg"]`` (+ left) in place the way SONIC's own keyboard does: the facing jumps in discrete
    steps of at most ``step_deg`` (30, one replan each; a continuously ramped facing replans every message and made
    the robot fall in the sim), each held until the IMU yaw is still (``still_deg_s`` for ``settle_s``) or
    ``step_max_s``. With lowstate, then at most ``max_corrections`` extra steps by the measured error when it exceeds
    ``tol_deg`` (and ``min_correction_deg``). Saves the facing; returns the number of messages sent."""
    th = float(plan["turn_deg"])
    cl = plan.get("closed_loop") or {}
    mode = int(plan.get("mode", 0))
    step_deg = max(1.0, float(plan.get("step_deg", 30.0)))
    tol, settle_s = float(cl.get("tol_deg", 6.0)), float(cl.get("settle_s", 1.0))
    still = float(cl.get("still_deg_s", 3.0))
    step_max_s = float(cl.get("step_max_s", 5.0))
    min_corr = float(cl.get("min_correction_deg", 6.0))
    f0 = float(st.get("facing_deg") or 0.0)
    live = odom is not None and odom.wait()
    yaw0 = odom.yaw()[0] if live else None
    n, trace, stops, t00 = 0, [], [], time.monotonic()

    def hold_facing(a):
        nonlocal n
        msg = planner_message(mode, [0.0, 0.0, 0.0], facing_vec(a), -1.0, rotate=False)
        t0, still_since, prev = time.monotonic(), None, None
        while True:
            sock.send(msg)
            n += 1
            time.sleep(1.0 / hz)
            t = time.monotonic() - t0
            if not live:
                if t >= step_max_s:
                    return
                continue
            turned = wrap_deg(odom.yaw()[0] - yaw0)
            trace.append([round(time.monotonic() - t00, 3), round(a, 2), round(turned, 2)])
            rate = abs(wrap_deg(turned - prev)) * hz if prev is not None else 1e9
            prev = turned
            if t > 0.5 and rate < still:
                still_since = still_since or time.monotonic()
                if time.monotonic() - still_since >= settle_s:
                    return
            else:
                still_since = None
            if t >= step_max_s:
                return

    def go(start, delta):
        k = max(1, int(math.ceil(abs(delta) / step_deg - 1e-9)))
        for i in range(1, k + 1):
            hold_facing(start + delta * i / k)
        return start + delta

    f_cmd = go(f0, th)
    if live:
        turned = wrap_deg(odom.yaw()[0] - yaw0)
        stops.append({"after": "turn", "turned_deg": round(turned, 2), "facing_cmd_deg": round(f_cmd, 2)})
        print(f"turn: turn -> turned {turned:+.1f} deg of {th:+.1f} (facing command {f_cmd:+.1f})", flush=True)
        for c in range(int(cl.get("max_corrections", 1))):
            err = th - turned
            if abs(err) <= tol or abs(err) < min_corr:
                break
            f_cmd = go(f_cmd, err)
            turned = wrap_deg(odom.yaw()[0] - yaw0)
            stops.append({"after": f"correction {c + 1}", "turned_deg": round(turned, 2), "facing_cmd_deg": round(f_cmd, 2)})
            print(f"turn: correction {c + 1} -> turned {turned:+.1f} deg of {th:+.1f} (facing command {f_cmd:+.1f})", flush=True)
    st["facing_deg"] = wrap_deg(f_cmd)
    save_state(st)
    if live:
        turned = wrap_deg(odom.yaw()[0] - yaw0)
        print(f"turn: final {turned:+.1f} deg for target {th:+.1f}, error {th - turned:+.1f} deg, facing now {st['facing_deg']:+.1f}", flush=True)
    else:
        print(f"turn: open loop (no rt/lowstate): facing now {st['facing_deg']:+.1f} deg", flush=True)
    if log:
        with open(log, "w") as fh:
            json.dump({"target_deg": th, "stops": stops, "facing_deg": st["facing_deg"], "closed_loop": live,
                       "trace": {"columns": ["t_s", "facing_cmd_deg", "turned_deg"], "rows": trace}}, fh)
    return n


def posture(sock, plan, hz, odom, st, port, host, log=None):
    """``posture: squat``: IDEL_SQUAT at ``height_m`` for ``transition_s``, then a detached holder keeps it.
    ``posture: stand``: IDLE at the default height for ``transition_s``. Prints the measured pelvis height."""
    face = facing_vec(float(st.get("facing_deg") or 0.0))
    p = plan.get("posture", "stand")
    tr = float(plan.get("transition_s", 3.0))
    if p == "squat":
        h = min(0.8, max(0.2, float(plan["height_m"])))
        mode = int(plan.get("mode", 4))
        n = _send_for(sock, lambda t: planner_message(mode, [0.0, 0.0, 0.0], face, -1.0, h, rotate=False), tr, hz)
        st["posture"] = {"mode": mode, "height_m": h}
    else:
        h = -1.0
        n = _send_for(sock, lambda t: planner_message(0, [0.0, 0.0, 0.0], face, -1.0, -1.0, rotate=False), tr, hz)
        st["posture"] = None
    meas = odom.pelvis_height() if odom is not None and odom.wait() else None
    save_state(st)
    if p == "squat":
        sock.close(linger=0)
        cmd = [sys.executable, os.path.abspath(__file__), "hold", "--port", str(port), "--host", host,
               "--hold-max-s", str(float(plan.get("hold_max_s", 300.0))), "--connect-wait-s", "0"]
        logf = open(os.path.join(os.path.dirname(state_path()), "planner_hold.log"), "a")
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        st["holder_pid"] = proc.pid
        save_state(st)
    hs = f"{meas:.3f} m" if meas is not None else "not measured (no rt/lowstate)"
    print(f"posture: {p}{'' if h < 0 else f' to {h:.2f} m'}; pelvis height {hs}"
          f"{'; holder pid ' + str(st['holder_pid']) if st.get('holder_pid') else ''}", flush=True)
    if log:
        with open(log, "w") as fh:
            json.dump({"posture": p, "height_cmd_m": None if h < 0 else h, "pelvis_height_m": meas, "holder_pid": st.get("holder_pid")}, fh)
    return n


def hold(sock, st, hz, max_s):
    """Send the recorded posture until SIGTERM or ``max_s`` (then the planner returns to standing IDLE by itself)."""
    ps = st.get("posture") or {}
    if not ps:
        return 0
    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    face = facing_vec(float(st.get("facing_deg") or 0.0))
    msg = planner_message(int(ps.get("mode", 4)), [0.0, 0.0, 0.0], face, -1.0, float(ps["height_m"]), rotate=False)
    n, t0 = 0, time.monotonic()
    while not stop["now"] and time.monotonic() - t0 < max_s:
        sock.send(msg)
        n += 1
        time.sleep(1.0 / hz)
    if not stop["now"]:  # timed out on its own: the robot stands up; record that
        cur = load_state()
        if cur.get("holder_pid") == os.getpid():
            cur.update(holder_pid=None, posture=None)
            save_state(cur)
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["start", "walk", "idle", "stop", "release", "hold"])
    ap.add_argument("walk_json", nargs="*", help="walk: walk.json file(s) written by the planner, run in order")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5556)
    ap.add_argument("--connect-wait-s", type=float, default=1.5, help="let the deploy's subscriber connect first")
    ap.add_argument("--odom-iface", default=None, help="walk: closed loop on leg odometry from rt/lowstate on this interface")
    ap.add_argument("--odom-domain", type=int, default=0)
    ap.add_argument("--log", default=None, help="walk --odom-iface: write the odometry trace (JSON; one file per plan: _k suffix)")
    ap.add_argument("--hold-max-s", type=float, default=300.0, help="hold: stop sending (stand up) after this long")
    ap.add_argument("--stand-s", type=float, default=2.5, help="release: IDLE at the default height this long")
    a = ap.parse_args()
    import zmq

    st = load_state()
    if a.cmd == "hold":
        sock = zmq.Context.instance().socket(zmq.PUB)
        for i in range(40):  # the squat's own socket is still closing: retry for up to 2 s
            try:
                sock.bind(f"tcp://{a.host}:{a.port}")
                break
            except zmq.ZMQError:
                if i == 39:
                    raise
                time.sleep(0.05)
        print(f"hold: {st.get('posture')} for at most {a.hold_max_s:.0f} s (pid {os.getpid()})", flush=True)
        print(f"hold: sent {hold(sock, st, 20.0, a.hold_max_s)} planner messages", flush=True)
        sock.close(linger=0)
        return
    had_holder = stop_holder(st)
    if a.cmd == "start":
        st = {"facing_deg": 0.0, "posture": None, "holder_pid": None}
    save_state(st)
    FRAME["facing_deg"] = float(st.get("facing_deg") or 0.0)
    if a.cmd == "release" and not had_holder and not st.get("posture"):
        print("sonic_planner release: no posture held", flush=True)
        return

    plans = [json.load(open(p)) for p in a.walk_json]
    if a.cmd == "walk" and not plans:
        sys.exit("walk needs at least one walk.json")
    sock = zmq.Context.instance().socket(zmq.PUB)
    sock.setsockopt(zmq.LINGER, 1000)
    sock.bind(f"tcp://{a.host}:{a.port}")
    time.sleep(a.connect_wait_s)
    url = f"tcp://{a.host}:{a.port}"
    if a.cmd == "release":
        for _ in range(3):
            sock.send(command_message(planner=True))
            time.sleep(0.1)
        face = facing_vec(FRAME["facing_deg"])
        n = _send_for(sock, lambda t: planner_message(0, [0.0, 0.0, 0.0], face, -1.0, -1.0, rotate=False), a.stand_s, 20.0)
        st["posture"] = None
        save_state(st)
        print(f"sonic_planner release: holder stopped, standing ({n} messages)", flush=True)
    elif a.cmd in ("start", "idle", "stop"):
        msg = command_message(start=a.cmd == "start", stop=a.cmd == "stop", planner=True)
        for _ in range(3):
            sock.send(msg)
            time.sleep(0.1)
        if a.cmd == "idle":  # keep the robot's facing (the planner frame does not reset on a streamed motion)
            face = facing_vec(FRAME["facing_deg"])
            _send_for(sock, lambda t: planner_message(0, [0.0, 0.0, 0.0], face, -1.0, -1.0, rotate=False), 1.0, 20.0)
        print(f"sonic_planner {a.cmd} -> {url} (facing {FRAME['facing_deg']:+.1f} deg)", flush=True)
    else:
        for _ in range(3):  # planner mode (no-op if already in it)
            sock.send(command_message(planner=True))
            time.sleep(0.1)
        odom = LowStateOdometry(a.odom_iface, a.odom_domain) if a.odom_iface else None
        for k, p in enumerate(plans):
            kind = p.get("kind", "walk")
            hz = float(p.get("heartbeat_hz") or 20.0)
            log = None if not a.log else (a.log if len(plans) == 1 else a.log.replace(".json", f"_{k}.json"))
            if kind == "turn":
                print(f"sonic_planner turn: {float(p['turn_deg']):+.1f} deg from facing {FRAME['facing_deg']:+.1f} -> {url}", flush=True)
                print(f"sent {turn_in_place(sock, p, hz, odom, st, log)} planner messages", flush=True)
                FRAME["facing_deg"] = float(st["facing_deg"])
                continue
            if kind == "posture":
                print(f"sonic_planner posture: {p.get('posture')} -> {url}", flush=True)
                print(f"sent {posture(sock, p, hz, odom, st, a.port, a.host, log)} planner messages", flush=True)
                if st.get("holder_pid"):
                    return  # the socket now belongs to the holder; nothing may follow a squat in this call
                continue
            if st.get("posture"):
                st["posture"] = None
                save_state(st)
            if p.get("error") or not p.get("needed", True):
                print(f"sonic_planner walk: skipped ({p.get('error') or 'not needed'})", flush=True)
                continue
            d = p["displacement_m"]
            segs = p["segments"]
            if odom is not None and p.get("closed_loop"):
                print(f"sonic_planner walk: {p['distance_m']:.2f} m ({d[0]:+.2f}, {d[1]:+.2f}), closed loop (leg odometry on "
                      f"{a.odom_iface}, max {p['closed_loop']['max_s']:.1f} s) -> {url}", flush=True)
                print(f"sent {walk_closed_loop(sock, p, hz, odom, log)} planner messages; IDLE", flush=True)
                continue
            print(f"sonic_planner walk: {p['distance_m']:.2f} m ({d[0]:+.2f}, {d[1]:+.2f}) in {segs[0]['duration_s']:.1f} s"
                  f" + {sum(s['duration_s'] for s in segs[1:]):.1f} s settle -> {url}", flush=True)
            print(f"sent {send_walk(sock, p, hz)} planner messages; IDLE", flush=True)
    time.sleep(0.3)
    sock.close()


if __name__ == "__main__":
    main()
