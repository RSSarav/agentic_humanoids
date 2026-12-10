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
                     With --upper-body pose.json: the arms are ramped from "start" to "push" while standing, held
                     "hold_s", kept there through the walk (planner message field upper_body_position: SONIC walks
                     the legs, the arms hold the pose; real.push_chair), then ramped back and released.
  idle               back to planner mode (standing IDLE) after a streamed motion
  stop               stop control (the controller's soft stop / damping, as its O key)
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
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stream_motion import command_message, pack  # noqa: E402  (same folder on the robot: ah_tools/)


UPPER = {"q": None}  # set by --upper-body: 17 upper-body joint targets sent with every planner message


def planner_message(mode, movement, facing, speed=-1.0, height=-1.0):
    """zmq_manager 'planner' topic: LocomotionMode, movement / facing direction (planner frame), speed, height
    (+ upper_body_position, 17 joints, while UPPER["q"] is set)."""
    f = lambda v, n: np.asarray(v, np.float32).reshape(n)
    fields = {"mode": np.array([int(mode)], np.int32), "movement": f(movement, 3), "facing": f(facing, 3),
              "speed": f([speed], 1), "height": f([height], 1)}
    if UPPER["q"] is not None:
        fields["upper_body_position"] = f(UPPER["q"], 17)
    return pack(fields, "planner")


def ramp_upper(sock, a, b, seconds, hz, facing=(1.0, 0.0, 0.0)):
    """Standing (IDLE), move the upper-body target from ``a`` to ``b`` (17 values) over ``seconds`` (smoothstep)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n, t0 = 0, time.monotonic()
    while True:
        s = min(1.0, (time.monotonic() - t0) / max(seconds, 1e-3))
        UPPER["q"] = a + (b - a) * (s * s * (3 - 2 * s))
        sock.send(planner_message(0, [0.0, 0.0, 0.0], list(facing), -1.0))
        n += 1
        if s >= 1.0:
            return n
        time.sleep(1.0 / hz)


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


def joint_offsets() -> np.ndarray:
    """Encoder zero corrections (29 rad, MuJoCo order; raw reading - true angle) the controller also applies:
    ``$AH_JOINT_OFFSETS``, else ``AH_JOINT_OFFSETS=`` in ``encoder_offsets.env`` one folder up (the robot's
    AH_ROBOT_DIR, written by g1_task.sh setup), else zeros. Example: ``joint_offsets().shape`` -> ``(29,)``."""
    v = os.environ.get("AH_JOINT_OFFSETS")
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "encoder_offsets.env")
    if v is None and os.path.exists(p):
        for line in open(p):
            if line.startswith("AH_JOINT_OFFSETS="):
                v = line.split("=", 1)[1].strip()
    o = np.array([float(x) for x in (v or "").replace(",", " ").split()]) if v else np.zeros(29)
    return o if o.shape == (29,) and np.all(np.abs(o) < 0.2) else np.zeros(29)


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
        self.odo = LegOdometry(switch_margin_m)
        self.q_off = joint_offsets()
        ChannelFactoryInitialize(domain, iface)
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self._on_state, 10)

    def _on_state(self, msg):
        q = [msg.motor_state[i].q for i in range(12)] + [0.0] * 17
        quat = list(msg.imu_state.quaternion)
        with self.lock:
            self._xy = self.odo.update(np.asarray(q, float) - self.q_off, quat)
            self.n += 1

    def reset(self, switch_margin_m):
        with self.lock:
            self.odo = type(self.odo)(switch_margin_m)
            self.n = 0

    def xy(self):
        with self.lock:
            return np.array(self._xy, float), self.n, self.odo.switches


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
    t0, hist, n = time.monotonic(), [], 0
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
            return "reached", n
        sock.send(planner_message(seg["mode"], [move[0], move[1], 0.0], seg["facing"], cmd))
        n += 1
        time.sleep(1.0 / hz)
    return "timeout", n


def _idle(sock, facing, seconds, hz):
    msg, n, t_end = planner_message(0, [0.0, 0.0, 0.0], facing, -1.0), 0, time.monotonic() + seconds
    while time.monotonic() < t_end:
        sock.send(msg)
        n += 1
        time.sleep(1.0 / hz)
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
    trace, stops, n, t00 = [], [], 0, time.monotonic()
    why, k = _drive(sock, seg, hz, odom, np.zeros(2), target, cl, float(seg["speed"]), float(cl.get("max_s", 6.0)), trace, t00)
    n += k
    for c in range(int(cl.get("max_corrections", 0)) + 1):
        n += _idle(sock, settle["facing"], float(cl.get("correct_settle_s", 1.0)), hz)
        est = odom.xy()[0]
        stops.append({"after": "walk" if c == 0 else f"correction {c}", "xy_m": [round(float(x), 4) for x in est], "why": why})
        print(f"odometry: {stops[-1]['after']} -> at ({est[0]:+.2f}, {est[1]:+.2f}) of ({target[0]:+.2f}, {target[1]:+.2f}) ({why})",
              flush=True)
        off = float(np.linalg.norm(target - est))
        if off <= float(cl.get("correct_tol_m", 0.04)) or c == int(cl.get("max_corrections", 0)):
            break
        slow = float(cl.get("speed_min_m_s", 0.12))
        why, k = _drive(sock, seg, hz, odom, est, target, {**cl, "brake_s": cl.get("brake_s", 0.0) * 0.5}, slow,
                        max(2.0, 3.0 * off / slow), trace, t00)  # fmt: skip
        n += k
    n += _idle(sock, settle["facing"], float(settle["duration_s"]), hz)
    end_xy, _, steps = odom.xy()
    print(f"odometry: final ({end_xy[0]:+.2f}, {end_xy[1]:+.2f}) for target ({target[0]:+.2f}, {target[1]:+.2f}), "
          f"error {np.linalg.norm(target - end_xy):.3f} m, {len(stops) - 1} correction(s), {steps} steps", flush=True)
    if log:
        with open(log, "w") as f:
            json.dump({"target_m": target.tolist(), "stops": stops, "after_settle_m": end_xy.tolist(),
                       "stop_reason": stops[0]["why"] if stops else why, "corrections": len(stops) - 1, "steps": steps,
                       "trace": {"columns": ["t_s", "x_m", "y_m", "speed_cmd", "speed_meas"], "rows": trace}}, f)
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["start", "walk", "idle", "stop"])
    ap.add_argument("walk_json", nargs="*", help="walk: walk.json file(s) written by the planner, run in order")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5556)
    ap.add_argument("--connect-wait-s", type=float, default=1.5, help="let the deploy's subscriber connect first")
    ap.add_argument("--odom-iface", default=None, help="walk: closed loop on leg odometry from rt/lowstate on this interface")
    ap.add_argument("--odom-domain", type=int, default=0)
    ap.add_argument("--log", default=None, help="walk --odom-iface: write the odometry trace (JSON; one file per plan: _k suffix)")
    ap.add_argument("--upper-body", default=None, help="walk: hold this arm pose during the walk (JSON: start, push, ramp_s, hold_s)")
    a = ap.parse_args()
    import zmq

    plans = [json.load(open(p)) for p in a.walk_json]
    if a.cmd == "walk" and not plans:
        sys.exit("walk needs at least one walk.json")
    sock = zmq.Context.instance().socket(zmq.PUB)
    sock.setsockopt(zmq.LINGER, 1000)
    sock.bind(f"tcp://{a.host}:{a.port}")
    time.sleep(a.connect_wait_s)
    url = f"tcp://{a.host}:{a.port}"
    if a.cmd in ("start", "idle", "stop"):
        msg = command_message(start=a.cmd == "start", stop=a.cmd == "stop", planner=True)
        for _ in range(3):
            sock.send(msg)
            time.sleep(0.1)
        print(f"sonic_planner {a.cmd} -> {url}", flush=True)
    else:
        for _ in range(3):  # planner mode (no-op if already in it)
            sock.send(command_message(planner=True))
            time.sleep(0.1)
        odom = LowStateOdometry(a.odom_iface, a.odom_domain) if a.odom_iface else None
        ub = json.load(open(a.upper_body)) if a.upper_body else None
        try:
            if ub:
                print(f"arms: to the push pose in {ub['ramp_s']:.1f} s, hold {ub['hold_s']:.1f} s", flush=True)
                ramp_upper(sock, ub["start"], ub["push"], float(ub["ramp_s"]), 50.0)
                ramp_upper(sock, ub["push"], ub["push"], float(ub["hold_s"]), 50.0)
            for k, p in enumerate(plans):
                if p.get("error") or not p.get("needed", True):
                    print(f"sonic_planner walk: skipped ({p.get('error') or 'not needed'})", flush=True)
                    continue
                d = p["displacement_m"]
                segs = p["segments"]
                hz = float(p.get("heartbeat_hz") or 20.0)
                if odom is not None and p.get("closed_loop"):
                    print(f"sonic_planner walk: {p['distance_m']:.2f} m ({d[0]:+.2f}, {d[1]:+.2f}), closed loop (leg odometry on "
                          f"{a.odom_iface}, max {p['closed_loop']['max_s']:.1f} s) -> {url}", flush=True)
                    log = None if not a.log else (a.log if len(plans) == 1 else a.log.replace(".json", f"_{k}.json"))
                    print(f"sent {walk_closed_loop(sock, p, hz, odom, log)} planner messages; IDLE", flush=True)
                    continue
                print(f"sonic_planner walk: {p['distance_m']:.2f} m ({d[0]:+.2f}, {d[1]:+.2f}) in {segs[0]['duration_s']:.1f} s"
                      f" + {sum(s['duration_s'] for s in segs[1:]):.1f} s settle -> {url}", flush=True)
                print(f"sent {send_walk(sock, p, hz)} planner messages; IDLE", flush=True)
        finally:
            if ub:  # also after an error or Ctrl-C: arms back down, then release
                print(f"arms: back to standing in {ub['ramp_s']:.1f} s", flush=True)
                ramp_upper(sock, UPPER["q"] if UPPER["q"] is not None else ub["push"], ub["start"], float(ub["ramp_s"]), 50.0)
                UPPER["q"] = None  # release: planner messages without upper_body_position
                for _ in range(10):
                    sock.send(planner_message(0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], -1.0))
                    time.sleep(0.05)
    time.sleep(0.3)
    sock.close()


if __name__ == "__main__":
    main()
