#!/usr/bin/env python3
"""Stream one exported reference folder into a RUNNING gear_sonic_deploy (started with --input-type zmq).

The robot stands under SONIC ("]"), the press is planned while it stands, and this script sends the planned motion
to the running controller, which plays it from the stand: no restart. In the controller terminal press Enter first
(ZMQ streaming mode on; the robot keeps standing), then run this; the motion starts as soon as it arrives, and at its
end the controller holds the last frame (the standing pose). Enter again returns to the loaded motions.

Wire format: gear_sonic_deploy's packed message (zmq_packed_message_subscriber.hpp), protocol v1: one message with
all frames: joint_pos / joint_vel (N, 29) f32 in the CSV's (IsaacLab) order, body_quat (N, 1, 4) root wxyz f64,
frame_index (N,) i64, catch_up False. The deploy SUB-connects to tcp://<host>:<port>; this script binds it.

With --manager (controller started with --input-type zmq_manager, run_real.sh WALK=1) it first sends the 'command'
topic with planner=0, which switches that controller from its walking planner to streamed-motion mode.

With --hands FILE (a pick's hand_schedule.json) the hands act during the motion: see hand_run.py, next to this file.

With --servo FILE (the press's servo.json, written at plan time) the reach servo (reach_servo.py, next to this file)
measures the hand from rt/lowstate while the motion holds it at the standoff point and re-sends the rest of the
motion corrected; it needs unitree_sdk2py (run with the SDK python + CYCLONEDDS_HOME, --servo-iface <robot iface>).
A servo that cannot measure sends nothing: the planned motion plays on unchanged.

Needs numpy + pyzmq (the Orin's system python3 has both). Usage:
  python3 stream_motion.py <deploy>/reference/ah_<run>/<motion> [--port 5556] [--topic pose] [--manager]
Sample output:
  stream_motion: press_stand, 1420 frames (28.4 s at 50 Hz) -> tcp://127.0.0.1:5556 topic 'pose'
  sent (375 KB); the controller plays it now
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HEADER_SIZE = 1280


def load_reference(d):
    """Arrays of a reference folder (joint_pos.csv, joint_vel.csv, body_quat.csv as written by the exporter)."""
    rd = lambda n: np.atleast_2d(np.loadtxt(os.path.join(d, n), delimiter=",", skiprows=1))
    jp, jv, bq = rd("joint_pos.csv"), rd("joint_vel.csv"), rd("body_quat.csv")
    if jp.shape[1] != 29 or jv.shape != jp.shape or len(bq) != len(jp):
        sys.exit(f"{d}: unexpected shapes joint_pos {jp.shape} joint_vel {jv.shape} body_quat {bq.shape}")
    return jp.astype(np.float32), jv.astype(np.float32), bq[:, :4].reshape(-1, 1, 4).astype(np.float64)


def pack(fields, topic):
    """[topic][1280-byte JSON header][fields back to back], as upstream's pack_pose_message (version 1)."""
    names = {np.dtype(np.float32): "f32", np.dtype(np.float64): "f64", np.dtype(np.int64): "i64", np.dtype(bool): "bool",
             np.dtype(np.int32): "i32", np.dtype(np.uint8): "u8"}
    head = {"v": 1, "endian": "le", "count": 1,
            "fields": [{"name": k, "dtype": names[v.dtype], "shape": list(v.shape)} for k, v in fields.items()]}
    h = json.dumps(head, separators=(",", ":")).encode()
    if len(h) > HEADER_SIZE:
        sys.exit("header too large")
    return topic.encode() + h.ljust(HEADER_SIZE, b"\x00") + b"".join(np.ascontiguousarray(v).tobytes() for v in fields.values())


def command_message(start=False, stop=False, planner=True):
    """zmq_manager 'command' topic: start / stop control, planner (1) or streamed-motion (0) mode."""
    u8 = lambda v: np.array([1 if v else 0], np.uint8)
    return pack({"start": u8(start), "stop": u8(stop), "planner": u8(planner)}, "command")


def pose_message(motion_dir, topic="pose"):
    """One packed 'pose' message with every frame of a reference folder; returns (message, n_frames)."""
    jp, jv, bq = load_reference(motion_dir)
    n = len(jp)
    return pack({"joint_pos": jp, "joint_vel": jv, "body_quat": bq, "frame_index": np.arange(n, dtype=np.int64),
                 "catch_up": np.array([False])}, topic), n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("motion_dir", help="reference/ah_<run>/<motion> (the folder with joint_pos.csv)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5556)
    ap.add_argument("--topic", default="pose")
    ap.add_argument("--connect-wait-s", type=float, default=1.5, help="let the deploy's subscriber connect first")
    ap.add_argument("--manager", action="store_true",
                    help="controller runs --input-type zmq_manager (WALK=1): switch it to streamed-motion mode first")
    # --hands (a pick): the hand actions of hand_schedule.json, timed from the send; all of it is in hand_run.py
    ap.add_argument("--hands", metavar="FILE", help="hand_schedule.json of a pick: fire its hand actions during the motion")
    ap.add_argument("--hand-out", metavar="DIR", help="folder for hand_log.jsonl and hand_result.json (default: next to FILE)")
    ap.add_argument("--hand-tool", metavar="PATH", help="hand tool (default: inspire_hand.py next to this script)")
    ap.add_argument("--hand-config", metavar="PATH", help="hand config (default: gripper.json next to this script, if there)")
    ap.add_argument("--hand-t0-offset", type=float, default=0.0, metavar="S",
                    help="seconds added to the send time to get the hands' time zero")
    ap.add_argument("--servo", metavar="FILE", help="servo.json of a press: correct the reach from rt/lowstate (reach_servo.py)")
    ap.add_argument("--servo-iface", default="lo", help="network interface for rt/lowstate (robot: its DDS interface)")
    ap.add_argument("--servo-log", metavar="FILE", help="servo log JSON (default: servo_log.json next to FILE)")
    ap.add_argument("--servo-measure-only", action="store_true", help="measure and log the hand error, send no correction")
    a = ap.parse_args()
    import zmq

    msg, n = pose_message(a.motion_dir, a.topic)
    print(f"stream_motion: {os.path.basename(os.path.normpath(a.motion_dir))}, {n} frames ({n / 50:.1f} s at 50 Hz) "
          f"-> tcp://{a.host}:{a.port} topic '{a.topic}'", flush=True)
    hands = None
    if a.hands:  # exits 3 here, before anything is sent, if the hands cannot do their part
        import hand_run
        hands = hand_run.prepare(a, n)
    servo = None
    if a.servo:
        with open(a.servo) as f:
            spec = json.load(f)
        if spec.get("enabled"):
            import reach_servo

            jp, jv, bq = load_reference(a.motion_dir)
            spec["topic"] = a.topic
            spec["measure_only"] = bool(a.servo_measure_only)
            try:
                low = reach_servo.LowState(a.servo_iface)
            except Exception as ex:  # no SDK / DDS: the motion plays uncorrected
                print(f"reach_servo: no rt/lowstate ({ex}); the motion plays uncorrected", flush=True)
                low = None
            servo = (reach_servo, reach_servo.prepare({"joint_pos": jp, "joint_vel": jv, "body_quat": bq}, spec), low,
                     a.servo_log or os.path.join(os.path.dirname(os.path.abspath(a.servo)), "servo_log.json"))
        else:
            print(f"reach_servo: off ({spec.get('reason')})", flush=True)
    sock = zmq.Context.instance().socket(zmq.PUB)
    sock.setsockopt(zmq.LINGER, 2000)
    sock.bind(f"tcp://{a.host}:{a.port}")
    time.sleep(a.connect_wait_s)
    if a.manager:  # mode switch: safety reset + ZMQ streaming on; then the pose message starts the motion
        for _ in range(3):
            sock.send(command_message(planner=False))
            time.sleep(0.1)
        time.sleep(0.5)
    sock.send(msg)
    if hands:
        hands.start(time.time())
    t_send = time.time()
    print(f"sent ({len(msg) // 1000} KB); the controller plays it now (if ZMQ streaming mode is on: Enter)", flush=True)
    if servo:
        mod, ctx, low, log = servo
        try:
            mod.run(sock, pack, ctx, t_send, low, log)
        except Exception as ex:  # never take the motion down with it: the original keeps playing
            print(f"reach_servo: failed ({type(ex).__name__}: {ex}); the motion plays uncorrected", flush=True)
    time.sleep(1.0)
    sock.close()
    if hands:  # exit 4: the motion was sent, the hand tool failed
        sys.exit(hands.finish())


if __name__ == "__main__":
    main()
