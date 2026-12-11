#!/usr/bin/env python3
"""READ-ONLY: stream the G1's rt/lowstate as one JSON line per sample on stdout, for the task loop's state reader and
runtime monitors (``src/agentic_humanoids/real/lowstate_stream.py`` reads it over the run's ssh link).

Publishes nothing (no lowcmd). It stops when stdout closes (the ssh session ends) or after ``--max-s``.

Usage:  CYCLONEDDS_HOME=<cyclonedds> <robot_sim_python> lowstate_stream.py <iface> [--hz 25] [--max-s 3600]
Output: the line ``AH_LS_READY`` once subscribed, then one line per sample:
  AH_LS {"t": 1765400000.123, "tick": 123456, "q": [29 rad], "dq": [29 rad/s], "tau": [29 Nm],
         "imu_quat_wxyz": [4], "imu_rpy": [3 rad]}
  ``t`` is the robot's wall clock (the reader stamps arrival with its own clock; it does not trust this one).
  If no message arrives for 1 s: ``AH_LS_WAIT no rt/lowstate for 1.0 s`` (once per second).
"""
import argparse
import json
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("iface")
    ap.add_argument("--hz", type=float, default=25.0)
    ap.add_argument("--max-s", type=float, default=3600.0)
    a = ap.parse_args()
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    ChannelFactoryInitialize(0, a.iface)
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init()
    print("AH_LS_READY", flush=True)
    period = 1.0 / max(1.0, a.hz)
    t_end = time.time() + a.max_s
    last_msg = time.time()
    r = lambda v, n=4: [round(float(x), n) for x in v]  # noqa: E731
    try:
        while time.time() < t_end:
            t0 = time.time()
            msg = sub.Read(0.2)
            if msg is None:
                if time.time() - last_msg >= 1.0:
                    print(f"AH_LS_WAIT no rt/lowstate for {time.time() - last_msg:.1f} s", flush=True)
                    last_msg = time.time()
                continue
            last_msg = time.time()
            ms = msg.motor_state
            d = {"t": round(time.time(), 3), "tick": int(getattr(msg, "tick", 0)),
                 "q": r(ms[i].q for i in range(29)), "dq": r((ms[i].dq for i in range(29)), 3),
                 "tau": r((ms[i].tau_est for i in range(29)), 2),
                 "imu_quat_wxyz": r(msg.imu_state.quaternion, 5), "imu_rpy": r(msg.imu_state.rpy, 5)}
            print("AH_LS " + json.dumps(d, separators=(",", ":")), flush=True)
            time.sleep(max(0.0, period - (time.time() - t0)))
    except (BrokenPipeError, KeyboardInterrupt):
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
