#!/usr/bin/env python3
"""READ-ONLY: average the G1's rt/lowstate for a moment and save joint angles + pelvis IMU quaternion.

Publishes nothing (no lowcmd). Runs on the robot with the python that has unitree_sdk2py + cyclonedds.

Usage:  CYCLONEDDS_HOME=<cyclonedds> <robot_sim_python> capture_lowstate.py <iface> <out.npz> [--seconds 0.5]
Output: <out.npz> with q (29, motor = MuJoCo order, rad, raw encoder readings), dq (29), tau (29, tau_est, Nm),
imu_quat_wxyz (4), imu_rpy (3), n_samples, stamp.
Sample output:
  lowstate: 25 samples over 0.50 s; knees L 0.42 R 0.42 rad; IMU roll +0.8 pitch -2.1 deg -> logs/ah_capture/x/lowstate.npz
"""
import argparse
import sys
import time

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("iface")
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=0.5)
    a = ap.parse_args()
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    ChannelFactoryInitialize(0, a.iface)
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init()
    qs, dqs, taus, quats, rpys = [], [], [], [], []
    t0 = time.time()
    while time.time() - t0 < a.seconds + 5.0:
        msg = sub.Read(0.5)
        if msg is None:
            continue
        qs.append([msg.motor_state[i].q for i in range(29)])
        dqs.append([msg.motor_state[i].dq for i in range(29)])
        taus.append([msg.motor_state[i].tau_est for i in range(29)])
        quats.append(list(msg.imu_state.quaternion))  # wxyz
        rpys.append(list(msg.imu_state.rpy))
        if qs and time.time() - t0 >= a.seconds and len(qs) >= 5:
            break
        time.sleep(0.02)
    if not qs:
        print("no rt/lowstate received (robot on, network up, interface right?)", file=sys.stderr)
        return 1
    q, dq = np.mean(qs, 0), np.mean(dqs, 0)
    quat = np.mean(np.array(quats) * np.sign(np.array(quats)[:, :1] + 1e-12), 0)
    quat /= np.linalg.norm(quat)
    rpy = np.degrees(np.mean(rpys, 0))
    if np.abs(np.array(qs) - q).max() > 0.05:
        print("warning: joints moved by more than 0.05 rad during the capture; keep the robot still", file=sys.stderr)
    np.savez(a.out, q=q, dq=dq, tau=np.mean(taus, 0), imu_quat_wxyz=quat, imu_rpy=np.radians(rpy), n_samples=len(qs),
             stamp=time.strftime("%Y%m%d_%H%M%S"))
    print(f"lowstate: {len(qs)} samples over {time.time() - t0:.2f} s; knees L {q[3]:.2f} R {q[9]:.2f} rad; "
          f"IMU roll {rpy[0]:+.1f} pitch {rpy[1]:+.1f} deg -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
