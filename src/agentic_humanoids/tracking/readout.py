"""Per-step state readout for :class:`~agentic_humanoids.tracking.sonic_tracker.SonicTracker` (issue 056).

:class:`StateReader` gathers everything a telemetry row needs from the live Isaac Lab objects in **one** GPU->CPU
copy per control step and returns plain numpy (MuJoCo joint order, env-local positions, wxyz):

* robot and reference joints / joint velocities, the 14 tracked bodies (SONIC's motion command), root pose and
  velocity, the reference cursor;
* ``rubber_hand`` palm points of robot and reference (wrist_yaw_link + :data:`telemetry.RUBBER_HAND_OFFSET`);
* net contact forces on both feet (ankle_roll links) and both hands (wrist_yaw links, which carry the merged Dex3
  hand) from SONIC's ``contact_forces`` sensor, and the derived contact flags;
* scene runs: button travel / velocity / pose; with the cap contact sensor (``sim.cap_contact``) the hand / total /
  non-hand contact force on the cap and the normal force per Dex3 link (``cap_*`` keys, a second small read);
  extra props: root pose of each.

It only reads attributes, so it is unit-tested with CPU tensors standing in for the Isaac objects.

Example (CPU, fake Isaac objects; see ``tests/unit/test_tracking_runtime.py``)::

    r = StateReader(mc, robot, contact_sensor, origin=np.zeros(3), il2mj=np.arange(29), body_names=names)
    snap = r.snapshot()
    snap["robot_q"].shape, snap["foot_contact"].tolist()          # ((29,), [True, True])
"""

from __future__ import annotations

import numpy as np

from agentic_humanoids.tracking.telemetry import hand_points

#: bodies whose net contact force is recorded: [left foot, right foot, left hand, right hand]
CONTACT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link")


class StateReader:
    """Build telemetry snapshots for env 0.

    Args:
        mc: SONIC's motion command (``env.motion_command``).
        robot: the robot ``Articulation``.
        contact_sensor: SONIC's ``contact_forces`` ``ContactSensor`` or ``None`` (contacts then read as 0).
        origin: (3,) env-0 origin in the world (subtracted from every position).
        il2mj: index array, ``q_mj = q_il[il2mj]`` (over the first 29 Isaac Lab joints = the body joints; with the
            articulated Dex3 hands the 14 finger joints follow them and are not read here).
        body_names: the 14 tracked body names (SONIC command order).
        button: ``sim.scene_builder.ButtonSceneHandle`` or ``None``.
        props: list of ``(name, RigidObject)``.
        contact_threshold_n: force (N) above which a contact flag is set.

    Example (fake objects)::

        StateReader(mc, robot, None, np.zeros(3), np.arange(29), names).contact_names     # ['left_ankle_roll_link', ...]
    """

    def __init__(self, mc, robot, contact_sensor, origin: np.ndarray, il2mj: np.ndarray, body_names: list[str],
                 button=None, props: list | None = None, contact_threshold_n: float = 1.0):
        self.mc, self.robot, self.button = mc, robot, button
        self.props = list(props or [])
        self.origin = np.asarray(origin, np.float64)
        self.il2mj = np.asarray(il2mj)
        self.body_names = list(body_names)
        self.threshold = float(contact_threshold_n)
        self.contact_sensor = contact_sensor
        self.contact_idx: list[int] | None = None
        self.contact_names = list(CONTACT_BODIES)
        if contact_sensor is not None:
            names = [str(n) for n in contact_sensor.body_names]
            if all(n in names for n in CONTACT_BODIES):
                self.contact_idx = [names.index(n) for n in CONTACT_BODIES]

    @property
    def prop_names(self) -> list[str]:
        """Names of the recorded props.

        Example (fake objects)::

            StateReader(..., props=[("box", box_obj)]).prop_names      # ['box']
        """
        return [n for n, _ in self.props]

    def snapshot(self) -> dict:
        """One GPU->CPU transfer of the current state of env 0, as numpy.

        Returns:
            dict ``robot_q, ref_q, robot_qd (29)``, ``ref_body_pos, robot_body_pos (14,3)``,
            ``ref_body_quat, robot_body_quat (14,4)``, ``robot_root_pos, robot_root_quat, robot_root_linvel,
            robot_root_angvel``, ``ref_idx``, ``right_hand_pos, left_hand_pos, ref_right_hand_pos, ref_left_hand_pos (3)``,
            ``foot_contact, hand_contact (2 bool)``, ``foot_contact_force_n, hand_contact_force_n (2)`` and, when present,
            ``button_travel, button_vel (float)``, ``button_pose (7)``, ``prop_pose (P,7)``, and with the cap contact
            sensor ``cap_hand_force_n (2)``, ``cap_total_force_n``, ``cap_non_hand_force_n``, ``cap_non_hand_push_n``
            (float), ``cap_link_force_n (18)``.

        Example (fake objects)::

            snap = reader.snapshot(); snap["robot_body_pos"].shape, snap["hand_contact"].dtype     # ((14, 3), dtype('bool'))
        """
        import torch

        mc, d = self.mc, self.robot.data
        nb = len(self.body_names)
        parts = [
            mc.robot_joint_pos[0, :29], mc.joint_pos[0], mc.robot_joint_vel[0, :29],
            mc.body_pos_w[0], mc.robot_body_pos_w[0], mc.body_quat_w[0], mc.robot_body_quat_w[0],
            d.root_pos_w[0], d.root_quat_w[0], d.root_lin_vel_w[0], d.root_ang_vel_w[0],
            (mc.motion_start_time_steps + mc.time_steps)[:1],
        ]
        sizes = [29, 29, 29, nb * 3, nb * 3, nb * 4, nb * 4, 3, 4, 3, 3, 1]
        if self.contact_idx is not None:
            parts.append(self.contact_sensor.data.net_forces_w[0, self.contact_idx])
            sizes.append(12)
        if self.button is not None:
            art, j = self.button.art, self.button.joint_idx
            parts += [art.data.joint_pos[0, j:j + 1], art.data.joint_vel[0, j:j + 1], art.data.root_pos_w[0],
                      art.data.root_quat_w[0]]
            sizes += [1, 1, 3, 4]
        for _, obj in self.props:
            parts.append(obj.data.root_state_w[0, :7])
            sizes.append(7)
        flat = torch.cat([p.reshape(-1).double() for p in parts]).cpu().numpy()
        out, i = [], 0
        for s in sizes:
            out.append(flat[i:i + s])
            i += s
        il2mj, o = self.il2mj, self.origin
        snap = {
            "robot_q": out[0][il2mj], "ref_q": out[1][il2mj], "robot_qd": out[2][il2mj],
            "ref_body_pos": out[3].reshape(nb, 3) - o, "robot_body_pos": out[4].reshape(nb, 3) - o,
            "ref_body_quat": out[5].reshape(nb, 4), "robot_body_quat": out[6].reshape(nb, 4),
            "robot_root_pos": out[7] - o, "robot_root_quat": out[8], "robot_root_linvel": out[9],
            "robot_root_angvel": out[10], "ref_idx": int(round(out[11][0])),
        }
        k = 12
        hp = hand_points(snap["robot_body_pos"], snap["robot_body_quat"], self.body_names)
        rp = hand_points(snap["ref_body_pos"], snap["ref_body_quat"], self.body_names)
        snap.update(right_hand_pos=hp["right"], left_hand_pos=hp["left"], ref_right_hand_pos=rp["right"],
                    ref_left_hand_pos=rp["left"])
        if self.contact_idx is not None:
            f = np.linalg.norm(out[k].reshape(4, 3), axis=1)
            k += 1
        else:
            f = np.zeros(4)
        snap.update(foot_contact_force_n=f[:2], hand_contact_force_n=f[2:], foot_contact=f[:2] > self.threshold,
                    hand_contact=f[2:] > self.threshold)
        if self.button is not None:
            snap["button_travel"] = float(out[k][0])
            snap["button_vel"] = float(out[k + 1][0])
            snap["button_pose"] = np.concatenate([out[k + 2] - o, out[k + 3]])
            k += 4
            if getattr(self.button, "has_contact_sensor", False):  # cap contact sensor (sim.cap_contact), env 0
                snap.update({n: v[0] for n, v in self.button.cap_contact_arrays([0]).items()})
        if self.props:
            snap["prop_pose"] = np.stack([np.concatenate([out[k + j][:3] - o, out[k + j][3:7]])
                                          for j in range(len(self.props))])
        return snap
