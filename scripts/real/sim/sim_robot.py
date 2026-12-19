"""Sim robot: a MuJoCo G1 with Inspire hands, a head D435 and a box, answering every robot endpoint the real UI uses.

The real-robot UI (``python -m agentic_humanoids.ui --real``, ``scripts/real/ui_run.py``, the task loop) runs unchanged
against this process; only the hosts profile differs (``configs/real/hosts.sim.env``, made by
``scripts/real/sim/sim_ui.sh``). What it serves, all on this computer:

* **DDS on ``--interface`` (lo)**: ``rt/lowstate`` / ``rt/odostate`` / ``rt/secondary_imu`` out, ``rt/lowcmd`` in,
  through gear_sonic's ``UnitreeSdk2Bridge`` (the same bridge as SONIC's sim2sim). Body PD exactly as gear_sonic's
  ``base_sim``: ``tau = tau_ff + kp (q* - q) + kd (dq* - dq)``, clipped to the motor limits, every physics step;
  state published every ``--control-dt`` (0.005 s, as SONIC's sim). The x86 ``g1_deploy_onnx_ref`` (started by the
  UI's Init through ``run_real_sim.sh``) is the controller.
* **Inspire hands, Modbus TCP** on ``127.0.0.1:--hand-ports`` (left, right): the real register map
  (``scripts/real/robot/inspire_hand_sim.py`` framing) over :class:`agentic_humanoids.sim.inspire_sim_hand.SimInspireHand`
  (speed-paced ``angle_set``, ``angle_act`` measured from the finger joints, ``force_act`` from MuJoCo contact forces
  on each finger's links). Physics grasp: the box is held by finger contact and friction, never welded.
* **Head camera**, ``rs_stream_server.py`` protocol on ``127.0.0.1:--cam-port`` (JSON intrinsics header, then JPEG +
  aligned 16-bit depth PNG per frame), rendered at ``--cam-hz`` from the ``head_d435`` camera of the scene on a
  copy of the physics state in a separate RENDER PROCESS (measured: as a thread, MuJoCo rendering + JPEG / PNG
  encoding under the GIL stalled the 200 Hz physics loop enough that the robot fell ~1 s after the gantry let go; with
  the camera at 1 Hz, or in its own process, it stands).
* **Scene camera** (``--scene-cam-port``, the UI's "Scene camera (sim)" panel): a tracking three-quarter view of the
  robot and the box (``scene_camera.py``, ``configs/real/sim_robot.yaml``), rendered in a second render process and
  served with the same protocol (JPEG, empty depth); measured rtf 1.00 with it (``README.md``).
* **Standing hold**: until the deploy's first ``rt/lowcmd`` (and whenever it stops for ``--cmd-timeout-s``) the joints
  hold the standing pose with gear_sonic's ``MOTOR_KP`` / ``MOTOR_KD`` (the robot is never left limp, its torso would
  fold over the waist limits and the deploy's INIT ramp cannot lift it back).
* **Gantry** (gear_sonic's ``ElasticBand`` on the ``pelvis``, as its sim with ``enable_waist``): holds the robot standing-height while nothing controls
  it; released (gains faded over ``--release-ramp-s``) ``--release-delay-s`` after the planner's ``start`` command
  (seen by subscribing to the deploy's ZMQ port); re-attached at standing height when the legs go to damping (a soft
  stop: every leg kp = 0), when ``rt/lowcmd`` stops for ``--cmd-timeout-s``, or when the pelvis falls below
  ``--catch-z`` (a fall). As the lab's gantry, it never moves the robot while the policy has it.
  ``--gantry-slack-m S`` (> 0) never releases: at ``start`` the band becomes a slack rope (``band=rope``): no torque,
  a horizontal tether to the anchor, an upward pull only while ``torso_link`` hangs more than S below its standing height, like the
  real robot's gantry with a slack rope. Measured (band on torso_link then): the stiff band's torso-level spring (1000 N m/rad) fights the policy
  from its first tick (first actions already ~2.8 on the waist pitch), so the robot thrashed and fell at release.

Ground truth for the record (no video): ``--record run.npz`` keeps qpos at ``--record-hz`` (``scripts/real/sim/
replay_viewer.py`` format, marks from ``<record>.marks``); every ``<name>.req`` file dropped in ``--shot-dir`` is
answered with ``<name>_mujoco.png`` (a third-person view beside the head camera's) within ~0.2 s.

Run with gear_sonic's sim interpreter (unitree_sdk2py + cyclonedds + MuJoCo + pyzmq), the scene from
``python -m agentic_humanoids.sim.sim_robot_scene``::

    MUJOCO_GL=egl $AH_SIM_PY scripts/real/sim/sim_robot.py --scene assets/sim_robot/<hash>/scene.xml \\
        --wbc-dir $AH_GR00T_WBC_DIR --zmq-port 45756 --record logs/sim_robot/run.npz --shot-dir logs/sim_robot/shots

Sample status line (1 Hz)::

    [sim] t=42.0 rtf=1.00 pelvis_z=0.792 xy=(+0.004,-0.002) yaw=+0.3 band=off cmd=policy box_z=0.100 \
hands L[1000,1000,1000,1000,1000,0]/f0 R[1000,1000,1000,1000,1000,0]/f0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import struct
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))  # agentic_humanoids.sim.inspire_* are pydantic-free
sys.path.insert(0, str(HERE.parent / "robot"))  # inspire_hand_sim.py: the Modbus TCP framing of the hand simulator

LEG_MOTORS = 12  # SDK order: the first 12 motors are the legs (damping check)
SETTLE_REG = 4  # register counts: a finger this close to its held command reads the command (MujocoInspirePlant)


# ------------------------------------------------------------------------------------------------------ config
def inspire_cfg(meta: dict) -> SimpleNamespace:
    """The hand config of ``scene.json`` with ``actuated`` / ``mimic`` entries as attribute objects."""
    raw = meta["inspire"]
    c = SimpleNamespace(**{k: v for k, v in raw.items() if k not in ("actuated", "mimic")})
    c.actuated = {k: SimpleNamespace(**v) for k, v in raw["actuated"].items()}
    c.mimic = {k: SimpleNamespace(**v) for k, v in raw["mimic"].items()}
    return c


def yaw_deg(quat_wxyz) -> float:
    """Heading of a wxyz quaternion (deg).

    >>> round(yaw_deg([math.cos(0.25), 0, 0, math.sin(0.25)]), 1)
    28.6
    """
    w, x, y, z = quat_wxyz
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


# ------------------------------------------------------------------------------------------------------ hands
class MujocoInspirePlant:
    """``SimInspireHand`` plant on the MuJoCo fingers: targets on the 12 position actuators of a hand (mimic joints at
    multiplier x parent target), measured registers from the 6 actuated joints, force registers from contact forces."""

    def __init__(self, m, d, meta: dict, cfg) -> None:
        import mujoco

        from agentic_humanoids.sim.inspire_registers import REGISTERS

        self.m, self.d, self.cfg = m, d, cfg
        self.act, self.qadr, self.ctrl = {}, {}, {}
        self.body_link: dict[int, tuple[str, str]] = {}  # body id -> (side, force-link short name)
        self.forces = {s: [0] * 6 for s in ("left", "right")}
        self.held: dict[str, np.ndarray] = {}
        for side, h in meta["hands"].items():
            self.act[side] = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in h["actuators"]])
            acted = [f"{side}_{cfg.actuated[r].joint}_joint" for r in REGISTERS]
            self.qadr[side] = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in acted])
            self.ctrl[side] = np.zeros(len(h["actuators"]))
        links = {ln for ls in cfg.force_links.values() for ln in ls}
        for b in range(m.nbody):
            name = m.body(b).name
            side = "left" if name.startswith("left_") else "right" if name.startswith("right_") else None
            k = b
            while side and k > 0 and m.body(k).name.startswith(side + "_"):  # force-sensor pads: their finger link
                short = m.body(k).name[len(side) + 1:]
                if short in links:
                    self.body_link[b] = (side, short)
                    break
                k = m.body_parentid[k]

    def hold_registers(self, side: str, regs) -> None:
        from agentic_humanoids.sim.inspire_registers import full_targets, registers_to_radians

        self.held[side] = np.asarray(regs, float)
        self.ctrl[side] = full_targets(registers_to_radians(regs, self.cfg), self.cfg)

    def measured_registers(self, side: str) -> list[int]:
        """Registers of the actuated joints; within ``SETTLE_REG`` of the held command the command itself (the real
        hand reports its target once its own position loop settles; the sim's PD sags a few counts under gravity)."""
        from agentic_humanoids.sim.inspire_registers import radians_to_registers

        act = np.asarray(radians_to_registers(self.d.qpos[self.qadr[side]], self.cfg), float)
        held = self.held.get(side)
        if held is not None:
            act = np.where(np.abs(act - held) <= SETTLE_REG, held, act)
        return [int(round(v)) for v in act]

    def force_registers(self, side: str) -> list[int]:
        return list(self.forces[side])

    def apply(self) -> None:
        """Write the held targets into ``d.ctrl`` (physics thread)."""
        for side, ids in self.act.items():
            self.d.ctrl[ids] = self.ctrl[side]

    def update_forces(self) -> None:
        """Contact force magnitude summed per finger link -> force registers (physics thread)."""
        import mujoco

        from agentic_humanoids.sim.inspire_registers import forces_to_registers

        per = {"left": {}, "right": {}}
        f6 = np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            for g in (c.geom1, c.geom2):
                hit = self.body_link.get(int(self.m.geom_bodyid[g]))
                if hit:
                    mujoco.mj_contactForce(self.m, self.d, i, f6)
                    side, link = hit
                    per[side][link] = per[side].get(link, 0.0) + float(np.linalg.norm(f6[:3]))
        for side in per:
            self.forces[side] = forces_to_registers(per[side], self.cfg)


class ModbusView:
    """The ``read_regs`` / ``write_regs`` view ``inspire_hand_sim.modbus_reply`` serves, over a SimInspireHand (locked:
    Modbus client threads and the physics thread share it). A written 0xFFFF is the real hand's -1 (hold)."""

    def __init__(self, hand, lock: threading.Lock) -> None:
        self.hand, self.lock = hand, lock

    def read_regs(self, addr: int, n: int) -> list[int]:
        with self.lock:
            return [v & 0xFFFF for v in self.hand.read(addr, n)]

    def write_regs(self, addr: int, values) -> None:
        with self.lock:
            self.hand.write(addr, [v - 0x10000 if v >= 0x8000 else v for v in values])


# ------------------------------------------------------------------------------------------------------ camera
class CameraServer:
    """rs_stream_server.py protocol on ``port``: newest JPEG + depth PNG to every client (each its own thread)."""

    def __init__(self, port: int, header: dict) -> None:
        self.header = json.dumps(header).encode()
        self.frame: tuple[bytes, bytes] | None = None
        self.seq = 0
        self.cv = threading.Condition()
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))
        srv.listen(8)
        threading.Thread(target=self._accept, args=(srv,), daemon=True).start()

    def publish(self, jpg: bytes, png: bytes) -> None:
        with self.cv:
            self.frame, self.seq = (jpg, png), self.seq + 1
            self.cv.notify_all()

    def _accept(self, srv) -> None:
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=self._client, args=(conn,), daemon=True).start()

    def _client(self, conn) -> None:
        try:
            with conn:
                conn.sendall(struct.pack(">I", len(self.header)) + self.header)
                seen = -1
                while True:
                    with self.cv:
                        self.cv.wait_for(lambda: self.seq != seen, timeout=2.0)
                        if self.frame is None or self.seq == seen:
                            continue
                        (jpg, png), seen = self.frame, self.seq
                    conn.sendall(struct.pack(">II", len(jpg), len(png)) + jpg + png)
        except OSError:
            return


# ------------------------------------------------------------------------------------------------------ render process
BAND_CODES = ("on", "releasing", "off", "rope")
#: scene sites the head camera never renders: gear_sonic's ``com_marker`` (a red 5 cm debug sphere fixed on the floor;
#: perception and Claude took it for an object). The scene camera keeps it (captioned in the UI).
HIDDEN_FROM_HEAD = ("com_marker",)


def render_process(scene: str, cam_name: str, W: int, H: int, f: float, cam_port: int, cam_hz: float, jpeg_q: int,
                   shot_dir: str | None, shared, band_code) -> None:
    """Head camera (rs_stream on ``cam_port``) and ``.req`` ground-truth shots from the newest ``shared`` state
    ``[seq, time, qpos...]``; its own process (own GIL, own EGL context): the physics loop only copies qpos in."""
    import cv2
    import mujoco

    m = mujoco.MjModel.from_xml_path(scene)
    for site in HIDDEN_FROM_HEAD:  # debug markers are not in the world the robot sees (this process's model copy only)
        if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site) >= 0:
            m.site_rgba[m.site(site).id, 3] = 0.0
    local = mujoco.MjData(m)
    cam_id = m.cam(cam_name).id
    cam = CameraServer(cam_port, {"width": W, "height": H, "fx": f, "fy": f, "cx": W / 2, "cy": H / 2,
                                  "dist": [0.0] * 5, "depth_scale": 0.001, "source": "sim_robot head_d435"})  # fmt: skip
    rgb_r = mujoco.Renderer(m, H, W)
    dep_r = mujoco.Renderer(m, H, W)
    dep_r.enable_depth_rendering()
    view_r = mujoco.Renderer(m, 720, 960)
    free = mujoco.MjvCamera()
    free.type = mujoco.mjtCamera.mjCAMERA_FREE
    free.distance, free.azimuth, free.elevation = 2.4, 145.0, -18.0
    sd = Path(shot_dir) if shot_dir else None
    if sd:
        sd.mkdir(parents=True, exist_ok=True)
    box = m.body("box").id
    period, nxt, last_poll, seen = 1.0 / cam_hz, time.monotonic(), 0.0, -1.0
    while True:
        with shared.get_lock():
            row = np.frombuffer(shared.get_obj(), dtype=np.float64).copy()
        if row[0] != seen and row[0] > 0:
            seen = row[0]
            local.time, local.qpos[:] = row[1], row[2:2 + m.nq]
            mujoco.mj_forward(m, local)
            rgb_r.update_scene(local, camera=cam_id)
            rgb = rgb_r.render()
            dep_r.update_scene(local, camera=cam_id)
            depth = dep_r.render()
            ok1, jpg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
            ok2, png = cv2.imencode(".png", np.clip(np.nan_to_num(depth * 1000.0), 0, 65535).astype(np.uint16))
            if ok1 and ok2:
                cam.publish(jpg.tobytes(), png.tobytes())
            now = time.monotonic()
            if sd and now - last_poll > 0.2:
                last_poll = now
                for req in sorted(sd.glob("*.req")):
                    free.lookat[:] = local.qpos[:3] + np.array([0.25, 0.0, -0.25])
                    view_r.update_scene(local, camera=free)
                    side_img = view_r.render()
                    head = cv2.resize(rgb, (int(W * 720 / H), 720))
                    img = np.concatenate([side_img, head], axis=1)
                    txt = (f"sim t={local.time:.1f}s pelvis_z={local.qpos[2]:.3f} box_z={local.xpos[box][2]:.3f} "
                           f"band={BAND_CODES[int(band_code.value)]}")
                    cv2.putText(img, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.imwrite(str(sd / f"{req.stem}_mujoco.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                    req.unlink(missing_ok=True)
                    print(f"[sim] ground-truth render {req.stem}_mujoco.png", flush=True)
        nxt += period
        time.sleep(max(0.0, nxt - time.monotonic()))
        nxt = max(nxt, time.monotonic() - period)


def scene_cam_process(scene: str, cfg_path: str | None, port: int, shared) -> None:
    """Scene camera (``scene_camera.py``: a tracking three-quarter view of the robot and the box) on ``port``, rs_stream
    protocol with an empty depth part, from the newest ``shared`` state. Its own process (own GIL, own EGL context), as
    the head camera: the physics loop is never touched (measured rtf with it: ``scripts/real/sim/README.md``)."""
    import cv2
    import mujoco

    from scene_camera import TrackingCamera, load_scene_cam_config

    c = load_scene_cam_config(cfg_path)
    m = mujoco.MjModel.from_xml_path(scene)
    m.vis.global_.fovy = c.fovy_deg  # the free camera's field of view
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, c.width), max(m.vis.global_.offheight, c.height)
    local = mujoco.MjData(m)
    f = 0.5 * c.height / math.tan(math.radians(c.fovy_deg) / 2)
    srv = CameraServer(port, {"width": c.width, "height": c.height, "fx": f, "fy": f, "cx": c.width / 2, "cy": c.height / 2,
                              "dist": [0.0] * 5, "depth_scale": 0.001, "source": "sim_robot scene camera"})  # fmt: skip
    r = mujoco.Renderer(m, c.height, c.width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    track = TrackingCamera(c)
    bodies = [m.body(b).id for b in c.focus_bodies if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) >= 0]
    print(f"[sim] scene camera: rs_stream on 127.0.0.1:{port} ({c.width}x{c.height} @ {c.hz:g} Hz, framing pelvis + "
          f"{[m.body(b).name for b in bodies]})", flush=True)  # fmt: skip
    period, nxt, seen = 1.0 / c.hz, time.monotonic(), -1.0
    while True:
        with shared.get_lock():
            row = np.frombuffer(shared.get_obj(), dtype=np.float64).copy()
        if row[0] != seen and row[0] > 0:
            seen = row[0]
            local.time, local.qpos[:] = row[1], row[2:2 + m.nq]
            mujoco.mj_forward(m, local)
            v = track.update(float(local.time), local.qpos[:2], math.radians(yaw_deg(local.qpos[3:7])),
                             [local.xpos[b] for b in bodies])  # fmt: skip
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = v.lookat, v.distance, v.azimuth, v.elevation
            r.update_scene(local, camera=cam)
            bgr = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
            if c.label:
                cv2.putText(bgr, f"scene camera (sim)  t={local.time:.1f} s", (10, c.height - 12), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (255, 255, 255), 1, cv2.LINE_AA)  # fmt: skip
            ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, c.jpeg_quality])
            if ok:
                srv.publish(jpg.tobytes(), b"")
        nxt += period
        time.sleep(max(0.0, nxt - time.monotonic()))
        nxt = max(nxt, time.monotonic() - period)


# ------------------------------------------------------------------------------------------------------ main
def main() -> None:  # noqa: C901 (one loop that owns the physics state)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scene", required=True, help="scene.xml from agentic_humanoids.sim.sim_robot_scene (scene.json beside it)")
    ap.add_argument("--wbc-dir", default=os.environ.get("AH_GR00T_WBC_DIR", ""), help="GR00T-WholeBodyControl checkout")
    ap.add_argument("--interface", default="lo")
    ap.add_argument("--zmq-port", type=int, default=45756, help="the deploy's zmq_manager port (planner 'start' -> band release)")
    ap.add_argument("--hand-ports", default="46010,46011", help="Modbus TCP ports of the left, right hand on 127.0.0.1")
    ap.add_argument("--cam-port", type=int, default=45105)
    ap.add_argument("--cam-hz", type=float, default=15.0)
    ap.add_argument("--jpeg-quality", type=int, default=85)
    ap.add_argument("--control-dt", type=float, default=0.005, help="state publish period = SONIC sim step (s)")
    ap.add_argument("--substeps", type=int, default=2, help="physics steps per control step (PD recomputed each)")
    ap.add_argument("--hand-dt", type=float, default=0.02, help="hand register model step (s)")
    ap.add_argument("--release-delay-s", type=float, default=0.5)
    ap.add_argument("--release-ramp-s", type=float, default=1.0)
    ap.add_argument("--cmd-timeout-s", type=float, default=0.5)
    ap.add_argument("--gantry-slack-m", type=float, default=0.0,
                    help="> 0: keep a slack rope on instead of releasing (pulls up only below standing height - this)")
    ap.add_argument("--catch-z", type=float, default=0.30, help="pelvis height (m) below which the gantry catches a fall")
    ap.add_argument("--record", default=None)
    ap.add_argument("--record-hz", type=float, default=30.0)
    ap.add_argument("--shot-dir", default=None)
    ap.add_argument("--scene-cam-port", type=int, default=0, help="> 0: serve the scene camera (third-person) on this port")
    ap.add_argument("--scene-cam-config", default=str(REPO / "configs/real/sim_robot.yaml"),
                    help="YAML with the scene_camera block (scripts/real/sim/scene_camera.py)")
    a = ap.parse_args()

    import mujoco
    import yaml

    sys.path.insert(0, a.wbc_dir)
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import ElasticBand, UnitreeSdk2Bridge
    from inspire_hand_sim import serve_tcp

    from agentic_humanoids.sim.inspire_sim_hand import SimInspireHand

    scene = Path(a.scene)
    meta = json.loads((scene.parent / "scene.json").read_text())
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    m.opt.timestep = a.control_dt / a.substeps
    wbc = yaml.safe_load(open(Path(a.wbc_dir) / "gear_sonic/utils/mujoco_sim/wbc_configs/g1_29dof_sonic_model12.yaml"))
    n_body = int(wbc["NUM_MOTORS"])
    body_act = np.arange(n_body)  # the scene keeps SONIC's 29 body motors first, in SDK order
    jid = m.actuator_trnid[body_act, 0]
    qadr, vadr = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
    # torque limits = the motors' own ctrlrange (SONIC's MJCF). NOT motor_effort_limit_list[:29]: that list follows the
    # 43-joint Dex3 scene (left hand between the arms), so its [22:29] are hand limits (2.45 / 0.7 N m): measured, the
    # right arm hung limp and the robot fell forward as the gantry let go.
    tau_lim = m.actuator_ctrlrange[body_act, 1].copy()
    default_q = np.asarray(wbc["DEFAULT_DOF_ANGLES"][:n_body], float)
    # While no rt/lowcmd is live the robot holds its standing pose with gear_sonic's MOTOR_KP / MOTOR_KD, as the real one
    # sits on Unitree's controller until the deploy takes over. Unpowered (tau = 0), the torso flopped onto both waist
    # limits within 3 s; the deploy's INIT ramp could not lift it back (waist pitch kp 28.5 < the torso's m*g*l ~ 29
    # N m/rad, measured: -14.8 N m at the limit, no motion), so the policy started folded over and thrashed.
    hold_kp = np.asarray(wbc["MOTOR_KP"][:n_body], float)
    hold_kd = np.asarray(wbc["MOTOR_KD"][:n_body], float)

    # standing start: default angles, feet on the floor
    d.qpos[qadr] = default_q
    d.qpos[2] = 1.0
    mujoco.mj_forward(m, d)
    feet = [m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
    sole = min(d.geom_xpos[g][2] - m.geom_size[g][2] for g in range(m.ngeom)  # SONIC G1 feet: one flat collision box
               if m.geom_bodyid[g] in feet and m.geom_contype[g] and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX)
    d.qpos[2] -= sole - 0.002  # soles 2 mm above the floor
    mujoco.mj_forward(m, d)
    torso = m.body("torso_link").id
    # the band holds the PELVIS, as gear_sonic's sim with enable_waist (its default; base_sim.py): on torso_link its
    # level-torso spring pitched the pelvis 8.5 deg against the waist and the policy thrashed from its first tick
    bb = m.body("pelvis").id
    band = ElasticBand()
    stand_band = d.xpos[bb].copy()
    band.point = stand_band.copy()
    gains = {k: getattr(band, k) for k in ("kp_pos", "kd_pos", "kp_ang", "kd_ang")}
    pelvis_stand_z = float(d.qpos[2])

    # DDS
    cfg = dict(wbc, NUM_HAND_MOTORS=0, USE_SENSOR=False, INTERFACE=a.interface)
    ChannelFactoryInitialize(int(wbc.get("DOMAIN_ID", 0)), a.interface)
    bridge = UnitreeSdk2Bridge(cfg)
    # rt/lowcmd: the bridge's subscriber deserializes EVERY command (the deploy sends ~500 Hz) in a DDS listener
    # thread under the GIL; measured: that thread at 40 % CPU and the sim at rtf 0.5 once the deploy ran (the robot
    # fell when the gantry let go). Instead: a keep-last-1 reader without a listener, taken once per control step
    # (older commands are overwritten inside cyclonedds, never decoded in Python).
    from cyclonedds.qos import Policy, Qos
    from cyclonedds.sub import DataReader
    from cyclonedds.topic import Topic
    from unitree_sdk2py.core.channel import ChannelFactory
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_

    bridge.low_cmd_suber.Close()
    part = ChannelFactory()._ChannelFactory__participant  # the SDK keeps its one participant private
    cmd_reader = DataReader(part, Topic(part, "rt/lowcmd", LowCmd_), Qos(Policy.History.KeepLast(1)))
    obs_pose = np.zeros(13)

    def publish() -> None:
        """``UnitreeSdk2Bridge.PublishLowState`` without its two Dex3 hand-state writes (this robot has Inspire hands on
        Modbus, as the real one: no rt/dex3 topics). Measured per write: lowstate 1.5 ms, each Dex3 state ~0.5 ms,
        odostate / secondary_imu 0.03 ms; the control step is 5 ms."""
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, torso, vel, 1)
        ls, odo, imu = bridge.low_state, bridge.odo_state, bridge.torso_imu_state
        q, dq, ddq, tau = d.qpos[qadr], d.qvel[vadr], d.qacc[vadr], d.actuator_force[body_act]
        for i in range(n_body):
            ms = ls.motor_state[i]
            ms.q, ms.dq, ms.ddq, ms.tau_est = float(q[i]), float(dq[i]), float(ddq[i]), float(tau[i])
        odo.position[:], odo.linear_velocity[:] = d.qpos[:3], d.qvel[:3]
        odo.orientation[:], odo.angular_velocity[:] = d.qpos[3:7], d.qvel[3:6]
        ls.imu_state.quaternion[:], ls.imu_state.gyroscope[:] = d.qpos[3:7], d.qvel[3:6]
        ls.imu_state.accelerometer[:] = d.qacc[:3]
        imu.quaternion[:], imu.gyroscope[:] = d.xquat[torso], vel[:3]
        ls.tick = odo.tick = int(d.time * 1e3)
        bridge.low_state_puber.Write(ls)
        bridge.odo_state_puber.Write(odo)
        bridge.torso_imu_puber.Write(imu)

    # hands
    icfg = inspire_cfg(meta)
    plant = MujocoInspirePlant(m, d, meta, icfg)
    hand_lock = threading.Lock()
    hands = {}
    for side, port in zip(("left", "right"), (int(p) for p in a.hand_ports.split(","))):
        hands[side] = SimInspireHand(plant, side, icfg)  # fingers start at joint 0: every register 1000 (open)
        serve_tcp(ModbusView(hands[side], hand_lock), port)
        print(f"[sim] {side} hand: Modbus TCP 127.0.0.1:{port}", flush=True)
    plant.apply()

    # camera: a render process fed the newest qpos (see the module docstring)
    import multiprocessing as mp

    W, H = int(meta["config"]["cam_width"]), int(meta["config"]["cam_height"])
    f = 0.5 * H / math.tan(math.radians(float(m.cam_fovy[m.cam(meta["camera"]).id])) / 2)
    ctx = mp.get_context("spawn")
    shared = ctx.Array("d", 2 + m.nq)
    band_code = ctx.Value("i", 0, lock=False)
    ctx.Process(target=render_process, daemon=True, name="render",
                args=(str(scene), meta["camera"], W, H, f, a.cam_port, a.cam_hz, a.jpeg_quality, a.shot_dir, shared,
                      band_code)).start()
    print(f"[sim] head camera: rs_stream on 127.0.0.1:{a.cam_port} ({W}x{H}, f={f:.1f} px, render process)", flush=True)
    if a.scene_cam_port > 0:
        ctx.Process(target=scene_cam_process, daemon=True, name="scene-cam",
                    args=(str(scene), a.scene_cam_config, a.scene_cam_port, shared)).start()
    shared_np = np.frombuffer(shared.get_obj(), dtype=np.float64)
    status = {"band": "on", "cmd": "none"}

    # planner 'start' sniffer (ZMQ SUB on the deploy's port; sonic_planner.py binds a PUB there for each command)
    started = threading.Event()

    def sniff() -> None:
        import zmq

        s = zmq.Context.instance().socket(zmq.SUB)
        s.connect(f"tcp://127.0.0.1:{a.zmq_port}")
        s.setsockopt(zmq.SUBSCRIBE, b"command")
        while True:
            msg = s.recv()
            payload = msg[len(b"command") + 1280:]
            if len(payload) >= 3 and payload[0] == 1:
                print("[sim] planner 'start' seen: the policy controls the robot", flush=True)
                started.set()

    threading.Thread(target=sniff, daemon=True, name="zmq-sniff").start()

    # recording
    rec = {"t": [], "qpos": [], "mark_t": [], "mark_text": []}

    def save() -> None:
        if not a.record or not rec["t"]:
            return
        tmp = a.record + ".tmp.npz"
        np.savez_compressed(tmp, t=np.asarray(rec["t"]), qpos=np.asarray(rec["qpos"], np.float32),
                            mark_t=np.asarray(rec["mark_t"]), mark_text=np.asarray(rec["mark_text"], dtype=str))  # fmt: skip
        os.replace(tmp, a.record)

    if a.record:
        Path(a.record).parent.mkdir(parents=True, exist_ok=True)

    # loop
    band_state, t_release = "on", None
    cmd_pd, last_cmd_t = None, None
    hand_every = max(1, int(round(a.hand_dt / a.control_dt)))
    cam_every = max(1, int(round(1.0 / a.cam_hz / a.control_dt)))
    rec_every = max(1, int(round(1.0 / a.record_hz / a.control_dt)))
    tick, t0 = 0, time.monotonic()
    next_t, last_print, last_tick, marks_seen, last_save = t0, t0, 0, 0, t0
    print(f"[sim] running: dt={m.opt.timestep:.4f} x{a.substeps}, pelvis stand z={pelvis_stand_z:.3f}, band on (gantry)", flush=True)
    try:
        while True:
            now = time.monotonic()
            # --- controller state
            got = cmd_reader.take(N=4)
            if got:  # tau_ff, kp, q*, kd, dq* of the newest command
                mc, last_cmd_t = got[-1].motor_cmd, now
                cmd_pd = [np.array([getattr(mc[i], k) for i in range(n_body)]) for k in ("tau", "kp", "q", "kd", "dq")]
            alive = last_cmd_t is not None and now - last_cmd_t < a.cmd_timeout_s
            pd = cmd_pd if alive else None
            kp = pd[1] if pd is not None else np.zeros(n_body)
            damping = alive and bool(np.all(kp[:LEG_MOTORS] == 0.0))
            status["cmd"] = "none" if not alive else "damping" if damping else "policy" if started.is_set() else "hold"
            # --- gantry
            if band_state == "on" and started.is_set() and alive and not damping and a.gantry_slack_m > 0:
                band_state = "rope"
                print(f"[sim] gantry: slack rope ({a.gantry_slack_m:.2f} m below standing height), never released", flush=True)
            if band_state == "rope" and (not alive or damping):
                for k, v in gains.items():
                    setattr(band, k, v)
                band.point = np.array([d.xpos[bb][0], d.xpos[bb][1], stand_band[2]])
                band_state = "on"
                started.clear()
                print("[sim] gantry: rope taut again (legs in damping or no rt/lowcmd)", flush=True)
            if band_state == "on" and started.is_set() and alive and not damping:
                t_release = now + a.release_delay_s
                # re-anchor where the pelvis is now: the band point was the start pose's pelvis (~3 cm above the deploy's
                # INIT stance); left there, the 10 kN/m band lifted the pelvis while it faded and the policy was released
                # on locked-straight knees (0.68 -> 0.20 rad) and fell
                band.point = d.xpos[bb].copy()
                band_state = "releasing"
                print(f"[sim] gantry: releasing in {a.release_delay_s:.1f} s over {a.release_ramp_s:.1f} s", flush=True)
            if band_state == "releasing":
                w = 1.0 if now < t_release else max(0.0, 1.0 - (now - t_release) / a.release_ramp_s)
                for k, v in gains.items():
                    setattr(band, k, v * w)
                if w <= 0.0:
                    band_state = "off"
                    print(f"[sim] gantry released at pelvis_z={d.qpos[2]:.3f}", flush=True)
            if band_state in ("releasing", "off") and (not alive or damping or d.qpos[2] < a.catch_z):
                why = "no rt/lowcmd" if not alive else "legs in damping" if damping else f"pelvis at {d.qpos[2]:.2f} m (fall)"
                band.point = np.array([d.xpos[bb][0], d.xpos[bb][1], stand_band[2]])
                for k, v in gains.items():
                    setattr(band, k, v)
                band_state = "on"
                started.clear()
                print(f"[sim] gantry caught the robot: {why}", flush=True)
            status["band"] = band_state
            # --- physics
            if tick % hand_every == 0:
                plant.update_forces()
                with hand_lock:
                    for h in hands.values():
                        h.step(a.hand_dt)
                plant.apply()
            publish()
            for _ in range(a.substeps):
                if band_state == "rope":  # one-sided rope: pull up (damped) only below the slack length
                    sag = (stand_band[2] - a.gantry_slack_m) - d.xpos[bb][2]
                    f = np.zeros(6)  # + a horizontal tether to the anchor (the gantry trolley does not travel)
                    f[:2] = 2000.0 * (band.point[:2] - d.xpos[bb][:2]) - 200.0 * d.cvel[bb][3:5]
                    if sag > 0:
                        vz = d.cvel[bb][5]  # com-based linear velocity, world frame
                        f[2] = max(0.0, 4000.0 * sag - 400.0 * vz)
                    d.xfrc_applied[bb] = f
                elif band_state != "off":
                    pose = np.concatenate([d.xpos[bb], d.xquat[bb], np.zeros(6)])
                    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, bb, pose[7:13], 0)
                    pose[7:10], pose[10:13] = pose[10:13], pose[7:10].copy()
                    d.xfrc_applied[bb] = band.Advance(pose)
                    # the harness also keeps the torso upright (fades with the band): the policy's waist gains cannot
                    # (measured, stock SONIC MJCF too: the torso sinks onto the waist pitch limit under the deploy's INIT)
                    rv, wv = np.zeros(3), np.zeros(6)
                    mujoco.mju_quat2Vel(rv, d.xquat[torso], 1.0)
                    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, torso, wv, 0)
                    d.xfrc_applied[torso, 3:] = -band.kp_ang * rv - band.kd_ang * wv[:3]
                else:
                    d.xfrc_applied[bb] = 0.0
                if band_state in ("off", "rope"):
                    d.xfrc_applied[torso] = 0.0
                if pd is not None:
                    tau = pd[0] + pd[1] * (pd[2] - d.qpos[qadr]) + pd[3] * (pd[4] - d.qvel[vadr])
                else:  # no live rt/lowcmd: hold the standing pose (see hold_kp)
                    tau = hold_kp * (default_q - d.qpos[qadr]) - hold_kd * d.qvel[vadr]
                d.ctrl[body_act] = np.clip(tau, -tau_lim, tau_lim)
                mujoco.mj_step(m, d)
            tick += 1
            if tick % cam_every == 0:
                with shared.get_lock():
                    shared_np[1], shared_np[2:] = d.time, d.qpos
                    shared_np[0] += 1
                band_code.value = BAND_CODES.index(band_state)
            if a.record and tick % rec_every == 0:
                rec["t"].append(d.time)
                rec["qpos"].append(d.qpos.copy())
                try:
                    lines = Path(a.record + ".marks").read_text().splitlines()
                except OSError:
                    lines = []
                for ln in lines[marks_seen:]:
                    rec["mark_t"].append(d.time)
                    rec["mark_text"].append(ln)
                marks_seen = len(lines)
                if now - last_save > 2.0:
                    save()
                    last_save = now
            if now - last_print >= 1.0:
                rtf = (tick - last_tick) * a.control_dt / (now - last_print)
                regs = {s: h.read("angle_act") for s, h in hands.items()}
                frc = {s: sum(plant.forces[s]) for s in hands}
                print(f"[sim] t={d.time:.1f} rtf={rtf:.2f} pelvis_z={d.qpos[2]:.3f} xy=({d.qpos[0]:+.3f},{d.qpos[1]:+.3f}) "
                      f"yaw={yaw_deg(d.qpos[3:7]):+.1f} band={band_state} cmd={status['cmd']} "
                      f"box_z={d.xpos[m.body('box').id][2]:.3f} hands L{regs['left']}/f{frc['left']} "
                      f"R{regs['right']}/f{frc['right']}", flush=True)  # fmt: skip
                last_print, last_tick = now, tick
            next_t += a.control_dt
            sl = next_t - time.monotonic()
            if sl > 0:
                time.sleep(sl)
            elif sl < -0.1:  # far behind (a stall): do not sprint to catch up
                next_t = time.monotonic()
    finally:
        save()


if __name__ == "__main__":
    main()
