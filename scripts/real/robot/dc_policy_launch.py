#!/usr/bin/env python3
"""OPERATOR-RUN: one DreamControl upper-body task policy on the G1 with OUR Inspire hand driver. Python 3.8+.

It moves the robot's arms and waist. Start it yourself, on the robot's computer, E-stop in hand; nothing in this
repository starts it. `scripts/real/dc_policy_run.py real` prints the full command and the checklist.

What it does: imports DreamControl's own deploy script as a module (so the script's `__main__` block does not run; no
DreamControl file is edited), builds the script's controller class with `InspireHandAdapter` (dc_hand_adapter.py) in
the place of DreamControl's `UnitreeInspire`, sets the target, and then makes the same calls as the script's
`__main__` block, without the camera / cloud-detector step:
    hands at their start poses -> move_to_default_pos() -> default_pos_state() [waits for button A]
    -> run() at 50 Hz until POLICY_TIME or button select / Ctrl-C -> exit sequence (--after)
The policy, observations, gains and the rule "action[-1] < 0.5 -> grasp" are DreamControl's code, unchanged.

Only scripts built on deploy_real_base_UB.py (rt/arm_sdk: Unitree's own controller keeps the legs and the balance) are
accepted. Run it from DreamControl's Sim2Real/deploy/deploy_real folder (the scripts use relative paths).

--dry-run: no DDS at all. unitree_sdk2py and cyclonedds are replaced by in-process fakes before anything imports
them, the robot state is a fake that follows the commanded joints, button A is "pressed". The policy and the hand
adapter run as in the real case, so the hands DO move if --hand points at real hands.
  cd "$AH_DC_DIR/Sim2Real/deploy/deploy_real"
  python3 <tools>/dc_policy_launch.py --script deploy_real_Pick_UB.py --controller ControllerPick --checkpoint Pick_UB \
      --config g1.yaml --target 0.39 -0.15 0.293 --policy-time 11 --closed-at-start left --open-at-start right \
      --hand right=tcp:127.0.0.1:6000 --dry-run
Lines of that dry run against inspire_hand_sim.py (an empty fake hand; hand times are seconds of policy):
  4.769 right grasp request
  4.880 right grasp commit
  4.880 right grasp start
  policy ended (policy time reached) at 11.05 s; right hand closing
  DRY RUN finished: 869 arm_sdk messages built, none sent
"""
from __future__ import annotations

import argparse
import importlib
import os
import struct
import sys
import threading
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dc_hand_adapter as dha  # noqa: E402

UB_BASE = "deploy_real_base_UB"
VISION_MODULES = ("pyrealsense2", "grid_cortex_client", "grid_cortex_client.cortex_client", "cv2")
KEY_A = 8           # DreamControl common/remote_controller.py KeyMap
FAKE = {"built": 0, "cmd": None}


def install_fake_sdk(rate_hz=50.0):
    """Put fakes of unitree_sdk2py and cyclonedds into sys.modules: no socket, no DDS participant.

    >>> install_fake_sdk(); from unitree_sdk2py.core.channel import ChannelPublisher
    >>> p = ChannelPublisher("rt/arm_sdk", None); p.Init(); p.Write(object()); FAKE["built"]
    1
    """
    ns = types.SimpleNamespace

    def motor():
        return ns(mode=0, q=0.0, dq=0.0, qd=0.0, kp=0.0, kd=0.0, tau=0.0)

    def low_cmd():
        return ns(mode_pr=0, mode_machine=0, crc=0, motor_cmd=[motor() for _ in range(35)])

    def low_state():
        return ns(tick=0, mode_machine=0, wireless_remote=bytes(40), motor_state=[motor() for _ in range(35)],
                  imu_state=ns(quaternion=[1.0, 0.0, 0.0, 0.0], gyroscope=[0.0, 0.0, 0.0]))

    class ChannelPublisher:
        def __init__(self, topic, kind):
            self.topic = topic

        def Init(self):
            pass

        def Write(self, msg):
            FAKE["built"] += 1
            if "arm_sdk" in self.topic or "lowcmd" in self.topic:
                FAKE["cmd"] = msg

    class ChannelSubscriber:
        def __init__(self, topic, kind):
            self.topic = topic

        def Init(self, handler, depth=1):
            if "lowstate" not in self.topic:
                return
            state = low_state()
            state.wireless_remote = bytes(2) + struct.pack("H", 1 << KEY_A) + bytes(36)

            def feed():                      # the joints follow the last command with a first-order lag
                while True:
                    cmd = FAKE["cmd"]
                    if cmd is not None:
                        for i in range(29):
                            if cmd.motor_cmd[i].kp > 0:
                                state.motor_state[i].q += 0.3 * (cmd.motor_cmd[i].q - state.motor_state[i].q)
                    state.tick += 1
                    handler(state)
                    time.sleep(1.0 / rate_hz)

            threading.Thread(target=feed, daemon=True).start()

    class IdlStruct:
        def __init_subclass__(cls, typename=None, **kw):
            super().__init_subclass__(**kw)

    class _Seq:
        def __getitem__(self, item):
            return list

    def refuse(*a, **k):
        raise RuntimeError("fake SDK: ChannelFactoryInitialize must not be called in a dry run")

    mods = {
        "unitree_sdk2py": {}, "unitree_sdk2py.core": {}, "unitree_sdk2py.idl": {}, "unitree_sdk2py.utils": {},
        "unitree_sdk2py.core.channel": dict(ChannelPublisher=ChannelPublisher, ChannelSubscriber=ChannelSubscriber,
                                            ChannelFactoryInitialize=refuse),
        "unitree_sdk2py.idl.default": dict(unitree_hg_msg_dds__LowCmd_=low_cmd, unitree_hg_msg_dds__LowState_=low_state,
                                           unitree_go_msg_dds__MotorCmd_=motor),
        "unitree_sdk2py.idl.unitree_hg": {}, "unitree_sdk2py.idl.unitree_hg.msg": {},
        "unitree_sdk2py.idl.unitree_hg.msg.dds_": dict(LowCmd_=object, LowState_=object),
        "unitree_sdk2py.idl.unitree_go": {}, "unitree_sdk2py.idl.unitree_go.msg": {},
        "unitree_sdk2py.idl.unitree_go.msg.dds_": dict(LowCmd_=object, LowState_=object),
        "unitree_sdk2py.utils.crc": dict(CRC=type("CRC", (), {"Crc": lambda self, cmd: 0})),
        "cyclonedds": {}, "cyclonedds.idl": dict(IdlStruct=IdlStruct),
        "cyclonedds.idl.annotations": dict(final=lambda c: c, autoid=lambda _: (lambda c: c)),
        "cyclonedds.idl.types": dict(sequence=_Seq()),
    }
    for name, attrs in mods.items():
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        mod.__path__ = []
        sys.modules[name] = mod


def stub_missing_vision():
    """The deploy scripts import a camera driver, a cloud detector client and OpenCV at the top; this launcher never
    calls them, so a missing one becomes an empty module. Returns the names that were stubbed.

    >>> sys.modules.pop("grid_cortex_client", None) and None; "grid_cortex_client" in stub_missing_vision()
    True
    """
    stubbed = []
    for name in VISION_MODULES:
        try:
            importlib.import_module(name)
        except Exception:                    # ImportError, or a driver failing to load its library
            mod = types.ModuleType(name)
            mod.CortexClient = None
            mod.__path__ = []
            sys.modules[name] = mod
            stubbed.append(name)
    return stubbed


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--script", required=True, help="DreamControl deploy script in the current folder")
    ap.add_argument("--controller", required=True, help="controller class in that script, e.g. ControllerPick")
    ap.add_argument("--checkpoint", required=True, help="policy name without .pt, e.g. Pick_UB")
    ap.add_argument("--config", required=True, help="file in configs/, e.g. g1.yaml")
    ap.add_argument("--iface", help="robot network interface (not used with --dry-run)")
    ap.add_argument("--target", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"),
                    help="the policy's target observation (pelvis frame at start)")
    ap.add_argument("--policy-time", type=float, required=True, help="seconds of policy (the script's POLICY_TIME)")
    ap.add_argument("--closed-at-start", nargs="*", default=[], choices=dha.SIDES)
    ap.add_argument("--open-at-start", nargs="*", default=[], choices=dha.SIDES)
    ap.add_argument("--hand", action="append", default=[], metavar="side=spec", help="e.g. right=tcp:IP[:PORT]")
    ap.add_argument("--debounce-ticks", type=int, default=5)
    ap.add_argument("--after", choices=("dc_exit", "hold"), default="dc_exit",
                    help="dc_exit: the script's own ending (waist turns 1.3 rad, the right hand OPENS, arms back, "
                         "damping command). hold: keep the last arm pose until select / Ctrl-C, then arms back; the "
                         "hand stays closed")
    ap.add_argument("--hand-log", help="write the adapter's events here, one JSON object per line")
    ap.add_argument("--dry-run", action="store_true", help="no DDS: fake robot state; the hands still move")
    for name, value in dha.DEFAULTS.items():
        ap.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    a = ap.parse_args(argv)
    if not a.dry_run and not a.iface:
        ap.error("--iface is required without --dry-run")
    try:
        a.specs = dict(h.split("=", 1) for h in a.hand)
    except ValueError:
        ap.error("--hand takes side=spec")
    if any(s not in dha.SIDES for s in a.specs):
        ap.error("--hand sides are left / right")
    return a


def confirm(a):
    """Typed confirmation on a terminal; there is no flag that skips it."""
    if not sys.stdin.isatty():
        print("refusing: this needs a terminal with the operator at it")
        return False
    print(f"\nABOUT TO DRIVE THE ROBOT: {a.checkpoint} on {a.iface}, target {a.target}, {a.policy_time} s, "
          f"hands {a.specs or 'none'}, ending '{a.after}'.")
    print("The arms move to the default pose as soon as you confirm. The policy starts on button A; select or Ctrl-C "
          "ends it. Robot in Unitree's standing mode, clear space, E-stop in hand.")
    return input(f'Type "run {a.checkpoint}" to continue: ').strip() == f"run {a.checkpoint}"


def show(hands, shown):
    n = len(hands.events)
    for rec in hands.events[shown:n]:
        print(dha.event_line(rec), flush=True)
    return n


def main(argv=None):
    a = parse(argv)
    if not os.path.isfile(a.script) or not os.path.isfile(os.path.join("configs", a.config)):
        print(f"ERROR: {a.script} or configs/{a.config} not found here: run this inside Sim2Real/deploy/deploy_real")
        return 2
    if a.dry_run:
        install_fake_sdk()
    stubbed = stub_missing_vision()
    sys.path.insert(0, os.getcwd())
    mod = importlib.import_module(os.path.splitext(os.path.basename(a.script))[0])
    cls = getattr(mod, a.controller, None)
    if cls is None or UB_BASE not in sys.modules or not issubclass(cls, sys.modules[UB_BASE].Controller):
        print(f"ERROR: {a.controller} in {a.script} is not a controller built on {UB_BASE}.py; only the upper-body "
              "(rt/arm_sdk) scripts are run by this launcher")
        return 2
    import yaml

    with open(os.path.join("configs", a.config)) as f:
        config = yaml.safe_load(f)
    mod.POLICY_TIME = a.policy_time
    print(f"script {a.script} ({a.controller}), policy {a.checkpoint}.pt, config {a.config}, control_dt "
          f"{config['control_dt']} s, POLICY_TIME {mod.POLICY_TIME} s, PICK_TIME {getattr(mod, 'PICK_TIME', None)} s")
    if stubbed:
        print(f"not installed, replaced by empty modules (unused here): {', '.join(stubbed)}")
    if a.dry_run:
        print("DRY RUN: fake unitree_sdk2py / cyclonedds, no DDS, fake robot state, button A pressed")
    elif not confirm(a):
        return 2
    else:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize

        ChannelFactoryInitialize(0, a.iface)

    hands = dha.InspireHandAdapter.from_specs(a.specs, settings={k: getattr(a, k) for k in dha.DEFAULTS},
                                              debounce_ticks=a.debounce_ticks, log=a.hand_log, clock=time.time)
    for side in a.closed_at_start:
        hands.grasp(side)
    for side in a.open_at_start:
        hands.release(side)
    hands.publish_cmd(now=True)
    hands.wait_idle(20.0)
    shown = show(hands, 0)
    if hands.ignored:
        print(f"no hand configured for: {', '.join(sorted(hands.ignored))} (calls for it are ignored)")

    controller = cls(config, hands, policy_name=a.checkpoint)
    controller.target_loc = [a.target[0], a.target[1], a.target[2], 1.0, 0.0, 0.0, 0.0]
    key = sys.modules[UB_BASE].KeyMap
    controller.move_to_default_pos()
    print("Default pose. Button A starts the policy.")
    controller.default_pos_state()
    controller.curr_time = time.time()
    controller.run()
    controller.curr_time = hands.t0 = time.time()          # hand events are printed in policy time from here
    stopped = "policy time reached"
    try:
        while True:
            done = controller.run()
            shown = show(hands, shown)
            if done:
                break
            if controller.remote_controller.button[key.select] == 1:
                stopped = "select"
                break
    except KeyboardInterrupt:
        stopped = "Ctrl-C"
    except Exception as e:                   # hand the arms back instead of leaving the last command at weight 1
        print(f"ERROR in the policy loop: {e!r}; returning the arms")
        controller.move_to_default_pos(mode_switch=True)
        hands.close()
        return 1
    print(f"policy ended ({stopped}) at {time.time() - controller.curr_time:.2f} s; right hand {hands.state('right')}")
    hands.debounce = 1                       # from here on a hand call is made once (move_back), not on every tick

    if a.after == "hold":
        print("Holding the last arm pose. select or Ctrl-C returns the arms; the hand stays as it is.")
        try:
            while controller.remote_controller.button[key.select] != 1 and not a.dry_run:
                controller.send_cmd(controller.low_cmd)
                time.sleep(config["control_dt"])
        except KeyboardInterrupt:
            pass
        controller.move_to_default_pos(mode_switch=True)
    else:                                    # the last lines of DreamControl's script
        controller.turn_around()
        controller.move_back()
        controller.move_to_default_pos(mode_switch=True)
        sys.modules[UB_BASE].create_damping_cmd(controller.low_cmd)
        controller.send_cmd(controller.low_cmd)
    hands.wait_idle(3 * a.timeout + 1.0)
    show(hands, shown)
    hands.close()
    if a.dry_run:
        print(f"DRY RUN finished: {FAKE['built']} arm_sdk messages built, none sent")
    print("Exit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
