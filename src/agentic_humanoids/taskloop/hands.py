"""The task loop's ``HandActuator`` for the real Inspire hands: an always-shown approval card, then a jaw command over
Modbus TCP (``real.gripper.InspireHand``, the hands' own network addresses), with the driver's contact stop.

**Commanding is on** (``configs/taskloop_loop.yaml`` ``robot_io.hands_command: true``): the hand-address → wrist
mapping (left ``.210``, right ``.211``) was confirmed on the robot 2026-12-07 (docs/inspire_hands.md section 8: a handle across the left palm -> .210 HELD, across the right palm -> .211 HELD). With ``false``
the wiring uses ``wiring.NoStreamHandActuator`` and every hand card says why nothing is sent.

Action → jaw opening (``InspireHand.set_width``, 0 = closed, 1 = open): ``open`` / ``release`` → 1.0; ``close`` /
``grasp`` → ``1 - closing`` (``HandCommand.closing``, 1.0 = fully closed; a held object stops the fingers earlier
through the contact stop). The result notes the measured opening, the fingers that stopped on contact and the peak
forces; C3 / C4 / C8 are then decided by the loop from the force readings (tactile gates), not from this note.

A PLANNED grasp (``taskloop.grasp_plan``) is closed the way the grasp rig measured it (``sim.grasp_rig`` close mode
``driver_squeeze``; the contact stop alone leaves the fingers at about 1-3 N and the thumb below the C3 threshold):

1. before the reach, ``open`` with ``HandCommand.registers`` = the plan's pre-shape (the opening whose hand clears the
   box and the floor on the way in), instead of fully open;
2. ``grasp`` with ``squeeze_registers``: the jaw close with the driver's contact stop, then FORCE_SET =
   ``force_set_registers`` and ANGLE_SET = :func:`squeeze_after_contact` (every finger that stopped on the object goes
   ``squeeze_registers`` further closed than where it MET it: anchored on the measured contact, not on the perceived
   width), then ``squeeze_settle_s`` before the result is read. C3 / C4 are read by the loop after this squeeze.

Example (fake Modbus hands, approval answered by a file; no robot):
    >>> import asyncio, tempfile, threading
    >>> from pathlib import Path
    >>> from agentic_humanoids.common.events import EventEmitter, MemorySink
    >>> from agentic_humanoids.real.approval import ApprovalGate, write_answer
    >>> from agentic_humanoids.real.gripper import FakeModbus
    >>> run = Path(tempfile.mkdtemp()); g = ApprovalGate(EventEmitter(MemorySink(), "r"), run, poll_s=0.01, ui_url="")
    >>> act = InspireHandActuator(g, transport_factory=lambda side, addr: FakeModbus(block={2: 300, 3: 300, 4: 440}))
    >>> threading.Timer(0.05, lambda: write_answer(run, "a0", "approved")).start()
    >>> r = asyncio.run(act.approve_and_act(HandCommand(hand="right", action="grasp"), "grasp the bottle"))
    >>> r.approved, r.completed, r.stop, "contact on fingers [2, 3, 4]" in r.note
    (True, True, 'none', True)

The planned close on the same fake hand: contact stop at 300 / 300 / 440, then the squeeze (120 further on the fingers,
96 on the thumb) under the plan's force set:
    >>> fake = FakeModbus(block={2: 300, 3: 300, 4: 440})
    >>> act = InspireHandActuator(g, transport_factory=lambda side, addr: fake, squeeze_settle_s=0.0)
    >>> threading.Timer(0.05, lambda: write_answer(run, "a1", "approved")).start()
    >>> cmd = HandCommand(hand="right", action="grasp", squeeze_registers=[120, 120, 120, 120, 96, 0], force_set_registers=[601] * 6)
    >>> r = asyncio.run(act.approve_and_act(cmd, "grasp the box")); "squeezed to [0, 0, 180, 180, 344, 0]" in r.note
    True
    >>> fake.writes[-2:]
    [(1498, [601, 601, 601, 601, 601, 601]), (1486, [0, 0, 180, 180, 344, 0])]
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable

from agentic_humanoids.taskloop.interfaces import ExecutionResult, HandCommand

__all__ = ["InspireHandActuator", "jaw_target", "finger_targets", "squeeze_after_contact", "gripper_cfg", "hand_tcp_address"]

log = logging.getLogger(__name__)


def jaw_target(cmd: HandCommand) -> float:
    """Jaw opening in [0, 1] for a hand command (module docstring).

    Example:
        >>> jaw_target(HandCommand(hand="left", action="open")), jaw_target(HandCommand(hand="left", action="grasp", closing=0.8))
        (1.0, 0.2)
    """
    if cmd.action in ("open", "release"):
        return 1.0
    return round(max(0.0, min(1.0, 1.0 - float(cmd.closing))), 4)


def finger_targets(cmd: HandCommand, cfg: dict[str, Any]) -> list[int] | None:
    """Per-finger Inspire angle registers of a planned grasp (``cmd.close_targets``, finger names of
    ``perceive.state.INSPIRE_ORDER``; a finger the plan does not name keeps the jaw preset of ``cmd.closing``), or None
    for an open / release or a command without targets. Values are clipped to [0, 1000] (0 = closed).

    Example:
        >>> from agentic_humanoids.real.gripper import DEFAULTS
        >>> finger_targets(HandCommand(hand="right", action="grasp", close_targets={"thumb": 350, "index": 400, "middle": 1200}), DEFAULTS)
        [0, 0, 1000, 400, 350, 0]
        >>> finger_targets(HandCommand(hand="right", action="open", close_targets={"thumb": 350}), DEFAULTS) is None
        True
    """
    if cmd.action in ("open", "release") or not cmd.close_targets:
        return None
    from agentic_humanoids.real.gripper import jaw_angles
    from agentic_humanoids.taskloop.perceive.state import INSPIRE_ORDER

    a = list(jaw_angles(jaw_target(cmd), cfg))
    for name, v in cmd.close_targets.items():
        if name in INSPIRE_ORDER:
            a[INSPIRE_ORDER.index(name)] = int(max(0, min(1000, int(v))))
    return a


def squeeze_after_contact(sent: list[int], contact: dict[int, int], squeeze: list[int]) -> list[int]:
    """The squeeze command after the driver's contact stop: every finger that stopped on the object (``contact``:
    register index -> the angle it was held at, ``InspireHand.contact``) goes ``squeeze[i]`` registers further closed
    than where it met the object; every other finger keeps its command ``sent``. Clipped to [0, 1000]. The same rule
    as the grasp track's ``grasp_plan.squeeze_targets`` (one formula, measured in ``sim.grasp_rig``).

    Example:
        >>> squeeze_after_contact([0, 0, 0, 0, 200, 0], {2: 610, 3: 620, 4: 820}, [120, 120, 120, 120, 96, 0])
        [0, 0, 490, 500, 724, 0]
        >>> squeeze_after_contact([0, 0, 0, 0, 200, 0], {}, [120] * 6)       # nothing was met: nothing to squeeze
        [0, 0, 0, 0, 200, 0]
    """
    out = [int(v) for v in sent]
    for i, a in contact.items():
        out[int(i)] = int(min(1000, max(0, int(a) - int(squeeze[int(i)]))))
    return out


def gripper_cfg(hosts: dict[str, str] | None = None) -> dict[str, Any]:
    """The driver's settings: ``real.gripper.DEFAULTS`` updated by ``configs/real/g1_real.yaml`` ``gripper:``, hand
    addresses overridden by ``hosts`` ``AH_HAND_LEFT`` / ``AH_HAND_RIGHT`` when set: ``tcp:ip[:port]`` (the
    ``hosts.env`` form), ``ip`` or ``ip:port``. A ``serial:`` / ``rtu:`` spec is not Modbus TCP, so the configured
    address is kept for that hand.

    Example:
        >>> gripper_cfg({"AH_HAND_RIGHT": "10.0.0.5:6001"})["hands"]["right"]
        {'ip': '10.0.0.5', 'port': 6001, 'unit': 1}
        >>> gripper_cfg({"AH_HAND_LEFT": "tcp:192.168.123.210"})["hands"]["left"]["ip"], hand_tcp_address("tcp:10.0.0.2:6001")
        ('192.168.123.210', ('10.0.0.2', 6001))
        >>> hand_tcp_address("serial:/dev/ttyUSB1") is None
        True
    """
    from agentic_humanoids.real.config import load_real_config
    from agentic_humanoids.real.gripper import DEFAULTS

    g = load_real_config().gripper
    cfg = {**DEFAULTS, **{k: v for k, v in g.model_dump().items() if k in DEFAULTS}}
    cfg["hands"] = {s: dict(a) for s, a in cfg["hands"].items()}
    for side, key in (("left", "AH_HAND_LEFT"), ("right", "AH_HAND_RIGHT")):
        a = hand_tcp_address((hosts or {}).get(key) or "")
        if a is not None:
            ip, port = a
            cfg["hands"][side] = {**cfg["hands"].get(side, {"unit": 1}), "ip": ip, "port": port or int(cfg["hands"].get(side, {}).get("port", 6000))}
    return cfg


def hand_tcp_address(spec: str) -> tuple[str, int | None] | None:
    """``(ip, port or None)`` of a hand spec (``tcp:ip[:port]``, ``ip``, ``ip:port``); None for an empty, ``serial:``
    or ``rtu:`` spec.

    Example:
        >>> hand_tcp_address("tcp:192.168.123.211"), hand_tcp_address("10.0.0.5:6001"), hand_tcp_address("")
        (('192.168.123.211', None), ('10.0.0.5', 6001), None)
    """
    v = spec.strip()
    if not v or v.split(":", 1)[0] in ("serial", "rtu"):
        return None
    if v.startswith("tcp:"):
        v = v[4:]
    ip, _, port = v.partition(":")
    return (ip, int(port) if port else None) if ip else None


class InspireHandActuator:
    """``HandActuator`` (module docstring).

    Args:
        approval: ``real.approval.ApprovalGate`` (anything with ``ask_async``).
        hosts: ``configs/real/hosts.env`` values (hand address overrides).
        transport_factory: ``(side, addr) -> transport`` (default ``real.gripper.ModbusTCP(ip, port, unit)``); tests pass
            ``FakeModbus``.
        timeout_s: the jaw's settle timeout (default the driver's ``timeout_s``).
        squeeze_settle_s: wait after the squeeze command of a planned grasp before the result is read
            (``configs/taskloop_loop.yaml`` ``pick.squeeze_settle_s``).

    Example: see the module docstring.
    """

    def __init__(self, approval: Any, hosts: dict[str, str] | None = None, *,
                 transport_factory: Callable[[str, dict[str, Any]], Any] | None = None, timeout_s: float | None = None,
                 squeeze_settle_s: float = 0.5) -> None:  # fmt: skip
        self.approval, self.cfg, self.timeout_s, self.squeeze_settle_s = approval, gripper_cfg(hosts), timeout_s, float(squeeze_settle_s)
        if transport_factory is None:
            from agentic_humanoids.real.gripper import ModbusTCP

            def transport_factory(side: str, a: dict[str, Any]) -> Any:
                return ModbusTCP(a["ip"], int(a.get("port", 6000)), int(a.get("unit", 1)))

        self.transport_factory = transport_factory
        self.log: list[dict[str, Any]] = []

    def _act(self, cmd: HandCommand, width: float) -> dict[str, Any]:
        """Blocking: configure, command, wait (contact stop); runs on a daemon thread."""
        from agentic_humanoids.real.gripper import InspireHand

        addr = self.cfg["hands"][cmd.hand]
        hand = InspireHand(self.transport_factory(cmd.hand, addr), self.cfg)
        t0 = time.monotonic()
        hand.configure()
        from agentic_humanoids.real.gripper import width_of

        closing = cmd.action in ("grasp", "close")
        squeeze = cmd.squeeze_registers if closing else None
        preshape = [int(max(0, min(1000, int(v)))) for v in cmd.registers] if cmd.registers and not closing else None
        per_finger = None if squeeze else finger_targets(cmd, self.cfg)
        if preshape is not None or per_finger is not None:  # explicit registers: a pre-shape, or per-finger close targets
            a = preshape if preshape is not None else per_finger
            hand.transport.write(hand.r["angle_set"], a)  # same contact stop as set_width (InspireHand watches ``_target``)
            hand._target, hand._closing, hand.contact, hand.peak_force = list(a), False, {}, [0] * 6
            sent, width = list(a), width_of(a, self.cfg)
        else:
            sent = hand.set_width(width)
        measured, secs = hand.wait(width, self.timeout_s)
        out: dict[str, Any] = {"contact_angles": {int(k): int(v) for k, v in hand.contact.items()}}
        if squeeze:  # the measured close of a planned grasp (module docstring, 2): squeeze from where the fingers met it
            sq = squeeze_after_contact(list(hand._target or sent), hand.contact, squeeze)
            if cmd.force_set_registers:
                hand.transport.write(hand.r["force_set"], [int(v) for v in cmd.force_set_registers])
            hand.transport.write(hand.r["angle_set"], sq)
            time.sleep(self.squeeze_settle_s)
            out.update(squeeze_sent=sq, force_set=cmd.force_set_registers, forces_after_contact_stop=list(hand.peak_force))
            measured = hand.width()
        return {"hand": cmd.hand, "ip": addr.get("ip"), "target": width, "sent": sent, "measured": round(float(measured), 3),
                "seconds": secs, "contact": sorted(hand.contact), "peak_force": list(hand.peak_force),
                "forces": hand.forces(), "angles": hand.angles(), "total_s": round(time.monotonic() - t0, 2), **out}  # fmt: skip

    async def approve_and_act(self, cmd: HandCommand, summary: str) -> ExecutionResult:
        """Card (always shown), then the jaw command; never raises (a hand that does not answer = ``stop="error"``).

        Example: see the module docstring.
        """
        from agentic_humanoids.real.robot_link import in_daemon_thread

        mid = f"hand_{cmd.hand}_{cmd.action}"
        width = jaw_target(cmd)
        addr = self.cfg["hands"].get(cmd.hand, {})
        details = {"moves_robot": True, "hand": cmd.hand, "address": f"{addr.get('ip')}:{addr.get('port')}",
                   "action": cmd.action, "grasp_type": cmd.grasp_type, "jaw opening": f"{width:.2f} (0 closed, 1 open)",
                   "planned finger targets": cmd.close_targets,
                   "execution": "Modbus command to the Inspire hand after Approve"}  # fmt: skip
        if cmd.registers and cmd.action in ("open", "release"):
            details["pre-shape registers"] = list(cmd.registers)
        if cmd.squeeze_registers and cmd.action in ("grasp", "close"):
            details["close"] = (f"jaw close with the contact stop, then squeeze {list(cmd.squeeze_registers)} registers past each "
                                f"contact at force set {list(cmd.force_set_registers) if cmd.force_set_registers else 'unchanged'}")  # fmt: skip
        ok, note = await self.approval.ask_async("hand", cmd.model_dump(mode="json"), summary, details, always=True)
        if not ok:
            return ExecutionResult(motion_id=mid, approved=False, stop="rejected", note=note)
        try:
            r = await in_daemon_thread(self._act, cmd, width)
        except Exception as e:  # noqa: BLE001 - a hand that does not answer is a failed action, not a crash
            log.warning("hand %s %s failed: %s", cmd.hand, cmd.action, e)
            self.log.append({"cmd": cmd.model_dump(mode="json"), "error": str(e)})
            return ExecutionResult(motion_id=mid, approved=True, completed=False, stop="error",
                                   note=f"hand {cmd.hand} ({addr.get('ip')}) did not answer: {e}"[:500])  # fmt: skip
        self.log.append({"cmd": cmd.model_dump(mode="json"), **r})
        contact = f"; contact on fingers {r['contact']}" if r["contact"] else ""
        if "squeeze_sent" in r:
            contact += f"; squeezed to {r['squeeze_sent']}" + (f" at force set {r['force_set'][0]}" if r.get("force_set") else "")
        return ExecutionResult(motion_id=mid, approved=True, streamed=True, completed=True, duration_s=r["total_s"],
                               note=(f"{cmd.hand} hand {cmd.action}: opening {r['measured']:.2f} (target {r['target']:.2f}) after "
                                     f"{r['seconds']} s{contact}; peak forces {r['peak_force']}")[:500])  # fmt: skip
