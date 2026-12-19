"""The task loop's ``HandActuator`` for the real Inspire hands: an always-shown approval card, then a jaw command over
Modbus TCP (``real.gripper.InspireHand``, the hands' own network addresses), with the driver's contact stop.

**Commanding is on** (``configs/taskloop_loop.yaml`` ``robot_io.hands_command: true``): the hand-address → wrist
mapping (left ``.210``, right ``.211``) was confirmed on the robot 2026-12-07 (docs/inspire_hands.md section 8: a handle across the left palm -> .210 HELD, across the right palm -> .211 HELD). With ``false``
the wiring uses ``wiring.NoStreamHandActuator`` and every hand card says why nothing is sent.

Action → jaw opening (``InspireHand.set_width``, 0 = closed, 1 = open): ``open`` / ``release`` → 1.0; ``close`` /
``grasp`` → ``1 - closing`` (``HandCommand.closing``, 1.0 = fully closed; a held object stops the fingers earlier
through the contact stop). The result notes the measured opening, the fingers that stopped on contact and the peak
forces; C3 / C4 / C8 are then decided by the loop from the force readings (tactile gates), not from this note.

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
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable

from agentic_humanoids.taskloop.interfaces import ExecutionResult, HandCommand

__all__ = ["InspireHandActuator", "jaw_target", "finger_targets", "gripper_cfg", "hand_tcp_address"]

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

    Example: see the module docstring.
    """

    def __init__(self, approval: Any, hosts: dict[str, str] | None = None, *,
                 transport_factory: Callable[[str, dict[str, Any]], Any] | None = None, timeout_s: float | None = None) -> None:  # fmt: skip
        self.approval, self.cfg, self.timeout_s = approval, gripper_cfg(hosts), timeout_s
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
        per_finger = finger_targets(cmd, self.cfg)
        if per_finger is None:
            sent = hand.set_width(width)
        else:  # a planned grasp: per-finger targets, same contact stop as set_width (InspireHand watches ``_target``)
            from agentic_humanoids.real.gripper import width_of

            hand.transport.write(hand.r["angle_set"], per_finger)
            hand._target, hand._closing, hand.contact, hand.peak_force = list(per_finger), False, {}, [0] * 6
            sent, width = per_finger, width_of(per_finger, self.cfg)
        measured, secs = hand.wait(width, self.timeout_s)
        return {"hand": cmd.hand, "ip": addr.get("ip"), "target": width, "sent": sent, "measured": round(float(measured), 3),
                "seconds": secs, "contact": sorted(hand.contact), "peak_force": list(hand.peak_force),
                "forces": hand.forces(), "angles": hand.angles(), "total_s": round(time.monotonic() - t0, 2)}  # fmt: skip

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
        return ExecutionResult(motion_id=mid, approved=True, streamed=True, completed=True, duration_s=r["total_s"],
                               note=(f"{cmd.hand} hand {cmd.action}: opening {r['measured']:.2f} (target {width:.2f}) after "
                                     f"{r['seconds']} s{contact}; peak forces {r['peak_force']}")[:500])  # fmt: skip
