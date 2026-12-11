"""Open both Inspire RH56 hands (the robot's default hand pose) over Modbus TCP, for the live UI's **Home** button and
the last step of **Init** (``real.robot_home``, ``real.robot_init``).

Each configured hand gets the force limit and speed of ``real.gripper.DEFAULTS`` / ``configs/real/g1_real.yaml``
``gripper:`` (``InspireHand.configure``), then all six joints are set to ``real.bringup.hand_open_angles`` (default
``[1000] * 6``, the pose of ``scripts/real/hand_task.sh move --pose open``), then the measured angles (``angle_act``,
1000 = open) are polled until every joint is within ``hand_open_tol`` of its target or ``hand_open_timeout_s`` passes.
The hands are commanded concurrently, each on a daemon thread (``real.robot_link.in_daemon_thread``), so a hand that
does not answer only fails its own side. Nothing here raises: every side reports ``ok``, ``angles`` (or ``error``).

Hand addresses: ``hands_cfg`` is the gripper driver's settings with ``hands: {side: {ip, port, unit}}``; the run builds
it with ``taskloop.hands.gripper_cfg(hosts)`` (``AH_HAND_LEFT`` / ``AH_HAND_RIGHT`` of ``configs/real/hosts.env``), and
:func:`hand_sides` leaves out a hand whose hosts.env entry is set empty (as ``hand_task.sh`` does).

Example (two fake hands, one closed; no robot):
    >>> import asyncio
    >>> from agentic_humanoids.real.bringup_config import BringupConfig
    >>> from agentic_humanoids.real.gripper import DEFAULTS, FakeModbus
    >>> fakes = {"left": FakeModbus(), "right": FakeModbus()}; fakes["right"].regs[1546:1552] = [0] * 6
    >>> r = asyncio.run(open_hands(DEFAULTS, BringupConfig(), ["left", "right"], transport_factory=lambda s, a: fakes[s]))
    >>> r["left"]["ok"], r["right"]["angles"], fakes["right"].writes[-1]
    (True, [1000, 1000, 1000, 1000, 1000, 1000], (1486, [1000, 1000, 1000, 1000, 1000, 1000]))
    >>> hands_summary(r)
    (True, 'left [1000, 1000, 1000, 1000, 1000, 1000] open; right [1000, 1000, 1000, 1000, 1000, 1000] open')
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from agentic_humanoids.real.bringup_config import BringupConfig

__all__ = ["HandOpener", "open_hands", "open_one_hand", "hands_summary", "hand_sides"]

#: ``() -> {side: {"ok", "angles" | "error", ...}}``: what Home / Init call to open the hands (injected by the run)
HandOpener = Callable[[], Awaitable[dict[str, dict[str, Any]]]]


def hand_sides(hosts: dict[str, str]) -> list[str]:
    """The hands to command: ``left`` / ``right`` unless hosts.env sets ``AH_HAND_LEFT`` / ``AH_HAND_RIGHT`` to empty, or
    to a ``serial:`` / ``rtu:`` port (not Modbus TCP: ``hand_task.sh`` drives those on the robot).

    Example:
        >>> hand_sides({}), hand_sides({"AH_HAND_LEFT": ""}), hand_sides({"AH_HAND_RIGHT": "serial:/dev/ttyUSB1"})
        (['left', 'right'], ['right'], ['left'])
    """
    out = []
    for side, key in (("left", "AH_HAND_LEFT"), ("right", "AH_HAND_RIGHT")):
        v = hosts.get(key)
        if v is not None and (not v.strip() or v.strip().split(":", 1)[0] in ("serial", "rtu")):
            continue
        out.append(side)
    return out


def open_one_hand(transport: Any, hands_cfg: dict[str, Any], cfg: BringupConfig) -> dict[str, Any]:
    """Blocking: configure one hand, set all six joints to ``cfg.hand_open_angles``, wait until open (or timeout).
    Returns ``{"ok", "angles", "target", "seconds"}``; transport errors propagate (:func:`open_hands` catches them).

    Example:
        >>> from agentic_humanoids.real.gripper import DEFAULTS, FakeModbus
        >>> open_one_hand(FakeModbus(), DEFAULTS, BringupConfig())["angles"]
        [1000, 1000, 1000, 1000, 1000, 1000]
    """
    from agentic_humanoids.real.gripper import InspireHand

    hand = InspireHand(transport, hands_cfg)
    target = [int(a) for a in cfg.hand_open_angles]
    t0 = time.monotonic()
    hand.configure()
    hand.transport.write(hand.r["angle_set"], target)
    while True:
        angles = [int(a) for a in hand.angles()]
        ok = all(abs(a - t) <= cfg.hand_open_tol for a, t in zip(angles, target))
        if ok or time.monotonic() - t0 >= cfg.hand_open_timeout_s:
            return {"ok": ok, "angles": angles, "target": target, "seconds": round(time.monotonic() - t0, 2)}
        time.sleep(cfg.hand_open_poll_s)


async def open_hands(hands_cfg: dict[str, Any], cfg: BringupConfig, sides: Sequence[str], *,
                     transport_factory: Callable[[str, dict[str, Any]], Any] | None = None) -> dict[str, dict[str, Any]]:  # fmt: skip
    """Open the hands of ``sides`` concurrently; ``{side: {"ok", "angles", "ip", ...} | {"ok": False, "error", "ip"}}``.
    ``transport_factory(side, addr)``: default ``real.gripper.ModbusTCP(ip, port, unit, cfg.hand_connect_timeout_s)``.
    The wait per hand is bounded by ``hand_open_timeout_s`` plus a few Modbus timeouts.

    Example: see the module docstring.
    """
    from agentic_humanoids.real.robot_link import in_daemon_thread

    if transport_factory is None:
        from agentic_humanoids.real.gripper import ModbusTCP

        def transport_factory(side: str, a: dict[str, Any]) -> Any:
            return ModbusTCP(a["ip"], int(a.get("port", 6000)), int(a.get("unit", 1)), cfg.hand_connect_timeout_s)

    async def one(side: str) -> dict[str, Any]:
        addr = (hands_cfg.get("hands") or {}).get(side)
        if not addr:
            return {"ok": False, "error": f"no address for the {side} hand"}
        where = f"{addr.get('ip')}:{addr.get('port', 6000)}"
        budget = cfg.hand_open_timeout_s + 6 * cfg.hand_connect_timeout_s + 1.0
        try:
            r = await asyncio.wait_for(in_daemon_thread(open_one_hand, transport_factory(side, addr), hands_cfg, cfg), budget)
        except Exception as e:  # noqa: BLE001 - a hand that does not answer fails its own side only
            return {"ok": False, "ip": where, "error": f"{type(e).__name__}: {e}"[:200] if str(e) else type(e).__name__}
        return {**r, "ip": where}

    res = await asyncio.gather(*(one(s) for s in sides))
    return dict(zip(sides, res))


def hands_summary(res: dict[str, dict[str, Any]]) -> tuple[bool, str]:
    """``(all open, one line)`` for the chat card: each hand's measured angles (1000 = open) or its error.

    Example:
        >>> hands_summary({"left": {"ok": False, "angles": [1000, 1000, 400, 1000, 1000, 1000]}, "right": {"ok": False, "ip": "x:6000", "error": "timeout"}})
        (False, 'left [1000, 1000, 400, 1000, 1000, 1000] NOT open; right (x:6000) did not answer: timeout')
        >>> hands_summary({})
        (False, 'no hand configured (AH_HAND_LEFT / AH_HAND_RIGHT)')
    """
    if not res:
        return False, "no hand configured (AH_HAND_LEFT / AH_HAND_RIGHT)"
    parts = []
    for side, r in res.items():
        if "angles" in r:
            parts.append(f"{side} {r['angles']} {'open' if r['ok'] else 'NOT open'}")
        else:
            parts.append(f"{side} ({r.get('ip', '?')}) did not answer: {r.get('error')}")
    return all(r.get("ok") for r in res.values()), "; ".join(parts)
