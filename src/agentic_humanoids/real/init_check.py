"""Read-only bring-up checklist of the live UI's real-robot mode (the header's "Real robot" switch, "Re-init", and the
first part of **Init**).

The checks are independent, so they run **concurrently** (:func:`asyncio.gather`), each under its own timeout
(``real.bringup.check_timeouts``). Every check is one tool call in the chat: all ``tool_call_start`` cards appear at
once, each ``tool_call_result`` (summary PASS / FAIL / SKIPPED) as soon as that check finishes, plus ``sensor_call``
cards where there is a reading (emitted with the check's own ``call_id``, so concurrent checks never mix them up). The
closing checklist message lists the checks in the fixed order below, whatever order they finished in:

1. ``network``: ping every robot-network host named in ``configs/real/hosts.env`` (``AH_ROBOT``, ``AH_ROBOT_RS_HOST``,
   ``AH_HAND_LEFT`` / ``AH_HAND_RIGHT`` ``tcp:`` hands) and the LiDAR of ``library/sensors.yaml`` (pings concurrent too).
2. ``head_camera``: ``rs_stream_server.py`` on PC2 (``AH_ROBOT_RS_HOST:AH_ROBOT_RS_PORT``); when the port is closed and
   ``AH_ROBOT_PC2`` (ssh login, key auth) is set, start it there detached (``setsid nohup``), then grab one frame.
3. ``lowstate``: one ``g1_task.sh capture-lowstate`` -> IMU + joint cards (``perception.sensors``).
4. ``hands``: Inspire hand angles + forces (Modbus **reads** only; ``perception.sensors`` ``hand_angles`` / ``hand_force``).
5. ``perception``: the UI server's preloaded detector + SAM (``/api/perception/status``, ``real.ask``).
6. ``controller``: is the SONIC deploy controller (``g1_deploy_onnx_``) running on the robot? Reported, never started.
7. ``locomotion``: Unitree's built-in locomotion mode (``MotionSwitcherClient.CheckMode``; read only, never released here).
8. ``robot_tools``: every script in ``$AH_ROBOT_DIR/ah_tools`` accepts the commands this code sends it (its ``--help``
   names each word of ``real.bringup.tool_requirements``; :mod:`~agentic_humanoids.real.robot_tools`). A copy pushed
   from another branch without ``sonic_planner.py release`` made every streamed motion soft-stop SONIC (2026-12-11).

Robot commands go over the run's :class:`~agentic_humanoids.real.robot_link.RobotLink` (one ssh connection) and are
logged with their full output (``commands.jsonl``); blocking reads that have no async API (Modbus, the rs_stream
frame, the perception HTTP status) run on daemon threads (:func:`~agentic_humanoids.real.robot_link.in_daemon_thread`),
so a timed-out or cancelled check cannot keep the process alive. Nothing here moves the robot or writes a hand
register. Dry run: the robot checks are ``skipped`` and nothing touches the robot.

Example (dry run; the perception check has no server: skipped):
    >>> import asyncio, tempfile
    >>> from pathlib import Path
    >>> from agentic_humanoids.common.events import EventEmitter
    >>> from agentic_humanoids.real.robot_init import BringupContext
    >>> d = Path(tempfile.mkdtemp()); ctx = BringupContext(EventEmitter.for_run(d, "init"), {}, d, dry_run=True)
    >>> async def no_cards(): return []
    >>> res = asyncio.run(run_init(ctx, None, CheckSources(lowstate_cards=no_cards)))
    >>> [(r["step"], r["status"]) for r in res["steps"]]  # doctest: +NORMALIZE_WHITESPACE
    [('network', 'skipped'), ('head_camera', 'skipped'), ('lowstate', 'skipped'), ('hands', 'skipped'),
     ('perception', 'skipped'), ('generation', 'skipped'), ('controller', 'skipped'), ('locomotion', 'skipped'),
     ('robot_tools', 'skipped')]
"""

from __future__ import annotations

import asyncio
import logging
import shlex
import socket
import subprocess
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from agentic_humanoids.real.robot_init import (BringupContext, StepFailed, controller_running_command, loco_mode_command,
                                               parse_loco_mode, step_card)  # fmt: skip
from agentic_humanoids.real.robot_link import RobotLink, in_daemon_thread, run_local
from agentic_humanoids.real.run_log import LOGGER_NAME, step_scope

__all__ = ["robot_hosts", "ping", "ping_async", "port_open", "port_open_async", "rs_start_command", "CheckSources", "run_init",
           "CHECKS"]  # fmt: skip

log = logging.getLogger(LOGGER_NAME + ".checks")

#: the checks, in the order of the closing summary: (name, title)
CHECKS = (("network", "robot network (ping)"), ("head_camera", "head camera (rs_stream on PC2)"),
          ("lowstate", "joints + IMU (rt/lowstate)"), ("hands", "Inspire hands (read-only)"),
          ("perception", "perception models (GPU)"), ("generation", "live DreamControl (API-1 on the GPU, warm-up)"),
          ("controller", "SONIC controller status"),
          ("locomotion", "Unitree built-in locomotion mode (read-only)"),
          ("robot_tools", "robot tools accept this code's commands (read-only)"))  # fmt: skip


def _host(v: str | None) -> str | None:
    if not v:
        return None
    v = v.split("@", 1)[-1]
    return v[4:] if v.startswith("tcp:") else (None if ":" in v and v.split(":")[0] in ("serial", "rtu") else v)


def robot_hosts(hosts: dict[str, str], lidar_host: str | None = None) -> dict[str, str]:
    """``{name: address}`` to ping, from the hosts.env values (and the LiDAR address of ``library/sensors.yaml``).

    Example:
        >>> robot_hosts({"AH_ROBOT": "unitree@10.0.0.161", "AH_ROBOT_RS_HOST": "10.0.0.164", "AH_HAND_LEFT": "tcp:10.0.0.210",
        ...              "AH_HAND_RIGHT": "serial:/dev/ttyUSB1"}, "10.0.0.120")
        {'motion PC (AH_ROBOT)': '10.0.0.161', 'PC2 camera (AH_ROBOT_RS_HOST)': '10.0.0.164', 'left hand': '10.0.0.210', 'lidar': '10.0.0.120'}
    """
    out: dict[str, str] = {}
    for name, key in (("motion PC (AH_ROBOT)", "AH_ROBOT"), ("PC2 camera (AH_ROBOT_RS_HOST)", "AH_ROBOT_RS_HOST"),
                      ("left hand", "AH_HAND_LEFT"), ("right hand", "AH_HAND_RIGHT")):  # fmt: skip
        h = _host(hosts.get(key))
        if h and not h.startswith("/"):
            out[name] = h
    if lidar_host:
        out["lidar"] = lidar_host
    return out


def _ping_argv(host: str, timeout_s: float) -> list[str]:
    return ["ping", "-c", "1", "-W", str(max(1, int(round(timeout_s)))), host]


def ping(host: str, timeout_s: float = 1.0) -> tuple[bool, float | None]:
    """One ICMP echo (system ``ping``, blocking): (reachable, round-trip ms). The checklist uses :func:`ping_async`.

    Example::

        ping("127.0.0.1")     # (True, 0.05)
    """
    t0 = time.time()
    try:
        r = subprocess.run(_ping_argv(host, timeout_s), capture_output=True, text=True, timeout=timeout_s + 2)
    except (OSError, subprocess.TimeoutExpired):
        return False, None
    return r.returncode == 0, round(1000 * (time.time() - t0), 1)


async def ping_async(host: str, timeout_s: float = 1.0, **kw: Any) -> tuple[bool, float | None]:
    """:func:`ping` without blocking the event loop (killed on timeout / cancellation; ``kw``: :func:`run_local` logging).

    Example::

        asyncio.run(ping_async("127.0.0.1"))     # (True, 2.1)
    """
    r = await run_local(_ping_argv(host, timeout_s), timeout=timeout_s + 2, **kw)
    return r.ok, (round(1000 * r.duration_s, 1) if r.ok else None)


def port_open(host: str, port: int, timeout_s: float = 1.0) -> bool:
    """TCP connect test (blocking).

    Example:
        >>> port_open("127.0.0.1", 9, 0.2)
        False
    """
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False


async def port_open_async(host: str, port: int, timeout_s: float = 1.0) -> bool:
    """TCP connect test on the event loop.

    Example:
        >>> asyncio.run(port_open_async("127.0.0.1", 9, 0.2))
        False
    """
    try:
        _, w = await asyncio.wait_for(asyncio.open_connection(host, int(port)), timeout_s)
    except (OSError, asyncio.TimeoutError):
        return False
    w.close()
    try:
        await w.wait_closed()
    except OSError:
        pass
    return True


def rs_start_command(rs_dir: str = "~") -> str:
    """Remote shell command that starts ``rs_stream_server.py`` on PC2 detached, so ssh returns at once.

    Example:
        >>> rs_start_command()
        'cd ~ && setsid nohup python3 rs_stream_server.py >rs_stream_server.log 2>&1 < /dev/null &'
    """
    d = rs_dir if rs_dir.startswith("~") else shlex.quote(rs_dir)
    return f"cd {d} && setsid nohup python3 rs_stream_server.py >rs_stream_server.log 2>&1 < /dev/null &"


@dataclass
class CheckSources:
    """Where the checks read from (``scripts/real/ui_run.py`` builds them).

    ``lowstate_cards``: async, the IMU + joint ``sensor_call`` fields (one ``capture-lowstate``). ``frame``: blocking,
    one rs_stream RGB-D frame dict or None. ``perception_status``: blocking, the UI server's perception status (None:
    no server). ``hand_cards``: blocking, hand ``sensor_call`` fields (None: no hands). ``lidar_host``: LiDAR address.
    ``lidar_card``: blocking, one LiDAR reading's ``sensor_call`` fields (receive-only; its point count joins the
    network check when the LiDAR answers ping; a failed read is reported there, never fails the check).

    ``generation``: async, live DreamControl up + warm-up submitted (``taskloop.motion.warm``); None: skipped.

    Example: see the module docstring.
    """

    lowstate_cards: Callable[[], Awaitable[list[dict[str, Any]]]]
    frame: Callable[[], dict[str, Any] | None] | None = None
    perception_status: Callable[[], dict[str, Any]] | None = None
    hand_cards: Callable[[], list[dict[str, Any]]] | None = None
    lidar_host: str | None = None
    generation: Callable[[], Awaitable[tuple[str, str, dict[str, Any]]]] | None = None
    lidar_card: Callable[[], dict[str, Any]] | None = None


async def run_init(ctx: BringupContext, link: RobotLink | None, src: CheckSources, *, close: bool = True,
                   commands: Any = None) -> dict[str, Any]:  # fmt: skip
    """Run the checklist (module docstring) concurrently and, with ``close``, close the run (``session_state`` +
    ``task_complete``). ``link``: the run's link to ``AH_ROBOT`` (None in a dry run or without ``AH_ROBOT``);
    ``commands``: the run's ``commands.jsonl`` writer (local commands and the PC2 link log there too). Returns
    ``{"ok", "steps"}`` with ``steps`` in :data:`CHECKS` order. ``close=False`` (the Init button's bring-up continues
    after the checks): no ``session_state`` / ``task_complete``. Cancellation propagates (open cards are closed first).

    Example: see the module docstring.
    """
    from agentic_humanoids.orchestrator.sensor_calls import camera_sensor_call, sensor_call_fields

    em, hosts, dry, cfg = ctx.em, ctx.hosts, ctx.dry_run, ctx.cfg

    def card(cid: str, fields: dict[str, Any]) -> None:
        em.emit("sensor_call", **{**fields, "call_id": cid})

    async def network(cid: str) -> tuple[str, str, dict[str, Any]]:
        if dry:
            return "skipped", "dry run: robot network not checked", {}
        targets = robot_hosts(hosts, src.lidar_host)
        if not targets:
            return "failed", "no robot hosts in configs/real/hosts.env", {}
        res = await asyncio.gather(*(ping_async(h, cfg.ping_timeout_s, commands=commands) for h in targets.values()))
        rows = {n: {"address": targets[n], "reachable": ok, "rtt_ms": ms} for n, (ok, ms) in zip(targets, res, strict=True)}
        card(cid, sensor_call_fields("init_network", "robot_network", "network", backend="ping", values=rows,
                                     summary=", ".join(f"{n} {'ok' if r['reachable'] else 'NO REPLY'}" for n, r in rows.items())))  # fmt: skip
        bad = [n for n, r in rows.items() if not r["reachable"]]
        nums: dict[str, Any] = {"hosts_ok": len(rows) - len(bad), "hosts": len(rows)}
        lid = ""
        if src.lidar_card is not None and rows.get("lidar", {}).get("reachable"):
            lc = await in_daemon_thread(src.lidar_card)
            card(cid, lc)
            v = lc.get("values") or {}
            if lc.get("status") == "failed":
                lid = f"; lidar points NOT received: {str(lc.get('summary', ''))[:160]}"
            else:
                nums |= {"lidar_points": v.get("points"), "lidar_points_per_s": v.get("points_per_s")}
                lid = f"; lidar {v.get('points')} points ({v.get('points_per_s')} /s via {v.get('route')}), floor z {v.get('floor_z_m')} m"
        return ("failed" if bad else "ok"), (f"no reply from {', '.join(bad)}" if bad else f"all {len(rows)} hosts reply") + lid, nums

    async def head_camera(cid: str) -> tuple[str, str, dict[str, Any]]:
        if dry:
            return "skipped", "dry run: the panel shows the recorded / synthetic frames", {}
        host, port = hosts.get("AH_ROBOT_RS_HOST"), int(hosts.get("AH_ROBOT_RS_PORT") or 5005)
        if not host:
            return "failed", "AH_ROBOT_RS_HOST is not set in configs/real/hosts.env", {}
        started = ""
        if not await port_open_async(host, port):
            pc2 = hosts.get("AH_ROBOT_PC2")
            if not pc2:
                return "failed", f"rs_stream_server not listening on {host}:{port} and AH_ROBOT_PC2 (ssh login) not set", {}
            async with RobotLink(pc2, cfg, multiplex=False, commands=commands) as l2:
                r = await l2.run(rs_start_command(hosts.get("AH_ROBOT_RS_DIR") or "~"), timeout=cfg.command_timeout_s)
            if not r.ok:
                raise StepFailed.of(f"could not start rs_stream_server.py on {pc2}", r)
            t0 = time.monotonic()
            while not await port_open_async(host, port):  # a TCP port has no event to wait on: re-try every 0.5 s
                if time.monotonic() - t0 > cfg.rs_wait_s:
                    raise StepFailed(f"started rs_stream_server.py on {pc2} but {host}:{port} is still closed after {cfg.rs_wait_s:g} s",
                                     result=r)  # fmt: skip
                await asyncio.sleep(0.5)
            started = f"started rs_stream_server.py on {pc2}; "
        f = await in_daemon_thread(src.frame) if src.frame is not None else None
        if f is None:
            return "failed", f"{started}{host}:{port} open but no frame arrived", {}
        from agentic_humanoids.real.ask import frame_from_rgbd

        d = f["depth_m"]
        valid = float(((d > 0) & (d < 10)).mean())
        card(cid, camera_sensor_call(frame_from_rgbd(f, "init"), "init_head_camera", [], ctx.run_dir, backend="rs_stream",
                                     summary=f"{f['rgb'].shape[1]}x{f['rgb'].shape[0]}, depth valid {100 * valid:.0f} %",
                                     values={"source": f"{host}:{port}", "depth_valid_pct": round(100 * valid, 1)},
                                     caption="head D435i colour (live panel on the right)"))  # fmt: skip
        return "ok", f"{started}head camera streaming from {host}:{port} ({f['rgb'].shape[1]}x{f['rgb'].shape[0]})", {"depth_valid_pct": round(100 * valid, 1)}

    async def lowstate(cid: str) -> tuple[str, str, dict[str, Any]]:
        cards = await src.lowstate_cards()
        for x in cards:
            card(cid, x)
        bad = [x for x in cards if x.get("status") == "failed"]
        if not cards:
            return "skipped", "no joint / IMU sensors configured", {}
        return ("failed" if bad else "ok"), "; ".join(str(x.get("summary", ""))[:140] for x in cards), {}

    async def hands(cid: str) -> tuple[str, str, dict[str, Any]]:
        if dry or src.hand_cards is None:
            return "skipped", "dry run: hands not read" if dry else "no hands configured", {}
        cards = await in_daemon_thread(src.hand_cards)
        for x in cards:
            card(cid, x)
        bad = [x for x in cards if x.get("status") == "failed"]
        return ("failed" if bad or not cards else "ok"), "; ".join(str(x.get("summary", ""))[:140] for x in cards) or "no reading", {}

    async def perception(cid: str) -> tuple[str, str, dict[str, Any]]:
        if src.perception_status is None:
            return "skipped", "no UI server perception service (models load on the first question)", {}
        t0 = time.monotonic()
        st = await in_daemon_thread(src.perception_status)
        while st.get("state") in ("loading", "not loaded") and time.monotonic() - t0 < cfg.models_wait_s:
            await asyncio.sleep(cfg.models_poll_s)  # the server has no "loaded" notification: re-read its status
            st = await in_daemon_thread(src.perception_status)
        card(cid, sensor_call_fields("init_perception", "perception_models", "models", backend=st.get("grounder"),
                                     values={k: v for k, v in st.items() if v is not None},
                                     summary=f"{st.get('grounder')} {st.get('state')} on {st.get('device')}"))  # fmt: skip
        ok = st.get("state") == "ready"
        return ("ok" if ok else "failed"), (f"{', '.join(st.get('models') or [])} loaded on {st.get('device')} in {st.get('load_s')} s; "
                                            f"depth: {st.get('depth')}" if ok else f"models {st.get('state')}: {st.get('error')}"), \
            {"load_s": st.get("load_s") or 0.0}  # fmt: skip

    async def generation(cid: str) -> tuple[str, str, dict[str, Any]]:
        if dry or src.generation is None:
            return "skipped", "dry run" if dry else "no generation step configured", {}
        return await src.generation()

    async def controller(cid: str) -> tuple[str, str, dict[str, Any]]:
        if dry:
            return "skipped", "dry run", {}
        if link is None:
            return "failed", "AH_ROBOT is not set in configs/real/hosts.env", {}
        r = await link.run(controller_running_command())
        if not r.ok:
            raise StepFailed.of(f"cannot reach {link.target} over ssh", r)
        running = bool(r.stdout.strip())
        return "ok", ("SONIC deploy controller RUNNING: " + r.stdout.splitlines()[0][:120] if running else
                      "SONIC deploy controller not running (Init starts it after approval)"), \
            {"controller_running": 1.0 if running else 0.0}  # fmt: skip

    async def locomotion(cid: str) -> tuple[str, str, dict[str, Any]]:
        if dry:
            return "skipped", "dry run", {}
        if link is None:
            return "failed", "AH_ROBOT is not set in configs/real/hosts.env", {}
        if hosts.get("AH_ROBOT_KIND") == "sim":  # scripts/real/sim/sim_robot.py has no MotionSwitcher service
            return "ok", "sim robot: no Unitree built-in locomotion (low-level control free)", {"builtin_active": 0.0}
        missing = [k for k in ("AH_ROBOT_DIR", "AH_ROBOT_SIM_PY", "AH_ROBOT_CYCLONEDDS_HOME") if not hosts.get(k)]
        if missing:
            return "failed", f"configs/real/hosts.env lacks {', '.join(missing)}", {}
        r = await link.run(loco_mode_command(hosts))
        m = parse_loco_mode(r.stdout)
        if m is None:
            raise StepFailed.of("cannot read the locomotion mode", r)
        name = (m.get("mode") or {}).get("name") or ""
        return "ok", (f"built-in locomotion ACTIVE (mode '{name}'): Init releases it after approval" if name else
                      "built-in locomotion released (low-level control free)"), {"builtin_active": 1.0 if name else 0.0}  # fmt: skip

    async def robot_tools(cid: str) -> tuple[str, str, dict[str, Any]]:
        from agentic_humanoids.real import robot_tools as rt

        if dry:
            return "skipped", "dry run", {}
        if link is None:
            return "failed", "AH_ROBOT is not set in configs/real/hosts.env", {}
        if not hosts.get("AH_ROBOT_DIR"):
            return "failed", "configs/real/hosts.env lacks AH_ROBOT_DIR", {}
        tools_dir = hosts["AH_ROBOT_DIR"].rstrip("/") + "/ah_tools"
        rep = await rt.check(link, tools_dir, cfg.tool_requirements, timeout=cfg.check_timeout("robot_tools"))
        return ("ok" if rep.ok else "failed"), rep.summary(tools_dir), {"tools_bad": len(rep.bad), "tools_differ": len(rep.differ)}

    fns = {"network": network, "head_camera": head_camera, "lowstate": lowstate, "hands": hands, "perception": perception,
           "generation": generation, "controller": controller, "locomotion": locomotion, "robot_tools": robot_tools}  # fmt: skip

    async def one(i: int, name: str) -> dict[str, Any]:
        cid, t0, budget = f"i{i}_{name}", time.time(), cfg.check_timeout(name)
        fail: StepFailed | None = None
        numbers: dict[str, Any] = {}
        with step_scope(name):
            try:
                status, summary, numbers = await asyncio.wait_for(fns[name](cid), budget)
            except asyncio.TimeoutError:
                status, summary = "failed", f"no answer within {budget:g} s (real.bringup.check_timeouts.{name})"
                fail = StepFailed(summary)
            except StepFailed as e:
                status, summary, fail = "failed", e.cause, e
            except asyncio.CancelledError:
                step_card(em, cid, f"init_{name}", "failed", "cancelled (run stopped)", t0, run_name=ctx.run_name)
                raise
            except Exception as e:  # noqa: BLE001 - one failed check never stops the others
                log.exception("check %s crashed", name)
                status, summary = "failed", f"{type(e).__name__}: {e}"[:300]
                fail = StepFailed(summary)
            (log.info if status != "failed" else log.error)("check %s: %s: %s", name, status, fail.cause if fail else summary)
        step_card(em, cid, f"init_{name}", status, summary, t0, run_name=ctx.run_name, fail=fail if status == "failed" else None,
                  data={k: v for k, v in numbers.items() if isinstance(v, (int, float))}, tail_lines=cfg.output_tail_lines)  # fmt: skip
        row = {"step": name, "status": status, "summary": fail.cause if fail else summary}
        if fail is not None and fail.command:
            row["command"] = fail.command
        return row

    em.emit("session_state", state="running", detail="init: read-only robot checks (concurrent)")
    for i, (name, title) in enumerate(CHECKS):
        em.emit("tool_call_start", call_id=f"i{i}_{name}", turn=0, skill=f"init_{name}", tool_kind="perception", args={"check": title})
    t_all = time.monotonic()
    got = await asyncio.gather(*(one(i, n) for i, (n, _) in enumerate(CHECKS)), return_exceptions=True)
    steps: list[dict[str, Any]] = []
    for (name, _), g in zip(CHECKS, got, strict=True):
        if isinstance(g, asyncio.CancelledError):
            raise g
        if isinstance(g, BaseException):  # one() catches Exception: only a BaseException (e.g. SystemExit) lands here
            steps.append({"step": name, "status": "failed", "summary": f"{type(g).__name__}: {g}"[:300]})
        else:
            steps.append(g)
    log.info("checks done in %.2f s (concurrent)", time.monotonic() - t_all)
    failed = [s["step"] for s in steps if s["status"] == "failed"]
    ok = not failed
    headline = ("init: all checks passed" if ok else f"init: {', '.join(failed)} failed") + (" (dry run)" if dry else "")
    mark = {"ok": "PASS", "failed": "FAIL", "skipped": "skipped"}
    em.emit("agent_text", turn=0, text=headline + ":\n" + "\n".join(f"- {s['step']}: {mark[s['status']]} - {s['summary']}" for s in steps))
    if not close:
        return {"ok": ok, "steps": steps}
    em.emit("session_state", state="finished" if ok else "failed", detail=headline)
    em.emit("task_complete", status="done" if ok else "init_failed", stop_reason="init", success=ok, summary=headline,
            metrics={"checks": len(steps), "failed": len(failed)})  # fmt: skip
    return {"ok": ok, "steps": steps}
