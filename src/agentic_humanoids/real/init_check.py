"""Read-only bring-up checklist of the live UI's real-robot mode (the header's "Real robot" switch and "Re-init").

Each step is one tool call in the chat (``tool_call_start`` -> ``tool_call_result`` whose summary starts PASS / FAIL /
SKIPPED) plus a ``sensor_call`` card where there is a reading; a closing checklist message lists them all:

1. ``network``: ping every robot-network host named in ``configs/real/hosts.env`` (``AH_ROBOT``, ``AH_ROBOT_RS_HOST``,
   ``AH_HAND_LEFT`` / ``AH_HAND_RIGHT`` ``tcp:`` hands) and the LiDAR of ``configs/sensors.yaml``.
2. ``head_camera``: ``rs_stream_server.py`` on PC2 (``AH_ROBOT_RS_HOST:AH_ROBOT_RS_PORT``); when the port is closed and
   ``AH_ROBOT_PC2`` (ssh login, key auth) is set, start it there detached (``setsid nohup``), then grab one frame.
3. ``lowstate``: one ``g1_task.sh capture-lowstate`` -> IMU + joint cards (``perception.sensors``).
4. ``hands``: Inspire hand angles + forces (Modbus **reads** only; ``perception.sensors`` ``hand_angles`` / ``hand_force``).
5. ``perception``: the UI server's preloaded detector + SAM (``/api/perception/status``, ``real.ask``).
6. ``controller``: is the SONIC deploy controller (``g1_deploy_onnx_``) running on the robot? Reported, never started.

Nothing here moves the robot or writes a hand register. Dry run: the robot steps are ``skipped``.

Example (dry run; the perception step has no server: skipped):
    >>> import tempfile
    >>> from types import SimpleNamespace as NS
    >>> from agentic_humanoids.common.events import EventEmitter
    >>> d = tempfile.mkdtemp(); em = EventEmitter.for_run(d, "init")
    >>> c = NS(a=NS(dry_run=True), em=em, hosts={}, run_dir=__import__("pathlib").Path(d), env={}, log=None, name="init")
    >>> res = run_init(c, lowstate_cards=lambda: [], frame=lambda: None, perception_status=None)
    >>> [(r["step"], r["status"]) for r in res["steps"]]  # doctest: +NORMALIZE_WHITESPACE
    [('network', 'skipped'), ('head_camera', 'skipped'), ('lowstate', 'skipped'), ('hands', 'skipped'),
     ('perception', 'skipped'), ('controller', 'skipped')]
"""

from __future__ import annotations

import shlex
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

__all__ = ["robot_hosts", "ping", "port_open", "rs_start_command", "run_init"]

SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5"]


def _host(v: str | None) -> str | None:
    if not v:
        return None
    v = v.split("@", 1)[-1]
    return v[4:] if v.startswith("tcp:") else (None if ":" in v and v.split(":")[0] in ("serial", "rtu") else v)


def robot_hosts(hosts: dict[str, str], lidar_host: str | None = None) -> dict[str, str]:
    """``{name: address}`` to ping, from the hosts.env values (and the LiDAR address of ``configs/sensors.yaml``).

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


def ping(host: str, timeout_s: float = 1.0) -> tuple[bool, float | None]:
    """One ICMP echo (system ``ping``): (reachable, round-trip ms).

    Example::

        ping("127.0.0.1")     # (True, 0.05)
    """
    t0 = time.time()
    try:
        r = subprocess.run(["ping", "-c", "1", "-W", str(max(1, int(round(timeout_s)))), host], capture_output=True, text=True,
                           timeout=timeout_s + 2)  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return False, None
    return r.returncode == 0, round(1000 * (time.time() - t0), 1)


def port_open(host: str, port: int, timeout_s: float = 1.0) -> bool:
    """TCP connect test.

    Example:
        >>> port_open("127.0.0.1", 9, 0.2)
        False
    """
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False


def rs_start_command(rs_dir: str = "~") -> str:
    """Remote shell command that starts ``rs_stream_server.py`` on PC2 detached, so ssh returns at once.

    Example:
        >>> rs_start_command()
        'cd ~ && setsid nohup python3 rs_stream_server.py >rs_stream_server.log 2>&1 < /dev/null &'
    """
    d = rs_dir if rs_dir.startswith("~") else shlex.quote(rs_dir)
    return f"cd {d} && setsid nohup python3 rs_stream_server.py >rs_stream_server.log 2>&1 < /dev/null &"


def _sh(argv: list[str], timeout: float) -> tuple[int, str]:
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()[-300:]
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, f"{type(e).__name__}: {e}"[:300]


def run_init(c: Any, lowstate_cards: Callable[[], list[dict[str, Any]]], frame: Callable[[], dict[str, Any] | None],
             perception_status: Callable[[], dict[str, Any]] | None, hand_cards: Callable[[], list[dict[str, Any]]] | None = None,
             lidar_host: str | None = None, ping_timeout_s: float = 1.0, rs_wait_s: float = 10.0,
             models_wait_s: float = 180.0, close: bool = True) -> dict[str, Any]:  # fmt: skip
    """Run the checklist (module docstring) and close the run (``session_state`` + ``task_complete``). ``c``: the run
    context of ``scripts/real/ui_run.py`` (``a.dry_run``, ``em``, ``hosts``, ``run_dir``). Returns ``{"ok", "steps"}``.
    ``close=False`` (the Init button's bring-up continues after the checks): no ``session_state`` / ``task_complete``.

    Example: see the module docstring.
    """
    from agentic_humanoids.orchestrator.sensor_calls import camera_sensor_call, sensor_call_fields

    em, hosts, dry = c.em, c.hosts, bool(c.a.dry_run)
    steps: list[dict[str, Any]] = []

    def step(i: int, name: str, title: str, fn: Callable[[], tuple[str, str, dict[str, Any]]]) -> None:
        cid = f"i{i}_{name}"
        with em.call_scope(cid):
            em.emit("tool_call_start", call_id=cid, turn=0, skill=f"init_{name}", tool_kind="perception", args={"check": title})
            t0 = time.time()
            try:
                status, summary, numbers = fn()
            except Exception as e:  # noqa: BLE001 - one failed check never stops the list
                status, summary, numbers = "failed", f"{type(e).__name__}: {e}"[:300], {}
            dt = time.time() - t0
            mark = {"ok": "PASS", "failed": "FAIL", "skipped": "SKIPPED"}[status]
            em.emit("tool_call_result", call_id=cid, turn=0, skill=f"init_{name}", status="failed" if status == "failed" else "ok",
                    error_code="INIT_CHECK_FAILED" if status == "failed" else None, summary=f"{mark}: {summary}"[:300], duration_s=dt,
                    data={"check": status, **{k: v for k, v in numbers.items() if isinstance(v, (int, float))}})  # fmt: skip
        steps.append({"step": name, "status": status, "summary": summary})

    def network():
        if dry:
            return "skipped", "dry run: robot network not checked", {}
        targets = robot_hosts(hosts, lidar_host)
        if not targets:
            return "failed", "no robot hosts in configs/real/hosts.env", {}
        with ThreadPoolExecutor(len(targets)) as ex:
            res = dict(zip(targets, ex.map(lambda h: ping(h, ping_timeout_s), targets.values())))
        rows = {n: {"address": targets[n], "reachable": ok, "rtt_ms": ms} for n, (ok, ms) in res.items()}
        em.emit("sensor_call", **sensor_call_fields("init_network", "robot_network", "network", backend="ping", values=rows,
                                                    summary=", ".join(f"{n} {'ok' if r['reachable'] else 'NO REPLY'}" for n, r in rows.items())))  # fmt: skip
        bad = [n for n, r in rows.items() if not r["reachable"]]
        return ("failed" if bad else "ok"), (f"no reply from {', '.join(bad)}" if bad else f"all {len(rows)} hosts reply"), \
            {"hosts_ok": len(rows) - len(bad), "hosts": len(rows)}

    def head_camera():
        if dry:
            return "skipped", "dry run: the panel shows the recorded / synthetic frames", {}
        host, port = hosts.get("AH_ROBOT_RS_HOST"), int(hosts.get("AH_ROBOT_RS_PORT") or 5005)
        if not host:
            return "failed", "AH_ROBOT_RS_HOST is not set in configs/real/hosts.env", {}
        started = ""
        if not port_open(host, port):
            pc2 = hosts.get("AH_ROBOT_PC2")
            if not pc2:
                return "failed", f"rs_stream_server not listening on {host}:{port} and AH_ROBOT_PC2 (ssh login) not set", {}
            rc, out = _sh([*SSH, pc2, rs_start_command(hosts.get("AH_ROBOT_RS_DIR") or "~")], 20)
            t0 = time.time()
            while time.time() - t0 < rs_wait_s and not port_open(host, port):
                time.sleep(0.5)
            if not port_open(host, port):
                return "failed", f"started rs_stream_server.py on {pc2} (ssh exit {rc}) but {host}:{port} is still closed: {out}", {}
            started = f"started rs_stream_server.py on {pc2}; "
        f = frame()
        if f is None:
            return "failed", f"{started}{host}:{port} open but no frame arrived", {}
        from agentic_humanoids.real.ask import frame_from_rgbd

        d = f["depth_m"]
        valid = float(((d > 0) & (d < 10)).mean())
        em.emit("sensor_call", **camera_sensor_call(frame_from_rgbd(f, "init"), "init_head_camera", [], c.run_dir, backend="rs_stream",
                                                    summary=f"{f['rgb'].shape[1]}x{f['rgb'].shape[0]}, depth valid {100 * valid:.0f} %",
                                                    values={"source": f"{host}:{port}", "depth_valid_pct": round(100 * valid, 1)},
                                                    caption="head D435i colour (live panel on the right)"))  # fmt: skip
        return "ok", f"{started}head camera streaming from {host}:{port} ({f['rgb'].shape[1]}x{f['rgb'].shape[0]})", {"depth_valid_pct": round(100 * valid, 1)}

    def lowstate():
        cards = lowstate_cards()
        for card in cards:
            em.emit("sensor_call", **card)
        bad = [x for x in cards if x.get("status") == "failed"]
        if not cards:
            return "skipped", "no joint / IMU sensors configured", {}
        return ("failed" if bad else "ok"), "; ".join(str(x.get("summary", ""))[:140] for x in cards), {}

    def hands():
        if dry or hand_cards is None:
            return "skipped", "dry run: hands not read" if dry else "no hands configured", {}
        cards = hand_cards()
        for card in cards:
            em.emit("sensor_call", **card)
        bad = [x for x in cards if x.get("status") == "failed"]
        return ("failed" if bad or not cards else "ok"), "; ".join(str(x.get("summary", ""))[:140] for x in cards) or "no reading", {}

    def perception():
        if perception_status is None:
            return "skipped", "no UI server perception service (models load on the first question)", {}
        t0 = time.time()
        st = perception_status()
        while st.get("state") in ("loading", "not loaded") and time.time() - t0 < models_wait_s:
            time.sleep(2.0)
            st = perception_status()
        em.emit("sensor_call", **sensor_call_fields("init_perception", "perception_models", "models", backend=st.get("grounder"),
                                                    values={k: v for k, v in st.items() if v is not None},
                                                    summary=f"{st.get('grounder')} {st.get('state')} on {st.get('device')}"))  # fmt: skip
        ok = st.get("state") == "ready"
        return ("ok" if ok else "failed"), (f"{', '.join(st.get('models') or [])} loaded on {st.get('device')} in {st.get('load_s')} s; "
                                            f"depth: {st.get('depth')}" if ok else f"models {st.get('state')}: {st.get('error')}"), \
            {"load_s": st.get("load_s") or 0.0}  # fmt: skip

    def controller():
        if dry:
            return "skipped", "dry run", {}
        robot = hosts.get("AH_ROBOT")
        if not robot:
            return "failed", "AH_ROBOT is not set in configs/real/hosts.env", {}
        rc, out = _sh([*SSH, robot, "pgrep -a -x g1_deploy_onnx_ || pgrep -af g1_deploy_onnx || true"], 15)
        if rc != 0:
            return "failed", f"cannot reach {robot} over ssh: {out}", {}
        running = bool(out.strip())
        return "ok", ("SONIC deploy controller RUNNING: " + out.splitlines()[0][:120] if running else
                      "SONIC deploy controller not running (not started by init; start it on the robot when you want motion)"), \
            {"controller_running": 1.0 if running else 0.0}  # fmt: skip

    em.emit("session_state", state="running", detail="init: read-only robot checks")
    for i, (n, t, fn) in enumerate((("network", "robot network (ping)", network), ("head_camera", "head camera (rs_stream on PC2)", head_camera),
                                    ("lowstate", "joints + IMU (rt/lowstate)", lowstate), ("hands", "Inspire hands (read-only)", hands),
                                    ("perception", "perception models (GPU)", perception), ("controller", "SONIC controller status", controller))):  # fmt: skip
        step(i, n, t, fn)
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
