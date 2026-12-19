#!/usr/bin/env python3
"""One real-G1 agent run for the live UI: a typed question is answered from the head camera; a typed ACTION runs the
generic task loop (``agentic_humanoids.taskloop``); quick-action buttons run their fixed command.

Started by the UI server (``python -m agentic_humanoids.ui --real``, ``ui.real_launcher.RealLauncher``) with the typed
text (or a quick-action button: ``--action``); writes ``<out>/events.jsonl`` as each step happens, so the chat page
shows the run live.

Typed text (``--ask on``, default): Claude first looks at the head camera and decides question vs action
(``real.ask``). A question is answered there (no motion, no approval). An action runs the task loop
(:func:`run_taskloop`, ``taskloop.loop.TaskLoop``): Claude declares a plan graph (statically checked), then advances it
through the fixed tool catalogue (locate / explore / grasp_plan / walk / ground_reach / rise / dc_motion / ik_correct /
hand / lidar / reflect / done; it never asks the user and never stops on a failure: a spent budget starts a new
strategy); code runs perception, DreamControl generation (live), the export checks (a hard refusal), the
always-asked approval card of EVERY motion (``moves_robot=True``, approval mode off does not skip it), SONIC streaming
with runtime monitors, HERO verification and IK / regenerate corrections; a rejection ends the task. Robot streaming
only with ``--execute stream`` on a real run; otherwise (``push`` / ``none`` / ``--dry-run``) each motion still shows
its card and nothing is sent (``taskloop.wiring.NoStreamExecutor``). No sim gate in the task loop. The old press
pipeline (``real.plan`` / ``g1_task.sh plan|go``) is not used for typed actions any more.
Approval mode (``--approval on``, the page's toggle) only matters for quick actions that do not move the robot: a step
that moves the robot (every task-loop motion, ``--execute stream``, Stand on a real run) always waits for an explicit
Approve.
Quick actions (``--action stand|raise_right_arm``, ``configs/real/quick_actions.yaml``): no capture / Claude; the
fixed command goes through the same checks, approval and execution (Stand: approval only; it starts the controller only
with ``--execute stream``).
Dry run (``--dry-run``, no robot): questions use a recorded frame (``--frames`` folder of rgbd.npz, or
``--rgbd``/``--lowstate``) or the synthetic scene; quick actions get no deploy writer and no sim check; the task loop
shows every card and streams nothing; nothing is sent to the robot.
Robot bring-up (``--init``: read-only checklist; ``--bringup``: the Init button, ending with both hands open;
``--home``: the Home button, stand straight + open both hands, ``real.robot_home``; ``--action stand``) runs under
``asyncio.run`` (:func:`amain`): checks concurrent, one multiplexed ssh link to the robot (``real.robot_link``), the
approval waits long-poll the UI server, and SIGTERM / SIGINT (the page's Stop) cancel the run cleanly (open commands
killed, ``task_complete`` status ``cancelled``, ssh master closed). Logs in the run folder: ``bringup.log``,
``commands.jsonl`` (every robot command with its full output), ``controller.log``, ``steps.log``, ``job.log``.

Usage:
  <python> scripts/real/ui_run.py --instruction="touch the orange box" --out runs/real/ui_20261210_120000 [--dry-run]
  <python> scripts/real/ui_run.py --instruction="Raise right arm" --action raise_right_arm --out runs/real/ui_x
Sample output (typed action, dry run; with the stub tracks the loop says which component is still missing):
  ui_run: task loop ui_x: done (palm at the bottle); 5 Claude turns, 2 motions -> runs/real/ui_x/events.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command line (see module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--out", required=True, help="run folder (runs/real/<run>)")
    ap.add_argument("--action", default=None, help="quick action of configs/real/quick_actions.yaml instead of Claude")
    ap.add_argument("--dry-run", action="store_true", help="no robot: recorded / synthetic capture, nothing sent")
    ap.add_argument("--frames", default=None, help="dry run: folder of recorded rgbd.npz (+ lowstate.npz)")
    ap.add_argument("--rgbd", default=None)
    ap.add_argument("--lowstate", default=None)
    ap.add_argument("--execute", choices=("none", "push", "stream"), default="push")
    ap.add_argument("--sim-gate", action="store_true",
                    help="opt in: run the advisory MuJoCo sim check on each step (never blocks; shown on the approval card)")
    ap.add_argument("--no-gate", action="store_true", help="no sim check even when configs/real/g1_real.yaml sim_gate.enabled")
    ap.add_argument("--approval", choices=("on", "off"), default="on",
                    help="approval mode at the start: wait for Approve / Reject in the page before each execution step "
                         "(off never skips a step that moves the robot: --execute stream, Stand)")
    ap.add_argument("--max-replans", type=int, default=2, help="unused by typed actions (the task loop's replans: configs/taskloop.yaml retries.max_replans); kept for old callers")
    ap.add_argument("--config", default=None, help="default configs/real/g1_real.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="real-config overrides a.b=value (yaml values)")
    ap.add_argument("--ask", choices=("on", "off"), default="on",
                    help="on: Claude first decides question vs action; a question is answered from the head camera (real.ask)")
    ap.add_argument("--grounder", default="owlv2", help="perception questions without the UI server: hsv | owlv2 | grounding_dino")
    ap.add_argument("--sensor-cards", default="imu,joint_encoders", help="registry sensors shown after an answer ('' = none)")
    ap.add_argument("--init", action="store_true", help="the read-only init checklist (real.init_check) instead of a command")
    ap.add_argument("--bringup", action="store_true",
                    help="the Init button: read-only checklist, then release built-in locomotion, start the SONIC controller, "
                         "stand, open both hands (real.robot_init; each motion step asks for approval even with approval mode off)")
    ap.add_argument("--home", action="store_true",
                    help="the Home button: controller check, ONE approval card, then stand straight (sonic_planner.py release && "
                         "idle) and open both Inspire hands (real.robot_home)")
    return ap.parse_args(argv)


def _overrides(sets: list[str]) -> dict:
    import yaml

    out: dict = {}
    for s in sets:
        k, v = s.split("=", 1)
        d = out
        *head, last = k.split(".")
        for h in head:
            d = d.setdefault(h, {})
        d[last] = yaml.safe_load(v)
    return out


def _sh(argv: list[str], log: Path, env: dict | None = None, timeout: float | None = None) -> tuple[int, str]:
    """Run a command (stdin ``/dev/null``: nothing is ever typed into a prompt), its output appended to ``log``; returns
    (exit code, last lines)."""
    with log.open("a") as fh:
        fh.write(f"\n$ {' '.join(argv)}\n")
        fh.flush()
        try:
            p = subprocess.run(argv, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout,
                               stdin=subprocess.DEVNULL)  # fmt: skip
        except subprocess.TimeoutExpired:
            fh.write("TIMEOUT\n")
            return 124, "timeout"
        fh.write(p.stdout)
    return p.returncode, "\n".join(p.stdout.strip().splitlines()[-6:])


def dry_capture(a: argparse.Namespace, cfg):
    """The dry run's capture: ``--rgbd``/``--lowstate``, else the first recorded rgbd frame of ``--frames`` (lowstate
    from the same folder when there, else the synthetic stance), else the synthetic scene. Returns (capture, source)."""
    import numpy as np

    from agentic_humanoids.real.capture import Capture, load_capture, synthetic_capture

    if a.rgbd and a.lowstate:
        return load_capture(a.rgbd, a.lowstate), f"recorded {Path(a.rgbd).name}"
    if a.frames and Path(a.frames).is_dir():
        for p in sorted(Path(a.frames).rglob("*.npz")):
            with np.load(p) as z:
                if not {"rgb", "depth_m", "K"} <= set(z.files):
                    continue
            low = p.with_name("lowstate.npz")
            if low.exists():
                return load_capture(str(p), str(low)), f"recorded {p.parent.name}/{p.name} + lowstate"
            syn = synthetic_capture(cfg=cfg)
            with np.load(p) as z:
                cap = Capture(rgb=np.asarray(z["rgb"], np.uint8), depth_m=np.asarray(z["depth_m"], float), K=np.asarray(z["K"], float),
                              q29=syn.q29, imu_quat_wxyz=syn.imu_quat_wxyz, stamp=p.name, meta={"lowstate": "synthetic stance"})  # fmt: skip
            return cap, f"recorded {p.name} (lowstate: synthetic stance)"
    return synthetic_capture(cfg=cfg), "synthetic scene"


LOWSTATE_ARGV = ["bash", "scripts/real/g1_task.sh", "capture-lowstate"]


def _lowstate_load(c, rgbd: dict | None):
    """The capture-lowstate result in the run folder as a ``real.capture.Capture`` (the RGB-D part: ``rgbd`` or the
    synthetic scene); None when there is no ``lowstate.npz``."""
    import numpy as np

    from agentic_humanoids.real.capture import load_capture, synthetic_capture

    d = REPO / "runs/real" / c.name
    if not (d / "lowstate.npz").exists():
        return None
    if rgbd is None:
        rgbd = {k: getattr(synthetic_capture(cfg=c.cfg), k) for k in ("rgb", "depth_m", "K")}
    np.savez_compressed(d / "rgbd.npz", rgb=rgbd["rgb"], depth_m=rgbd["depth_m"], K=rgbd["K"])
    return load_capture(str(d / "rgbd.npz"), str(d / "lowstate.npz"))


def _lowstate_capture(c, rgbd: dict | None):
    """A ``real.capture.Capture`` for the registry sensors: the dry run's synthetic stance, else one read-only
    ``g1_task.sh capture-lowstate`` (rt/lowstate over ssh). Returns (capture | None, note)."""
    from agentic_humanoids.real.capture import synthetic_capture

    if c.a.dry_run:
        return synthetic_capture(cfg=c.cfg), "dry run: synthetic stance"
    (REPO / "runs/real" / c.name).mkdir(parents=True, exist_ok=True)
    rc, tail = _sh([*LOWSTATE_ARGV, c.name], c.log, c.env, timeout=60)
    cap = _lowstate_load(c, rgbd) if rc == 0 else None
    return (cap, "rt/lowstate (ssh)") if cap is not None else (None, f"capture-lowstate exit {rc}: {tail}"[:300])


def _sensor_names(c) -> list[str]:
    return [n.strip() for n in c.a.sensor_cards.split(",") if n.strip()]


def _reading_cards(c, cap, note: str, names: list[str]) -> list:
    from agentic_humanoids.orchestrator.sensor_calls import reading_sensor_call, sensor_call_fields
    from agentic_humanoids.perception.sensors import SensorSuite
    from agentic_humanoids.perception.sensors.real import real_sensor_context

    if cap is None:
        return [sensor_call_fields("read_sensor", "lowstate", "joint_states", backend="rt/lowstate", status="failed",
                                   summary=f"no joint / IMU reading: {note}")]  # fmt: skip
    suite = SensorSuite(real_sensor_context(cap, cfg=c.cfg, camera_stream=False))
    return [reading_sensor_call(suite.read(n), f"read_{n}", c.run_dir) for n in names]


def sensor_cards(c, rgbd: dict | None) -> list:
    """``sensor_call`` fields of the registry sensors in ``--sensor-cards`` (IMU, joints) over one lowstate read."""
    names = _sensor_names(c)
    if not names:
        return []
    cap, note = _lowstate_capture(c, rgbd)
    return _reading_cards(c, cap, note, names)


async def sensor_cards_async(c, commands=None) -> list:
    """:func:`sensor_cards` for the concurrent checklist: ``capture-lowstate`` as an async subprocess (killed with its
    process group on timeout / cancellation, logged to ``commands.jsonl`` and ``steps.log``); the numpy / FK work on
    a daemon thread."""
    from agentic_humanoids.real.capture import synthetic_capture
    from agentic_humanoids.real.robot_link import in_daemon_thread, run_local

    names = _sensor_names(c)
    if not names:
        return []
    if c.a.dry_run:
        cap, note = synthetic_capture(cfg=c.cfg), "dry run: synthetic stance"
    else:
        (REPO / "runs/real" / c.name).mkdir(parents=True, exist_ok=True)
        r = await run_local([*LOWSTATE_ARGV, c.name], step="lowstate", timeout=c.bringup.check_timeout("lowstate"), commands=commands,
                            cwd=REPO, env=c.env, log_file=c.log, max_field_bytes=c.bringup.max_field_bytes)  # fmt: skip
        cap = await in_daemon_thread(_lowstate_load, c, None) if r.ok else None
        note = "rt/lowstate (ssh)" if cap is not None else f"capture-lowstate {r.short()}: {r.cause()}"[:300]
    return await in_daemon_thread(_reading_cards, c, cap, note, names)


def ask_perception(c):
    """The perception service for questions: the UI server's (``AH_UI_URL``, models preloaded there), else in-process
    (dry run: the recorded / synthetic frame; real: one rs_stream frame per question)."""
    from agentic_humanoids.real.ask import HttpPerception, LocalPerception, grounder_for

    url = os.environ.get("AH_UI_URL")
    if url:
        hp = HttpPerception(url)
        if hp.describe().get("state") != "unreachable":
            return hp
    if c.a.dry_run:
        cap, src = dry_capture(c.a, c.cfg)
        rgbd = {"rgb": cap.rgb, "depth_m": cap.depth_m, "K": cap.K, "source": f"dry run: {src}"}

        def cam():
            return rgbd
    else:
        from agentic_humanoids.real.head_camera import grab_rs_rgbd

        host, port = c.hosts.get("AH_ROBOT_RS_HOST"), int(c.hosts.get("AH_ROBOT_RS_PORT") or 5005)

        def cam():
            return None if not host else grab_rs_rgbd(host, port) | {"source": f"rs_stream {host}:{port}"}
    return LocalPerception(cam, grounder_for(c.a.grounder, offline=False))


def ask_asker(c):
    """The LLM of ``configs/llm.yaml`` (``agent.llm.backends``) with the image (``agent.provider: claude_code``), else
    the keyword stand-in. A backend that cannot be built (no key / login) answers every turn with its error, so the
    chat says why it fell back to the stand-in."""
    from agentic_humanoids.agent.llm.backends import LLMError, make_backend
    from agentic_humanoids.real.ask import ClaudeAsker, KeywordAsker

    if c.cfg.agent.provider != "claude_code":
        return KeywordAsker()
    try:
        return ClaudeAsker(make_backend())
    except LLMError as e:
        class Unavailable:
            name, model = "unavailable", None

            def ask_image(self, *a, **k):
                raise e

        return ClaudeAsker(Unavailable())


def run_question(c) -> int | None:
    """Claude looks at the head camera first: a question is answered here (``real.ask``; no motion, no approval);
    returns None for an action (the caller plans it)."""
    from agentic_humanoids.real.ask import answer_question

    per = ask_perception(c)
    seen: dict = {}
    snap = per.snapshot

    def snapshot():
        fid, f = snap()
        seen["rgbd"] = f
        return fid, f

    per.snapshot = snapshot
    c.em.emit("session_state", state="running", detail=f"looking (perception {per.describe().get('where', '')})")
    r = answer_question(c.a.instruction, per, ask_asker(c), c.em, c.run_dir, sensor_cards=lambda: sensor_cards(c, seen.get("rgbd")))
    if r["intent"] == "action":
        return None
    (c.run_dir / "answer.json").write_text(json.dumps(r, indent=1, default=str))
    ok = r["intent"] == "question"
    c.ev.finish({"headline": r["answer"][:300]}, "done" if ok else "no_frame", ok)
    print(f"ui_run: question {c.name}: {r['answer'][:200]}")
    return 0 if ok else 1


async def run_init_checks(c, link=None, logs=None, close: bool = True) -> int:
    """The read-only init checklist (``real.init_check``, checks concurrent): network, head camera (starts
    rs_stream_server on PC2 if needed), joints + IMU, hands (reads), perception models (the UI server's), controller
    status, built-in locomotion mode. ``close=False``: the bring-up continues in the same run."""
    from agentic_humanoids.perception.sensors.config import default_sensors_config
    from agentic_humanoids.real.ask import HttpPerception
    from agentic_humanoids.real.init_check import CheckSources, run_init

    scfg = default_sensors_config()
    url = os.environ.get("AH_UI_URL")
    per = ask_perception(c) if url or c.a.dry_run else None

    def frame():
        if c.a.dry_run:
            return per.snapshot()[1] if per is not None else None
        from agentic_humanoids.real.head_camera import grab_rs_rgbd

        return grab_rs_rgbd(c.hosts["AH_ROBOT_RS_HOST"], int(c.hosts.get("AH_ROBOT_RS_PORT") or 5005))

    def hand_cards():
        from agentic_humanoids.orchestrator.sensor_calls import reading_sensor_call
        from agentic_humanoids.perception.sensors import SensorSuite
        from agentic_humanoids.perception.sensors.real import inspire_hands, real_sensor_context
        from agentic_humanoids.taskloop.hands import gripper_cfg

        hand_io = inspire_hands(gripper_cfg(dict(c.hosts)))  # the profile's AH_HAND_LEFT / AH_HAND_RIGHT
        suite = SensorSuite(real_sensor_context(None, hands=hand_io, cfg=c.cfg, camera_stream=False))
        return [reading_sensor_call(suite.read(n), f"read_{n}", c.run_dir) for n in ("hand_angles", "hand_force")]

    async def lowstate_cards():
        return await sensor_cards_async(c, logs.commands if logs is not None else None)

    lidar = (scfg.sensors.get("lidar").real or {}).get("host") if scfg.sensors.get("lidar") else None
    if c.hosts.get("AH_ROBOT_KIND") == "sim":  # the sim robot has no LiDAR (scripts/real/sim/sim_robot.py)
        lidar = None

    def lidar_card():  # one receive-only Livox read (perception.sensors.livox), posed on the DreamControl stance (noted)
        from agentic_humanoids.orchestrator.sensor_calls import reading_sensor_call
        from agentic_humanoids.perception.sensors import SensorSuite
        from agentic_humanoids.perception.sensors.real import livox_lidar_source
        from agentic_humanoids.perception.sensors.registry import SensorContext

        suite = SensorSuite(SensorContext(mode="real", real={"lidar": livox_lidar_source(hosts=dict(c.hosts))}))
        return reading_sensor_call(suite.read("lidar"), "read_lidar", c.run_dir)

    async def generation():  # live DreamControl up + warm-up submitted (taskloop.motion.warm); never moves the robot
        from agentic_humanoids.taskloop.motion.warm import warm_generation

        return await warm_generation(hosts=dict(c.hosts))

    src = CheckSources(lowstate_cards=lowstate_cards, frame=frame, perception_status=HttpPerception(url).describe if url else None,
                       hand_cards=hand_cards, lidar_host=lidar, generation=None if c.a.dry_run else generation,
                       lidar_card=None if c.a.dry_run or not lidar else lidar_card)  # fmt: skip
    r = await run_init(c.bringup_ctx(), link, src, close=close, commands=logs.commands if logs is not None else None)
    print(f"ui_run: init {c.name}: " + ", ".join(f"{s['step']} {s['status']}" for s in r["steps"]))
    c.init_steps = r["steps"]
    return 0 if r["ok"] else 1


def advisory_gate_details(gates: dict):
    """The approval card's advisory sim-check entry: ``"not run"`` or per step PASS / FAIL with failures and numbers.

    >>> advisory_gate_details({})
    'not run (opt in: --sim-gate)'
    >>> advisory_gate_details({"step0": {"passed": False, "failures": ["reach short"], "metrics": {"tilt_deg": 3.1}}})
    {'step0': {'result': 'FAIL (advisory)', 'failures': ['reach short'], 'numbers': {'tilt_deg': 3.1}}}
    """
    if not gates:
        return "not run (opt in: --sim-gate)"
    return {k: {"result": ("PASS" if g.get("passed") else "FAIL") + " (advisory)", "failures": list(g.get("failures") or []),
                "numbers": dict(g.get("metrics") or {})} for k, g in gates.items()}  # fmt: skip


def checks_text(summary: dict) -> str:
    """The instant export checks (joint limits / speed / gantry; ``real.executor.export_checked``) of a summary.

    >>> checks_text({"plan": {"safety": {"passed": True}}}), checks_text({"plan": {"safety": {"passed": False, "failures": ["x"]}}})
    ('PASS', 'FAIL: x')
    >>> checks_text({})
    'not run (no motion planned)'
    """
    s = (summary.get("plan") or {}).get("safety") if isinstance(summary.get("plan"), dict) else None
    if not s:
        return "not run (no motion planned)"
    return "PASS" if s.get("passed") else "FAIL: " + "; ".join(map(str, s.get("failures") or []))[:300]


def dry_ready(summary: dict) -> bool:
    """A dry run never writes a reference folder (no deploy writer), so ``summary["ready"]`` is False; this says
    whether the plan WOULD be ready: it planned and its export checks passed.

    >>> dry_ready({"status": "SUCCEEDED", "plan": {"safety": {"passed": True}}}), dry_ready({"status": "TASK_FAILED"})
    (True, False)
    """
    s = (summary.get("plan") or {}).get("safety") if isinstance(summary.get("plan"), dict) else None
    return summary.get("status") == "SUCCEEDED" and bool(s and s.get("passed")) and not summary.get("robot_problems")


#: checklist steps the bring-up cannot go on without (a camera / hands / models failure does not stop standing);
#: robot_tools: a robot script that lacks a command this code sends makes every motion fail and soft-stop SONIC
BRINGUP_NEEDS = ("lowstate", "robot_tools")


async def fix_robot_tools(c, link) -> dict:
    """Init after a failed ``robot_tools`` check: one approval card (nothing moves) to install this checkout's copy of
    the tools that lack a command (``real.robot_tools.install``; the robot's copies kept as ``<tool>.bak-<time>``), then
    the check again. One chat card; returns its step row (``ok`` only when the check passes after the copy)."""
    from agentic_humanoids.real import robot_tools as rt
    from agentic_humanoids.real.robot_init import StepFailed, run_step

    ctx = c.bringup_ctx()
    cfg, rows = ctx.cfg, []
    tools_dir = ctx.hosts["AH_ROBOT_DIR"].rstrip("/") + "/ah_tools"

    async def fn() -> tuple[str, str]:
        rep = await rt.check(link, tools_dir, cfg.tool_requirements, timeout=cfg.check_timeout("robot_tools"))
        if rep.ok:
            return "ok", rep.summary(tools_dir)
        names = sorted(rep.bad)
        ok, note = await c.approval.ask_async(
            "install_robot_tools", {"tools": names}, f"Install this checkout's {', '.join(names)} on the robot (nothing moves)",
            {"moves_robot": False, "problem": rep.summary(tools_dir),
             "command": f"copy {', '.join(rt.TOOL_SOURCES[n] for n in names)} -> {tools_dir}/ (old copies kept as <tool>.bak-<time>)",
             "why": "the robot's copy lacks a command this code sends: every motion would fail and soft-stop SONIC",
             "note": "another branch's features in the robot's copy are dropped until that branch is merged"}, always=True)  # fmt: skip
        if not ok:
            return "rejected", f"install rejected{': ' + note if note else ''}; Init stops (motions would fail)"
        done = await rt.install(link, tools_dir, names, timeout=cfg.check_timeout("robot_tools"))
        rep = await rt.check(link, tools_dir, cfg.tool_requirements, timeout=cfg.check_timeout("robot_tools"))
        if not rep.ok:
            raise StepFailed("after the copy: " + rep.summary(tools_dir))
        return "ok", "; ".join(done) + f"; {rep.summary(tools_dir)}"

    await run_step(ctx, rows, "bt_robot_tools", "init_robot_tools_fix", "robot_tools", "install this checkout's robot tools", fn)
    return rows[-1]


async def run_bringup(c, link=None, logs=None) -> int:
    """The Init button: the read-only checklist, then (``real.robot_init``) release the built-in locomotion, start the
    WALK=1 SONIC controller in tmux on the robot, stand; each motion step waits for Approve whatever the approval mode."""
    from agentic_humanoids.real.robot_init import run_bringup_steps

    await run_init_checks(c, link, logs, close=False)
    em = c.em
    blocking = [s for s in c.init_steps if s["step"] in BRINGUP_NEEDS and s["status"] == "failed"]
    if [s["step"] for s in blocking] == ["robot_tools"] and link is not None and not c.a.dry_run:
        if (await fix_robot_tools(c, link))["status"] == "ok":
            blocking = []
    if blocking:
        steps: list = []
        headline = f"init stopped: {', '.join(s['step'] for s in blocking)} failed (the robot state is needed before any motion)"
    else:
        r = await run_bringup_steps(c.bringup_ctx(), link, c.approval.ask_async)
        steps = r["steps"]
        bad = [s for s in steps if s["status"] in ("failed", "rejected")]
        headline = ("init: robot standing under SONIC, hands open" if r["ok"] else f"init stopped at {bad[0]['step']}: {bad[0]['status']}" if bad
                    else "init: incomplete") + (" (dry run)" if c.a.dry_run else "")  # fmt: skip
    mark = {"ok": "PASS", "failed": "FAIL", "skipped": "skipped", "rejected": "REJECTED"}
    lines = [f"- {s['step']}: {mark[s['status']]} - {s['summary']}" + (f" (command {s['command']})" if s.get("command") else "")
             for s in steps]  # fmt: skip
    if any(s["status"] == "failed" for s in steps):
        lines.append(f"logs: /api/run/{c.name}/log/bringup.log, /api/run/{c.name}/log/commands.jsonl")
    em.emit("agent_text", turn=0, text=headline + ":\n" + "\n".join(lines))
    ok = not blocking and bool(steps) and all(s["status"] in ("ok", "skipped") for s in steps)
    em.emit("session_state", state="finished" if ok else "failed", detail=headline)
    em.emit("task_complete", status="done" if ok else "init_failed", stop_reason="init", success=ok, summary=headline,
            metrics={"steps": len(steps)})  # fmt: skip
    print(f"ui_run: bringup {c.name}: " + ", ".join(f"{s['step']} {s['status']}" for s in steps))
    return 0 if ok else 1


async def pelvis_height_now(c, logs=None) -> tuple[float | None, str]:
    """One read-only ``g1_task.sh capture-lowstate`` (rt/lowstate) into the run folder, then the pelvis height from
    foot-sole FK (``real.robot_home.pelvis_height_from_lowstate``); ``(height m or None, note)``."""
    from agentic_humanoids.real.robot_home import pelvis_height_from_lowstate
    from agentic_humanoids.real.robot_link import in_daemon_thread, run_local

    d = REPO / "runs/real" / c.name
    d.mkdir(parents=True, exist_ok=True)
    (d / "lowstate.npz").unlink(missing_ok=True)  # never report an older capture
    r = await run_local([*LOWSTATE_ARGV, c.name], step="lowstate", timeout=c.bringup.check_timeout("lowstate"),
                        commands=logs.commands if logs is not None else None, cwd=REPO, env=c.env, log_file=c.log,
                        max_field_bytes=c.bringup.max_field_bytes)  # fmt: skip
    if not r.ok or not (d / "lowstate.npz").exists():
        return None, f"capture-lowstate {r.short()}: {r.cause()}"[:200]
    try:
        return await in_daemon_thread(pelvis_height_from_lowstate, d / "lowstate.npz"), "rt/lowstate FK"
    except Exception as e:  # noqa: BLE001 - the height is informational: the card says why it is missing
        return None, f"{type(e).__name__}: {e}"[:200]


async def run_home(c, link=None, logs=None) -> int:
    """The Home button (``real.robot_home``): controller check (read-only), ONE approval card, then stand straight
    (``sonic_planner.py release && idle``, measured pelvis height on the card) and open both hands (measured angles)."""
    from agentic_humanoids.real.robot_home import run_home_steps

    em = c.em
    em.emit("agent_text", turn=0, text="Home: the robot's default position (stand straight at the planner's default height, "
            "both hands open)", thinking="a fixed command from the page's Home button (no Claude decision)")  # fmt: skip
    r = await run_home_steps(c.bringup_ctx(), link, c.approval.ask_async, lambda: pelvis_height_now(c, logs))
    steps = r["steps"]
    bad = [s for s in steps if s["status"] in ("failed", "rejected")]
    headline = ("home: standing straight, hands open" if r["ok"] else f"home stopped at {bad[0]['step']}: {bad[0]['status']}" if bad
                else "home: incomplete") + (" (dry run)" if c.a.dry_run else "")  # fmt: skip
    mark = {"ok": "PASS", "failed": "FAIL", "skipped": "skipped", "rejected": "REJECTED"}
    lines = [f"- {s['step']}: {mark[s['status']]} - {s['summary']}" + (f" (command {s['command']})" if s.get("command") else "")
             for s in steps]  # fmt: skip
    if any(s["status"] == "failed" for s in steps):
        lines.append(f"logs: /api/run/{c.name}/log/bringup.log, /api/run/{c.name}/log/commands.jsonl")
    em.emit("agent_text", turn=0, text=headline + ":\n" + "\n".join(lines))
    em.emit("session_state", state="finished" if r["ok"] else "failed", detail=headline)
    em.emit("task_complete", status="done" if r["ok"] else "home_failed", stop_reason="home", success=r["ok"], summary=headline,
            metrics={"steps": len(steps)})  # fmt: skip
    print(f"ui_run: home {c.name}: " + ", ".join(f"{s['step']} {s['status']}" for s in steps))
    return 0 if r["ok"] else 1


async def run_stand_action(c, link=None, logs=None) -> int:
    """The Stand quick action (``kind: controller_start``): approval card (``always=True``: shown whatever the approval
    mode, like the bring-up's own stand step; it is the only confirmation), then ``real.robot_init.stand`` over the
    run's link (the checks and the robot command of ``g1_task.sh start``; no ``yes`` piped into anything)."""
    from agentic_humanoids.real.quick_actions import load_quick_actions
    from agentic_humanoids.real.robot_init import StepFailed, planner_start_command, stand, step_card
    from agentic_humanoids.real.run_log import step_scope

    a, ev, em = c.a, c.ev, c.em
    act = load_quick_actions()[a.action]
    label = act.get("label", a.action)
    ev.plan_text = f"quick action {label}: {act.get('text', '')}"
    em.emit("agent_text", turn=0, text=ev.plan_text, thinking="a fixed command from the page's button (no Claude decision)")
    cmd = planner_start_command(c.hosts, c.bringup) if c.hosts.get("AH_ROBOT_DIR") else "sonic_planner.py start (robot)"
    ok, note = await c.approval.ask_async(a.action, {}, f"{label}: start control over ZMQ ({cmd})", {
        "command": cmd + " (after: controller running, in walk mode)", "moves_robot": not a.dry_run,
        "sim_gate": "nothing to gate: no reference motion, the controller's own standing pose",
        "needs": "a running WALK=1 controller on the robot (the Init button starts one)"}, always=not a.dry_run)  # fmt: skip
    if not ok:
        ev.execute_card("skipped", f"rejected by the user{': ' + note if note else ''}")
        ev.finish({"headline": f"{label} rejected"}, "rejected", False)
        return 1
    if a.dry_run:
        ev.execute_card("skipped", f"dry run: robot not connected; a real run would now: {cmd}")
        ev.finish({"headline": f"{label}: dry run", "ready": True}, "done", True)
        return 0
    cid, t0 = "s0_stand", time.time()
    em.emit("tool_call_start", call_id=cid, turn=0, skill="execute_on_robot", tool_kind="skill", args={"command": cmd})
    with step_scope("stand"):
        try:
            if link is None:
                raise StepFailed("AH_ROBOT is not set in configs/real/hosts.env")
            summary = await stand(link, c.hosts, c.bringup)
        except StepFailed as e:
            step_card(em, cid, "execute_on_robot", "failed", e.cause, t0, run_name=c.name, fail=e, tail_lines=c.bringup.output_tail_lines)
            ev.finish({"headline": f"{label}: {e.cause}"[:300]}, "failed", False)
            return 1
    step_card(em, cid, "execute_on_robot", "ok", summary, t0, run_name=c.name)
    ev.finish({"headline": f"{label}: standing"}, "done", True)
    return 0


async def start_measured_view(c, *, reader=None, link=None):
    """The 3D view's MEASURED robot (``real.measured_state``): rows of ``rt/lowstate`` (+ the loop's finger-angle reads)
    in ``<run>/state.jsonl`` at ``sim3d.measured.hz``. ``reader``: the task loop's state reader (its stream is shared);
    ``link``: open a read-only stream of its own. Returns the started writer, or None (off, no stream configured)."""
    import logging

    from agentic_humanoids.real.measured_state import MeasuredStateWriter, attach_reader
    from agentic_humanoids.real.run_log import LOGGER_NAME

    log = logging.getLogger(LOGGER_NAME)
    m = c.measured
    if m is None or not m.enabled:
        return None
    try:  # the view must never break a run
        w = MeasuredStateWriter(c.run_dir, lambda: None, hz=m.hz, hands=m.hands)
        if reader is not None:
            how = attach_reader(w, reader)
        else:
            from agentic_humanoids.real.lowstate_stream import LowstateStream, stream_command

            cmd = stream_command(c.hosts, m.stream_hz)
            if cmd is None:
                log.info("3D view: no measured rows (AH_ROBOT_DIR / AH_ROBOT_SIM_PY / AH_ROBOT_IFACE not set in hosts.env)")
                return None
            st = LowstateStream(link, cmd)
            w.sample, w.stream, w.owns_stream = (lambda: st.latest), st, True
            how = "own read-only lowstate stream"
        if w.stream is None:
            log.info("3D view: no measured rows (%s)", how)
            return None
        w.start()
    except Exception as e:  # noqa: BLE001
        log.warning("3D view: measured rows not started: %s: %s", type(e).__name__, e)
        return None
    log.info("3D view: measured robot rows at %g Hz -> %s (%s)", m.hz, c.run_dir / "state.jsonl", how)
    return w


async def amain(c, kind: str) -> int:
    """The async runs (``bringup`` / ``init`` / ``stand`` / ``taskloop`` / ``home``): per-run logs (``bringup.log``, ``commands.jsonl``), one
    ssh link to the robot. The run's work is a child task this function supervises: SIGTERM / SIGINT (the page's Stop)
    cancel that task (every open command is killed, nothing further is sent except the clean-up of a controller start
    the run had begun, see ``real.robot_init``) and the clean-up gets ``real.bringup.cancel_cleanup_s``; then a
    ``stopped`` session state + ``task_complete`` (status ``cancelled``) close the chat and the link is closed (ssh
    master ended, any command still running killed), all before Stop's SIGKILL (``real.stop_grace_s``, which the
    config requires to be longer). Signals during the closing are ignored: the closing always completes."""
    import asyncio
    import contextlib
    import logging
    import signal

    from agentic_humanoids.real.robot_link import RobotLink
    from agentic_humanoids.real.run_log import LOGGER_NAME, RunLogs

    loop = asyncio.get_running_loop()
    logs = RunLogs(c.run_dir, c.name)
    log = logging.getLogger(LOGGER_NAME)
    log.info("%s run %s (%s); approvals via %s", kind, c.name, "dry run" if c.a.dry_run else c.hosts.get("AH_ROBOT", "no AH_ROBOT"),
             c.approval.ui_url or "answer files")  # fmt: skip
    link = None
    if not c.a.dry_run and c.hosts.get("AH_ROBOT"):
        link = RobotLink(c.hosts["AH_ROBOT"], c.bringup, commands=logs.commands, control_base=c.run_dir,
                         ssh=c.hosts.get("AH_ROBOT_SSH") or "ssh")  # AH_ROBOT_SSH: the sim robot's local stand-in
    fn = {"bringup": run_bringup, "init": run_init_checks, "stand": run_stand_action, "taskloop": run_taskloop, "home": run_home}[kind]
    view = None
    if link is not None and c.measured is not None and kind in c.measured.own_stream_kinds:
        view = await start_measured_view(c, link=link)  # read-only rt/lowstate -> state.jsonl for the 3D view
    work = asyncio.create_task(fn(c, link, logs), name=f"ui_run.{kind}")
    stopped = asyncio.Event()
    got: list[int] = []
    closing = False

    def on_signal(sig: int) -> None:
        if closing or got:  # once: a second Stop, or one during the closing, changes nothing
            return
        got.append(sig)
        log.warning("%s received: cancelling the %s run (clean-up budget %g s)", signal.Signals(sig).name, kind, c.bringup.cancel_cleanup_s)
        work.cancel()
        stopped.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, on_signal, sig)
    try:
        try:
            waiter = asyncio.create_task(stopped.wait())
            try:
                await asyncio.wait({work, waiter}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                waiter.cancel()
                await asyncio.wait({waiter})  # reaped here (wait() does not raise the waiter's cancellation)
            if not work.done():  # stopped: the work runs its clean-up, within the budget
                await asyncio.wait({work}, timeout=c.bringup.cancel_cleanup_s)
                if not work.done():
                    log.error("%s clean-up still running after %g s: abandoned (the link is closed now)", kind, c.bringup.cancel_cleanup_s)
            if work.done() and not work.cancelled():
                return work.result()  # finished (a signal that came too late to cancel it changes nothing); or its error
            why = signal.Signals(got[0]).name if got else "cancelled"
            headline = f"{kind} stopped ({why}): open robot commands killed, nothing further sent except clean-up (see bringup.log)"
            log.warning(headline)
            if not c.em.finished:
                c.em.emit("session_state", state="stopped", detail=headline)
                c.em.emit("task_complete", status="cancelled", stop_reason="cancelled", success=False, summary=headline)
            print(f"ui_run: {kind} {c.name}: {headline}")
            return 128 + (got[0] if got else signal.SIGTERM)
        finally:
            closing = True
            for sig in (signal.SIGTERM, signal.SIGINT):
                loop.remove_signal_handler(sig)
            if view is not None:  # the 3D view's own lowstate stream (never raises)
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.shield(view.aclose())
            if link is not None:  # also kills any command an abandoned clean-up still runs
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.shield(link.close())
            if not work.done():  # abandoned: its commands are dead and the link refuses new ones, so it ends at once
                work.cancel()
                await asyncio.wait({work}, timeout=c.bringup.stream_close_grace_s)  # the grace a closed stream gets
            if work.done() and not work.cancelled() and work.exception() is not None and got:
                log.warning("%s clean-up ended with %s: %s", kind, type(work.exception()).__name__, work.exception())
            log.info("%s run %s ended", kind, c.name)
    finally:
        logs.close()


class Ctx:
    """What the steps of one run share (``bringup``: the ``real.bringup`` block of ``configs/ui.yaml``)."""

    def __init__(self, a, em, ev, approval, cfg, hosts, env, log, run_dir, bringup=None):
        from agentic_humanoids.real.bringup_config import BringupConfig

        self.a, self.em, self.ev, self.approval, self.cfg = a, em, ev, approval, cfg
        self.hosts, self.env, self.log, self.run_dir, self.name = hosts, env, log, run_dir, run_dir.name
        self.bringup = bringup or BringupConfig()
        self.measured = None  # ui.config.MeasuredStateConfig (main sets it); None = no measured rows

    def bringup_ctx(self):
        """``real.robot_init.BringupContext`` of this run; a real run gets the hand opener (``real.hand_open``: the
        hands of ``configs/real/hosts.env`` over Modbus TCP, the way the task loop's hand actuator reaches them)."""
        from agentic_humanoids.real.robot_init import BringupContext

        return BringupContext(self.em, self.hosts, self.run_dir, bool(self.a.dry_run), self.bringup,
                              open_hands=None if self.a.dry_run else self.open_hands)  # fmt: skip

    async def open_hands(self):
        """Open both Inspire hands (``real.hand_open.open_hands``); ``{side: result}``."""
        from agentic_humanoids.real.hand_open import hand_sides, open_hands
        from agentic_humanoids.taskloop.hands import gripper_cfg

        return await open_hands(gripper_cfg(dict(self.hosts)), self.bringup, hand_sides(dict(self.hosts)))

    def sim_gate(self):
        """The advisory sim-check function for ``RealRunEvents.gate``: None (not run) unless opted in (``--sim-gate`` or
        ``sim_gate.enabled``), and never in a dry run or with ``--no-gate``."""
        a, cfg = self.a, self.cfg
        if a.dry_run or a.no_gate or not (a.sim_gate or cfg.sim_gate.enabled):
            return None

        def gate(step_dir: Path):
            genv = dict(self.env, AH_SIM_STREAM=os.environ.get("AH_SIM_STREAM", "1"))
            rc_g, tail_g = _sh(["bash", "scripts/real/sim_gate.sh", str(step_dir)], self.log, genv, timeout=900)
            gp = step_dir / "sim_gate" / "gate.json"
            if gp.exists():
                try:
                    return json.loads(gp.read_text()), None
                except (OSError, ValueError) as e:  # advisory: an unreadable gate.json is a note on the card, not a failed run
                    return None, f"sim_gate.sh exited {rc_g}; gate.json unreadable ({type(e).__name__}: {e})"[:300]
            return None, f"sim_gate.sh exited {rc_g} without gate.json: {tail_g}"[:300]

        return gate

    def writer(self):
        if self.a.dry_run or not self.hosts.get("AH_SONIC_DEPLOY_DIR"):
            return None
        from agentic_humanoids.real.export import load_writer

        return load_writer(self.hosts["AH_SONIC_DEPLOY_DIR"])

    def ask_execute(self, summary: dict, gates: dict) -> bool:
        """Approval card before the motion goes to the robot (the only blocking step): what will run, the DreamControl
        text, the export checks, and the advisory sim check's result and numbers when it was run."""
        a, name = self.a, self.name
        details = {"plan": self.ev.plan_text or None, "skill": summary.get("skill_id"), "reference": summary.get("reference_dir"),
                   "dreamcontrol_text": ((summary.get("plan") or {}).get("api1") or {}).get("prompt") or summary.get("quick_action") and "(joint motion, no text)" or "(the skill's own text)",
                   "sim_check (advisory)": advisory_gate_details(gates),
                   "checks": checks_text(summary),
                   "command": self.command(), "moves_robot": a.execute == "stream" and not a.dry_run}  # fmt: skip
        ok, _ = self.approval.ask("execute_on_robot", {"mode": "dry run" if a.dry_run else a.execute},
                                  ("(dry run) " if a.dry_run else "") + f"{a.execute} the checked plan {name} to the robot", details)
        return ok

    def command(self) -> str:
        c = f"scripts/real/g1_task.sh push {self.name}"
        return c + (f" && scripts/real/g1_task.sh stream {self.name}" if self.a.execute == "stream" else "")

    def execute(self, summary: dict, ready: bool) -> bool:
        """Push / stream a ready plan (the approval was asked before); returns True when the robot played it. The sim
        check is advisory: ``g1_task.sh push`` gets ``AH_SKIP_GATE=1``."""
        a, ev, name, log = self.a, self.ev, self.name, self.log
        if a.dry_run:
            ev.execute_card("skipped", f"dry run: robot not connected; a real run would now: {self.command()}")
            return False
        if not ready:
            why = "; ".join(summary.get("errors") or summary.get("robot_problems") or []) or checks_text(summary)
            ev.execute_card("skipped", f"not sent to the robot: plan not ready ({why})"[:500])
            return False
        if a.execute == "none":
            ev.execute_card("skipped", f"--execute none: run it yourself: {self.command()}")
            return False
        penv = dict(self.env, AH_SKIP_GATE="1")  # the sim check never blocks (advisory; shown on the approval card)
        rc, tail = _sh(["bash", "scripts/real/g1_task.sh", "push", name], log, penv, timeout=300)
        if rc != 0:
            ev.execute_card("failed", f"push failed (exit {rc}): {tail}")
            return False
        if a.execute == "push":
            ev.execute_card("ok", f"pushed to the robot. Play it: scripts/real/g1_task.sh stream {name} (STREAM=1 controller). Last lines: {tail}")
            return False
        rc, tail = _sh(["bash", "scripts/real/g1_task.sh", "stream", name], log, penv, timeout=600)
        ev.execute_card("ok" if rc == 0 else "failed", f"g1_task.sh stream {name} exit {rc}: {tail}")
        return rc == 0


def run_action(c: Ctx) -> int:
    """A quick-action button (``configs/real/quick_actions.yaml``). Stand: only with ``--execute stream`` (push / none:
    not started) -> the user's explicit Approve (approval mode off does not skip it) -> the command. A joint motion:
    build + export checks (a failure refuses it) -> [advisory sim check] -> approval -> robot."""
    from agentic_humanoids.real.quick_actions import QuickMotionExecutor, load_quick_actions, write_summary
    from agentic_humanoids.schemas import SkillRequest

    a, ev, em, name = c.a, c.ev, c.em, c.name
    acts = load_quick_actions()
    if a.action not in acts:
        em.emit("error", code="INVALID_REQUEST", message=f"unknown quick action {a.action!r}; known: {sorted(acts)}", recoverable=False)
        ev.finish({"headline": f"unknown quick action {a.action}"}, "failed", False)
        return 2
    act = acts[a.action]
    ev.plan_text = f"quick action {act.get('label', a.action)}: {act.get('text', '')}"
    em.emit("agent_text", turn=0, text=ev.plan_text, thinking="a fixed command from the page's button (no Claude decision)")
    if act["kind"] == "controller_start":  # Stand: async, over the run's ssh link (main() routes it to amain)
        import asyncio

        if not a.dry_run and a.execute != "stream":  # push / none never move the robot, Stand included
            cmd = "Init's stand step (sonic_planner.py start over the run's ssh link)"
            ev.execute_card("skipped", f"--execute {a.execute}: not started; run it yourself: {cmd}")
            ev.finish({"headline": f"{act.get('label')}: not started (--execute {a.execute})"}, "not_ready", False)
            return 1
        return asyncio.run(amain(c, "stand"))
    ev.gate = c.sim_gate()
    ex = QuickMotionExecutor(a.action, act, c.cfg, c.run_dir, c.writer())
    res = ev.instrument_executor(ex)(SkillRequest(skill_id=a.action, options={}), 0)
    summary = write_summary(c.run_dir, a.action, a.instruction, res, ex.last)
    gates = {k: v for k, v in ev.gates.items() if v is not None}
    ready = bool(summary["ready"]) or (a.dry_run and dry_ready(summary))
    if ready and not c.ask_execute(summary, gates):
        ev.execute_card("skipped", "rejected by the user: nothing sent")
        ev.finish({**summary, "headline": "rejected before execution"}, "rejected", False)
        return 1
    executed = c.execute(summary, bool(summary["ready"]) or a.dry_run)
    no_ref = "" if summary.get("reference_dir") or not dry_ready(summary) else (
        " (dry run: no deploy writer, no reference folder)" if a.dry_run else " but no reference folder (AH_SONIC_DEPLOY_DIR not set?)")
    summary["headline"] = f"{act.get('label')}: checks {checks_text(summary)}{no_ref}" + (
        ", sim check (advisory) " + ("PASS" if all(g.get("passed") for g in gates.values()) else "FAIL") if gates else "") + (
        ", played on the robot" if executed else "") + ("; dry run" if a.dry_run else "")  # fmt: skip
    ev.finish(summary, "done" if ready else "not_ready", ready)
    return 0 if ready else 1


def run_instruction(c: Ctx) -> int:
    """Question -> answered from the head camera (``run_question``); action -> the task loop (:func:`run_taskloop`,
    async under :func:`amain`: one ssh link, SIGTERM / the page's Stop cancels cleanly)."""
    import asyncio

    if c.a.ask == "on":
        rq = run_question(c)
        if rq is not None:
            return rq
    return asyncio.run(amain(c, "taskloop"))


async def run_taskloop(c, link=None, logs=None) -> int:
    """A typed action through the generic task loop (``taskloop``): components from ``taskloop.wiring.build_deps``
    (robot streaming only for a real run with ``--execute stream``), UI cards from ``taskloop.loop_events``, gate log
    ``<run>/gate_verdicts.jsonl``; the run ends with the loop's ``task_complete``."""
    from agentic_humanoids.taskloop import wiring
    from agentic_humanoids.taskloop.config import load_taskloop_config
    from agentic_humanoids.taskloop.loop import TaskLoop
    from agentic_humanoids.taskloop.loop_config import load_loop_config
    from agentic_humanoids.taskloop.loop_events import LoopEvents

    a = c.a
    tcfg = load_taskloop_config()
    stream = not a.dry_run and a.execute == "stream"
    lcfg = load_loop_config()
    w = wiring.WiringContext(em=c.em, approval=c.approval, run_dir=c.run_dir, stream=stream, dry_run=bool(a.dry_run),
                             hosts=dict(c.hosts), link=link, cfg=tcfg, perception=ask_perception(c), loop_cfg=lcfg)  # fmt: skip
    deps = wiring.build_deps(w)
    view = await start_measured_view(c, reader=deps.state) if not a.dry_run else None
    mode = "streams to SONIC after each approval" if stream else ("dry run" if a.dry_run else f"--execute {a.execute}") + ": cards only, nothing streamed"
    c.em.emit("agent_text", turn=0, text=f"task loop for: {a.instruction} ({mode})", thinking="the generic task loop (taskloop), not the press pipeline")
    loop = TaskLoop(deps, c.run_dir, tcfg, lcfg, LoopEvents(c.em, c.run_dir))
    try:
        out = await loop.run(a.instruction)
    finally:
        if view is not None:
            await view.aclose()
        await wiring.aclose(w)  # the lowstate stream ends with the run (also on Stop / cancellation)
    (c.run_dir / "taskloop_outcome.json").write_text(out.model_dump_json(indent=1))
    print(f"ui_run: task loop {c.name}: {out.status} ({out.summary[:160]}); {out.turns} Claude turns, {out.motions} motions "
          f"-> {c.run_dir / 'events.jsonl'}")  # fmt: skip
    return 0 if out.success else 1


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    os.chdir(REPO)  # API-1 paths (bank, out_dir) are repo-relative
    from agentic_humanoids.common.events import EventEmitter
    from agentic_humanoids.real.approval import ApprovalGate, sim_auto_approve
    from agentic_humanoids.real.config import load_hosts, load_real_config
    from agentic_humanoids.real.live_events import RealRunEvents
    from agentic_humanoids.ui.config import load_ui_config

    run_dir = Path(a.out).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    em = EventEmitter.for_run(run_dir, run_dir.name)
    hosts = load_hosts()
    robot = "sim robot" if hosts.get("AH_ROBOT_KIND") == "sim" else "real robot"  # the sim hosts profile names the sim
    em.emit("session_state", state="starting", detail=("dry run (no robot)" if a.dry_run else robot)
            + f"; approval {'on' if a.approval == 'on' else 'off'}")  # fmt: skip
    em.emit("user_message", text=a.instruction)
    cfg = load_real_config(a.config, _overrides(a.set) or None)
    env = dict(os.environ, AH_SERVER=os.environ.get("AH_SERVER", hosts.get("AH_SERVER", "local")))
    ucfg = load_ui_config()
    bcfg = ucfg.real.bringup
    approval = ApprovalGate(em, run_dir, default_on=a.approval == "on", poll_s=bcfg.approval_file_poll_s,
                            long_poll_s=bcfg.approval_long_poll_s, connect_timeout_s=bcfg.approval_connect_timeout_s,
                            auto_approve=sim_auto_approve(hosts))  # fmt: skip  (sim robot profile only)
    ev = RealRunEvents(em, run_dir, cfg)  # no per-step approval: only the motion's execution waits (Ctx.ask_execute)
    c = Ctx(a, em, ev, approval, cfg, hosts, env, run_dir / "steps.log", run_dir, bringup=bcfg)
    c.measured = ucfg.sim3d.measured  # the 3D view's measured-robot rows (real.measured_state)
    try:
        if a.bringup or a.init or a.home:  # asyncio: concurrent checks, one ssh link, SIGTERM cancels cleanly
            import asyncio

            return asyncio.run(amain(c, "bringup" if a.bringup else "home" if a.home else "init"))
        return run_action(c) if a.action else run_instruction(c)
    except Exception as e:  # noqa: BLE001 - close the run for the page, then fail
        import traceback

        traceback.print_exc()
        em.emit("error", code="INTERNAL", message=f"{type(e).__name__}: {e}"[:500], recoverable=False)
        ev.finish({"headline": f"run crashed: {type(e).__name__}: {e}"[:300]}, "failed", False)
        return 2


if __name__ == "__main__":
    sys.exit(main())
