#!/usr/bin/env python3
"""One real-G1 agent run for the live UI: instruction -> capture -> perceive -> Claude -> API-1 -> checks -> approval -> robot.

Started by the UI server (``python -m agentic_humanoids.ui --real``, ``ui.real_launcher.RealLauncher``) with the typed
text (or a quick-action button: ``--action``); writes ``<out>/events.jsonl`` as each step happens
(``real.live_events``), so the chat page shows the run live. The run folder is a normal ``runs/real/<run>`` plan
folder: ``scripts/real/g1_task.sh push|stream|review <run>`` work on it as on any plan.

Steps (real mode; hosts from ``configs/real/hosts.env``, planning on this machine: ``AH_SERVER=local``):
  1. capture: RGB-D from ``rs_stream_server.py`` on PC2 (``AH_ROBOT_RS_HOST``; the stream the page shows: one
     RealSense user) + ``g1_task.sh capture-lowstate``; without it ``g1_task.sh capture`` (cam_stream.py / capture_rgbd.py)
  2. plan: ``real.plan.plan_instruction`` with events (perceive, Claude, each step's API-1 + export + checks)
  3. optional, advisory MuJoCo sim check per step with a reference folder (``--sim-gate`` or ``sim_gate.enabled``;
     OFF by default): ``scripts/real/sim_gate.sh <step>``; its result and numbers go on the approval card, it never
     blocks (the instant joint-limit / speed / gantry export checks of step 2 do: a motion that fails them is refused)
  4. execute (``--execute``): ``none`` (print the command), ``push`` (copy to the robot; default), ``stream`` (push,
     then ``g1_task.sh stream <run>``: the robot MOVES; needs a STREAM=1 controller with streaming on)
Approval mode (``--approval on``, the page's toggle) is the ONLY blocking step: before a motion goes to the robot the
run waits for Approve / Reject (``real.approval``); a rejection goes back to Claude as feedback and it re-plans
(``--max-replans``). Sensors, perception and planning never wait for approval (they move nothing). A step that moves
the robot (``--execute stream``, Stand on a real run) always waits for an explicit Approve: approval mode off only
skips the card for push / none / dry runs.
Quick actions (``--action stand|raise_right_arm``, ``configs/real/quick_actions.yaml``): no capture / Claude; the
fixed command goes through the same checks, approval and execution (Stand: approval only; it starts the controller only
with ``--execute stream``).
Dry run (``--dry-run``, no robot): the capture is a recorded frame (``--frames`` folder of rgbd.npz, or
``--rgbd``/``--lowstate``) or the synthetic scene; no deploy writer (so no reference folder), no sim check, nothing
sent to the robot; the approval card is still shown when the checks pass.

Usage:
  <python> scripts/real/ui_run.py --instruction="touch the orange box" --out runs/real/ui_20261210_120000 [--dry-run]
  <python> scripts/real/ui_run.py --instruction="Raise right arm" --action raise_right_arm --out runs/real/ui_x
Sample output (dry run, keyword agent, approval off):
  ui_run: dry run ui_x: 27 events, plan status SUCCEEDED, ready False -> runs/real/ui_x/events.jsonl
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
    ap.add_argument("--max-replans", type=int, default=2, help="after a rejected step: re-plan with the user's note at most N times")
    ap.add_argument("--config", default=None, help="default configs/real/g1_real.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="real-config overrides a.b=value (yaml values)")
    ap.add_argument("--ask", choices=("on", "off"), default="on",
                    help="on: Claude first decides question vs action; a question is answered from the head camera (real.ask)")
    ap.add_argument("--grounder", default="owlv2", help="perception questions without the UI server: hsv | owlv2 | grounding_dino")
    ap.add_argument("--sensor-cards", default="imu,joint_encoders", help="registry sensors shown after an answer ('' = none)")
    ap.add_argument("--init", action="store_true", help="the read-only init checklist (real.init_check) instead of a command")
    ap.add_argument("--bringup", action="store_true",
                    help="the Init button: read-only checklist, then release built-in locomotion, start the SONIC controller, "
                         "stand (real.robot_init; each motion step asks for approval even with approval mode off)")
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


def _sh(argv: list[str], log: Path, env: dict | None = None, timeout: float | None = None, stdin: str | None = None) -> tuple[int, str]:
    """Run a command (``stdin`` text fed to it), its output appended to ``log``; returns (exit code, last lines)."""
    with log.open("a") as fh:
        fh.write(f"\n$ {' '.join(argv)}\n")
        fh.flush()
        try:
            p = subprocess.run(argv, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout,
                               input=stdin if stdin is not None else "")  # fmt: skip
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


def real_capture(name: str, hosts: dict, log: Path, env: dict):
    """The real capture into ``runs/real/<name>/``: RGB-D from ``rs_stream_server.py`` on PC2 when
    ``AH_ROBOT_RS_HOST`` is set (the same stream the live panel shows: one RealSense user) + ``rt/lowstate`` over ssh
    (``g1_task.sh capture-lowstate``); else both through ``g1_task.sh capture`` (cam_stream.py / capture_rgbd.py).
    Returns ``(capture | None, source text, exit code, last lines)``."""
    import numpy as np

    from agentic_humanoids.real.capture import load_capture

    d = REPO / "runs/real" / name
    d.mkdir(parents=True, exist_ok=True)
    if hosts.get("AH_ROBOT_RS_HOST"):
        from agentic_humanoids.real.head_camera import grab_rs_rgbd

        host, port = hosts["AH_ROBOT_RS_HOST"], int(hosts.get("AH_ROBOT_RS_PORT") or 5005)
        try:
            f = grab_rs_rgbd(host, port)
        except Exception as e:  # noqa: BLE001
            return None, f"rs_stream {host}:{port}", 1, f"{type(e).__name__}: {e}"
        np.savez_compressed(d / "rgbd.npz", rgb=f["rgb"], depth_m=f["depth_m"], K=f["K"], width=f["width"], height=f["height"], stamp=f["stamp"])
        rc, tail = _sh(["bash", "scripts/real/g1_task.sh", "capture-lowstate", name], log, env, timeout=120)
        src = f"head D435i via rs_stream {host}:{port} ({f['width']}x{f['height']}, depth valid {100 * float((f['depth_m'] > 0).mean()):.0f} %) + rt/lowstate"
    else:
        rc, tail = _sh(["bash", "scripts/real/g1_task.sh", "capture", name], log, env, timeout=180)
        src = "head D435i (cam_stream /snapshot or capture_rgbd.py) + rt/lowstate"
    if rc != 0 or not (d / "lowstate.npz").exists():
        return None, src, rc or 1, tail
    return load_capture(str(d / "rgbd.npz"), str(d / "lowstate.npz")), src, 0, tail


def _lowstate_capture(c, rgbd: dict | None):
    """A ``real.capture.Capture`` for the registry sensors: the dry run's synthetic stance, else one read-only
    ``g1_task.sh capture-lowstate`` (rt/lowstate over ssh). Returns (capture | None, note)."""
    import numpy as np

    from agentic_humanoids.real.capture import load_capture, synthetic_capture

    if c.a.dry_run:
        return synthetic_capture(cfg=c.cfg), "dry run: synthetic stance"
    d = REPO / "runs/real" / c.name
    d.mkdir(parents=True, exist_ok=True)
    rc, tail = _sh(["bash", "scripts/real/g1_task.sh", "capture-lowstate", c.name], c.log, c.env, timeout=60)
    if rc != 0 or not (d / "lowstate.npz").exists():
        return None, f"capture-lowstate exit {rc}: {tail}"[:300]
    if rgbd is None:
        rgbd = {k: getattr(synthetic_capture(cfg=c.cfg), k) for k in ("rgb", "depth_m", "K")}
    np.savez_compressed(d / "rgbd.npz", rgb=rgbd["rgb"], depth_m=rgbd["depth_m"], K=rgbd["K"])
    return load_capture(str(d / "rgbd.npz"), str(d / "lowstate.npz")), "rt/lowstate (ssh)"


def sensor_cards(c, rgbd: dict | None) -> list:
    """``sensor_call`` fields of the registry sensors in ``--sensor-cards`` (IMU, joints) over one lowstate read."""
    names = [n.strip() for n in c.a.sensor_cards.split(",") if n.strip()]
    if not names:
        return []
    from agentic_humanoids.orchestrator.sensor_calls import reading_sensor_call, sensor_call_fields
    from agentic_humanoids.perception.sensors import SensorSuite
    from agentic_humanoids.perception.sensors.real import real_sensor_context

    cap, note = _lowstate_capture(c, rgbd)
    if cap is None:
        return [sensor_call_fields("read_sensor", "lowstate", "joint_states", backend="rt/lowstate", status="failed",
                                   summary=f"no joint / IMU reading: {note}")]  # fmt: skip
    suite = SensorSuite(real_sensor_context(cap, cfg=c.cfg, camera_stream=False))
    return [reading_sensor_call(suite.read(n), f"read_{n}", c.run_dir) for n in names]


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


def run_init_checks(c, close: bool = True) -> int:
    """The read-only init checklist (``real.init_check``): network, head camera (starts rs_stream_server on PC2 if
    needed), joints + IMU, hands (reads), perception models (the UI server's), controller status. ``close=False``:
    the bring-up continues in the same run."""
    from agentic_humanoids.perception.sensors.config import default_sensors_config
    from agentic_humanoids.real.ask import HttpPerception
    from agentic_humanoids.real.init_check import run_init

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
        from agentic_humanoids.perception.sensors.real import real_sensor_context

        suite = SensorSuite(real_sensor_context(None, hands=True, cfg=c.cfg, camera_stream=False))
        return [reading_sensor_call(suite.read(n), f"read_{n}", c.run_dir) for n in ("hand_angles", "hand_force")]

    lidar = (scfg.sensors.get("lidar").real or {}).get("host") if scfg.sensors.get("lidar") else None
    status = HttpPerception(url).describe if url else None
    r = run_init(c, lowstate_cards=lambda: sensor_cards(c, None), frame=frame, perception_status=status,
                 hand_cards=hand_cards, lidar_host=lidar, close=close)  # fmt: skip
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


#: checklist steps the bring-up cannot go on without (a camera / hands / models failure does not stop standing)
BRINGUP_NEEDS = ("lowstate",)


def run_bringup(c) -> int:
    """The Init button: the read-only checklist, then (``real.robot_init``) release the built-in locomotion, start the
    WALK=1 SONIC controller in tmux on the robot, stand; each motion step waits for Approve whatever the approval mode."""
    from agentic_humanoids.real.robot_init import run_bringup_steps

    run_init_checks(c, close=False)
    em = c.em
    blocking = [s for s in c.init_steps if s["step"] in BRINGUP_NEEDS and s["status"] == "failed"]
    if blocking:
        steps: list = []
        headline = f"init stopped: {', '.join(s['step'] for s in blocking)} failed (the robot state is needed before any motion)"
    else:
        r = run_bringup_steps(c, ask=c.approval.ask,
                              stand=lambda: _sh(["bash", "scripts/real/g1_task.sh", "start"], c.log, c.env, timeout=120, stdin="yes\n"))
        steps = r["steps"]
        bad = [s for s in steps if s["status"] in ("failed", "rejected")]
        headline = ("init: robot standing under SONIC" if r["ok"] else f"init stopped at {bad[0]['step']}: {bad[0]['status']}" if bad
                    else "init: incomplete") + (" (dry run)" if c.a.dry_run else "")  # fmt: skip
    mark = {"ok": "PASS", "failed": "FAIL", "skipped": "skipped", "rejected": "REJECTED"}
    em.emit("agent_text", turn=0, text=headline + ":\n" + "\n".join(f"- {s['step']}: {mark[s['status']]} - {s['summary']}" for s in steps))
    ok = not blocking and bool(steps) and all(s["status"] in ("ok", "skipped") for s in steps)
    em.emit("session_state", state="finished" if ok else "failed", detail=headline)
    em.emit("task_complete", status="done" if ok else "init_failed", stop_reason="init", success=ok, summary=headline,
            metrics={"steps": len(steps)})  # fmt: skip
    print(f"ui_run: bringup {c.name}: " + ", ".join(f"{s['step']} {s['status']}" for s in steps))
    return 0 if ok else 1


class Ctx:
    """What the steps of one run share."""

    def __init__(self, a, em, ev, approval, cfg, hosts, env, log, run_dir):
        self.a, self.em, self.ev, self.approval, self.cfg = a, em, ev, approval, cfg
        self.hosts, self.env, self.log, self.run_dir, self.name = hosts, env, log, run_dir, run_dir.name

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
    if act["kind"] == "controller_start":
        cmd = "scripts/real/g1_task.sh start"
        if not a.dry_run and a.execute != "stream":  # push / none never move the robot, Stand included
            ev.execute_card("skipped", f"--execute {a.execute}: not started; run it yourself: {cmd}")
            ev.finish({"headline": f"{act.get('label')}: not started (--execute {a.execute})"}, "not_ready", False)
            return 1
        # moves_robot (a real run): the approval card always waits for the user's Approve, even with approval mode off,
        # so only an explicit Approve answers g1_task.sh's E-stop 'yes' prompt below
        ok, note = c.approval.ask(a.action, {}, f"{act.get('label')}: {cmd}", {
            "command": cmd + " (its 'yes' prompt is answered by this approval)", "moves_robot": not a.dry_run,
            "motion": "the controller's own standing pose (no reference motion)",
            "needs": "a running WALK=1 controller on the robot (WALK=1 bash run_real.sh)"})  # fmt: skip
        if not ok:
            ev.execute_card("skipped", f"rejected by the user{': ' + note if note else ''}")
            ev.finish({"headline": f"{act.get('label')} rejected"}, "rejected", False)
            return 1
        if a.dry_run:
            ev.execute_card("skipped", f"dry run: robot not connected; a real run would now: {cmd}")
            ev.finish({"headline": f"{act.get('label')}: dry run", "ready": True}, "done", True)
            return 0
        rc, tail = _sh(["bash", "scripts/real/g1_task.sh", "start"], c.log, c.env, timeout=120, stdin="yes\n")  # after an explicit Approve
        ev.execute_card("ok" if rc == 0 else "failed", f"{cmd} exit {rc}: {tail}")
        ev.finish({"headline": f"{act.get('label')}: exit {rc}"}, "done" if rc == 0 else "failed", rc == 0)
        return 0 if rc == 0 else 1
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
    """Question -> answered from the head camera (``run_question``); action: capture -> plan (Claude, API-1, export
    checks, [advisory sim check]) -> approval -> execute; a rejection re-plans with the user's note."""
    a, ev, em, name, approval = c.a, c.ev, c.em, c.name, c.approval
    if a.ask == "on":
        rq = run_question(c)
        if rq is not None:
            return rq
    src_txt = "dry run (recorded / synthetic frame)" if a.dry_run else "head D435i frame (rs_stream / cam_stream) + rt/lowstate"
    cid = "c0_capture"
    with em.call_scope(cid):
        em.emit("tool_call_start", call_id=cid, turn=0, skill="capture", tool_kind="perception", args={"source": src_txt})
        t0 = time.time()
        if a.dry_run:
            cap, src = dry_capture(a, c.cfg)
            rc, tail = 0, src
        else:
            cap, src, rc, tail = real_capture(name, c.hosts, c.log, c.env)
        em.emit("tool_call_result", call_id=cid, turn=0, skill="capture", status="ok" if rc == 0 else "failed",
                error_code=None if rc == 0 else "CAPTURE_FAILED", summary=f"{src}: {tail}"[:300], duration_s=time.time() - t0)  # fmt: skip
    if cap is None:
        ev.finish({"headline": f"capture failed: {tail}"}, "capture_failed", False)
        return 1
    em.emit("session_state", state="running", detail="planning")
    ev.gate = c.sim_gate()
    writer = c.writer()
    from agentic_humanoids.real.plan import plan_instruction

    instr, summary, ready, gates = a.instruction, {}, False, {}
    for attempt in range(a.max_replans + 1):
        n_rej = len(approval.rejections)
        ev.gates = {}
        _, summary = plan_instruction(instr, cap, c.cfg, c.run_dir, writer, events=ev)
        gates = {k: v for k, v in ev.gates.items() if v is not None}
        ready = bool(summary.get("ready")) or (a.dry_run and dry_ready(summary))
        if len(approval.rejections) == n_rej and ready and (a.dry_run or a.execute != "none"):
            c.ask_execute(summary, gates)
        new = approval.rejections[n_rej:]
        if not new:
            break
        fb = "; ".join(f"{r['tool']}({r['args'].get('object_id') or r['args'].get('mode') or ''})" + (f": {r['note']}" if r["note"] else "")
                       for r in new)  # fmt: skip
        if attempt == a.max_replans:
            ev.execute_card("skipped", f"rejected by the user ({fb}); no re-plans left")
            ev.finish({**summary, "headline": f"rejected by the user: {fb}"}, "rejected", False)
            return 1
        em.emit("user_message", text=f"(re-plan {attempt + 1}/{a.max_replans}) rejected: {fb}")
        instr = (f"{a.instruction}\nUser feedback: the user rejected {fb}. Make a different plan that respects this, "
                 "or report_infeasible / ask_clarification.")  # fmt: skip
    executed = c.execute(summary, ready)
    gate_ok = all(bool(g.get("passed")) for g in gates.values())
    summary["headline"] = (f"plan {summary.get('status')}, ready {ready}" + (", sim check (advisory) " + ("PASS" if gate_ok else "FAIL") if gates else "")
                           + (", streamed on the robot" if executed else "") + ("; dry run" if a.dry_run else ""))  # fmt: skip
    ev.finish(summary, "done" if ready else "not_ready", ready)
    print(f"ui_run: {'dry run ' if a.dry_run else ''}{name}: {em.seq} events, plan status {summary.get('status')}, ready {ready} "
          f"-> {c.run_dir / 'events.jsonl'}")  # fmt: skip
    return 0 if ready else 1


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    os.chdir(REPO)  # API-1 paths (bank, out_dir) are repo-relative
    from agentic_humanoids.common.events import EventEmitter
    from agentic_humanoids.real.approval import ApprovalGate
    from agentic_humanoids.real.config import load_hosts, load_real_config
    from agentic_humanoids.real.live_events import RealRunEvents

    run_dir = Path(a.out).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    em = EventEmitter.for_run(run_dir, run_dir.name)
    em.emit("session_state", state="starting", detail=("dry run (no robot)" if a.dry_run else "real robot")
            + f"; approval {'on' if a.approval == 'on' else 'off'}")  # fmt: skip
    em.emit("user_message", text=a.instruction)
    cfg = load_real_config(a.config, _overrides(a.set) or None)
    hosts = load_hosts()
    env = dict(os.environ, AH_SERVER=os.environ.get("AH_SERVER", hosts.get("AH_SERVER", "local")))
    approval = ApprovalGate(em, run_dir, default_on=a.approval == "on")
    ev = RealRunEvents(em, run_dir, cfg)  # no per-step approval: only the motion's execution waits (Ctx.ask_execute)
    c = Ctx(a, em, ev, approval, cfg, hosts, env, run_dir / "steps.log", run_dir)
    try:
        if a.bringup:
            return run_bringup(c)
        if a.init:
            return run_init_checks(c)
        return run_action(c) if a.action else run_instruction(c)
    except Exception as e:  # noqa: BLE001 - close the run for the page, then fail
        import traceback

        traceback.print_exc()
        em.emit("error", code="INTERNAL", message=f"{type(e).__name__}: {e}"[:500], recoverable=False)
        ev.finish({"headline": f"run crashed: {type(e).__name__}: {e}"[:300]}, "failed", False)
        return 2


if __name__ == "__main__":
    sys.exit(main())
