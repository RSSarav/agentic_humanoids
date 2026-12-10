"""Hand steps of a plan (``close_hand`` / ``open_hand`` with ``when: "now"``) for ``scripts/real/g1_task.sh``: what
the robot gets on ``push``, the text an operator reads, and the review of the results. Standard library only.

A plan's ``runs/real/<run>/summary.json`` lists its hand steps under ``hand_steps``. A step with ``when: "now"`` is a
command for the robot's ``hand_skill.py``; ``when: "at_contact"`` steps are already in the motion step's
``hand_schedule.json`` and are not handled here. A plan with ``press_step: null`` and at least one ``now`` step is
hand-only: there is no motion to copy, gate or stream.

Example:
    >>> summary = {"ready": True, "press_step": None, "reference_dir": None, "hand_steps": [
    ...     {"step": "step0", "file": "step0/hand.json", "when": "now", "skill_id": "close_hand",
    ...      "command": "grasp --type power --hand right", "hands": ["right"], "grasp_type": "power"}]}
    >>> plan = plan_hands(summary)
    >>> plan["motion_step"], plan["steps"]
    (None, [{'step': 'step0', 'skill_id': 'close_hand', 'action': 'grasp', 'args': ['grasp', '--type', 'power', '--hand', 'right'], 'hands': ['right'], 'grasp_type': 'power', 'after_motion': False}])
    >>> describe_steps(plan)
    ['step0 close_hand: grasp --type power --hand right']
    >>> result = {"format": "hand_result/1", "cmd": "grasp", "ok": True, "error": None,
    ...           "hands": {"right": {"verdict": "HELD", "contact": ["index", "thumb_bend"], "peak_force": 250}}}
    >>> review_steps(plan, {"step0": result})
    {'planned': 1, 'ran': 1, 'steps': [{'step': 'step0', 'skill_id': 'close_hand', 'action': 'grasp', 'grasp_type': 'power', 'verdicts': {'right': 'HELD'}, 'ok': True}], 'passed': True, 'problems': []}

CLI (``<run dir>`` = ``runs/real/<run>``):
    python -m agentic_humanoids.real.hand_steps kind <run dir>       # "<motion step or -> <now steps> <schedule yes|no>"
    python -m agentic_humanoids.real.hand_steps export <run dir>     # hand_steps.json for the robot, on stdout
    python -m agentic_humanoids.real.hand_steps describe <run dir>   # one line per step
    python -m agentic_humanoids.real.hand_steps review <run dir> <results dir> [--out FILE]   # exit 1 = not passed
Sample output (review):
    HAND STEPS PASS: 1/1 ran; step0 close_hand (power): right HELD
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from pathlib import Path
from typing import Any

__all__ = ["GOOD_VERDICT", "plan_hands", "robot_steps", "describe_steps", "review_steps", "review_files", "summary_line",
           "main"]

#: What each hand must end as for a step to count: the verdicts of ``hand_skill.py`` (docs/hand_skills.md).
GOOD_VERDICT = {"grasp": "HELD", "release": "OPEN"}
_OURS = {"--yes": 0, "--grasps": 1, "--config": 1, "--result": 1}  # flags the robot side adds itself: flag -> values
_STEP_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


def _args(command: Any) -> list[str]:
    """``hand_skill.py`` arguments of a step's ``command``: a leading ``python3 <path>/hand_skill.py`` and the flags
    the robot side adds itself are dropped; raises ``ValueError`` when it is not a grasp or a release."""
    if not isinstance(command, str) or not command.strip():
        raise ValueError("no command")
    words = shlex.split(command)
    if words and Path(words[0]).name.startswith("python"):
        words = words[1:]
    if words and Path(words[0]).name == "hand_skill.py":
        words = words[1:]
    args, skip = [], 0
    for w in words:
        if skip:
            skip -= 1
        elif w in _OURS:
            skip = _OURS[w]
        else:
            args.append(w)
    if not args or args[0] not in GOOD_VERDICT:
        raise ValueError(f"command {command!r} is not a hand_skill.py grasp or release")
    return args


def _index(step: Any) -> int | None:
    m = re.search(r"(\d+)$", str(step))
    return int(m.group(1)) if m else None


def plan_hands(summary: dict[str, Any]) -> dict[str, Any]:
    """The motion step and the ``now`` hand steps of a plan summary; never raises (``problems`` lists bad steps).

    ``motion_step`` is ``press_step``; when that is null it is ``None`` for a plan with ``now`` steps (hand-only) and
    ``"step0"`` otherwise, as before hand steps existed. ``after_motion``: the step comes after the motion step, so
    it runs once the motion has finished playing; a step listed before the motion runs before it is sent.

    Example:
        >>> p = plan_hands({"press_step": "step1", "hand_steps": [
        ...     {"step": "step0", "when": "now", "skill_id": "open_hand", "command": "release --hand right", "hands": ["right"]},
        ...     {"step": "step1", "when": "at_contact", "skill_id": "close_hand"},
        ...     {"step": "step2", "when": "now", "skill_id": "close_hand", "command": "python3 ah_tools/hand_skill.py grasp --type pinch --hand right --yes"}]})
        >>> p["motion_step"], [(s["step"], s["after_motion"], s["args"]) for s in p["steps"]]
        ('step1', [('step0', False, ['release', '--hand', 'right']), ('step2', True, ['grasp', '--type', 'pinch', '--hand', 'right'])])
        >>> plan_hands({"press_step": None})["motion_step"], plan_hands({"hand_steps": [{"step": "step0", "when": "now"}]})["problems"]
        ('step0', ['hand step step0: no command'])
    """
    listed = summary.get("hand_steps") if isinstance(summary, dict) else None
    now = [s for s in listed or [] if isinstance(s, dict) and s.get("when") == "now"]
    motion = summary.get("press_step") if isinstance(summary, dict) else None
    if not isinstance(motion, str) or not motion:
        motion = None if now else "step0"
    steps, problems = [], []
    for s in now:
        name = s.get("step")
        try:
            if not isinstance(name, str) or not _STEP_NAME.match(name):
                raise ValueError("bad step name")
            if name in [x["step"] for x in steps]:
                raise ValueError("listed twice")
            args = _args(s.get("command"))
        except ValueError as e:
            problems.append(f"hand step {name}: {e}")
            continue
        after = motion is not None and (_index(name) is None or _index(motion) is None or _index(name) > _index(motion))
        steps.append({"step": name, "skill_id": str(s.get("skill_id") or ""), "action": args[0], "args": args,
                      "hands": [str(h) for h in s.get("hands") or []], "grasp_type": s.get("grasp_type"),
                      "after_motion": after})
    return {"motion_step": motion, "steps": steps, "problems": problems}


def robot_steps(summary: dict[str, Any]) -> dict[str, Any]:
    """Content of the robot's ``hand_steps.json`` (read by ``hand_run.py steps``); raises ``ValueError`` when the
    plan is not ready or a step cannot be run as written.

    Example:
        >>> robot_steps({"ready": True, "press_step": None, "hand_steps": [
        ...     {"step": "step0", "when": "now", "skill_id": "open_hand", "command": "release --hand both", "hands": ["left", "right"]}]})
        {'version': 1, 'motion_step': None, 'steps': [{'step': 'step0', 'skill_id': 'open_hand', 'action': 'release', 'args': ['release', '--hand', 'both'], 'hands': ['left', 'right'], 'grasp_type': None, 'after_motion': False}]}
        >>> robot_steps({"ready": False, "errors": ["no hand is mounted"]})
        Traceback (most recent call last):
        ValueError: plan not ready: no hand is mounted
    """
    if not summary.get("ready"):
        raise ValueError("plan not ready: " + "; ".join(summary.get("errors") or summary.get("robot_problems") or ["see summary.json"]))
    plan = plan_hands(summary)
    if plan["problems"]:
        raise ValueError("; ".join(plan["problems"]))
    return {"version": 1, "motion_step": plan["motion_step"], "steps": plan["steps"]}


def describe_steps(plan: dict[str, Any]) -> list[str]:
    """One line per ``now`` step, in the order they run; with a motion in the plan each says on which side of it.

    Example:
        >>> describe_steps({"motion_step": "step0", "steps": [{"step": "step1", "skill_id": "close_hand", "after_motion": True,
        ...                                                    "args": ["grasp", "--type", "pinch", "--hand", "right"]}]})
        ['after the motion: step1 close_hand: grasp --type pinch --hand right']
    """
    lines = []
    for s in sorted(plan["steps"], key=lambda s: bool(s.get("after_motion"))):
        where = "" if plan.get("motion_step") is None else ("after the motion: " if s.get("after_motion") else "before the motion: ")
        lines.append(f"{where}{s['step']} {s.get('skill_id') or s['args'][0]}: {' '.join(s['args'])}")
    return lines


def review_steps(plan: dict[str, Any], results: dict[str, Any]) -> dict[str, Any]:
    """Compare each ``now`` step with its result file content (``results``: step name -> dict, or missing).

    A step is ok when its result has no ``error`` and every hand in it, and every hand the plan names, ended ``HELD``
    (a grasp, ``close_hand``) or ``OPEN`` (a release, ``open_hand``). A missing result is a failed step.

    Example:
        >>> plan = plan_hands({"hand_steps": [{"step": "step0", "when": "now", "skill_id": "close_hand", "hands": ["right"],
        ...                                    "command": "grasp --type power --hand right", "grasp_type": "power"}]})
        >>> r = review_steps(plan, {"step0": {"ok": False, "error": None, "hands": {"right": {"verdict": "NOT_HELD", "reason": "no contact"}}}})
        >>> r["passed"], r["problems"]
        (False, ['step0 close_hand: right hand ended NOT_HELD, not HELD (no contact)'])
        >>> review_steps(plan, {})["problems"]
        ['step0 close_hand: no result (the step did not run, or its result was not fetched)']
    """
    out: dict[str, Any] = {"planned": len(plan["steps"]), "ran": 0, "steps": [], "passed": False,
                           "problems": list(plan.get("problems") or [])}
    for s in plan["steps"]:
        what, want, res = f"{s['step']} {s.get('skill_id') or s['action']}", GOOD_VERDICT[s["action"]], results.get(s["step"])
        row = {"step": s["step"], "skill_id": s.get("skill_id"), "action": s["action"], "grasp_type": s.get("grasp_type"),
               "verdicts": {}, "ok": False}
        out["steps"].append(row)
        if not isinstance(res, dict):
            out["problems"].append(f"{what}: no result (the step did not run, or its result was not fetched)")
            continue
        out["ran"] += 1
        before = len(out["problems"])
        hands = res.get("hands") if isinstance(res.get("hands"), dict) else {}
        if res.get("error"):
            err = res["error"] if isinstance(res["error"], dict) else {"message": str(res["error"])}
            out["problems"].append(f"{what}: {err.get('code') or 'ERROR'}: {err.get('message')}")
        for name in list(hands) + [h for h in s.get("hands") or [] if h not in hands]:
            hand = hands.get(name) if isinstance(hands.get(name), dict) else {}
            row["verdicts"][name] = hand.get("verdict")
            if hand.get("verdict") != want and not res.get("error"):
                why = f" ({hand['reason']})" if hand.get("reason") else ""
                out["problems"].append(f"{what}: {name} hand ended {hand.get('verdict') or 'with no verdict'}, not {want}{why}")
        if not row["verdicts"] and not res.get("error"):
            out["problems"].append(f"{what}: the result names no hand")
        row["ok"] = len(out["problems"]) == before
    out["passed"] = not out["problems"]
    return out


def _summary(run_dir: str | Path) -> dict[str, Any]:
    try:
        s = json.loads((Path(run_dir) / "summary.json").read_text())
    except (OSError, ValueError):
        return {}
    return s if isinstance(s, dict) else {}


def review_files(run_dir: str | Path, results_dir: str | Path) -> dict[str, Any]:
    """:func:`review_steps` for ``<run dir>/summary.json`` and the ``<step>_result.json`` files in ``results_dir``.

    Example:
        >>> import tempfile
        >>> d = Path(tempfile.mkdtemp())
        >>> _ = (d / "summary.json").write_text(json.dumps({"ready": True, "press_step": None, "hand_steps": [
        ...     {"step": "step0", "when": "now", "skill_id": "open_hand", "command": "release --hand right", "hands": ["right"]}]}))
        >>> _ = (d / "step0_result.json").write_text(json.dumps({"ok": True, "error": None, "hands": {"right": {"verdict": "OPEN"}}}))
        >>> review_files(d, d)["passed"]
        True
    """
    plan, results = plan_hands(_summary(run_dir)), {}
    for s in plan["steps"]:
        try:
            results[s["step"]] = json.loads((Path(results_dir) / f"{s['step']}_result.json").read_text())
        except (OSError, ValueError):
            pass
    return review_steps(plan, results)


def summary_line(review: dict[str, Any]) -> str:
    """The one line the ``review`` command prints.

    Example:
        >>> summary_line({"planned": 1, "ran": 0, "steps": [], "passed": False, "problems": ["step0 close_hand: no result"]})
        'HAND STEPS FAIL: 0/1 ran; step0 close_hand: no result'
    """
    head = f"{review['ran']}/{review['planned']} ran"
    if not review["passed"]:
        return f"HAND STEPS FAIL: {head}; " + "; ".join(review["problems"])
    rows = [f"{r['step']} {r['skill_id'] or r['action']}" + (f" ({r['grasp_type']})" if r.get("grasp_type") else "") + ": "
            + ", ".join(f"{h} {v}" for h, v in r["verdicts"].items()) for r in review["steps"]]
    return f"HAND STEPS PASS: {head}" + "".join(f"; {r}" for r in rows)


def main(argv: list[str] | None = None) -> int:
    """CLI for ``scripts/real/g1_hands.sh``; returns the exit code.

    ``kind`` exits 1 when ``summary.json`` names a hand schedule that is not ``<motion step>/hand_schedule.json`` or is
    not there: a pick must not be taken for a press.

    Example (a run folder without a summary reads as a plan with a motion in step0 and no hand steps):
        >>> main(["kind", "/nonexistent/run"])
        step0 0 no
        0
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("kind", "export", "describe", "review"):
        p = sub.add_parser(name)
        p.add_argument("run_dir", help="runs/real/<run>")
        if name == "review":
            p.add_argument("results_dir", help="folder with the <step>_result.json files fetched from the robot")
            p.add_argument("--out", help="write the review to this JSON file")
    a = ap.parse_args(argv)
    summary = _summary(a.run_dir)
    plan = plan_hands(summary)
    if a.cmd == "kind":
        motion = plan["motion_step"]
        want = f"{motion}/hand_schedule.json" if motion else None  # where g1_hands.sh takes the schedule from
        if "hand_schedule" in summary:  # the planner's word (real.plan): a file left by an earlier plan does not count
            named = summary["hand_schedule"]
            if named and (named != want or not (Path(a.run_dir) / named).is_file()):
                print(f"hand steps: summary.json names the hand schedule {named!r}: expected the file {want!r}", file=sys.stderr)
                return 1
            schedule = bool(named)
        else:  # a summary without the key (written before picks existed): the file next to the motion step
            schedule = want is not None and (Path(a.run_dir) / want).is_file()
        print(f"{motion or '-'} {len(plan['steps']) + len(plan['problems'])} {'yes' if schedule else 'no'}")
        return 0
    if a.cmd == "export":
        try:
            print(json.dumps(robot_steps(summary)))
        except ValueError as e:
            print(f"hand steps: {e}", file=sys.stderr)
            return 1
        return 0
    if a.cmd == "describe":
        print("\n".join(describe_steps(plan) + [f"NOT RUNNABLE: {p}" for p in plan["problems"]]))
        return 0
    review = review_files(a.run_dir, a.results_dir)
    if a.out:
        Path(a.out).write_text(json.dumps(review, indent=1))
    print(summary_line(review))
    return 0 if review["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
