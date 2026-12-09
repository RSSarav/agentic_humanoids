"""Hand review of a pick run: did the hands do what the plan's hand schedule asked, on time, and did each grasp hold?

Inputs are two JSON documents. The schedule is ``hand_schedule.json``, written by the planner next to the pick step.
The result is ``hand_result.json``, written on the robot by ``scripts/real/robot/inspire_hand.py track --result``
(started by ``stream_motion.py --hands``) and copied back by ``scripts/real/g1_task.sh review``. Standard library only.

Example:
    >>> schedule = {"version": 1, "arm": "right", "before": [{"hand": "right", "action": "open"}],
    ...             "actions": [{"t_s": 12.3, "frame": 615, "hand": "right", "action": "grasp"}]}
    >>> result = {"t0": 1765200000.0, "stopped_early": False, "events": [
    ...     {"event": "start", "t0": 1765200000.0},
    ...     {"event": "grasp", "t_s": 12.3, "hand": "right", "late_s": 0.03, "held": True, "peak_force": [0, 0, 310, 420, 260, 0]}]}
    >>> review_hands(schedule, result)
    {'planned': 1, 'fired': 1, 'max_late_s': 0.03, 'late_limit_s': 0.5, 'stopped_early': False, 'grasps': [{'hand': 'right', 't_s': 12.3, 'held': True, 'late_s': 0.03, 'peak_force': 420, 'lowest_force_while_held': None}], 'passed': True, 'problems': []}

CLI (exit 0 = passed, 1 = not passed, 2 = the schedule cannot be read):
    python -m agentic_humanoids.real.hand_review <step>/hand_schedule.json <step>/robot_logs/hand/hand_result.json --out <step>/hand_review.json
Sample output:
    HAND REVIEW PASS: 1/1 actions fired, latest 0.03 s late; right grasp at 12.30 s HELD (peak force 420)
With ``--describe`` and no result it prints what the schedule asks of the hands (:func:`describe_schedule`), one per line.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

__all__ = ["DEFAULT_MAX_LATE_S", "describe_schedule", "review_hands", "review_files", "summary_line", "main"]

#: An action that fires later than this after its planned time fails the review (the tool reports ``late_s``).
DEFAULT_MAX_LATE_S = 0.5
_TIME_TOL_S = 1e-3  # a result event belongs to the planned action with the same hand, action and time
_ACTIONS = ("open", "grasp", "release")  # the scheduled actions; any other event (start, preshape, ...) is not one


def describe_schedule(schedule: dict[str, Any]) -> list[str]:
    """One line per thing the hands will do, in order: the state set before the motion, then the timed actions.

    Example:
        >>> describe_schedule({"before": [{"hand": "right", "action": "open"}], "actions": [
        ...     {"t_s": 20.0, "hand": "right", "action": "release"},
        ...     {"t_s": 12.3, "frame": 615, "hand": "right", "action": "grasp", "grasp": "pinch"}]})
        ['before the motion: right open', '12.30 s (frame 615): right grasp (pinch)', '20.00 s: right release']
        >>> describe_schedule({})
        ['no hand actions']
    """
    lines = [f"before the motion: {b.get('hand')} {b.get('action')}" for b in schedule.get("before") or []]
    for a in sorted(schedule.get("actions") or [], key=lambda r: float(r.get("t_s", 0.0))):
        frame = f" (frame {a['frame']})" if a.get("frame") is not None else ""
        kind = f" ({a['grasp']})" if a.get("grasp") else ""  # a typed grasp (docs/hand_skills.md)
        lines.append(f"{float(a.get('t_s', 0.0)):.2f} s{frame}: {a.get('hand')} {a.get('action')}{kind}")
    return lines or ["no hand actions"]


def _events(result: Any) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
    """(result dict, its action events or None): accepts the dict itself or the tool's ``--json`` wrapper."""
    if isinstance(result, dict) and "events" not in result and isinstance(result.get("hands"), dict):
        result = result["hands"]
    if not isinstance(result, dict) or not isinstance(result.get("events"), list):
        return (result if isinstance(result, dict) else {}), None
    return result, [e for e in result["events"] if isinstance(e, dict) and e.get("event") in _ACTIONS]


def _preshapes(result: dict[str, Any]) -> list[dict[str, Any]]:
    """The pre-shapes ``track --grasps`` did at the start (a hand whose first action is a typed grasp), by hand."""
    pre = result.get("preshaped") if isinstance(result.get("preshaped"), dict) else {}
    keys = ("grasp_type", "reached", "idle_ok", "reason", "seconds")
    return [{"hand": hand, **{k: rec.get(k) for k in keys}} for hand, rec in sorted(pre.items()) if isinstance(rec, dict)]


def _preshape_text(pre: dict[str, Any]) -> str:
    state = "not reached" if not pre["reached"] else "the idle-force check failed" if pre["idle_ok"] is False else "reached"
    return f"{pre['hand']} pre-shape ({pre['grasp_type']}) at the start: {state}" + (f" ({pre['reason']})" if pre.get("reason") else "")


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def review_hands(schedule: dict[str, Any], result: dict[str, Any] | None,
                 max_late_s: float = DEFAULT_MAX_LATE_S) -> dict[str, Any]:
    """Compare the hand tool's result with the schedule; ``passed`` only if every claim could be checked and holds.

    A result of ``track --grasps`` also carries ``preshaped`` (the pre-shape each hand with a typed first grasp did at
    the start; a ``preshape`` event is not an action) and, per grasp, ``together_with`` (a two-hand type ran on both
    hands as one), ``idle_check`` / ``idle_check_why`` and ``refused``; a tool that gave up has ``error`` and, after a
    lost hand, ``held_at``. They are reported (``preshapes``, the grasp entries, ``error``, ``held_at``). A pre-shape
    that was not reached or failed its idle-force check is not a failure by itself: the grasp checks again when it
    fires, and the review fails when that grasp was then refused or did not hold.

    Not passed when: there is no result, the tool stopped early or with an error, a planned action has no event, an event does not
    say how late it fired or fired more than ``max_late_s`` late, a grasp is not reported as held, a grasp the schedule
    gives a type (``"grasp": "tripod"``) ran as another one (``grasp_type`` of its event), or the result has actions
    the schedule does not (the result of another run). A schedule without timed actions passes with no result.

    Example (the grasp fired 0.9 s late and closed on nothing; the release never fired):
        >>> schedule = {"actions": [{"t_s": 12.3, "hand": "right", "action": "grasp"},
        ...                         {"t_s": 20.0, "hand": "right", "action": "release"}]}
        >>> result = {"t0": 1765200000.0, "stopped_early": True, "events": [
        ...     {"event": "grasp", "t_s": 12.3, "hand": "right", "late_s": 0.9, "held": False}]}
        >>> r = review_hands(schedule, result)
        >>> r["planned"], r["fired"], r["max_late_s"], r["passed"]
        (2, 1, 0.9, False)
        >>> r["problems"]
        ['the hand tool stopped early (the playback ended first)', 'right grasp at 12.30 s fired 0.90 s late (limit 0.50 s)', 'right grasp at 12.30 s did not hold', 'right release at 20.00 s did not fire']
        >>> review_hands(schedule, None)["problems"]
        ['no hand result: the hand tool wrote none']
    """
    planned = sorted(schedule.get("actions") or [], key=lambda r: float(r.get("t_s", 0.0)))
    out: dict[str, Any] = {"planned": len(planned), "fired": 0, "max_late_s": None, "late_limit_s": max_late_s,
                           "stopped_early": None, "grasps": [], "passed": False, "problems": []}
    problems: list[str] = out["problems"]
    if result is None:
        if planned:
            problems.append("no hand result: the hand tool wrote none")
        out["passed"] = not problems
        return out
    result, events = _events(result)
    if "preshaped" in result or "held_at" in result or result.get("error"):  # a result without these reviews as before
        out.update(preshapes=_preshapes(result), error=result.get("error"), held_at=result.get("held_at"))
    if result.get("error"):  # the tool gave up (a lost hand, a refusal before anything moved) or was interrupted
        held = f"; every joint was commanded to its measured angle: {result['held_at']}" if result.get("held_at") else ""
        problems.append(f"the hand tool stopped with an error: {result['error']}{held}")
    if events is None:
        if not result.get("error"):
            problems.append("the hand result has no list of events")
        return out
    pre_of = {p["hand"]: p for p in out.get("preshapes") or []}
    out["stopped_early"] = bool(result.get("stopped_early"))
    if out["stopped_early"]:
        problems.append("the hand tool stopped early (the playback ended first)")
    lates: list[float] = []
    grasp_of: dict[str, dict[str, Any]] = {}  # hand -> its last grasp, for the lowest force reported at the release
    for a in planned:
        hand, action, t = a.get("hand"), a.get("action"), float(a.get("t_s", 0.0))
        what = f"{hand} {action} at {t:.2f} s"
        ev = next((e for e in events if e.get("event") == action and e.get("hand") == hand
                   and _num(e.get("t_s")) is not None and abs(e["t_s"] - t) <= _TIME_TOL_S), None)
        if ev is None:
            problems.append(f"{what} did not fire")
            continue
        events.remove(ev)
        out["fired"] += 1
        late = _num(ev.get("late_s"))
        if late is None:
            problems.append(f"{what}: the result does not say how late it fired")
        else:
            lates.append(late)
            if abs(late) > max_late_s:
                problems.append(f"{what} fired {late:.2f} s late (limit {max_late_s:.2f} s)")
        if action == "grasp":
            peak = [p for p in ev.get("peak_force") or [] if _num(p) is not None] if isinstance(ev.get("peak_force"), list) else []
            grasp = {"hand": hand, "t_s": t, "held": ev.get("held") is True, "late_s": late,
                     "peak_force": max(peak) if peak else None, "lowest_force_while_held": None}
            if a.get("grasp"):  # a typed grasp (docs/hand_skills.md): that type must be the one that ran
                grasp["grasp_type"] = ev.get("grasp_type")
                if ev.get("grasp_type") != a["grasp"]:
                    ran = f"ran as '{ev['grasp_type']}'" if ev.get("grasp_type") else "the result does not say which grasp ran"
                    problems.append(f"{what}: {ran}, the schedule asks for '{a['grasp']}'")
            grasp.update({k: ev[k] for k in ("together_with", "idle_check", "idle_check_why", "refused") if ev.get(k)})
            other = ev.get("together_with")  # a two-hand grasp (the clamp): both hands as one, held on both or neither
            if other and not any(b.get("hand") == other and b.get("action") == "grasp" and b.get("grasp") == a.get("grasp")
                                 and abs(float(b.get("t_s", 0.0)) - t) <= _TIME_TOL_S for b in planned):
                problems.append(f"{what} ran together with the {other} hand, which the schedule does not ask for")
            out["grasps"].append(grasp)
            grasp_of[str(hand)] = grasp
            if ev.get("refused"):  # the driver's idle-force check stopped it; say so, and what the pre-shape found
                pre = pre_of.get(str(hand))
                bad = pre is not None and (not pre["reached"] or pre["idle_ok"] is False)
                problems.append(f"{what} was refused: {ev['refused']}" + (f"; {_preshape_text(pre)}" if bad else ""))
            elif not grasp["held"]:
                why = f" ({ev['reason']})" if ev.get("reason") else ""
                problems.append(f"{what} did not hold{why}" if ev.get("held") is False else f"{what}: the result does not say it held")
        elif str(hand) in grasp_of:
            grasp_of.pop(str(hand))["lowest_force_while_held"] = _num(ev.get("lowest_force_while_held"))
    if events:
        problems.append(f"the result has {len(events)} action(s) that are not in the schedule (the result of another run?)")
    out["max_late_s"] = max(lates, key=abs) if lates else None
    out["passed"] = not problems
    return out


def review_files(schedule_path: str | Path, result_path: str | Path,
                 max_late_s: float = DEFAULT_MAX_LATE_S) -> dict[str, Any]:
    """:func:`review_hands` on two files; a missing or unreadable result file is a failed review, not an error.

    Example:
        >>> import json, tempfile
        >>> d = Path(tempfile.mkdtemp())
        >>> _ = (d / "hand_schedule.json").write_text(json.dumps({"actions": [{"t_s": 1.0, "hand": "left", "action": "open"}]}))
        >>> review_files(d / "hand_schedule.json", d / "hand_result.json")["problems"]
        ['no hand result: hand_result.json was not found (the hand tool did not run, or its files were not fetched)']
    """
    schedule = json.loads(Path(schedule_path).read_text())
    if not isinstance(schedule, dict):
        raise ValueError(f"{schedule_path}: not a JSON object")
    result_path = Path(result_path)
    planned = bool(schedule.get("actions"))
    why = None
    if not result_path.exists():
        result, why = None, f"{result_path.name} was not found (the hand tool did not run, or its files were not fetched)"
    else:
        try:
            result = json.loads(result_path.read_text())
        except (OSError, ValueError) as e:
            result, why = None, f"{result_path.name} cannot be read ({e})"
    review = review_hands(schedule, result, max_late_s)
    if why and planned:
        review["problems"] = [f"no hand result: {why}"]
        review["passed"] = False
    return review


def summary_line(review: dict[str, Any]) -> str:
    """The one line the CLI prints.

    Example:
        >>> summary_line({"planned": 1, "fired": 0, "max_late_s": None, "grasps": [], "passed": False,
        ...               "problems": ["right grasp at 12.30 s did not fire"]})
        'HAND REVIEW FAIL: 0/1 actions fired; right grasp at 12.30 s did not fire'
    """
    head = f"{review['fired']}/{review['planned']} actions fired"
    if review.get("max_late_s") is not None:
        head += f", latest {review['max_late_s']:.2f} s late"
    if not review["passed"]:
        return f"HAND REVIEW FAIL: {head}; " + "; ".join(review["problems"])
    grasps = [f"{g['hand']} grasp{' (' + g['grasp_type'] + ')' if g.get('grasp_type') else ''} at {g['t_s']:.2f} s HELD"
              + (f" together with {g['together_with']}" if g.get("together_with") else "")
              + (f" (peak force {g['peak_force']})" if g.get("peak_force") is not None else "") for g in review["grasps"]]
    pre = [_preshape_text(p) for p in review.get("preshapes") or []]
    return f"HAND REVIEW PASS: {head}" + "".join(f"; {g}" for g in grasps + pre)


def main(argv: list[str] | None = None) -> int:
    """CLI: review, print one line, write ``--out`` (or ``--describe`` the schedule); returns the exit code.

    Example:
        >>> main(["/nonexistent/hand_schedule.json", "/nonexistent/hand_result.json"])
        2
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("schedule", help="hand_schedule.json of the pick step")
    ap.add_argument("result", nargs="?", help="hand_result.json fetched from the robot (the file may be missing)")
    ap.add_argument("--describe", action="store_true", help="only print what the schedule asks of the hands")
    ap.add_argument("--out", help="write the review to this JSON file")
    ap.add_argument("--max-late-s", type=float, default=DEFAULT_MAX_LATE_S,
                    help=f"latest an action may fire after its planned time (default {DEFAULT_MAX_LATE_S})")
    a = ap.parse_args(argv)
    if not a.describe and a.result is None:
        ap.error("give the result file, or --describe")
    try:
        if a.describe:
            print("\n".join(describe_schedule(json.loads(Path(a.schedule).read_text()))))
            return 0
        review = review_files(a.schedule, a.result, a.max_late_s)
    except (OSError, ValueError, AttributeError, TypeError) as e:
        print(f"hand review: cannot read the schedule ({e})", file=sys.stderr)
        return 2
    if a.out:
        Path(a.out).write_text(json.dumps(review, indent=1))
    print(summary_line(review))
    return 0 if review["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
