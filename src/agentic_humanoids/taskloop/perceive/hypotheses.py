"""Explore step 1: Claude ranks where a not-found object most likely is (``LocationHypothesis``), with one small
bounded move toward each, through the configured LLM backend (``agent/llm/backends.py``: ``ask_image`` for the first
look, ``ask_text`` afterwards; R10 CaP-X: text visual diffs, not a second image).

Code enforces the bounds, not Claude: a suggested move outside ``explore`` caps (:meth:`ExploreMove.check`) is dropped
(the hypothesis stays, with the reason noted); likelihoods are clipped to 0..1; at most ``explore.max_hypotheses``,
sorted most likely first.

Example (a scripted backend; no network):
    >>> class B:
    ...     def ask_image(self, png, q, system=None, schema=None):
    ...         return {"hypotheses": [{"where": "table to my left", "reason": "cups were there", "likelihood": 0.6,
    ...                                 "suggested": {"kind": "turn", "magnitude": 40}},
    ...                                {"where": "behind me", "reason": "", "likelihood": 0.3,
    ...                                 "suggested": {"kind": "turn", "magnitude": 180}}]}
    >>> hs = ClaudeHypothesisRanker(B()).rank("red cup", b"png", [], TaskloopConfig())
    >>> [(h.where, h.suggested.magnitude if h.suggested else None) for h in hs]
    [('table to my left', 40.0), ('behind me', None)]
    >>> hs[1].reason
    '[suggested move dropped: turn |180| deg outside (0, 90]]'
"""

from __future__ import annotations

import json
from typing import Any

from agentic_humanoids.taskloop.config import TaskloopConfig
from agentic_humanoids.taskloop.interfaces import ExploreMove, ExploreStep, LocationHypothesis

__all__ = ["ClaudeHypothesisRanker", "HYPOTHESES_SCHEMA", "history_text", "parse_hypotheses"]

HYPOTHESES_SCHEMA: dict[str, Any] = {
    "type": "object", "required": ["hypotheses"],
    "properties": {"hypotheses": {"type": "array", "items": {
        "type": "object", "required": ["where", "reason", "likelihood"],
        "properties": {"where": {"type": "string"}, "reason": {"type": "string"}, "likelihood": {"type": "number"},
                       "suggested": {"type": "object", "properties": {
                           "kind": {"type": "string", "enum": ["back", "forward", "sidestep", "turn", "look_lower", "stand_tall", "walk"]},
                           "magnitude": {"type": "number"}}}}}}}}  # fmt: skip

SYSTEM = (
    "You are a Unitree G1 humanoid robot looking for an object you cannot see. Rank where it most likely is (e.g. 'on "
    "the table to my left', 'behind me', 'on the floor', 'on a higher shelf'), each with a one-sentence reason from what "
    "you see and saw before, a likelihood 0-1, and ONE small move toward it: back / forward (metres > 0), sidestep "
    "(metres, + left), turn (degrees, + left, any angle), look_lower (pelvis drop in metres; knees and hips), stand_tall "
    "(0), walk (metres forward, to a farther viewpoint). Stay inside the bounds given. Reply with JSON only.")  # fmt: skip


def history_text(history: list[ExploreStep], max_chars: int = 1500) -> str:
    """The explore history as short lines (move, result, visual diff), newest last.

    Example:
        >>> from agentic_humanoids.taskloop.interfaces import NotFound
        >>> history_text([ExploreStep(index=0, move=ExploreMove(kind="turn", magnitude=30), result=NotFound(phrase="cup", reason="none"),
        ...                           visual_diff="view changed 60% of pixels")])
        '#0 turn 30: not found (none); view changed 60% of pixels'
    """
    lines = []
    for s in history:
        mv = f"{s.move.kind} {s.move.magnitude:g}" if s.move else f"level {s.level}"
        r = s.result
        res = ("not looked" if r is None else f"not found ({r.reason})" if r.kind == "not_found"
               else f"FOUND {r.confidence:.2f} at {tuple(round(v, 2) for v in r.point_rb)}")  # fmt: skip
        lines.append(f"#{s.index} {mv}: {res}" + (f"; {s.visual_diff}" if s.visual_diff else ""))
    return "\n".join(lines)[-max_chars:]


def _bounds(cfg: TaskloopConfig) -> str:
    e = cfg.explore
    return (f"bounds: back/forward <= {e.max_step_m:g} m, sidestep |d| <= {e.max_sidestep_m:g} m, turn |deg| <= {e.max_turn_deg:g}, "
            f"look_lower <= {e.max_look_lower_m:g} m, walk <= {e.max_walk_m:g} m; at most {e.max_hypotheses} hypotheses")  # fmt: skip


def parse_hypotheses(reply: dict[str, Any] | str, cfg: TaskloopConfig) -> list[LocationHypothesis]:
    """Validate Claude's reply (code enforces the bounds; see the module docstring).

    Example:
        >>> parse_hypotheses('{"hypotheses": [{"where": "floor", "reason": "fell", "likelihood": 1.4}]}', TaskloopConfig())[0].likelihood
        1.0
        >>> parse_hypotheses({"nope": 1}, TaskloopConfig())
        []
    """
    if isinstance(reply, str):
        try:
            reply = json.loads(reply[reply.find("{") : reply.rfind("}") + 1])
        except ValueError:
            return []
    out = []
    for h in (reply.get("hypotheses") or [])[: cfg.explore.max_hypotheses] if isinstance(reply, dict) else []:
        try:
            reason, sug = str(h.get("reason", ""))[:200], None
            if isinstance(h.get("suggested"), dict):
                try:
                    mv = ExploreMove(kind=h["suggested"]["kind"], magnitude=float(h["suggested"].get("magnitude", 0.0)),
                                     reason=str(h.get("where", ""))[:120])  # fmt: skip
                    bad = mv.check(cfg)
                except (KeyError, ValueError, TypeError) as e:
                    mv, bad = None, [f"invalid move: {e}"[:80]]
                if bad:
                    reason = (reason + " " if reason else "") + f"[suggested move dropped: {'; '.join(bad)}]"
                else:
                    sug = mv
            out.append(LocationHypothesis(where=str(h["where"])[:120], reason=reason,
                                          likelihood=min(1.0, max(0.0, float(h.get("likelihood", 0.0)))), suggested=sug))  # fmt: skip
        except (KeyError, ValueError, TypeError, AttributeError):
            continue
    return sorted(out, key=lambda x: -x.likelihood)


class ClaudeHypothesisRanker:
    """Ranks likely locations with an LLM backend (``ask_image`` when ``png`` is given, else ``ask_text``).
    ``from_settings()`` builds the backend of ``configs/llm.yaml``. A backend failure gives [] (``last_error`` says why).

    Example: see the module docstring.
    """

    def __init__(self, backend: Any) -> None:
        self.backend = backend
        self.last_error: str | None = None
        self.last_reply: Any = None

    @classmethod
    def from_settings(cls) -> ClaudeHypothesisRanker:
        """With the active backend of ``configs/llm.yaml`` (credentials from the git-ignored secrets file).

        Example::

            ranker = ClaudeHypothesisRanker.from_settings()
        """
        from agentic_humanoids.agent.llm.backends import make_backend

        return cls(make_backend())

    def rank(self, phrase: str, png: bytes | None, history: list[ExploreStep], cfg: TaskloopConfig) -> list[LocationHypothesis]:
        """Ask once; parse with :func:`parse_hypotheses`.

        Example: see the module docstring.
        """
        q = (f"Object to find: {phrase!r}. {_bounds(cfg)}.\nWhat you tried so far (text, newest last):\n"
             f"{history_text(history) or '(nothing yet)'}\n"
             + ("The image is your head camera now." if png else "No image this time (you saw the view before); use the text above.")
             + "\nReply: {\"hypotheses\": [{\"where\", \"reason\", \"likelihood\", \"suggested\": {\"kind\", \"magnitude\"}}]}")  # fmt: skip
        self.last_error = None
        try:
            if png is not None:
                self.last_reply = self.backend.ask_image(png, q, system=SYSTEM, schema=HYPOTHESES_SCHEMA)
            else:
                self.last_reply, _ = self.backend.ask_text(SYSTEM, q)
        except Exception as e:  # noqa: BLE001 - the explore loop escalates instead
            self.last_error = f"{type(e).__name__}: {e}"[:300]
            return []
        return parse_hypotheses(self.last_reply, cfg)
