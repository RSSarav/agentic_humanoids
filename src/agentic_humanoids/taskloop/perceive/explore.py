"""The explore executor: what happens when the object is not found (user spec + R5 Being-0 active viewpoint, R2 local
recovery, R10 visual diffs, R12 caps, R13 gate log). Levels (``ExploreStep.level``):

0. **Retry the current view** (no motion, no Claude): ``locate`` again with the threshold x ``retry_score_scale``,
   then each ``retry_methods`` (``colour``).
1. **Likely-location hypotheses**: Claude looks at the head view (image on the first look only, then text) and ranks
   where the object likely is, each with a reason and a small move (``Perceiver.hypotheses``) -- or Claude passes them
   itself in the ``explore`` tool call (:func:`handle_explore_tool`).
2. **One small bounded move toward the best hypothesis** of ANY magnitude inside the caps (step back / forward,
   sidestep, turn by any angle, ``look_lower`` = DreamControl squat-and-lean with knees / hips, ``stand_tall``):
   feasibility first (R7), then a LIVE DreamControl motion (``MotionGenerator.generate``), then the always-asked
   approval card and SONIC (``Executor.approve_and_stream``; a failed export check is refused there), then re-locate
   (and the level-0 retry on the new view) and a text visual diff; the hypotheses are re-ranked with that history.
3. **Walk** to a farther viewpoint (``walk`` move, ``max_walk_m``), same path.
4. **Escalate** to the user (``UserAsker``): caps spent, no hypothesis, no move within bounds, or a motion that did not
   complete.

A user rejection (``stop='rejected'``) or a motion that did not complete (``stop='stopped'``: monitor breach / soft stop,
export or stream error) ends the session: every later :meth:`ExploreSession.move` returns a REFUSED step without
generating or streaming anything, so Claude's next ``explore`` call cannot silently re-arm the robot.

Code enforces every cap, never Claude: per-move sizes (``ExploreMove.check``), ``max_moves`` and
``max_displacement_m`` per object (a move that would pass a cap is refused before anything is generated). A move that
streamed counts against the caps even if it stopped early.

Example (fakes: the cup appears after one 30 deg turn):
    >>> import asyncio
    >>> from agentic_humanoids.taskloop.fakes import FakeExecutor, FakeMotionGenerator, FakePerceiver
    >>> cup = TargetObs(phrase="cup", point_rb=(0.5, 0.2, 0.8), confidence=0.8, frame_id="f9", stamp=0.0)
    >>> hyp = LocationHypothesis(where="table to my left", reason="", likelihood=0.7, suggested=ExploreMove(kind="turn", magnitude=30))
    >>> per = FakePerceiver(script={"cup": [None, None, None, cup]}, hypotheses=[hyp])
    >>> gen, ex = FakeMotionGenerator(), FakeExecutor()
    >>> out = asyncio.run(ExploreSession("cup", per, gen, ex).run())
    >>> out.stop, out.moves_used, [s.level for s in out.steps], gen.calls[-1]["spec"].text
    ('found', 1, [0, 1, 2], 'turn in place to the left by 30 degrees')
    >>> ex.calls[0]["moves_robot"], out.text
    (True, "explore 'cup': found after 1 move(s), 0.00 m: 0.80 at (0.50, 0.20, 0.80)")
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import Field

from agentic_humanoids.schemas.base import AHModel
from agentic_humanoids.taskloop.config import TaskloopConfig
from agentic_humanoids.taskloop.interfaces import (GATES, DCMotionSpec, ExploreMove, ExploreStep, GateLog, LocationHypothesis,
                                                   NotFound, TargetObs, Vote, WalkSpec, decide, validate_tool_call)  # fmt: skip
from agentic_humanoids.taskloop.perceive.config import PerceiveConfig

__all__ = ["ExploreSession", "ExploreOutcome", "handle_explore_tool", "walk_of"]

Stop = Literal["found", "escalated", "rejected", "stopped", "refused", "running"]
# Terminal states: once reached, :meth:`ExploreSession.move` generates and streams nothing more. ``rejected`` = the user
# rejected an approval card; ``stopped`` = an approved motion did not complete (monitor breach soft stop, export / stream
# error). ``refused`` (a move broke a cap / was infeasible, nothing spent) is NOT terminal: the next request may run.
TERMINAL: frozenset[str] = frozenset({"found", "escalated", "rejected", "stopped"})


def walk_of(move: ExploreMove) -> WalkSpec | None:
    """The base displacement of a move in the current ``robot_base`` (None for postures).

    Example:
        >>> walk_of(ExploreMove(kind="back", magnitude=0.3)), walk_of(ExploreMove(kind="look_lower", magnitude=0.1))
        (WalkSpec(dx_m=-0.3, dy_m=0.0, dyaw_deg=0.0), None)
    """
    m, k = float(move.magnitude), move.kind
    return {"back": WalkSpec(dx_m=-m), "forward": WalkSpec(dx_m=m), "walk": WalkSpec(dx_m=m), "sidestep": WalkSpec(dy_m=m),
            "turn": WalkSpec(dyaw_deg=m)}.get(k)  # fmt: skip


class ExploreOutcome(AHModel):
    """Result of an explore session (R3: ``text`` is the short line Claude gets).

    Example:
        >>> ExploreOutcome(phrase="cup", stop="escalated", text="x").found is None
        True
    """

    phrase: str
    stop: Stop
    found: TargetObs | None = None
    steps: list[ExploreStep] = Field(default_factory=list)
    moves_used: int = 0
    displacement_m: float = 0.0
    question: str | None = None
    answer: str | None = None
    text: str = ""


def _res(r: Any) -> str:
    if r is None:
        return "no re-locate"
    if r.kind == "not_found":
        return f"not found ({r.reason[:80]})"
    p = r.point_rb
    return f"{r.confidence:.2f} at ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})"


class ExploreSession:
    """One object's explore budget and history (module docstring). ``state`` (optional StateReader) feeds the
    feasibility check; ``asker`` (optional UserAsker) gets the level-4 question; ``log`` the ``explore_found`` verdicts.

    Example: see the module docstring.
    """

    def __init__(self, phrase: str, perceiver: Any, generator: Any, executor: Any, cfg: TaskloopConfig | None = None,
                 pcfg: PerceiveConfig | None = None, state: Any = None, asker: Any = None, monitor: Any = None,
                 log: GateLog | None = None, node_id: str = "explore") -> None:  # fmt: skip
        self.phrase, self.perceiver, self.generator, self.executor = phrase, perceiver, generator, executor
        self.cfg, self.pcfg = cfg or TaskloopConfig(), pcfg or PerceiveConfig()
        self.state, self.asker, self.monitor, self.log, self.node_id = state, asker, monitor, log, node_id
        self.steps: list[ExploreStep] = []
        self.moves_used, self.displacement_m = 0, 0.0
        self.last_frame_id: str | None = None
        self.stop: Stop = "running"
        self.question: str | None = None
        self.answer: str | None = None
        self.found: TargetObs | None = None

    # ------------------------------------------------------------------------------------------- pieces
    def _step(self, level: int, **kw: Any) -> ExploreStep:
        s = ExploreStep(index=len(self.steps), level=level, **kw)  # type: ignore[arg-type]
        self.steps.append(s)
        r = kw.get("result")
        if r is not None and getattr(r, "frame_id", None):
            self.last_frame_id = r.frame_id
        if isinstance(r, TargetObs):
            self.found, self.stop = r, "found"
        return s

    async def _locate_with_retries(self) -> tuple[TargetObs | NotFound, list[str]]:
        """Level 0 on the current view: default locate, lower threshold, then the retry methods."""
        p, e = self.cfg.perception, self.cfg.explore
        tried: list[str] = []
        r: TargetObs | NotFound = await self.perceiver.locate_rb(self.phrase)
        tried.append("detect")
        if isinstance(r, NotFound):
            r = await self.perceiver.locate_rb(self.phrase, min_score=round(p.min_confidence * e.retry_score_scale, 4))
            tried.append(f"detect@{p.min_confidence * e.retry_score_scale:g}")
        for m in e.retry_methods:
            if not isinstance(r, NotFound):
                break
            if m == "claude":  # the VLM fallback runs in taskloop.steps (with its C0 KnowNo check), not in this executor
                continue
            r = await self.perceiver.locate_rb(self.phrase, method=m)
            tried.append(m)
        return r, tried

    def _gate(self, r: TargetObs | NotFound, attempt: int) -> None:
        gd = GATES["explore_found"]
        ok = isinstance(r, TargetObs)
        v = Vote(source=gd.deciding_sensor, sensor_kind=gd.sensor_kind, passed=ok, value=r.confidence if ok else r.best_score)  # type: ignore[union-attr]
        g = decide(gd.gate_id, self.node_id, attempt, v, measured={"moves_used": self.moves_used, "displacement_m": round(self.displacement_m, 3),
                   "result": _res(r)}, threshold={"min_confidence": self.cfg.perception.min_confidence, "max_moves": self.cfg.explore.max_moves,
                   "max_displacement_m": self.cfg.explore.max_displacement_m}, failure_code=None if ok else "NOT_FOUND")  # fmt: skip
        if self.log is not None:
            self.log.write(g, phrase=self.phrase)

    async def retry_frame(self) -> TargetObs | NotFound:
        """Level 0: re-try the current view (lower threshold, colour); no motion, no Claude.

        Example:
            >>> import asyncio
            >>> from agentic_humanoids.taskloop.fakes import FakePerceiver
            >>> p = FakePerceiver(); s = ExploreSession("cup", p, None, None); asyncio.run(s.retry_frame()).kind
            'not_found'
            >>> [(c["method"], c["min_score"]) for c in p.calls]
            [(None, None), (None, 0.09), ('colour', None)]
        """
        r, tried = await self._locate_with_retries()
        self._step(0, result=r, visual_diff=f"tried {', '.join(tried)} on the current view")
        return r

    async def rank(self) -> list[LocationHypothesis]:
        """Level 1: Claude's ranked likely locations (``Perceiver.hypotheses`` with this session's history).

        Example:
            >>> import asyncio
            >>> from agentic_humanoids.taskloop.fakes import FakePerceiver
            >>> asyncio.run(ExploreSession("cup", FakePerceiver(), None, None).rank())
            []
        """
        hs = list(await self.perceiver.hypotheses(self.phrase, list(self.steps)))[: self.cfg.explore.max_hypotheses]
        self._step(1, hypotheses=hs, visual_diff="; ".join(f"{h.where} ({h.likelihood:.2f})" for h in hs)[:300])
        return hs

    def check_move(self, move: ExploreMove) -> list[str]:
        """Bounds of the move itself + the session caps (empty = allowed).

        Example:
            >>> s = ExploreSession("cup", None, None, None); s.moves_used, s.displacement_m = 8, 1.9
            >>> s.check_move(ExploreMove(kind="back", magnitude=0.3))
            ['max_moves 8 reached', 'displacement 1.9 + 0.3 m > max_displacement_m 2']
        """
        e = self.cfg.explore
        out = move.check(self.cfg)
        if self.moves_used >= e.max_moves:
            out.append(f"max_moves {e.max_moves} reached")
        if self.displacement_m + move.displacement_m() > e.max_displacement_m + 1e-9:
            out.append(f"displacement {self.displacement_m:g} + {move.displacement_m():g} m > max_displacement_m {e.max_displacement_m:g}")
        return out

    def spec_for(self, move: ExploreMove, toward: str = "") -> DCMotionSpec:
        """The DreamControl request of a move (text from ``explore.texts``; ``walk`` for base moves).

        Example:
            >>> s = ExploreSession("cup", None, None, None).spec_for(ExploreMove(kind="sidestep", magnitude=-0.2))
            >>> s.text, s.kind, s.walk.dy_m
            ('side-step to the right 20 cm', 'explore', -0.2)
        """
        return DCMotionSpec(text=self.pcfg.explore.text(move.kind, move.magnitude), kind="walk" if move.kind == "walk" else "explore",
                            walk=walk_of(move), explore=move.model_copy(update={"reason": (move.reason or toward)[:200]}))  # fmt: skip

    async def move(self, move: ExploreMove, hypotheses: list[LocationHypothesis] | None = None) -> ExploreStep:
        """Levels 2 / 3: one bounded move (refused before generation when it breaks a cap), then re-locate.

        Example: see the module docstring, and (a refused move generates nothing):
            >>> import asyncio
            >>> from agentic_humanoids.taskloop.fakes import FakeExecutor, FakeMotionGenerator, FakePerceiver
            >>> g = FakeMotionGenerator(); s = ExploreSession("cup", FakePerceiver(), g, FakeExecutor())
            >>> st = asyncio.run(s.move(ExploreMove(kind="turn", magnitude=120))); st.visual_diff, g.calls, s.stop
            ('REFUSED: turn |120| deg outside (0, 90]', [], 'refused')
        """
        hs = list(hypotheses or [])
        level = 3 if move.kind == "walk" else 2
        if self.stop in TERMINAL:  # rejected / stopped / escalated / found: nothing more runs in this session
            return self._step(level, hypotheses=hs, move=move, visual_diff=f"REFUSED: explore session is {self.stop}; no further moves"[:300])
        if self.stop == "refused":  # a refused / infeasible move spent nothing: the next request may run
            self.stop = "running"
        bad = self.check_move(move)
        if bad:
            self.stop = "refused"
            return self._step(level, hypotheses=hs, move=move, visual_diff=("REFUSED: " + "; ".join(bad))[:300])
        toward = hs[0].where if hs else ""
        spec = self.spec_for(move, toward)
        try:
            st = await self.state.read() if self.state is not None else None
        except Exception as ex:  # noqa: BLE001 - a failed / timed-out state read refuses the move, nothing generated
            self.stop = "refused"
            return self._step(level, hypotheses=hs, move=move, visual_diff=f"REFUSED: state unavailable: {type(ex).__name__}: {ex}"[:300])
        feas = await self.generator.feasibility(spec, st)
        if not feas.ok:
            self.stop = "refused"
            return self._step(level, hypotheses=hs, move=move, visual_diff=("INFEASIBLE (R7): " + "; ".join(feas.reasons))[:300])
        motion = await self.generator.generate(spec)
        e = self.cfg.explore
        summary = (f"Explore {self.phrase!r}: {spec.text}" + (f" toward '{toward}'" if toward else "")
                   + f" (move {self.moves_used + 1}/{e.max_moves}, {self.displacement_m + move.displacement_m():.2f}/{e.max_displacement_m:g} m)")  # fmt: skip
        details = {"moves_robot": True, "kind": "explore", "phrase": self.phrase, "move": move.model_dump(), "toward": toward,
                   "hypotheses": [h.model_dump() for h in hs], "moves_used": self.moves_used, "displacement_m": round(self.displacement_m, 3),
                   "motion_id": motion.motion_id, "export_ok": motion.ok}  # fmt: skip
        res = await self.executor.approve_and_stream(motion, summary, details, self.monitor)
        if res.streamed:
            self.moves_used += 1
            self.displacement_m += move.displacement_m()
        if not res.completed:
            self.stop = "rejected" if res.stop == "rejected" else "stopped"
            return self._step(level, hypotheses=hs, move=move,
                              visual_diff=f"motion not completed: {res.stop}{': ' + res.note if res.note else ''}"[:300])  # fmt: skip
        before = self.last_frame_id
        r, tried = await self._locate_with_retries()
        diff = await self.perceiver.visual_diff(before, r.frame_id) if r.frame_id else ""
        self._gate(r, self.moves_used)
        return self._step(level, hypotheses=hs, move=move, result=r, visual_diff=diff[:300])

    async def escalate(self, reason: str) -> ExploreStep:
        """Level 4: ask the user (if an asker is set) where the object is; the answer is kept in ``answer``.

        Example:
            >>> import asyncio
            >>> from agentic_humanoids.taskloop.fakes import FakeUserAsker
            >>> s = ExploreSession("cup", None, None, None, asker=FakeUserAsker(["on the shelf"]))
            >>> st = asyncio.run(s.escalate("no hypothesis")); s.stop, s.answer, st.level
            ('escalated', 'on the shelf', 4)
        """
        self.stop = "escalated"
        self.question = (f"I could not find {self.phrase!r} ({reason}) after {self.moves_used} move(s), {self.displacement_m:.2f} m. "
                         "Where is it, or should I stop?")  # fmt: skip
        if self.asker is not None:
            self.answer = await self.asker.ask(self.question, None, {"phrase": self.phrase, "history": [s.visual_diff for s in self.steps][-6:]})
        return self._step(4, visual_diff=f"escalated: {reason}" + (f"; user: {self.answer}" if self.answer else ""))

    def outcome(self) -> ExploreOutcome:
        """The session as an :class:`ExploreOutcome` (R3 short text).

        Example:
            >>> ExploreSession("cup", None, None, None).outcome().text
            "explore 'cup': running after 0 move(s), 0.00 m"
        """
        t = f"explore {self.phrase!r}: {self.stop} after {self.moves_used} move(s), {self.displacement_m:.2f} m"
        if self.found is not None:
            t += f": {_res(self.found)}"
        elif self.steps and self.steps[-1].visual_diff:
            t += f": {self.steps[-1].visual_diff}"
        return ExploreOutcome(phrase=self.phrase, stop=self.stop, found=self.found, steps=list(self.steps), moves_used=self.moves_used,
                              displacement_m=round(self.displacement_m, 3), question=self.question, answer=self.answer,
                              text=t[: self.cfg.context.step_text_max_chars])  # fmt: skip

    def _pick(self, hs: list[LocationHypothesis]) -> ExploreMove | None:
        for h in hs:
            if h.suggested is not None and not self.check_move(h.suggested):
                return h.suggested.model_copy(update={"reason": h.suggested.reason or h.where})
        return None

    async def run(self, chooser: Callable[[list[LocationHypothesis], list[ExploreStep]], ExploreMove | None] | None = None,
                  skip_retry: bool = False) -> ExploreOutcome:  # fmt: skip
        """Code-driven explore: level 0, then rank -> move -> re-locate until found, a cap, a refusal / rejection or
        no usable hypothesis (-> level 4). ``chooser`` picks the move (default: the most likely hypothesis whose
        suggested move is within the caps).

        Example: see the module docstring.
        """
        if not skip_retry and isinstance(await self.retry_frame(), TargetObs):
            return self.outcome()
        while self.stop == "running":
            hs = await self.rank()
            if not hs:
                await self.escalate("no location hypothesis")
                break
            mv = chooser(hs, list(self.steps)) if chooser is not None else self._pick(hs)
            if mv is None:
                await self.escalate("no suggested move within the caps")
                break
            await self.move(mv, hs)
            if self.stop in ("refused", "stopped"):
                await self.escalate(self.steps[-1].visual_diff)
            elif self.stop == "running" and self.moves_used >= self.cfg.explore.max_moves:
                await self.escalate(f"max_moves {self.cfg.explore.max_moves} spent")
        return self.outcome()


async def handle_explore_tool(session: ExploreSession, args: dict[str, Any]) -> ExploreOutcome:
    """Claude's ``explore`` tool call (catalogue arguments: object, hypotheses, move, reason): validated against the
    catalogue, then ONE :meth:`ExploreSession.move` with Claude's hypotheses. Invalid calls run nothing.

    Example:
        >>> import asyncio
        >>> from agentic_humanoids.taskloop.fakes import FakeExecutor, FakeMotionGenerator, FakePerceiver
        >>> s = ExploreSession("cup", FakePerceiver(), FakeMotionGenerator(), FakeExecutor())
        >>> a = {"object": "cup", "hypotheses": [{"where": "floor", "reason": "fell", "likelihood": 0.5}],
        ...      "move": {"kind": "look_lower", "magnitude": 0.15}}
        >>> o = asyncio.run(handle_explore_tool(s, a)); o.moves_used, o.steps[-1].level, o.stop
        (1, 2, 'running')
        >>> asyncio.run(handle_explore_tool(s, {"object": "cup"})).steps[-1].visual_diff[:22]
        'invalid call: explore:'
        >>> s.moves_used, s.stop                                   # an invalid call spends nothing
        (1, 'running')
    """
    issues = validate_tool_call("explore", args)
    if not issues and args["object"] != session.phrase:
        issues = [f"object {args['object']!r} is not this session's {session.phrase!r}"]
    if issues:
        prev = session.stop
        session.stop = "refused"
        session._step(2, visual_diff=("invalid call: " + "; ".join(issues))[:300])
        o = session.outcome()
        session.stop = prev  # an invalid call spends nothing and never clears a rejected / stopped session
        return o
    hs = [LocationHypothesis(where=h["where"], reason=h["reason"], likelihood=h["likelihood"],
                             suggested=None if h.get("suggested") is None else ExploreMove(**h["suggested"])) for h in args["hypotheses"]]  # fmt: skip
    mv = ExploreMove(kind=args["move"]["kind"], magnitude=float(args["move"].get("magnitude", 0.0)), reason=str(args.get("reason", ""))[:200])
    await session.move(mv, sorted(hs, key=lambda h: -h.likelihood))
    return session.outcome()
