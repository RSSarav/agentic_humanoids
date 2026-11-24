"""Closed predicate vocabulary and the symbolic robot state (issue 076; registry-owned requires/effects).

A predicate string is ``name``, ``name(arg, ...)`` or (effects only) ``!name(...)``. Args: ``$obj`` (the step's
object_id), ``$held`` (the object currently held, implicit), ``*`` (any) or a literal id.

Example:
    >>> p = parse_predicate("in($held,$obj)")
    >>> (p.name, p.args, p.negated)
    ('in', ('$held', '$obj'), False)
    >>> s = SymbolicState()
    >>> s = apply_effects(s, ["holding($obj)"], obj="ball_1")
    >>> (s.holding, holds(s, parse_predicate("hand_free")))
    ('ball_1', False)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "Predicate",
    "SymbolicState",
    "parse_predicate",
    "holds",
    "apply_effects",
    "SCENE_PREDICATES",
    "DEFAULT_ARITY",
]

#: Predicates evaluated against the scene graph / reachability callback, not the running symbolic state.
SCENE_PREDICATES = frozenset({"visible", "reachable"})
#: Arity of the closed vocabulary (the yaml ``predicates:`` block must agree).
DEFAULT_ARITY = {
    "standing": 0, "seated": 0, "hand_free": 0, "holding": 1, "visible": 1,
    "reachable": 1, "pressed": 1, "kicked": 1, "reached": 1, "in": 2,
}  # fmt: skip

_PRED_RE = re.compile(r"^(!?)([a-z_]+)(?:\(([^()]*)\))?$")


@dataclass(frozen=True)
class Predicate:
    """One parsed predicate.

    Example:
        >>> Predicate("visible", ("$obj",)).text()
        'visible($obj)'
    """

    name: str
    args: tuple[str, ...] = ()
    negated: bool = False

    def text(self) -> str:
        """Canonical string form.

        Example:
            >>> Predicate("seated", (), True).text()
            '!seated'
        """
        base = self.name + (f"({','.join(self.args)})" if self.args else "")
        return ("!" if self.negated else "") + base

    def resolve(self, obj: str | None, held: str | None) -> Predicate:
        """Substitute ``$obj`` / ``$held``.

        Example:
            >>> Predicate("in", ("$held", "$obj")).resolve("basket_1", "ball_1").args
            ('ball_1', 'basket_1')
        """
        sub = {"$obj": obj, "$held": held}
        return Predicate(
            self.name, tuple((sub[a] if a in sub else a) or "?" for a in self.args), self.negated
        )


def parse_predicate(text: str, arity: dict[str, int] | None = None) -> Predicate:
    """Parse and validate a predicate string against the closed vocabulary.

    Raises:
        ValueError: unknown predicate name or wrong arity.

    Example:
        >>> parse_predicate("!holding($held)").negated
        True
        >>> parse_predicate("flies($obj)")
        Traceback (most recent call last):
        ...
        ValueError: unknown predicate 'flies' in 'flies($obj)'
    """
    arity = arity or DEFAULT_ARITY
    m = _PRED_RE.match(text.replace(" ", ""))
    if not m:
        raise ValueError(f"cannot parse predicate {text!r}")
    neg, name, raw = m.groups()
    if name not in arity:
        raise ValueError(f"unknown predicate {name!r} in {text!r}")
    args = tuple(a for a in (raw or "").split(",") if a)
    if len(args) != arity[name]:
        raise ValueError(
            f"predicate {name!r} takes {arity[name]} args, got {len(args)} in {text!r}"
        )
    return Predicate(name, args, bool(neg))


@dataclass
class SymbolicState:
    """Running symbolic state: posture, held object and a set of ground facts (strings).

    Example:
        >>> SymbolicState(posture="seated").as_dict()
        {'posture': 'seated', 'holding': None, 'facts': []}
    """

    posture: str = "standing"
    holding: str | None = None
    facts: set[str] = field(default_factory=set)

    def copy(self) -> SymbolicState:
        """Independent copy.

        Example:
            >>> a = SymbolicState(); b = a.copy(); b.facts.add("x"); a.facts
            set()
        """
        return SymbolicState(self.posture, self.holding, set(self.facts))

    def as_dict(self) -> dict:
        """JSON-able snapshot (facts sorted).

        Example:
            >>> SymbolicState(holding="ball_1", facts={"b", "a"}).as_dict()["facts"]
            ['a', 'b']
        """
        return {"posture": self.posture, "holding": self.holding, "facts": sorted(self.facts)}


def holds(state: SymbolicState, pred: Predicate, *, obj: str | None = None) -> bool:
    """Evaluate a *state* predicate (scene predicates are checked elsewhere and return True here).

    Example:
        >>> st = SymbolicState(holding="ball_1")
        >>> holds(st, parse_predicate("holding(*)")), holds(st, parse_predicate("hand_free"))
        (True, False)
    """
    p = pred.resolve(obj, state.holding)
    if p.name in SCENE_PREDICATES:
        return True
    if p.name == "standing":
        val = state.posture == "standing"
    elif p.name == "seated":
        val = state.posture == "seated"
    elif p.name == "hand_free":
        val = state.holding is None
    elif p.name == "holding":
        a = p.args[0]
        val = state.holding is not None if a == "*" else state.holding == a
    else:
        val = p.text() in state.facts
    return (not val) if p.negated else val


def apply_effects(
    state: SymbolicState, effects: list[str], *, obj: str | None = None
) -> SymbolicState:
    """Apply effect predicates to a copy of ``state`` (``$held`` resolved against the *pre* state).

    Example:
        >>> s0 = SymbolicState(holding="ball_1")
        >>> s1 = apply_effects(s0, ["in($held,$obj)", "!holding($held)"], obj="basket_1")
        >>> (s1.holding, sorted(s1.facts))
        (None, ['in(ball_1,basket_1)'])
    """
    out = state.copy()
    for text in effects:
        p = parse_predicate(text).resolve(obj, state.holding)
        if p.name == "seated" and not p.negated:
            out.posture = "seated"
        elif p.name == "standing" and not p.negated:
            out.posture = "standing"
        elif p.name in ("seated", "standing"):
            pass  # '!standing' / '!seated' are implied by the posture switch
        elif p.name == "hand_free" and not p.negated:
            out.holding = None
        elif p.name == "holding":
            if p.negated:
                out.holding = None
            else:
                out.holding = p.args[0]
        elif p.negated:
            out.facts.discard(Predicate(p.name, p.args).text())
        else:
            out.facts.add(p.text())
    return out
