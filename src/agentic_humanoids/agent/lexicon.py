"""Instruction tokenising, class/colour/spatial matching and the conservative ambiguity heuristic (issue 076).

Spatial words are from the ROBOT's viewpoint: ``left`` = larger y in ``robot_base`` (x forward, y left, z up).

Example:
    >>> from agentic_humanoids.agent.config import load_agent_config
    >>> from agentic_humanoids.schemas import SceneGraph
    >>> cfg = load_agent_config()
    >>> g = SceneGraph.model_validate({"stamp_s": 0, "objects": [
    ...   {"object_id": "b1", "class": "button", "centroid": [1.6, 0.35, 1.2], "extents": [.04, .04, .02], "distance_m": 1.7, "bearing_deg": 12},
    ...   {"object_id": "b2", "class": "button", "centroid": [1.6, -0.35, 1.2], "extents": [.04, .04, .02], "distance_m": 1.7, "bearing_deg": -12}]})
    >>> candidates_for("press the left button", g.objects[0], g.objects, cfg)[0]
    ['b1']
    >>> candidates_for("press the button", g.objects[0], g.objects, cfg)[0]
    ['b1', 'b2']
"""

from __future__ import annotations

import re

from agentic_humanoids.agent.config import AgentConfig
from agentic_humanoids.schemas import SceneObject

__all__ = [
    "tokenize",
    "split_clauses",
    "spatial_tokens",
    "color_tokens",
    "resolve_spatial",
    "candidates_for",
    "class_of_word",
    "mentions_plural",
]


def tokenize(text: str, cfg: AgentConfig | None = None) -> list[str]:
    """Lower-case word tokens with configured ignore-phrases removed (e.g. ``right in front``).

    Example:
        >>> tokenize("Press the button right in front of you!")
        ['press', 'the', 'button', 'right', 'in', 'front', 'of', 'you']
        >>> from agentic_humanoids.agent.config import load_agent_config
        >>> tokenize("Press the button right in front of you!", load_agent_config())
        ['press', 'the', 'button', 'of', 'you']
    """
    t = text.lower()
    for ph in cfg.ignore_phrases if cfg else []:
        t = t.replace(ph, " ")
    return re.findall(r"[a-z]+", t)


def split_clauses(text: str, cfg: AgentConfig) -> list[str]:
    """Split a multi-action instruction on the configured separators.

    Example:
        >>> from agentic_humanoids.agent.config import load_agent_config
        >>> split_clauses("Kick the ball, then sit on the chair", load_agent_config())
        ['Kick the ball', 'sit on the chair']
    """
    parts = [text]
    for sep in cfg.clause_separators:
        nxt: list[str] = []
        for p in parts:
            nxt.extend(re.split(re.escape(sep), p, flags=re.IGNORECASE))
        parts = nxt
    return [p.strip(" .!?,") for p in parts if p.strip(" .!?,")]


def spatial_tokens(tokens: list[str], cfg: AgentConfig) -> list[str]:
    """Canonical spatial keys (``left right nearest farthest top bottom middle``) present in ``tokens``.

    Example:
        >>> from agentic_humanoids.agent.config import load_agent_config
        >>> spatial_tokens(["press", "the", "leftmost", "button"], load_agent_config())
        ['left']
    """
    out = []
    for key, words in cfg.spatial_words.items():
        if any(w in tokens for w in words) and key not in out:
            out.append(key)
    return out


def color_tokens(tokens: list[str], cfg: AgentConfig) -> list[str]:
    """Colour words present in ``tokens`` (``grey`` normalised to ``gray``).

    Example:
        >>> from agentic_humanoids.agent.config import load_agent_config
        >>> color_tokens(["the", "red", "mug"], load_agent_config())
        ['red']
    """
    return [("gray" if t == "grey" else t) for t in tokens if t in cfg.colors]


def class_of_word(word: str, cfg: AgentConfig) -> str | None:
    """Canonical class for a word via the configured synonyms.

    Example:
        >>> from agentic_humanoids.agent.config import load_agent_config
        >>> class_of_word("cup", load_agent_config())
        'mug'
    """
    for cls, words in cfg.class_synonyms.items():
        if word in words:
            return cls
    return None


def mentions_plural(clause: str, class_name: str, cfg: AgentConfig) -> bool:
    """True if ``clause`` names ``class_name`` in the plural: the class or one of its ``class_synonyms`` words plus a
    ``plural_suffixes`` ending ("the cubes", "the bins"). The validator reads that as a collective reference.

    Example:
        >>> from agentic_humanoids.agent.config import load_agent_config
        >>> cfg = load_agent_config()
        >>> mentions_plural("Sort the cubes into the buckets by colour.", "cube", cfg)
        True
        >>> mentions_plural("Put the blocks in the bins", "bucket", cfg), mentions_plural("Press the button", "button", cfg)
        (True, False)
    """
    toks = set(tokenize(clause, cfg))
    words = {class_name, *cfg.class_synonyms.get(class_name, [])}
    return any(w + suf in toks for w in words for suf in cfg.plural_suffixes)


def _gap_unique(vals: list[tuple[float, SceneObject]], tol: float) -> SceneObject | None:
    """Best element (first of ``vals``, sorted best-first) if it beats the runner-up by more than ``tol``."""
    if len(vals) == 1:
        return vals[0][1]
    return vals[0][1] if abs(vals[0][0] - vals[1][0]) > tol else None


def resolve_spatial(
    keys: list[str], objs: list[SceneObject], tol: float
) -> tuple[list[SceneObject], bool]:
    """Narrow ``objs`` by spatial keys in order; returns ``(remaining, separated)``.

    A key separates only if the extreme candidate beats the runner-up by more than ``tol`` metres.

    Example:
        >>> from agentic_humanoids.schemas import SceneObject
        >>> mk = lambda i, y: SceneObject(object_id=i, class_name="mug", centroid=[1, y, .8], extents=[.1, .1, .1], distance_m=1.0, bearing_deg=0)
        >>> a, b = mk("a", 0.3), mk("b", -0.3)
        >>> [o.object_id for o in resolve_spatial(["left"], [a, b], 0.05)[0]]
        ['a']
        >>> resolve_spatial(["left"], [mk("a", 0.01), mk("b", 0.0)], 0.05)[1]
        False
    """
    cur = list(objs)
    changed = False
    for k in keys:
        if len(cur) < 2:
            break
        if k == "left":
            vals = sorted(((o.centroid[1], o) for o in cur), key=lambda t: -t[0])
        elif k == "right":
            vals = sorted(((o.centroid[1], o) for o in cur), key=lambda t: t[0])
        elif k == "nearest":
            vals = sorted(((o.distance_m, o) for o in cur), key=lambda t: t[0])
        elif k == "farthest":
            vals = sorted(((o.distance_m, o) for o in cur), key=lambda t: -t[0])
        elif k == "top":
            vals = sorted(((o.centroid[2], o) for o in cur), key=lambda t: -t[0])
        elif k == "bottom":
            vals = sorted(((o.centroid[2], o) for o in cur), key=lambda t: t[0])
        elif k == "middle":
            if len(cur) % 2 == 0:
                continue
            ys = sorted(cur, key=lambda o: o.centroid[1])
            mid = ys[len(ys) // 2]
            nb = [abs(mid.centroid[1] - o.centroid[1]) for o in ys if o is not mid]
            if min(nb) > tol:
                cur, changed = [mid], True
            continue
        else:
            continue
        best = _gap_unique(vals, tol)
        if best is not None:
            cur, changed = [best], True
    return cur, changed and len(cur) == 1


def candidates_for(
    clause: str, chosen: SceneObject, scene_objects: list[SceneObject], cfg: AgentConfig
) -> tuple[list[str], bool]:
    """Scene objects the instruction (clause) could be referring to, given the class of ``chosen``.

    Steps: same class as ``chosen`` -> colour filter (only if a mentioned colour occurs among them) -> spatial
    narrowing. Returns ``(candidate_ids, spatial_separated)``; more than one id means *ambiguous*.

    Example:
        >>> from agentic_humanoids.agent.config import load_agent_config
        >>> from agentic_humanoids.schemas import SceneObject
        >>> mk = lambda i, y, c: SceneObject(object_id=i, class_name="mug", color_name=c, centroid=[1, y, .8], extents=[.1, .1, .1], distance_m=1.0, bearing_deg=0)
        >>> objs = [mk("m1", .2, "red"), mk("m2", -.2, "red"), mk("m3", 0, "green")]
        >>> candidates_for("pick up the red mug", objs[0], objs, load_agent_config())[0]
        ['m1', 'm2']
        >>> candidates_for("pick up the red mug on the right", objs[0], objs, load_agent_config())[0]
        ['m2']
    """
    toks = tokenize(clause, cfg)
    cur = [o for o in scene_objects if o.class_name == chosen.class_name]
    cols = set(color_tokens(toks, cfg))
    if cols & {o.color_name for o in cur if o.color_name}:
        cur = [o for o in cur if o.color_name in cols]
    keys = spatial_tokens(toks, cfg)
    sep = False
    if keys and len(cur) > 1:
        cur, sep = resolve_spatial(keys, cur, cfg.spatial_tolerance_m)
    return [o.object_id for o in cur], sep
