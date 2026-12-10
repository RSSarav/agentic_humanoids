"""Run-order design and paired cost summary for the M0c camera timing probe (pure Python, any env).

Timing conditions run one after another share a host with other jobs, so a condition that always runs last (when the
host is quieter) looks faster than it is. :func:`condition_schedule` runs every condition once per *round*, in a fresh
random order each round (randomized complete blocks), and :func:`paired_costs` compares each condition with the
baseline of the **same round**, so slow drifts in host load cancel.

Example:
    >>> condition_schedule(["ref", "n5g"], repeats=2, seed=0)
    [(0, 'ref'), (0, 'n5g'), (1, 'ref'), (1, 'n5g')]
    >>> rows = [{"cond": "ref", "round": 0, "steps_per_s": 12.0}, {"cond": "n5g", "round": 0, "steps_per_s": 11.0}]
    >>> paired_costs(rows, "ref")["n5g"]["cost_pct_median"]
    8.33
"""

from __future__ import annotations

import random
from collections import defaultdict
from statistics import median
from typing import Sequence

__all__ = ["condition_schedule", "paired_costs"]


def condition_schedule(names: Sequence[str], repeats: int, seed: int = 0,
                       order: str = "shuffled_rounds") -> list[tuple[int, str]]:
    """``(round, name)`` run order: ``repeats`` rounds, each containing every condition once.

    ``order="shuffled_rounds"`` shuffles each round independently (seeded); ``"given"`` keeps the given order in every
    round (round-robin interleaving).

    Example:
        >>> condition_schedule(["a", "b", "c"], repeats=2, order="given")
        [(0, 'a'), (0, 'b'), (0, 'c'), (1, 'a'), (1, 'b'), (1, 'c')]
        >>> sorted(n for _, n in condition_schedule(["a", "b"], 3, seed=1))
        ['a', 'a', 'a', 'b', 'b', 'b']
    """
    if order not in ("shuffled_rounds", "given"):
        raise ValueError(f"unknown order {order!r} (shuffled_rounds | given)")
    rng = random.Random(seed)
    out: list[tuple[int, str]] = []
    for r in range(int(repeats)):
        names_r = list(names)
        if order == "shuffled_rounds":
            rng.shuffle(names_r)
        out.extend((r, n) for n in names_r)
    return out


def paired_costs(rows: Sequence[dict], baseline: str) -> dict[str, dict]:
    """Per condition: steps/s over rounds and its cost relative to ``baseline`` in the same round.

    ``cost_pct = 100 * (1 - steps_per_s / baseline_steps_per_s)`` (positive = slower than the baseline). Rows need
    ``cond``, ``round`` and ``steps_per_s``; rounds without a baseline row are skipped for the cost.

    Example:
        >>> rows = [{"cond": c, "round": r, "steps_per_s": v}
        ...         for r, c, v in [(0, "ref", 10.0), (0, "x", 9.0), (1, "ref", 12.0), (1, "x", 9.0)]]
        >>> s = paired_costs(rows, "ref")
        >>> s["x"]["steps_per_s"], s["x"]["cost_pct"], s["x"]["cost_pct_median"]
        ([9.0, 9.0], [10.0, 25.0], 17.5)
        >>> s["ref"]["cost_pct_median"]
        0.0
    """
    base = {r["round"]: float(r["steps_per_s"]) for r in rows if r["cond"] == baseline}
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["cond"]].append(r)
    out: dict[str, dict] = {}
    for name, rs in by.items():
        rs = sorted(rs, key=lambda r: r["round"])
        sps = [float(r["steps_per_s"]) for r in rs]
        cost = [round(100.0 * (1.0 - float(r["steps_per_s"]) / base[r["round"]]), 2) for r in rs if r["round"] in base]
        out[name] = {"steps_per_s": sps, "steps_per_s_median": round(median(sps), 2),
                     "steps_per_s_min": min(sps), "steps_per_s_max": max(sps), "cost_pct": cost,
                     "cost_pct_median": round(median(cost), 2) if cost else None,
                     "cost_pct_min": min(cost) if cost else None, "cost_pct_max": max(cost) if cost else None}
    return out
