"""Markdown rendering: generic tables, aggregate summaries, gate verdicts, regression comparisons.

All functions are pure string builders (deterministic: no timestamps, no randomness).

Example:
    >>> print(md_table(["a", "b"], [[1, 2.5], ["x", None]]))
    | a | b |
    |---|---|
    | 1 | 2.5 |
    | x |  |
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .gates import GateResult, tier_verdicts

__all__ = ["fmt", "md_table", "gate_table_md", "summary_md", "regression_md"]


def fmt(v, nd: int = 3) -> str:
    """Compact cell formatting: None -> '', NaN -> 'nan', floats to ``nd`` significant-decimal places, bools yes/no.

    Example:
        >>> fmt(21.5966, 1), fmt(None), fmt(True), fmt(float("nan")), fmt((0.5, 0.9), 2)
        ('21.6', '', 'yes', 'nan', '[0.5, 0.9]')
    """
    if v is None:
        return ""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if abs(v) >= 1e6:
            return f"{v:.3g}"
        return f"{v:.{nd}f}".rstrip("0").rstrip(".") if "." in f"{v:.{nd}f}" else f"{v:.{nd}f}"
    if isinstance(v, (tuple, list)):
        return "[" + ", ".join(fmt(x, nd) for x in v) + "]"
    return str(v)


def md_table(headers: Sequence[str], rows: Sequence[Sequence], nd: int = 3) -> str:
    """GitHub markdown table (cells formatted with :func:`fmt`).

    Example:
        >>> md_table(["k"], [[1.23456]], nd=2).splitlines()[-1]
        '| 1.23 |'
    """
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(fmt(c, nd) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def gate_table_md(results: Sequence[GateResult], title: str = "") -> str:
    """Per-tier tables of gate results with value, threshold, goal, n and status, then the tier verdicts.

    Example:
        >>> r = GateResult("t2.falls", "T2", "fell_int", "value", "<=", 0, 0, 0.0, 14, 14, True, True, "pass")
        >>> "t2.falls" in gate_table_md([r]) and "verdict" in gate_table_md([r])
        True
    """
    out = [f"### {title}" if title else ""]
    for tier in ("T1", "T2", "T3"):
        rs = [r for r in results if r.tier == tier]
        if not rs:
            continue
        rows = []
        for r in rs:
            thr = f"{r.op} {fmt(r.gate)}" + ("*" if r.provisional else "")
            goal = "" if r.goal is None else f"{r.op} {fmt(r.goal)}"
            status = r.status.upper() if r.status != "pass" else "pass"
            rows.append(
                [
                    r.id,
                    r.stat,
                    fmt(r.value, 2),
                    thr,
                    goal,
                    f"{r.n}/{r.n_selected}",
                    status,
                    r.reason or (", ".join(r.failing) if r.failing else ""),
                ]
            )
        out += [
            f"**{tier}**",
            "",
            md_table(
                [
                    "gate",
                    "stat",
                    "value",
                    "gate threshold",
                    "goal",
                    "n",
                    "status",
                    "note / failing runs",
                ],
                rows,
            ),
            "",
        ]
    v = tier_verdicts(results)
    out.append(
        "Tier verdicts (provisional gates marked * never decide): "
        + "; ".join(
            f"{t}: **{d['verdict']}** ({d['pass']} pass, {d['fail']} fail, {d['not_evaluated']} not evaluated, {d['insufficient_n']} insufficient n)"
            for t, d in sorted(v.items())
        )
    )
    return "\n".join(out)


def summary_md(
    summ: Sequence[dict],
    groupby: Sequence[str],
    metrics: Sequence[str],
    pairs: Sequence[dict] = (),
    n_rows: int | None = None,
) -> str:
    """Markdown for ``summary.md``: success rates with Wilson CIs, metric medians with bootstrap CIs, paired comparisons.

    Example:
        >>> s = [{"arm": "A", "n": 10, "n_scored": 10, "n_incomplete": 0, "successes": 8, "success_rate": 0.8, "success_lo": 0.49, "success_hi": 0.94, "claim_ok": False}]
        >>> "Wilson" in summary_md(s, ["arm"], [])
        True
    """
    out = [f"# Summary ({n_rows} runs)" if n_rows is not None else "# Summary", ""]
    hdr = list(groupby) + [
        "n",
        "incomplete",
        "successes/scored",
        "success rate",
        "Wilson 95% CI",
        "n>=50?",
    ]
    rows = [
        [s.get(g) for g in groupby]
        + [
            s["n"],
            s["n_incomplete"],
            f"{s['successes']}/{s['n_scored']}",
            s["success_rate"],
            f"[{fmt(s['success_lo'])}, {fmt(s['success_hi'])}]",
            s["claim_ok"],
        ]
        for s in summ
    ]
    out += ["## Success (Wilson 95% interval)", "", md_table(hdr, rows), ""]
    if metrics:
        hdr = list(groupby) + [
            "metric",
            "n",
            "median",
            "median 95% CI",
            "mean",
            "mean 95% CI",
            "p90",
            "max",
        ]
        rows = []
        for s in summ:
            for m in metrics:
                rows.append(
                    [s.get(g) for g in groupby]
                    + [
                        m,
                        s.get(f"{m}_n"),
                        s.get(f"{m}_median"),
                        (s.get(f"{m}_median_lo"), s.get(f"{m}_median_hi")),
                        s.get(f"{m}_mean"),
                        (s.get(f"{m}_mean_lo"), s.get(f"{m}_mean_hi")),
                        s.get(f"{m}_p90"),
                        s.get(f"{m}_max"),
                    ]
                )
        out += [
            "## Metrics (bootstrap 95% CIs, 10k resamples, fixed seed)",
            "",
            md_table(hdr, rows, 2),
            "",
        ]
    if pairs:
        rows = [
            [
                p["metric"],
                p["arm_a"],
                p["arm_b"],
                p["n_pairs"],
                p["unpaired_a"],
                p["unpaired_b"],
                p.get("mean_diff", p.get("diff")),
                p.get("mean_ci", p.get("ci")),
                p.get("median_diff"),
                p.get("wilcoxon_p"),
                p.get("low_n"),
            ]
            for p in pairs
        ]
        out += [
            "## Paired comparisons (b - a)",
            "",
            md_table(
                [
                    "metric",
                    "a",
                    "b",
                    "pairs",
                    "unpaired a",
                    "unpaired b",
                    "mean diff",
                    "95% CI",
                    "median diff",
                    "Wilcoxon p",
                    "low n",
                ],
                rows,
                3,
            ),
            "",
        ]
    return "\n".join(out) + "\n"


def regression_md(rows: Sequence[dict], title: str = "") -> str:
    """Table of reproduced vs reference numbers; each row has ``name, reference, ours, unit, tolerance`` (``delta`` and ``within`` derived).

    Example:
        >>> print(regression_md([{"name": "mpjpe_l", "reference": 21.6, "ours": 21.597, "unit": "mm", "tolerance": 0.1}]).splitlines()[-1])
        | mpjpe_l | 21.6 | 21.597 | -0.003 | 0.1 | yes | mm |
    """
    body = []
    for r in rows:
        d = r["ours"] - r["reference"]
        body.append(
            [
                r["name"],
                r["reference"],
                r["ours"],
                round(d, 6),
                r["tolerance"],
                abs(d) <= r["tolerance"],
                r.get("unit", ""),
            ]
        )
    head = [f"### {title}", ""] if title else []
    return "\n".join(
        head
        + [
            md_table(
                ["quantity", "reference", "ours", "delta", "tolerance", "within", "unit"], body, 3
            )
        ]
    )
