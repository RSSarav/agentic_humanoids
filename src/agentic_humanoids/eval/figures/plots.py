"""The six report figures + results tables (issue 099). Each reads ONLY the analysis tables of one sweep
(``<exp_dir>/_analysis/{runs.csv, dr_<dr>/summary.csv, out_of_workspace.csv}``) -- no simulation, no Isaac import --
except :func:`fig_tracking_example`, which reads one run's telemetry (API-2 runs: ``<run>/orchestrator/telemetry.npz``;
tracking-only runs: ``<run>/telemetry/telemetry.npz``) when present, and the cell heatmap, which reads the grid of the
sweep's profile (``_plan.json``).

Every figure states n and the CI type in its footer; unreachable cells are hatched "out of workspace" (never 0 %);
figures without the data they need are skipped with a reason instead of drawn empty. Every output of one DR condition
ends in ``_dr<dr>`` (figures, ``results_table_dr<dr>.{md,tex}``, ``tracking_example_dr<dr>``), so ``--dr all`` keeps both
conditions; the heatmap is drawn once per level of the factors the analysis groups by (E4: ``_axiso_sig0`` ...).

Example:
    >>> import tempfile
    >>> from agentic_humanoids.eval.sweep import run_sweep
    >>> from agentic_humanoids.eval.analysis import analyze
    >>> from agentic_humanoids.eval.config import StatsCfg
    >>> d = Path(tempfile.mkdtemp()); _ = run_sweep("E4", "tiny", backend="stub", launcher="inline", exp_dir=d, quiet=True)
    >>> _ = analyze(d, cfg=StatsCfg(bootstrap_resamples=100))
    >>> res = make_all(d / "_analysis", d / "_figures"); sorted(k for k, v in res.items() if isinstance(v, list))
    ['drift_decomposition', 'ee_error_cdf', 'failure_modes', 'latency_stacked', 'results_table', 'success_heatmap', 'success_vs_noise']
    >>> [p.name for p in res["success_heatmap"] if p.suffix == ".png"]
    ['success_heatmap_dron_axdepth_sig2.png', 'success_heatmap_dron_axiso_sig0.png', 'success_heatmap_dron_axiso_sig2.png']
    >>> [p.name for p in res["results_table"]]
    ['results_table_dron.md', 'results_table_dron.tex']
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .style import (
    COMPONENT,
    GRID,
    LINE_SPACING,
    SEQ_BLUE,
    SURFACE,
    TEXT,
    TEXT2,
    TITLE_PT,
    apply_style,
    arm_color,
    arm_marker,
    footer,
    savefig,
    wrap_title,
)

__all__ = ["read_csv", "fig_success_heatmap", "fig_ee_error_cdf", "fig_drift_decomposition", "fig_latency_stacked",
           "fig_success_vs_noise", "fig_tracking_example", "fig_failure_modes", "write_results_table", "make_all"]  # fmt: skip

#: API-2's own error split (139 step 5): plan (generation + IK) / SONIC joint tracking / pelvis drift at contact
API2_SPLIT = ("predicted_error_mm", "tracking_err_mm", "drift_mm")

EE = "ee_err_world_at_contact_mm"


def _parse(v: str) -> Any:
    if v == "":
        return None
    if v in ("True", "False"):
        return v == "True"
    try:
        f = float(v)
    except ValueError:
        return v
    return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() and v not in ("nan",) else f


def read_csv(path: str | Path) -> list[dict]:
    """CSV written by the aggregator -> list of dicts with numbers / bools parsed; ``[]`` when missing.

    Example:
        >>> read_csv("/nonexistent.csv")
        []
    """
    p = Path(path)
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return [{k: _parse(v) for k, v in r.items()} for r in csv.DictReader(f)]


def _ok(rows: Sequence[dict], dr: str) -> list[dict]:
    return [r for r in rows if r.get("run_status") == "ok" and r.get("dr") == dr]


def _arms(rows: Sequence[dict]) -> list[str]:
    return sorted({str(r["arm"]) for r in rows if r.get("arm") is not None})


def _foot(fig, n: int, ci: str, synthetic: bool, dr: str) -> float:
    return footer(fig, f"simulation; DR {dr}; n = {n} runs; 95% CI: {ci}" + ("; SYNTHETIC (stub backend), not results" if synthetic else ""))


def _synth(rows: Sequence[dict]) -> bool:
    return any(r.get("synthetic") is True for r in rows)


def _group_factors(adir: Path, dr: str) -> list[str]:
    """Factors the analysis grouped this DR condition by: the run-factor columns of ``dr_<dr>/summary.csv`` that hold a
    value (E4: ``noise_axis``, ``sigma_cm``; E2 pools ``candidate_index``, so none), in run-id token order. Only factors
    registered in :data:`..expand.FACTOR_ABBREV` are recognised (the other summary columns are statistics), so a new
    group factor must be registered there, or the heatmap pools its levels; a unit test checks the
    ``analysis.group_factors`` of every experiment in the protocol.

    Example:
        >>> _group_factors(Path("/nonexistent"), "on")
        []
    """
    from ..expand import FACTOR_ABBREV

    summ = read_csv(adir / f"dr_{dr}" / "summary.csv")
    return sorted((f for f in FACTOR_ABBREV if any(s.get(f) is not None for s in summ)), key=FACTOR_ABBREV.__getitem__)


def _level_str(v: Any) -> str:
    return "na" if v is None else f"{v:g}" if isinstance(v, float) else str(v)


def _split_levels(rows: Sequence[dict], factors: Sequence[str]) -> list[tuple[dict[str, Any], list[dict]]]:
    """Rows grouped by their levels of ``factors`` (numbers sorted numerically); one group ``({}, rows)`` without factors.

    Example:
        >>> [(lv, len(g)) for lv, g in _split_levels([{"sigma_cm": 8}, {"sigma_cm": 0}, {"sigma_cm": 8}], ["sigma_cm"])]
        [({'sigma_cm': 0}, 1), ({'sigma_cm': 8}, 2)]
    """
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(tuple(r.get(f) for f in factors), []).append(r)

    def key(v: Any) -> tuple:
        num = isinstance(v, (int, float)) and not isinstance(v, bool)
        return (0, float(v), "") if num else (1 if v is not None else 2, 0.0, str(v))

    return [(dict(zip(factors, k, strict=True)), groups[k]) for k in sorted(groups, key=lambda k: tuple(map(key, k)))]


def _level_suffix(level: dict[str, Any]) -> str:
    """File-name suffix of a factor level in run-id tokens (:data:`..expand.FACTOR_ABBREV`).

    Example:
        >>> _level_suffix({"noise_axis": "iso", "sigma_cm": 2}), _level_suffix({})
        ('_axiso_sig2', '')
    """
    from ..expand import FACTOR_ABBREV

    return "".join(f"_{FACTOR_ABBREV.get(f, f)}{_level_str(v)}" for f, v in level.items())


def fig_success_heatmap(adir: Path, out: Path, dr: str = "on") -> list[Path] | str:
    """Success rate over (y, z) per arm (columns) and standoff depth (rows); hatched = out of workspace; cell text = k/n.
    One figure per level of the factors the analysis groups by (:func:`_group_factors`), named with the level's run-id
    tokens (E4: ``success_heatmap_dron_axiso_sig0`` ...), never pooled over levels; ``success_heatmap_dr<dr>`` without
    factors. Every level's figure has the same arm columns (every arm at this DR).

    Example:
        >>> fig_success_heatmap(Path("/nonexistent"), Path("/tmp"))
        'skipped: no completed cell runs'
    """
    rows = [r for r in _ok(read_csv(adir / "runs.csv"), dr) if r.get("cell") and isinstance(r.get("success"), bool)]
    if not rows:
        return "skipped: no completed cell runs"
    from ..protocol import load_cells
    from ..rundir import read_json

    cells = load_cells(profile=(read_json(adir.parent / "_plan.json") or {}).get("profile"))
    paths: list[Path] = []
    for level, sub in _split_levels(rows, _group_factors(adir, dr)):
        paths += _heatmap(sub, cells, _arms(rows), dr, level, out / f"success_heatmap_dr{dr}{_level_suffix(level)}")
    return paths


def _heatmap(rows: Sequence[dict], cells: Any, arms: Sequence[str], dr: str, level: dict[str, Any], stem: Path) -> list[Path]:
    """One heatmap figure (constrained layout: wrapped title, colour bar and footer never overlap or clip)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle

    zs, ys, ds = cells.axes["z"], cells.axes["y"], cells.axes["depth"]
    oow = {c.id for c in cells.out_of_workspace()}
    cmap = ListedColormap(SEQ_BLUE)
    width = 2.3 * len(arms) + 1.2
    head = "Success over the button grid" + "".join(f", {f}={_level_str(v)}" for f, v in level.items())
    key = "(hatched = out of workspace, issue\N{NO-BREAK SPACE}037; blank = not run)"                    # never "issue / 037"
    title = wrap_title([head, key], width - 0.3)                                                        # 0.15 in clear per side
    extra_in = title.count("\n") * LINE_SPACING * TITLE_PT / 72                                         # each extra title line
    fig, axes = plt.subplots(len(ds), len(arms), figsize=(width, 2.4 * len(ds) + 0.6 + extra_in), squeeze=False, layout="constrained")
    for j, arm in enumerate(arms):
        for i, d in enumerate(ds):
            ax = axes[i][j]
            ax.set_xlim(-0.5, len(ys) - 0.5)
            ax.set_ylim(-0.5, len(zs) - 0.5)
            ax.grid(False)
            for zi, z in enumerate(zs):
                for yi, y in enumerate(ys):
                    cid = f"z{z:.2f}_y{y:+.2f}_d{d:.2f}"
                    rs = [r for r in rows if r["cell"] == cid and r["arm"] == arm]
                    if cid in oow:
                        ax.add_patch(Rectangle((yi - 0.5, zi - 0.5), 1, 1, facecolor=SURFACE, edgecolor=GRID, hatch="///", lw=0.0))
                        continue
                    if not rs:
                        ax.add_patch(Rectangle((yi - 0.5, zi - 0.5), 1, 1, facecolor=SURFACE, edgecolor=GRID, lw=0.6))
                        continue
                    k, n = sum(r["success"] for r in rs), len(rs)
                    rate = k / n
                    ax.add_patch(Rectangle((yi - 0.5, zi - 0.5), 1, 1, facecolor=cmap(rate), edgecolor=SURFACE, lw=2.0))
                    ax.text(yi, zi, f"{k}/{n}", ha="center", va="center", fontsize=6.5, color=TEXT if rate < 0.55 else SURFACE)
            ax.set_xticks(range(len(ys)), [f"{y:g}" for y in ys], fontsize=7)
            ax.set_yticks(range(len(zs)), [f"{z:.1f}" for z in zs])
            if i == 0:
                ax.set_title(f"arm {arm}", color=TEXT)
            if j == 0:
                ax.set_ylabel(f"z (m), depth {d:.2f} m")
            if i == len(ds) - 1:
                ax.set_xlabel("y (m)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    fig.colorbar(sm, ax=axes, shrink=0.6, label="press success rate")
    fig.suptitle(title, fontsize=TITLE_PT, color=TEXT)
    bottom = _foot(fig, len(rows), "Wilson (tables)", _synth(rows), dr)
    fig.get_layout_engine().set(rect=(0, bottom, 1, 1 - bottom))  # (left, bottom, width, height): keep the footer clear
    return savefig(fig, stem)


def fig_ee_error_cdf(adir: Path, out: Path, dr: str = "on") -> list[Path] | str:
    """Empirical CDF of world-frame EE error at contact per arm (log x).

    Example:
        >>> fig_ee_error_cdf(Path("/nonexistent"), Path("/tmp"))
        'skipped: no ee_err_world_at_contact_mm values'
    """
    import matplotlib.pyplot as plt

    rows = [r for r in _ok(read_csv(adir / "runs.csv"), dr) if isinstance(r.get(EE), (int, float)) and math.isfinite(r[EE]) and r[EE] > 0]
    if not rows:
        return f"skipped: no {EE} values"
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for arm in _arms(rows):
        v = np.sort([r[EE] for r in rows if r["arm"] == arm])
        y = np.arange(1, len(v) + 1) / len(v)
        ax.step(v, y, where="post", color=arm_color(arm), lw=2.0, label=f"{arm} (n={len(v)}, median {np.median(v):.0f} mm)")
        ax.plot([np.median(v)], [0.5], marker=arm_marker(arm), color=arm_color(arm), ms=7, mec=SURFACE, mew=2)
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

    lo_v, hi_v = min(r[EE] for r in rows), max(r[EE] for r in rows)
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000) if lo_v / 2 <= t <= hi_v * 2]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("world-frame EE error at contact (mm, log)")
    ax.set_ylabel("fraction of runs <= x")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_title("EE error CDF per arm (marker = median)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _foot(fig, len(rows), "bootstrap (tables)", _synth(rows), dr)
    return savefig(fig, out / f"ee_error_cdf_dr{dr}")


def _boot_median(v: np.ndarray, seed: int = 20261123, n: int = 2000) -> tuple[float, float]:
    if len(v) == 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    m = np.median(v[rng.integers(0, len(v), (n, len(v)))], axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fig_drift_decomposition(adir: Path, out: Path, dr: str = "on",
                            cols: Sequence[str] = ("gen_err_mm", "track_err_mm", "drift_err_mm")) -> list[Path] | str:  # fmt: skip
    """Median generation / tracking / drift error components per arm (grouped bars, bootstrap 95 % CI whiskers).

    Example:
        >>> fig_drift_decomposition(Path("/nonexistent"), Path("/tmp"))
        'skipped: no decomposition columns'
    """
    import matplotlib.pyplot as plt

    rows = _ok(read_csv(adir / "runs.csv"), dr)
    have = [c for c in cols if any(isinstance(r.get(c), (int, float)) for r in rows)]
    if rows and not have:  # API-2 runs carry their own split (plan / tracking / drift)
        have = [c for c in API2_SPLIT if any(isinstance(r.get(c), (int, float)) for r in rows)]
    if not rows or not have:
        return "skipped: no decomposition columns"
    arms = _arms(rows)
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * len(arms) * len(have) / 2, 3.6))
    w = 0.8 / len(have)
    for k, c in enumerate(have):
        med, lo, hi = [], [], []
        for arm in arms:
            v = np.array([r[c] for r in rows if r["arm"] == arm and isinstance(r.get(c), (int, float)) and math.isfinite(r[c])], float)
            m = float(np.median(v)) if len(v) else math.nan
            a, b = _boot_median(v)
            med.append(m), lo.append(m - a), hi.append(b - m)
        x = np.arange(len(arms)) + (k - (len(have) - 1) / 2) * w
        ax.bar(x, med, w, color=COMPONENT[k % len(COMPONENT)], edgecolor=SURFACE, lw=2.0, label=c.replace("_mm", ""), zorder=2)
        ax.errorbar(x, med, yerr=[lo, hi], fmt="none", ecolor=TEXT2, elinewidth=1, capsize=2, zorder=3)
    ax.set_xticks(range(len(arms)), arms)
    ax.set_ylabel("median error (mm)")
    ax.set_title("Error decomposition at contact: generation / tracking / drift")
    ax.legend(ncol=len(have), loc="upper right")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _foot(fig, len(rows), "bootstrap of the median (2000 resamples)", _synth(rows), dr)
    return savefig(fig, out / f"drift_decomposition_dr{dr}")


def fig_latency_stacked(adir: Path, out: Path, dr: str = "on",
                        cols: Sequence[str] = ("perception_s", "generation_s", "adapt_s", "execution_s")) -> list[Path] | str:  # fmt: skip
    """Mean per-stage wall time per arm, stacked (means add up; medians would not).

    Example:
        >>> fig_latency_stacked(Path("/nonexistent"), Path("/tmp"))
        'skipped: no timing columns'
    """
    import matplotlib.pyplot as plt

    rows = _ok(read_csv(adir / "runs.csv"), dr)
    have = [c for c in cols if any(isinstance(r.get(c), (int, float)) for r in rows)]
    if not rows or not have:
        return "skipped: no timing columns"
    arms = _arms(rows)
    fig, ax = plt.subplots(figsize=(1.2 + 0.7 * len(arms), 3.6))
    bottom = np.zeros(len(arms))
    for k, c in enumerate(have):
        v = np.array([np.nanmean([r[c] for r in rows if r["arm"] == a and isinstance(r.get(c), (int, float))] or [0.0]) for a in arms])
        ax.bar(range(len(arms)), v, 0.6, bottom=bottom, color=COMPONENT[k % len(COMPONENT)], edgecolor=SURFACE, lw=2.0,
               label=c.replace("_s", ""), zorder=2)  # fmt: skip
        bottom += v
    for i, tot in enumerate(bottom):
        ax.text(i, tot, f"{tot:.1f} s", ha="center", va="bottom", fontsize=7, color=TEXT2)
    ax.set_xticks(range(len(arms)), arms)
    ax.set_ylabel("mean wall time per run (s)")
    ax.set_title("Latency by stage")
    ax.legend(ncol=len(have), loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _foot(fig, len(rows), "none (means of measured stage times)", _synth(rows), dr)
    return savefig(fig, out / f"latency_stacked_dr{dr}")


def fig_success_vs_noise(adir: Path, out: Path, dr: str = "on", factor: str = "sigma_cm") -> list[Path] | str:
    """Success rate vs injected target noise per arm with Wilson 95 % bands (E4 / H4). With a ``noise_axis`` column the
    isotropic series is solid and the depth-axis series dashed; sigma 0 (axis-independent) starts both.

    Example:
        >>> fig_success_vs_noise(Path("/nonexistent"), Path("/tmp"))
        'skipped: no sigma_cm factor'
    """
    import matplotlib.pyplot as plt

    summ = [s for s in read_csv(adir / f"dr_{dr}" / "summary.csv") if isinstance(s.get(factor), (int, float))]
    if not summ:
        return f"skipped: no {factor} factor"
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    n = 0
    ser = "noise_axis" if any(x.get("noise_axis") not in (None, "") for x in summ) else None
    for arm in _arms(summ):
        own = [x for x in summ if x["arm"] == arm]
        keys = sorted({str(x.get(ser)) for x in own if x[factor] != 0}) if ser else [None]
        for key in keys or [None]:
            s = sorted((x for x in own if ser is None or str(x.get(ser)) == key or x[factor] == 0), key=lambda x: x[factor])
            xs = [x[factor] for x in s]
            dashed = key not in (None, "iso")
            if not dashed:
                ax.fill_between(xs, [x["success_lo"] for x in s], [x["success_hi"] for x in s], color=arm_color(arm), alpha=0.08, lw=0)
            ax.plot(xs, [x["success_rate"] for x in s], color=arm_color(arm), marker=arm_marker(arm), mec=SURFACE, mew=2, ms=8,
                    ls="--" if dashed else "-", label=f"{arm}{' ' + key if key else ''} (n/point {min(x['n_scored'] for x in s)})")  # fmt: skip
        n += sum(x["n_scored"] for x in own)
    ax.set_xticks(sorted({x[factor] for x in summ}))
    ax.set_xlabel("injected target noise sigma (cm)")
    ax.set_ylabel("press success rate")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="upper right")
    ax.set_title("Success vs target noise (band = Wilson 95% CI)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _foot(fig, n, "Wilson", _synth(summ) or _synth(read_csv(adir / "runs.csv")), dr)
    return savefig(fig, out / f"success_vs_noise_dr{dr}")


def _tracking_run(exp_dir: Path, dr: str) -> tuple[Path, str] | None:
    """First run of this DR condition with telemetry, preferring the headline arm B: (file, layout) with layout ``api2``
    (API-2's ``<run>/orchestrator/telemetry.npz``) or ``eval`` (``<run>/telemetry/telemetry.npz``); ``None`` without one.
    The DR is the run id's ``dr<on|off>`` token, which factor tokens may follow (E4: ``...__dron__axiso__sig0``).

    Example:
        >>> _tracking_run(Path("/nonexistent"), "on") is None
        True
    """
    if not exp_dir.exists():
        return None
    found = [(f, "api2") for f in sorted(exp_dir.glob("*/orchestrator/telemetry.npz"))]
    found += [(f, "eval") for f in sorted(exp_dir.glob("*/telemetry/telemetry.npz"))]
    tok = {f: f.parent.parent.name.split("__") for f, _ in found}
    same_dr = [x for x in found if f"dr{dr}" in tok[x[0]][1:]]
    pref = [x for x in same_dr if tok[x[0]][0] == "B"]
    return (pref or same_dr or [None])[0]


def fig_tracking_example(adir: Path, out: Path, dr: str = "on") -> list[Path] | str:
    """One run of this DR condition over time (``tracking_example_dr<dr>``): API-2 runs (``<run>/orchestrator/telemetry.npz``)
    -> pelvis xy drift since the request, joint tracking error RMS |q - q_ref| and button travel; tracking-only runs
    (``<run>/telemetry/telemetry.npz``) -> pelvis xy drift vs the reference. Prefers arm B.

    Example:
        >>> fig_tracking_example(Path("/nonexistent/_analysis"), Path("/tmp"))
        'skipped: no DR on run with orchestrator/telemetry.npz or telemetry/telemetry.npz'
    """
    import matplotlib.pyplot as plt

    exp_dir = adir.parent
    hit = _tracking_run(exp_dir, dr)
    if hit is None:
        return f"skipped: no DR {dr} run with orchestrator/telemetry.npz or telemetry/telemetry.npz"
    path, layout = hit
    name = path.parent.parent.name
    if layout == "eval":
        from ..telemetry import load_telemetry

        tel = load_telemetry(path)
        d = np.linalg.norm(tel.root_pos[:, :2] - tel.ref_root_pos[:, :2], axis=1) * 1000.0
        fig, ax = plt.subplots(figsize=(5.6, 3.2))
        ax.plot(tel.t, d, color=arm_color("B"), lw=2.0)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("pelvis xy drift vs reference (mm)")
        ax.set_title(f"Tracking example: {name}")
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        footer(fig, "simulation; one run; no CI (single trajectory)")
        return savefig(fig, out / f"tracking_example_dr{dr}")
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in ("time_s", "root_pos", "q", "q_ref", "button_travel") if k in z.files}
    if "time_s" not in a or "root_pos" not in a:
        return f"skipped: {name}: telemetry without time_s / root_pos"
    t = np.asarray(a["time_s"], dtype=np.float64)
    panels = [("pelvis drift (mm)", np.linalg.norm(a["root_pos"][:, :2] - a["root_pos"][0, :2], axis=1) * 1000.0)]
    if "q" in a and "q_ref" in a:
        err = np.asarray(a["q"], dtype=np.float64) - np.asarray(a["q_ref"], dtype=np.float64)
        panels.append(("joint err RMS (deg)", np.degrees(np.sqrt(np.mean(err**2, axis=1)))))
    if "button_travel" in a:
        panels.append(("button travel (mm)", np.asarray(a["button_travel"], dtype=np.float64) * 1000.0))
    fig, axes = plt.subplots(len(panels), 1, figsize=(5.6, 1.7 * len(panels) + 0.9), sharex=True, squeeze=False)
    for ax, (lab, y) in zip(axes[:, 0], panels, strict=True):
        ax.plot(t, y, color=arm_color("B"), lw=1.6)
        ax.set_ylabel(lab, fontsize=8)
    axes[-1, 0].set_xlabel("time (s)")
    axes[0, 0].set_title(f"Tracking example: {name}")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    footer(fig, "simulation; one API-2 run; pelvis xy drift since start; joint err = RMS(q - q_ref); no CI (single trajectory)")
    return savefig(fig, out / f"tracking_example_dr{dr}")


def write_results_table(adir: Path, out: Path, dr: str = "on", metric: str = EE) -> list[Path] | str:
    """``results_table_dr<dr>.md`` + ``results_table_dr<dr>.tex`` (booktabs) from ``dr_<dr>/summary.csv``: the table view
    of every figure of this DR condition, named like the figures so that each DR condition keeps its own table.

    Example:
        >>> write_results_table(Path("/nonexistent"), Path("/tmp"))
        'skipped: no summary.csv'
    """
    summ = read_csv(adir / f"dr_{dr}" / "summary.csv")
    if not summ:
        return "skipped: no summary.csv"
    factors = [k for k in ("noise_axis", "sigma_cm", "joint_noise") if any(s.get(k) not in (None, "") for s in summ)]
    hdr = ["arm", *factors, "n", "success (k/n)", "rate", "Wilson 95% CI", f"median {metric}", "95% CI"]
    body = []
    for s in summ:
        med = s.get(f"{metric}_median")
        body.append([str(s["arm"]), *[str(s.get(f)) for f in factors], str(s["n"]), f"{s['successes']}/{s['n_scored']}",
                     _f3(s.get("success_rate")), f"[{_f3(s.get('success_lo'))}, {_f3(s.get('success_hi'))}]", _f3(med),
                     f"[{_f3(s.get(f'{metric}_median_lo'))}, {_f3(s.get(f'{metric}_median_hi'))}]"])  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    md_path, tex_path = out / f"results_table_dr{dr}.md", out / f"results_table_dr{dr}.tex"
    md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)] + ["| " + " | ".join(r) + " |" for r in body]
    md_path.write_text(f"Simulation; DR {dr}.\n\n" + "\n".join(md) + "\n")
    tex = ["\\begin{tabular}{" + "l" * (1 + len(factors)) + "r" * (len(hdr) - 1 - len(factors)) + "}", "\\toprule",
           " & ".join(h.replace("_", "\\_").replace("%", "\\%") for h in hdr) + " \\\\", "\\midrule"]  # fmt: skip
    tex += [" & ".join(c.replace("_", "\\_") for c in r) + " \\\\" for r in body] + ["\\bottomrule", "\\end{tabular}"]
    tex_path.write_text("\n".join(tex) + "\n")
    return [md_path, tex_path]


def _f3(v: Any) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:.3g}" if isinstance(v, float) else str(v)


def fig_failure_modes(adir: Path, out: Path, dr: str = "on") -> list[Path] | str:
    """Share of runs per failure mode (119-style labels from ``failure_modes.csv``) per arm (and factor level), stacked to 1.

    Example:
        >>> fig_failure_modes(Path("/nonexistent"), Path("/tmp"))
        'skipped: no failure_modes.csv rows'
    """
    import matplotlib.pyplot as plt

    from ..failure_modes import load_failure_rules

    rows = [r for r in read_csv(adir / "failure_modes.csv") if r.get("dr") == dr]
    if not rows:
        return "skipped: no failure_modes.csv rows"
    cats = [c for c in load_failure_rules().categories if any(r.get(c) for r in rows)]
    fac = [k for k in ("sigma_cm", "noise_axis", "candidate_index") if any(r.get(k) not in (None, "") for r in rows)]
    labels = [str(r["arm"]) + "".join(f"\n{k.replace('_cm', '').replace('candidate_index', 'k')}={r[k]}" for k in fac) for r in rows]
    palette = {"success": "#1baf7a", "out_of_workspace": "#c9c8c3", "fall": "#e34948", "approach": "#eda100", "generation": "#6250d6",
               "ik": "#e87ba4", "drift": "#eb6834", "tracking": "#2a78d6", "contact": "#008300", "timeout": "#52514e",
               "infrastructure": "#0b0b0b", "other": "#9b9a96"}  # fmt: skip
    fig, ax = plt.subplots(figsize=(max(4.5, 0.7 * len(rows) + 2.6), 3.8))
    bottom = np.zeros(len(rows))
    for c in cats:
        v = np.array([(r.get(c) or 0) / max(1, r["n"]) for r in rows], float)
        ax.bar(range(len(rows)), v, 0.75, bottom=bottom, color=palette.get(c, TEXT2), edgecolor=SURFACE, lw=1.0, label=c, zorder=2)
        bottom += v
    ax.set_xticks(range(len(rows)), labels, fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("share of runs")
    ax.set_title("Outcome per arm: success and first-pass failure mode (119)")
    ax.legend(fontsize=7, ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _foot(fig, int(sum(r["n"] for r in rows)), "none (counts; rule table configs/experiments/failure_modes.yaml)", False, dr)
    return savefig(fig, out / f"failure_modes_dr{dr}")


FIGURES = {
    "success_heatmap": fig_success_heatmap,
    "ee_error_cdf": fig_ee_error_cdf,
    "drift_decomposition": fig_drift_decomposition,
    "latency_stacked": fig_latency_stacked,
    "success_vs_noise": fig_success_vs_noise,
    "tracking_example": fig_tracking_example,
    "failure_modes": fig_failure_modes,
    "results_table": write_results_table,
}


def make_all(analysis_dir: str | Path, out_dir: str | Path, dr: str = "on") -> dict[str, Any]:
    """Run every figure + the table for one DR condition; returns ``{name: [paths] | "skipped: reason"}``.

    Example:
        >>> make_all("/nonexistent/_analysis", __import__("tempfile").mkdtemp())["ee_error_cdf"]
        'skipped: no ee_err_world_at_contact_mm values'
    """
    apply_style()
    a, o = Path(analysis_dir), Path(out_dir)
    return {name: fn(a, o, dr) for name, fn in FIGURES.items()}
