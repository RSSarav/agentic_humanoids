"""Figure style for issue 099: one fixed colour + marker per arm id (never by rank), recessive axes, deterministic files.

Colours are the validated 8-slot categorical palette (light mode; adjacent CVD dE >= 9.1, normal-vision dE >= 19.6; three
slots are below 3:1 contrast, so every figure carries a legend and a table view, ``results_table.md``). Arms that appear in the
same experiment always get distinct slots; arms that never share a figure may share a slot (e.g. Ab and K). Lines and
markers add a secondary encoding (marker shape) so identity is never colour alone.

Example:
    >>> arm_color("B"), arm_color("A"), arm_marker("B") != arm_marker("A")
    ('#2a78d6', '#eb6834', True)
    >>> arm_color("unknown_arm")
    '#52514e'
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["SLOTS", "ARM_SLOT", "SEQ_BLUE", "SURFACE", "TEXT", "TEXT2", "GRID", "arm_color", "arm_marker", "apply_style", "savefig", "footer"]

SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]  # blue orange aqua yellow magenta green violet red
ARM_SLOT = {"B": 0, "A": 1, "Ab": 2, "C": 3, "G": 4, "I": 5, "D": 6, "E": 7, "BS": 7, "F": 4, "H": 0, "J": 5, "K": 2, "L": 3, "M": 7,
            "T0": 0, "T2": 1, "R27": 0, "R29": 1, "S2": 0, "S0": 1, "S1": 2, "S3": 6}  # fmt: skip
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
SEQ_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
GRID = "#e4e3df"
COMPONENT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # stacked/grouped components, slot order


def arm_color(arm: str) -> str:
    """Fixed colour of an arm / selector id (text-secondary gray for an unknown id).

    Example:
        >>> arm_color("D")
        '#6250d6'
    """
    i = ARM_SLOT.get(str(arm))
    return SLOTS[i] if i is not None else TEXT2


def arm_marker(arm: str) -> str:
    """Fixed marker of an arm id (secondary encoding).

    Example:
        >>> arm_marker("B")
        'o'
    """
    return MARKERS[ARM_SLOT.get(str(arm), 7) % len(MARKERS)]


def apply_style() -> None:
    """Agg backend + rcParams (fonts, recessive grid/axes, no date metadata).

    Example:
        >>> apply_style(); import matplotlib; matplotlib.get_backend().lower()
        'agg'
    """
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.labelsize": 8, "ytick.labelsize": 8, "text.color": TEXT,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "legend.fontsize": 8, "legend.frameon": False, "lines.linewidth": 2.0, "lines.markersize": 6,
        "font.family": "DejaVu Sans", "svg.hashsalt": "ah", "pdf.compression": 6,
    })  # fmt: skip


def footer(fig, text: str) -> None:
    """Footer line, e.g. ``simulation; n = 120; 95 % CI: Wilson / bootstrap``.

    Example:
        >>> apply_style(); import matplotlib.pyplot as plt; f = plt.figure(); footer(f, "simulation"); plt.close(f)
    """
    import textwrap

    width = max(60, int(fig.get_figwidth() * 17))  # ~17 characters per inch at 7 pt
    fig.text(0.01, 0.005, "\n".join(textwrap.wrap(text, width)), fontsize=7, color=TEXT2, ha="left", va="bottom")


def savefig(fig, out_stem: str | Path) -> list[Path]:
    """Write ``<stem>.png`` (200 dpi) and ``<stem>.pdf`` with date/software metadata stripped (byte-reproducible).

    Example:
        >>> import tempfile; apply_style(); import matplotlib.pyplot as plt
        >>> f, ax = plt.subplots(); _ = ax.plot([0, 1]); [p.suffix for p in savefig(f, Path(tempfile.mkdtemp()) / "x")]
        ['.png', '.pdf']
    """
    import matplotlib.pyplot as plt

    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    png, pdf = stem.with_suffix(".png"), stem.with_suffix(".pdf")
    fig.savefig(png, dpi=200, metadata={"Software": None})
    fig.savefig(pdf, metadata={"Creator": None, "Producer": None, "CreationDate": None, "ModDate": None})
    plt.close(fig)
    return [png, pdf]
