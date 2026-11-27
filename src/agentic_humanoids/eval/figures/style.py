"""Figure style for issue 099: one fixed colour + marker per arm id (never by rank), recessive axes, deterministic files.

Colours are the validated 8-slot categorical palette (light mode; adjacent CVD dE >= 9.1, normal-vision dE >= 19.6; three
slots are below 3:1 contrast, so every figure carries a legend and a table view, ``results_table_dr<dr>.md``). Arms that appear in the
same experiment always get distinct slots; arms that never share a figure may share a slot (e.g. Ab and K). Lines and
markers add a secondary encoding (marker shape) so identity is never colour alone.

Example:
    >>> arm_color("B"), arm_color("A"), arm_marker("B") != arm_marker("A")
    ('#2a78d6', '#eb6834', True)
    >>> arm_color("unknown_arm")
    '#52514e'
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

__all__ = ["SLOTS", "ARM_SLOT", "SEQ_BLUE", "SURFACE", "TEXT", "TEXT2", "GRID", "arm_color", "arm_marker", "apply_style", "savefig", "footer",
           "wrap_title"]  # fmt: skip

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
#: text metrics for wrapping: DejaVu Sans prose measures about 0.51 em per character; 0.6 leaves a margin
EM_PER_CHAR = 0.6
TITLE_PT = 10  # figure titles (suptitle)
FOOTER_PT = 7
FOOTER_CHARS_PER_IN = 17  # ~ 72 / (EM_PER_CHAR * FOOTER_PT)
FOOTER_Y = 0.005  # figure fraction of the footer's bottom edge
LINE_SPACING = 1.2  # matplotlib's text line spacing (multiples of the font size)
FOOTER_GAP_PT = 4  # clearance between the footer and the axes above it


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


def footer(fig, text: str) -> float:
    """Footer line, e.g. ``simulation; n = 120; 95 % CI: Wilson / bootstrap``, wrapped to the figure width. Returns the
    height it takes from the bottom of the figure (figure fraction, with clearance), for layouts that keep axes above it.

    Example:
        >>> apply_style(); import matplotlib.pyplot as plt; f = plt.figure(figsize=(5, 4))
        >>> round(footer(f, "simulation"), 3), round(footer(f, "simulation; " * 20), 3); plt.close(f)  # 1 line, 3 lines
        (0.048, 0.106)
    """
    import textwrap

    lines = textwrap.wrap(text, max(60, int(fig.get_figwidth() * FOOTER_CHARS_PER_IN)))
    fig.text(0.01, FOOTER_Y, "\n".join(lines), fontsize=FOOTER_PT, color=TEXT2, ha="left", va="bottom")
    return FOOTER_Y + (len(lines) * LINE_SPACING * FOOTER_PT + FOOTER_GAP_PT) / 72 / fig.get_figheight()


def wrap_title(parts: Sequence[str], width_in: float, fontsize: float = TITLE_PT) -> str:
    """Title text that fits ``width_in`` inches at ``fontsize`` pt: the parts on one line when they fit, else one part per
    line, each wrapped at word boundaries (never clipped by the figure edge).

    Example:
        >>> wrap_title(["Success over the grid", "(hatched = out of workspace)"], 6.0)
        'Success over the grid (hatched = out of workspace)'
        >>> print(wrap_title(["Success over the grid", "(hatched = out of workspace)"], 3.0))
        Success over the grid
        (hatched = out of workspace)
    """
    import textwrap

    width = max(12, int(width_in * 72 / (EM_PER_CHAR * fontsize)))
    one = " ".join(parts)
    return one if len(one) <= width else "\n".join(line for p in parts for line in textwrap.wrap(p, width))


def savefig(fig, out_stem: str | Path) -> list[Path]:
    """Write ``<stem>.png`` (200 dpi) and ``<stem>.pdf`` with date/software metadata stripped (byte-reproducible). The
    suffix is appended, so a stem may contain dots (``success_heatmap_dron_sig0.5``).

    Example:
        >>> import tempfile; apply_style(); import matplotlib.pyplot as plt
        >>> f, ax = plt.subplots(); _ = ax.plot([0, 1]); [p.name for p in savefig(f, Path(tempfile.mkdtemp()) / "x_sig0.5")]
        ['x_sig0.5.png', 'x_sig0.5.pdf']
    """
    import matplotlib.pyplot as plt

    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    png, pdf = stem.parent / f"{stem.name}.png", stem.parent / f"{stem.name}.pdf"
    fig.savefig(png, dpi=200, metadata={"Software": None})
    fig.savefig(pdf, metadata={"Creator": None, "Producer": None, "CreationDate": None, "ModDate": None})
    plt.close(fig)
    return [png, pdf]
