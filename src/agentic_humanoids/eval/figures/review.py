"""Blind-review panel for one run (issue 119 manual review): four plots from ``orchestrator/telemetry.npz`` that show what
happened without showing any rule label or API-2 error split.

Panels: (1) each hand tip's distance to the button over time, (2) top view of the pelvis path, the button and the final
hand tips, (3) mean absolute joint error ``|q - q_ref|`` (what SONIC was asked vs what the robot did), (4) button travel
with the pressed flag. Segment changes (stand / walk / reach ...) are dotted vertical lines.

Example:
    >>> import tempfile, numpy as np
    >>> d = Path(tempfile.mkdtemp()); T = 50
    >>> np.savez(d / "telemetry.npz", time_s=np.linspace(0, 1, T), segment=np.repeat([0, 1], T // 2),
    ...          root_pos=np.zeros((T, 3)), hand_tip=np.ones((T, 2, 3)), q=np.zeros((T, 29)), q_ref=np.zeros((T, 29)),
    ...          button_travel=np.zeros(T), pressed=np.zeros(T, bool), button_pos=np.array([0.5, 0.0, 1.0]))
    >>> review_panel(d / "telemetry.npz", d / "R01.png", "R01").name
    'R01.png'
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .style import apply_style

__all__ = ["review_panel"]


def review_panel(telemetry: str | Path, out_png: str | Path, title: str) -> Path | None:
    """Write the 2x2 review panel of one run's telemetry to ``out_png``; ``None`` when the file is missing (nothing moved).

    Example:
        >>> review_panel("/nonexistent/telemetry.npz", "/tmp/x.png", "R00") is None
        True
    """
    p = Path(telemetry)
    if not p.is_file():
        return None
    z = np.load(p, allow_pickle=False)
    t = np.asarray(z["time_s"], dtype=float)
    seg = np.asarray(z["segment"])
    root = np.asarray(z["root_pos"], dtype=float)
    tips = np.asarray(z["hand_tip"], dtype=float)
    btn = np.asarray(z["button_pos"], dtype=float).reshape(3)
    jerr = np.abs(np.asarray(z["q"], dtype=float) - np.asarray(z["q_ref"], dtype=float)).mean(axis=1)
    travel_mm = 1000.0 * np.asarray(z["button_travel"], dtype=float)
    pressed = np.asarray(z["pressed"], dtype=bool)

    apply_style()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(9.0, 6.5))
    cuts = t[1:][np.diff(seg) != 0]
    for a in (ax[0, 0], ax[1, 0], ax[1, 1]):
        for c in cuts:
            a.axvline(c, color="0.6", ls=":", lw=0.8)
    for h, name in ((0, "left"), (1, "right")):
        ax[0, 0].plot(t, 1000.0 * np.linalg.norm(tips[:, h] - btn, axis=1), label=f"{name} hand tip")
    ax[0, 0].set(xlabel="time (s)", ylabel="distance to button (mm)", title="Hand to button")
    ax[0, 0].legend(fontsize=8)
    ax[0, 1].plot(root[:, 0], root[:, 1], color="0.3", label="pelvis path")
    ax[0, 1].plot(root[0, 0], root[0, 1], "o", color="0.3", ms=4, label="start")
    ax[0, 1].plot(btn[0], btn[1], "s", color="tab:red", label="button")
    ax[0, 1].plot(tips[-1, :, 0], tips[-1, :, 1], "x", color="tab:blue", label="hand tips (end)")
    ax[0, 1].set(xlabel="x (m)", ylabel="y (m)", title="Top view")
    ax[0, 1].set_aspect("equal", adjustable="datalim")
    ax[0, 1].legend(fontsize=8)
    ax[1, 0].plot(t, jerr, color="tab:purple")
    ax[1, 0].set(xlabel="time (s)", ylabel="mean |q - q_ref| (rad)", title="Joint tracking")
    ax[1, 1].plot(t, travel_mm, color="tab:green", label="button travel")
    if pressed.any():
        ax[1, 1].fill_between(t, 0, travel_mm.max() if travel_mm.max() > 0 else 1.0, where=pressed, color="tab:green",
                              alpha=0.15, label="pressed flag")  # fmt: skip
    ax[1, 1].set(xlabel="time (s)", ylabel="travel (mm)", title="Button")
    ax[1, 1].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out
