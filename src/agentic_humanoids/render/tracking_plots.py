"""Tracking-error plots for one run (issue 057): joint error heat map, hand error (world and pelvis-relative), pelvis drift.

Reads an :class:`agentic_humanoids.eval.telemetry.Telemetry` (any recorder layout: API-2 runs, SONIC eval recordings via
``load_compat_traj``) and writes one PNG. The numbers come from :func:`tracking_series`, which is pure numpy and is what
the tests check; the plot only draws them.

* **joint error** ``|q - q_ref|`` in degrees, one row per joint (joint order as recorded: ``tel.joint_names`` when present);
* **hand error** at ``ee_body`` (default ``right_wrist_yaw_link``): world ``|p - p_ref|`` and pelvis-relative
  ``|(p - pelvis) - (p_ref - pelvis_ref)|`` in mm — the gap between the two is the root drift SONIC does not correct;
* **pelvis drift** horizontal ``|pelvis_xy - pelvis_ref_xy|`` in mm.

Example:
    >>> from agentic_humanoids.eval.telemetry import synthetic_telemetry
    >>> s = tracking_series(synthetic_telemetry(T=5))
    >>> sorted(s), s["joint_err_deg"].shape
    (['drift_mm', 'hand_err_pelvis_mm', 'hand_err_world_mm', 'joint_err_deg', 'joint_names', 't'], (5, 29))
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["tracking_series", "plot_tracking", "DEFAULT_EE"]

DEFAULT_EE = "right_wrist_yaw_link"


def tracking_series(tel: Any, ee_body: str = DEFAULT_EE, valid_only: bool = True) -> dict[str, Any]:
    """Per-step tracking-error series of one run (mm / degrees), over ``tel.valid`` rows by default.

    Args:
        tel: a ``Telemetry``. ee_body: tracked body used as the hand marker (must be in both body lists).
        valid_only: keep only ``tel.valid`` rows (first pass, not terminated).

    Returns:
        ``{"t", "joint_err_deg" (T, J), "joint_names", "hand_err_world_mm", "hand_err_pelvis_mm", "drift_mm"}``.

    Example:
        >>> from agentic_humanoids.eval.telemetry import synthetic_telemetry
        >>> s = tracking_series(synthetic_telemetry(T=4)); [round(float(x), 3) for x in s["drift_mm"][:2]]
        [0.0, 0.0]
    """
    m = np.asarray(tel.valid, dtype=bool) if valid_only else np.ones(len(tel.t), dtype=bool)
    q, qr = np.asarray(tel.q, dtype=np.float64)[m], np.asarray(tel.q_ref, dtype=np.float64)[m]
    root, rroot = np.asarray(tel.root_pos, dtype=np.float64)[m], np.asarray(tel.ref_root_pos, dtype=np.float64)[m]
    i = list(tel.body_names).index(ee_body)
    j = list(tel.ref_body_names).index(ee_body)
    p, pr = np.asarray(tel.body_pos, dtype=np.float64)[m, i], np.asarray(tel.ref_body_pos, dtype=np.float64)[m, j]
    names = list(tel.joint_names) if tel.joint_names is not None else [f"j{k}" for k in range(q.shape[1])]
    return {
        "t": np.asarray(tel.t, dtype=np.float64)[m],
        "joint_err_deg": np.degrees(np.abs(q - qr)),
        "joint_names": names,
        "hand_err_world_mm": 1000.0 * np.linalg.norm(p - pr, axis=1),
        "hand_err_pelvis_mm": 1000.0 * np.linalg.norm((p - root) - (pr - rroot), axis=1),
        "drift_mm": 1000.0 * np.linalg.norm(root[:, :2] - rroot[:, :2], axis=1),
    }


def plot_tracking(tel: Any, out_path: str | Path, *, ee_body: str = DEFAULT_EE, title: str | None = None,
                  vmax_deg: float = 30.0, dpi: int = 110) -> Path:
    """Write the three-panel tracking figure for one run to ``out_path`` (PNG; Agg backend, no display needed).

    Example:
        >>> import tempfile, os
        >>> from agentic_humanoids.eval.telemetry import synthetic_telemetry
        >>> p = plot_tracking(synthetic_telemetry(T=6), os.path.join(tempfile.mkdtemp(), "t.png")); p.suffix, p.stat().st_size > 0
        ('.png', True)
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = tracking_series(tel, ee_body)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    t = s["t"]
    fig, ax = plt.subplots(3, 1, figsize=(9, 8.5), gridspec_kw={"height_ratios": [2.2, 1, 1]}, constrained_layout=True)
    extent = [float(t[0]) if len(t) else 0.0, float(t[-1]) if len(t) else 1.0, len(s["joint_names"]) - 0.5, -0.5]
    im = ax[0].imshow(s["joint_err_deg"].T, aspect="auto", cmap="magma", vmin=0.0, vmax=vmax_deg, extent=extent,
                      interpolation="nearest")
    ax[0].set_yticks(range(len(s["joint_names"])))
    ax[0].set_yticklabels([n.replace("_joint", "") for n in s["joint_names"]], fontsize=6)
    ax[0].set_title("joint error |q - q_ref| (deg)" + (f" — {title}" if title else ""), fontsize=10)
    fig.colorbar(im, ax=ax[0], pad=0.01, label="deg")
    ax[1].plot(t, s["hand_err_world_mm"], label="world")
    ax[1].plot(t, s["hand_err_pelvis_mm"], label="pelvis-relative")
    ax[1].set_ylabel(f"{ee_body}\nerror (mm)", fontsize=8)
    ax[1].legend(fontsize=8, loc="upper left")
    ax[2].plot(t, s["drift_mm"], color="tab:red")
    ax[2].set_ylabel("pelvis drift\nxy (mm)", fontsize=8)
    ax[2].set_xlabel("time (s)")
    for a in ax[1:]:
        a.grid(alpha=0.3)
    fig.savefig(out, dpi=dpi, metadata={"Software": None})
    plt.close(fig)
    return out
