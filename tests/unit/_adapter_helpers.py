"""Shared helpers for adapter tests: locate real DC pickles (regenerated copy first, then shipped)."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SAMPLE_DIRS = [
    REPO / "runs/trajgen/baseline/TrajGen/sample",
    REPO / "submodules/DreamControl/TrajGen/sample",
]


def dc_file(folder: str, name: str = "0_n.pkl") -> Path | None:
    """Path of a real DC pickle or None if unavailable."""
    for d in SAMPLE_DIRS:
        p = d / folder / name
        if p.exists():
            return p
    return None


def have_dc_stack() -> bool:
    """True when torch + jax (needed to unpickle DC files) are importable."""
    try:
        import jax  # noqa: F401
        import jaxlie  # noqa: F401
        import torch  # noqa: F401
    except Exception:
        return False
    return True
