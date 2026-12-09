"""Shared fixtures of the unit tests.

``mujoco_egl_requested``: True only when ``MUJOCO_GL=egl`` was in the environment **before** any test module was
imported. ``agentic_humanoids.render.scene`` sets ``MUJOCO_GL=egl`` itself at import time (``os.environ.setdefault``),
so a test that reads ``os.environ`` later sees ``egl`` even when nobody asked for EGL. If ``mujoco`` was imported
before that (``tests/unit/test_render_dex3.py`` does ``pytest.importorskip("mujoco")`` first), mujoco has already
picked its default GLFW backend, and an EGL-only render test then dies with ``gladLoadGL error`` / "DISPLAY is
missing". Tests that need a real EGL context use this fixture, so their skip no longer depends on test order.
"""

from __future__ import annotations

import os

import pytest

#: ``MUJOCO_GL`` as the test session started (conftest files are imported before the test modules of their folder)
MUJOCO_GL_AT_START = os.environ.get("MUJOCO_GL")


@pytest.fixture
def mujoco_egl_requested() -> bool:
    """True when the session was started with ``MUJOCO_GL=egl`` (see the module docstring)."""
    return MUJOCO_GL_AT_START == "egl"
