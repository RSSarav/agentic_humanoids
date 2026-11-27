"""Ticket 001.2: the package and every module sub-package import in this env (no GPU, no network).

`render` needs `mujoco`, which only the `sonic` env has; it is skipped (not failed) elsewhere. Run in each env:
    .envs/sonic/bin/python -m pytest -q tests/unit/test_imports.py
    .envs/trajgen/bin/python -m pytest -q tests/unit/test_imports.py"""
import importlib
import importlib.util
import pkgutil

import pytest

import agentic_humanoids

MODULES = sorted(m.name for m in pkgutil.iter_modules(agentic_humanoids.__path__) if m.ispkg)
NEEDS = {"render": "mujoco"}  # module -> third-party package it needs at import time


def test_module_list_is_complete():
    assert {"adapter", "agent", "common", "eval", "frames", "motiongen", "orchestrator", "perception", "render", "schemas",
            "sim", "tracking"} <= set(MODULES)


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    need = NEEDS.get(name)
    if need and importlib.util.find_spec(need) is None:
        pytest.skip(f"{name} needs {need}, not installed in this env")
    importlib.import_module(f"agentic_humanoids.{name}")


def test_package_comes_from_this_repo():
    from pathlib import Path

    assert Path(agentic_humanoids.__file__).resolve().parents[1].name == "src"
