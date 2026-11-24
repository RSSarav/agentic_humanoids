"""Verification-only loader of the teammate's original code (``submodules/humanoid_skill_execution``, read-only).

Used by ``tests/unit/test_perception_interop.py`` (parity checks, skipped when the submodule is absent) and by
``scripts/perception/eval_hse_interop.py`` (measures their ``RansacPlaneEstimator`` as written). **No runtime module
of ``agentic_humanoids.perception`` imports it**: the interop layer runs on the vendored copy ``interop.hse_schema``.

Their ``perception`` directory is a namespace package (no ``__init__.py``) with relative imports; it is loaded under
the private package name ``_hse_perception`` (no ``sys.path`` change, no clash with any other ``perception``), every
loaded file is checked to sit under the submodule path, no bytecode is written into the submodule
(``sys.dont_write_bytecode`` while loading), and the checked-out commit is read from the ``.git`` files (no git command) and
compared with the expected ``c14f5de`` (a mismatch warns).

Example:
    >>> import os
    >>> ref = load_reference() if os.path.isdir(default_path()) else None
    >>> ref is None or (ref.commit.startswith("c14f5de") and hasattr(ref.api, "TargetResult"))
    True
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import types
import warnings
from dataclasses import dataclass
from pathlib import Path

from agentic_humanoids.perception.interop.hse_schema import HSE_COMMIT

_PKG = "_hse_perception"


def repo_root() -> Path:
    """Repository root (``$AH_ROOT`` or four levels above this file).

    Example:
        >>> (repo_root() / "src" / "agentic_humanoids").is_dir()
        True
    """
    return Path(os.environ.get("AH_ROOT") or Path(__file__).resolve().parents[4])


def default_path() -> str:
    """Absolute path of the teammate submodule in this checkout.

    Example:
        >>> default_path().endswith(os.path.join("submodules", "humanoid_skill_execution"))
        True
    """
    return str(repo_root() / "submodules" / "humanoid_skill_execution")


def submodule_commit(path: str | os.PathLike) -> str | None:
    """Checked-out commit sha of a git checkout, read from its ``.git`` files (None if unknown).

    Example:
        >>> submodule_commit("/nonexistent") is None
        True
    """
    p = Path(path)
    git = p / ".git"
    if git.is_file():  # submodule: "gitdir: <relative path>"
        line = git.read_text().strip()
        if not line.startswith("gitdir:"):
            return None
        git = (p / line.split(":", 1)[1].strip()).resolve()
    head = git / "HEAD"
    if not head.is_file():
        return None
    ref = head.read_text().strip()
    if not ref.startswith("ref:"):
        return ref or None
    name = ref.split(":", 1)[1].strip()
    loose = git / name
    if loose.is_file():
        return loose.read_text().strip() or None
    packed = git / "packed-refs"
    if packed.is_file():
        for ln in packed.read_text().splitlines():
            if ln.endswith(" " + name):
                return ln.split()[0]
    return None


@dataclass(frozen=True)
class Reference:
    """Their loaded modules: ``api`` (``perception.api``), ``plane_fitting`` and ``g1_camera`` (``perception.skills``),
    plus the checkout ``path`` and ``commit``.

    Example:
        >>> Reference(types.SimpleNamespace(), None, None, "/x", "c14f5de").commit
        'c14f5de'
    """

    api: types.ModuleType
    plane_fitting: types.ModuleType | None
    g1_camera: types.ModuleType | None
    path: str
    commit: str | None


def _under(mod: types.ModuleType, root: Path) -> None:
    f = getattr(mod, "__file__", None)
    if f is None or root.resolve() not in Path(f).resolve().parents:
        raise ImportError(f"{mod.__name__} resolved to {f!r}, outside {root}")


def load_reference(path: str | os.PathLike | None = None, expect_commit: str = HSE_COMMIT) -> Reference:
    """Import their ``perception.api`` and ``perception.skills.{plane_fitting, g1_camera}`` from the submodule.

    Raises:
        FileNotFoundError: the submodule (or its ``perception/api/schema.py``) is missing.
        ImportError: a module resolved outside the submodule path.

    Example:
        >>> try:
        ...     load_reference("/nonexistent")
        ... except FileNotFoundError as e:
        ...     "humanoid_skill_execution" in str(e)
        True
    """
    root = Path(path or default_path())
    pkg_dir = root / "perception"
    if not (pkg_dir / "api" / "schema.py").is_file():
        raise FileNotFoundError(f"teammate API not found under {root} (submodule humanoid_skill_execution missing?)")
    commit = submodule_commit(root)
    if commit is not None and not commit.startswith(expect_commit):
        warnings.warn(f"humanoid_skill_execution is at {commit[:7]}, interop was written against {expect_commit}",
                      stacklevel=2)
    if _PKG not in sys.modules or Path(sys.modules[_PKG].__path__[0]).resolve() != pkg_dir.resolve():
        for k in [k for k in sys.modules if k == _PKG or k.startswith(_PKG + ".")]:
            del sys.modules[k]
        spec = importlib.util.spec_from_loader(_PKG, loader=None, is_package=True)
        pkg = importlib.util.module_from_spec(spec)
        pkg.__path__ = [str(pkg_dir)]
        sys.modules[_PKG] = pkg
    no_pyc = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # read-only checkout: never leave __pycache__ in it
    try:
        api = importlib.import_module(f"{_PKG}.api")
        _under(importlib.import_module(f"{_PKG}.api.schema"), root)
        _under(importlib.import_module(f"{_PKG}.api.interfaces"), root)
        mods = {}
        for name in ("plane_fitting", "g1_camera"):
            try:
                m = importlib.import_module(f"{_PKG}.skills.{name}")
                _under(m, root)
                mods[name] = m
            except ImportError:
                mods[name] = None
    finally:
        sys.dont_write_bytecode = no_pyc
    return Reference(api=api, plane_fitting=mods["plane_fitting"], g1_camera=mods["g1_camera"], path=str(root),
                     commit=commit)
