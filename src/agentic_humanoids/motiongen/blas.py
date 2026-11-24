"""Limit numpy's OpenBLAS thread pool around small dense solves (no threadpoolctl in our envs).

On a shared 80-core host numpy's bundled OpenBLAS starts 64 threads; the arm-IK post-pass (130) then spends about 6 s
per small ``numpy.linalg.solve`` (measured on the GPU host at load ~27) instead of milliseconds. :func:`limit_blas_threads`
sets the pool size through OpenBLAS' own C API (found in ``/proc/self/maps``) and restores it afterwards. If no OpenBLAS
is loaded (MKL, macOS, ...) it is a no-op.

Example:
    >>> import numpy as np
    >>> with limit_blas_threads(1) as n:
    ...     x = np.linalg.solve(np.eye(3), np.ones(3))
    >>> n in (None, 1), x.tolist()
    (True, [1.0, 1.0, 1.0])
"""

from __future__ import annotations

import ctypes
import re
from contextlib import contextmanager
from typing import Iterator

__all__ = ["limit_blas_threads", "blas_threads"]

_SET = ("openblas_set_num_threads64_", "openblas_set_num_threads", "scipy_openblas_set_num_threads64_")
_GET = ("openblas_get_num_threads64_", "openblas_get_num_threads", "scipy_openblas_get_num_threads64_")
_LIBS: list | None = None


def _libs() -> list:
    global _LIBS
    if _LIBS is None:
        import numpy  # noqa: F401 - make sure numpy's BLAS is loaded

        _LIBS = []
        try:
            maps = open("/proc/self/maps").read()
        except OSError:
            return _LIBS
        for path in sorted(set(re.findall(r"(/\S*openblas\S*\.so\S*)", maps))):
            try:
                lib = ctypes.CDLL(path)
            except OSError:
                continue
            get = next((getattr(lib, s) for s in _GET if hasattr(lib, s)), None)
            put = next((getattr(lib, s) for s in _SET if hasattr(lib, s)), None)
            if get is not None and put is not None:
                _LIBS.append((get, put))
    return _LIBS


def blas_threads() -> int | None:
    """Current OpenBLAS pool size (None when OpenBLAS is not loaded).

    Example:
        >>> n = blas_threads(); n is None or n >= 1
        True
    """
    libs = _libs()
    return int(libs[0][0]()) if libs else None


@contextmanager
def limit_blas_threads(n: int | None) -> Iterator[int | None]:
    """Temporarily set the OpenBLAS pool to ``n`` threads (``None`` = leave as is); yields the effective value.

    Example:
        >>> with limit_blas_threads(2) as n:
        ...     inside = blas_threads()
        >>> n in (None, 2), inside in (None, 2)
        (True, True)
    """
    libs = _libs() if n else []
    old = [int(g()) for g, _ in libs]
    try:
        for _, put in libs:
            put(int(n))
        yield (int(n) if libs else None)
    finally:
        for (_, put), o in zip(libs, old):
            put(o)
