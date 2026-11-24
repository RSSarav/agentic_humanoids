"""Temporarily cap the OpenBLAS thread count around the small IK solves (no extra dependency).

Why: the 130 solve does many small dense products/solves (a few hundred unknowns). On a loaded shared host, numpy's
multithreaded OpenBLAS thrashed: the IK unit tests took > 600 s with default threads vs 3.9 s with one thread (measured on
the GPU host, load average ~170). Callers (orchestrator, eval) run the IK in-process, so the cap is applied locally via the
``openblas_set_num_threads`` symbol of the OpenBLAS that numpy already loaded, and restored afterwards. If no OpenBLAS is
found (other BLAS, other OS) this is a no-op. The cap is process-wide while active (OpenBLAS has one global setting).

Example:
    >>> with limit_blas_threads(1) as n:
    ...     isinstance(n, (int, type(None)))
    True
"""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Iterator
from contextlib import contextmanager

__all__ = ["limit_blas_threads", "openblas_threads"]

_LOCK = threading.Lock()
_LIB: list = []  # [(get, set)] once resolved, [None] if unavailable
_SYMS = (("openblas_get_num_threads64_", "openblas_set_num_threads64_"),
         ("openblas_get_num_threads", "openblas_set_num_threads"),
         ("scipy_openblas_get_num_threads64_", "scipy_openblas_set_num_threads64_"))  # fmt: skip


def _resolve():
    if _LIB:
        return _LIB[0]
    import numpy  # noqa: F401  (make sure numpy's BLAS is loaded)

    paths: list[str] = []
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                p = line.split()[-1] if line.strip() else ""
                if "openblas" in p and ".so" in p and p not in paths:
                    paths.append(p)
    except OSError:
        pass
    found = None
    for p in paths:
        try:
            lib = ctypes.CDLL(p)
        except OSError:
            continue
        for g, s in _SYMS:
            if hasattr(lib, g) and hasattr(lib, s):
                get, set_ = getattr(lib, g), getattr(lib, s)
                get.restype, set_.argtypes = ctypes.c_int, [ctypes.c_int]
                found = (get, set_)
                break
        if found:
            break
    _LIB.append(found)
    return found


def openblas_threads() -> int | None:
    """Current OpenBLAS thread count, or None if numpy does not use a reachable OpenBLAS.

    Example:
        >>> n = openblas_threads(); n is None or n >= 1
        True
    """
    f = _resolve()
    return None if f is None else int(f[0]())


@contextmanager
def limit_blas_threads(n: int | None) -> Iterator[int | None]:
    """Cap OpenBLAS to ``n`` threads inside the block (``None``/``<= 0``: leave unchanged); yields the previous count.

    Example:
        >>> before = openblas_threads()
        >>> with limit_blas_threads(1):
        ...     openblas_threads() in (1, None)
        True
        >>> openblas_threads() == before
        True
    """
    f = _resolve() if n and n > 0 else None
    if f is None:
        yield None
        return
    with _LOCK:
        old = int(f[0]())
        f[1](int(n))
    try:
        yield old
    finally:
        with _LOCK:
            f[1](old)
