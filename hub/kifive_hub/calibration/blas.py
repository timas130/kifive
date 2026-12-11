"""Temporarily limit BLAS threads around large sparse least-squares solves.

``scipy.optimize.least_squares(tr_solver='lsmr')`` calls ``np.linalg.norm`` / dot products on long
vectors thousands of times. OpenBLAS multi-threads those calls; when the cores are busy (or the
process has a CPU quota below the visible core count, as in containers) each call costs
milliseconds of thread hand-off instead of microseconds. Measured here: the keypoint refinement
took 15 s with the default OpenBLAS threads and 1.9 s single-threaded, with identical results.

:func:`limit_blas_threads` uses ``threadpoolctl`` when it is installed; otherwise, on Linux, it
finds the OpenBLAS libraries already loaded into the process (``/proc/self/maps``) and calls
their ``*_set_num_threads`` entry points through ctypes. Elsewhere it does nothing. The setting
is process-global and restored on exit.
"""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

__all__ = ["limit_blas_threads"]

_SET_NAMES = ("scipy_openblas_set_num_threads64_", "scipy_openblas_set_num_threads", "openblas_set_num_threads64_",
              "openblas_set_num_threads")
_GET_NAMES = ("scipy_openblas_get_num_threads64_", "scipy_openblas_get_num_threads", "openblas_get_num_threads64_",
              "openblas_get_num_threads")
_lock = threading.Lock()
_depth = 0
_saved: list[tuple[object, int]] = []
_libs: list[tuple[object, object]] | None = None


def _openblas_entry_points() -> list[tuple[object, object]]:
    """``[(set_num_threads, get_num_threads), ...]`` of loaded OpenBLAS builds (Linux only)."""
    global _libs
    if _libs is not None:
        return _libs
    found: list[tuple[object, object]] = []
    maps = Path("/proc/self/maps")
    try:
        paths = sorted({line.split()[-1] for line in maps.read_text().splitlines()
                        if "openblas" in line.lower() and line.split()[-1].startswith("/")})
    except OSError:
        paths = []
    for p in paths:
        try:
            lib = ctypes.CDLL(p)
        except OSError:
            continue
        setter = next((getattr(lib, n) for n in _SET_NAMES if hasattr(lib, n)), None)
        getter = next((getattr(lib, n) for n in _GET_NAMES if hasattr(lib, n)), None)
        if setter is not None and getter is not None:
            setter.argtypes = [ctypes.c_int]
            setter.restype = None
            getter.restype = ctypes.c_int
            found.append((setter, getter))
    _libs = found
    return found


@contextmanager
def limit_blas_threads(n: int = 1) -> Iterator[None]:
    """Run the block with at most ``n`` BLAS threads (best effort, re-entrant)."""
    try:
        from threadpoolctl import threadpool_limits  # type: ignore[import-not-found]
    except ImportError:
        threadpool_limits = None
    if threadpool_limits is not None:
        with threadpool_limits(limits=n, user_api="blas"):
            yield
        return
    global _depth
    with _lock:
        if _depth == 0:
            _saved.clear()
            for setter, getter in _openblas_entry_points():
                try:
                    _saved.append((setter, int(getter())))
                    setter(int(n))
                except Exception:  # pragma: no cover - defensive: foreign library ABI
                    pass
        _depth += 1
    try:
        yield
    finally:
        with _lock:
            _depth -= 1
            if _depth == 0:
                for setter, old in _saved:
                    try:
                        setter(old)
                    except Exception:  # pragma: no cover
                        pass
                _saved.clear()
