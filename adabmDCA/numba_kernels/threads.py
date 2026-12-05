"""Threading policy for the optional Numba CPU kernels."""

from __future__ import annotations

import sys
from functools import cache, wraps

import numba
import torch


@cache
def _supports_parallel_kernels() -> bool:
    try:
        return numba.threading_layer() in ("tbb", "omp")
    except ValueError:
        pass  # Numba has not initialized its threading layer.

    layer = numba.config.THREADING_LAYER.lower()
    if layer == "workqueue":
        return False
    # On macOS initializing a second OpenMP runtime beside PyTorch's can
    # abort the process. TBB and Numba's TBB-only "safe" policy avoid it.
    if sys.platform == "darwin" and layer not in ("tbb", "safe"):
        return False

    # Querying the thread count initializes Numba's selected layer without
    # running a parallel kernel or changing the application's configuration.
    try:
        numba.get_num_threads()
    except ValueError:
        # A requested parallel runtime may be unavailable.
        return False
    return numba.threading_layer() in ("tbb", "omp")


def kernel_jit(*, fastmath: bool = False):
    """Compile a chain kernel for the threading layer selected by Numba."""
    def decorate(function):
        parallel = numba.njit(cache=True, fastmath=fastmath, parallel=True)(function)
        # Numba's disk cache can share entries for serial and parallel versions
        # of the same function. Keep serial kernels out of that cache.
        serial = numba.njit(fastmath=fastmath)(function)

        @wraps(function)
        def call(*args, **kwargs):
            kernel = parallel if _supports_parallel_kernels() else serial
            return kernel(*args, **kwargs)

        return call

    return decorate


def set_kernel_threads() -> int:
    """Match the PyTorch thread count up to Numba's pool size."""
    if not _supports_parallel_kernels():
        return 1
    threads = max(1, min(torch.get_num_threads(), numba.config.NUMBA_NUM_THREADS))
    numba.set_num_threads(threads)
    return threads
