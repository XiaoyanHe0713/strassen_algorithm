"""One-level fused FP64 Strassen and classical panel kernels on x86 with AVX2/FMA."""
import ctypes
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from numpy._core._multiarray_umath import __cpu_features__

_threads = 1
_panels = (64 * 96 + 96 * 64)


def set_kernel_threads(count):
    """Use at most this number of independent native row workers per product."""
    if int(count) != count or count < 1:
        raise ValueError("positive thread count required")
    global _threads
    _threads = int(count)


@lru_cache(maxsize=1)
def _native():
    if not (__cpu_features__.get("AVX2") and __cpu_features__.get("FMA3")):
        raise RuntimeError("the packed CPU kernel requires AVX2 and FMA")
    filename = {"win32": "packed.dll", "darwin": "libpacked.dylib"}.get(sys.platform,"libpacked.so")
    dll = ctypes.CDLL(str(Path(__file__).parent / "native" / "_build" / filename))
    dll.packed_product.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int]*6 + [ctypes.c_void_p]
    dll.packed_product.restype = None
    if dll.panel_doubles() != _panels:
        raise RuntimeError("build the matching packed.c")
    return dll


@lru_cache(maxsize=None)
def _workers(count):
    return ThreadPoolExecutor(max_workers=count)


def describe_backend():
    _native()
    return "C11 AVX2/FMA, fused panel packing and output updates, 4x8 kernel"


def rank7_workspace(m, k, n):
    """Packed A/B panels in bytes, excluding result and caller layout conversions."""
    return 8 * _panels * min(_threads, (m // 2 + 3) // 4)


def _product(a, b, strassen):
    if a.dtype != np.float64 or b.dtype != np.float64 or a.ndim != 2 or b.ndim != 2:
        raise TypeError("rank kernels require binary64 matrices")
    m, k = a.shape
    n = b.shape[1]
    if k != b.shape[0] or min(m,k,n) < 1 or max(m,k,n) >= 2**31:
        raise ValueError("incompatible shapes or dimensions outside int32")
    if strassen and (m % 2 or k % 2 or n % 2):
        raise ValueError("one-level rank seven requires even m, k and n")
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    c = np.empty((m,n))
    lib = _native()
    rows = m//2 if strassen else m
    tiles = (rows+3)//4
    count = min(_threads, tiles)
    panels = np.empty((count, _panels))

    def run(worker):
        first = 4 * (worker * tiles // count)
        last = min(4 * ((worker+1) * tiles // count), rows)
        lib.packed_product(a.ctypes.data,b.ctypes.data,c.ctypes.data,
                           m,k,n,int(strassen),first,last,panels[worker].ctypes.data)

    if count == 1:
        run(0)
    else:
        list(_workers(count).map(run, range(count)))
    return c


def rank7(a, b):
    return _product(a, b, True)


def packed_classical(a, b):
    return _product(a, b, False)
