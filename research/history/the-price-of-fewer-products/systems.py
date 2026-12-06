"""Prepared float64 streamed multiplier. Build native/build.py before use."""
import ctypes as ct
from functools import lru_cache
import math
from operator import index
import os
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_info
from schemes import SCHEMES


class Descriptor(ct.Structure):
    _fields_ = [(key, ct.c_int) for key in ("p","q","r","rank")] + [
        (key, ct.c_void_p) for key in ("u","v","w")]


@lru_cache(None)
def _descriptor(code):
    scheme = SCHEMES[code]
    groups = []
    for coef in (scheme.U, scheme.V, scheme.W):
        rows, rank = coef.shape
        if rows >= 255 or not np.isin(coef, (-1, 0, 1)).all():
            raise ValueError("native format requires signed-unit forms with <255 rows")
        group = np.zeros((rank, rows+1), dtype=np.int32)
        seen = set()
        for t in range(rank):
            terms = np.flatnonzero(coef[:, t])
            group[t, 0] = len(terms)
            for j, row in enumerate(terms, 1):
                first = coef is scheme.W and row not in seen
                group[t, j] = (1+row+256*first) * coef[row, t]
                seen.add(row)
        groups.append(group)
    return Descriptor(*scheme.dims, scheme.rank, *(g.ctypes.data for g in groups)), groups


@lru_cache(None)
def _runtime():
    names = {"win32": "stream.dll", "darwin": "libstream.dylib"}
    name = names.get(sys.platform, "libstream.so")
    filename = os.environ.get("STREAM_DLL", str(Path(__file__).with_name("native") / "_build" / name))
    library = ct.CDLL(filename)
    stream = library.stream_word
    p, i = ct.c_void_p, ct.c_int
    stream.argtypes = [p, i, p, p, p, i, i, i, p, p, i]
    stream.restype = None
    # Explicit suffixes distinguish integer widths. An unsuffixed symbol in
    # a known 64-bit-only build is not assumed to accept 32-bit dimensions.
    for pool in threadpool_info():
        if pool.get("internal_api") != "openblas":
            continue
        blas = ct.CDLL(pool["filepath"])
        symbols = [("scipy_cblas_dgemm64_",1), ("cblas_dgemm64_",1),
                   ("cblas_dgemm_64",1), ("scipy_cblas_dgemm",0), ("cblas_dgemm",0)]
        for name, wide in symbols:
            if not wide and "openblas64" in Path(pool["filepath"]).name.lower():
                continue
            fn = getattr(blas, name, None)
            if fn is not None:
                return stream, ct.cast(fn,p).value, wide, name, library, blas
    raise RuntimeError("An OpenBLAS-backed NumPy with a recognized CBLAS DGEMM symbol is required")


def arena_elements(shape, word):
    """Reservation in doubles including the child product for every active level."""
    m,k,n = map(index, shape)
    amount = 0
    for code in word:
        p,q,r = SCHEMES[code].dims
        m,k,n = m//p,k//q,n//r
        amount += m*k+k*n+m*n
    return amount


class Runner:
    """Bind C-contiguous binary64 input/output arrays and allocate once.

    run() returns the same output object each call. Changed input values are
    observed. For a padded plan run() copies the input interiors into persistent
    zero-fringed buffers and copies the output interior to a contiguous result.
    Assign a new Runner for different arrays, shapes or schedules.
    """
    def __init__(self, a, b, word=(), out=None):
        if any(not isinstance(x, np.ndarray) or x.ndim != 2 or
               x.dtype != np.float64 or not x.flags.c_contiguous for x in (a,b)):
            raise TypeError("native inputs must be C-contiguous float64 matrices")
        if a.shape[1] != b.shape[0] or min(*a.shape,*b.shape) < 1:
            raise ValueError("native inputs must have compatible positive dimensions")
        self.word = tuple(word)
        self.a,self.b = a,b
        shape = (a.shape[0],a.shape[1],b.shape[1])
        dims = [SCHEMES[s].dims for s in self.word]
        multiple = [math.prod(d[i] for d in dims) for i in range(3)]
        self.padded = tuple((x+d-1)//d*d for x,d in zip(shape,multiple))
        m,k,n = self.padded
        if max(self.padded) >= 2**31:
            raise OverflowError("native dimensions must fit a signed 32-bit integer")
        self.c = out if out is not None else np.empty((shape[0],shape[2]))
        if (self.c.shape != (shape[0],shape[2]) or self.c.dtype != np.float64 or
            not self.c.flags.c_contiguous or not self.c.flags.writeable or
            np.shares_memory(a,self.c) or np.shares_memory(b,self.c)):
            raise ValueError("out must be a separate writable contiguous float64 result")
        self.ap = a if a.shape == (m,k) else np.zeros((m,k))
        self.bp = b if b.shape == (k,n) else np.zeros((k,n))
        self.cp = self.c if self.c.shape == (m,n) else np.empty((m,n))
        self.arena = np.empty(arena_elements(self.padded,self.word))
        self.padding_bytes = sum(x.nbytes for x,y in [(self.ap,a),(self.bp,b),(self.cp,self.c)] if x is not y)
        desc = (Descriptor * len(self.word))(*(_descriptor(s)[0] for s in self.word))
        self.stream, blas, wide, self.symbol, *_ = _runtime()
        self.args = (desc,len(desc),self.ap.ctypes.data,self.bp.ctypes.data,self.cp.ctypes.data,
                     m,k,n,self.arena.ctypes.data,blas,wide)

    def run(self):
        if self.ap is not self.a:
            self.ap[:self.a.shape[0],:self.a.shape[1]] = self.a
        if self.bp is not self.b:
            self.bp[:self.b.shape[0],:self.b.shape[1]] = self.b
        self.stream(*self.args)
        if self.cp is not self.c:
            self.c[...] = self.cp[:self.c.shape[0],:self.c.shape[1]]
        return self.c
