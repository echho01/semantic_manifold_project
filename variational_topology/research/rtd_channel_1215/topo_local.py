"""Local loader for the cone persistence library (macOS build)."""
from pathlib import Path
import ctypes as ct
import numpy as np

HERE = Path(__file__).resolve().parent
_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    for name in ('cone_mac.so', 'cone.so', 'cone.dll'):
        p = HERE / name
        if p.exists():
            _lib = ct.CDLL(str(p))
            break
    else:
        raise FileNotFoundError('no cone library in %s' % HERE)
    _lib.pairs.argtypes = [ct.c_int] * 3 + [ct.c_void_p, ct.c_void_p, ct.c_int]
    _lib.pairs.restype = ct.c_int
    return _lib


def pairing(weights, degree, ordinary=False):
    lib = _load()
    w = np.ascontiguousarray(weights, dtype=np.float64)
    n = w.shape[-1]
    assert w.shape == (2, n, n) and np.isfinite(w).all()
    out = np.empty((max(64, n ** degree * 3), 3), np.int32)
    k = lib.pairs(n, degree, int(ordinary), w.ctypes.data, out.ctypes.data, len(out))
    if k < 0:
        raise ValueError((k, n, degree))
    return out[:k].astype(np.int64)


def bars(a, b=None, degree=3):
    w = np.stack([a if b is None else np.minimum(a, b), a])
    p = pairing(w, degree, b is None)
    return [w.ravel()[p[p[:, 0] == k, 1:]] for k in range(1, degree + 1)]


def lengths(a, b, degree):
    return np.array([(x[:, 1] - x[:, 0]).sum() for x in bars(a, b, degree)])


def rtd(a, b, degree=3):
    return (lengths(a, b, degree) + lengths(b, a, degree)) * .5


def norm(d):
    q = np.quantile(d, .9)
    return d / q if q > 0 else d
