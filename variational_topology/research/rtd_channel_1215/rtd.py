"""Paired point clouds, normalized exact R-Cross-Barcodes, positive ordinary bars."""
from pathlib import Path
import sys, ctypes as ct
import numpy as np
from scipy.spatial.distance import cdist

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'feature_topology_1215'
sys.path.insert(0,str(OLD))
lib=ct.CDLL(str(HERE/('cone.dll' if sys.platform=='win32' else 'cone.so')))
lib.pairs.argtypes=[ct.c_int]*3+[ct.c_void_p,ct.c_void_p,ct.c_int]
lib.pairs.restype=ct.c_int


def pairing(weights,degree,ordinary=False):
    w=np.ascontiguousarray(weights,dtype=np.float64)
    n=w.shape[-1]
    assert w.shape==(2,n,n) and np.isfinite(w).all()
    out=np.empty((max(64,n**degree*3),3),np.int32)
    k=lib.pairs(n,degree,int(ordinary),w.ctypes.data,out.ctypes.data,len(out))
    if k<0:
        raise ValueError((k,n,degree))
    return out[:k].astype(np.int64)


def bars(a,b=None,degree=3):
    w=np.stack([a if b is None else np.minimum(a,b),a])
    p=pairing(w,degree,b is None)
    return [w.ravel()[p[p[:,0]==k,1:]] for k in range(1,degree+1)]


def lengths(a,b,degree):
    return np.array([(x[:,1]-x[:,0]).sum() for x in bars(a,b,degree)])


def rtd(a,b,degree=3):
    return (lengths(a,b,degree)+lengths(b,a,degree))*.5


def distances(x):
    d=cdist(x,x)
    q=np.quantile(d,.9)
    return d/q if q>0 else d


def norm(x):
    import torch as t
    d=t.cdist(x,x,compute_mode='donot_use_mm_for_euclid_dist')
    return d/d.quantile(.9).clamp_min(1e-10)


def loss(x,y,degree):
    import torch as t
    a,b=norm(x),norm(y)
    c=t.minimum(a,b)
    mats=t.stack([t.stack([c,a]),t.stack([c,b])])
    # d(length)/d(endpoint) = +1 for death and -1 for birth.
    arrays=mats.detach().cpu().double().numpy()
    coef=np.zeros((degree,2,2*a.numel()),dtype=np.float64)
    for i,w in enumerate(arrays):
        p=pairing(w,degree)
        np.add.at(coef[:,i],(p[:,0]-1,p[:,2]),.5)
        np.add.at(coef[:,i],(p[:,0]-1,p[:,1]),-.5)
    return t.as_tensor(coef.reshape(degree,-1),device=y.device,dtype=y.dtype)@mats.flatten()
