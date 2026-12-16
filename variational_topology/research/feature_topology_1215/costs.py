"""Single-linkage landmark tasks and exact conditional channel expectations."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from scipy.integrate import quad


def closure(d):
    m = d.copy()
    for k in range(len(m)):
        np.minimum(m,np.maximum(m[:,k,None],m[None,k,:]),out=m)
    return m


def profiles(z, landmarks):
    # Only the query point and the landmark graph participate in each query.
    tree_metric = closure(cdist(landmarks,landmarks))
    def block(x):
        return np.maximum(cdist(x,landmarks)[:,:,None],tree_metric[None,:,:]).min(axis=1)
    return np.concatenate([block(z[i:i+256]) for i in range(0,len(z),256)])


def costs(z,fit,offset=64):
    anchors = fit[:64]
    landmarks = fit[offset:offset+64]
    # Uniform threshold in [0,T], a fit-only global upper bound for fit distances.
    T = 2*np.linalg.norm(fit.astype(float),axis=1).max()
    prof = np.minimum(profiles(np.vstack([anchors,z]),landmarks)/T,1.)
    return cdist(z,anchors,'sqeuclidean'), cdist(prof[64:],prof[:64],'cityblock')/64


def channel(name,db):
    if name == 'clean':
        return np.eye(64)
    d = np.array([[(i^j).bit_count() for i in range(64)] for j in range(64)])
    def prob(x,k):
        p = ndtr(-np.sqrt(2*10**(db/10)*x))
        return p**k*(1-p)**(6-k)
    v = np.array([prob(1,k) if name=='awgn' else
                  quad(lambda x:np.exp(-x)*prob(x,k),0,np.inf,epsabs=1.e-14)[0] for k in range(7)])
    assert np.allclose(v[d].sum(axis=1),1,rtol=0,atol=1.e-10)
    return v[d]
