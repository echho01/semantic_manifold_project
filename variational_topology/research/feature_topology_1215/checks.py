"""Independent checks of gradients, link, query computation and H0 comparison bounds."""
from itertools import combinations
import numpy as np
import torch as t
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from costs import profiles, closure, channel
from train import tree, distance, objective

rng = np.random.default_rng(1215)
x = rng.normal(size=(15,4))
z = rng.normal(size=(5,4))
p = profiles(z,x)
for i,row in enumerate(z):
    u = np.vstack([x,row])
    d = cdist(u,u)
    for r in np.unique(d):
        _,c = connected_components(d<=r,directed=False)
        assert np.array_equal(c[:-1]==c[-1],p[i]<=r)
print('Connectivity matched at every distinct threshold for 5 augmented graphs.')

for arm in ('topoae','dense','lite'):
    va = t.tensor(x)
    vb = t.tensor(rng.normal(size=(15,3)),requires_grad=True)
    direction = t.tensor(rng.normal(size=(15,3)))
    def fn(v):
        return objective(distance(va),distance(v),arm)
    g = (t.autograd.grad(fn(vb),vb)[0]*direction).sum().item()
    h = 1.e-6
    fd = ((fn(vb.detach()+direction*h)-fn(vb.detach()-direction*h))/(2*h)).item()
    assert abs(fd-g)<1.e-6
    print('Gradient',arm,g,fd)

for db in [0,5,10,15]:
    for ch in ['awgn','rayleigh']:
        mat = channel(ch,db)
        ber = mat[0,1::2].sum()
        snr = 10**(db/10)
        expect = ndtr(-np.sqrt(2*snr)) if ch=='awgn' else (1-np.sqrt(snr/(1+snr)))/2
        assert np.max(abs(mat-mat.T))<1.e-12 and abs(ber-expect)<1.e-10
print('8 BPSK transition matrices matched analytic single-bit error rates.')


def compare(a,b):
    n = len(a)
    def s(d):
        return d.ravel()[tree(d)].sum()
    lite = (.5*(s(a)+s(b))-s(np.minimum(a,b)))/(n-1)
    merge = abs(closure(a)-closure(b)).sum()/(n*(n-1))
    assert 4*lite/n-1.e-10 <= merge <= 4*(n*n//4)*lite/n+1.e-10
    return lite,merge


for n in range(2,20):
    for j in range(20):
        mats = []
        for _ in range(2):
            x = rng.integers(0,7,(n,n))
            mats.append(np.triu(x,1)+np.triu(x,1).T)
        compare(*mats)
print('360 weighted graph pairs including ties and zero edges passed the two-sided bound.')

n = 64
for k in [1,32]:
    # Two compact clusters, changing only their separation by translation.
    v = np.r_[np.linspace(0,.01,k),np.linspace(1,1.01,n-k)]
    w = v.copy()
    w[k:] += .2
    a,b = [abs(u[:,None]-u[None,:]) for u in [v,w]]
    lite,merge = compare(a,b)
    edge = ((a-b).ravel()[np.r_[tree(a),tree(b)]]**2).mean()
    assert np.isclose(merge,.2*k*(n-k)/(n*(n-1)/2))
    print('Unscaled example',k,n-k,'TopoAE',edge,'RTDL',lite,'pair integral',merge)
