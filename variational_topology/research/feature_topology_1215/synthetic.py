"""Local simulation. Same features for all three optimizer seeds."""
import json
import platform
import numpy as np
import scipy
import torch as t
from train import ROOT, SEEDS, fit

TAGS = ('moons','bridge')
OUT = ROOT/'local_cache'


def make(tag):
    rng = np.random.default_rng(1215)
    n = 8192
    side = rng.integers(2,size=n)
    if tag == 'moons':
        theta = rng.uniform(0,np.pi,n)
        z = np.column_stack((np.where(side,1-np.cos(theta),np.cos(theta)),
                             np.where(side,.5-np.sin(theta),np.sin(theta))))
        z += .035*rng.normal(size=z.shape)
    else:
        z = rng.normal(size=(n,2))*.24
        z[:,0] += 2*side-1
        mask = rng.random(n)<.12
        z[mask,0] = rng.uniform(-1,1,mask.sum())
        z[mask,1] *= .15
    noise = .42*rng.normal(size=(n,24))
    # The input retains two informative coordinates among nonlinear and nuisance channels.
    u,v = z.T
    x = np.column_stack((u,.65*v,np.sin(3*u),np.cos(3*u),np.sin(4*v),np.cos(4*v),
                         u*v,u**2,noise))
    x = (x@np.linalg.qr(rng.normal(size=(32,32)))[0]).astype('f')
    return {k:a[s] for s,part in [(slice(4096),'fit'),(slice(4096,5120),'val'),(slice(5120,None),'test')]
            for k,a in [(part,x),(part+'_z',z.astype('f'))]}


def base(x):
    center = x.mean(0)
    xc = x-center
    basis = t.linalg.svd(xc,full_matrices=False).Vh[:4].T
    return dict(center=center,basis=basis,factor=xc.norm()/(xc@basis).norm())


if __name__ == '__main__':
    t.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    versions = dict(python=platform.python_version(),torch=t.__version__,scipy=scipy.__version__,numpy=np.__version__)
    (ROOT/'local_versions.json').write_text(json.dumps(versions,indent=2))
    for tag in TAGS:
        data = make(tag)
        x,z = [t.from_numpy(data[k]) for k in ('fit','fit_z')]
        for seed in SEEDS:
            fit(tag,seed,x,z,base(x),1200,OUT)
