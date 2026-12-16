"""Exploratory sensitivity: change only the auxiliary AE batch from 16 to 64."""
import sys,ctypes as ct,subprocess,copy,time
import numpy as np
import torch as t
from torch import nn
import rtd
from learn import HERE,SEEDS,TAGS,SYN,CACHE,init,make,network,loss


def build():
    # Width 64 is only enabled for degree 1. No change to reduction.
    cpp=(HERE/'cone.cpp').read_text().replace('choose[40]','choose[66]').replace('n>36','n>64 || (n>36 && md>1)')
    win=sys.platform=='win32'
    path=HERE/('wide.dll' if win else 'wide.so')
    subprocess.run(['g++','-O3','-std=c++17','-shared','-static' if win else '-fPIC',
                    '-x','c++','-','-o',path.name],cwd=HERE,input=cpp,text=True,check=True)
    lib=ct.CDLL(str(path))
    lib.pairs.argtypes=rtd.lib.pairs.argtypes
    lib.pairs.restype=ct.c_int
    rtd.lib=lib
    from scale64 import raw
    for j in range(3):
        rng=np.random.default_rng(j)
        a,b=[rtd.distances(rng.normal(size=(64,8))) for _ in range(2)]
        assert np.allclose(rtd.rtd(a,b,1),.5*(raw(a,b)+raw(b,a)),atol=1.e-9)


def run(tag,seed,x,z):
    path=CACHE/f'{tag}_{seed}_ae64.pt'
    if path.exists():return
    ck=init(tag,seed,x)
    base=((x-ck['center'])@ck['basis'])*ck['factor']
    steps=3000 if tag in TAGS else 1200
    t.manual_seed(seed)
    net=network(x.shape[1],base.shape[1],x.device)
    dec=nn.Sequential(nn.Linear(base.shape[1],128),nn.GELU(),nn.Linear(128,z.shape[1])).to(x.device)
    opt=t.optim.Adam(list(net.parameters())+list(dec.parameters()),lr=.002)
    rng=np.random.default_rng(seed)
    idx=t.as_tensor(rng.integers(len(x),size=(steps,64)),device=x.device)
    groups=t.as_tensor(np.stack([rng.choice(len(x),64,replace=False) for _ in range(300)]),device=x.device)
    trace=[]
    tic=time.time()
    for j,batch in enumerate(idx):
        rec=.5*(dec(base[batch]+net(x[batch]))-z[batch]).square().sum(1).mean()
        reg=rec.new_zeros(())
        if j>=steps-300:
            g=groups[j-steps+300]
            reg=loss(z[g],base[g]+net(x[g]),1)[0]
        obj=rec+.1*reg
        opt.zero_grad(set_to_none=True)
        obj.backward()
        opt.step()
        trace.append(t.stack([rec.detach(),reg.detach()]))
    v=t.stack(trace).cpu().numpy()
    prev=np.array(t.load(CACHE/f'{tag}_{seed}_ae.pt',weights_only=True,map_location='cpu')['trace'])
    err=abs(prev[:-300,0]-v[:-300,0]).max()
    assert np.isfinite(v).all() and err<.0001,err
    t.save(dict(residual=net.cpu().state_dict(),decoder=dec.cpu().state_dict(),trace=v.tolist(),warm_error=float(err)),path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)
    print(tag,seed,'warm error',err,'time',round(time.time()-tic,1),flush=True)


if __name__=='__main__':
    real='--real' in sys.argv
    build()
    t.set_num_threads(1)
    if real:
        t.cuda.set_per_process_memory_fraction(.012)
        t.backends.cuda.matmul.allow_tf32=False
    for tag in TAGS if real else SYN:
        data=make(tag)
        x,z=[t.from_numpy(data[k]).to('cuda' if real else 'cpu') for k in ('fit','fit_z')]
        for seed in SEEDS:run(tag,seed,x,z)
