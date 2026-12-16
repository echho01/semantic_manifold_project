"""Matched hard decisions for critical-edge and named-pair objectives."""
from transfer_blocks import RTD, RESNET, MOBILE, np, rtd, ct, sys, data, solve, cdist, norm, split, threadpool_limits, write
from costs import closure

def controls(tag,z,n):
    book=z['fit'][:64]
    pairs=np.triu_indices(n,1)
    for i,q in enumerate(z['test'][:2048].reshape(-1,n,z['test'].shape[1])):
        a=norm(cdist(q,q))
        level=closure(a)[pairs].clip(max=1)
        rng=np.random.default_rng(20261216+i)
        noise=rng.normal(size=(16,n,6))
        power=rng.exponential(size=(16,n,1))
        base=cdist(q,book,'sqeuclidean').min(1).mean()
        for method in ('edge','pair'):
            idx,count=solve(q,book,method)
            for ch,g,db in [('clean',1.,None),('awgn5',1.,5),('rayleigh10',power,10)]:
                ids=idx[None,:] if db is None else idx ^ ((noise < -np.sqrt(2*g*10**(db/10)))@2**np.arange(6))
                obs=[]
                for j in ids:
                    r=book[j]
                    b=norm(cdist(r,r))
                    error=np.abs(level-closure(b)[pairs].clip(max=1)).mean()
                    obs.append(dict(**split(a,b,64),error=error,D=((q-r)**2).sum()/n))
                if db is None:
                    assert obs[0]['D']<=1.1*base+1.e-9
                yield dict(tag=tag,n=n,block=i,method=method,channel=ch,evaluations=count,
                           **{k:np.mean([v[k] for v in obs]) for k in obs[0]})

if __name__=='__main__':
    lib=ct.CDLL(str(RTD/('wide.dll' if sys.platform=='win32' else 'wide.so')))
    lib.pairs.argtypes=rtd.lib.pairs.argtypes
    lib.pairs.restype=ct.c_int
    rtd.lib=lib
    rows=[]
    with threadpool_limits(2):
        for model in (RESNET,MOBILE):
            tag,x,z=data(model)
            for n in (16,64):
                rows.extend(controls(tag,z,n))
                print(tag,n,len(rows),flush=True)
                write(RTD/'edge_pair.csv',rows)
