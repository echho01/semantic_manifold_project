"""Directly match 64-point reception using the spanning-tree surrogate."""
from transfer_blocks import *
def evaluate(tag,z):
    book=z['fit'][:64]
    for i,q in enumerate(z['test'][:2048].reshape(32,64,-1)):
        a=norm(cdist(q,q))
        rng=np.random.default_rng(20261216+i)
        noise=rng.normal(size=(16,64,6))
        power=rng.exponential(size=(16,64,1))
        for method in ('nearest','stress','merge'):
            idx,count=solve(q,book,method,1.10)
            for ch,g,db in [('clean',1.,None),('awgn5',1.,5),('rayleigh10',power,10)]:
                indices=idx[None,:] if db is None else idx ^ ((noise < -np.sqrt(2*g*10**(db/10)))@2**np.arange(6))
                vals=[]
                for j in indices:
                    r=book[j]
                    vals.append(dict(**split(a,norm(cdist(r,r)),64),D=((q-r)**2).sum()/64,used=len(np.unique(j))))
                yield dict(tag=tag,block=i,method=method,channel=ch,evaluations=count,
                           **{k:np.mean([v[k] for v in vals]) for k in vals[0]})

if __name__=='__main__':
    lib=ct.CDLL(str(RTD/('wide.dll' if sys.platform=='win32' else 'wide.so')))
    lib.pairs.argtypes=rtd.lib.pairs.argtypes
    lib.pairs.restype=ct.c_int
    rtd.lib=lib
    rows=[]
    with threadpool_limits(2):
        for model in (RESNET,MOBILE):
            tag,x,z=data(model)
            rows.extend(evaluate(tag,z))
            for method in ('nearest','stress','merge'):
                print(tag,method,[(ch,np.mean([r['T'] for r in rows if r['tag']==tag and r['method']==method and r['channel']==ch])) for ch in ('clean','awgn5','rayleigh10')],flush=True)
    write(RTD/'matched64.csv',rows)
