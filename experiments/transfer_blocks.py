"""Budget ablation and out-of-block test. Compile wide.dll/so as in wide.py first."""
from cifar_controls import data, RESNET, MOBILE, threadpool_limits, np, cdist, solve, norm, split, RTD, write
import ctypes as ct
import sys
import rtd

def work(tag,z):
    book=z['fit'][:64]
    for method in ('nearest','stress','merge','cone'):
        for cap in ([1.] if method=='nearest' else [1.025,1.05,1.10,1.20]):
            for i,q in enumerate(z['test'][:2048].reshape(32,64,-1)):
                ix=np.concatenate([solve(b,book,method,cap)[0] for b in np.split(q,4)])
                r=book[ix]
                for n in [16,64]:
                    blocks=[split(norm(cdist(a,a)),norm(cdist(b,b)),64)
                            for a,b in zip(np.split(q,64//n),np.split(r,64//n))]
                    yield dict(tag=tag,method=method,cap=cap,n=n,block=i,D=((q-r)**2).sum()/64,
                               **{k:np.mean([b[k] for b in blocks]) for k in blocks[0]})

if __name__=='__main__':
    lib=ct.CDLL(str(RTD/('wide.dll' if sys.platform=='win32' else 'wide.so')))
    lib.pairs.argtypes=rtd.lib.pairs.argtypes
    lib.pairs.restype=ct.c_int
    rtd.lib=lib
    rows=[]
    with threadpool_limits(2):
        for model in (RESNET,MOBILE):
            tag,x,z=data(model)
            rows.extend(work(tag,z))
            for method in ('nearest','stress','merge','cone'):
                print(tag,method,[(n,np.mean([r['T'] for r in rows if r['tag']==tag and r['method']==method and r['n']==n and r['cap'] in (1.,1.1)])) for n in (16,64)],flush=True)
    write(RTD/'transfer.csv',rows)
