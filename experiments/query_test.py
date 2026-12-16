"""Independent task audit: integrated disagreement of named connectivity queries."""
from cifar_controls import data, RESNET, MOBILE, threadpool_limits, np, cdist, solve, norm, RTD, write
from costs import closure

def run(tag,z,n):
    book=z['fit'][:64]
    for i,q in enumerate(z['test'][:2048].reshape(-1,n,z['test'].shape[1])):
        pairs=np.triu_indices(n,1)
        a=closure(norm(cdist(q,q)))[pairs].clip(max=1)
        rng=np.random.default_rng(20261216+i)
        noise=rng.normal(size=(16,n,6))
        power=rng.exponential(size=(16,n,1))
        for method in (('nearest','stress','merge','cone') if n==16 else ('nearest','stress','merge')):
            idx,count=solve(q,book,method)
            for ch,g,db in [('clean',1.,None),('awgn5',1.,5),('rayleigh10',power,10)]:
                ids=idx[None,:] if db is None else idx ^ ((noise < -np.sqrt(2*g*10**(db/10)))@2**np.arange(6))
                b=np.stack([closure(norm(cdist(book[j],book[j])))[pairs].clip(max=1) for j in ids])
                yield dict(tag=tag,block=i,n=n,method=method,channel=ch,error=abs(a-b).mean(),
                           early=np.maximum(a-b,0).mean(),late=np.maximum(b-a,0).mean(),
                           D=np.sum((q[None]-book[ids])**2,axis=2).mean())
if __name__=='__main__':
    rows=[]
    with threadpool_limits(2):
        for model in (RESNET,MOBILE):
            tag,x,z=data(model)
            for n in [16,64]:
                rows.extend(run(tag,z,n))
    write(RTD/'query_test.csv',rows)
