"""Paired R-Cross-Barcodes and ordinary H1/H2 on actual hard received features."""
from rtd import HERE,rtd,distances
import numpy as np
import csv,time,sys
from functools import lru_cache
from multiprocessing import Pool
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import gudhi
try:
    from gudhi import _ripser_ext as rip
except ImportError:
    from gudhi import _ripser as rip

DATA=HERE/'packets'
OUT=HERE/'blocks'
conditions=[('latent',-2),('clean',-1)]+[(ch,db) for ch in ('awgn','rayleigh') for db in (0,5,10,15)]


def wasser(a,b):
    # 1-Wasserstein, L-infinity ground distance, unlimited copies of the diagonal.
    da=(a[:,1]-a[:,0])/2
    db=(b[:,1]-b[:,0])/2
    if not len(da) or not len(db):
        return da.sum()+db.sum()
    extra=cdist(a,b,'chebyshev')-da[:,None]-db[None,:]
    discount=np.minimum(extra,0)
    ii,jj=linear_sum_assignment(discount)
    return max(0.,da.sum()+db.sum()+discount[ii,jj].sum())


def persistence(d):
    if len(d)<3:
        return [np.empty((0,2))]*2
    out=rip._full(np.ascontiguousarray(d,dtype='d'),2,float(d.max()+1),2)[1:3]
    return [x.reshape(-1,2) for x in out]+[np.empty((0,2))]*(2-len(out))


@lru_cache(maxsize=4)
def source(tag):
    data=np.load(DATA/(tag+'.npz'))
    src=data['src'].reshape(-1,64,data['src'].shape[1])
    aa=data['anchors']
    def row(s):
        d=cdist(s,s)
        q=np.quantile(d,.9)
        return distances(s[:16]),q,persistence(d/q)
    return [row(s) for s in src],cdist(aa,aa)


def task(path):
    target=OUT/(path.stem+'.csv')
    if target.exists():
        return
    tag,seed,arm=path.stem.rsplit('_',2)
    if arm=='ctrl':
        tag,seed,_,_=path.stem.rsplit('_',3)
        arm='sem_ctrl'
    inputs,book=source(tag)
    dat=np.load(path)
    blocks=dat['rx'].reshape(9,-1,64)
    latent=dat['h'].reshape(-1,64,dat['h'].shape[1])
    rows=[]
    for j,(ch,db) in enumerate(conditions):
        for k,(a,q,pd) in enumerate(inputs):
            if not j:
                v=latent[k]
                b=distances(v[:16])
                received=persistence(distances(v))
                distinct=64
            else:
                ids=blocks[j-1,k]
                u=np.unique(ids)
                # Collapse zero-distance duplicates only for ordinary positive bars.
                received=persistence(book[np.ix_(u,u)]/q)
                d=book[np.ix_(ids[:16],ids[:16])]
                scale=np.quantile(d,.9)
                b=d/scale if scale else d
                distinct=len(u)
            cross=rtd(a,b)
            row=dict(tag=tag,seed=seed,arm=arm,ch=ch,db=db,block=k,distinct=distinct,
                     R1=cross[0],R2=cross[1],R3=cross[2])
            for l,(p,y) in enumerate(zip(pd,received),1):
                assert np.isfinite(y).all()
                row[f'W{l}']=wasser(p,y)
                for label,diag in [('src',p),('rx',y)]:
                    lifetimes=diag[:,1]-diag[:,0]
                    row[f'{label}{l}']=lifetimes.max(initial=0)
                    row[f'{label}sum{l}']=lifetimes.sum()
            rows.append(row)
    with target.with_suffix('.tmp').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    target.with_suffix('.tmp').replace(target)


if __name__=='__main__':
    real='--real' in sys.argv
    OUT.mkdir(exist_ok=True)
    start=time.time()
    print('GUDHI',gudhi.__version__,flush=True)
    nt=216 if real else 180
    done=set()
    with Pool(12 if real else 6) as pool:
        pending=[]
        while len(done)<nt or pending:
            paths=[p for p in sorted(DATA.glob('*.npz')) if any(f'_{s}_' in p.stem for s in [1115,1116,1117]) and '.tmp.' not in p.name]
            for path in paths:
                if path not in done:
                    pending.append(pool.apply_async(task,(path,)))
                    done.add(path)
            for res in pending[:]:
                if res.ready():
                    res.get()
                    pending.remove(res)
            count=len(done)-len(pending)
            if count%12==0:
                print(count,nt,round(time.time()-start,1),flush=True)
            if time.time()-start>1200:
                raise TimeoutError(len(done))
            time.sleep(.5)
    print('completed',len(done),round(time.time()-start,2),flush=True)
