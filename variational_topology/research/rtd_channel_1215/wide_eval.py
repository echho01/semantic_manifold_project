"""Independent 64-point training ablation. Does not modify main result files."""
import time,sys,csv
from pathlib import Path
import numpy as np
from multiprocessing import Pool
from scale500 import raw,source,distances,HERE
from measure import persistence,wasser,cdist

def work(path):
    from transmit import t,make,init,network,calibrate,softmax,info,draw,channel,SAMPLES
    t.set_num_threads(1)
    tag,seed,_=path.stem.rsplit('_',2)
    seed=int(seed)
    samples=make(tag)
    x,v,y=[t.from_numpy(samples[k]) for k in ('fit','val','test')]
    ck=init(tag,seed,x)
    state=t.load(path,map_location='cpu',weights_only=True)
    net=network(x.shape[1],ck['basis'].shape[1],'cpu')
    net.load_state_dict(state['residual'])
    def encode(z):
        return (((z-ck['center'])@ck['basis'])*ck['factor']+net(z)).detach().numpy()
    a=encode(x[:64])
    ve=cdist(encode(v),a,'sqeuclidean')
    s=calibrate(ve,4)
    assert abs(info(softmax(-s*ve,axis=1))-4)<1e-6
    h=encode(y)
    w=softmax(-s*cdist(h,a,'sqeuclidean'),axis=1)
    book,subsets=source(tag)
    z=samples['test_z']
    d=np.einsum('ij,ij->',w@channel('awgn',10),cdist(z,book,'sqeuclidean'))/len(y)
    rx=book[draw(w,seed)[3]]
    rows=[]
    for phase,pts in [('latent',h[:SAMPLES]),('awgn10',rx)]:
        metrics=[]
        for j in range(32):
            q=slice(64*j,64*j+64)
            block=z[q]
            out=pts[q]
            diff=[]
            for n in (16,64):
                f,g=distances(block[:n]),distances(out[:n])
                diff.append((raw(f,g)[0]+raw(g,f)[0])/2)
            src=cdist(block,block)
            scale=np.quantile(src,.9)
            u=np.unique(out,axis=0)
            rec=distances(out) if phase=='latent' else cdist(u,u)/scale
            diff.extend(wasser(i,k) for i,k in zip(persistence(src/scale),persistence(rec)))
            metrics.append(diff)
        R16,R64,W1,W2=np.mean(metrics,axis=0)
        for j,(ix,f) in enumerate(subsets):
            g=distances(pts[ix])
            val=.5*(raw(f,g)[0]+raw(g,f)[0])
            rows.append(dict(tag=tag,seed=seed,phase=phase,subset=j,R500=val,R16=R16,R64=R64,
                             W1=W1,W2=W2,D10=d,I=info(w),warm_error=state['warm_error']))
    return rows


if __name__=='__main__':
    real='--real' in sys.argv
    start=time.time()
    seen=set()
    results=[]
    with Pool(4 if real else 3) as pool,(HERE/'wide_results.csv').open('w',newline='') as f:
        count=0
        while count<12:
            for p in sorted((HERE/'models').glob('*_ae64.pt')):
                if p not in seen:
                    seen.add(p)
                    results.append(pool.apply_async(work,(p,)))
            for res in results[:]:
                if not res.ready():continue
                rows=res.get()
                if not count:
                    wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader()
                wr.writerows(rows)
                f.flush()
                count+=1
                results.remove(res)
                print(count,rows[0]['tag'],rows[0]['seed'],round(time.time()-start,2),flush=True)
            if time.time()-start>1200:raise TimeoutError()
            time.sleep(1)
