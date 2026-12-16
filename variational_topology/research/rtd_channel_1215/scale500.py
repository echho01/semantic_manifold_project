"""Paper default RTD1 with b=500, ten matched random subsets from the evaluation pool."""
from scale64 import DATA,HERE,Pool,np,csv,sys,distances,raw,time
from functools import lru_cache


@lru_cache(maxsize=8)
def source(tag):
    data=np.load(DATA/(tag+'.npz'))
    rng=np.random.default_rng(15005)
    sets=[rng.choice(len(data['src']),500,replace=False) for _ in range(10)]
    return data['anchors'],[(s,distances(data['src'][s])) for s in sets]


def check(path):
    tag=path.stem.split('_111')[0]
    seed=path.stem[len(tag)+1:len(tag)+5]
    arm=path.stem[len(tag)+6:]
    book,subsets=source(tag)
    dat=np.load(path)
    out=[]
    for phase,points in [('latent',dat['h']),('awgn10',book[dat['rx'][3]])]:
        for k,(s,a) in enumerate(subsets):
            b=distances(points[s])
            v,w=raw(a,b)[0],raw(b,a)[0]
            out.append([tag,arm,seed,phase,k,v,w,(v+w)/2])
    return out


if __name__=='__main__':
    real='--real' in sys.argv
    # Include original RTD, RTD-AE and the two matched ablations plus higher-order models.
    arms=['ae','rtdae','ae123','sem_ctrl','link123','rtd','topoae','lite']
    paths=[p for p in sorted(DATA.glob('*.npz')) if '_111' in p.stem and p.stem.split('_111')[1][2:] in arms]
    assert len(paths)==96,len(paths)
    tic=time.time()
    with Pool(12 if real else 6) as pool,(HERE/'scale500.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['tag','arm','seed','phase','subset','forward','reverse','R1_500'])
        for i,out in enumerate(pool.imap_unordered(check,paths)):
            wr.writerows(out)
            f.flush()
            if (i+1)%4==0:
                print(i+1,len(paths),round(time.time()-tic,2),flush=True)
