"""Independent ICML Algorithm 1 on 2*64+1 vertices, for both directions."""
from measure import DATA, HERE, Pool, np, csv, sys, distances, rip, rtd, time


def raw(a,b,md=1):
    n=len(a)
    mx=max(a.max(),b.max())+1.
    cross=np.where(np.triu(np.ones_like(a))>0,a,2*mx)
    z=np.zeros((n,1))
    inf=z+2*mx
    m=np.block([[a,cross,z],[cross.T,np.minimum(a,b),inf],[z.T,inf.T,np.zeros((1,1))]])
    diags=rip._full(m,md,float(mx),2)
    return np.asarray([np.diff(x,axis=1).sum() for x in diags[1:]]+[0.]*(md+1-len(diags)))


def task(path):
    tag=path.stem.split('_111')[0]
    seed=path.stem[len(tag)+1:len(tag)+5]
    arm=path.stem[len(tag)+6:]
    src=np.load(DATA/(tag+'.npz'))
    dat=np.load(path)
    out=[]
    for k in range(32):
        s=slice(k*64,(k+1)*64)
        x=src['src'][s]
        a=distances(x)
        for phase,y in [('latent',dat['h'][s]),('awgn10',src['anchors'][dat['rx'][3,s]])]:
            b=distances(y)
            val=(raw(a,b)+raw(b,a))[0]/2
            if k==0:
                aa,bb=distances(x[:16]),distances(y[:16])
                assert np.allclose((raw(aa,bb,3)+raw(bb,aa,3))*.5,rtd(aa,bb),atol=1.e-8)
            out.append([tag,arm,seed,phase,k,val])
    return out


if __name__=='__main__':
    real='--real' in sys.argv
    paths=[p for p in sorted(DATA.glob('*.npz')) if '_111' in p.stem]
    assert len(paths)==(216 if real else 180)
    tic=time.time()
    with Pool(12 if real else 6) as pool,(HERE/'scale64.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['tag','arm','seed','phase','block','R1_64'])
        for i,out in enumerate(pool.imap(task,paths)):
            wr.writerows(out)
            if (i+1)%12==0:
                print(i+1,len(paths),round(time.time()-tic,2),flush=True)
