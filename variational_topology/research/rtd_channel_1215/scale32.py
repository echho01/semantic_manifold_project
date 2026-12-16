"""Sensitivity of higher cross-degrees at 32 points. Original graph with 65 vertices."""
from scale64 import DATA,HERE,Pool,np,csv,sys,distances,raw,time


def check(path):
    tag=path.stem.split('_111')[0]
    seed=path.stem[len(tag)+1:len(tag)+5]
    arm=path.stem[len(tag)+6:]
    src=np.load(DATA/(tag+'.npz'))
    y=src['anchors'][np.load(path)['rx'][3]]
    out=[]
    for k in range(16):
        s=slice(k*64,k*64+32)
        a,b=distances(src['src'][s]),distances(y[s])
        vals=(raw(a,b,3)+raw(b,a,3))/2
        out.append([tag,arm,seed,k,*vals])
    return out


if __name__=='__main__':
    real='--real' in sys.argv
    arms=['ae','rtdae','ae123','sem_ctrl','link1','link123','topoae','rtd']
    paths=[p for p in sorted(DATA.glob('*.npz')) if '_111' in p.stem and p.stem.split('_111')[1][2:] in arms]
    assert len(paths)==96,len(paths)
    tic=time.time()
    with Pool(12 if real else 6) as pool,(HERE/'scale32.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['tag','arm','seed','block','R1','R2','R3'])
        for i,out in enumerate(pool.imap(check,paths)):
            wr.writerows(out)
            if (i+1)%12==0:
                print(i+1,len(paths),round(time.time()-tic,2),flush=True)
