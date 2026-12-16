import numpy as np, csv
from pathlib import Path
from scipy.stats import spearmanr
root=Path(__file__).resolve().parent
rows=[]
def ci(x):
    a=x.mean(); margin=1.96*x.std(ddof=1)/np.sqrt(len(x))
    return [a-margin,a+margin]
for file in sorted(root.glob('*.npz')):
    z=np.load(file)
    def read(arm,key):
        return np.mean([z[f'{i}_{arm}_{key}'].astype(float) for i in range(1115,1118)],0)
    def dsr(arm):
        L=np.stack([z[f'{i}_{arm}_lam'] for i in range(1115,1118)])
        return (1-np.sqrt(L[:,:,0]/L[:,:,-1])).mean(0)
    base=dsr('fixed')
    assert np.allclose(base,dsr('density'))
    for arm in ['fixed','density','geometry','joint']:
        d=dsr(arm)
        for ch in ['clean','awgn','rayleigh']:
            for db in ([-1] if ch=='clean' else [0,5,10,15]):
                suffix=f'{ch}_{db}'
                f=read('fixed','global_'+suffix)
                g,l,r=[read(arm,v+'_'+suffix) for v in ('global','local','shuffle')]
                lo,hi=ci(l-g); a,b=ci(g-f);p,q=ci(l-r)
                rows.append(dict(group=file.stem,n=len(g),arm=arm,channel=ch,db=db,msa=d.mean(),D=g.mean(),
                    Dlocal=l.mean(),Dshuffle=r.mean(),gain_vs_fixed=100*(1-g.mean()/f.mean()),diff_vs_fixed=g.mean()-f.mean(),low=a,high=b,
                    local_minus_global=(l-g).mean(),lg_low=lo,lg_high=hi,local_minus_shuffle=(l-r).mean(),ls_low=p,ls_high=q,
                    rho_msa_D=spearmanr(d,g).statistic,rho_change=spearmanr(base-d,f-g).statistic if arm in ['geometry','joint'] else ''))
    z.close()
with (root/'summary.csv').open('w',newline='') as h:
    w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for r in rows:
    if r['db']==10 and (r['arm']=='joint' or r['channel']=='awgn'):
        print(r['group'][:15],r['arm'],r['channel'],*[round(r[k],4) if r[k]!='' else '-' for k in ['msa','D','Dlocal','Dshuffle','gain_vs_fixed','lg_low','lg_high','rho_msa_D','rho_change']])

