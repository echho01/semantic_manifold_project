"""MSA-to-rate calibration and paired channel checks using the archived independent runs."""
import csv, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE.parents[1]/'experiments'))
from check_delivery import MS, read, sel, mean, tags, values

def metrics(lam):
    a=lam.mean(1)
    t=np.sqrt(lam.min(1)/lam.max(1))
    f=lambda x:np.log2((x+1/x)/2)
    local=.5*np.log2(a[:,None]/lam).sum(1)
    scale=lam.shape[1]*.5*(np.log2(a.mean())-np.log2(a).mean())
    assert np.all(local+1e-10>=f(t)) and f(t).mean()+1e-10>=f(t.mean())
    if lam.shape[1]<=2:
        np.testing.assert_allclose(local,f(t),atol=1.e-10)
    return [1-t.mean(),f(t.mean()),local.mean(),scale,local.mean()+scale]

def synthetic():
    rng=np.random.default_rng(1216)
    for d in [1,2,3,4,8,16]:
        metrics(np.exp(rng.normal(size=(2000,d))))
    n=720
    x=2*np.pi*(np.arange(n)+.5)/n
    dif=x[:,None]-2*np.pi*np.arange(3)/3
    q=1/3+.2*np.cos(dif)
    b=.5*((.2*np.sin(dif))**2/q).sum(1)+.01
    w=(1+.5*np.cos(x))**-2
    for label,v in [('circle',w[:,None]),('product',np.c_[w,np.ones(n)]),
                    ('task',np.c_[b,np.full(n,.01)]),('rescaled',np.c_[b,np.full(n,b.mean())])]:
        print(label,np.round(metrics(v),7))
    for tau in [.1,.25,.5,.75,1.]:
        z=2/(tau+1/tau)
        v=np.array([[z*tau,1.,1.,z/tau]])
        m=metrics(v)
        assert abs(m[1]-m[2])<1e-10

def paired():
    rows=[]
    for tag in tags:
        src=read(MS/(tag+'_results.csv'))
        for setting in ('common','calibrated','val4','hard'):
            for ch in ['awgn','rayleigh']:
                for db in [0,5,10,15]:
                    data=sel(src,setting=setting,channel=ch,db=db)
                    def arm(key,metric):
                        return np.array([mean(data,metric,arm=key,seed=i) for i in (1115,1116,1117)])
                    base=arm('geometry','D')
                    s=arm('msa','D')
                    full=arm('full','D')
                    rows.append(dict(group=tag,setting=setting,channel=ch,db=str(db),Grid=base.mean(),MSA=s.mean(),
                        Full=full.mean(),I_grid=arm('geometry','I').mean(),I_msa=arm('msa','I').mean(),
                        d_grid=arm('geometry','msa').mean(),d_msa=arm('msa','msa').mean(),
                        gain=100*(1-s.mean()/base.mean()),wins=int((s<base).sum()),full_gain=100*(1-full.mean()/s.mean())))
    x=sel(rows,setting='val4')
    assert len(x)==32 and sum(values(x,'wins'))==96
    for t in tags:
        print(t)
        for k in ('common','val4','calibrated'):
            r=sel(rows,setting=k,group=t,channel='awgn',db=10)[0]
            print(k,*(round(float(r[v]),4) for v in ('I_grid','I_msa','Grid','MSA','Full','gain','d_grid','d_msa')))
    for s in ['common','val4','calibrated','hard']:
        v=values(rows,'gain',setting=s)
        print(s,'count, mean, range',sum(v>0),v.mean(),v.min(),v.max())
    with (HERE/'results/msa_rate.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

if __name__=='__main__':
    synthetic()
    paired()
