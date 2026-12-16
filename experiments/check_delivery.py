"""Recompute paper aggregates without training. All paths relative to the repository."""
import csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
RT=ROOT/'variational_topology/research/rtd_channel_1215'
MS=ROOT/'experiments/MSA与编码曲面/三种亏量训练1213'
def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def sel(rows,**kw):
    return [r for r in rows if all(r[k]==str(v) for k,v in kw.items())]
def values(rows,key,**kw):
    x=np.array([float(r[key]) for r in sel(rows,**kw)])
    assert len(x) and np.isfinite(x).all(),(key,kw)
    return x
def mean(rows,key,**kw):
    return values(rows,key,**kw).mean()
tags=['cifar100_resnet18','cifar100_mobilenetv3_small_100','imagenet-1k_resnet18','imagenet-1k_mobilenetv3_small_100']
def features():
    arms=['geometry','msa','direction','full','sem_ctrl']
    data=read(MS/'summary.csv')
    a=read(RT/'real/scale500.csv')
    b=read(RT/'real/wide_results.csv')
    main=read(RT/'means.csv')
    for tag in tags:
        print(tag)
        allcost=read(RT/'real'/(tag+'_cost.csv'))
        orig=sel(read(MS/(tag+'_results.csv')),setting='val4')
        for arm in arms:
            v=sel(allcost,arm=arm) if arm=='sem_ctrl' else [dict(r,ch=r['channel']) for r in sel(orig,arm=arm)]
            assert len(v)==27 and np.max(abs(values(v,'valI')-4))<1.e-6
            if arm in ('geometry','msa','full'):
                for r in sel(orig,arm=arm):
                    dx=mean(allcost,'D',arm=arm,ch=r['channel'],db=r['db'],seed=r['seed'])-float(r['D'])
                    assert abs(dx)<.001
            print(arm,*[round(mean(v,'D',ch=c,db=db),5) for c,db in [('clean',-1),('awgn',0),('awgn',10),('rayleigh',10)]],round(mean(v,'I'),5))
        for arm in ['ae','rtdae','ae64','sem_ctrl']:
            rows=sel(b,tag=tag) if arm=='ae64' else sel(a,tag=tag,arm=arm)
            print(arm,*[round(mean(rows,'R500' if arm=='ae64' else 'R1_500',phase=ph),4) for ph in ['latent','awgn10']])
    for arm in arms[1:4]:
        x=sel(data,method=arm,setting='val4')
        v=[float(r['geometry_reduction_pct']) for r in x if r['channel']!='clean']
        print(arm, len(v),min(v),max(v),np.mean(v))
    print('full vs MSA')
    for tag in tags:
        for ch in ['awgn','rayleigh']:
            x=values(data,'msa_reduction_pct',method='full',setting='val4',channel=ch,group=tag)
            print(tag,ch,x.round(3))
    for arm in ('ae','rtdae','sem_ctrl','link1','link123'):
        rows=[r for r in main if r['arm']==arm and r['tag'] in tags and r['ch'] in ('awgn','rayleigh')]
        assert len(rows)==32
        print(arm,'32 settings',*[round(mean(rows,k),6) for k in ['D','R1','W1','W2']])
def blocks():
    rng=np.random.default_rng(1216)
    for f in ['assignment','assignment_cifar']:
        a=read(RT/(f+'.csv'))
        for tag in sorted({r['tag'] for r in a})+(['synthetic'] if f=='assignment' else []):
            for ch in ['clean','awgn5','rayleigh10']:
                rows=sel(a,n=16,M=64,channel=ch)
                if tag!='synthetic':
                    rows=sel(rows,tag=tag)
                x,y,z=[sel(rows,method=m) for m in ['nearest','merge','cone']]
                assert [(r['tag'],r['block']) for r in x]==[(r['tag'],r['block']) for r in z]
                d=values(z,'T')-values(x,'T')
                # Resample blocks within source, average paired differences.
                bs=np.mean([rng.choice(g,size=(5000,128)).mean(1) for g in d.reshape(-1,128)],axis=0)
                print(tag,ch,*[round(mean(s,'T'),5) for s in [x,y,z]],'D',*[round(mean(s,'D'),5) for s in [x,y,z]],'CI',np.quantile(bs,[.025,.975]).round(5),'merge/loops',round(mean(x,'merge'),5),round(mean(z,'merge'),5),'eval',mean(z,'evaluations'))
if __name__=='__main__':
    features()
    blocks()

