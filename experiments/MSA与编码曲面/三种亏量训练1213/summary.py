import csv, numpy as np
from pathlib import Path
from collections import defaultdict
root=Path(__file__).resolve().parent
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(p,rows):
    with (root/p).open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def ci(v):
    delta=1.96*v.std(ddof=1)/np.sqrt(len(v))
    return v.mean()-delta,v.mean()+delta
allrows=[];checks=[];geom=[]
arms=['geometry','msa','direction','full','hybrid']
for p in sorted(root.glob('*_results.csv')):
    tag=p.stem[:-8]
    rows=read(p)
    assert len(rows)==540
    sets=defaultdict(list)
    for r in rows:sets[r['setting'],r['channel'],r['db'],r['arm']].append(r)
    z=np.load(root/(tag+'.npz'))
    old=root.parent/'msa_train_1213'
    prior=read(old/p.name)+read(old/(tag+'_four.csv'))+read(old/(tag+'_extra.csv'))
    discrepancy=[]
    for r in prior:
        if r['arm'] not in ['msa','geometry'] or r['setting']=='val5':continue
        item=sets[r['setting'],r['channel'],r['db'],r['arm']][int(r['seed'])-1115]
        discrepancy.append(abs(float(r['D'])-float(item['D'])))
    assert len(discrepancy)==216
    print(tag,'baseline D max change',max(discrepancy))
    assert max(discrepancy)<.002
    valerr=max(abs(float(r['valI'])-4) for r in rows if r['setting']=='val4')
    print('val deviation',valerr)
    checks.append(dict(tag=tag,replay_max=max(discrepancy),val4_max=valerr,n=len(z['id'])))
    for arm in arms:
        rr=sets['common','clean','-1',arm]
        geom.append(dict(group=tag,method=arm,**{k:np.mean([float(v[k]) for v in rr]) for k in ('msa','direction','spatial','defect')}))
    for setting in ['val4','common','calibrated','hard']:
        for ch in ['clean','awgn','rayleigh']:
            for db in (['-1'] if ch=='clean' else ['0','5','10','15']):
                def err(arm):
                    return np.stack([z[f'{seed}_{arm}_{setting}_{ch}_{db}'] for seed in (1115,1116,1117)]).astype(float)
                errors={a:err(a) for a in arms}
                for a,e in errors.items():
                    rr=sets[setting,ch,db,a]
                    assert np.allclose(e.mean(1),[float(v['D']) for v in rr])
                    avg=e.mean()
                    row=dict(group=tag,setting=setting,channel=ch,db=db,method=a,n=e.shape[1],D=avg,I=np.mean([float(v['I']) for v in rr]))
                    for b in ['msa','geometry','direction']:
                        diff=e-errors[b]
                        lo,hi=ci(diff.mean(0))
                        row.update({b+'_reduction_pct':100*(1-avg/errors[b].mean()),b+'_delta':diff.mean(),b+'_low':lo,b+'_high':hi,b+'_seeds_won':int((diff.mean(1)<0).sum())})
                    allrows.append(row)
                if db=='10' and setting=='val4':
                    print(ch, [round(e.mean(),4) for e in errors.values()])
    z.close()
save('summary.csv',allrows);save('geometry.csv',geom);save('checks.csv',checks)
for mode in ['val4','common','calibrated','hard']:
    for arm in arms[2:]:
        sub=[r for r in allrows if r['setting']==mode and r['method']==arm and r['channel']!='clean']
        print(mode,arm,'MSA wins,margin,ci,seed wins,geometry wins',sum(r['msa_delta']<0 for r in sub),round(np.mean([r['msa_reduction_pct'] for r in sub]),2),sum(r['msa_high']<0 for r in sub),sum(r['msa_seeds_won'] for r in sub),sum(r['geometry_delta']<0 for r in sub))

