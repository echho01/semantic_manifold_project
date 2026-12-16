"""Aggregate across matched seeds. Run beside the six pairs of result files."""
from pathlib import Path
import csv
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

root = Path(__file__).resolve().parent
tags = ['moons','bridge']+[d+'_'+m for d in ['cifar100','imagenet-1k'] for m in ['resnet18','mobilenetv3_small_100']]
labels = ['Twin moons','Thin bridge','CIFAR / R18','CIFAR / MV3','ImageNet / R18','ImageNet / MV3']


def save(name,rows):
    with (root/name).open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def read(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))


def main():
    for line in (root/'server.sha256').read_text().splitlines():
        digest,file = line.split()
        path = root/Path(file).name
        if path.suffix in ['.csv','.py','.json']:
            assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,file
    summary,paired,comparisons = [],[],[]
    for tag in tags:
        records = read(tag+'_results.csv')
        real = tag in tags[2:]
        assert len(records)==(11 if real else 8)*3*9
        assert max(abs(float(r['valI'])-4) for r in records)<1.e-7
        print(tag,len(records),'test I range',*(round(f(float(r['I']) for r in records),5) for f in [min,max]),
              'replay error',max(float(r['replay_error']) for r in records))
        keys = ('arm','channel','db')
        for key in dict.fromkeys(tuple(r[k] for k in keys) for r in records):
            sel = [r for r in records if tuple(r[k] for k in keys)==key]
            assert sorted(int(r['seed']) for r in sel)==[1115,1116,1117]
            means = {k:np.mean([float(r[k]) for r in sel]) for k in ('I','D','Q','Q2','hold','edge','lite','merge')}
            assert np.isfinite(list(means.values())).all()
            summary.append(dict(tag=tag,**dict(zip(keys,key)),**means))
        p = read(tag+'_paired.csv')
        for r in p:
            if r['channel']=='awgn' and r['db']=='10':
                paired.append(r)
        for a,ref in [('topoae','dense'),('lite','dense'),('joint','semantic'),('multi','semantic'),
                      ('multi','joint'),('query','semantic')]+([('topoae','msa'),('lite','msa'),('multi','msa'),('joint','msa')] if real else []):
            for metric in ('D','Q','Q2','hold'):
                subset = [r for r in p if r['arm']==a and r['reference']==ref and r['metric']==metric and r['channel']!='clean']
                assert len(subset)==8
                gains = np.array([float(r['gain_pct']) for r in subset])
                comparisons.append(dict(tag=tag,arm=a,reference=ref,metric=metric,mean_pct=gains.mean(),
                                        min_pct=gains.min(),max_pct=gains.max(),wins=int((gains>0).sum()),
                                        ci_wins=sum(float(r['high'])<0 for r in subset)))
    save('summary.csv',summary)
    save('paired_10dB.csv',paired)
    save('comparisons.csv',comparisons)
    save('main_10dB.csv',[r for r in summary if r['channel']=='awgn' and r['db']=='10'])
    for ref in ('dense','semantic','msa','joint'):
        for a in dict.fromkeys(r['arm'] for r in comparisons if r['reference']==ref):
            print(a,'vs',ref,'(D,Q,Q2,hold) gain % / wins / CI wins')
            for m in ('D','Q','Q2','hold'):
                sel = [r for r in comparisons if r['tag'] in tags[2:] and r['arm']==a and r['reference']==ref and r['metric']==m]
                print(round(np.mean([r['mean_pct'] for r in sel]),2),sum(r['wins'] for r in sel),sum(r['ci_wins'] for r in sel),end=' | ')
            print()
    fig,axes = plt.subplots(1,3,figsize=(11.2,4.7))
    fig.subplots_adjust(left=.16,right=.975,bottom=.18,top=.72,wspace=.13)
    cmap = LinearSegmentedColormap.from_list('balance',['#a33a22','#fffaf6','#f5faf9','#00695c'])
    for j,(axis,k,title) in enumerate(zip(axes,['Q','hold','D'],['Original queries','8 held-out sets','Semantic distortion'])):
        arr = np.array([[next(float(r['gain_pct']) for r in paired if r['tag']==tag and r['arm']==a and r['reference']=='semantic' and r['metric']==k) for a in ['joint','multi']] for tag in tags])
        axis.imshow(arr,cmap=cmap,norm=TwoSlopeNorm(vmin=-32,vcenter=0,vmax=32),aspect='auto')
        axis.set_title(title,fontsize=12,pad=10,fontweight='bold',color='#153248')
        axis.set_xticks([0,1],['1 set','8 sets'])
        axis.set_yticks(range(6),labels if j==0 else ['']*6)
        axis.tick_params(length=0,pad=6)
        for s in axis.spines.values():
            s.set_visible(False)
        axis.axhline(1.5,color='white',lw=3)
        for i,row in enumerate(arr):
            for l,v in enumerate(row):
                axis.text(l,i,f'{v:+.2f}%',ha='center',va='center',fontsize=10.5,
                          color='white' if abs(v)>20 else '#142e41')
    fig.text(.03,.92,'How well does connectivity protection transfer?',fontsize=18,fontweight='bold',color='#142e41')
    fig.text(.03,.852,'Relative reductions vs. semantic-only training at 10 dB AWGN   /   6 BPSK symbols   /   3 seeds',fontsize=11,color='#426072')
    fig.text(.03,.041,'Green = lower risk or distortion.   Column labels count landmark sets used in the joint loss.   R18 = ResNet-18, MV3 = MobileNetV3-Small.',fontsize=9,color='#426072')
    fig.savefig(root/'transfer.png',dpi=155)


if __name__=='__main__':
    main()
