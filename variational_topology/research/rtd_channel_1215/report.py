"""Checks, block-paired uncertainties and seed-averaged cost/PH tables."""
from pathlib import Path
from collections import defaultdict
import csv,hashlib
import numpy as np

ROOT=Path(__file__).resolve().parent
TAGS=['ring','sphere','moons','bridge']+[d+'_'+m for d in ('cifar100','imagenet-1k') for m in ('resnet18','mobilenetv3_small_100')]
SEEDS=(1115,1116,1117)
COST=['D','Q','hold','I','valI','replay']
PH=['R1','R2','R3','W1','W2','src1','rx1','src2','rx2','srcsum1','rxsum1','srcsum2','rxsum2','distinct']
PAIR=[('rtd','lite'),('rtd','topoae'),('rtdae','ae'),('rtdae','topoae'),('ae123','rtdae'),
      ('link1','sem_ctrl'),('link123','link1'),('link123','sem_ctrl'),('link123','multi'),
      ('link123','msa'),('link123','topoae'),('link123','rtdae')]
CONDS=[('latent',-2),('clean',-1)]+[(c,d) for c in ['awgn','rayleigh'] for d in (0,5,10,15)]


def read(p):
    with p.open() as f:
        yield from csv.DictReader(f)


def save(name,data):
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)


def audit():
    for file in [ROOT/'real.sha256',ROOT/'real/scale64.sha256']:
        for line in file.read_text().splitlines():
            sha,p=line.split()
            if p.endswith('.npz') or p.endswith('.pt'):
                continue
            path=ROOT/p if p.endswith(('.py','.cpp','.gz')) else ROOT/'real'/p
            assert hashlib.sha256(path.read_bytes()).hexdigest()==sha,p


def main():
    audit()
    result,paired,byseed=[],[],[]
    points={}
    for tag in TAGS:
        real=tag in TAGS[4:]
        folder=ROOT/'real' if real else ROOT
        costs={}
        arms=set()
        for r in read(folder/f'{tag}_cost.csv'):
            arms.add(r['arm'])
            key=r['arm'],int(r['seed']),r['ch'],int(r['db'])
            assert key not in costs
            costs[key]=np.array([float(r[k]) for k in COST])
        assert len(arms)==(18 if real else 15)
        assert len(costs)==len(arms)*27
        va=np.stack(list(costs.values()))
        print(tag,'I',va[:,3].min(),va[:,3].max(),'replay',va[:,5].max())
        assert np.max(abs(va[:,4]-4))<1e-6 and va[:,5].max()<1.e-4
        wide=defaultdict(list)
        for r in read(folder/'scale64.csv'):
            if r['tag']==tag:
                wide[r['arm'],int(r['seed']),r['phase']].append(float(r['R1_64']))
        for arm in sorted(arms):
            blocks=defaultdict(list)
            for seed in SEEDS:
                for r in read(folder/'blocks'/f'{tag}_{seed}_{arm}.csv'):
                    assert r['arm']==arm and r['tag']==tag and int(r['seed'])==seed
                    key=seed,r['ch'],int(r['db'])
                    assert int(r['block'])==len(blocks[key])
                    blocks[key].append([float(r[k]) for k in PH])
            for ch,db in CONDS:
                pairs=np.array([blocks[s,ch,db] for s in SEEDS])
                assert pairs.shape==(3,32,len(PH)) and np.isfinite(pairs).all()
                point=dict(tag=tag,arm=arm,ch=ch,db=db)
                vals={k:pairs[:,:,i] for i,k in enumerate(PH)}
                if (ch,db) in [('latent',-2),('awgn',10)]:
                    phase='latent' if ch=='latent' else 'awgn10'
                    vals['R1_64']=np.stack([wide[arm,s,phase] for s in SEEDS])
                    assert vals['R1_64'].shape==(3,32)
                if ch!='latent':
                    c=np.stack([costs[arm,s,ch,db] for s in SEEDS])
                    vals.update({k:c[:,j] for j,k in enumerate(COST)})
                for j in (1,2):
                    vals['empty'+str(j)]=vals['srcsum'+str(j)]/2
                    vals['rx_present'+str(j)]=(vals['rx'+str(j)]>1.e-10).astype(float)
                    vals['src_present'+str(j)]=(vals['src'+str(j)]>1.e-10).astype(float)
                points[tag,arm,ch,db]=vals
                keys=PH+['R1_64']+COST+['empty1','empty2','src_present1','src_present2','rx_present1','rx_present2']
                result.append(dict(**point,**{k:vals[k].mean() if k in vals else '' for k in keys}))
                for i,s in enumerate(SEEDS):
                    byseed.append(dict(**point,seed=s,**{k:vals[k][i].mean() if k in vals else '' for k in keys}))
        for a,b in PAIR:
            if b not in arms:
                continue
            for ch,db in CONDS:
                x,y=points[tag,a,ch,db],points[tag,b,ch,db]
                for k in ['D','Q','hold','R1','R2','R3','R1_64','W1','W2']:
                    if k not in x:continue
                    diff=x[k]-y[k]
                    low=high=''
                    if diff.ndim==2:
                        q=diff.mean(0)
                        half=1.96*q.std(ddof=1)/np.sqrt(len(q))
                        low,high=q.mean()-half,q.mean()+half
                    paired.append(dict(tag=tag,arm=a,ref=b,ch=ch,db=db,metric=k,mean=x[k].mean(),baseline=y[k].mean(),
                        gain_pct=-100*diff.mean()/y[k].mean() if y[k].mean()>1.e-9 else '',delta=diff.mean(),
                        low=low,high=high,seed_wins=int(np.sum(diff.reshape(3,-1).mean(1)<0))))
    save('means.csv',result);save('by_seed.csv',byseed)
    save('awgn10.csv',[r for r in result if r['ch']=='awgn' and r['db']==10])
    save('paired.csv',paired)
    rows=[]
    for a,b in PAIR:
        for k in ['D','Q','hold','R1','R2','R3','W1','W2']:
            sub=[r for r in paired if r['tag'] in TAGS[4:] and r['arm']==a and r['ref']==b and r['metric']==k and r['ch'] in ('awgn','rayleigh')]
            assert len(sub)==32
            v=np.mean([r['mean'] for r in sub])
            u=np.mean([r['baseline'] for r in sub])
            rows.append(dict(arm=a,ref=b,metric=k,mean=v,baseline=u,ratio_of_means_pct=100*(1-v/u),
                       wins=sum(r['delta']<0 for r in sub),ci_wins=sum(r['high']<0 for r in sub) if k[0] in 'WR' else ''))
    save('real_comparisons.csv',rows)
    for a,b in PAIR:
        print(a,b,' '.join(str(r['metric'])+' %.2f/%s'%(r['ratio_of_means_pct'],r['wins']) for r in rows if r['arm']==a and r['ref']==b))
    print('summary, seed, paired rows',len(result),len(byseed),len(paired))


if __name__=='__main__':
    main()
