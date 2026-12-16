"""Run locally for synthetic features and with --real in the server run folder."""
import csv
import json
import sys
import time
import numpy as np
import torch as t
from scipy.optimize import brentq
from scipy.special import softmax, xlogy
from scipy.spatial.distance import cdist
from train import ROOT, TAGS, SEEDS, ARMS, base, tree, network
from direct import DIRECT
import synthetic
from costs import costs, channel, closure


def save(path,rows):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def info(w):
    p = w.mean(0)
    return (xlogy(w,w).sum()/len(w)-xlogy(p,p).sum())/np.log(2)


def calibrate(e,target):
    def f(s):
        return info(softmax(-s*e,axis=1))-target
    hi = 1.
    while hi < 1.e7 and f(hi)<0:
        hi *= 2
    if f(hi)<0:
        return hi
    return brentq(f,0.,hi,xtol=1.e-12)


def diagnostics(z,h):
    # Identical disjoint test batches. All diagnostics use q90 scaling.
    rows = []
    for i in range(0,min(len(z),4096)-63,64):
        def mat(x):
            d = cdist(x[i:i+64],x[i:i+64])
            return d/np.quantile(d,.9)
        a,b = mat(z),mat(h)
        c = np.minimum(a,b)
        ia,ib,ic = [tree(d) for d in (a,b,c)]
        ta,tb,tc = [d.ravel()[idx] for d,idx in [(a,ia),(b,ib),(c,ic)]]
        edge = ((a-b).ravel()[np.r_[ia,ib]]**2).mean()
        lite = (ta.mean()+tb.mean())*.5-tc.mean()
        merge = abs(closure(a)-closure(b)).sum()/(64*63)
        rows.append([edge,lite,merge])
    return dict(zip(['edge','lite','merge'],np.mean(rows,0)))


def checkpoint(tag,seed,arm,folder):
    if arm == 'fixed':
        return None
    if arm == 'msa':
        path = ROOT.parent/'msa_train_1213'/f'{tag}_{seed}.pt'
    elif arm == 'full':
        path = ROOT.parent/'defect_train_1213'/f'{tag}_{seed}_full.pt'
    elif arm == 'geometry':
        meta = json.loads((ROOT/(tag+'.json')).read_text())
        path = ROOT.parent/'server'/'paper2'/meta['dataset']/meta['model']/'d16-m64'/str(seed)/'geometry.pt'
    else:
        path = folder/f'{tag}_{seed}_{arm}.pt'
    for _ in range(120):
        if path.exists():
            return t.load(path,map_location='cpu',weights_only=True)
        time.sleep(5)
    raise FileNotFoundError(path)


@t.no_grad()
def evaluate(tag,real):
    folder = ROOT if real else synthetic.OUT
    output = ROOT/'verified' if real else ROOT
    output.mkdir(exist_ok=True)
    data = np.load(ROOT/(tag+'.npz')) if real else synthetic.make(tag)
    x,val,test = [t.from_numpy(data[k]) for k in ('fit','val','test')]
    z,fit = data['test_z'],data['fit_z']
    D,Q = costs(z,fit)
    _,Q2 = costs(z,fit,128)
    hold = np.zeros_like(Q)
    for i in range(10,18):
        hold += costs(z,fit,64*i)[1]/8
    P = {('clean',-1):channel('clean',-1)}
    P.update({(ch,db):channel(ch,db) for ch in ['awgn','rayleigh'] for db in [0,5,10,15]})
    arms = ('fixed',)+(('msa','full','geometry') if real else ())+ARMS+DIRECT+('multi',)
    rows,paired = [],[]
    raw = {}
    old = {}
    if real:
        with (ROOT.parent/'defect_train_1213'/(tag+'_results.csv')).open() as f:
            old = {(int(r['seed']),r['arm']):float(r['D']) for r in csv.DictReader(f)
                   if r['setting']=='val4' and r['channel']=='clean'}
    for seed in SEEDS:
        ck = base(tag,seed,'cpu') if real else synthetic.base(x)
        for arm in arms:
            state = checkpoint(tag,seed,arm,folder)
            net = network(x.shape[1],ck['basis'].shape[1],'cpu')
            if state is not None:
                net.load_state_dict(state['residual'])
                if 'basis' in state:
                    assert t.equal(state['basis'],ck['basis']) and not state['mass'].any()
            def encode(y):
                return (((y-ck['center'])@ck['basis'])*ck['factor']+net(y)).numpy()
            h,a = encode(test),encode(x[:64])
            diag = diagnostics(z,h)
            test_e = cdist(h,a,'sqeuclidean')
            val_e = cdist(encode(val),a,'sqeuclidean')
            scale = calibrate(val_e,4)
            valI = info(softmax(-scale*val_e,axis=1))
            W = softmax(-scale*test_e,axis=1)
            I = info(W)
            prior = 0.
            for (ch,db),p in P.items():
                recv = W@p
                errs = np.stack([np.einsum('ij,ij->i',recv,c) for c in (D,Q,Q2,hold)])
                raw[seed,arm,ch,db] = errs.astype('f')
                if ch == 'clean' and (seed,arm) in old:
                    prior = abs(errs[0].mean()-old[seed,arm])
                    assert prior < .001, prior
                rows.append(dict(tag=tag,seed=seed,arm=arm,channel=ch,db=db,n=len(h),
                                 scale=scale,valI=valI,I=I,D=errs[0].mean(),Q=errs[1].mean(),
                                 Q2=errs[2].mean(),hold=errs[3].mean(),replay_error=prior,**diag))
            print(tag,seed,arm,'val/test I',round(valI,5),round(I,5),flush=True)
    save(output/(tag+'_results.csv'),rows)
    for ch,db in P:
        mean = {a:np.mean([raw[s,a,ch,db] for s in SEEDS],axis=0,dtype=float) for a in arms}
        for ref in ['fixed','dense','semantic','joint']+(['msa'] if real else []):
            for a in arms:
                if ref == a:
                    continue
                for j,k in enumerate(['D','Q','Q2','hold']):
                    diff = mean[a][j]-mean[ref][j]
                    half = 1.96*diff.std(ddof=1)/np.sqrt(len(diff))
                    paired.append(dict(tag=tag,arm=a,reference=ref,channel=ch,db=db,metric=k,
                                       mean=mean[a][j].mean(),baseline=mean[ref][j].mean(),
                                       gain_pct=-100*diff.mean()/mean[ref][j].mean(),
                                       delta=diff.mean(),low=diff.mean()-half,high=diff.mean()+half,
                                       seed_wins=sum(raw[s,a,ch,db][j].mean()<raw[s,ref,ch,db][j].mean() for s in SEEDS)))
    save(output/(tag+'_paired.csv'),paired)
    np.savez((output if real else folder)/(tag+'_raw.npz'),id=data['id'] if real else np.arange(len(test)),
             **{'_'.join(map(str,k)):v for k,v in raw.items()})


if __name__ == '__main__':
    t.set_num_threads(2)
    real = '--real' in sys.argv
    for tag in (TAGS if real else synthetic.TAGS):
        evaluate(tag,real)
