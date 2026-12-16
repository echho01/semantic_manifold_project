"""Run from project root with PYTHONPATH=.cache/pydeps:experiments."""
import csv,json
from pathlib import Path
import numpy as np
import torch as t
from scipy.special import ndtr,softmax
from scipy.integrate import quad
from scipy.stats import spearmanr
from surface_factorial import load,RESNET,MOBILE,head,SCALES,squared
out=Path(__file__).resolve().parent
ix=np.abs(np.log(SCALES/10)).argmin()
s=SCALES[ix]
t.set_grad_enabled(False)
t.set_num_threads(4)
def transitions():
    d=np.array([[bin(i^j).count('1') for i in range(64)] for j in range(64)])
    yield 'clean',-1,np.eye(64)
    for ch in ['awgn','rayleigh']:
        for db in [0,5,10,15]:
            def prob(x,k):
                p=ndtr(-np.sqrt(2*10**(db/10)*x))
                return p**k*(1-p)**(6-k)
            v=np.array([prob(1,k) if ch=='awgn' else quad(lambda x:np.exp(-x)*prob(x,k),0,np.inf,epsabs=1e-14)[0] for k in range(7)])
            assert np.max(abs(v[d].sum(1)-1))<1e-9
            yield ch,db,v[d]
K=list(transitions())
def save(file,rows):
    with file.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
import math,time,sys
from torch import nn
import time
from scipy.optimize import brentq
def info(W):
    return (W*np.log2(np.maximum(W,1e-300)/np.maximum(W.mean(0),1e-300))).sum()/len(W)
def run(ds,model):
    tag=ds+'_'+model.split('.')[0]
    if (out/(tag+'_extra.csv')).exists():return
    while not (out/(tag+'_results.csv')).exists():time.sleep(4)
    print('loading',tag)
    data=load(ds,model)
    X,y,_=data['fit']; C,yc,_=data['cal']; T,_,ids=data['test']
    if ds!='cifar100': y=y//50;yc=yc//50
    q,temp=head(X,y,C,yc)
    x=t.from_numpy(X)
    val=t.from_numpy(data['val'][0])
    test=t.from_numpy(T)
    def lift(z):
        return t.cat([2*t.tensor(q(z.numpy())).float().sqrt(),.1**.5*z],1)
    cost=squared(lift(test),lift(x[:64])).numpy().astype(float)
    rows=[];raw=dict(id=ids)
    for seed in (1115,1116,1117):
        path=Path('runs/server/paper2')/ds/model/'d16-m64'/str(seed)
        for arm in ['msa','geometry']:
            c=t.load(out/(tag+'_'+str(seed)+'.pt') if arm=='msa' else path/'geometry.pt',map_location='cpu',weights_only=True)
            n=nn.Sequential(nn.Linear(x.shape[1],128),nn.GELU(),nn.Linear(128,16))
            n.load_state_dict(c['residual'])
            def enc(z):return ((z-c['center'])@c['basis'])*c['factor']+n(z)
            va=squared(enc(val),enc(x[:64])).numpy().astype(float)
            e=squared(enc(test),enc(x[:64])).numpy().astype(float)
            grid=np.geomspace(.01,100000,90)
            fn=lambda a:info(softmax(-a*va,axis=1))-5
            upper=next((a for a in grid if fn(a)>=0),None)
            scale=brentq(fn,0,upper) if upper is not None else min(grid,key=lambda v:abs(fn(v)))
            for setting in ['val5','hard']:
                W=softmax(-scale*e,axis=1) if setting=='val5' else np.eye(64)[e.argmin(1)]
                I=info(W)
                for ch,db,P in K:
                    err=np.einsum('ij,ij->i',W@P,cost)
                    rows.append(dict(dataset=ds,model=model,seed=seed,arm=arm,setting=setting,scale=scale if setting=='val5' else 'inf',channel=ch,db=db,D=err.mean(),I=I,valI=fn(scale)+5 if setting=='val5' else ''))
                    raw[f'{seed}_{arm}_{setting}_{ch}_{db}']=err.astype('f')
    np.savez_compressed(out/(tag+'_extra.npz'),**raw)
    save(out/(tag+'_extra.csv'),rows)
    print('done',tag)
for ds in ['cifar100','imagenet-1k']:
    for model in (RESNET,MOBILE):run(ds,model)

