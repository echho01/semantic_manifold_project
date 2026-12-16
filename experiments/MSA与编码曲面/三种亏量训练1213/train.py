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
device='cuda'
t.cuda.set_per_process_memory_fraction(.035)
t.backends.cuda.matmul.allow_tf32=False
old=out.parent/'msa_link_1213'
def run(ds,model):
    tag=ds+'_'+model.split('.')[0]
    if (out/(tag+'_results.csv')).exists(): return
    print('loading',tag)
    data=load(ds,model)
    X,y,_=data['fit']; C,yc,_=data['cal']; T,_,ids=data['test']
    if ds!='cifar100': y=y//50;yc=yc//50
    q,temp=head(X,y,C,yc)
    print('head',temp)
    x=t.from_numpy(X).cuda()
    val=t.from_numpy(data['val'][0]).cuda()
    test=t.from_numpy(T).cuda()
    def lift(z):
        return t.cat([2*t.tensor(q(z.cpu().numpy()),device=device).float().sqrt(),.1**.5*z],1)
    anchor=lift(x[:64])
    cost=squared(lift(test),anchor).cpu().numpy().astype(float)
    fitcost=squared(lift(x),anchor)
    vcost=squared(lift(val),anchor)
    def tangent(points,train):
        for i,z in enumerate(points.split(256)):
            dist=t.cdist(z,x)
            if train:
                r=t.arange(len(z),device=device)
                dist[r,i*256+r]=float('inf')
            nb=x[dist.topk(32,largest=False).indices]
            dx=nb-nb.mean(1,keepdim=True)
            E=t.linalg.eigh((dx@dx.mT).cpu()).eigenvectors[:,:,-4:].cuda()
            B=t.linalg.qr((dx.mT@E).cpu()).Q.mT.cuda()
            plus=(z[:,None]+.001*B).flatten(0,1)
            minus=(z[:,None]-.001*B).flatten(0,1)
            j=((lift(plus)-lift(minus))/.002).reshape(len(z),4,-1).double()
            R=t.linalg.cholesky(j@j.mT)
            yield t.linalg.solve_triangular(R,B.double(),upper=False).float()
    U=t.cat(list(tangent(x,True)))
    print('training tangents',U.shape)
    prev=np.load(old/(tag+'.npz'))
    assert np.array_equal(ids,prev['id'])
    rows=[]; raw=dict(id=ids);models=[]
    for seed in (1115,1116,1117):
        path=Path('runs/server/paper2')/ds/model/'d16-m64'/str(seed)
        meta=json.loads((path/'summary.json').read_text())
        assert meta['steps']==3000
        def loadck(arm):
            return t.load(path/(arm+'.pt'),map_location=device,weights_only=True)
        ck=loadck('fixed')
        assert not ck['mass'].any()
        for arm in ('direction','full','hybrid','msa','geometry'):
            t.manual_seed(seed)
            def make():
                return nn.Sequential(nn.Linear(x.shape[1],128),nn.GELU(),nn.Linear(128,16)).cuda()
            net=make()
            nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)
            M=ck['basis']*ck['factor']
            def metric(z,u,base,net):
                v=net[0](z)
                grad=.5*(1+t.erf(v/math.sqrt(2)))+v*t.exp(-.5*v*v)/math.sqrt(2*math.pi)
                D=base+((u@net[0].weight.T)*grad[:,None,:])@net[2].weight.T
                eig=t.linalg.eigvalsh((D@D.mT).cpu().double())
                return eig.reciprocal()
            base=U@M
            opt=t.optim.Adam(net.parameters(),lr=.002)
            target=out/(tag+'_'+str(seed)+'_'+arm+'.pt')
            if arm=='msa':target=out.parent/'msa_train_1213'/(tag+'_'+str(seed)+'.pt')
            if arm=='geometry':target=path/'geometry.pt'
            if not target.exists():
                assert arm not in ('msa','geometry')
                tic=time.time(); trace=[]
                with t.enable_grad():
                    for step in range(3000):
                        idx=t.randint(len(x),(256,),device=device)
                        lam=metric(x[idx],U[idx],base[idx],net)
                        avg=lam.mean(1)
                        direction=2*avg.log().mean()-.5*lam.log().sum(1).mean()
                        full=2*avg.mean().log()-.5*lam.log().sum(1).mean()
                        loss=direction if arm=='direction' else full
                        if arm=='hybrid':
                            sl=step%24
                            s0=float(SCALES[sl])
                            def embed(z):return ((z-ck['center'])@ck['basis'])*ck['factor']+net(z)
                            logits=-s0*squared(embed(x[idx]),embed(x[:64]))
                            logw=logits.log_softmax(1)
                            rd=(logw.exp()*(logw+math.log(64)+s0*fitcost[idx])).sum(1).mean()
                            loss=full+rd.cpu()
                        opt.zero_grad();loss.backward();opt.step()
                        trace.append(loss.item())
                        if step in [99,999,1999,2999]: print(tag,seed,arm,step,round(np.mean(trace[-100:]),5),round(time.time()-tic,1))
                assert np.isfinite(trace).all()
                t.save(dict(**{**ck,'residual':net.state_dict()},trace=trace),target.with_suffix('.tmp'))
                target.with_suffix('.tmp').replace(target)
    
            c=t.load(target,map_location=device,weights_only=True)
            assert t.equal(c['basis'],ck['basis']) and not c['mass'].any()
            net.load_state_dict(c['residual'])
            models.append((seed,arm,c,net,[]))
    del U,base
    print('evaluating',tag)
    for z,u in zip(test.split(256),tangent(test,False)):
        for seed,arm,c,n,l in models:
            l.append(metric(z,u,u@(c['basis']*c['factor']),n).numpy())
    for seed,arm,c,n,l in models:
        def enc(z):return ((z-c['center'])@c['basis'])*c['factor']+n(z)
        va=squared(enc(val),enc(x[:64]))
        vaD=[float(((c['mass'][j]-v*va).softmax(1)*vcost).sum(1).mean()) for j,v in enumerate(SCALES)]
        e=squared(enc(test),enc(x[:64])).cpu().numpy().astype(float)
        L=np.concatenate(l)
        assert np.isfinite(L).all() and L.min()>0
        d=1-np.sqrt(L.min(1)/L.max(1))
        direction=2*np.log2(L.mean(1)).mean()-.5*np.log2(L).sum(1).mean()
        full=2*np.log2(L.mean())-.5*np.log2(L).sum(1).mean()
        raw[f'{seed}_{arm}_lambda']=L
        from scipy.optimize import brentq
        def info(w):return (w*np.log2(np.maximum(w,1e-300)/np.maximum(w.mean(0),1e-300))).sum()/len(w)
        V=va.cpu().numpy().astype(float)
        fn=lambda r: info(softmax(-r*V,axis=1))-4
        r=brentq(fn,0,1e5) if fn(1e5)>0 else 1e5
        for setting,scale in [('common',s),('calibrated',SCALES[np.argmin(vaD)]),('val4',r),('hard',np.inf)]:
            W=softmax(-scale*e,axis=1) if setting!='hard' else np.eye(64)[e.argmin(1)]
            I=info(W)
            VI=fn(scale)+4 if setting!='hard' else info(np.eye(64)[V.argmin(1)])
            for ch,db,P in K:
                err=np.einsum('ij,ij->i',W@P,cost)
                if setting=='common' and arm=='geometry':
                    assert abs(err.mean()-prev[f'{seed}_{arm}_global_{ch}_{db}'].mean())<.001
                rows.append(dict(dataset=ds,model=model,seed=seed,arm=arm,setting=setting,scale=scale,msa=d.mean(),direction=direction,spatial=full-direction,defect=full,channel=ch,db=db,D=err.mean(),I=I,valI=VI))
                raw[f'{seed}_{arm}_{setting}_{ch}_{db}']=err.astype('f')
    np.savez_compressed(out/(tag+'.npz'),**raw)
    save(out/(tag+'_results.csv'),rows)
    print('done',tag,t.cuda.max_memory_allocated())
for model in (RESNET,MOBILE):run(sys.argv[1],model)

