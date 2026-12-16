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
def run(ds,model):
    tag=ds+'_'+model.split('.')[0]
    print('loading',tag)
    data=load(ds,model)
    X,y,_=data['fit']; C,yc,_=data['cal']; T,_,ids=data['test']
    if ds!='cifar100': y=y//50;yc=yc//50
    q,temp=head(X,y,C,yc)
    print('head',temp)
    x=t.from_numpy(X)
    pts=t.from_numpy(np.vstack([data['val'][0][:512],T]))
    def lift(z):
        return t.cat([2*t.tensor(q(z.numpy())).float().sqrt(),.1**.5*z],1)
    cost=squared(lift(pts[512:]),lift(x[:64])).numpy().astype(float)
    A={};rows=[];stats=[];raw={'id':ids}
    for seed in (1115,1116,1117):
        path=Path('runs/server/paper2')/ds/model/'d16-m64'/str(seed)
        meta=json.loads((path/'summary.json').read_text())
        assert np.array_equal(np.load(path/'paired.npz')['id'],ids)
        for arm in ('fixed','density','geometry','joint'):
            ck=t.load(path/(arm+'.pt'),map_location='cpu',weights_only=True)
            net=None
            if ck['residual'] is not None:
                net=t.nn.Sequential(t.nn.Linear(x.shape[1],128),t.nn.GELU(),t.nn.Linear(128,16))
                net.load_state_dict(ck['residual'])
            def enc(z,c=ck,n=net):
                base=((z-c['center'])@c['basis'])*c['factor']
                return base if n is None else base+n(z)
            A[seed,arm]=(enc,ck['mass'][ix].numpy(),meta['arms'][arm]['curve'][ix],[])
    for i,z in enumerate(pts.split(256)):
        nb=x[t.cdist(z,x).topk(32,largest=False).indices]
        dx=nb-nb.mean(1,keepdim=True)
        E=t.linalg.eigh(dx@dx.mT).eigenvectors[:,:,-4:]
        B=t.linalg.qr(dx.mT@E).Q.mT
        plus=(z[:,None]+.001*B).flatten(0,1)
        minus=(z[:,None]-.001*B).flatten(0,1)
        def metric(f):
            j=((f(plus)-f(minus))/.002).reshape(len(z),4,-1).double()
            return j@j.mT
        g=metric(lift)
        for key,(enc,_,__,ls) in A.items():
            h=metric(enc)
            v,U=t.linalg.eigh(h)
            assert (v[:,0]>1e-8*v[:,-1]).all()
            R=U*v.rsqrt()[:,None,:]
            ls.append(t.linalg.eigvalsh(R.mT@g@R).numpy())
        if i%20==0:print('PCA batch',i)
    perm=np.random.default_rng(1213).permutation(len(T))
    for (seed,arm),(enc,prior,orig,ls) in A.items():
        lam=np.vstack(ls)
        assert lam.min()>0
        a=lam.mean(1)
        k=np.clip(a[512:]/np.exp(np.log(a[:512]).mean()),.25,4)
        L=lam[512:]; b=a[512:]
        d=1-np.sqrt(L[:,0]/L[:,-1])
        direction=.5*np.log2(b[:,None]/L).sum(1).mean()
        scale=2*(np.log2(b.mean())-np.log2(b).mean())
        e=squared(enc(pts[512:]),enc(x[:64])).numpy().astype(float)
        key=f'{seed}_{arm}'
        raw[key+'_lam']=L;raw[key+'_k']=k
        common=dict(dataset=ds,model=model,seed=seed,arm=arm)
        stats.append(dict(**common,msa=d.mean(),direction=direction,scale=scale,defect=direction+scale,kmean=k.mean(),clip=((k==.25)|(k==4)).mean()))
        for variant,m in [('global',np.ones(len(T))),('local',k),('shuffle',k[perm])]:
            W=softmax(prior-s*e*m[:,None],axis=1)
            I=(W*np.log2(np.maximum(W,1e-300)/np.maximum(W.mean(0),1e-300))).sum()/len(T)
            for ch,db,P in K:
                err=np.einsum('ij,ij->i',W@P,cost)
                if variant=='global' and ch=='clean':
                    print(key,'replay',I-orig[0],err.mean()-orig[1])
                    assert max(abs(I-orig[0]),abs(err.mean()-orig[1]))<.005
                rows.append(dict(**common,variant=variant,channel=ch,db=db,D=err.mean(),I=I,rho=spearmanr(d,err).statistic))
                raw[f'{key}_{variant}_{ch}_{db}']=err.astype('f')
    np.savez_compressed(out/(tag+'.npz'),**raw)
    save(out/(tag+'_geometry.csv'),stats)
    save(out/(tag+'_link.csv'),rows)
    print('done',tag)
if __name__=='__main__':
    for ds in ['cifar100','imagenet-1k']:
        for model in [RESNET,MOBILE]:
            if not (out/(ds+'_'+model.split('.')[0]+'_link.csv')).exists():run(ds,model)

