"""Pinned local CIFAR-100 splits. Run from project root. See experiment notes for dependencies."""
import csv, json, sys, hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.spatial.distance import cdist
from scipy.special import softmax, logsumexp, entr
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
ROOT = Path(__file__).resolve().parents[1]
TOP = ROOT/'variational_topology/research'
RTD = TOP/'rtd_channel_1215'
sys.path[:0] = [str(ROOT/'manifold_rd/research/experiments'),str(RTD),str(TOP/'feature_topology_1215')]
from semasia_io import RESNET, MOBILE, shard_file, metadata, features
from costs import channel
from assignment import solve, split, norm

def data(model):
    tag = 'cifar100_'+model.split('.')[0]
    meta = json.loads((TOP/'feature_topology_1215'/(tag+'.json')).read_text())
    rng = np.random.default_rng(20261118)
    xs = {}
    for part in ('train','test'):
        shard = shard_file(ROOT/'manifold_rd/research/data/semasia',model,part,False)
        table = metadata(shard,model)
        v = table[rng.permutation(len(table))[:12288 if part=='train' else 10000]]
        x = features(shard,v[:,0]).astype('f')
        if part=='train':
            fit,cal,val = np.split(x,[8192,10240])
            y, yc, _ = np.split(v[:,2],[8192,10240])
            xs.update(fit=fit,val=val)
        else:
            xs.update(test=x)
    for k,u in xs.items():
        assert hashlib.sha256(u.tobytes()).hexdigest()==meta['sha256'][k], k
    clf = LogisticRegression(C=10.,max_iter=400,tol=1e-6).fit(fit,y)
    l = clf.decision_function(cal)
    def nll(logt):
        a=l/np.exp(logt)
        return np.mean(logsumexp(a,axis=1)-a[np.arange(len(a)),yc])
    t=np.exp(minimize_scalar(nll,bounds=np.log([.1,10]),method='bounded').x)
    print(tag,t,meta['temperature'],flush=True)
    assert abs(t-meta['temperature'])<.001
    zs={k:np.column_stack([2*np.sqrt(softmax(clf.decision_function(x)/t,axis=1)),np.sqrt(.1)*x]) for k,x in xs.items()}
    return tag,xs,zs

def projection(tag,x,z):
    C=cdist(z['test'],z['fit'][:64],'sqeuclidean')
    def info(w):
        return (entr(w.mean(0)).sum()-entr(w).sum()/len(w))/np.log(2)
    for name,v in [('PCA',x),('lift-PCA',z),('lift',z)]:
        if 'PCA' in name:
            cov=np.cov(v['fit'].T)
            b=np.linalg.eigh(cov)[1][:,-16:]
            v={key:q@b for key,q in v.items()}
        d,e=[cdist(v[k],v['fit'][:64],'sqeuclidean') for k in ('val','test')]
        s=brentq(lambda s:info(softmax(-s*d,axis=1))-4,0,1e5)
        w=softmax(-s*e,axis=1)
        for ch,db in [('clean',-1),('awgn',0),('awgn',10),('rayleigh',10)]:
            yield dict(tag=tag,method=name,s=s,I=info(w),channel=ch,db=db,D=((w@channel(ch,db))*C).sum()/len(w))

def blocks(tag,z):
    book=z['fit'][:64]
    for i,q in enumerate(z['test'][:2048].reshape(128,16,-1)):
        a=norm(cdist(q,q))
        rng=np.random.default_rng(20261216+i)
        noise=rng.normal(size=(16,16,6))
        power=rng.exponential(size=(16,16,1))
        for method in ('nearest','merge','cone'):
            idx,count=solve(q,book,method)
            for ch,g,db in [('clean',1.,None),('awgn5',1.,5),('rayleigh10',power,10)]:
                ids=idx[None,:] if db is None else idx ^ ((noise < -np.sqrt(2*g*10**(db/10)))@2**np.arange(6))
                obs=[]
                for j in ids:
                    r=book[j]
                    obs.append(dict(**split(a,norm(cdist(r,r)),64),D=((q-r)**2).sum()/16,used=len(np.unique(j))))
                yield dict(tag=tag,n=16,block=i,M=64,method=method,channel=ch,evaluations=count,
                           **{k:np.mean([v[k] for v in obs]) for k in obs[0]})

def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

if __name__=='__main__':
    with threadpool_limits(2):
        p,b=[],[]
        for model in (RESNET,MOBILE):
            tag,x,z=data(model)
            p.extend(projection(tag,x,z))
            print([r for r in p if r['tag']==tag and r['channel']=='awgn' and r['db']==10],flush=True)
            b.extend(blocks(tag,z))
        write(ROOT/'variational_curve/research/results/projection.csv',p)
        write(RTD/'assignment_cifar.csv',b)
