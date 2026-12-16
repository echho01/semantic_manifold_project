"""Two-stage RTD autoencoders and link-aware topology transfer."""
import copy, time, json, platform, argparse
from rtd import HERE, OLD, loss
import numpy as np
import torch as t
from torch import nn
import train, synthetic
from costs import channel
from scipy.spatial.distance import cdist
from train import TAGS, SEEDS, network

CACHE=HERE/'models'
SYN=('ring','sphere','moons','bridge')
NEW=('ae','rtdae','ae123','sem_ctrl','link1','link123')
BASE=('fixed','topoae','dense','lite','semantic','multi')
REALBASE=('msa','full','geometry','joint','query')


def make(tag):
    if tag in TAGS:
        return np.load(OLD/(tag+'.npz'))
    if tag in synthetic.TAGS:
        return synthetic.make(tag)
    rng=np.random.default_rng(1215)
    n=8192
    z=rng.normal(size=(n,2 if tag=='ring' else 3))
    z/=np.linalg.norm(z,axis=1,keepdims=True)
    z*=1+.015*rng.normal(size=(n,1))
    core=np.column_stack([z,np.sin(3*z),np.cos(3*z)])
    x=np.column_stack([core,.42*rng.normal(size=(n,32-core.shape[1]))])
    x=(x@np.linalg.qr(rng.normal(size=(32,32)))[0]).astype('f')
    return {k:a[s] for s,part in [(slice(4096),'fit'),(slice(4096,5120),'val'),(slice(5120,None),'test')]
            for k,a in [(part,x),(part+'_z',z.astype('f'))]}


def init(tag,seed,x):
    return train.base(tag,seed,x.device) if tag in TAGS else synthetic.base(x)


def train_seed(tag,seed,x,z,ck,steps,link):
    start=time.time()
    arms=NEW[3:] if link else NEW[:3]
    def path(arm):
        return CACHE/f'{tag}_{seed}_{arm}.pt'
    if all(path(a).exists() for a in arms):
        return
    dev=x.device
    base=((x-ck['center'])@ck['basis'])*ck['factor']
    t.manual_seed(seed)
    enc=network(x.shape[1],base.shape[1],dev)
    dec=nn.Sequential(nn.Linear(base.shape[1],128),nn.GELU(),nn.Linear(128,z.shape[1])).to(dev)
    params=list(enc.parameters())+([] if link else list(dec.parameters()))
    opt=t.optim.Adam(params,lr=.002)
    rng=np.random.default_rng(seed)
    B=256 if link else 64
    batches=t.as_tensor(rng.integers(len(x),size=(steps,B)),device=dev)
    if link:
        P=t.tensor(channel('awgn',5),dtype=x.dtype,device=dev)
        D=cdist(z.cpu().numpy(),z[:64].cpu().numpy(),'sqeuclidean')
        cost=t.tensor(D/D.mean(),dtype=x.dtype,device=dev)@P.T
        anchors=P@z[:64]
    def step(idx,group=None,degree=0):
        h=base[idx]+enc(x[idx])
        if link:
            a=base[:64]+enc(x[:64])
            lw=(2*h@a.T-a.square().sum(1)).log_softmax(1)
            rec=(lw.exp()*(lw+10*cost[idx])).sum(1).mean()
        else:
            rec=.5*(dec(h)-z[idx]).square().sum(1).mean()
        reg=rec.new_zeros(3)
        if degree:
            v=base[group]+enc(x[group])
            if link:
                v=(2*v@a.T-a.square().sum(1)).softmax(1)@anchors
            vals=loss(z[group],v,degree)
            reg[:degree]=vals
        obj=rec+(.12 if link else .1)*(reg[0]+2*reg[1]+4*reg[2])
        opt.zero_grad(set_to_none=True)
        obj.backward()
        opt.step()
        return t.cat([rec.detach().reshape(1),reg.detach()])
    warm=steps-300
    history=[]
    for idx in batches[:warm]:
        history.append(step(idx))
    snap=copy.deepcopy((enc.state_dict(),dec.state_dict(),opt.state_dict()))
    sample=t.as_tensor(np.stack([rng.choice(len(x),16,replace=False) for _ in range(300)]),device=dev)
    for arm,degree in zip(arms,(0,1,3)):
        if path(arm).exists():
            continue
        e,d,o=copy.deepcopy(snap)
        enc.load_state_dict(e)
        dec.load_state_dict(d)
        opt.load_state_dict(o)
        tail=[step(idx,group,degree) for idx,group in zip(batches[warm:],sample)]
        trace=t.stack(history+tail).cpu().numpy()
        assert np.isfinite(trace).all()
        ckout=dict(residual=enc.state_dict(),decoder=dec.state_dict() if not link else None,
                   trace=trace.tolist(),warm=warm,steps=steps,seed=seed,arm=arm)
        tmp=path(arm).with_suffix('.tmp')
        t.save(ckout,tmp)
        tmp.replace(path(arm))
        print(tag,seed,arm,'last100',trace[-100:].mean(0).round(5),
              'positive', (trace[-300:,1:]>1e-6).sum(0),round(time.time()-start,1),flush=True)


def run(real,tags):
    CACHE.mkdir(exist_ok=True)
    t.set_num_threads(1)
    if real:
        t.cuda.set_per_process_memory_fraction(.012)
        t.backends.cuda.matmul.allow_tf32=False
    ver=dict(python=platform.python_version(),torch=t.__version__,numpy=np.__version__,
             gpu=t.cuda.get_device_name(0) if real else 'cpu')
    print(ver,flush=True)
    for tag in tags:
        data=make(tag)
        x,z=[t.from_numpy(data[k]).to('cuda' if real else 'cpu') for k in ('fit','fit_z')]
        for seed in SEEDS:
            ck=init(tag,seed,x)
            for link in (False,True):
                train_seed(tag,seed,x,z,ck,3000 if real else 1200,link)
    if real:
        print('peak bytes',t.cuda.max_memory_allocated())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--real',action='store_true')
    parser.add_argument('--tags',nargs='+')
    args=parser.parse_args()
    run(args.real,args.tags or (TAGS if args.real else SYN))
