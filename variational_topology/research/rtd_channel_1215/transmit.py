"""Evaluate the exact one-point costs. Save matched hard decisions for point-cloud metrics."""
import sys,time,csv
import numpy as np
import torch as t
from scipy.spatial.distance import cdist
from scipy.special import softmax
from learn import OLD,HERE,NEW,BASE,REALBASE,TAGS,SEEDS,SYN,init,make,CACHE,network,synthetic
from evaluate import checkpoint,info,calibrate,save
from costs import costs,channel

GROUPS=32
SIZE=64
SAMPLES=GROUPS*SIZE
CHANNELS=[('clean',-1)]+[(ch,db) for ch in ['awgn','rayleigh'] for db in [0,5,10,15]]
DATA=HERE/'packets'


def names(tag):
    return BASE+(REALBASE if tag in TAGS else ('joint','query'))+('rtd',)+NEW


def load_state(tag,seed,arm):
    if arm in NEW+('rtd',) or tag in ('sphere','ring'):
        folder=CACHE
    elif tag in TAGS:
        folder=OLD
    else:
        folder=synthetic.OUT
    return checkpoint(tag,seed,arm,folder)


def draw(W,seed):
    # Common encoding coin, exponential power and Gaussian hard-decision noise.
    rng=np.random.default_rng(15300+seed)
    tx=(W[:SAMPLES].cumsum(1)<rng.random((SAMPLES,1))).sum(1).clip(max=63)
    power=rng.exponential(size=(SAMPLES,1))
    noise=rng.standard_normal((SAMPLES,6))
    out=[tx]
    for ch,db in CHANNELS[1:]:
        g=power if ch=='rayleigh' else 1.
        flips=noise < -np.sqrt(2*g*10**(db/10))
        out.append(tx^(flips@(2**np.arange(6))))
    return np.asarray(out,dtype=np.uint8)


@t.no_grad()
def run(tag):
    data=make(tag)
    real=tag in TAGS
    x,val,test=[t.from_numpy(data[k]) for k in ('fit','val','test')]
    fit,z=data['fit_z'],data['test_z']
    D,Q=costs(z,fit)
    H=np.mean([costs(z,fit,64*i)[1] for i in range(10,18)],axis=0)
    old={}
    if tag not in ('ring','sphere'):
        prev=(OLD/'verified' if real else OLD)/(tag+'_results.csv')
        for r in csv.DictReader(prev.open()):
            old[int(r['seed']),r['arm'],r['channel'],int(r['db'])]=[float(r[k]) for k in ('D','Q','hold')]
    Ps=[channel(ch,db) for ch,db in CHANNELS]
    np.savez(DATA/(tag+'.npz'),src=z[:SAMPLES],anchors=fit[:64],ids=data['id'][:SAMPLES] if real else np.arange(SAMPLES))
    rows=[]
    for seed in SEEDS:
        ck=init(tag,seed,x)
        for arm in names(tag):
            state=load_state(tag,seed,arm)
            net=network(x.shape[1],ck['basis'].shape[1],'cpu')
            if state is not None:
                net.load_state_dict(state['residual'])
            def encode(v):
                return (((v-ck['center'])@ck['basis'])*ck['factor']+net(v)).numpy()
            h,a=encode(test),encode(x[:64])
            ve=cdist(encode(val),a,'sqeuclidean')
            scale=calibrate(ve,4)
            vi=info(softmax(-scale*ve,axis=1))
            W=softmax(-scale*cdist(h,a,'sqeuclidean'),axis=1)
            I=info(W)
            rx=draw(W,seed)
            target=DATA/f'{tag}_{seed}_{arm}.npz'
            np.savez(target.with_suffix('.tmp.npz'),rx=rx,h=h[:SAMPLES])
            target.with_suffix('.tmp.npz').replace(target)
            for (ch,db),P in zip(CHANNELS,Ps):
                v=W@P
                cost=[np.einsum('ij,ij->',v,c)/len(v) for c in (D,Q,H)]
                prior=old.get((seed,arm,ch,db))
                err=max(abs(np.array(prior)-cost)) if prior else 0
                assert err<.0001,(tag,seed,arm,err)
                rows.append(dict(tag=tag,seed=seed,arm=arm,ch=ch,db=db,I=I,valI=vi,scale=scale,
                                 D=cost[0],Q=cost[1],hold=cost[2],replay=err,n=len(v)))
            print(tag,seed,arm,round(vi,5),round(I,5),flush=True)
    save(HERE/f'{tag}_cost.csv',rows)


if __name__=='__main__':
    DATA.mkdir(exist_ok=True)
    t.set_num_threads(1)
    for tag in TAGS if '--real' in sys.argv else SYN:
        run(tag)
