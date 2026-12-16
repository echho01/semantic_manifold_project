"""Standalone symmetrized RTD, plus old controls for new synthetic datasets."""
from learn import *
from costs import costs
import direct


def run(real):
    CACHE.mkdir(exist_ok=True)
    t.set_num_threads(1)
    if real:
        t.cuda.set_per_process_memory_fraction(.012)
        t.backends.cuda.matmul.allow_tf32=False
        print(t.cuda.get_device_name(0))
    for tag in TAGS if real else SYN:
        data=make(tag)
        x,z=[t.from_numpy(data[k]).to('cuda' if real else 'cpu') for k in ('fit','fit_z')]
        steps=3000 if real else 1200
        new=tag in ('ring','sphere')
        if new:
            d,q=costs(data['fit_z'],data['fit_z'])
            qm=np.mean([costs(data['fit_z'],data['fit_z'],64*i)[1] for i in (1,3,4,5,6,7,8,9)],axis=0)
        for seed in SEEDS:
            ck=init(tag,seed,x)
            path=CACHE/f'{tag}_{seed}_rtd.pt'
            if not path.exists():
                rng=np.random.default_rng(seed)
                batch=t.as_tensor(np.stack([rng.choice(len(x),16,replace=False) for _ in range(steps)]),device=x.device)
                t.manual_seed(seed)
                base=((x-ck['center'])@ck['basis'])*ck['factor']
                net=network(x.shape[1],base.shape[1],x.device)
                opt=t.optim.Adam(net.parameters(),lr=.002)
                trace=[]
                for idx in batch:
                    obj=loss(z[idx],base[idx]+net(x[idx]),1)[0]
                    opt.zero_grad(set_to_none=True)
                    obj.backward()
                    opt.step()
                    trace.append(obj.detach())
                trace=t.stack(trace).cpu().numpy()
                assert np.isfinite(trace).all()
                t.save(dict(residual=net.cpu().state_dict(),trace=trace.tolist(),steps=steps),path.with_suffix('.tmp'))
                path.with_suffix('.tmp').replace(path)
                print(tag,seed,'rtd',trace[:100].mean(),trace[-100:].mean(),flush=True)
            if new:
                train.fit(tag,seed,x,z,ck,steps,CACHE)
                direct.optimize(tag,x,z,seed,ck,steps,CACHE,d,q)
                direct.optimize(tag,x,z,seed,ck,steps,CACHE,d,qm,multi=True)
    if real:
        print('peak bytes',t.cuda.max_memory_allocated())


if __name__=='__main__':
    import sys
    run('--real' in sys.argv)
