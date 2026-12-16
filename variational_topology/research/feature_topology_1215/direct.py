"""Minimize the cost of answering queries after the channel, using fit data only."""
import sys
import numpy as np
import torch as t
from costs import costs, channel
from train import TAGS, ROOT, SEEDS, base, network

DIRECT = ('semantic','joint','query')


def optimize(tag,x,z,seed,ck,steps,folder,d,q,multi=False):
    # Normalize by fit population cost under uniform indexing.
    A = t.as_tensor(channel('awgn',5),device=x.device,dtype=x.dtype)
    D,Q = [t.as_tensor(c/c.mean(),device=x.device,dtype=x.dtype)@A.T for c in (d,q)]
    init = ((x-ck['center'])@ck['basis'])*ck['factor']
    rng = np.random.default_rng(seed)
    batches = t.as_tensor(rng.integers(len(x),size=(steps,256)),device=x.device)
    recipes = [('multi',(D+Q)*.5)] if multi else zip(DIRECT,[D,(D+Q)*.5,Q])
    for name,cost in recipes:
        target = folder/f'{tag}_{seed}_{name}.pt'
        if target.exists():
            continue
        t.manual_seed(seed)
        model = network(x.shape[1],init.shape[1],x.device)
        optimizer = t.optim.Adam(model.parameters(),lr=.002)
        trace = []
        for idx in batches:
            a = init[:64]+model(x[:64])
            f = init[idx]+model(x[idx])
            logits = 2*f@a.T-a.square().sum(1)
            logw = logits.log_softmax(1)
            loss = (logw.exp()*(logw+10*cost[idx])).sum(1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            trace.append(loss.detach())
        trace = t.stack(trace).cpu().numpy()
        assert np.isfinite(trace).all()
        t.save(dict(residual=model.cpu().state_dict(),steps=steps,trace=trace.tolist()),target.with_suffix('.tmp'))
        target.with_suffix('.tmp').replace(target)
        print(tag,seed,name,steps,float(trace[:100].mean()),float(trace[-100:].mean()),flush=True)


if __name__ == '__main__':
    import synthetic
    real = '--real' in sys.argv
    t.set_num_threads(1)
    if real:
        t.cuda.set_per_process_memory_fraction(.018)
        t.backends.cuda.matmul.allow_tf32=False
    for tag in (TAGS if real else synthetic.TAGS):
        data = np.load(ROOT/(tag+'.npz')) if real else synthetic.make(tag)
        x = t.from_numpy(data['fit']).to('cuda' if real else 'cpu')
        z = data['fit_z']
        d,q = costs(z,z)
        for seed in SEEDS:
            ck = base(tag,seed,'cuda') if real else synthetic.base(x)
            optimize(tag,x,z,seed,ck,3000 if real else 1200,ROOT if real else synthetic.OUT,d,q)
    if real:
        print('peak CUDA allocated bytes',t.cuda.max_memory_allocated())
