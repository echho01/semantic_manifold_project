"""H0 feature transfer. No dependence on validation or test features during training."""
import json
import time
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
import torch as t
from torch import nn

ROOT = Path(__file__).resolve().parent
SEEDS = (1115, 1116, 1117)
ARMS = ('topoae', 'dense', 'lite')
TAGS = [ds+'_'+m for ds in ('cifar100','imagenet-1k') for m in ('resnet18','mobilenetv3_small_100')]


def tree(d):
    # Uniform shift also retains zero-length edges between duplicates in scipy.
    tr = minimum_spanning_tree(np.triu(d.astype(float)+1.e-6, 1)).tocoo()
    assert len(tr.data) == len(d)-1
    return tr.row.astype('int64')*len(d) + tr.col


def network(dim, width, device):
    net = nn.Sequential(nn.Linear(dim,128),nn.GELU(),nn.Linear(128,width)).to(device)
    nn.init.zeros_(net[2].weight)
    nn.init.zeros_(net[2].bias)
    return net


def distance(z):
    d = t.cdist(z,z)
    return (d+d.T)*.5*(1-t.eye(len(z),device=z.device))


def objective(a,b,arm):
    if arm == 'dense':
        return (a-b).square().sum()/(len(a)*(len(a)-1))
    if arm == 'lite':
        a = a / t.quantile(a,.9).clamp_min(1.e-8)
        b = b / t.quantile(b,.9).clamp_min(1.e-8)
        mats = t.stack([a,b,t.minimum(a,b)])
    else:
        assert arm == 'topoae'
        mats = t.stack([a,b])
    indices = np.stack([tree(d) for d in mats.detach().cpu().numpy()])
    edges = t.as_tensor(indices,device=b.device)
    if arm == 'lite':
        x,y,z = mats.flatten(1).gather(1,edges).mean(1).unbind()
        return (x+y)*.5-z
    return (a-b).flatten()[edges].square().mean()


def base(tag,seed,device):
    meta = json.loads((ROOT/(tag+'.json')).read_text())
    folder = ROOT.parent/'server'/'paper2'/meta['dataset']/meta['model']/'d16-m64'/str(seed)
    return t.load(folder/'fixed.pt', map_location=device, weights_only=True)


def fit(tag,seed,x,z,ck,steps,folder):
    rng = np.random.default_rng(seed)
    batch = t.as_tensor(np.stack([rng.choice(len(x),64,replace=False) for _ in range(steps)]),device=x.device)
    init = ((x-ck['center'])@ck['basis'])*ck['factor']
    for arm in ARMS:
        target = folder/f'{tag}_{seed}_{arm}.pt'
        if target.exists():
            continue
        t.manual_seed(seed)
        model = network(x.shape[1], init.shape[1], x.device)
        optimizer = t.optim.Adam(model.parameters(),lr=.002)
        trace = []
        tic = time.time()
        for idx in batch:
            a = distance(z[idx])
            b = distance(init[idx]+model(x[idx]))
            loss = objective(a,b,arm)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            trace.append(loss.detach())
        trace = t.stack(trace).cpu().numpy()
        assert np.isfinite(trace).all() and trace.min()>-1.e-5
        t.save(dict(residual=model.cpu().state_dict(), steps=steps, trace=trace.tolist()),target.with_suffix('.tmp'))
        target.with_suffix('.tmp').replace(target)
        print(tag,seed,arm,steps,round(float(trace[:100].mean()),6),round(float(trace[-100:].mean()),6),
              round(time.time()-tic,2),flush=True)


if __name__ == '__main__':
    t.cuda.set_per_process_memory_fraction(.018)
    t.backends.cuda.matmul.allow_tf32=False
    print(t.cuda.get_device_name(0),t.__version__)
    for tag in TAGS:
        data = np.load(ROOT/(tag+'.npz'))
        x,z = (t.from_numpy(data[k]).cuda() for k in ['fit','fit_z'])
        for seed in SEEDS:
            fit(tag,seed,x,z,base(tag,seed,'cuda'),3000,ROOT)
    print('peak CUDA allocated bytes',t.cuda.max_memory_allocated())
