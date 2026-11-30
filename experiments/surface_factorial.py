"""Held-out 2x2 geometry/mass ablation with an actual d-dimensional bottleneck."""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from feature_splits import ROOT, RESNET, MOBILE, load
sys.path.insert(0,str(ROOT/"variational_curve/research/experiments"))
from raw_surface import squared, head, rate_at
from link import transmit, information

SCALES = np.geomspace(.3, 300, 24)


def run(samples, model, dataset, dim, book, seed, steps, folder):
    # ImageNet class grouping is fixed independently of data and outcomes.
    def labels(y):
        return y if dataset == "cifar100" else y // 50
    q, temperature = head(samples["fit"][0], labels(samples["fit"][1]),
                          samples["cal"][0], labels(samples["cal"][1]))
    t = lambda x: torch.as_tensor(x, device="cuda", dtype=torch.float32)
    features = {k:t(v[0]) for k,v in samples.items()}
    targets = {k:torch.cat((2*t(q(v[0])).sqrt(), math.sqrt(.1)*features[k]),1) for k,v in samples.items()}
    x = features["fit"]
    torch.manual_seed(seed)
    center = x.mean(0)
    _,_,basis = torch.pca_lowrank(x-center, q=dim, center=False, niter=5)
    basis = basis.detach()
    # Use one global scale estimated only on fit images for all 4 arms.
    factor = ((x-center).square().sum() / ((x-center)@basis).square().sum()).sqrt()
    reference = targets["fit"][:book]
    scale = t(SCALES)
    cost = {k:squared(z,reference) for k,z in targets.items()}
    folder.mkdir(parents=True,exist_ok=True)
    ids = samples["test"][2]
    arrays = {"id":ids}
    output = dict(model=model,dataset=dataset,dimension=dim,book=book,seed=seed,steps=steps,
                  temperature=temperature,scales=SCALES.tolist(),arms={})
    for arm in ("fixed","density","geometry","joint"):
        torch.manual_seed(seed)
        residual = nn.Sequential(nn.Linear(x.shape[1],128),nn.GELU(),nn.Linear(128,dim)).cuda()
        nn.init.zeros_(residual[-1].weight); nn.init.zeros_(residual[-1].bias)
        geom = arm in ("geometry","joint")
        mass = nn.Parameter(x.new_zeros(len(scale),book),requires_grad=arm in ("density","joint"))
        def encode(v):
            base = factor*((v-center)@basis)
            return base+residual(v) if geom else base
        params = (list(residual.parameters()) if geom else []) + ([mass] if mass.requires_grad else [])
        if params:
            opt = torch.optim.Adam(params,lr=.002)
            for step in range(steps):
                idx = torch.randint(len(x),(256,),device=x.device)
                sl = step % len(scale)
                prior = mass[sl].log_softmax(0)
                logw = (prior-scale[sl]*squared(encode(x[idx]),encode(x[:book]))).log_softmax(1)
                loss = (logw.exp()*(logw-prior+scale[sl]*cost["fit"][idx])).sum(1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            pts = []
            # Predeclared physical comparison scale, identical across methods.
            ix = int(np.abs(np.log(SCALES)-np.log(10)).argmin())
            e = squared(encode(features["test"]),encode(x[:book]))
            for sl, s in enumerate(scale):
                w = (mass[sl].log_softmax(0)-s*e).softmax(1)
                pts.append([float(information(w)),float((w*cost["test"]).sum(1).mean())])
                if sl == ix:
                    gen = torch.Generator(device=x.device).manual_seed(31415)
                    u = torch.rand(len(w),1,device=x.device,generator=gen)
                    ind = (w.cumsum(1)<u).sum(1).clamp_max(book-1)
                    for ch in ("awgn","rayleigh"):
                        for db in (0,5,10,15):
                            rx,_=transmit(ind,int(math.log2(book)),ch,db,gen.manual_seed(21415))
                            arrays[f"{arm}_{ch}_{db}"] = cost["test"].gather(1,rx[:,None]).flatten().cpu().numpy()
            output["arms"][arm] = dict(curve=pts,rate_at={str(d):rate_at(pts,d) for d in [1,1.25,1.5,2,2.5,3,3.5]},
                                       uses_per_sample=int(math.log2(book)))
            torch.save(dict(basis=basis.cpu(),center=center.cpu(),factor=factor.cpu(),mass=mass.cpu(),
                            residual=residual.state_dict() if geom else None), folder/(arm+".pt"))
    np.savez_compressed(folder/"paired.npz",**arrays)
    tmp=folder/"summary.tmp"; tmp.write_text(json.dumps(output,allow_nan=False)); tmp.replace(folder/"summary.json")


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--steps",type=int,default=3000)
    args=ap.parse_args()
    for dataset in ("cifar100","imagenet-1k"):
        for model in (RESNET,MOBILE):
            samples=load(dataset,model)
            grid=[(d,b) for d in (8,16,32) for b in (16,64,256)] if dataset=="cifar100" else [(16,64)]
            for dim,book in grid:
                for seed in (1115,1116,1117):
                    folder=args.out/dataset/model/f"d{dim}-m{book}"/str(seed)
                    if not (folder/"summary.json").exists():
                        print(folder,flush=True)
                        run(samples,model,dataset,dim,book,seed,args.steps,folder)
