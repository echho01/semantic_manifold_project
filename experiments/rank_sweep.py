"""Exact finite-cloud BA with matrix-vector updates and blocked diagnostics."""
import json
import sys
from pathlib import Path
import argparse
import numpy as np
import torch
from feature_splits import ROOT, load, MOBILE, RESNET
sys.path.insert(0,str(ROOT/"manifold_rd/research"))
from knowledge_cifar100 import calibrated_head
from rank_cifar100 import slope_summary


def solve_curve(q, betas, max_iter=3000):
    p=torch.as_tensor(q,device="cuda",dtype=torch.float64).clamp_min(1e-12)
    p=p/p.sum(1,keepdim=True)
    logp=p.log2()
    n=len(p)
    c=p.new_empty(n,n)
    for start in range(0,n,512):
        sl=slice(start,start+512)
        c[sl]=((p[sl]*logp[sl]).sum(1,keepdim=True)-p[sl]@logp.T).clamp_min(0)
    out=[]
    for beta in betas:
        # Contiguous row-major matrix; GEMV avoids forming W on each BA iteration.
        kernel=torch.exp2(-float(beta)*c)
        prior=p.new_full((n,),1/n)
        for iteration in range(max_iter):
            z=kernel@prior
            gain=(kernel.T@z.reciprocal())/n
            log_gain=gain.max().log2()
            if iteration%20==0 and float(log_gain)<=1e-5:
                break
            if iteration+1<max_iter:
                prior=(prior*gain).clamp_min(1e-250)
                prior=prior/prior.sum()
        marginal=(prior*gain).clamp_min(1e-300)
        distortion=p.new_zeros(())
        for start in range(0,n,512):
            sl=slice(start,start+512)
            w=kernel[sl]*prior/z[sl,None]
            distortion+=(w*c[sl]).sum()/n
        dual=-z.log2().mean()-log_gain
        rate=-beta*distortion-z.log2().mean()+(marginal*(prior.log2()-marginal.log2())).sum()
        gap=float((rate+beta*distortion-dual).clamp_min(0))
        out.append(dict(beta=float(beta),rate_bits=float(rate),kl_bits=float(distortion),
                        gap_bits=gap,iterations=iteration+1,tolerance_met=gap<=1e-5))
        del kernel
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    from rank_cifar100 import ba_torch
    from manifold_rd import posterior_kl_bits
    q=np.random.default_rng(9).dirichlet([1,2,3],64)
    check=solve_curve(q,[4])[0]
    expected=ba_torch(posterior_kl_bits(q,q),4,"cuda")
    np.testing.assert_allclose([check["rate_bits"],check["kl_bits"]],expected[:2],atol=2e-5)
    for dataset in ("cifar100","imagenet-1k"):
        for model in (RESNET,MOBILE):
            splits=load(dataset,model)
            fit,y,_=splits["fit"]; cal,ycal,_=splits["cal"]; test,ytest,ids=splits["test"]
            levels=[4096,8192,10000]+([20000] if dataset=="imagenet-1k" else [])
            folder=args.out/dataset/model; folder.mkdir(parents=True,exist_ok=True)
            for k in (2,3,4,6,8):
                num_classes=20 if dataset=="cifar100" else 1000
                groups=np.random.default_rng(1000*k).permutation(num_classes)%k
                head,temp=calibrated_head(fit,groups[y],cal,groups[ycal],k)
                q=head(test)
                for n in sorted(set(levels+[n//2 for n in levels])):
                    dest=folder/f"c{k}-n{n}.json"
                    if dest.exists(): continue
                    curve=solve_curve(q[:n],np.geomspace(2,2048,16))
                    row=dict(classes=k,samples=n,seed=20261118,temperature=temp,partition=groups.tolist(),
                             accuracy=float(np.mean(q[:n].argmax(1)==groups[ytest[:n]])),curve=curve)
                    if n in levels:
                        half=json.loads((folder/f"c{k}-n{n//2}.json").read_text())["curve"]
                        pairs=[(a,b) for a,b in zip(curve,half) if a["tolerance_met"] and b["tolerance_met"]]
                        row["certified_pairs"]=len(pairs)
                        row["measured"]=slope_summary([a for a,_ in pairs],[b for _,b in pairs],.05) if len(pairs)>=2 else None
                    tmp=dest.with_suffix(".tmp");tmp.write_text(json.dumps(row,allow_nan=False));tmp.replace(dest)
                    print(dest,flush=True)


if __name__=="__main__":
    main()
