"""Equal-distortion excess over empirical BA and local isometry-defect estimates."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import torch
from torch import nn
from feature_splits import load, RESNET, MOBILE
from surface_factorial import head, squared, rate_at, information


def reference_curve(cost):
    cost=cost.double()
    points=[]
    for scale in np.geomspace(.03,3000,100):
        k=torch.exp(-scale*(cost-cost.min(1,keepdim=True).values))
        prior=k.new_full((k.shape[1],),1/k.shape[1])
        for _ in range(400):
            z=k@prior
            gain=k.T@z.reciprocal()/len(k)
            if float(gain.max())<1+1e-6:break
            prior=(prior*gain).clamp_min(1e-250);prior=prior/prior.sum()
        w=k*prior;w/=w.sum(1,keepdim=True)
        points.append([float(information(w)),float((w*cost).sum(1).mean())])
    return points


def defect(encoded,semantic):
    # On each local four-dimensional PCA tangent, solve h^-1 g in a
    # symmetric whitened basis; report the measured near-singular count.
    h=encoded.transpose(1,2)@encoded
    g=semantic.transpose(1,2)@semantic
    hv,U=torch.linalg.eigh(h.double())
    ok=hv[:,0]>1e-8*hv[:,-1]
    if not ok.any():return None,int(len(h))
    inv=U[ok]*hv[ok].rsqrt()[:,None,:]
    lam=torch.linalg.eigvalsh(inv.transpose(1,2)@g[ok].double()@inv)
    if (lam<=0).any():raise ValueError("non-positive target metric")
    m=lam.shape[1]
    return float((m*lam.mean().log()-lam.log().sum(1).mean())/2/np.log(2)),int((~ok).sum())


def main(folder):
    for dataset in ("cifar100","imagenet-1k"):
        for model in (RESNET,MOBILE):
            base=folder/dataset/model
            splits=load(dataset,model)
            fit,y,_=splits["fit"]; cal,yc,_=splits["cal"]; test,_,_=splits["test"]
            if dataset=="imagenet-1k": y=y//50; yc=yc//50
            q,_=head(fit,y,cal,yc)
            t=lambda a:torch.as_tensor(a,device="cuda",dtype=torch.float32)
            def lift(v):return torch.cat((2*t(q(v)).sqrt(),.1**.5*t(v)),1)
            x=t(fit); points=t(test[:256]); neighbors=x[torch.cdist(points,x).topk(32,largest=False).indices]
            dx=neighbors-neighbors.mean(1,keepdim=True)
            eig=torch.linalg.eigh(dx@dx.transpose(1,2)).eigenvectors[:,:,-4:]
            B=torch.linalg.qr(dx.transpose(1,2)@eig).Q.transpose(1,2)
            step=.001
            plus=(points[:,None,:]+step*B).flatten(0,1)
            minus=(points[:,None,:]-step*B).flatten(0,1)
            def jac(f):
                return ((f(plus)-f(minus))/(2*step)).reshape(len(points),4,-1).transpose(1,2)
            target=jac(lambda v:lift(v.cpu().numpy()))
            refs={}
            for path in sorted(base.glob("*/*/summary.json")):
                out=path.with_name("excess.json")
                if out.exists():continue
                row=json.loads(path.read_text()); book=row["book"]
                if book not in refs:
                    refs[book]=reference_curve(squared(lift(test),lift(fit[:book])))
                summary={}
                for arm,vals in row["arms"].items():
                    ck=torch.load(path.with_name(arm+".pt"),weights_only=True,map_location="cuda")
                    res=nn.Sequential(nn.Linear(x.shape[1],128),nn.GELU(),nn.Linear(128,row["dimension"])).cuda()
                    if ck["residual"] is not None:res.load_state_dict(ck["residual"])
                    def encode(v):
                        raw=(v-ck["center"])@ck["basis"]*ck["factor"]
                        return raw if ck["residual"] is None else raw+res(v)
                    d,bad=defect(jac(encode),target)
                    rates={}
                    for key,r in vals["rate_at"].items():
                        ref=rate_at(refs[book],float(key))
                        rates[key]=None if ref is None or r is None else r-ref
                    summary[arm]=dict(excess_bits=rates,defect_bits=d,singular_neighborhoods=bad)
                out.write_text(json.dumps(dict(arms=summary,reference_curve=refs[book],reference="finite test-cloud BA"),allow_nan=False))
            for key in map(str, (2.5, 3, 3.5)):
                pairs=[(v["defect_bits"],v["excess_bits"][key]) for p in base.glob("*/*/excess.json")
                       for v in json.loads(p.read_text())["arms"].values() if v["excess_bits"][key] is not None and v["defect_bits"] is not None]
                if len(set(pairs))>1:print(dataset,model,key,len(pairs),spearmanr(np.array(pairs),axis=0).statistic,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True)
    with torch.no_grad():main(p.parse_args().out)
