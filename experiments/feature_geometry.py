"""Conditional metric matching, tangent-restricted Fisher spectra and receiver context errors."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from feature_splits import DATA, ROOT, RESNET, MOBILE, load
sys.path.insert(0,str(ROOT/"manifold_rd/research"))
from knowledge_cifar100 import calibrated_head


def restricted_spectra(head, point, basis):
    # J(2 sqrt(q))^T J(2 sqrt(q)) is the Fisher pullback.
    x=point[:,None,:]; directions=basis.transpose(1,2); step=.001
    args=(x+step*directions).flatten(0,1).cpu().numpy()
    plus=np.sqrt(head(args))
    minus=np.sqrt(head((x-step*directions).flatten(0,1).cpu().numpy()))
    jac=((plus-minus)/step).reshape(len(x),directions.shape[1],-1)
    return np.linalg.eigvalsh(jac@jac.transpose(0,2,1)).clip(0)


def measure(splits,dataset,folder):
    fit,y,_=splits["fit"]; cal,labels,_=splits["cal"]; test,_,ids=splits["test"]
    x=torch.as_tensor(fit,device="cuda"); point=torch.as_tensor(test[:256],device="cuda")
    dim=x.shape[1]; rank=8; torch.manual_seed(1115)
    net=nn.Sequential(nn.Linear(dim,128),nn.GELU(),nn.Linear(128,dim*rank)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0005)
    # Uncentered low-rank conditional CDC objective, Eq. 12 (Bamberger et al.).
    sigma=.35/np.sqrt(dim)
    for _ in range(1500):
        sample=x[torch.randint(len(x),(64,),device=x.device)]
        noise=torch.randn_like(sample)
        m=net(sample+sigma*noise).reshape(-1,rank,dim)
        loss=(m@m.transpose(1,2)).square().sum((1,2)).mean()-2*(m@noise.unsqueeze(-1)).square().sum((1,2)).mean()
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        mm=torch.linalg.qr(net(point).reshape(-1,rank,dim).transpose(1,2)).Q
        idx=torch.cdist(point,x).topk(32,largest=False).indices
        patches=x[idx];patches=patches-patches.mean(1,keepdim=True)
        # Diagonalize the small neighborhood Gram matrix.
        _,v=torch.linalg.eigh(patches@patches.transpose(1,2))
        pca=torch.linalg.qr(patches.transpose(1,2)@v[:,:,-rank:]).Q
    groups_count=20 if dataset=="cifar100" else 1000
    stats={"id":ids[:256]}; summary={}
    for k in (2,3,4,6,8):
        groups=np.random.default_rng(1000*k).permutation(groups_count)%k
        head,_=calibrated_head(fit,groups[y],cal,groups[labels],k)
        for name,basis in [("metric_matching",mm),("local_pca",pca)]:
            lam=restricted_spectra(head,point,basis)
            tag=f"{name}_{k}"
            eff=lam.sum(1)**2/np.maximum((lam**2).sum(1),1e-30)
            stats[tag]=lam
            summary[tag]=dict(participation_rank=float(eff.mean()),
                              largest_fraction=float(np.mean(lam[:,-1]/lam.sum(1).clip(1e-30))))
    np.savez_compressed(folder/"spectra.npz",**stats)
    torch.save(dict(state=net.state_dict(),sigma=sigma,rank=rank,seed=1115),folder/"metric.pt")
    return summary


def mismatch(splits,dataset,model,folder):
    rng=np.random.default_rng(1115)
    fine={}; context={}
    for key,(x,y,ids) in splits.items():
        if dataset=="cifar100":
            sp="test" if key=="test" else "train"
            file=DATA/"semasia-cifar100"/sp/model/"part-00000.parquet"
            meta=pq.read_table(file,columns=["id","fine_label"]).sort_by("id")
            fine[key]=meta["fine_label"].to_numpy()[np.searchsorted(meta["id"].to_numpy(),ids)]
            context[key]=y
        else:
            # Fine task has 100 reproducible groups, shared context has 10.
            fine[key]=y//10;context[key]=y//100
    fit,cal,test=[splits[k][0] for k in ("fit","cal","test")]
    head,_=calibrated_head(fit,fine["fit"],cal,fine["cal"],100)
    q=head(test);qa=head(fit)
    books=np.stack([np.flatnonzero(context["fit"]==g)[:16] for g in np.unique(context["fit"])])
    lut=qa[books]
    correct=context["test"]; cols=np.arange(len(test))
    # The source sends the same 4-bit local object index in every condition.
    idx=np.empty(len(test),int)
    for g in range(len(books)):
        mask=correct==g
        idx[mask]=(-q[mask]@np.log(lut[g]).T).argmin(1)
    uniform=rng.random(len(test))
    wrong=(correct+rng.integers(1,len(books),len(test)))%len(books)
    arrays={"id":splits["test"][2],"local_index":idx}; summary={}
    for name,got in [("matched",correct),("independent",rng.permutation(correct))]+[
        (str(r),np.where(uniform<r,wrong,correct)) for r in (.10,.25,.50)]:
        post=lut[got,idx]
        kl=np.sum(q*np.log2(q/post),axis=1)
        arrays[name]=kl
        summary[name]=dict(bits_per_image=4,kl_bits=float(kl.mean()),accuracy=float((post.argmax(1)==fine["test"]).mean()),
                           realized_context_error=float((got!=correct).mean()))
    np.savez_compressed(folder/"knowledge.npz",**arrays)
    return summary


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    for dataset in ("cifar100","imagenet-1k"):
        for model in (RESNET,MOBILE):
            folder=a.out/dataset/model;folder.mkdir(parents=True,exist_ok=True)
            if (folder/"summary.json").exists():continue
            splits=load(dataset,model)
            result=dict(geometry=measure(splits,dataset,folder),knowledge=mismatch(splits,dataset,model,folder))
            tmp=folder/"summary.tmp";tmp.write_text(json.dumps(result,allow_nan=False));tmp.replace(folder/"summary.json")
            print(folder,flush=True)
