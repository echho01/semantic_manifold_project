"""Fixed-codec transmitter-side sensitivity and matched shuffled controls."""
from functools import lru_cache
import numpy as np
import torch
from scipy.ndimage import label
from numba import njit
from structure import connection


@njit(cache=True)
def _influences(mask, components, sizes, width):
    """Component-size change for a vertex edit; use DFS low links for removals."""
    n=len(mask)
    parent=np.full(n,-1); disc=np.full(n,-1); low=np.zeros(n,np.int64)
    subtree=np.ones(n,np.int64); separate=np.zeros(n,np.int64); squares=np.zeros(n,np.int64)
    stack=np.empty(n,np.int64); cursor=np.zeros(n,np.int64)
    result=np.zeros(n,np.float64); timer=0
    for start in range(n):
        if not mask[start] or disc[start]>=0:
            continue
        top=0; stack[0]=start; disc[start]=timer; low[start]=timer; timer+=1
        while top>=0:
            u=stack[top]
            if cursor[u]<4:
                dr=cursor[u]; cursor[u]+=1
                if dr==0: v=u-width
                elif dr==1: v=u+width
                elif dr==2: v=u-1 if u%width else -1
                else: v=u+1 if (u+1)%width else -1
                if v<0 or v>=n or not mask[v] or v==parent[u]:
                    continue
                if disc[v]>=0:
                    low[u]=min(low[u],disc[v]); continue
                top+=1; stack[top]=v; parent[v]=u; disc[v]=timer; low[v]=timer; timer+=1
            else:
                top-=1; p=parent[u]
                if p>=0:
                    subtree[p]+=subtree[u]; low[p]=min(low[p],low[u])
                    if low[u]>=disc[p]:
                        separate[p]+=subtree[u]; squares[p]+=subtree[u]**2
    for u in range(n):
        if mask[u]:
            s=sizes[components[u]]
            result[u]=s*s-squares[u]-(s-1-separate[u])**2
        else:
            groups=np.zeros(4,np.int64); count=0; total=1; old=0
            for v in (u-width,u+width,u-1 if u%width else -1,u+1 if (u+1)%width else -1):
                if 0<=v<n and components[v] and components[v] not in groups[:count]:
                    c=components[v]; groups[count]=c; count+=1
                    total+=sizes[c]; old+=sizes[c]**2
            result[u]=total**2-old
    return result/(n*n)


@lru_cache(maxsize=8192)
def _cached_influence(raw,width):
    mask=np.frombuffer(raw,np.bool_).reshape(-1,width)
    comps=label(mask)[0].ravel()
    return _influences(mask.ravel(),comps,np.bincount(comps),width).reshape(mask.shape)


def adaptive_power(x,z,chunks,decode,allocation):
    """Group finite differences approximate weighted decoder Jacobian sensitivity."""
    if allocation in ("influence","shuffled"):
        masks=(x[:,0]>=.5).cpu().numpy()
        weights=torch.as_tensor(np.stack([_cached_influence(m.tobytes(),m.shape[1]) for m in masks]),
                                device=z.device,dtype=z.dtype)[:,None]
    energies=[]; offset=0
    eps=.02
    for group in chunks:
        end=offset+group.shape[1]
        scores=[]
        for probe in range(2):
            rng=torch.Generator(device=z.device).manual_seed(4527+probe+offset)
            direction=torch.randint(2,(1,group.shape[1],2),device=z.device,generator=rng)*2-1
            delta=torch.zeros_like(z); delta[:,offset:end]=eps*direction
            plus=decode(z+delta)
            if allocation=="oracle":
                scores.append(torch.stack([connection(a[None],b[None],64,np.random.default_rng(3351))
                                           for a,b in zip(x,plus.clamp(0,1))]))
            else:
                minus=decode(z-delta)
                scores.append(((plus-minus).abs()*weights).flatten(1).sum(1)/(2*eps))
        energies.append(torch.stack(scores).mean(0))
        offset=end
    a=torch.stack(energies,1)
    if allocation=="shuffled":
        a=a.roll(1,1)
    lens=x.new_tensor([v.shape[1] for v in chunks])
    p=(a.clamp_min(1e-12)/lens).pow(2/3)
    return p*lens.sum()/(p*lens).sum(1,keepdim=True)
