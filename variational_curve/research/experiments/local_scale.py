"""Matched-D product-grid channels with chordal coding, squared angular fidelity."""
from pathlib import Path
import csv
import numpy as np
from scipy.optimize import brentq
from scipy.special import entr

def study(n,dim):
    theta=2*np.pi*np.arange(n)/n
    arc=np.minimum(theta,2*np.pi-theta)**2
    cost=arc[(np.arange(n)[:,None]-np.arange(n))%n]
    phi=theta+.5*np.sin(theta)
    sq=2-2*np.cos(phi[:,None]-phi)
    w=1+.5*np.cos(theta)
    eig=w**-2
    a=(eig+dim-1)/dim
    logdet=np.log2(eig).mean()
    for D in (.3,.15,.075,.03,.015,.0075,.005,.003):
        # Exact finite-grid RDF by translation symmetry and separability.
        def ref(s):
            p=np.exp(-s*arc)
            p/=p.sum()
            return dim*(p*arc).sum(),dim*(np.log2(n)-entr(p).sum()/np.log(2))
        ref_s=brentq(lambda s:ref(s)[0]-D,0,1e4)
        rate=ref(ref_s)[1]
        for mode,t,mass in [('global',np.ones(n),np.ones(n)),('tilted',np.ones(n),1+.8*np.sin(theta)),('local',a,np.ones(n))]:
            c=t[:,None]*sq
            f=t[:,None]*(2-2*np.cos(theta))
            def run(s,final=False):
                u=np.exp(-s*c)*mass
                u/=u.sum(axis=1,keepdims=True)
                d=(u*cost).sum()/n
                if dim==2:
                    v=np.exp(-s*f)
                    v/=v.sum(axis=1,keepdims=True)
                    d+=(v*arc).sum()/n
                if not final:
                    return d
                # Uniform second coordinate gives uniform output independent of first output.
                I=entr(u.mean(0)).sum()-entr(u).sum()/n
                if dim==2:
                    I+=np.log(n)-entr(v).sum()/n
                return d,I/np.log(2)
            s=brentq(lambda s:run(s)-D,0,5*dim/D,xtol=1e-11)
            d,i=run(s,True)
            pred=(dim*(np.log2((a/t).mean())+np.log2(t).mean())-logdet)/2
            assert abs(d-D)<1e-10 and i>=rate-1e-9
            yield dict(n=n,dim=dim,target=D,mode=mode,s=s,actual=d,I=i,R=rate,excess=i-rate,limit=pred)

if __name__=='__main__':
    rows=[]
    for dim in [1,2]:
        for n in [360,720]:
            rows.extend(study(n,dim))
    with (Path(__file__).resolve().parents[1]/'results/local_scale.csv').open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r['target']==.003:
            print(r)
