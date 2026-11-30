"""Mirror and uncoded BPSK controls on held-out native road patches."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import lambertw
from scipy.optimize import brentq
from PIL import Image
from feature_splits import ROOT,DATA
sys.path.insert(0,str(ROOT/"variational_topology/research/experiments"))
from latent_allocation import _cached_influence
from relation_variation import components,disagreement,influence_map
from reflection_queries import discordance


def power(weights,snr):
    values,inv,counts=np.unique(weights,return_inverse=True,return_counts=True)
    def p(mu):
        return .5*lambertw(np.exp(2*(np.log(values)-mu))/(2*np.pi)).real
    logmu=brentq(lambda v:p(v)@counts/counts.sum()-snr,np.log(values.min())-60,np.log(values.max())+60)
    return p(logmu)[inv].reshape(weights.shape)


def main(out):
    rng=np.random.default_rng(1115)
    for _ in range(8):
        m=rng.random((8,8))<.4
        np.testing.assert_allclose(_cached_influence(m.tobytes(),8),influence_map(m))
    root=DATA/"deepglobe-roads"
    with (root/"patches.csv").open() as f:
        rows=list(csv.DictReader(f))
    def masks(split,count):
        group=[r for r in rows if r["split"]==split]
        for i in rng.permutation(len(group))[:count]:
            path=group[i]["file"]
            with Image.open(root/path) as im:
                m=np.asarray(im)>0
            yield path,m,_cached_influence(m.tobytes(),64)
    shared=np.mean([w for _,_,w in masks("train",320)],axis=0)
    items=list(masks("test",320))
    records=[]
    for db in (4,6,8):
        snr=10**(db/10)
        common=power(shared,snr)
        for path,m,w in items:
            base=components(m)
            pair=discordance(base,np.fliplr(base),m)
            top=int(np.ceil(.05*w.size))
            p=power(w,snr)
            pows={"uniform":np.full_like(p,snr),"per_image":p,"shared":common,
                  "shuffled":rng.permutation(p.ravel()).reshape(p.shape)}
            row=dict(file=path,tile=Path(path).parent.name,ebn0=db,mirror_foreground_disagreement=pair,
                     top5_fraction=float(np.sort(w.ravel())[-top:].sum()/w.sum()))
            risks={k:[] for k in pows}
            for _ in range(32):
                n=rng.standard_normal(m.shape)
                for k,alloc in pows.items():
                    risks[k].append(disagreement(base,components(m^(n>np.sqrt(2*alloc)))))
            row.update({k:float(np.mean(v)) for k,v in risks.items()}); records.append(row)
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(records,allow_nan=False));print(out,len(records))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,required=True);main(ap.parse_args().out)
