"""Regenerate coverage, matched contrasts, tables and plots from completed server artifacts."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def write_csv(path, rows):
    if not rows:
        return
    with path.with_suffix(".tmp").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def paired(values,groups):
    _,idx=np.unique(groups,return_inverse=True)
    sums=np.bincount(idx,weights=values);counts=np.bincount(idx)
    rng=np.random.default_rng(31415)
    boots=[]
    for _ in range(10):
        sel=rng.integers(len(counts),size=(100,len(counts)))
        boots.extend(sums[sel].sum(1)/counts[sel].sum(1))
    lo,hi=np.quantile(boots,[.025,.975])
    return dict(delta=float(np.mean(values)),ci_low=float(lo),ci_high=float(hi),groups=len(counts))


def report(out):
    tables=out/"tables";tables.mkdir(parents=True,exist_ok=True)
    progress={};rows=[]; gaps=[]
    for profile in ("pilot","full"):
        manifest=json.loads((out/"paper1"/(profile+"_matrix.json")).read_text())
        count=0
        for spec in manifest:
            d=out/"paper1"/profile/spec["id"]
            if not (d/"test.done").exists():continue
            j=json.loads((d/"test.json").read_text())
            cert=j["extra"]["train_certificate"];count+=1
            gaps.append(dict(profile=profile,id=spec["id"],**cert))
            for a in j["links"]:
                rows.append(dict(profile=profile,id=spec["id"],**spec["settings"],uses=j["uses_per_sample"],
                                 information_bits=j["information_bits"],channel=a["channel"],ebn0=a["ebn0_db"],
                                 kl_bits=a["posterior_kl_bits"],accuracy=a["accuracy"],ber=a["ber"]))
        progress["paper1_"+profile]=[count,len(manifest)]
    write_csv(tables/"paper1_links.csv",rows);write_csv(tables/"paper1_certificates.csv",gaps)
    rank_paths=list((out/"rank").glob("*/*/*.json"))
    progress["rank_curves"]=[len(rank_paths),110]
    rows=[]
    for path in rank_paths:
        j=json.loads(path.read_text());meas=j.get("measured") or {}
        rows.append(dict(dataset=path.parents[1].name,model=path.parent.name,classes=j["classes"],
                         samples=j["samples"],bits_per_halving=meas.get("bits_per_halving"),predicted=(j["classes"]-1)/2,
                         max_dual_gap=max(v["gap_bits"] for v in j["curve"])))
    write_csv(tables/"paper1_rank.csv",rows)
    geos=list((out/"geometry").glob("*/*/summary.json"));progress["geometry_knowledge"]=[len(geos),4]
    rows=[];geom=[]
    for p in geos:
        j=json.loads(p.read_text())
        with np.load(p.with_name("knowledge.npz")) as arr:
            for key,v in j["knowledge"].items():
                rows.append(dict(dataset=p.parents[1].name,model=p.parent.name,context=key,**v,
                                 **paired(arr[key]-arr["matched"],arr["id"])))
        for method,v in j["geometry"].items():
            geom.append(dict(dataset=p.parents[1].name,model=p.parent.name,method=method,**v))
    write_csv(tables/"paper1_knowledge.csv",rows);write_csv(tables/"paper1_local_geometry.csv",geom)
    rows=[];summary=[];corr=[]
    surface=list((out/"paper2").glob("*/*/*/*/summary.json"))
    progress["paper2_four_arm_configs"]=[len(surface),60]
    for p in surface:
        j=json.loads(p.read_text()); common={k:j[k] for k in ("dataset","model","dimension","book","seed")}
        e=p.with_name("excess.json")
        if e.exists():
            a=json.loads(e.read_text())["arms"]
            for name,v in a.items():
                for d,r in v["excess_bits"].items():
                    corr.append(dict(**common,arm=name,target=d,defect=v["defect_bits"],excess=r))
        with np.load(p.with_name("paired.npz")) as arr:
            # IDs are unique independent images. Cache the paired resampling
            # distribution in a small deterministic normal CI for this table.
            for arm,v in j["arms"].items():
                for key in arr.files:
                    if not key.startswith(arm+"_"):continue
                    _,ch,db=key.split("_")
                    individual=arr[key]; delta=individual-arr["fixed_"+ch+"_"+db]
                    half=1.96*delta.std(ddof=1)/np.sqrt(len(delta))
                    rows.append(dict(**common,arm=arm,channel=ch,ebn0=db,uses=v["uses_per_sample"],
                                     distortion=float(individual.mean()),delta=float(delta.mean()),
                                     ci_low=float(delta.mean()-half),ci_high=float(delta.mean()+half)))
                for d,r in v["rate_at"].items():
                    summary.append(dict(**common,arm=arm,distortion=d,rate_bits=r))
    write_csv(tables/"paper2_link_paired.csv",rows);write_csv(tables/"paper2_equal_distortion.csv",summary)
    write_csv(tables/"paper2_defect.csv",corr)
    progress["paper2_excess_configs"]=[len(list((out/"paper2").glob("*/*/*/*/excess.json"))),60]
    if corr:
        correlations=[]
        for data,model,d in set((r['dataset'],r['model'],r['target']) for r in corr):
            points=[(r['defect'],r['excess']) for r in corr if (r['dataset'],r['model'],r['target'])==(data,model,d)
                    and r['defect'] is not None and r['excess'] is not None]
            if len(points)>2 and len(set(x for x,_ in points))>1 and len(set(y for _,y in points))>1:
                correlations.append(dict(dataset=data,model=model,target=d,n=len(points),
                                         spearman=float(spearmanr(*zip(*points)).statistic)))
        write_csv(tables/"paper2_defect_correlation.csv",correlations)
    topo=out/"topology"
    patchfile=Path.home()/"Datasets/deepglobe-roads/patches.csv"
    with patchfile.open() as f:
        nonempty={r["file"] for r in csv.DictReader(f) if float(r["foreground_fraction"])>0}
    rows=[];contrasts=[]
    for kind in ("roads","omniglot"):
        files=list((topo/kind).glob("*/*/*.test.json"))
        progress["paper3_"+kind+"_evaluations"]=[len(files),114]
        progress["paper3_"+kind+"_checkpoints"]=[len(list((topo/kind).glob("*/*/*.pt"))),93]
        for p in files:
            j=json.loads(p.read_text()); arm=p.name.split(".")[0]
            common=dict(dataset=kind,seed=j["config"]["seed"],rho=j["config"]["rho"],arm=arm)
            for c in j["conditions"]:
                m=dict(c["mean"])
                if "reach_total" in m:
                    m["foreground_reachability_accuracy"]=m["reach_correct"]/m["reach_total"] if m["reach_total"] else None
                    m["skeleton_length_similarity"]=m["path_similarity_sum"]/m["path_count"] if m["path_count"] else None
                rows.append(dict(**common,channel=c["channel"],snr=c["snr_db"],uses=j["k_complex"],**m))
            if arm=="mse":continue
            control="uniform" if arm in ("learned","query_learned","influence","shuffled","oracle") else "mse"
            ref=p.with_name(control+".test.json")
            if not ref.exists():continue
            def by_condition(file):
                meta=json.loads(file.read_text()); block=defaultdict(dict)
                with gzip.open(file.parent/meta["paired_file"],"rt") as f:
                    for line in f:
                        path,ch,db,rep,mse,risk,*_=json.loads(line)
                        block[ch,db][path,rep]=risk
                return block
            base=by_condition(ref);cur=by_condition(p)
            for (ch,db),values in cur.items():
                other=base[ch,db]
                if values.keys()!=other.keys():raise ValueError("unpaired images")
                for subset in (["all","road_present"] if kind=="roads" else ["all"]):
                    keys=[k for k in values if subset=="all" or k[0] in nonempty]
                    if not keys:continue
                    groups=[k[0].split("/")[1] if kind=="omniglot" else Path(k[0]).parent.name for k in keys]
                    contrasts.append(dict(**common,channel=ch,snr=db,baseline=control,subset=subset,
                                          **paired(np.array([values[k]-other[k] for k in keys]),groups)))
    write_csv(tables/"paper3_jscc.csv",rows);write_csv(tables/"paper3_paired.csv",contrasts)
    path=topo/"road_controls.json"
    if path.exists():
        controls=json.loads(path.read_text());rows=[]
        for db in (4,6,8):
            group=[r for r in controls if r["ebn0"]==db]
            for arm in ("uniform","per_image","shared","shuffled"):
                for subset in ("all","road_present"):
                    a=[r for r in group if subset=="all" or r["file"] in nonempty]
                    rows.append(dict(ebn0=db,arm=arm,subset=subset,risk=float(np.mean([r[arm] for r in a])),
                                     **paired(np.array([r[arm]-r["uniform"] for r in a]),[r["tile"] for r in a])))
        write_csv(tables/"paper3_road_bpsk.csv",rows)
        fig,ax=plt.subplots(figsize=(5.2,3.6))
        for arm in ("uniform","per_image","shared","shuffled"):
            v=[a for a in rows if a["arm"]==arm and a["subset"]=="all"]
            ax.semilogy([a["ebn0"] for a in v],[a["risk"] for a in v],marker="o",label=arm.replace("_"," "))
        ax.set(xlabel="Eb/N0 (dB)",ylabel="Road connectivity disagreement",xticks=[4,6,8])
        ax.legend();fig.tight_layout();fig.savefig(tables/"road_bpsk.png",dpi=180);plt.close(fig)
    tmp=out/"progress.tmp";tmp.write_text(json.dumps(progress,indent=2));tmp.replace(out/"progress.json")
    print(json.dumps(progress),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);report(p.parse_args().out)
