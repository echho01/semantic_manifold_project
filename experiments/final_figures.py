"""Create the three cross-seed server figures from the final result tables."""
from pathlib import Path
import argparse
import gzip
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from server_report import paired


def figures(root):
    tables = root / "tables"
    rank = pd.read_csv(tables / "paper1_rank_sensitivity.csv")
    fig, ax = plt.subplots(figsize=(5.5,3.8))
    for dataset, group in rank.query("certificate_cutoff == 0.001").groupby("dataset"):
        group.groupby("classes").bits_per_halving.median().plot(ax=ax, marker="o", label=dataset)
    x = sorted(rank.classes.unique())
    ax.plot(x, (np.array(x)-1)/2, "--", color="gray",label="Rank upper bound / 2")
    ax.set(xlabel="Task classes", ylabel="Bits per distortion halving", title="Sensitivity analysis · BA gap ≤ 0.001 bit")
    ax.legend(); fig.tight_layout(); fig.savefig(tables/"paper1_rank.png",dpi=180); plt.close(fig)

    link = pd.read_csv(tables / "paper2_link_paired.csv")
    view = link.query("dimension == 16 and book == 64 and channel == 'awgn' and ebn0 == 0")
    view = view.groupby(["dataset","model","arm"]).distortion.mean().unstack()
    view.index=[d+" / "+("ResNet" if m.startswith("resnet") else "MobileNet") for d,m in view.index]
    ax=view[["fixed","density","geometry","joint"]].plot.bar(figsize=(7,4),rot=20)
    ax.set(xlabel="",ylabel="Task distortion",title="Six BPSK uses per image · AWGN 0 dB")
    ax.figure.tight_layout(); ax.figure.savefig(tables/"paper2_link.png",dpi=180); plt.close(ax.figure)

    jscc=pd.read_csv(tables/"paper3_jscc.csv")
    view=jscc.query("channel == 'awgn' and snr == 0 and arm in ['mse','query']").groupby(["dataset","rho","arm"]).query_risk.mean()
    fig,axes=plt.subplots(1,2,figsize=(8,3.3))
    for ax,(ds,v) in zip(axes,view.groupby(level=0)):
        v.droplevel(0).unstack().plot(marker="o",ax=ax)
        ax.set(xlabel="Bandwidth ratio",ylabel="Relation risk",title=ds)
    fig.tight_layout();fig.savefig(tables/"paper3_bandwidth.png",dpi=180);plt.close(fig)

    diffs=[]; rates=[]
    for seed in (1115,1116,1117):
        folder=root/"topology/roads/0.05"/str(seed)
        arms={}
        for arm in ("mse","query"):
            with gzip.open(folder/(arm+".test_paired.jsonl.gz"),"rt") as f:
                v=[row for row in map(json.loads,f) if row[1]=="awgn" and row[2]==0]
            arms[arm]=pd.Series({(row[0],row[3]):row[5] for row in v}).sort_index()
        assert arms["mse"].index.equals(arms["query"].index)
        diffs.append(arms["query"]-arms["mse"])
        rates.append([seed,arms["mse"].mean(),arms["query"].mean()])
    aligned=pd.concat(diffs,axis=1)
    assert not aligned.isna().any().any()
    result=paired(aligned.mean(axis=1).to_numpy(),[Path(path).parent.name for path,_ in aligned.index])
    result.update(seeds=rates,condition="roads / rho 0.05 / AWGN 0 dB",contrast="query minus mse",
                  scope="cluster bootstrap over original tiles conditional on three trained seeds")
    (tables/"paper3_road_cross_seed.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    figures(parser.parse_args().out)
