"""Run resumable matched-budget JSCC arms from a common base, then paired evaluation."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from feature_splits import ROOT, DATA

ENTRY=ROOT/"variational_topology/research/experiments/topology_jscc.py"
SNR=["--snr","-5","0","5","10","15","20"]


def stage(command, artifact, log):
    with artifact.with_suffix(artifact.suffix+".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if artifact.is_file():
            return
        execute(command, artifact, log)


def execute(command,artifact,log):
    with log.open("a",buffering=1) as handle:
        cmd=list(map(str,command))
        print(json.dumps(cmd),file=handle,flush=True)
        subprocess.run(cmd,stdout=handle,stderr=subprocess.STDOUT,check=True)
    if not artifact.is_file():
        raise RuntimeError(f"missing output {artifact}")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=("omniglot","roads"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=(1115,1116,1117))
    p.add_argument("--ratios",type=float,nargs="+",default=(.05,.1,.2,.025,.4))
    args=p.parse_args()
    kind=args.dataset
    data=DATA/("deepglobe-roads" if kind=="roads" else "omniglot")
    if kind=="roads" and not (data/"patches.csv").exists():
        raise FileNotFoundError(data/"patches.csv")
    for seed in args.seeds:
        for rho in args.ratios:
            folder=args.out/kind/str(rho)/str(seed)
            folder.mkdir(exist_ok=True,parents=True)
            base=folder/"base.pt"
            common=[sys.executable,ENTRY,"train","--device","cuda","--data",data,"--dataset",kind,
                    "--batch",128,"--size",64 if kind=="roads" else 32,"--rho",rho,"--groups",4,
                    "--hidden",64,"--workers",4,"--seed",seed,*SNR]
            stage(common+["--mode","mse","--epochs",100,"--lr",.0003,"--checkpoint",base],base,folder/"base.log")
            methods=[("mse","mse",[]),("query","query",[]),("proposed","proposed",[]),("topojscc","topojscc",[])]
            if rho in (.05,.1,.2):
                methods += [("learned","mse",["--power","learned","--freeze-codec"]),
                            ("query_learned","query",["--power","learned","--freeze-codec"])]
            for name,mode,options in methods:
                ck=folder/(name+".pt")
                train=common+["--init",base,"--epochs",20,"--lr",.0001,"--warmup",0,
                              "--mode",mode,"--lambda-query",.01,"--lambda-mst",.02,
                              "--structure-images",32,"--queries",128,"--checkpoint",ck,*options]
                stage(train,ck,folder/(name+".train.log"))
            evaluations=[(name,folder/(name+".pt"),[]) for name,_,_ in methods]
            if rho in (.05,.1,.2):
                evaluations += [(name,base,["--allocation",name]) for name in ("uniform","influence","shuffled","oracle")]
            for name,ck,opts in evaluations:
                test=folder/(name+".test.json")
                cmd=[sys.executable,ENTRY,"test","--data",data,"--checkpoint",ck,"--device","cuda",
                     "--seed",1115,"--batch",64,"--queries",64,"--repeats",1,"--limit",2048,
                     "--workers",4,"--split","test","--output",test,*SNR,*opts]
                stage(cmd,test,folder/(name+".test.log"))
            print("Finished",folder,flush=True)


if __name__=="__main__":
    main()
