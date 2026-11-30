"""Keep the local topology queues running and refresh tables through completion."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import psutil

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/"runs/server"
LAUNCH = ROOT/"experiments/server_run.sh"


def busy(script, kind=None):
    for proc in psutil.process_iter(["cmdline","username"]):
        args = proc.info["cmdline"] or []
        if proc.info["username"] != os.environ["USER"] or not any(Path(a).name == script for a in args):
            continue
        if kind is None or kind in args:
            return True
    return False


def spawn(name, action, gpu):
    with (RUN/(name+".log")).open("a") as log:
        return subprocess.Popen([str(LAUNCH),action],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)))


def main():
    children=[]
    with (RUN/"completion.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last=None
        while True:
            children=[p for p in children if p.poll() is None]
            kinds=("omniglot","roads")
            counts=[len(list((RUN/"topology"/k).glob("*/*/*.test.json"))) for k in kinds]
            excess=len(list((RUN/"paper2").glob("*/*/*/*/excess.json")))
            state=(counts[0],counts[1],excess)
            if state!=last:
                with (RUN/"report.log").open("a") as log:
                    result=subprocess.run([str(LAUNCH),"report"],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                    if result.returncode==0:
                        last=state
                print(time.strftime("%F %T"),state,flush=True)
            if last==(114,114,60):
                progress=json.loads((RUN/"progress.json").read_text())
                if all(got==want for got,want in progress.values()):
                    return
            for kind,count in zip(kinds,counts):
                if count<114 and not busy("topology_grid.py",kind):
                    children.append(spawn(kind+"-resume",kind,0))
            if excess<60 and not busy("surface_metrics.py") and not busy("surface_factorial.py"):
                children.append(spawn("surface-resume","surface",0))
            time.sleep(300)

if __name__=="__main__":
    main()
