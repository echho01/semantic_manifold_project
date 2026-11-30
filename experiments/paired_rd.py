"""Compare object-receiver coding criteria at equal physical budgets on aligned IDs."""
import csv
import json
from pathlib import Path
import sys
import numpy as np


def main(root):
    data = root/"paper1"
    configs = json.loads((data/"full_matrix.json").read_text())
    groups = {}
    for row in configs:
        s = row["settings"]
        if s["alphabet"] == "objects":
            key = tuple(s[k] for k in ("model","seed","book","beta"))
            groups.setdefault(key,{})[(s["criterion"],s.get("neighbors",0))] = row["id"]
    out=root/"tables/paper1_paired.csv"
    with out.open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["model","seed","book","beta","criterion","neighbors","condition","images","kl_delta_bits","ci_low","ci_high"])
        for key,variants in groups.items():
            path=data/"full"/variants["posterior_kl",0]/"test_paired"
            for control in sorted(path.glob("*.npz")):
                with np.load(control) as src:
                    ids=src["id"]
                    base=src["kl_bits_accuracy"][:,:,0]
                for (criterion,k),tag in variants.items():
                    if criterion=="posterior_kl":continue
                    with np.load(data/"full"/tag/"test_paired"/control.name) as points:
                        np.testing.assert_array_equal(points["id"],ids)
                        diff=(points["kl_bits_accuracy"][:,:,0]-base).mean(0,dtype=np.float64)
                    m=diff.mean()
                    margin=1.96*diff.std(ddof=1)/np.sqrt(len(diff))
                    w.writerow([*key,criterion,k,control.stem,len(diff),m,m-margin,m+margin])


if __name__=="__main__":
    main(Path(sys.argv[1]))
