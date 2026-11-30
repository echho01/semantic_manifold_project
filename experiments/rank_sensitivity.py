"""Report sensitivity of N versus N/2 slope estimates to the BA certificate cutoff."""
import argparse
import csv
import json
import sys
from pathlib import Path
from feature_splits import ROOT
sys.path.insert(0, str(ROOT / "manifold_rd/research"))
from rank_cifar100 import slope_summary


def main(root):
    rows = []
    for path in sorted((root/"rank").glob("*/*/*.json")):
        j = json.loads(path.read_text())
        n = j["samples"]
        half = path.with_name(f"c{j['classes']}-n{n//2}.json")
        if not half.exists():
            continue
        smaller = json.loads(half.read_text())["curve"]
        for cutoff in (1e-5, 1e-4, 1e-3):
            pairs = [(a,b) for a,b in zip(j["curve"],smaller)
                     if max(a["gap_bits"],b["gap_bits"]) <= cutoff]
            result = (slope_summary([a for a,_ in pairs],[b for _,b in pairs],.05)
                      if len(pairs)>=2 else None)
            rows.append(dict(dataset=path.parents[1].name,model=path.parent.name,
                             classes=j["classes"],samples=n,certificate_cutoff=cutoff,
                             eligible_points=len(pairs),bits_per_halving=(result or {}).get("bits_per_halving")))
    dest=root/"tables/paper1_rank_sensitivity.csv"
    with dest.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    main(ap.parse_args().out)
