"""Aligned, deterministically held-out experimental samples from the pinned shards."""
from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manifold_rd/research/experiments"))
from semasia_io import RESNET, MOBILE, features

DATA = Path.home() / "Datasets"


def load(dataset, model):
    rng = np.random.default_rng(20261118)
    samples = {}
    for split in (["train", "test"] if dataset == "cifar100" else ["validation"]):
        folder = DATA / ("semasia-" + dataset) / split
        paths = [folder / name / "part-00000.parquet" for name in (RESNET, MOBILE)]
        label = "coarse_label" if dataset == "cifar100" else "label"
        columns = ["id", label] + (["fine_label"] if dataset == "cifar100" else [])
        aligned = [pq.read_table(path, columns=columns).sort_by("id") for path in paths]
        if not aligned[0].equals(aligned[1]):
            raise ValueError("ID/label mismatch between backbones")
        ids = aligned[0]["id"].to_numpy()
        y = aligned[0][label].to_numpy()
        if len(np.unique(ids)) != len(ids):
            raise ValueError("duplicate sample ID")
        if dataset == "imagenet-1k":
            chunks = [rng.permutation(np.flatnonzero(y == c)) for c in range(1000)]
            if min(map(len,chunks)) < 40:
                raise ValueError("insufficient labeled examples per class")
            sets = {name: rng.permutation(np.concatenate([c[lo:hi] for c in chunks]))
                    for name,lo,hi in [("fit",0,10),("cal",10,15),("val",15,20),("test",20,40)]}
        elif split == "train":
            order = rng.permutation(len(ids))
            sets = dict(fit=order[:8192], cal=order[8192:10240], val=order[10240:12288])
        else:
            sets = dict(test=rng.permutation(len(ids)))
        shard = pq.ParquetFile(folder / model / "part-00000.parquet")
        for name, idx in sets.items():
            samples[name] = (features(shard,ids[idx]).astype("float32"),y[idx],ids[idx])
    return samples
