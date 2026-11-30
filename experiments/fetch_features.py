"""Fetch the six pinned feature shards, reusing verified local files."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import os
import sys
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manifold_rd/research/experiments"))
from semasia_io import HASHES, MOBILE, RESNET, REVISION


def checksum(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()


def fetch(item):
    dataset, revision, split, model, digest = item
    rel = f"{split}/{model}/part-00000.parquet"
    dest = Path.home() / "Datasets" / dataset / rel
    if dest.exists() and checksum(dest) == digest:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(f".{os.getpid()}.partial")
    for host in ("hf-mirror.com", "huggingface.co"):
        url = f"https://{host}/datasets/spaicom-lab/{dataset}/resolve/{revision}/{rel}?download=true"
        try:
            with requests.Session() as s:
                s.trust_env = host != "hf-mirror.com"
                with s.get(url, stream=True, timeout=(12, 90)) as response:
                    response.raise_for_status()
                    with tmp.open("wb") as out:
                        for block in response.iter_content(1024 * 1024):
                            out.write(block)
            if checksum(tmp) != digest:
                raise ValueError("SHA-256 mismatch")
            tmp.replace(dest)
            print(dest, dest.stat().st_size, digest, url, flush=True)
            return
        except (OSError, ValueError) as err:
            print(host, rel, type(err).__name__, flush=True)
            if host == "huggingface.co":
                raise
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    shards = [("semasia-cifar100", REVISION, split, model, sha)
              for (model, split), sha in HASHES.items()]
    for model, digest in [(RESNET, "cf419369f8160885cbda9b68c6d23bf4c325b9ced298625f88e4816a148a7bb5"),
                          (MOBILE, "ca540fe1996ac975619afbd81b8c58305b6e7a91c735ed26b3b7fc650585848c")]:
        shards.append(("semasia-imagenet-1k", "640f58a3b4e194e8fa780c53ad5797dba3ea50d1",
                       "validation", model, digest))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, shards))
