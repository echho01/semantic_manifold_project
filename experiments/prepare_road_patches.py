"""Sample native 64px patches after splitting by original tile; preserve crop provenance."""
import csv
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path.home() / "Datasets/deepglobe-roads"


def main():
    manifest=ROOT/"patches.csv"
    with (ROOT/"source.csv").open() as f:
        tiles=list(csv.DictReader(f))
    with manifest.with_suffix(".tmp").open("w",newline="") as f:
        out=csv.writer(f);out.writerow(["split","tile","x","y","file","foreground_fraction"])
        for row in tiles:
            tile=Path(row["file"]).stem.removesuffix("_mask").lower()
            seed=hashlib.sha256(tile.encode()).digest()
            bucket=int.from_bytes(seed[:4],"big")%100
            split="train" if bucket<70 else "val" if bucket<85 else "test"
            folder=ROOT/"patches"/split/tile
            folder.mkdir(parents=True,exist_ok=True)
            rng=np.random.default_rng(int.from_bytes(seed[:8],"big"))
            with Image.open(ROOT/row["file"]) as im:
                pixels=np.asarray(im.convert("L"))
            for slot in rng.permutation(256)[:8]:
                y,x=divmod(int(slot),16); x*=64; y*=64
                patch=pixels[y:y+64,x:x+64]
                path=folder/f"{x}_{y}.png"
                Image.fromarray(patch).save(path)
                out.writerow([split,tile,x,y,path.relative_to(ROOT),float((patch>0).mean())])
    manifest.with_suffix(".tmp").replace(manifest)


if __name__=="__main__":
    main()
