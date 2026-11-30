"""Extract a deterministic subset of original DeepGlobe masks from a pinned archive."""
import csv
import hashlib
from pathlib import Path
import tempfile
import zipfile
import io
import requests
import numpy as np
from PIL import Image

REVISION = "f9a0397ef21b59c5f198b7a274b1f469c1e7e906"
DIGEST = "ec7b81af27b429a7c454a8ab1957c75785b2090deca6bfed66536e42be371a4f"
ROOT = Path.home() / "Datasets/deepglobe-roads"


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    manifest = ROOT / "source.csv"
    if manifest.exists():
        with manifest.open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) == 2048 and all((ROOT / row["file"]).is_file() and
                hashlib.sha256((ROOT / row["file"]).read_bytes()).hexdigest() == row["sha256"]
                for row in rows):
            print("Verified", len(rows), "masks")
            return
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        archive = Path(tmp) / "dataset.zip"
        for host in ["hf-mirror.com", "huggingface.co"]:
            url = f"https://{host}/datasets/k4nnguyen/deepglobe-roads/resolve/{REVISION}/datasetdg.zip?download=true"
            try:
                with requests.Session() as session:
                    session.trust_env = host != "hf-mirror.com"
                    with session.get(url, stream=True, timeout=(15,120)) as response, archive.open("wb") as out:
                        response.raise_for_status()
                        digest = hashlib.sha256()
                        for block in response.iter_content(1 << 20):
                            out.write(block)
                            digest.update(block)
                if digest.hexdigest() != DIGEST:
                    raise ValueError("archive digest mismatch")
                break
            except (OSError, ValueError):
                if host == "huggingface.co":
                    raise
        with zipfile.ZipFile(archive) as z:
            names = [s for s in z.namelist() if Path(s).stem.endswith("_mask") and s.endswith(".png") and "__MACOSX" not in s]
            if len(names) < 2048:
                raise ValueError(f"Only {len(names)} original masks: {z.namelist()[:12]}")
            if len(set(Path(s).name for s in names)) != len(names):
                raise ValueError("duplicated original tile IDs")
            names.sort(key=lambda s: hashlib.sha256(("1115/" + Path(s).name).encode()).digest())
            with (Path(tmp)/"source.csv").open("w",newline="") as f:
                w=csv.writer(f); w.writerow(["file","sha256","archive_member","url"])
                for name in names[:2048]:
                    data=z.read(name)
                    with Image.open(io.BytesIO(data)) as im:
                        if im.size != (1024,1024) or not set(np.unique(im.convert("L"))).issubset({0,255}):
                            raise ValueError(f"not an original binary road mask: {name}")
                    dest=ROOT / Path(name).name
                    dest.write_bytes(data)
                    w.writerow([dest.name,hashlib.sha256(data).hexdigest(),name,url])
        (Path(tmp)/"source.csv").replace(manifest)
    print("Verified 2048 original road masks", manifest)


if __name__ == "__main__":
    main()
