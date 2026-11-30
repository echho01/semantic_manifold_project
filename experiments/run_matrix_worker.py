"""Execute planned RD jobs in-process, resuming completed stages on restart."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import fcntl
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manifold_rd/research/experiments"))
import semasia_rd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifests", type=Path, nargs="+")
    args = parser.parse_args()
    failures = []
    for manifest in args.manifests:
        for row in json.loads(manifest.read_text()):
            folder = manifest.parent / manifest.stem.removesuffix("_matrix") / row["id"]
            folder.mkdir(exist_ok=True, parents=True)
            with (folder / "worker.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                for stage, cmd in row["commands"].items():
                    stamp = folder / (stage + ".done")
                    if stamp.exists():
                        continue
                    print(manifest.stem, row["id"], stage, flush=True)
                    with (folder / (stage + ".log")).open("a", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
                        sys.argv = cmd[1:]
                        try:
                            semasia_rd.main()
                        except Exception as exc:
                            traceback.print_exc()
                            failures.append((row["id"], stage, str(exc)))
                            break
                        stamp.touch()
        if failures:
            print("Failed jobs", failures, flush=True)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
