"""Where in the chain does the delivered topology get lost?

For each block of 64 test samples we take the first 16 (the batch size at which
the degree-3 cross-barcode is non-trivial) and evaluate the normalised
cross-barcode lengths between

    source    A   true semantic coordinates
    encoder   H   latent code
    chosen    Q   codebook anchors at the index the encoder picked (noiseless)
    received  R   codebook anchors at the index the detector decided
    oracle    O   each sample mapped to its nearest anchor in semantic space

so encoding gain, alphabet floor and channel damage are reported separately.
"""
import sys
from pathlib import Path
import csv
import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from topo_local import rtd, norm

HERE = Path(__file__).resolve().parent
DATA = HERE / 'packets'
OUT = HERE / 'decompose.csv'
SEEDS = (1115, 1116, 1117)
ARMS = ('ae', 'rtdae', 'ae64', 'topoae', 'semantic')
TAGS = ('ring', 'sphere', 'moons', 'bridge')
COND = [('clean', -1)] + [(ch, db) for ch in ('awgn', 'rayleigh') for db in (0, 5, 10, 15)]
PNT = 16


def cloud(book, idx):
    return norm(book[np.ix_(idx, idx)])


def run(tag):
    src = np.load(DATA / f'{tag}.npz')
    pts = src['src'].reshape(-1, 64, src['src'].shape[1])
    anch = src['anchors']
    book = cdist(anch, anch)
    book = book / np.quantile(book, .9)
    out = []
    for seed in SEEDS:
        for arm in ARMS:
            path = DATA / f'{tag}_{seed}_{arm}.npz'
            if not path.exists():
                continue
            dat = np.load(path)
            rx = dat['rx'].reshape(9, -1, 64)
            lat = dat['h'].reshape(-1, 64, dat['h'].shape[1])
            for j in range(pts.shape[0]):
                s, h = pts[j][:PNT], lat[j][:PNT]
                A = norm(cdist(s, s))
                H = norm(cdist(h, h))
                nearest = np.argmin(cdist(s, anch), 1)
                chosen = rx[0, j][:PNT]
                Q, O = cloud(book, chosen), cloud(book, nearest)
                a_h, a_q, a_o = rtd(A, H), rtd(A, Q), rtd(A, O)
                sem = np.mean(np.sum((s - anch[chosen]) ** 2, 1))
                sem_o = np.mean(np.sum((s - anch[nearest]) ** 2, 1))
                for row, (ch, db) in enumerate(COND):
                    got = rx[row, j][:PNT]
                    R = cloud(book, got)
                    a_r, c_qr = rtd(A, R), rtd(Q, R)
                    out.append(dict(tag=tag, seed=seed, arm=arm, block=j, ch=ch, db=db,
                                    enc=a_h[0], quant=a_q[0], rx=a_r[0], chan=c_qr[0],
                                    oracle=a_o[0], enc2=a_h[1], quant2=a_q[1],
                                    rx2=a_r[1], chan2=c_qr[1], oracle2=a_o[1],
                                    distinct=len(np.unique(got)), sem=sem, sem_oracle=sem_o))
    print(tag, len(out), flush=True)
    return out


if __name__ == '__main__':
    rows = []
    for tag in TAGS:
        rows += run(tag)
    with OUT.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('wrote', OUT, len(rows))
