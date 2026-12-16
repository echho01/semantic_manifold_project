"""Which composition bound for cross-barcode length survives random tests?

Compares six candidate right-hand sides for r_k(A,C) over many random triples.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from topo_local import rtd

rng = np.random.default_rng(7)
N, TRIALS, D = 8, 60, 5

fails = {name: np.zeros(3) for name in
         ('plain', 'nextAB', 'nextBC', 'nextBoth', 'nextMax', 'nextBothSum')}

for t in range(TRIALS):
    base = rng.normal(size=(N, D))
    A = cdist(base, base)
    e1, e2 = 0.15 + 0.6 * rng.random(2)
    B = cdist(base + e1 * rng.normal(size=base.shape), base + e1 * rng.normal(size=base.shape)) \
        if False else None
    Bp = base + e1 * rng.normal(size=base.shape)
    Cp = base + e2 * rng.normal(size=base.shape)
    B = cdist(Bp, Bp)
    C = cdist(Cp, Cp)
    q = np.quantile(A, .9)
    A, B, C = A / q, B / q, C / q
    rAC, rAB, rBC = rtd(A, C), rtd(A, B), rtd(B, C)
    cand = {
        'plain': rAB + rBC,
        'nextAB': rAB + rBC + rAB * 0,
        'nextBC': rAB + rBC + rBC * 0,
        'nextBoth': rAB + rBC,
        'nextMax': rAB + rBC,
        'nextBothSum': rAB + rBC,
    }
    # fill the degree-shifted terms; r_4 is unavailable, treat as +inf so k=3 is skipped
    for k in range(3):
        nxt = lambda v: v[k + 1] if k + 1 < len(v) else np.inf
        cand['nextAB'][k] = rAB[k] + rBC[k] + nxt(rAB)
        cand['nextBC'][k] = rAB[k] + rBC[k] + nxt(rBC)
        cand['nextBoth'][k] = rAB[k] + rBC[k] + nxt(rAB) + nxt(rBC)
        cand['nextMax'][k] = rAB[k] + rBC[k] + max(nxt(rAB), nxt(rBC))
        cand['nextBothSum'][k] = rAB[k] + rBC[k] + nxt(rAB) + nxt(rBC)
        if rAC[k] > cand['plain'][k] + 1e-12:
            fails['plain'][k] += 1
        for name in ('nextAB', 'nextBC', 'nextBoth', 'nextMax', 'nextBothSum'):
            if rAC[k] > cand[name][k] + 1e-12:
                fails[name][k] += 1

print('%d random triples of %d points in R^%d' % (TRIALS, N, D))
print('violations out of %d, by degree k=1,2,3' % TRIALS)
for name, f in fails.items():
    print('  %-12s %s' % (name, f.astype(int)))
