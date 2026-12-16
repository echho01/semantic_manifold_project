"""Inspect the degree-2 violations of the plain composition bound."""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from topo_local import lengths

rng = np.random.default_rng(7)
N, TRIALS, D = 8, 60, 5

for t in range(TRIALS):
    base = rng.normal(size=(N, D))
    A = cdist(base, base)
    e1, e2 = 0.15 + 0.6 * rng.random(2)
    Bp = base + e1 * rng.normal(size=base.shape)
    Cp = base + e2 * rng.normal(size=base.shape)
    B = cdist(Bp, Bp)
    C = cdist(Cp, Cp)
    q = np.quantile(A, .9)
    A, B, C = A / q, B / q, C / q
    rAC = (lengths(A, C, 3) + lengths(C, A, 3)) / 2
    rAB = (lengths(A, B, 3) + lengths(B, A, 3)) / 2
    rBC = (lengths(B, C, 3) + lengths(C, B, 3)) / 2
    if rAC[1] > rAB[1] + rBC[1] + 1e-12:
        print('trial %d  e1=%.2f e2=%.2f' % (t, e1, e2))
        print('   r_AC =', np.round(rAC, 4))
        print('   r_AB =', np.round(rAB, 4))
        print('   r_BC =', np.round(rBC, 4))
        print('   r_AC - r_AB - r_BC =', np.round(rAC - rAB - rBC, 4))
