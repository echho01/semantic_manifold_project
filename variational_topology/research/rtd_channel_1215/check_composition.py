"""Numerical check: does a cross-barcode length obey a composition inequality?

For three aligned point clouds A, B, C (same sample identities) we test whether
r_k(A,C) is bounded by r_k(A,B) + r_k(B,C), with or without a correction term
from the next degree.  Batches are small (8 points) so that the degree-3 cone
fits comfortably in memory.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from topo_local import rtd

rng = np.random.default_rng(20261215)
N, TRIALS, D = 8, 40, 5

rows = []
for t in range(TRIALS):
    base = rng.normal(size=(N, D))
    A = cdist(base, base)
    # B and C are noisy versions of A's geometry, on different scales.
    B = cdist(base + 0.15 * rng.normal(size=base.shape), base + 0.15 * rng.normal(size=base.shape)) \
        if False else cdist(base[:N // 2].repeat(2, 0) if False else base, base)
    eps = 0.10 + 0.5 * rng.random()
    Bp = base + eps * rng.normal(size=base.shape)
    Cp = base + eps * rng.normal(size=base.shape) * 2.0
    B = cdist(Bp, Bp)
    C = cdist(Cp, Cp)
    q = np.quantile(np.block([[A, B, C]]), .9)
    A, B, C = A / q, B / q, C / q
    rAC = rtd(A, C)
    rAB = rtd(A, B)
    rBC = rtd(B, C)
    rows.append(np.stack([rAC, rAB, rBC, rAC - rAB - rBC]))

R = np.stack(rows)  # TRIALS x 3 metrics x 3 degrees
d = R[:, 2, :]
names = ['r1', 'r2', 'r3']
print(f'{TRIALS} random batches of {N} points in R^{D}')
print('%-4s %10s %10s %10s %10s %10s' % ('', 'mean r_AC', 'mean r_AB', 'mean r_BC', 'mean gap', 'max gap'))
for k in range(3):
    gaps = d[:, k]
    print('%-4s %10.4f %10.4f %10.4f %10.4f %10.4f'
          % (names[k], R[:, 0, k].mean(), R[:, 1, k].mean(), R[:, 2, k].mean(), gaps.mean(), gaps.max()))
print()
print('fraction of trials with r_AC <= r_AB + r_BC :')
for k in range(3):
    print('  %s  %5.3f' % (names[k], float((d[:, k] <= 0).mean())))
print()
print('corrected test  r_k(A,C) <= r_k(A,B) + r_k(B,C) + r_{k+1}(?) :')
for k in range(2):
    lhs = R[:, 0, k]
    rhs_bc = R[:, 1, k] + R[:, 2, k] + R[:, 2, k + 1]
    rhs_ab = R[:, 1, k] + R[:, 2, k] + R[:, 1, k + 1]
    print('  k=%d vs next(A,B): %5.3f   vs next(B,C): %5.3f'
          % (k + 1, float((lhs <= rhs_ab + 1e-12).mean()), float((lhs <= rhs_bc + 1e-12).mean())))
