"""Reproduce the MSA comparison and a source-dependent Gibbs scale experiment.
Run with Python 3 and NumPy. No model files or downloads are required.
"""
import argparse
import numpy as np

def diagnostics(lam):
    # Uniform source. Rows are points, columns are eigenvalues of h^{-1}g.
    assert np.all(lam > 0)
    m = lam.shape[1]
    a = lam.mean(axis=1)
    t = np.sqrt(lam.min(axis=1) / lam.max(axis=1))
    distance = 1 - t.mean()
    direction = .5 * (m * np.log2(a) - np.log2(lam).sum(axis=1)).mean()
    scale = .5 * m * (np.log2(a.mean()) - np.log2(a).mean())
    lower = np.log2((t.mean() + 1/t.mean()) / 2)
    total = .5 * m * (np.log2(lam.mean()) - np.log2(lam).mean())
    assert lower <= direction + 1e-12 and abs(total-direction-scale) < 1e-12
    if m == 2:
        assert np.isclose(direction, np.log2((t+1/t)/2).mean(), atol=1e-12, rtol=0)
    return np.array([distance, lower, direction, scale, total])

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--states", type=int, default=720)
n = parser.parse_args().states
if n < 360:
    parser.error("Use at least 360 points to resolve the narrowest tested kernel.")
theta = 2*np.pi*(np.arange(n)+.5)/n
delta = theta[:,None] - 2*np.pi*np.arange(3)/3
q = 1/3 + .2*np.cos(delta)
eta = .01
b = .5 * ((.2*np.sin(delta))**2/q).sum(axis=1) + eta
w = 1 + .5*np.cos(theta)
cases = {
    'circle': (w**-2)[:,None],
    'raw': np.column_stack([b, np.full(n,eta)]),
    'rescaled': np.column_stack([b, np.full(n,b.mean())]),
    'matched': np.ones((n,2)),
}
print("case         MSA_dist   lower_bit   dir_bit    scale_bit   total_bit")
for name, lam in cases.items():
    print(f"{name:10}", " ".join(f"{x:10.7f}" for x in diagnostics(lam)))

def arc(x):
    d = np.abs(x[:,None] - x)
    return np.minimum(d,2*np.pi-d)**2

def rate(c, g, target):
    # Uniform masses and source. All the circle rows have zero diagonal.
    lo, hi = 0., 1e5
    for _ in range(50):
        s = (lo+hi)/2
        W = np.exp(-s*c)
        W /= W.sum(axis=1,keepdims=True)
        D = (W*g).sum()/len(W)
        if D > target:
            lo = s
        else:
            hi = s
    assert abs(target-D) < 1e-11
    p = W.mean(axis=0)
    return (W * np.log2(np.maximum(W,1e-300)/p)).sum()/len(W)

g = arc(theta)
h = arc(theta+.5*np.sin(theta))
# Translation symmetry makes the uniform mass Gibbs kernel optimal for g.
for D in [.03,.005,.001]:
    ref = rate(g,g,D)
    global_gap = rate(h,g,D)-ref
    local_gap = rate(h/(w[:,None]**2),g,D)-ref
    print(f"D={D:g}  reference={ref:.7f}  global_gap={global_gap:.7f}  local_gap={local_gap:.7f} bit")
