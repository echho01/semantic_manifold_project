"""Hard block encoding and MST certificates. Requires the local cone reducer and synthetic packets."""
from pathlib import Path
import csv
from itertools import product
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree
from rtd import rtd

ROOT = Path(__file__).resolve().parent
TAGS = ('ring', 'sphere', 'moons', 'bridge')

def norm(d):
    q = np.quantile(d, .9)
    return d/q if q > 0 else d

def tree(d):
    # Shift all off-diagonal weights equally so a genuine zero edge is retained.
    t = minimum_spanning_tree(np.triu(d + 1., 1)).tocoo()
    assert len(t.data) == len(d)-1
    return np.sort(d[t.row, t.col])

def split(a, b, m):
    x, y, u = tree(a), tree(b), tree(np.minimum(a, b))
    val = rtd(a, b, 1)[0]
    merge = (x.sum()+y.sum())/2-u.sum()
    collision = (x.sum()-tree(np.where(b==0, 0., a)).sum())/2
    cardinal = x[:max(0, len(a)-m)].sum()/2
    assert val+1e-8 >= merge >= collision-1e-8 and collision+1e-8 >= cardinal
    return dict(T=val, merge=merge, loops=val-merge, collision=collision, floor=cardinal)

def solve(z, book, mode='cone', cap=1.1):
    n = len(z)
    cost = cdist(z, book, 'sqeuclidean')
    a = norm(cdist(z,z))
    d = cdist(book,book)
    js = np.argsort(cost, axis=1)
    idx = js[:,0].copy()
    D = lambda j: cost[np.arange(n), j].mean()
    limit = cap*D(idx)
    def edges(x):
        t = minimum_spanning_tree(np.triu(x+1., 1)).tocoo()
        return t.row, t.col
    if mode == 'edge':
        source_edges = edges(a)
    if mode == 'pair':
        def levels(x):
            v = np.minimum(1.,x)
            for k in range(len(v)):
                np.minimum(v, np.maximum(v[:,k,None],v[None,k,:]), out=v)
            return v
        source_levels = levels(a)
    def score(j):
        b = norm(d[np.ix_(j,j)])
        if mode == 'edge':
            selected = edges(b)
            return (np.sum((a[source_edges]-b[source_edges])**2)
                    + np.sum((a[selected]-b[selected])**2))/(2*(n-1))
        if mode == 'pair':
            return np.sum(np.abs(levels(b)-source_levels))/(n*(n-1))
        if mode == 'stress':
            return np.sum((a-b)**2)
        if mode == 'merge':
            return tree(b).sum()/2 - tree(np.minimum(a,b)).sum()
        return rtd(a, b, 1)[0]
    if mode == 'nearest':
        return idx, 1
    best = score(idx)
    count = 1
    if mode == 'exact':
        for j in product(range(len(book)), repeat=n):
            j = np.array(j)
            if D(j) <= limit:
                v = score(j)
                count += 1
                if v < best:
                    best, idx = v, j
    elif mode != 'nearest':
        for _ in range(2):
            for i in range(n):
                for k in js[i,:4]:
                    if idx[i] == k:
                        continue
                    j = idx.copy()
                    j[i] = k
                    if D(j) > limit:
                        continue
                    count += 1
                    v = score(j)
                    if v < best - 1e-12:
                        best, idx = v, j
    assert D(idx) <= limit+1e-10
    return idx, count

def study(tag):
    data = np.load(ROOT/'packets'/(tag+'.npz'))
    book, src = data['anchors'], data['src']
    rows = []
    for n, sizes in [(6,[3]), (16,[8,16,32,64])]:
        for block, z in enumerate(src[:192 if n==6 else 2048].reshape(-1,n,src.shape[1])):
            a = norm(cdist(z,z))
            rng = np.random.default_rng(20261216+block)
            noise = rng.normal(size=(16,n,6))
            power = rng.exponential(size=(16,n,1))
            for m in sizes:
                alph = book[:m]
                width = (m-1).bit_length()
                for method in (['nearest','merge','cone','exact'] if n==6 else ['nearest','merge','cone']):
                    idx, count = solve(z, alph, method)
                    meta = dict(tag=tag, n=n, block=block, M=m, method=method, evaluations=count)
                    def test(j):
                        r = alph[j]
                        return dict(**split(a,norm(cdist(r,r)),m), D=float(np.sum((z.astype(float)-r)**2)/n),
                                    used=len(np.unique(j)))
                    rows.append(dict(**meta, channel='clean', **test(idx)))
                    if n==16 and m==64:
                        for ch, gain, db in [('awgn5',1.,5),('rayleigh10',power,10)]:
                            flips = noise < -np.sqrt(2*gain*10**(db/10))
                            vs = [test(j) for j in (idx ^ (flips @ 2**np.arange(width)))]
                            rows.append(dict(**meta, channel=ch, **{k:np.mean([v[k] for v in vs]) for k in vs[0]}))
    return rows

if __name__ == '__main__':
    from multiprocessing import Pool
    with Pool(4) as pool:
        rows = sum(pool.map(study,TAGS),[])
    with (ROOT/'assignment.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for n,m,ch in [(6,3,'clean')]+[(16,i,'clean') for i in (8,16,32,64)]+[(16,64,c) for c in ('awgn5','rayleigh10')]:
        for arm in ('nearest','merge','cone','exact'):
            s = [r for r in rows if (r['n'],r['M'],r['channel'],r['method'])==(n,m,ch,arm)]
            if s:
                print(n,m,ch,arm,len(s),{k:round(float(np.mean([r[k] for r in s])),6) for k in ('T','merge','loops','collision','floor','D','used','evaluations')})
