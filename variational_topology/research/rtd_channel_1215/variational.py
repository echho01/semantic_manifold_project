"""Paper 3: exact budget curves, occupancy certificate and merge relaxation."""
import csv
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from assignment import TAGS, norm, split, tree, solve

HERE = Path(__file__).resolve().parent
TOL = 1e-9


def occupancy(cost, budget):
    """Largest feasible number of distinct indices; cost is squared distance."""
    n, m = cost.shape
    extra = cost - cost.min(axis=1, keepdims=True)
    slack = n * budget - cost.min(axis=1).sum()
    assert slack >= -TOL
    low, high = 1, min(n, m)
    while low < high:
        k = (low + high + 1) // 2
        # n-k zero-cost dummy columns leave at least k real, distinct anchors.
        weights = np.pad(extra, ((0, 0), (0, n-k)))
        if weights[linear_sum_assignment(weights)].sum() <= slack + 1e-12:
            low = k
        else:
            high = k-1
    return low


def small(tag, block, z, book, archive):
    n, m = len(z), len(book)
    a = norm(cdist(z, z))
    weights = tree(a)
    costs = cdist(z, book, 'sqeuclidean')
    d0 = costs.min(axis=1).mean()
    assignments = np.array(list(product(range(m), repeat=n)))
    d = costs[np.arange(n), assignments].mean(axis=1)
    levels = [0, 2.5, 5, 10, 15, 20, 25, 30]
    valid = d <= d0 * (1 + max(levels)/100) + 1e-14
    d, assignments = d[valid], assignments[valid]
    vals = [split(a, norm(cdist(book[j], book[j])), m) for j in assignments]
    used = np.array([len(np.unique(j)) for j in assignments])
    for pct in levels:
        budget = d0 * (1 + pct/100)
        ids = np.flatnonzero(d <= budget + 1e-14)
        b, s, t, v = np.array([[vals[i][k] for k in ('collision','merge','T','loops')]
                                for i in ids]).T
        u = occupancy(costs, budget)
        assert u == used[ids].max()
        bm, bu = weights[:n-m].sum()/2, weights[:n-u].sum()/2
        assert bm <= bu + TOL and bu <= b.min()+TOL
        assert np.all(b <= s+TOL) and np.allclose(t, s+v)
        tied = s <= s.min()+1e-12
        assert (t.min()-s.min() < TOL) == (v[tied].min() < TOL)
        j, _ = solve(z, book, 'merge', budget/d0)
        greedy = split(a, norm(cdist(book[j], book[j])), m)
        assert greedy['T'] >= t.min()-TOL
        if pct == 10:
            for name, val in [('exact',t.min()),('merge',greedy['T'])]:
                saved = archive[tag, block, name]
                assert abs(float(saved['T']) - val) < TOL
            assert len(ids)+1 == int(archive[tag, block, 'exact']['evaluations'])
        yield dict(tag=tag, block=block, pct=pct, feasible=len(ids), occupied=u,
                   B_M=bm, B_budget=bu, B_star=b.min(), S_star=s.min(), T_star=t.min(),
                   tree_T=greedy['T'], tree_S=greedy['merge'], loop_at_S=v[tied].min(),
                   phi_half=np.min(s+v/2))


def main():
    with (HERE/'assignment.csv').open() as src:
        archive = {(r['tag'], int(r['block']), r['method']): r for r in csv.DictReader(src)
                   if r['n']=='6' and r['channel']=='clean'}
    rows = []
    for tag in TAGS:
        data = np.load(HERE/'packets'/(tag+'.npz'))
        book, source = data['anchors'].astype(float), data['src'].astype(float)
        for i, z in enumerate(source[:192].reshape(32, 6, -1)):
            rows.extend(small(tag, i, z, book[:3], archive))
        for m in (16, 64):
            cert = []
            for z in source.reshape(128, 16, -1):
                w = cdist(z, book[:m], 'sqeuclidean')
                u = occupancy(w, 1.1*w.min(axis=1).mean())
                cert.append(tree(norm(cdist(z,z)))[:16-u].sum()/2)
            print(tag, m, 'positive certificates', np.count_nonzero(cert), 'mean', np.mean(cert))
    for pct in sorted({r['pct'] for r in rows}):
        group = [r for r in rows if r['pct']==pct]
        print(pct, {k:round(float(np.mean([r[k] for r in group])),6)
                    for k in ('B_M','B_budget','B_star','S_star','T_star','tree_T','phi_half')},
              'tight',sum(abs(r['T_star']-r['S_star'])<TOL for r in group),
              'tight but missed',sum(abs(r['T_star']-r['S_star'])<TOL and
                                       r['tree_T']>r['T_star']+TOL for r in group))
    with (HERE/'variational.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
