"""Exact finite topology for the declared grid and batch filtrations. Pairing is discrete;
gathering active critical values keeps a piecewise differentiable loss in PyTorch."""

from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import os
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order
from scipy.optimize import linear_sum_assignment
import gudhi


@lru_cache(maxsize=16)
def grid(h, w):
    v = np.arange(h * w).reshape(h, w)
    return np.r_[v[:, :-1].ravel(), v[:-1].ravel()], np.r_[
        v[:, 1:].ravel(), v[1:].ravel()
    ]


def query_pairs(img, n, rng, policy="hybrid"):
    """Fixed given the reference and RNG. Never resample pairs from a reconstruction."""
    f = img.detach().cpu().numpy().reshape(-1)
    pairs = rng.integers(len(f), size=(n, 2))
    fg = np.flatnonzero(f >= 0.5)
    if policy == "hybrid" and len(fg) >= 2:
        pairs[: (n + 1) // 2] = rng.choice(fg, size=((n + 1) // 2, 2))
    return pairs


try:
    from numba import njit
except ImportError:
    def njit(**kwargs):
        return lambda f: f


@njit(cache=True, nogil=True)
def _path_maxima(val, pairs, order, parent):
    depth = np.zeros(len(val), dtype=np.int64)
    for v in order[1:]:
        depth[v] = depth[parent[v]] + 1
    critical = np.empty(len(pairs), dtype=np.int64)
    for n, (a, b) in enumerate(pairs):
        u, v = int(a), int(b)
        c = u
        while u != v:
            if depth[u] >= depth[v]:
                if val[u] > val[c]:
                    c = u
                u = parent[u]
            else:
                if val[v] > val[c]:
                    c = v
                v = parent[v]
        if val[u] > val[c]:
            c = u
        critical[n] = c
    return critical


@lru_cache(maxsize=16)
def _csr_grid(height, width):
    i, j = grid(height, width)
    order = np.lexsort((j, i))
    return i[order], j[order]


@njit(cache=True, nogil=True)
def _root(parent, u):
    while parent[u] != u:
        parent[u] = parent[parent[u]]
        u = parent[u]
    return u


@njit(cache=True, nogil=True)
def _kruskal_paths(values, starts, ends, pairs):
    # Stable sorting preserves the CSR edge order on ties, as in SciPy's MST.
    n = len(values)
    edges = np.argsort(np.maximum(values[starts], values[ends]).astype(np.float64) + 1,
                       kind="mergesort")
    parent = np.arange(n)
    neighbor = np.empty((n,4), dtype=np.int64)
    degrees = np.zeros(n, dtype=np.int64)
    for ix in edges:
        u, v = starts[ix], ends[ix]
        a, b = _root(parent,u), _root(parent,v)
        if a == b:
            continue
        parent[a] = b
        neighbor[u,degrees[u]] = v
        neighbor[v,degrees[v]] = u
        degrees[u] += 1
        degrees[v] += 1
    order = np.zeros(n, dtype=np.int64)
    parent[:] = -1
    tail = 1
    for k in range(n):
        u = order[k]
        for col in range(degrees[u]):
            v = neighbor[u,col]
            if v != parent[u]:
                order[tail] = v
                parent[v] = u
                tail += 1
    return _path_maxima(values,pairs,order,parent)


def _critical(field, pairs):
    return _kruskal_paths(field.ravel(), *_csr_grid(*field.shape), pairs)


def merge_values(f, pairs):
    idx = _critical(f.detach().cpu().contiguous().numpy(), pairs)
    return f.reshape(-1)[torch.as_tensor(idx, device=f.device)]


@lru_cache(maxsize=1)
def metric_pool():
    return ThreadPoolExecutor(max_workers=int(os.getenv("TOPOLOGY_CPU_WORKERS", "8")))


def _paired_indices(args):
    a,b,pairs=args
    return _critical(1-a,pairs), _critical(1-b,pairs)


def connection(x, y, n, rng, policy="hybrid"):
    # Transfer each batch once. The original endpoint selection is sequential
    # so all workers receive the same pairs as in the serial implementation.
    src=x[:,0].detach().cpu()
    dst=y[:,0].detach().cpu().numpy()
    work=[(a.numpy(),b,query_pairs(a,n,rng,policy)) for a,b in zip(src,dst)]
    indices=list(map(_paired_indices,work)) if len(work)==1 else list(metric_pool().map(_paired_indices,work))
    a,b=np.array(indices).transpose(1,0,2)
    xi=x.flatten(1).gather(1,torch.as_tensor(a,device=x.device))
    yi=y.flatten(1).gather(1,torch.as_tensor(b,device=y.device))
    return (xi-yi).abs().mean()


def cubical(f):
    # GUDHI takes Fortran-order flattened top-dimensional cells.
    values = f.T.contiguous().reshape(-1)
    cc = gudhi.CubicalComplex(
        dimensions=list(f.shape),
        top_dimensional_cells=values.detach().cpu().double().numpy(),
    )
    cc.persistence(homology_coeff_field=2, min_persistence=0)
    pairs, _ = cc.cofaces_of_persistence_pairs()
    return [
        values[
            torch.as_tensor(pairs[k], dtype=torch.long, device=f.device).reshape(-1, 2)
        ]
        if k < len(pairs)
        else values.new_empty((0, 2))
        for k in (0, 1)
    ]


def rips(d):
    st = gudhi.RipsComplex(
        distance_matrix=d.detach().cpu().double().tolist()
    ).create_simplex_tree(max_dimension=2)
    st.persistence(homology_coeff_field=2, min_persistence=0, persistence_dim_max=True)
    dims = [[], []]

    def critical(simplex):
        if len(simplex) == 1:
            return d.new_zeros(())
        pairs = [(a, b) for l, a in enumerate(simplex) for b in simplex[l + 1 :]]
        vals = torch.stack([d[a, b] for a, b in pairs])
        return vals.max()

    for birth, death in st.persistence_pairs():
        k = len(birth) - 1
        if k in (0, 1) and death:
            dims[k].append(torch.stack((critical(birth), critical(death))))
    return [torch.stack(z) if z else d.new_empty((0, 2)) for z in dims]


def w2(a, b):
    """Wasserstein order 2, infinity ground norm, unlimited matches to the diagonal."""
    if len(a)>len(b):
        a,b=b,a
    da=((a[:,1]-a[:,0])/2).square()
    db=((b[:,1]-b[:,0])/2).square()
    if len(a):
        pair=(a[:,None]-b).abs().amax(2).square()
        # Every unused point pays its diagonal cost. Hungarian matches the
        # smaller diagram to real partners or zero-saving dummy columns.
        delta=pair-da[:,None]-db[None,:]
        padded=torch.cat((delta,delta.new_zeros(len(a),len(a))),1)
        rows,cols=linear_sum_assignment(padded.detach().cpu().double().numpy())
        keep=cols<len(b)
        rows,cols=rows[keep],cols[keep]
        free_a=torch.ones(len(a),device=a.device,dtype=torch.bool)
        free_b=torch.ones(len(b),device=b.device,dtype=torch.bool)
        free_a[rows]=False
        free_b[cols]=False
        sq=da[free_a].sum()+db[free_b].sum()+pair[rows,cols].sum()
    else:
        sq=da.sum()+db.sum()
    return sq.clamp_min(1e-20).sqrt() if float(sq.detach())>0 else sq


def _image_ph(pair):
    a,b=pair
    return torch.stack([w2(i,j) for i,j in zip(cubical(1-a),cubical(1-b))])


def image_ph(x, y):
    # GUDHI pair construction and Hungarian operate on CPU. Preserve the
    # autograd connection for the critical values of both original tensors.
    with_grad=torch.is_grad_enabled()
    def calculate(pair):
        with torch.set_grad_enabled(with_grad):
            return _image_ph(pair)
    pairs=list(zip(x[:,0].cpu(),y[:,0].cpu()))
    rows=list(map(calculate,pairs)) if len(pairs)==1 else list(metric_pool().map(calculate,pairs))
    return torch.stack(rows).mean(0).to(y.device)


def distances(z, normalize=False):
    d = torch.cdist(
        z.flatten(1), z.flatten(1), compute_mode="donot_use_mm_for_euclid_dist"
    )
    if normalize:
        d = d / d.square().mean().clamp_min(1e-12).sqrt()
    return d


def batch_ph(z, received):
    return sum(w2(a, b) for a, b in zip(rips(distances(z)), rips(distances(received))))


def mst_signature(x, z):
    """Bidirectional critical H0 edges, retaining the identities of their endpoints."""
    a, b = distances(x, True), distances(z, True)
    if len(x) < 2:
        return (a.sum() + b.sum()) * 0
    terms = []
    for d in (a, b):
        v = d.detach().cpu().double().numpy()
        tree = minimum_spanning_tree(coo_matrix(np.triu(v + 1.0, k=1)).tocsr()).tocoo()
        terms.append((a[tree.row, tree.col] - b[tree.row, tree.col]).square().mean())
    return sum(terms) / 2
