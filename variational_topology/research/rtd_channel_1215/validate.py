"""Independent check against the original 2n+1 construction, not the shortcut graph."""
import gudhi
from rtd import *
rng=np.random.default_rng(1215)


def reference(a,b):
    n=len(a)
    inf=np.full((n,1),np.inf)
    z=np.zeros_like(inf)
    cross=np.where(np.triu(np.ones_like(a))>0,a,np.inf)
    m=np.block([[a,cross,z],[cross.T,np.minimum(a,b),inf],[z.T,inf.T,np.zeros((1,1))]])
    st=gudhi.RipsComplex(distance_matrix=m,max_edge_length=float(m[np.isfinite(m)].max())+1).create_simplex_tree(max_dimension=4)
    st.persistence(homology_coeff_field=2)
    return [st.persistence_intervals_in_dimension(k) for k in (1,2,3)]


def same(u,v):
    for x,y in zip(u,v):
        assert len(x)==len(y) and np.allclose(sorted(map(tuple,x)),sorted(map(tuple,y)),atol=1e-11),(x,y)


count=np.zeros(3)
for n in range(6,13):
    for j in range(4):
        a,b=[distances(rng.normal(size=(n,4))) for _ in range(2)]
        if j==1:
            b[1]=b[0]; b[:,1]=b[:,0]
        if j==2:
            a,b=np.round(a,1),np.round(b,1)
        if j==3:
            b=a.copy()
        for x,y in [(a,b),(b,a)]:
            ref=reference(x,y)
            count+=list(map(len,ref))
            same(bars(x,y),ref)
        assert np.allclose(rtd(a,a),0)
print('GUDHI',gudhi.__version__,'56 directed comparisons including duplicates/ties/identity',count)
for k in (1,2):
    x=np.r_[np.eye(k+1),-np.eye(k+1)]
    a=distances(x)
    zero=np.zeros_like(a)
    same(bars(a,zero),reference(a,zero))
    assert np.isclose(lengths(a,zero,3)[k],1-2**(-.5))
    print('Cross-polytope H',k,'collapsed, directed barcode totals',lengths(a,zero,3))
hits=np.zeros(3)
maxerr=0.
for j in range(160):
    x,y,v=[t.tensor(rng.normal(size=(12,4))) for _ in range(3)]
    y.requires_grad_(True)
    L=loss(x,y,3)
    for k in range(3):
        if L[k].item()<1.e-7:continue
        hits[k]+=1
        g=float((t.autograd.grad(L[k],y,retain_graph=True)[0]*v).sum())
        h=1.e-6
        def f(s):
            return rtd(distances(x.numpy()),distances((y.detach()+s*v).numpy()))[k]
        err=abs((f(h)-f(-h))/(2*h)-g)
        maxerr=max(maxerr,err)
        assert err<1.e-6,(k,err)
    if min(hits)>=5:break
print('Nonzero finite differences',hits,'max error',maxerr)
assert min(hits)>0
