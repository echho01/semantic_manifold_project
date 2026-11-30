"""Reference-foreground reachability and length agreement on four-neighbor skeletons."""
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
from structure import grid


def skeleton_graph(binary):
    skeleton = skeletonize(binary)
    i,j = grid(*binary.shape)
    # The topology task uses four-neighbor masks. For the thinned centerline,
    # allow diagonal steps and weight them by their Euclidean length.
    idx=np.arange(binary.size).reshape(binary.shape)
    i=np.r_[i,idx[:-1,:-1].ravel(),idx[1:,:-1].ravel()]
    j=np.r_[j,idx[1:,1:].ravel(),idx[:-1,1:].ravel()]
    keep=skeleton.ravel()[i]&skeleton.ravel()[j]
    i,j=i[keep],j[keep]
    a,b=np.unravel_index(i,binary.shape),np.unravel_index(j,binary.shape)
    weights=np.hypot(a[0]-b[0],a[1]-b[1])
    return skeleton,coo_matrix((weights,(i,j)),shape=(binary.size,binary.size)).tocsr()


def road_scores(ref,pred,seed):
    ref,pred=ref>=.5,pred>=.5
    rng=np.random.default_rng(seed)
    union=(ref|pred).sum(); intersect=(ref&pred).sum()
    result=dict(iou=intersect/union if union else 1.,dice=2*intersect/(ref.sum()+pred.sum()) if union else 1.)
    fg=np.flatnonzero(ref)
    result.update(reach_correct=0.,reach_total=0.,path_similarity_sum=0.,path_count=0.)
    if len(fg)<2:
        return result
    a=rng.choice(fg,64); b=rng.choice(fg,64)
    labels=ndimage.label(ref)[0].ravel(); got=ndimage.label(pred)[0].ravel()
    good=(labels[a]==labels[b])==((got[a]>0)&(got[a]==got[b]))
    result.update(reach_correct=float(good[a!=b].sum()),reach_total=float((a!=b).sum()))
    sk,graph=skeleton_graph(ref)
    pix=np.flatnonzero(sk)
    if len(pix)<2:
        return result
    a=rng.choice(pix,8); b=rng.choice(pix,8)
    lengths=dijkstra(graph,directed=False,indices=a)[np.arange(len(a)),b]
    keep=np.isfinite(lengths)&(lengths>0)
    if not keep.any():
        return result
    a,b,lengths=a[keep],b[keep],lengths[keep]
    est,g=skeleton_graph(pred); coords=np.argwhere(est)
    similarity=np.zeros(len(a))
    if len(coords):
        tree=cKDTree(coords)
        def snap(points):
            ds,loc=tree.query(np.column_stack(np.unravel_index(points,ref.shape)))
            return ds<=3,np.ravel_multi_index(coords[loc].T,ref.shape)
        ka,pa=snap(a); kb,pb=snap(b)
        deltas=dijkstra(g,directed=False,indices=pa)[np.arange(len(pa)),pb]
        ok=ka&kb&np.isfinite(deltas)
        similarity[ok]=np.maximum(0,1-np.abs(deltas[ok]-lengths[ok])/lengths[ok])
    result.update(path_similarity_sum=float(similarity.sum()),path_count=float(len(a)))
    return result
