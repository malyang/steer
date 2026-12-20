#!/usr/bin/env python3
"""
Graph Matching Baselines using pygmtools.

Implements SM (Spectral Matching), RRWM, and optionally DD-LS0 point-set
graph matching baselines.
"""

import numpy as np
try:
    import pygmtools as pygm
except Exception:  # optional classical environment
    pygm = None
from scipy.spatial.distance import cdist

# Set the backend lazily so importing the core package does not require pygmtools.
if pygm is not None:
    pygm.set_backend('numpy')


def _geometry_affinity(source,target,edge_type="complete",k=5):
    source,target=np.asarray(source,float),np.asarray(target,float)
    if source.ndim!=2 or target.ndim!=2 or source.shape[1:]!=(2,) or target.shape[1:]!=(2,):raise ValueError('Expected2D point sets')
    if not np.isfinite(source).all() or not np.isfinite(target).all():raise ValueError('Nonfinite coordinates')
    n,m=len(source),len(target);size=n*m
    if size*size>100000000:raise MemoryError('Registered affinity limit100million entries exceeded')
    d1,d2=cdist(source,source),cdist(target,target)
    sigma=float(np.median(d1)) if n else 0.
    if sigma<=1e-12:
        positive=np.r_[d1[d1>1e-12],d2[d2>1e-12]];sigma=float(np.median(positive)) if len(positive) else 1.
    def features(d):
        q=d.copy();np.fill_diagonal(q,np.inf);s=np.sort(q,axis=1)
        result=np.full((len(q),5),2*sigma)
        k=min(5,max(0,len(q)-1))
        if k:result[:,:k]=s[:,:k]
        return result
    node=np.exp(-cdist(features(d1),features(d2))**2/(2*sigma*sigma))
    # pygmtools0.6.0 vec(X) = X.T.reshape(-1): index i+n_source*a.
    ii=np.tile(np.arange(n),m);aa=np.repeat(np.arange(m),n)
    K=d1[np.ix_(ii,ii)]
    K-=d2[np.ix_(aa,aa)];np.square(K,out=K);K*=(-1/(2*sigma*sigma));np.exp(K,out=K)
    conn1=np.ones((n,n))-np.eye(n);conn2=np.ones((m,m))-np.eye(m)
    if edge_type not in ['complete','knn']:raise ValueError('Invalid graph type')
    if edge_type=='knn':
        if k<1:raise ValueError('k must be positive')
        for dist,conn in [(d1,conn1),(d2,conn2)]:
            conn[:]=0
            q=dist.copy();np.fill_diagonal(q,np.inf)
            for i in range(len(q)):
                for j in np.argsort(q[i],kind='stable')[:min(k,max(0,len(q)-1))]:conn[i,j]=conn[j,i]=1.
    K*=conn1[np.ix_(ii,ii)]
    K*=conn2[np.ix_(aa,aa)]
    if size:K[np.arange(size),np.arange(size)]=node.T.ravel()
    return K,node,conn1,conn2,sigma

def build_affinity_matrices(pts1,pts2,edge_type='complete',k=5):
    """Correct column-major vec(X) affinity; fixed five-neighbor boundary schema.

    Geometry baseline using five-neighbor node features and the full affinity
    matrix. Native RRWM's default final Hungarian maximizes cardinality;
    partial rejection is provided by a separately named adapter.
    """
    K,node,c1,c2,sigma=_geometry_affinity(pts1,pts2,edge_type,k)
    return K,node,c1,c2


def run_spectral_matching(pts1, pts2):
    """Run Spectral Matching (Leordeanu & Hebert 2005)."""
    n1, n2 = len(pts1), len(pts2)
    if not n1 or not n2:
        return []
    K, node_aff, conn1, conn2 = build_affinity_matrices(pts1, pts2)

    if pygm is None:
        raise ImportError("pygmtools is required for spectral matching")
    X = pygm.sm(K, n1, n2)
    matches_mat = pygm.hungarian(X, n1, n2)
    matches = []
    for i in range(n1):
        j = np.argmax(matches_mat[i])
        if matches_mat[i, j] > 0.5:
            matches.append((i, j))
    return matches


def run_rrwm(pts1, pts2):
    """Run Reweighted Random Walks Matching (Cho et al. 2010)."""
    n1, n2 = len(pts1), len(pts2)
    if not n1 or not n2:
        return []
    K, node_aff, conn1, conn2 = build_affinity_matrices(pts1, pts2)

    if pygm is None:
        raise ImportError("pygmtools is required for RRWM")
    X = pygm.rrwm(K, n1, n2)
    matches_mat = pygm.hungarian(X, n1, n2)
    matches = []
    for i in range(n1):
        j = np.argmax(matches_mat[i])
        if matches_mat[i, j] > 0.5:
            matches.append((i, j))
    return matches


if __name__ == '__main__':
    # Quick test
    np.random.seed(42)
    pts1 = np.random.randn(10, 2)
    theta = np.radians(30)
    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta),  np.cos(theta)]])
    pts2 = (R @ pts1.T).T + np.random.randn(10, 2) * 0.01

    print("Testing SM...")
    matches = run_spectral_matching(pts1, pts2)
    gt = {i: i for i in range(10)}
    correct = sum(1 for s, t in matches if gt.get(s) == t)
    print(f"  SM accuracy: {correct}/{len(matches)}")

    print("Testing RRWM...")
    matches = run_rrwm(pts1, pts2)
    correct = sum(1 for s, t in matches if gt.get(s) == t)
    print(f"  RRWM accuracy: {correct}/{len(matches)}")
