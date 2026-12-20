#!/usr/bin/env python3
"""
Point-cloud matching methods.

Implements:
  1. Nearest-neighbor (M1 baseline)
  2. Hungarian (optimal assignment) on cost matrix
  3. Legacy directed local update (comparison only)
  4. True displacement-MRF graph cut / matched-energy ICM wrappers
  5. ICP wrapper
  6. CPD wrapper
"""

import numpy as np
import warnings
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

try:  # optional acceleration; the NumPy fallback remains fully functional
    from numba import njit
except Exception:  # pragma: no cover - exercised in minimal environments
    njit = None


if njit is not None:
    @njit(cache=True)
    def _icm_core_numba(unary, src_dist, tgt_dist, neighbors, labels,
                        orders, lambda_smooth, pair_scale):
        """Sequential ICM core matching the Python update order exactly."""
        n_iter, n_src = orders.shape
        n_tgt = unary.shape[1]
        k = neighbors.shape[1]
        for iteration in range(n_iter):
            changed = 0
            for pos in range(n_src):
                i = orders[iteration, pos]
                best_l = labels[i]
                best_cost = 1.0e300
                for label in range(n_tgt):
                    smooth = 0.0
                    for q in range(k):
                        j = neighbors[i, q]
                        lj = labels[j]
                        delta = src_dist[i, j] - tgt_dist[label, lj]
                        if delta < 0.0:
                            delta = -delta
                        smooth += delta / pair_scale
                    value = unary[i, label] + lambda_smooth * smooth
                    if value < best_cost:
                        best_cost = value
                        best_l = label
                if best_l != labels[i]:
                    labels[i] = best_l
                    changed += 1
            if changed == 0:
                break
        return labels
else:
    _icm_core_numba = None


def _icm_core_python(unary, src_dist, tgt_dist, neighbors, labels,
                     orders, lambda_smooth, pair_scale):
    """Portable sequential ICM fallback used when Numba is unavailable."""
    n_tgt = unary.shape[1]
    for order in orders:
        changed = 0
        for i in order:
            nn = neighbors[i]
            neighbour_labels = labels[nn]
            smooth_cost = np.abs(
                src_dist[i, nn][None, :] - tgt_dist[:, neighbour_labels]
            ).sum(axis=1) / pair_scale
            best_l = int(np.argmin(unary[i, :n_tgt] + lambda_smooth * smooth_cost))
            if best_l != labels[i]:
                labels[i] = best_l
                changed += 1
        if changed == 0:
            break
    return labels


def _run_icm_core(unary, src_dist, tgt_dist, neighbors, labels, orders,
                  lambda_smooth, pair_scale):
    neighbors = np.asarray(neighbors, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    orders = np.asarray(orders, dtype=np.int64)
    if _icm_core_numba is not None:
        return _icm_core_numba(
            np.ascontiguousarray(unary, dtype=np.float64),
            np.ascontiguousarray(src_dist, dtype=np.float64),
            np.ascontiguousarray(tgt_dist, dtype=np.float64),
            np.ascontiguousarray(neighbors),
            np.ascontiguousarray(labels),
            np.ascontiguousarray(orders),
            float(lambda_smooth),
            float(pair_scale),
        )
    return _icm_core_python(
        unary, src_dist, tgt_dist, neighbors, labels, orders,
        lambda_smooth, pair_scale,
    )


def _as_points(x, name, *, allow_empty=False):
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2); got {arr.shape}")
    if not allow_empty and len(arr) == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf")
    return arr


def _as_cost(x, name="cost_matrix"):
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or min(arr.shape) == 0:
        raise ValueError(f"{name} must be a non-empty 2-D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf")
    return arr


def _normalise_cost(x, mode='max', eps=1e-12):
    """Scale a nonnegative cost matrix while preserving its shape.

    ``max`` reproduces the earlier runs. ``p95`` is less sensitive
    to one extreme outlier and is recommended for new runs.
    """
    x = _as_cost(x)
    if np.any(x < -eps):
        raise ValueError("cost matrices must be nonnegative")
    if mode == 'none':
        return x.copy()
    if mode == 'max':
        scale = float(np.max(x))
    elif mode == 'p95':
        positive = x[x > eps]
        scale = float(np.percentile(positive, 95)) if positive.size else 0.0
    elif mode == 'median':
        positive = x[x > eps]
        scale = float(np.median(positive)) if positive.size else 0.0
    else:
        raise ValueError(f"unknown normalisation mode: {mode}")
    return x / scale if scale > eps else np.zeros_like(x)


# ══════════════════════════════════════════════════════════════════════
# M1: Nearest-Neighbor Matching
# ══════════════════════════════════════════════════════════════════════

def match_nearest_neighbor(pts_src, pts_tgt):
    """
    Match each source point to its nearest target point by Euclidean distance.

    Returns list of (src_idx, tgt_idx) pairs.
    """
    pts_src = _as_points(pts_src, "pts_src")
    pts_tgt = _as_points(pts_tgt, "pts_tgt")
    dist = cdist(pts_src, pts_tgt)
    matches = []
    for i in range(len(pts_src)):
        j = np.argmin(dist[i])
        matches.append((i, j))
    return matches


# ══════════════════════════════════════════════════════════════════════
# Hungarian Matching on feature cost matrix
# ══════════════════════════════════════════════════════════════════════

def match_hungarian(cost_matrix):
    """
    Optimal 1-to-1 matching using the Hungarian algorithm.

    Parameters
    ----------
    cost_matrix : array (N1, N2) — pairwise feature distances

    Returns
    -------
    matches : list of (src_idx, tgt_idx) pairs
    """
    cost_matrix = _as_cost(cost_matrix)
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    return list(zip(row_ind.tolist(), col_ind.tolist()))


def match_partial_hungarian(cost_matrix, *, unmatched_source_cost=1.0,
                            unmatched_target_cost=1.0,
                            return_unmatched=False):
    """One-to-one partial assignment with explicit source/target dummy nodes.

    The augmented matrix has one private dummy column for every source and one
    private dummy row for every target.  Consequently, leaving a point
    unmatched is represented explicitly rather than inferred from a distance
    threshold after assignment.  This is the canonical ``+H`` comparator for
    partial-overlap settings; ICM and graph-cut variants use the same dummy
    penalties in their final Hungarian projection.
    """
    cost = _as_cost(cost_matrix)
    if unmatched_source_cost < 0 or unmatched_target_cost < 0:
        raise ValueError("unmatched costs must be non-negative")
    ns, nt = cost.shape
    finite = cost[np.isfinite(cost)]
    base = float(np.max(finite)) if finite.size else 1.0
    big = max(base, float(unmatched_source_cost),
              float(unmatched_target_cost), 1.0) * (ns + nt + 10.0)
    aug = np.full((ns + nt, nt + ns), big, dtype=np.float64)
    aug[:ns, :nt] = cost
    aug[ns:, nt:] = 0.0
    for i in range(ns):
        aug[i, nt + i] = float(unmatched_source_cost)
    for j in range(nt):
        aug[ns + j, j] = float(unmatched_target_cost)
    rows, cols = linear_sum_assignment(aug)
    matches = sorted((int(i), int(j)) for i, j in zip(rows, cols)
                     if i < ns and j < nt)
    used_s = {i for i, _ in matches}
    used_t = {j for _, j in matches}
    unmatched_s = sorted(set(range(ns)) - used_s)
    unmatched_t = sorted(set(range(nt)) - used_t)
    objective = float(aug[rows, cols].sum())
    if return_unmatched:
        return matches, unmatched_s, unmatched_t, objective
    return matches


# ══════════════════════════════════════════════════════════════════════
# Combined feature + spatial cost
# ══════════════════════════════════════════════════════════════════════

def combined_cost_matrix(feat_dist, spatial_dist, alpha=0.5,
                         normalisation='max'):
    """
    Combine feature distance and spatial distance into a single cost matrix.

    cost = alpha * feat_dist_normalized + (1 - alpha) * spatial_dist_normalized

    Parameters
    ----------
    feat_dist : array (N1, N2) — feature distance matrix
    spatial_dist : array (N1, N2) — spatial distance matrix
    alpha : float — weight for feature distance (0 = pure spatial, 1 = pure feature)
    """
    feat_dist = _as_cost(feat_dist, "feat_dist")
    spatial_dist = _as_cost(spatial_dist, "spatial_dist")
    if feat_dist.shape != spatial_dist.shape:
        raise ValueError("feature and spatial cost matrices must have same shape")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must lie in [0, 1]")
    fn = _normalise_cost(feat_dist, normalisation)
    sn = _normalise_cost(spatial_dist, normalisation)
    return alpha * fn + (1 - alpha) * sn


# ══════════════════════════════════════════════════════════════════════
# MRF matching by ICM
# ══════════════════════════════════════════════════════════════════════

def match_mrf_icm(feat_dist, spatial_src, spatial_tgt,
                  lambda_smooth=1.0, n_iter=5, k_neighbors=5,
                  *, random_state=0, normalise_terms=True,
                  enforce_one_to_one=False):
    """
    Seed-fixed sequential matching with a pairwise-distance term.

    NOT an MRF energy minimiser, despite the ``icm`` in the name.
    Source i is updated by minimising ONLY its own unary plus its OUTGOING
    neighbour terms,

      Q_i(l; L) = D_i(l) + lambda * sum_{j in N_i} |d_src(i,j) - d_tgt(l, L_j)|

    where N_i is the DIRECTED k-NN list of i.  Terms in which i appears merely
    as some other source's neighbour are omitted, so this is not coordinate
    descent on any joint energy over the undirected graph: the aggregate
    sum_i Q_i(L_i; L) can RISE across an update, and no descent or
    local-optimality guarantee holds.  The name is retained for backward
    compatibility of saved result files.

    This routine is also *not* a graph-cut solver.  ``random_state`` fixes the
    sweep order, which makes a run repeatable for fixed arrays and library
    versions -- not invariant to reindexing, since ties are broken by array
    order.  With ``normalise_terms=True`` the unary and pairwise terms
    are placed on comparable robust scales; earlier runs used raw
    terms and therefore require re-tuning before their numbers can be replaced.

    Parameters
    ----------
    feat_dist : array (N1, N2) — feature distance matrix
    spatial_src : array (N1, 2) — source coordinates
    spatial_tgt : array (N2, 2) — target coordinates
    lambda_smooth : float — smoothness weight
    n_iter : int — ICM iterations
    k_neighbors : int — neighborhood size for smoothness

    Returns
    -------
    matches : list of (src_idx, tgt_idx) pairs
    """
    feat_dist = _as_cost(feat_dist, "feat_dist")
    spatial_src = _as_points(spatial_src, "spatial_src")
    spatial_tgt = _as_points(spatial_tgt, "spatial_tgt")
    N1, N2 = feat_dist.shape
    if len(spatial_src) != N1 or len(spatial_tgt) != N2:
        raise ValueError("coordinate counts must match feat_dist shape")
    if lambda_smooth < 0 or int(n_iter) != n_iter or n_iter < 1:
        raise ValueError("lambda_smooth must be >=0 and n_iter a positive integer")
    if int(k_neighbors) != k_neighbors or k_neighbors < 1:
        raise ValueError("k_neighbors must be a positive integer")
    n_iter, k_neighbors = int(n_iter), min(int(k_neighbors), max(N1 - 1, 1))

    # Build source neighborhood graph (k nearest neighbors)
    src_dist = cdist(spatial_src, spatial_src)
    neighbors = []
    for i in range(N1):
        sorted_idx = np.argsort(src_dist[i])
        nn = sorted_idx[1:k_neighbors + 1]  # exclude self
        neighbors.append(nn)

    # Target pairwise distances
    tgt_dist = cdist(spatial_tgt, spatial_tgt)

    # Initialize with Hungarian (handle N1 != N2)
    # linear_sum_assignment returns arrays of length min(N1, N2)
    row_init, col_init = linear_sum_assignment(feat_dist)
    # labels[i] = target index assigned to source i; default to nearest target by feature
    labels = np.argmin(feat_dist, axis=1)  # length N1
    for r, c in zip(row_init, col_init):
        labels[r] = c

    unary = _normalise_cost(feat_dist, 'p95') if normalise_terms else feat_dist
    pair_scale = np.median(src_dist[src_dist > 0]) if normalise_terms else 1.0
    if not np.isfinite(pair_scale) or pair_scale <= 0:
        pair_scale = 1.0

    rng = np.random.default_rng(random_state)
    orders = np.stack([rng.permutation(N1) for _ in range(n_iter)], axis=0)
    labels = _run_icm_core(
        unary, src_dist, tgt_dist, neighbors, labels, orders,
        lambda_smooth, pair_scale,
    )

    if enforce_one_to_one:
        # Convert the final local configuration into a global one-to-one
        # assignment.  The unary term remains exact; the pairwise contribution
        # is fixed at the final neighbours' labels, yielding a deterministic
        # linear-assignment projection rather than duplicate target labels.
        projected = np.zeros((N1, N2), dtype=np.float64)
        for i in range(N1):
            projected[i] = unary[i]
            for j in neighbors[i]:
                lj = labels[j]
                projected[i] += (lambda_smooth *
                                 np.abs(src_dist[i, j] - tgt_dist[:, lj]) /
                                 pair_scale)
        return match_hungarian(projected)
    return [(i, int(labels[i])) for i in range(N1)]


def _match_graph_cut_legacy(feat_dist, spatial_src, spatial_tgt,
                            lambda_smooth=1.0, n_iter=5, k_neighbors=5,
                            random_state=0):
    """Stochastic local update retained as a legacy comparison.

    The sweep order uses an explicit ``default_rng(random_state)`` so the arm is
    reproducible run-to-run. Note that this is not bit-identical to the earlier
    unseeded global NumPy RNG implementation, so a re-run re-rolls this arm.

    Exposed as ``Legacy PS+GC``, which is a stochastic directed local update and
    not a graph-cut solver.
    """
    feat_dist = _as_cost(feat_dist, "feat_dist")
    spatial_src = _as_points(spatial_src, "spatial_src")
    spatial_tgt = _as_points(spatial_tgt, "spatial_tgt")
    N1, N2 = feat_dist.shape
    src_dist = cdist(spatial_src, spatial_src)
    neighbors = []
    for i in range(N1):
        sorted_idx = np.argsort(src_dist[i])
        neighbors.append(sorted_idx[1:k_neighbors + 1])
    tgt_dist = cdist(spatial_tgt, spatial_tgt)
    row_init, col_init = linear_sum_assignment(feat_dist)
    labels = np.argmin(feat_dist, axis=1)
    for r, c in zip(row_init, col_init):
        labels[r] = c
    rng = np.random.default_rng(random_state)
    orders = np.stack([rng.permutation(N1) for _ in range(n_iter)], axis=0)
    labels = _run_icm_core(
        feat_dist, src_dist, tgt_dist, neighbors, labels, orders,
        lambda_smooth, 1.0,
    )
    return [(i, int(labels[i])) for i in range(N1)]


def match_graph_cut_legacy(feat_dist, spatial_src, spatial_tgt,
                           lambda_smooth=1.0, n_iter=5, k_neighbors=5,
                           random_state=0):
    """Wrapper for the legacy method mislabeled ``Graph Cut``.

    This function never constructs a flow network.  It is retained only as a
    comparison and must be reported as ``Legacy PS+GC`` (stochastic directed
    ICM).
    """
    warnings.warn(
        "legacy PS+GC is stochastic directed ICM, not graph cut",
        DeprecationWarning,
        stacklevel=2,
    )
    return _match_graph_cut_legacy(
        feat_dist, spatial_src, spatial_tgt,
        lambda_smooth=lambda_smooth, n_iter=n_iter,
        k_neighbors=k_neighbors, random_state=random_state,
    )


def match_graph_cut(feat_dist, spatial_src, spatial_tgt,
                    lambda_smooth=0.35, n_iter=8, k_neighbors=6,
                    *, candidate_k=8, max_labels=48,
                    displacement_weight=0.35,
                    displacement_truncation=1.0,
                    normalisation="p95", backend="auto",
                    allow_unmatched=False,
                    unmatched_source_cost=1.0,
                    unmatched_target_cost=1.0,
                    return_result=False):
    """True alpha-expansion graph-cut correspondence with Hungarian projection.

    The graph-cut stage optimises an explicit metric displacement-label MRF.
    Each binary alpha-expansion move is solved exactly by s--t min-cut; the
    multi-label result and subsequent one-to-one projection are approximate and
    are not described as a globally optimal quadratic assignment.
    """
    from .graph_cut_matching import GraphCutConfig, match_displacement_mrf

    config = GraphCutConfig(
        candidate_k=int(candidate_k),
        max_labels=int(max_labels),
        k_neighbors=int(k_neighbors),
        lambda_smooth=float(lambda_smooth),
        displacement_weight=float(displacement_weight),
        displacement_truncation=float(displacement_truncation),
        feature_normalization=str(normalisation),
        max_cycles=int(n_iter),
        backend=str(backend),
        allow_unmatched=bool(allow_unmatched),
        unmatched_source_cost=float(unmatched_source_cost),
        unmatched_target_cost=float(unmatched_target_cost),
    )
    result = match_displacement_mrf(
        feat_dist, spatial_src, spatial_tgt, optimizer="graph_cut", config=config
    )
    return result if return_result else result.matches


# ══════════════════════════════════════════════════════════════════════
# ICP (Iterative Closest Point)
# ══════════════════════════════════════════════════════════════════════

def match_icp(pts_src, pts_tgt, max_iter=50, tol=1e-6):
    """
    2D ICP: iteratively find closest points and compute rigid transform.

    Returns
    -------
    matches : list of (src_idx, tgt_idx) — final correspondences
    R : array (2, 2) — rotation matrix
    t : array (2,) — translation vector
    """
    pts_src = _as_points(pts_src, "pts_src")
    pts_tgt = _as_points(pts_tgt, "pts_tgt")
    src = pts_src.copy()
    N = len(src)

    R_total = np.eye(2)
    t_total = np.zeros(2)

    for _ in range(max_iter):
        # Find closest target for each source
        dist = cdist(src, pts_tgt)
        closest = np.argmin(dist, axis=1)
        matched_tgt = pts_tgt[closest]

        # Compute rigid transformation (Procrustes)
        src_mean = src.mean(axis=0)
        tgt_mean = matched_tgt.mean(axis=0)
        src_c = src - src_mean
        tgt_c = matched_tgt - tgt_mean

        H = src_c.T @ tgt_c
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        t = tgt_mean - R @ src_mean

        # Apply
        src_new = (R @ src.T).T + t
        shift = np.max(np.abs(src_new - src))
        src = src_new

        R_total = R @ R_total
        t_total = R @ t_total + t

        if shift < tol:
            break

    # Final correspondences
    dist = cdist(src, pts_tgt)
    closest = np.argmin(dist, axis=1)
    matches = [(i, closest[i]) for i in range(N)]

    return matches, R_total, t_total


# ══════════════════════════════════════════════════════════════════════
# CPD (Coherent Point Drift) — simplified 2D rigid version
# ══════════════════════════════════════════════════════════════════════

def match_cpd_rigid(pts_src, pts_tgt, max_iter=100, tol=1e-5, w=0.1):
    """
    Simplified rigid CPD (Myronenko & Song, 2010).

    Treats point sets as GMM centroids; uses EM to find rigid transformation.

    Parameters
    ----------
    pts_src : array (N, 2) — source (GMM centroids)
    pts_tgt : array (M_pts, 2) — target (data points)
    w : float — outlier weight (0 = no outliers, 1 = all outliers)

    Returns
    -------
    matches : list of (src_idx, tgt_idx) pairs (hard assignment)
    R : rotation matrix
    t : translation
    s : scale
    """
    pts_src = _as_points(pts_src, "pts_src")
    pts_tgt = _as_points(pts_tgt, "pts_tgt")
    N = len(pts_src)
    M_pts = len(pts_tgt)
    D = 2

    # Initialize
    src = pts_src.copy().astype(float)
    R = np.eye(D)
    t = np.zeros(D)
    s = 1.0

    # Initial sigma^2
    diff = src[:, np.newaxis, :] - pts_tgt[np.newaxis, :, :]
    sigma2 = np.sum(diff ** 2) / (D * N * M_pts)

    for _ in range(max_iter):
        # E-step: compute P(m|n) — responsibility matrix
        transformed = s * (R @ src.T).T + t
        dist2 = cdist(transformed, pts_tgt, 'sqeuclidean')
        P = np.exp(-dist2 / (2 * sigma2))
        # Add uniform outlier
        c = (2 * np.pi * sigma2) ** (D / 2) * w / (1 - w) * N / M_pts
        denom = P.sum(axis=0) + c
        P = P / denom[np.newaxis, :]

        # M-step
        Np = P.sum()
        if Np < 1e-10:
            break

        mu_x = (P @ pts_tgt).sum(axis=0) / Np
        mu_y = (P.sum(axis=1)[:, np.newaxis] * src).sum(axis=0) / Np

        X_hat = pts_tgt - mu_x
        Y_hat = src - mu_y

        A = X_hat.T @ P.T @ Y_hat
        U, _, Vt = np.linalg.svd(A)
        C = np.eye(D)
        C[-1, -1] = np.linalg.det(U @ Vt)
        R = U @ C @ Vt

        s_num = np.trace(A.T @ R)
        s_den = np.trace(Y_hat.T @ np.diag(P.sum(axis=1)) @ Y_hat)
        s = s_num / s_den if s_den > 1e-10 else 1.0

        t = mu_x - s * R @ mu_y

        # Update sigma^2
        sigma2_new = (np.trace(X_hat.T @ np.diag(P.sum(axis=0)) @ X_hat) -
                      s * np.trace(A.T @ R)) / (Np * D)
        sigma2_new = max(sigma2_new, 1e-10)

        if abs(sigma2 - sigma2_new) < tol:
            break
        sigma2 = sigma2_new

    # Hard assignment
    transformed = s * (R @ src.T).T + t
    dist = cdist(transformed, pts_tgt)
    closest = np.argmin(dist, axis=1)
    matches = [(i, closest[i]) for i in range(N)]

    return matches, R, t, s


# ══════════════════════════════════════════════════════════════════════
# Feature-based matching pipeline
# ══════════════════════════════════════════════════════════════════════

def feature_match(feats_src, feats_tgt, pts_src=None, pts_tgt=None,
                  method='hungarian', alpha=0.7, lambda_smooth=1.0,
                  *, distance_metric='euclidean', random_state=0,
                  enforce_one_to_one=True):
    """
    Match two point sets using precomputed features.

    Parameters
    ----------
    feats_src, feats_tgt : array (N1, D), (N2, D) — feature vectors
    pts_src, pts_tgt : array (N1, 2), (N2, 2) — coordinates (needed for graph-cut)
    method : str — 'hungarian' or 'graph_cut'
    alpha : float — feature vs spatial weight (for combined cost)
    lambda_smooth : float — smoothness weight (for graph-cut)

    Returns
    -------
    matches : list of (src_idx, tgt_idx)
    """
    from .features import feature_distance_matrix

    feat_dist = feature_distance_matrix(feats_src, feats_tgt,
                                        metric=distance_metric)

    if method == 'hungarian':
        if pts_src is not None and pts_tgt is not None:
            spatial_dist = cdist(pts_src, pts_tgt)
            cost = combined_cost_matrix(feat_dist, spatial_dist, alpha)
        else:
            cost = feat_dist
        return match_hungarian(cost)

    elif method in {'mrf_icm', 'graph_cut'}:
        if pts_src is None or pts_tgt is None:
            raise ValueError("MRF-ICM requires spatial coordinates")
        if method == 'graph_cut':
            return match_graph_cut(
                feat_dist, pts_src, pts_tgt, lambda_smooth=lambda_smooth
            )
        return match_mrf_icm(
            feat_dist, pts_src, pts_tgt, lambda_smooth,
            random_state=random_state,
            enforce_one_to_one=enforce_one_to_one,
        )

    else:
        raise ValueError(f"Unknown matching method: {method}")
