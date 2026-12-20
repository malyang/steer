#!/usr/bin/env python3
"""
Zernike Moment Features for 2D Point Clouds.

Zernike moments are a classical rotation-invariant image descriptor
(Teague 1980, Kim & Kim 2000). We adapt them to point clouds:

  A_{n,m}(i) = (n+1)/pi * sum_{j: r_j<=1} R_{n,|m|}(r_j) * exp(-i*m*theta_j)

where (r_j, theta_j) are polar coordinates of neighbor j relative to point i,
normalized so that max neighbor distance = 1.

Rotation invariance: |A_{n,m}| is invariant because rotating by phi shifts
each exp(-i*m*theta_j) -> exp(-i*m*(theta_j+phi)) = exp(-i*m*phi) * exp(-i*m*theta_j),
so A_{n,m} -> A_{n,m} * exp(-i*m*phi) and |A_{n,m}| is unchanged.

The |A_{n,m}| are NOT a complete invariant (phase information lost), similar to
the power spectrum |a_{m,n}| in the Fourier--Bessel approach. This makes them a fair comparison:
both PS and Zernike are incomplete invariants of similar algebraic structure.

Reference: Kim H.S., Kim H.J. (2000). A region-based shape descriptor using
  Zernike moments. Signal Processing: Image Communication, 16(1-2), 95-102.
"""

import numpy as np
from math import factorial


def _zernike_radial(n, m, r):
    """
    Compute Zernike radial polynomial R_{n,m}(r).

    Valid when n >= 0, m >= 0, (n-m) % 2 == 0, m <= n.
    Returns R_{n,m}(r) for each element of r.

    Formula:
        R_{n,m}(r) = sum_{s=0}^{(n-m)//2} (-1)^s * (n-s)! / (s! * ((n+m)/2-s)! * ((n-m)/2-s)!) * r^{n-2s}
    """
    assert m >= 0 and (n - m) % 2 == 0 and m <= n, f"Invalid (n={n}, m={m}) for Zernike"
    result = np.zeros_like(r, dtype=float)
    for s in range((n - m) // 2 + 1):
        num = factorial(n - s)
        den = factorial(s) * factorial((n + m) // 2 - s) * factorial((n - m) // 2 - s)
        coeff = ((-1) ** s) * num / den
        result += coeff * (r ** (n - 2 * s))
    return result


def _valid_nm_pairs(n_max):
    """Return list of valid (n, m) pairs for Zernike moments up to order n_max.

    Uses m >= 0 only (since |A_{n,-m}| = |A_{n,m}| for real-valued inputs)
    to avoid redundant features.
    """
    pairs = []
    for n in range(n_max + 1):
        for m in range(0, n + 1):
            if (n - m) % 2 == 0:
                pairs.append((n, m))
    return pairs


def zernike_moment_single(ref_xy, neighbor_xys, n_max=8, R_max=None):
    """
    Compute Zernike moment magnitude features for a single point.

    Parameters
    ----------
    ref_xy : array (2,)
    neighbor_xys : array (K, 2) — all other points
    n_max : int — maximum order (higher = more discriminative, slower)
    R_max : float — normalization radius (auto: max neighbor distance)

    Returns
    -------
    feat : array of |A_{n,m}| for all valid (n,m) pairs
    """
    # Cast to float64 BEFORE subtraction to avoid integer wrap-around on
    # unsigned types (e.g. uint16 in CMU Hotel data). Same fix as
    # features.py::compute_fb_coefficients.
    neighbor_xys = np.asarray(neighbor_xys, dtype=np.float64)
    ref_xy = np.asarray(ref_xy, dtype=np.float64)
    dx = neighbor_xys[:, 0] - ref_xy[0]
    dy = neighbor_xys[:, 1] - ref_xy[1]
    r = np.sqrt(dx ** 2 + dy ** 2)
    theta = np.arctan2(dy, dx)

    nonzero = r > 1e-10
    r_nz = r[nonzero]
    theta_nz = theta[nonzero]

    pairs = _valid_nm_pairs(n_max)

    if len(r_nz) == 0:
        return np.zeros(len(pairs))

    # Normalize r to [0,1]
    if R_max is None:
        R_max = r_nz.max()
    if R_max < 1e-10:
        return np.zeros(len(pairs))

    r_norm = r_nz / R_max
    inside = r_norm <= 1.0
    r_in = r_norm[inside]
    theta_in = theta_nz[inside]

    if len(r_in) == 0:
        return np.zeros(len(pairs))

    feat = []
    for (n, m) in pairs:
        R_vals = _zernike_radial(n, m, r_in)
        # The declared point-set moment convention includes (n+1)/pi.
        # Keeping m>=0 removes the conjugate duplicate; sqrt(2) preserves the
        # energy of the omitted +/-m pair under the real-input convention.
        angular = np.exp(-1j * m * theta_in)
        A = ((n + 1) / np.pi) * np.sum(R_vals * angular)
        if m > 0:
            A *= np.sqrt(2.0)
        feat.append(abs(A))

    return np.array(feat)


def zernike_features_batch(centroids, n_max=8, R_max=None):
    """
    Compute Zernike moment features for all points in a point cloud.

    Parameters
    ----------
    centroids : array (N, 2)
    n_max : int — maximum Zernike order
    R_max : float — global normalization radius (auto if None)

    Returns
    -------
    feats : array (N, D) where D = len(_valid_nm_pairs(n_max))
    """
    centroids = np.asarray(centroids, dtype=np.float64)
    N = len(centroids)

    # Global R_max: use median pairwise distance * 2 (same as PS/features.py)
    if R_max is None:
        from scipy.spatial.distance import pdist
        if N > 1:
            R_max = 2.0 * np.median(pdist(centroids))
        else:
            R_max = 1.0

    feats = []
    for i in range(N):
        others = np.delete(centroids, i, axis=0)
        feat = zernike_moment_single(centroids[i], others, n_max=n_max, R_max=R_max)
        feats.append(feat)

    return np.array(feats)


def feature_dim(n_max=8):
    """Return feature dimension for given n_max."""
    return len(_valid_nm_pairs(n_max))


if __name__ == '__main__':
    # Quick sanity check
    np.random.seed(42)
    pts = np.random.randn(20, 2) * 10

    feats = zernike_features_batch(pts, n_max=8)
    print(f"Zernike features shape: {feats.shape}")  # (20, 25) for n_max=8
    print(f"Valid (n,m) pairs: {_valid_nm_pairs(8)}")

    # Rotation invariance check
    theta_test = np.radians(45)
    R = np.array([[np.cos(theta_test), -np.sin(theta_test)],
                  [np.sin(theta_test),  np.cos(theta_test)]])
    pts_rot = (R @ pts.T).T

    feats_rot = zernike_features_batch(pts_rot, n_max=8)

    # Features should be same before and after rotation (up to floating point)
    max_diff = np.max(np.abs(feats - feats_rot))
    print(f"Max feature diff after 45deg rotation: {max_diff:.6f}")
    print("PASS" if max_diff < 1e-6 else f"FAIL (max_diff={max_diff:.4f})")
