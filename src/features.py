#!/usr/bin/env python3
"""
SE(2)-invariant feature extraction for 2-D point clouds.

Implements Fourier-Bessel (FB) features, bispectrum, and Mellin-scale features
for SE(2)-invariant point-set descriptors.

Feature hierarchy (rotation invariance):
  Level 1: Angular DFT magnitude |f_hat(m)|          — angular only
  Level 2: FB power spectrum |a_{m,n}|                — angular + radial
  Level 3: FB bispectrum B(m1,n1; m2,n2; n3)          — phase-sensitive;
                                                        conditionally complete
  Level 4: Mellin features |c_{m,omega}|              — rotation + scale invariant
"""

import numpy as np
from scipy.special import jv, jn_zeros
from scipy.optimize import minimize_scalar


# ══════════════════════════════════════════════════════════════════════
# Bessel zeros cache (precomputed for speed)
# ══════════════════════════════════════════════════════════════════════

_BESSEL_ZEROS_CACHE = {}


def _as_points(x, name, *, allow_empty=True):
    """Return a finite ``float64`` array with shape ``(N, 2)``.

    Centralising this check prevents the unsigned-integer subtraction bug that
    previously affected CMU Hotel and also gives experiment scripts a clear
    failure instead of propagating NaNs into a cost matrix.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1 and arr.size == 2:
        arr = arr.reshape(1, 2)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2); got {arr.shape}")
    if not allow_empty and len(arr) == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf")
    return arr


def _as_point(x, name="ref_xy"):
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape != (2,):
        raise ValueError(f"{name} must have shape (2,); got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf")
    return arr


def _validate_orders(m_max, n_max):
    if int(m_max) != m_max or m_max < 0:
        raise ValueError("m_max must be a non-negative integer")
    if int(n_max) != n_max or n_max < 1:
        raise ValueError("n_max must be a positive integer")
    return int(m_max), int(n_max)


def _validate_radius(R_max):
    R_max = float(R_max)
    if not np.isfinite(R_max) or R_max <= 0:
        raise ValueError(f"R_max must be finite and positive; got {R_max}")
    return R_max


def _get_bessel_zeros(m_abs, n_max):
    """Get first n_max positive zeros of J_{m_abs}."""
    key = (m_abs, n_max)
    if key not in _BESSEL_ZEROS_CACHE:
        _BESSEL_ZEROS_CACHE[key] = jn_zeros(m_abs, n_max)
    return _BESSEL_ZEROS_CACHE[key]


# ══════════════════════════════════════════════════════════════════════
# Core: Fourier-Bessel coefficients
# ══════════════════════════════════════════════════════════════════════

def compute_fb_coefficients(ref_xy, neighbor_xys, R_max, m_max=8, n_max=5):
    """
    Compute Fourier-Bessel expansion coefficients a_{m,n} for a single point.

    Expansion:
      a_{m,n} = sum_j J_{|m|}(alpha_{|m|,n} * r_j / R_max) * exp(-i*m*theta_j)

    where (r_j, theta_j) are polar coords of neighbors relative to ref point.

    Parameters
    ----------
    ref_xy : array (2,) — reference point coordinates
    neighbor_xys : array (K, 2) — neighbor point coordinates
    R_max : float — neighborhood radius
    m_max : int — max angular frequency (m in [-m_max, m_max])
    n_max : int — max radial order (n in [1, n_max])

    Returns
    -------
    coeffs : dict mapping (m, n) -> complex coefficient a_{m,n}
    """
    # Cast to float64 BEFORE subtraction to avoid integer wrap-around on
    # unsigned types (e.g. uint16: 164 - 389 wraps to 65311 rather than -225,
    # breaking the polar conversion).
    neighbor_xys = _as_points(neighbor_xys, "neighbor_xys")
    ref_xy = _as_point(ref_xy)
    R_max = _validate_radius(R_max)
    m_max, n_max = _validate_orders(m_max, n_max)

    # Relative coordinates → polar
    dx = neighbor_xys[:, 0] - ref_xy[0]
    dy = neighbor_xys[:, 1] - ref_xy[1]
    r = np.sqrt(dx**2 + dy**2)
    theta = np.arctan2(dy, dx)

    # Filter to within R_max
    mask = r <= R_max
    r = r[mask]
    theta = theta[mask]

    if len(r) == 0:
        coeffs = {}
        for m in range(-m_max, m_max + 1):
            for n in range(1, n_max + 1):
                coeffs[(m, n)] = 0.0 + 0.0j
        return coeffs

    # Precompute angular exponentials for each m
    exp_cache = {}
    for m in range(-m_max, m_max + 1):
        exp_cache[m] = np.exp(-1j * m * theta)

    coeffs = {}
    for m in range(-m_max, m_max + 1):
        m_abs = abs(m)
        zeros = _get_bessel_zeros(m_abs, n_max)
        for n in range(1, n_max + 1):
            alpha = zeros[n - 1]
            bessel_vals = jv(m_abs, alpha * r / R_max)
            coeffs[(m, n)] = np.sum(bessel_vals * exp_cache[m])

    return coeffs


def compute_fb_coefficients_batch(centroids, R_max, m_max=8, n_max=5):
    """Compute FB coefficients for every reference point in one cloud.

    This is algebraically identical to calling :func:`compute_fb_coefficients`
    for each point, but evaluates each ``(m,n)`` basis on the full pairwise
    distance/angle matrices.  The previous nested Python implementation made
    the main evaluation unnecessarily slow and encouraged incomplete
    parameter sweeps; the vectorised version is typically orders of magnitude
    faster for the 30--250 point sets used here.

    Returns a list of ``N`` dictionaries mapping ``(m,n)`` to complex values,
    preserving the original public API and feature ordering.
    """
    centroids = _as_points(centroids, "centroids", allow_empty=False)
    R_max = _validate_radius(R_max)
    m_max, n_max = _validate_orders(m_max, n_max)
    N = len(centroids)

    # delta[i,j] is neighbour j relative to reference i.
    delta = centroids[None, :, :] - centroids[:, None, :]
    r = np.linalg.norm(delta, axis=2)
    theta = np.arctan2(delta[:, :, 1], delta[:, :, 0])
    valid = (r <= R_max) & (~np.eye(N, dtype=bool))
    rho = r / R_max

    all_coeffs = [dict() for _ in range(N)]
    for m in range(-m_max, m_max + 1):
        m_abs = abs(m)
        phase = np.exp(-1j * m * theta)
        zeros = _get_bessel_zeros(m_abs, n_max)
        for n, alpha in enumerate(zeros, start=1):
            response = jv(m_abs, alpha * rho) * phase
            sums = np.where(valid, response, 0.0).sum(axis=1)
            for i, value in enumerate(sums):
                all_coeffs[i][(m, n)] = complex(value)
    return all_coeffs


# ══════════════════════════════════════════════════════════════════════
# Feature vectors from coefficients
# ══════════════════════════════════════════════════════════════════════

def power_spectrum(coeffs, m_max=8, n_max=5, *, unique_m=False,
                   normalize=False):
    """
    Power spectrum features: |a_{m,n}| for all (m,n).

    Rotation invariant: Under rotation by phi,
    a_{m,n} -> a_{m,n} * exp(-i*m*phi), so |a_{m,n}| is unchanged. The sign is
    negative because the pairing is against conj(psi_{m,n}), which is what the
    code below computes (`phase = np.exp(-1j * m * theta)`).

    By default the original storage layout is retained, with both positive
    and negative angular orders.  For a real point measure these magnitudes
    are redundant because ``|a[-m,n]| = |a[m,n]|``.  Set ``unique_m=True`` to
    return only ``m=0,...,m_max``; this is the recommended layout for new
    runs.  ``normalize=True`` divides by the L2 norm and is useful when
    neighbourhood cardinality varies substantially.
    """
    m_max, n_max = _validate_orders(m_max, n_max)
    feat = []
    m_values = range(0, m_max + 1) if unique_m else range(-m_max, m_max + 1)
    for m in m_values:
        for n in range(1, n_max + 1):
            feat.append(abs(coeffs.get((m, n), 0.0)))
    feat = np.asarray(feat, dtype=np.float64)
    if normalize:
        denom = np.linalg.norm(feat)
        if denom > 0:
            feat = feat / denom
    return feat


def power_spectrum_batch(all_coeffs, m_max=8, n_max=5, *, unique_m=False,
                         normalize=False):
    """Power spectrum for all points. Returns (N, D) array."""
    return np.array([
        power_spectrum(c, m_max, n_max, unique_m=unique_m,
                       normalize=normalize)
        for c in all_coeffs
    ])


def bispectrum(coeffs, m_max=4, n_max=3):
    """
    Bispectrum features: B(m1,n1; m2,n2; n3) = a_{m1,n1} * a_{m2,n2} * conj(a_{m1+m2,n3}).

    Properties:
    - Rotation invariant and phase-sensitive.
    - Completeness requires a sufficiently rich, non-degenerate coefficient
      set; this routine does not test those hypotheses.
    - Under rotation: each factor picks up exp(-i*m*phi), the product's phases cancel.
    - Uses symmetry reduction: m1 >= 0, m2 >= m1 to avoid redundancy.

    Parameters: m_max and n_max are typically smaller than for PS (computational cost).
    """
    feat = []
    for m1 in range(0, m_max + 1):
        for n1 in range(1, n_max + 1):
            for m2 in range(m1, m_max + 1):
                for n2 in range(1, n_max + 1):
                    m3 = m1 + m2
                    if abs(m3) > m_max:
                        continue
                    for n3 in range(1, n_max + 1):
                        a1 = coeffs.get((m1, n1), 0.0)
                        a2 = coeffs.get((m2, n2), 0.0)
                        a3 = coeffs.get((m3, n3), 0.0)
                        B = a1 * a2 * np.conj(a3)
                        feat.append(B.real)
                        feat.append(B.imag)
    return np.array(feat)


def bispectrum_batch(all_coeffs, m_max=4, n_max=3):
    """Bispectrum for all points. Returns (N, D) array."""
    return np.array([bispectrum(c, m_max, n_max) for c in all_coeffs])


# ══════════════════════════════════════════════════════════════════════
# Angular-only DFT features (simpler, faster)
# ══════════════════════════════════════════════════════════════════════

def angular_histogram(ref_xy, neighbor_xys, M=36):
    """
    Compute angular histogram (sinogram) for a single point.

    Parameters
    ----------
    ref_xy : array (2,) — reference point
    neighbor_xys : array (K, 2) — all other points
    M : int — number of angular bins

    Returns
    -------
    hist : array (M,) — normalized angular histogram
    """
    ref_xy = _as_point(ref_xy)
    neighbor_xys = _as_points(neighbor_xys, "neighbor_xys")
    if int(M) != M or M < 2:
        raise ValueError("M must be an integer >= 2")
    M = int(M)
    dx = neighbor_xys[:, 0] - ref_xy[0]
    dy = neighbor_xys[:, 1] - ref_xy[1]
    angles = np.arctan2(dy, dx) % (2 * np.pi)
    bin_idx = np.minimum((angles / (2 * np.pi) * M).astype(int), M - 1)
    hist = np.bincount(bin_idx, minlength=M).astype(float)
    total = hist.sum()
    if total > 0:
        hist /= total
    return hist


def angular_dft_magnitude(hist):
    """
    DFT magnitude of angular histogram — rotation invariant.

    |DFT(hist)| is invariant because rotation = circular shift of bins,
    which only changes the phase of DFT coefficients.

    Returns first M//2 + 1 magnitudes (real input → conjugate symmetric).
    """
    hist = np.asarray(hist, dtype=np.float64)
    if hist.ndim != 1 or len(hist) < 2 or not np.all(np.isfinite(hist)):
        raise ValueError("hist must be a finite one-dimensional array")
    M = len(hist)
    dft = np.fft.fft(hist) / np.sqrt(M)
    return np.abs(dft[:M // 2 + 1])


def angular_features_batch(centroids, M=36):
    """
    Compute angular DFT magnitude features for all points.

    Returns (N, M//2+1) array.
    """
    centroids = _as_points(centroids, "centroids", allow_empty=False)
    N = len(centroids)
    feats = []
    for i in range(N):
        others = np.delete(centroids, i, axis=0)
        hist = angular_histogram(centroids[i], others, M)
        feats.append(angular_dft_magnitude(hist))
    return np.array(feats)


# ══════════════════════════════════════════════════════════════════════
# Shape Context (Belongie et al. 2002) — baseline
# ══════════════════════════════════════════════════════════════════════

def shape_context(ref_xy, neighbor_xys, n_radial=5, n_angular=12,
                  r_inner=None, r_outer=None):
    """
    Shape context descriptor for a single point.

    Log-polar histogram of relative point positions.
    NOT rotation invariant (depends on coordinate frame).

    Parameters
    ----------
    ref_xy : array (2,)
    neighbor_xys : array (K, 2)
    n_radial : int — number of radial bins (log-spaced)
    n_angular : int — number of angular bins
    r_inner, r_outer : float — inner/outer radius (auto if None)

    Returns
    -------
    hist : array (n_radial * n_angular,) — flattened log-polar histogram
    """
    ref_xy = _as_point(ref_xy)
    neighbor_xys = _as_points(neighbor_xys, "neighbor_xys")
    if int(n_radial) != n_radial or n_radial < 1:
        raise ValueError("n_radial must be a positive integer")
    if int(n_angular) != n_angular or n_angular < 2:
        raise ValueError("n_angular must be an integer >= 2")
    n_radial, n_angular = int(n_radial), int(n_angular)
    dx = neighbor_xys[:, 0] - ref_xy[0]
    dy = neighbor_xys[:, 1] - ref_xy[1]
    r = np.sqrt(dx**2 + dy**2)
    theta = np.arctan2(dy, dx) % (2 * np.pi)

    # Filter out zero-distance points
    nonzero = r > 1e-10
    r = r[nonzero]
    theta = theta[nonzero]

    if len(r) == 0:
        return np.zeros(n_radial * n_angular)

    if r_outer is None:
        r_outer = np.max(r) * 1.01
    if r_inner is None:
        r_inner = r_outer / (2 ** n_radial)

    # Log-spaced radial bins
    log_r = np.log(r + 1e-10)
    log_inner = np.log(r_inner + 1e-10)
    log_outer = np.log(r_outer + 1e-10)
    r_bin = np.floor((log_r - log_inner) / (log_outer - log_inner) * n_radial).astype(int)
    r_bin = np.clip(r_bin, 0, n_radial - 1)

    # Angular bins
    a_bin = np.minimum((theta / (2 * np.pi) * n_angular).astype(int), n_angular - 1)

    # Build 2D histogram
    hist = np.zeros((n_radial, n_angular))
    for rb, ab in zip(r_bin, a_bin):
        hist[rb, ab] += 1

    # Normalize
    total = hist.sum()
    if total > 0:
        hist /= total

    return hist.flatten()


def shape_context_batch(centroids, n_radial=5, n_angular=12):
    """Shape context for all points. Returns (N, n_radial*n_angular) array."""
    centroids = _as_points(centroids, "centroids", allow_empty=False)
    N = len(centroids)
    feats = []
    for i in range(N):
        others = np.delete(centroids, i, axis=0)
        feats.append(shape_context(centroids[i], others, n_radial, n_angular))
    return np.array(feats)


# ══════════════════════════════════════════════════════════════════════
# Tangent-aligned Shape Context (partially rotation robust)
# ══════════════════════════════════════════════════════════════════════

def shape_context_tangent_aligned(ref_xy, neighbor_xys, n_radial=5, n_angular=12):
    """
    Nearest-neighbour-axis-aligned shape context.

    This is a diagnostic control, not the canonical contour-tangent shape
    context of Belongie et al.  On an unordered point set the direction of the
    nearest neighbour is used as a surrogate local axis and can be unstable
    under small perturbations or ties.
    """
    ref_xy = _as_point(ref_xy)
    neighbor_xys = _as_points(neighbor_xys, "neighbor_xys")
    if int(n_radial) != n_radial or n_radial < 1:
        raise ValueError("n_radial must be a positive integer")
    if int(n_angular) != n_angular or n_angular < 2:
        raise ValueError("n_angular must be an integer >= 2")
    n_radial, n_angular = int(n_radial), int(n_angular)
    dx = neighbor_xys[:, 0] - ref_xy[0]
    dy = neighbor_xys[:, 1] - ref_xy[1]
    r = np.sqrt(dx**2 + dy**2)

    if len(r) == 0:
        return np.zeros(n_radial * n_angular)

    # Find nearest neighbor direction as reference
    nn_idx = np.argmin(r + (r < 1e-10) * 1e10)
    ref_angle = np.arctan2(dy[nn_idx], dx[nn_idx])

    # Rotate all angles by -ref_angle
    theta = (np.arctan2(dy, dx) - ref_angle) % (2 * np.pi)

    nonzero = r > 1e-10
    r = r[nonzero]
    theta = theta[nonzero]

    if len(r) == 0:
        return np.zeros(n_radial * n_angular)

    r_outer = np.max(r) * 1.01
    r_inner = r_outer / (2 ** n_radial)

    log_r = np.log(r + 1e-10)
    log_inner = np.log(r_inner + 1e-10)
    log_outer = np.log(r_outer + 1e-10)
    r_bin = np.floor((log_r - log_inner) / (log_outer - log_inner) * n_radial).astype(int)
    r_bin = np.clip(r_bin, 0, n_radial - 1)

    a_bin = np.minimum((theta / (2 * np.pi) * n_angular).astype(int), n_angular - 1)

    hist = np.zeros((n_radial, n_angular))
    for rb, ab in zip(r_bin, a_bin):
        hist[rb, ab] += 1

    total = hist.sum()
    if total > 0:
        hist /= total

    return hist.flatten()


# ══════════════════════════════════════════════════════════════════════
# Mellin features (rotation and scale invariance)
# ══════════════════════════════════════════════════════════════════════

def mellin_features(ref_xy, neighbor_xys, m_max=8, n_omega=8, R_max=None):
    """
    Mellin-transform-based features for joint rotation + scale invariance.

    Steps:
    1. Convert to polar (r, theta)
    2. Substitute t = log(r) → Fourier in log-space = Mellin transform
    3. Compute angular-Mellin coefficients c_{m, omega}
    4. |c_{m, omega}| is jointly rotation-and-scale invariant

    Parameters
    ----------
    ref_xy : array (2,)
    neighbor_xys : array (K, 2)
    m_max : int — max angular frequency
    n_omega : int — number of Mellin (log-radial) frequencies

    Returns
    -------
    feat : array of |c_{m,omega}| values
    """
    ref_xy = _as_point(ref_xy)
    neighbor_xys = _as_points(neighbor_xys, "neighbor_xys")
    if int(m_max) != m_max or m_max < 0:
        raise ValueError("m_max must be a non-negative integer")
    if int(n_omega) != n_omega or n_omega < 1:
        raise ValueError("n_omega must be a positive integer")
    m_max, n_omega = int(m_max), int(n_omega)
    if R_max is not None:
        R_max = _validate_radius(R_max)
    dx = neighbor_xys[:, 0] - ref_xy[0]
    dy = neighbor_xys[:, 1] - ref_xy[1]
    r = np.sqrt(dx**2 + dy**2)
    theta = np.arctan2(dy, dx)

    nonzero = r > 1e-10
    r = r[nonzero]
    theta = theta[nonzero]

    if len(r) == 0:
        return np.zeros((2 * m_max + 1) * n_omega)

    if R_max is not None:
        mask = r <= R_max
        r = r[mask]
        theta = theta[mask]
        if len(r) == 0:
            return np.zeros((2 * m_max + 1) * n_omega)

    # Log-radial transform: t = log(r)
    t = np.log(r)
    t_range = t.max() - t.min() if t.max() > t.min() else 1.0

    feat = []
    for m in range(-m_max, m_max + 1):
        for w_idx in range(n_omega):
            omega = 2 * np.pi * w_idx / t_range if t_range > 0 else 0
            # c_{m, omega} = sum_j exp(-i*m*theta_j) * exp(-i*omega*t_j)
            val = np.sum(np.exp(-1j * m * theta) * np.exp(-1j * omega * t))
            feat.append(abs(val))

    return np.array(feat)


# ══════════════════════════════════════════════════════════════════════
# Steerable matching (closed-form optimal rotation)
# ══════════════════════════════════════════════════════════════════════

def steerable_match(coeffs_1, coeffs_2, m_max=8, n_max=5,
                    grid_size=4096, refine=True):
    """
    Estimate the rotation applied to ``coeffs_2`` to align it to ``coeffs_1``.

    The optimal rotation maximises:
      delta_theta* = arg max_phi sum_{m,n} |a1_{m,n}| |a2_{m,n}| cos(m*phi + phase_diff_{m,n})

    For multiple angular orders, the objective is a trigonometric polynomial;
    in general it is *not* the phase of one complex sum.  We therefore evaluate
    a dense periodic grid and optionally refine the best cell with bounded
    scalar optimisation.  The previous one-phase formula was only valid in a
    single-frequency special case.

    Returns
    -------
    delta_theta : float — optimal rotation (radians)
    score : float — matching score at optimal rotation
    """
    m_max, n_max = _validate_orders(m_max, n_max)
    if int(grid_size) != grid_size or grid_size < max(64, 8 * m_max + 1):
        raise ValueError("grid_size is too small for the requested m_max")
    grid_size = int(grid_size)

    # c_m = sum_n a1[m,n] conj(a2[m,n]); use m>0 because negative orders
    # duplicate the real-valued point-measure information.
    c = {}
    for m in range(1, m_max + 1):
        c[m] = sum(
            coeffs_1.get((m, n), 0.0) *
            np.conj(coeffs_2.get((m, n), 0.0))
            for n in range(1, n_max + 1)
        )

    if not c or all(abs(v) == 0 for v in c.values()):
        return 0.0, 0.0

    def correlation(phi):
        return float(np.real(sum(v * np.exp(1j * m * phi)
                                 for m, v in c.items())))

    grid = np.linspace(-np.pi, np.pi, grid_size, endpoint=False)
    scores = np.array([correlation(phi) for phi in grid])
    k = int(np.argmax(scores))
    phi = float(grid[k])
    score = float(scores[k])

    if refine:
        step = 2 * np.pi / grid_size
        opt = minimize_scalar(lambda x: -correlation(x),
                              bounds=(phi - step, phi + step),
                              method='bounded',
                              options={'xatol': 1e-12})
        if opt.success:
            phi = float(opt.x)
            score = float(-opt.fun)

    phi = (phi + np.pi) % (2 * np.pi) - np.pi
    return phi, score


# ══════════════════════════════════════════════════════════════════════
# Convenience: extract features at desired level
# ══════════════════════════════════════════════════════════════════════

def extract_features(centroids, level='ps', R_max=None, m_max=8, n_max=5,
                     M=36, bs_m_max=4, bs_n_max=3, *, unique_m=False,
                     normalize=False):
    """
    Extract invariant features for all points in a point cloud.

    Parameters
    ----------
    centroids : array (N, 2)
    level : str — 'angular', 'ps', 'bs', 'mellin', 'sc', 'sc_tangent'
    R_max : float — neighborhood radius (auto-computed if None)
    m_max, n_max : int — FB resolution
    M : int — angular bins (for 'angular' level)
    bs_m_max, bs_n_max : int — bispectrum resolution

    Returns
    -------
    features : array (N, D) where D depends on level
    """
    centroids = _as_points(centroids, "centroids", allow_empty=False)
    N = len(centroids)

    if R_max is None:
        # Auto: use median pairwise distance * 2
        if N > 1:
            from scipy.spatial.distance import pdist
            R_max = 2.0 * np.median(pdist(centroids))
        else:
            R_max = 1.0

    if level == 'angular':
        return angular_features_batch(centroids, M)

    elif level == 'sc':
        return shape_context_batch(centroids)

    elif level == 'sc_tangent':
        feats = []
        for i in range(N):
            others = np.delete(centroids, i, axis=0)
            feats.append(shape_context_tangent_aligned(centroids[i], others))
        return np.array(feats)

    elif level in ('ps', 'bs'):
        all_coeffs = compute_fb_coefficients_batch(centroids, R_max, m_max, n_max)
        if level == 'ps':
            return power_spectrum_batch(all_coeffs, m_max, n_max,
                                        unique_m=unique_m,
                                        normalize=normalize)
        else:
            return bispectrum_batch(all_coeffs, bs_m_max, bs_n_max)

    elif level == 'mellin':
        feats = []
        for i in range(N):
            others = np.delete(centroids, i, axis=0)
            feats.append(mellin_features(centroids[i], others, m_max, R_max=R_max))
        return np.array(feats)

    else:
        raise ValueError(f"Unknown feature level: {level}")


# ══════════════════════════════════════════════════════════════════════
# Feature distance
# ══════════════════════════════════════════════════════════════════════

def feature_distance_matrix(feats1, feats2, metric='euclidean', eps=1e-12):
    """
    Compute pairwise Euclidean distance matrix between two feature sets.

    Parameters
    ----------
    feats1 : array (N1, D)
    feats2 : array (N2, D)

    Returns
    -------
    dist_matrix : array (N1, N2)
    """
    feats1 = np.asarray(feats1, dtype=np.float64)
    feats2 = np.asarray(feats2, dtype=np.float64)
    if feats1.ndim != 2 or feats2.ndim != 2 or feats1.shape[1] != feats2.shape[1]:
        raise ValueError("feature arrays must be 2-D with the same dimension")
    if not np.all(np.isfinite(feats1)) or not np.all(np.isfinite(feats2)):
        raise ValueError("feature arrays contain NaN or Inf")
    diff = feats1[:, np.newaxis, :] - feats2[np.newaxis, :, :]
    if metric == 'euclidean':
        return np.sqrt(np.sum(diff**2, axis=2))
    if metric in {'chi2', 'chi-square', 'chisquare'}:
        denom = feats1[:, np.newaxis, :] + feats2[np.newaxis, :, :] + eps
        return 0.5 * np.sum(diff**2 / denom, axis=2)
    raise ValueError(f"Unknown feature-distance metric: {metric}")
