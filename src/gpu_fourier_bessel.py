"""GPU-ready multi-scale Fourier--Bessel encoding for 2-D point sets.

This module is a multi-scale Fourier--Bessel encoder for 2-D point sets.  It
uses the discrete point-measure definition with:

* strict input validation and float conversion before subtraction;
* non-redundant angular orders ``m = 0, ..., m_max``;
* multi-scale neighbourhoods;
* a continuous radial taper that removes the hard support-boundary jump;
* chunked ``O(N^2)`` computation on CPU or CUDA;
* a precomputed Bessel lookup table, evaluated by linear interpolation on the
  selected device; and
* a SciPy reference implementation used by parity tests.

For a neighbourhood around point ``i`` the coefficient is

    a_i(m,n;R) = sum_j w(r_ij/R)
                  J_m(alpha_{m,n} r_ij/R) exp(-i m theta_ij).

Under a rotation by ``phi``, ``a_i`` transforms as
``a_i -> exp(-i m phi) a_i``.  Its magnitude is invariant, while the complex
coefficient is steerable and is used by :mod:`steerable_assignment`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
from scipy.special import jn_zeros, jv, jvp

try:  # Torch is optional for CPU-only users and documentation builds.
    import torch
except Exception:  # pragma: no cover - exercised in deliberately minimal envs
    torch = None


@dataclass(frozen=True)
class FBEncoderConfig:
    """Configuration for the multi-scale encoder.

    ``radius_multiplier`` multiplies the median k-nearest-neighbour distance.
    Each value in ``scales`` then multiplies that base radius.
    """

    m_max: int = 8
    n_max: int = 5
    scales: Tuple[float, ...] = (1.0, 1.5, 2.0)
    radius_knn: int = 8
    radius_multiplier: float = 2.0
    taper: str = "cosine"  # cosine | linear | hard
    normalization: str = "l2_per_scale"  # none | neighbor_count | l2_per_scale
    lut_size: int = 4097
    chunk_size: int = 256
    dtype: str = "float32"  # float32 | float64
    eps: float = 1e-8
    radial_interpolation: str = "linear"  # linear | cubic_hermite
    small_norm_policy: str = "clamp"  # clamp | reference
    compute_dtype: str = "native"  # native | float64; dtype remains output precision

    def validate(self) -> None:
        if self.m_max < 0 or self.n_max < 1:
            raise ValueError("m_max must be >= 0 and n_max must be >= 1")
        if not self.scales or any((not np.isfinite(s) or s <= 0) for s in self.scales):
            raise ValueError("scales must be a non-empty tuple of positive finite values")
        if self.radius_knn < 1 or self.radius_multiplier <= 0:
            raise ValueError("radius_knn and radius_multiplier must be positive")
        if self.taper not in {"cosine", "linear", "hard"}:
            raise ValueError(f"unknown taper: {self.taper}")
        if self.normalization not in {"none", "neighbor_count", "l2_per_scale"}:
            raise ValueError(f"unknown normalization: {self.normalization}")
        if self.lut_size < 257:
            raise ValueError("lut_size must be >= 257")
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError("dtype must be float32 or float64")
        if self.radial_interpolation not in {"linear", "cubic_hermite"}:
            raise ValueError("radial_interpolation must be linear or cubic_hermite")
        if self.small_norm_policy not in {"clamp", "reference"}:
            raise ValueError("small_norm_policy must be clamp or reference")
        if self.compute_dtype not in {"native", "float64"}:
            raise ValueError("compute_dtype must be native or float64")


@dataclass
class FBEncoding:
    """Encoded point set and the metadata needed for steering."""

    coefficients: "torch.Tensor"  # (N,H), complex
    power: "torch.Tensor"  # (N,H), real
    orders: "torch.Tensor"  # (H,), integer m for each channel
    scale_ids: "torch.Tensor"  # (H,), integer scale index for each channel
    radii: "torch.Tensor"  # (S,), actual support radius at each scale
    neighbor_counts: "torch.Tensor"  # (N,S)
    config: FBEncoderConfig

    def numpy(self) -> dict:
        """Return a JSON/NumPy-friendly copy on CPU."""
        return {
            "coefficients": self.coefficients.detach().cpu().numpy(),
            "power": self.power.detach().cpu().numpy(),
            "orders": self.orders.detach().cpu().numpy(),
            "scale_ids": self.scale_ids.detach().cpu().numpy(),
            "radii": self.radii.detach().cpu().numpy(),
            "neighbor_counts": self.neighbor_counts.detach().cpu().numpy(),
            "config": asdict(self.config),
        }


def _require_torch() -> None:
    if torch is None:
        raise ImportError("PyTorch is required for gpu_fourier_bessel; install the core/GPU env")


def _torch_dtype(name: str):
    _require_torch()
    return torch.float32 if name == "float32" else torch.float64


def _as_torch_points(points, *, device=None, dtype="float32"):
    _require_torch()
    pts = torch.as_tensor(points, dtype=_torch_dtype(dtype), device=device)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"points must have shape (N,2); got {tuple(pts.shape)}")
    if pts.shape[0] == 0:
        raise ValueError("points must not be empty")
    if not bool(torch.isfinite(pts).all()):
        raise ValueError("points contain NaN or Inf")
    return pts


@lru_cache(maxsize=32)
def _lut_numpy(m_max: int, n_max: int, lut_size: int) -> np.ndarray:
    u = np.linspace(0.0, 1.0, lut_size, dtype=np.float64)
    out = np.empty((m_max + 1, n_max, lut_size), dtype=np.float64)
    for m in range(m_max + 1):
        zeros = jn_zeros(m, n_max)
        for n, alpha in enumerate(zeros):
            out[m, n] = jv(m, alpha * u)
    return out


@lru_cache(maxsize=32)
def _lut_derivative_numpy(m_max: int, n_max: int, lut_size: int) -> np.ndarray:
    """Derivative with respect to normalized radius u for Hermite interpolation."""
    u = np.linspace(0.0, 1.0, lut_size, dtype=np.float64)
    out = np.empty((m_max + 1, n_max, lut_size), dtype=np.float64)
    for m in range(m_max + 1):
        for n, alpha in enumerate(jn_zeros(m, n_max)):
            out[m, n] = alpha * jvp(m, alpha * u)
    return out


def _taper_torch(u, kind: str):
    inside = (u > 0) & (u <= 1)
    if kind == "hard":
        return inside.to(u.dtype)
    if kind == "linear":
        return torch.where(inside, 1.0 - u, torch.zeros_like(u))
    return torch.where(
        inside,
        0.5 * (1.0 + torch.cos(torch.pi * u)),
        torch.zeros_like(u),
    )


def _taper_numpy(u: np.ndarray, kind: str) -> np.ndarray:
    inside = (u > 0) & (u <= 1)
    if kind == "hard":
        return inside.astype(np.float64)
    if kind == "linear":
        return np.where(inside, 1.0 - u, 0.0)
    return np.where(inside, 0.5 * (1.0 + np.cos(np.pi * u)), 0.0)


def estimate_base_radius(points, *, k: int = 8, multiplier: float = 2.0) -> float:
    """Median k-NN distance times ``multiplier``.

    The estimate is invariant to translation and rotation.  It is computed once
    per cloud, not separately per point, so source/target support choices are
    shared across the two clouds.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0:
        raise ValueError("points must be a non-empty (N,2) array")
    if not np.all(np.isfinite(pts)):
        raise ValueError("points contain NaN or Inf")
    if len(pts) == 1:
        return 1.0
    from scipy.spatial.distance import cdist

    d = cdist(pts, pts)
    np.fill_diagonal(d, np.inf)
    kk = min(max(int(k), 1), len(pts) - 1)
    kth = np.partition(d, kk - 1, axis=1)[:, kk - 1]
    radius = float(np.median(kth) * multiplier)
    if not np.isfinite(radius) or radius <= 0:
        positive = d[np.isfinite(d) & (d > 0)]
        radius = float(np.median(positive)) if positive.size else 1.0
    return radius


def shared_base_radius(source, target, *, k: int = 8, multiplier: float = 2.0) -> float:
    """Symmetric source/target radius estimate used for point correspondence."""
    rs = estimate_base_radius(source, k=k, multiplier=multiplier)
    rt = estimate_base_radius(target, k=k, multiplier=multiplier)
    return float(np.sqrt(rs * rt))


class TorchFourierBesselEncoder:
    """Chunked Fourier--Bessel encoder for CPU or CUDA tensors."""

    def __init__(self, config: Optional[FBEncoderConfig] = None, *, device=None):
        _require_torch()
        self.config = config or FBEncoderConfig()
        self.config.validate()
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._compute_dtype = self.config.dtype if self.config.compute_dtype == "native" else self.config.compute_dtype
        real_dtype = _torch_dtype(self._compute_dtype)
        self._lut = torch.as_tensor(
            _lut_numpy(self.config.m_max, self.config.n_max, self.config.lut_size),
            dtype=real_dtype,
            device=self.device,
        )
        self._lut_derivative = None
        if self.config.radial_interpolation == "cubic_hermite":
            self._lut_derivative = torch.as_tensor(
                _lut_derivative_numpy(self.config.m_max, self.config.n_max, self.config.lut_size),
                dtype=real_dtype, device=self.device,
            )

    def _lookup(self, m: int, n: int, u):
        q = torch.clamp(u, 0.0, 1.0) * (self.config.lut_size - 1)
        lo = torch.floor(q).to(torch.long)
        hi = torch.clamp(lo + 1, max=self.config.lut_size - 1)
        frac = q - lo.to(q.dtype)
        table = self._lut[m, n]
        if self.config.radial_interpolation == "cubic_hermite":
            derivative = self._lut_derivative[m, n]
            step = 1.0 / (self.config.lut_size - 1)
            one_minus = 1.0 - frac
            # Factored basis avoids cancellation close to a support boundary.
            h00 = (1.0 + 2.0 * frac) * one_minus.square()
            h10 = frac * one_minus.square()
            h01 = frac.square() * (3.0 - 2.0 * frac)
            h11 = -frac.square() * one_minus
            return (h00 * table[lo] + h10 * step * derivative[lo]
                    + h01 * table[hi] + h11 * step * derivative[hi])
        return table[lo] * (1.0 - frac) + table[hi] * frac

    def encode(self, points, *, base_radius: Optional[float] = None) -> FBEncoding:
        cfg = self.config
        pts = _as_torch_points(points, device=self.device, dtype=self._compute_dtype)
        n_points = int(pts.shape[0])
        if base_radius is None:
            base_radius = estimate_base_radius(
                pts.detach().cpu().numpy(),
                k=cfg.radius_knn,
                multiplier=cfg.radius_multiplier,
            )
        base_radius = float(base_radius)
        if not np.isfinite(base_radius) or base_radius <= 0:
            raise ValueError("base_radius must be finite and positive")

        radii = torch.as_tensor(
            [base_radius * s for s in cfg.scales], dtype=pts.dtype, device=pts.device
        )
        block_width = (cfg.m_max + 1) * cfg.n_max
        coeff_blocks = []
        count_blocks = []

        for radius in radii:
            chunks = []
            counts = []
            radius_value = radius
            for start in range(0, n_points, cfg.chunk_size):
                stop = min(start + cfg.chunk_size, n_points)
                ref = pts[start:stop]
                rel = pts[None, :, :] - ref[:, None, :]
                r = torch.linalg.vector_norm(rel, dim=-1)
                theta = torch.atan2(rel[..., 1], rel[..., 0])
                u = r / radius_value
                weight = _taper_torch(u, cfg.taper)
                counts.append((weight > 0).sum(dim=1))

                per_m = []
                for m in range(cfg.m_max + 1):
                    phase = torch.polar(torch.ones_like(theta), -float(m) * theta)
                    per_n = []
                    for n in range(cfg.n_max):
                        radial = self._lookup(m, n, u)
                        per_n.append(torch.sum(weight * radial * phase, dim=1))
                    per_m.append(torch.stack(per_n, dim=1))
                chunks.append(torch.cat(per_m, dim=1))
            block = torch.cat(chunks, dim=0)
            count = torch.cat(counts, dim=0)

            if cfg.normalization == "neighbor_count":
                block = block / torch.clamp(count.to(block.real.dtype), min=1.0)[:, None]
            elif cfg.normalization == "l2_per_scale":
                denom = torch.sqrt(torch.sum(torch.abs(block) ** 2, dim=1, keepdim=True))
                if cfg.small_norm_policy == "reference":
                    # The analytic reference leaves nonzero tiny rows
                    # unchanged; it does not amplify them by 1/eps.
                    block = torch.where(denom > cfg.eps, block / torch.clamp(denom, min=cfg.eps), block)
                else:
                    block = block / torch.clamp(denom, min=cfg.eps)
            coeff_blocks.append(block)
            count_blocks.append(count)

        coeff = torch.cat(coeff_blocks, dim=1)
        if cfg.compute_dtype != "native":
            coeff = coeff.to(torch.complex64 if cfg.dtype == "float32" else torch.complex128)
        neighbor_counts = torch.stack(count_blocks, dim=1)
        base_orders = torch.repeat_interleave(
            torch.arange(cfg.m_max + 1, device=pts.device, dtype=torch.long), cfg.n_max
        )
        orders = base_orders.repeat(len(cfg.scales))
        scale_ids = torch.repeat_interleave(
            torch.arange(len(cfg.scales), device=pts.device, dtype=torch.long), block_width
        )
        return FBEncoding(
            coefficients=coeff,
            power=torch.abs(coeff),
            orders=orders,
            scale_ids=scale_ids,
            radii=radii,
            neighbor_counts=neighbor_counts,
            config=cfg,
        )


def encode_numpy_reference(
    points,
    config: Optional[FBEncoderConfig] = None,
    *,
    base_radius: Optional[float] = None,
) -> dict:
    """SciPy reference implementation matching the production channel order."""
    cfg = config or FBEncoderConfig(dtype="float64")
    cfg.validate()
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0:
        raise ValueError("points must be a non-empty (N,2) array")
    if not np.all(np.isfinite(pts)):
        raise ValueError("points contain NaN or Inf")
    if base_radius is None:
        base_radius = estimate_base_radius(
            pts, k=cfg.radius_knn, multiplier=cfg.radius_multiplier
        )

    coeff_scales = []
    count_scales = []
    for scale in cfg.scales:
        radius = float(base_radius * scale)
        block = np.empty((len(pts), (cfg.m_max + 1) * cfg.n_max), dtype=np.complex128)
        counts = np.zeros(len(pts), dtype=np.int64)
        for i, ref in enumerate(pts):
            rel = pts - ref
            r = np.linalg.norm(rel, axis=1)
            theta = np.arctan2(rel[:, 1], rel[:, 0])
            u = r / radius
            weight = _taper_numpy(u, cfg.taper)
            counts[i] = int(np.count_nonzero(weight > 0))
            cols = []
            for m in range(cfg.m_max + 1):
                phase = np.exp(-1j * m * theta)
                zeros = jn_zeros(m, cfg.n_max)
                for alpha in zeros:
                    cols.append(np.sum(weight * jv(m, alpha * u) * phase))
            row = np.asarray(cols, dtype=np.complex128)
            if cfg.normalization == "neighbor_count":
                row /= max(counts[i], 1)
            elif cfg.normalization == "l2_per_scale":
                norm = np.linalg.norm(row)
                if norm > cfg.eps:
                    row /= norm
            block[i] = row
        coeff_scales.append(block)
        count_scales.append(counts)
    coeff = np.concatenate(coeff_scales, axis=1)
    orders = np.tile(np.repeat(np.arange(cfg.m_max + 1), cfg.n_max), len(cfg.scales))
    scale_ids = np.repeat(
        np.arange(len(cfg.scales)), (cfg.m_max + 1) * cfg.n_max
    )
    return {
        "coefficients": coeff,
        "power": np.abs(coeff),
        "orders": orders,
        "scale_ids": scale_ids,
        "radii": np.asarray(cfg.scales) * float(base_radius),
        "neighbor_counts": np.stack(count_scales, axis=1),
        "config": asdict(cfg),
    }


def steer_coefficients(coefficients, orders, theta: float):
    """Apply the coefficient action induced by rotating a cloud by ``theta``."""
    if torch is not None and isinstance(coefficients, torch.Tensor):
        order_t = torch.as_tensor(orders, device=coefficients.device, dtype=coefficients.real.dtype)
        phase = torch.polar(torch.ones_like(order_t), -order_t * float(theta))
        return coefficients * phase
    coeff = np.asarray(coefficients)
    order_np = np.asarray(orders, dtype=np.float64)
    return coeff * np.exp(-1j * order_np * float(theta))


__all__ = [
    "FBEncoderConfig",
    "FBEncoding",
    "TorchFourierBesselEncoder",
    "encode_numpy_reference",
    "estimate_base_radius",
    "shared_base_radius",
    "steer_coefficients",
]
