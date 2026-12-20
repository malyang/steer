"""Joint rotation and correspondence for Fourier--Bessel point descriptors.

An earlier pipeline used invariant magnitudes for the unary term and mixed
those with unsteered absolute coordinates.  The descriptor was invariant, but
the full matcher was not.  This module repairs that mismatch directly:

1. use complex Fourier--Bessel coefficients, whose phase is steerable;
2. rotate the centred target coordinates by the same candidate angle;
3. solve a one-to-one or partial assignment at that angle; and
4. minimise over the angle.

The returned ``theta`` is the rotation applied to the TARGET to align it to the
SOURCE.  Thus, when ``target = R(phi) source``, the expected answer is
``theta = -phi`` modulo 2*pi.

Two search modes are provided. ``hungarian`` evaluates every grid angle exactly
and is the exact reference for modest point sets. ``sinkhorn`` performs a
batched GPU soft-assignment scan, then verifies the best candidates with exact
Hungarian assignment.  The final reported correspondence is always discrete.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .partial_assignment import RejectionPolicy
from .partial_assignment import assign as shared_assign

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


Match = Tuple[int, int]


@dataclass(frozen=True)
class SteerableAssignmentConfig:
    alpha_feature: float = 0.7
    normalization: str = "p95"  # max | p95 | median | none
    angle_step_deg: float = 5.0
    refinement_levels: int = 2
    refinement_factor: float = 5.0
    angle_search: str = "hungarian"  # hungarian | sinkhorn
    sinkhorn_epsilon: float = 0.05
    sinkhorn_iterations: int = 60
    sinkhorn_topk_angles: int = 4
    allow_unmatched: bool = False
    unmatched_source_cost: float = 1.0
    unmatched_target_cost: float = 1.0
    candidate_topk: int = 0  # 0 disables invariant-power pruning
    channel_weighting: str = "uniform"  # uniform | inverse_order
    objective_tie_atol: float = 1e-9
    # Assignment tie tolerance; distinct from objective_tie_atol above (angle
    # ties). 0.0 preserves the original behaviour bit for bit. Must equal
    # graph_config.assignment_tie_atol (see
    # methods.assert_steerfb_policy_coherent).
    assignment_tie_atol: float = 0.0
    return_curve: bool = True
    eps: float = 1e-8
    distance_mode: str = "gram"  # gram | direct (cancellation-safe)

    def validate(self) -> None:
        if not 0.0 <= self.alpha_feature <= 1.0:
            raise ValueError("alpha_feature must lie in [0,1]")
        if self.normalization not in {"max", "p95", "median", "none"}:
            raise ValueError(f"unknown normalization {self.normalization}")
        if self.angle_step_deg <= 0 or self.angle_step_deg > 180:
            raise ValueError("angle_step_deg must lie in (0,180]")
        if self.refinement_levels < 0 or self.refinement_factor <= 1:
            raise ValueError("invalid refinement settings")
        if self.angle_search not in {"hungarian", "sinkhorn"}:
            raise ValueError("angle_search must be hungarian or sinkhorn")
        if self.sinkhorn_epsilon <= 0 or self.sinkhorn_iterations < 1:
            raise ValueError("invalid Sinkhorn settings")
        if self.sinkhorn_topk_angles < 1:
            raise ValueError("sinkhorn_topk_angles must be positive")
        if self.unmatched_source_cost < 0 or self.unmatched_target_cost < 0:
            raise ValueError("unmatched costs must be non-negative")
        if self.candidate_topk < 0:
            raise ValueError("candidate_topk must be >=0")
        if self.channel_weighting not in {"uniform", "inverse_order"}:
            raise ValueError("unknown channel_weighting")
        if self.distance_mode not in {"gram", "direct"}:
            raise ValueError("distance_mode must be gram or direct")
        if not self.assignment_tie_atol >= 0.0:
            raise ValueError("assignment_tie_atol must be non-negative")


@dataclass
class SteerableAssignmentResult:
    theta_rad: float
    theta_deg: float
    matches: List[Match]
    unmatched_source: List[int]
    unmatched_target: List[int]
    objective: float
    unique_angle: bool
    tied_angles_deg: List[float]
    angle_margin: Optional[float]
    n_angles_exact: int
    n_angles_soft: int
    diagnostics: Dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        return {
            "schema_version": "steerable-assignment/1.0",
            "theta_rad": float(self.theta_rad),
            "theta_deg": float(self.theta_deg),
            "matches": [[int(i), int(j)] for i, j in self.matches],
            "unmatched_source": [int(i) for i in self.unmatched_source],
            "unmatched_target": [int(j) for j in self.unmatched_target],
            "objective": float(self.objective),
            "unique_angle": bool(self.unique_angle),
            "tied_angles_deg": [float(x) for x in self.tied_angles_deg],
            "angle_margin": None if self.angle_margin is None else float(self.angle_margin),
            "n_angles_exact": int(self.n_angles_exact),
            "n_angles_soft": int(self.n_angles_soft),
            "diagnostics": self.diagnostics,
        }


def _require_torch() -> None:
    if torch is None:
        raise ImportError("PyTorch is required for steerable_assignment")


def _validate_inputs(source_xy, target_xy, source_coeff, target_coeff, orders):
    _require_torch()
    if not isinstance(source_coeff, torch.Tensor):
        source_coeff = torch.as_tensor(source_coeff)
    device = source_coeff.device
    target_coeff = torch.as_tensor(target_coeff, device=device)
    if not torch.is_complex(source_coeff) or not torch.is_complex(target_coeff):
        raise ValueError("source_coeff and target_coeff must be complex tensors")
    if source_coeff.ndim != 2 or target_coeff.ndim != 2:
        raise ValueError("coefficient arrays must have shape (N,H)")
    if source_coeff.shape[1] != target_coeff.shape[1]:
        raise ValueError("source and target coefficient widths differ")
    source_xy = torch.as_tensor(source_xy, dtype=source_coeff.real.dtype, device=device)
    target_xy = torch.as_tensor(target_xy, dtype=source_coeff.real.dtype, device=device)
    if source_xy.ndim != 2 or source_xy.shape[1] != 2 or len(source_xy) != len(source_coeff):
        raise ValueError("source_xy must have shape (N_source,2)")
    if target_xy.ndim != 2 or target_xy.shape[1] != 2 or len(target_xy) != len(target_coeff):
        raise ValueError("target_xy must have shape (N_target,2)")
    if len(source_xy) == 0 or len(target_xy) == 0:
        raise ValueError("source and target must be non-empty")
    orders = torch.as_tensor(orders, dtype=source_xy.dtype, device=device).reshape(-1)
    if len(orders) != source_coeff.shape[1]:
        raise ValueError("orders length must equal coefficient width")
    for name, arr in (("source_xy", source_xy), ("target_xy", target_xy)):
        if not bool(torch.isfinite(arr).all()):
            raise ValueError(f"{name} contains NaN or Inf")
    if not bool(torch.isfinite(source_coeff.real).all() and torch.isfinite(source_coeff.imag).all()):
        raise ValueError("source coefficients contain NaN or Inf")
    if not bool(torch.isfinite(target_coeff.real).all() and torch.isfinite(target_coeff.imag).all()):
        raise ValueError("target coefficients contain NaN or Inf")
    return source_xy, target_xy, source_coeff, target_coeff, orders


def _channel_weights(orders, mode: str):
    if mode == "uniform":
        return torch.ones_like(orders)
    return 1.0 / (1.0 + torch.abs(orders))


def _feature_cost(source_coeff, target_coeff, orders, theta: float, weights, distance_mode="gram"):
    phase = torch.polar(torch.ones_like(orders), -orders * float(theta))
    target_steered = target_coeff * phase[None, :]
    sqrt_w = torch.sqrt(weights)[None, :]
    a = source_coeff * sqrt_w
    b = target_steered * sqrt_w
    if distance_mode == "direct":
        # The Gram identity loses significant digits for almost equal vectors.
        # Direct differences also keep exact self distances at the stated floor.
        real_a = torch.cat([a.real, a.imag], dim=1)
        real_b = torch.cat([b.real, b.imag], dim=1)
        distance = torch.cdist(real_a, real_b, compute_mode="donot_use_mm_for_euclid_dist")
        return torch.sqrt(distance.square() + 1e-12)
    na = torch.sum(torch.abs(a) ** 2, dim=1)[:, None]
    nb = torch.sum(torch.abs(b) ** 2, dim=1)[None, :]
    cross = a @ torch.conj(b).T
    sq = torch.clamp(na + nb - 2.0 * torch.real(cross), min=0.0)
    return torch.sqrt(sq + 1e-12)


def _coordinate_cost(source_centered, target_centered, theta: float, distance_mode="gram"):
    c = torch.cos(torch.as_tensor(theta, dtype=source_centered.dtype, device=source_centered.device))
    s = torch.sin(torch.as_tensor(theta, dtype=source_centered.dtype, device=source_centered.device))
    rot = torch.stack([torch.stack([c, -s]), torch.stack([s, c])])
    target_rot = target_centered @ rot.T
    if distance_mode == "direct":
        return torch.cdist(source_centered, target_rot, compute_mode="donot_use_mm_for_euclid_dist")
    return torch.cdist(source_centered, target_rot)


def _scale_cost(cost, mode: str, eps: float):
    if mode == "none":
        return cost
    if mode == "p95":
        from .exact_percentile import normalize_positive_p95
        return normalize_positive_p95(cost, eps)
    positive = cost[cost > eps]
    if positive.numel() == 0:
        return torch.zeros_like(cost)
    if mode == "max":
        scale = torch.max(positive)
    elif mode == "median":
        scale = torch.median(positive)
    else:
        scale = torch.quantile(positive, 0.95)
    return cost / torch.clamp(scale, min=eps)


def _mixed_cost(source_centered, target_centered, source_coeff, target_coeff,
                orders, theta: float, weights, cfg: SteerableAssignmentConfig):
    feat = _scale_cost(
        _feature_cost(source_coeff, target_coeff, orders, theta, weights, cfg.distance_mode),
        cfg.normalization,
        cfg.eps,
    )
    coord = _scale_cost(
        _coordinate_cost(source_centered, target_centered, theta, cfg.distance_mode),
        cfg.normalization,
        cfg.eps,
    )
    return cfg.alpha_feature * feat + (1.0 - cfg.alpha_feature) * coord


def _invariant_candidate_mask(source_coeff, target_coeff, topk: int, distance_mode="gram"):
    if topk <= 0 or topk >= target_coeff.shape[0]:
        return None
    ps = torch.abs(source_coeff)
    pt = torch.abs(target_coeff)
    dist = (torch.cdist(ps, pt, compute_mode="donot_use_mm_for_euclid_dist")
            if distance_mode == "direct" else torch.cdist(ps, pt))
    idx = torch.topk(dist, k=topk, dim=1, largest=False).indices
    mask = torch.zeros_like(dist, dtype=torch.bool)
    mask.scatter_(1, idx, True)
    # Also retain the reverse top-k union so a target is not excluded solely by
    # source-side pruning.
    reverse = torch.topk(dist, k=min(topk, dist.shape[0]), dim=0, largest=False).indices
    cols = torch.arange(dist.shape[1], device=dist.device)[None, :].expand_as(reverse)
    mask[reverse, cols] = True
    return mask


def _augmented_partial(cost: np.ndarray, source_penalty: float,
                       target_penalty: float) -> np.ndarray:
    ns, nt = cost.shape
    finite = cost[np.isfinite(cost)]
    base = float(np.max(finite)) if finite.size else 1.0
    big = max(base, source_penalty, target_penalty, 1.0) * (ns + nt + 10.0)
    aug = np.full((ns + nt, nt + ns), big, dtype=np.float64)
    aug[:ns, :nt] = cost
    aug[:ns, nt:] = big
    aug[ns:, :nt] = big
    aug[ns:, nt:] = 0.0
    for i in range(ns):
        aug[i, nt + i] = source_penalty
    for j in range(nt):
        aug[ns + j, j] = target_penalty
    return aug


def partial_hungarian(cost: np.ndarray, *, allow_unmatched: bool,
                      unmatched_source_cost: float,
                      unmatched_target_cost: float, tie_tolerance: float = 0.0):
    """Solve one-to-one or birth/death-augmented assignment.

    Delegates to ``partial_assignment.assign``: all ``+H`` / ``+ICM`` / ``+GC``
    projections must use the same decoder and tie policy. This signature is kept
    for backward compatibility only; new code should use ``RejectionPolicy``
    directly, because only tau = c_src + c_tgt is identifiable.
    """
    policy = (RejectionPolicy(source_cost=float(unmatched_source_cost),
                              target_cost=float(unmatched_target_cost))
              if allow_unmatched else RejectionPolicy())
    r = shared_assign(cost, policy, tie_tolerance=tie_tolerance)
    return r.matches, r.unmatched_source, r.unmatched_target, r.objective


def _apply_mask(cost, mask, cfg):
    if mask is None:
        return cost
    maxv = torch.max(cost) if cost.numel() else torch.as_tensor(1.0, device=cost.device)
    forbidden = torch.clamp(maxv, min=1.0) * (cost.shape[0] + cost.shape[1] + 10.0)
    return torch.where(mask, cost, forbidden)


def _log_sinkhorn(cost, epsilon: float, n_iter: int):
    """Balanced Sinkhorn on a square matrix; used only to rank grid angles."""
    logp = -cost / epsilon
    for _ in range(n_iter):
        logp = logp - torch.logsumexp(logp, dim=1, keepdim=True)
        logp = logp - torch.logsumexp(logp, dim=0, keepdim=True)
    return torch.exp(logp)


def _augment_torch(cost, cfg):
    if not cfg.allow_unmatched:
        n = max(cost.shape)
        if cost.shape[0] == cost.shape[1]:
            return cost
        fill = torch.max(cost).detach() + 1.0
        out = torch.full((n, n), fill, dtype=cost.dtype, device=cost.device)
        out[: cost.shape[0], : cost.shape[1]] = cost
        return out
    ns, nt = cost.shape
    maxv = torch.clamp(torch.max(cost).detach(), min=1.0)
    big = maxv * (ns + nt + 10.0)
    aug = torch.full((ns + nt, nt + ns), big, dtype=cost.dtype, device=cost.device)
    aug[:ns, :nt] = cost
    aug[ns:, nt:] = 0.0
    for i in range(ns):
        aug[i, nt + i] = cfg.unmatched_source_cost
    for j in range(nt):
        aug[ns + j, j] = cfg.unmatched_target_cost
    return aug


def _wrap_angle(theta: float) -> float:
    return float((theta + np.pi) % (2.0 * np.pi) - np.pi)


def _initial_angles(step_deg: float) -> np.ndarray:
    step = np.deg2rad(step_deg)
    count = max(1, int(np.ceil(2.0 * np.pi / step)))
    return np.linspace(-np.pi, np.pi, count, endpoint=False, dtype=np.float64)


def steerable_cost_matrix(
    source_xy,
    target_xy,
    source_coeff,
    target_coeff,
    orders,
    theta_rad: float,
    config: Optional[SteerableAssignmentConfig] = None,
) -> np.ndarray:
    """Return the validated mixed unary cost at a fixed target-to-source angle.

    This public helper is used by the lineage solver.  It shares exactly the
    same centering, steering, channel weights, term normalisation, and candidate
    pruning as :func:`match_steerable`; therefore lineage and one-to-one
    callers do not accidentally optimise different objectives.
    """
    cfg = config or SteerableAssignmentConfig()
    cfg.validate()
    sx, tx, sc, tc, orders = _validate_inputs(
        source_xy, target_xy, source_coeff, target_coeff, orders
    )
    source_centered = sx - torch.mean(sx, dim=0, keepdim=True)
    target_centered = tx - torch.mean(tx, dim=0, keepdim=True)
    weights = _channel_weights(orders, cfg.channel_weighting)
    mask = _invariant_candidate_mask(sc, tc, cfg.candidate_topk, cfg.distance_mode)
    with torch.no_grad():
        cost = _apply_mask(
            _mixed_cost(source_centered, target_centered, sc, tc, orders,
                        float(theta_rad), weights, cfg),
            mask, cfg,
        )
    return cost.detach().cpu().numpy().astype(np.float64, copy=False)


def match_steerable(
    source_xy,
    target_xy,
    source_coeff,
    target_coeff,
    orders,
    config: Optional[SteerableAssignmentConfig] = None,
) -> SteerableAssignmentResult:
    """Jointly estimate target-to-source rotation and discrete correspondence."""
    cfg = config or SteerableAssignmentConfig()
    cfg.validate()
    sx, tx, sc, tc, orders = _validate_inputs(
        source_xy, target_xy, source_coeff, target_coeff, orders
    )
    source_centered = sx - torch.mean(sx, dim=0, keepdim=True)
    target_centered = tx - torch.mean(tx, dim=0, keepdim=True)
    weights = _channel_weights(orders, cfg.channel_weighting)
    candidate_mask = _invariant_candidate_mask(sc, tc, cfg.candidate_topk, cfg.distance_mode)

    soft_scores: Dict[float, float] = {}
    screened_angles: list = []
    exact: Dict[float, tuple] = {}
    initial = _initial_angles(cfg.angle_step_deg)

    if cfg.angle_search == "sinkhorn":
        with torch.no_grad():
            for theta in initial:
                c = _apply_mask(
                    _mixed_cost(source_centered, target_centered, sc, tc,
                                orders, float(theta), weights, cfg),
                    candidate_mask,
                    cfg,
                )
                aug = _augment_torch(c, cfg)
                plan = _log_sinkhorn(aug, cfg.sinkhorn_epsilon, cfg.sinkhorn_iterations)
                soft_scores[float(theta)] = float(torch.sum(plan * aug).detach().cpu())
        ranked = sorted(soft_scores, key=soft_scores.get)[: cfg.sinkhorn_topk_angles]
        exact_angles = ranked
        # Record the k angles actually retained by screening. Refinement also
        # evaluates best+-step, which lies on the same 5 degree grid, so
        # inferring the screened angles from the final evaluated angles would
        # be wrong (it overcounts).
        screened_angles = [float(a) for a in ranked]
    else:
        exact_angles = initial.tolist()

    def evaluate(theta: float):
        key = _wrap_angle(theta)
        # Round only for dictionary identity, never for the cost itself.
        key = float(np.round(key, 14))
        if key in exact:
            return exact[key]
        with torch.no_grad():
            c = _apply_mask(
                _mixed_cost(source_centered, target_centered, sc, tc,
                            orders, key, weights, cfg),
                candidate_mask,
                cfg,
            ).detach().cpu().numpy()
        out = partial_hungarian(
            c,
            allow_unmatched=cfg.allow_unmatched,
            unmatched_source_cost=cfg.unmatched_source_cost,
            unmatched_target_cost=cfg.unmatched_target_cost,
            tie_tolerance=cfg.assignment_tie_atol,
        )
        exact[key] = (*out, c)
        return exact[key]

    for theta in exact_angles:
        evaluate(float(theta))

    # Local exact refinements around the current best.  This keeps the GPU
    # screening approximate while making the final result auditable.
    current_step = np.deg2rad(cfg.angle_step_deg)
    for _ in range(cfg.refinement_levels):
        best_key = min(exact, key=lambda a: exact[a][3])
        current_step /= cfg.refinement_factor
        for offset in range(-int(cfg.refinement_factor), int(cfg.refinement_factor) + 1):
            evaluate(best_key + offset * current_step)

    ordered = sorted(exact.items(), key=lambda kv: kv[1][3])
    best_theta, (matches, unmatched_s, unmatched_t, objective, _) = ordered[0]
    values = np.asarray([item[1][3] for item in ordered], dtype=np.float64)
    tied = [a for a, v in ((k, val[3]) for k, val in exact.items())
            if abs(v - objective) <= cfg.objective_tie_atol]
    unique = len(tied) == 1
    margin = float(values[1] - values[0]) if len(values) > 1 else None

    curve = None
    if cfg.return_curve:
        curve = [
            {"theta_deg": float(np.rad2deg(k)), "objective": float(v[3])}
            for k, v in sorted(exact.items())
        ]
    diagnostics: Dict[str, object] = {
        "config": asdict(cfg),
        "device": str(sc.device),
        "dtype": str(sc.dtype),
        "candidate_pruning_enabled": candidate_mask is not None,
        "candidate_density": (
            float(candidate_mask.float().mean().detach().cpu())
            if candidate_mask is not None else 1.0
        ),
        "inverse_rotation_convention": True,
    }
    if curve is not None:
        diagnostics["exact_objective_curve"] = curve
    if cfg.angle_search == "sinkhorn":
        diagnostics["screened_angles_deg"] = [float(np.rad2deg(a)) for a in screened_angles]
        diagnostics["screened_topk"] = int(cfg.sinkhorn_topk_angles)
    if soft_scores:
        diagnostics["soft_objective_curve"] = [
            {"theta_deg": float(np.rad2deg(k)), "objective": float(v)}
            for k, v in sorted(soft_scores.items())
        ]

    return SteerableAssignmentResult(
        theta_rad=float(best_theta),
        theta_deg=float(np.rad2deg(best_theta)),
        matches=matches,
        unmatched_source=unmatched_s,
        unmatched_target=unmatched_t,
        objective=float(objective),
        unique_angle=unique,
        tied_angles_deg=[float(np.rad2deg(x)) for x in sorted(tied)],
        angle_margin=margin,
        n_angles_exact=len(exact),
        n_angles_soft=len(soft_scores),
        diagnostics=diagnostics,
    )


__all__ = [
    "SteerableAssignmentConfig",
    "SteerableAssignmentResult",
    "match_steerable",
    "partial_hungarian",
    "steerable_cost_matrix",
]
