"""Method implementations for point-set matching.

The controlled 3x3 factorial is:

    descriptor in {PS, SC, SteerFB} x optimiser in {Hungarian, ICM, Graph Cut}.

For each descriptor, H/ICM/GC receive the same descriptor distance matrix.
ICM and GC then optimise the *same* explicit displacement-label MRF; the only
changed factor is the optimiser. ``graph_config.output_policy`` explicitly
selects terminal H (default) or native single-label MRF choices. Upstream
angle evidence is unchanged. ``Legacy PS+GC`` reproduces the old random local
update exactly and does not construct a flow network.

Names ending ``-0710`` or ``-shared`` are deployment comparators and are not
members of the controlled factorial because they mix descriptor and
absolute-coordinate costs.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Callable, Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .partial_assignment import RejectionPolicy
from .partial_assignment import assign as shared_assign
from .partial_assignment import compare_with_v1
from scipy.spatial.distance import cdist, pdist

from .features import extract_features, feature_distance_matrix
from .graph_cut_matching import GraphCutConfig, GraphCutResult, match_displacement_mrf
from .matching import (
    combined_cost_matrix,
    match_cpd_rigid,
    match_graph_cut_legacy,
    match_icp,
)
from .zernike_features import zernike_features_batch
from .gpu_fourier_bessel import FBEncoderConfig, TorchFourierBesselEncoder, shared_base_radius
from .steerable_assignment import (
    SteerableAssignmentConfig,
    match_steerable,
    steerable_cost_matrix,
)

Match = Tuple[int, int]


def _points(value, name: str = "points") -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) == 0:
        raise ValueError(f"{name} must be a non-empty (N,2) array; got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf")
    return arr


def _tie_atol(matcher_config) -> float:
    """Return the SteerFB assignment tie tolerance from ``matcher_config``.

    The value is read from ``matcher_config`` rather than hard-coded so the
    configuration alone records whether the run uses tolerance 0.0 (exact
    behaviour of the original decoder) or a positive tolerance such as 1e-9.
    This is distinct from ``objective_tie_atol`` (angle ties), see
    ``SteerableAssignmentConfig``.
    """
    if not matcher_config:
        return 0.0
    v = dict(matcher_config).get("assignment_tie_atol", 0.0)
    return float(v or 0.0)


def _decode(cost: np.ndarray, policy: RejectionPolicy | None = None,
            tie_atol: float = 0.0):
    """Shared projection entry point used by every head.

    All three heads (``+H``, ``+ICM``, ``+GC``) route through
    ``partial_assignment.assign`` so that they share the same decoder, the
    same normalisation, the same rejection threshold and the same tie policy.

    ``policy=None`` means strict assignment.
    """
    return shared_assign(cost, policy or RejectionPolicy(), tie_tolerance=tie_atol)


def _hungarian(cost: np.ndarray) -> List[Match]:
    """Compatibility wrapper returning only ``matches``; prefer ``_decode``."""
    return _decode(cost, tie_atol=0.0).matches


def _shared_radius(source: np.ndarray, target: np.ndarray, multiplier: float = 2.0) -> float:
    source, target = _points(source, "source"), _points(target, "target")
    scales = []
    for points in (source, target):
        if len(points) == 1:
            scales.append(1.0)
        else:
            distances = pdist(points)
            positive = distances[distances > 1e-12]
            scales.append(float(2.0 * np.median(positive)) if positive.size else 1.0)
    return float(np.sqrt(scales[0] * scales[1]) * multiplier / 2.0)


def ps_cost(source, target, *, m_max: int = 8, n_max: int = 5) -> np.ndarray:
    """Shared-support, L2-normalised Fourier--Bessel power-spectrum cost."""
    source, target = _points(source, "source"), _points(target, "target")
    radius = _shared_radius(source, target)
    src_f = extract_features(
        source,
        level="ps",
        R_max=radius,
        m_max=m_max,
        n_max=n_max,
        unique_m=True,
        normalize=True,
    )
    tgt_f = extract_features(
        target,
        level="ps",
        R_max=radius,
        m_max=m_max,
        n_max=n_max,
        unique_m=True,
        normalize=True,
    )
    return feature_distance_matrix(src_f, tgt_f)


def sc_cost(source, target) -> np.ndarray:
    source, target = _points(source, "source"), _points(target, "target")
    src_f = extract_features(source, level="sc")
    tgt_f = extract_features(target, level="sc")
    return feature_distance_matrix(src_f, tgt_f, metric="chi2")


def zm_cost(source, target, *, n_max: int = 8) -> np.ndarray:
    source, target = _points(source, "source"), _points(target, "target")
    radius = _shared_radius(source, target)
    src_f = zernike_features_batch(source, n_max=n_max, R_max=radius)
    tgt_f = zernike_features_batch(target, n_max=n_max, R_max=radius)
    # Match the PS arm's scale-free comparison contract: raw moment magnitude
    # is density/order dependent, so every local descriptor is L2-normalised.
    src_f = src_f / np.maximum(np.linalg.norm(src_f, axis=1, keepdims=True), 1e-12)
    tgt_f = tgt_f / np.maximum(np.linalg.norm(tgt_f, axis=1, keepdims=True), 1e-12)
    return cdist(src_f, tgt_f)


def _graph_config(payload=None) -> GraphCutConfig:
    values = dict(payload or {})
    # Set backend="pymaxflow" when PyMaxflow is installed; the default "auto"
    # keeps the deterministic Dinic backend for CPU contract tests.
    return GraphCutConfig(**values)


def _mrf(source, target, cost, *, optimiser: str, graph_config=None) -> GraphCutResult:
    return match_displacement_mrf(
        cost,
        _points(source, "source"),
        _points(target, "target"),
        optimizer=optimiser,
        config=_graph_config(graph_config),
    )


# ---------------------------------------------------------------------------
# Controlled internal factorial
# ---------------------------------------------------------------------------

def ps_h(source, target, *, m_max=8, n_max=5, **_) -> List[Match]:
    return _hungarian(ps_cost(source, target, m_max=m_max, n_max=n_max))


def ps_icm(source, target, *, m_max=8, n_max=5, graph_config=None, **_) -> GraphCutResult:
    return _mrf(
        source,
        target,
        ps_cost(source, target, m_max=m_max, n_max=n_max),
        optimiser="icm",
        graph_config=graph_config,
    )


def ps_gc(source, target, *, m_max=8, n_max=5, graph_config=None, **_) -> GraphCutResult:
    return _mrf(
        source,
        target,
        ps_cost(source, target, m_max=m_max, n_max=n_max),
        optimiser="graph_cut",
        graph_config=graph_config,
    )


def legacy_ps_gc(
    source,
    target,
    *,
    m_max=8,
    n_max=5,
    lambda_smooth=1.0,
    n_iter=5,
    k_neighbors=5,
    legacy_seed=0,
    **_,
) -> List[Match]:
    """Historical stochastic directed update; never a graph-cut solver.

    ``legacy_seed`` is an audit-only wrapper around NumPy's global RNG.  It does
    not alter the update rule; it makes seed-sensitivity studies reproducible
    while restoring the caller's RNG state afterward.
    """
    source, target = _points(source, "source"), _points(target, "target")
    return match_graph_cut_legacy(
        ps_cost(source, target, m_max=m_max, n_max=n_max),
        source,
        target,
        lambda_smooth=lambda_smooth,
        n_iter=n_iter,
        k_neighbors=k_neighbors,
        random_state=int(legacy_seed),
    )


def sc_h(source, target, **_) -> List[Match]:
    return _hungarian(sc_cost(source, target))


def sc_icm(source, target, *, graph_config=None, **_) -> GraphCutResult:
    return _mrf(source, target, sc_cost(source, target), optimiser="icm", graph_config=graph_config)


def sc_gc(source, target, *, graph_config=None, **_) -> GraphCutResult:
    return _mrf(source, target, sc_cost(source, target), optimiser="graph_cut", graph_config=graph_config)


# ---------------------------------------------------------------------------
# Deployment comparators and classical external baselines
# ---------------------------------------------------------------------------

def coord_h(source, target, **_) -> List[Match]:
    return _hungarian(cdist(_points(source), _points(target)))


def zm_h(source, target, *, n_max=8, **_) -> List[Match]:
    return _hungarian(zm_cost(source, target, n_max=n_max))


def ps_h_0710(source, target, *, alpha=0.7, m_max=8, n_max=5, **_) -> List[Match]:
    """Deployment semantics with legacy support + absolute coordinates."""
    source, target = _points(source), _points(target)
    src_f = extract_features(source, level="ps", m_max=m_max, n_max=n_max)
    tgt_f = extract_features(target, level="ps", m_max=m_max, n_max=n_max)
    return _hungarian(
        combined_cost_matrix(
            feature_distance_matrix(src_f, tgt_f),
            cdist(source, target),
            alpha=alpha,
            normalisation="max",
        )
    )


def ps_h_shared_deployment(
    source,
    target,
    *,
    alpha=0.7,
    m_max=8,
    n_max=5,
    normalization="p95",
    **_,
) -> List[Match]:
    source, target = _points(source), _points(target)
    return _hungarian(
        combined_cost_matrix(
            ps_cost(source, target, m_max=m_max, n_max=n_max),
            cdist(source, target),
            alpha=alpha,
            normalisation=normalization,
        )
    )


def icp_h(source, target, **_) -> List[Match]:
    source, target = _points(source), _points(target)
    _, rotation, translation = match_icp(source, target)
    aligned = (rotation @ source.T).T + translation
    return _hungarian(cdist(aligned, target))


def cpd_rigid_h(source, target, **_) -> List[Match]:
    """Rigid CPD via the official pycpd implementation.

    ``src.matching.match_cpd_rigid`` contains a simplified hand-written rigid
    CPD that collapses on pixel-scale coordinates; this head uses the official
    ``pycpd.RigidRegistration`` instead. ``cpd_nonrigid_h`` likewise uses
    official pycpd.
    """
    source, target = _points(source), _points(target)
    try:
        from pycpd import RigidRegistration
    except ImportError as exc:  # fail closed; never silently fall back
        raise ImportError("pycpd is required for CPD-rigid+H") from exc
    transformed, _params = RigidRegistration(X=target, Y=source).register()
    return _hungarian(cdist(np.asarray(transformed, dtype=np.float64), target))


def cpd_nonrigid_h(source, target, **_) -> List[Match]:
    source, target = _points(source), _points(target)
    try:
        from pycpd import DeformableRegistration
    except ImportError as exc:  # fail closed
        raise ImportError("pycpd is required for CPD-nonrigid+H") from exc
    transformed, _ = DeformableRegistration(X=target, Y=source).register()
    return _hungarian(cdist(np.asarray(transformed, dtype=np.float64), target))


# ---------------------------------------------------------------------------
# SteerFB family: same complex feature/angle estimate, three solver heads
# ---------------------------------------------------------------------------

def _rotate_centered(source: np.ndarray, target: np.ndarray, theta: float):
    src = source - source.mean(axis=0, keepdims=True)
    tgt = target - target.mean(axis=0, keepdims=True)
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.asarray([[c, -s], [s, c]], dtype=np.float64)
    return src, tgt @ rotation.T


def _steerfb_cost(
    source,
    target,
    *,
    device=None,
    encoder_config=None,
    matcher_config=None,
):
    source, target = _points(source), _points(target)
    enc_cfg = FBEncoderConfig(**dict(encoder_config or {}))
    match_payload = dict(matcher_config or {})
    # The internal head comparison uses the steered feature cost only.  The
    # H/ICM/GC heads then add their own explicit assignment/regularisation.
    match_payload.setdefault("alpha_feature", 1.0)
    match_payload.setdefault("allow_unmatched", False)
    match_cfg = SteerableAssignmentConfig(**match_payload)
    radius = shared_base_radius(
        source,
        target,
        k=enc_cfg.radius_knn,
        multiplier=enc_cfg.radius_multiplier,
    )
    encoder = TorchFourierBesselEncoder(enc_cfg, device=device)
    src_enc = encoder.encode(source, base_radius=radius)
    tgt_enc = encoder.encode(target, base_radius=radius)
    steering = match_steerable(
        source,
        target,
        src_enc.coefficients,
        tgt_enc.coefficients,
        src_enc.orders,
        match_cfg,
    )
    cost = steerable_cost_matrix(
        source,
        target,
        src_enc.coefficients,
        tgt_enc.coefficients,
        src_enc.orders,
        steering.theta_rad,
        replace(match_cfg, allow_unmatched=False),
    )
    src_aligned, tgt_aligned = _rotate_centered(source, target, steering.theta_rad)
    return steering, np.asarray(cost, dtype=np.float64), src_aligned, tgt_aligned


def steerfb_h(source, target, *, device=None, encoder_config=None, matcher_config=None, **_):
    steering, cost, _, _ = _steerfb_cost(
        source,
        target,
        device=device,
        encoder_config=encoder_config,
        matcher_config=matcher_config,
    )
    # The angle search already returns a discrete assignment.  Recompute from
    # the retained angle cost so every head has an explicit final objective.
    #
    # All four fields must be replaced together, not just steering.matches.
    # Older code overwrote only matches, leaving unmatched_source /
    # unmatched_target / objective from the angle-search stage; under strict
    # assignment they happened to agree, but with a rejection policy they
    # silently disagree (the reported unmatched sets would not match the
    # matches list).
    decoded = _decode(cost, tie_atol=_tie_atol(matcher_config))
    steering.matches = decoded.matches
    steering.unmatched_source = decoded.unmatched_source
    steering.unmatched_target = decoded.unmatched_target
    steering.objective = decoded.objective
    steering.diagnostics = dict(steering.diagnostics or {})
    steering.diagnostics["final_projection"] = {
        **decoded.diagnostics(),
        # Record how many decisions the tie tolerance changed (compared=False
        # when the tolerance is 0.0).
        **compare_with_v1(cost, RejectionPolicy(), decoded, _tie_atol(matcher_config))}
    return steering


def assert_steerfb_policy_coherent(matcher_config, graph_config) -> None:
    """Angle search and final projection must not use different rejection policies.

    ``matcher_config.allow_unmatched`` controls assignment during angle ranking
    and exact verification; ``graph_config.allow_unmatched`` controls the final
    projection after the MRF. If they disagree, part of the pipeline estimates
    the angle with strict assignment while the final matching uses a rejection
    policy, so angle evidence and final decisions come from different
    objectives.

    Angle ranking is upstream evidence construction and must be identical
    across the H / ICM / GC heads; set the policy once at the suite level and
    inject it into both places rather than configuring them separately.
    """
    m = bool((matcher_config or {}).get("allow_unmatched", False))
    g = bool((graph_config or {}).get("allow_unmatched", False))
    if m != g:
        raise ValueError(
            f"SteerFB rejection policy mismatch: matcher_config.allow_unmatched={m} "
            f"but graph_config.allow_unmatched={g}. Angle search and final projection "
            "must use the same policy; set it once at the suite level and inject it "
            "into both places.")
    # Tie tolerance follows the same rule: one stage using tolerance 0.0 and the
    # other using 1e-9 would leave angle search and final projection with
    # different tie handling.
    mt, gt = _tie_atol(matcher_config), _tie_atol(graph_config)
    if mt != gt:
        raise ValueError(
            f"SteerFB tie tolerance mismatch: matcher_config.assignment_tie_atol={mt} "
            f"but graph_config.assignment_tie_atol={gt}. Angle search and final "
            "projection must use the same tolerance; set it once at the suite level "
            "and inject it into both places.")


def _steerfb_mrf(
    source,
    target,
    *,
    optimiser,
    device=None,
    encoder_config=None,
    matcher_config=None,
    graph_config=None,
):
    assert_steerfb_policy_coherent(matcher_config, graph_config)
    steering, cost, src_aligned, tgt_aligned = _steerfb_cost(
        source,
        target,
        device=device,
        encoder_config=encoder_config,
        matcher_config=matcher_config,
    )
    result = _mrf(
        src_aligned,
        tgt_aligned,
        cost,
        optimiser=optimiser,
        graph_config=graph_config,
    )
    result.diagnostics["steering"] = steering.as_dict()
    result.diagnostics["feature_family"] = "complex-fourier-bessel"
    return result


def steerfb_icm(source, target, **kwargs):
    return _steerfb_mrf(source, target, optimiser="icm", **kwargs)


def steerfb_gc(source, target, **kwargs):
    return _steerfb_mrf(source, target, optimiser="graph_cut", **kwargs)


POINT_METHODS: Dict[str, Callable] = {
    # Controlled internal matrix
    "PS+H": ps_h,
    "PS+ICM": ps_icm,
    "Legacy PS+GC": legacy_ps_gc,
    "PS+GC": ps_gc,
    "SC+H": sc_h,
    "SC+ICM": sc_icm,
    "SC+GC": sc_gc,
    # Steerable internal heads
    "SteerFB+H": steerfb_h,
    "SteerFB+ICM": steerfb_icm,
    "SteerFB+GC": steerfb_gc,
    # The bare family name "SteerFB" is deliberately not registered: it is an
    # ambiguous family prefix, not an executable head. get_method fails closed
    # and asks the caller to pick one of the suffixed implementations.
    # Deployment comparators
    "PS+H-0710": ps_h_0710,
    "PS+H-shared": ps_h_shared_deployment,
    # Classical descriptors/registration
    "Coord+H": coord_h,
    "ZM+H": zm_h,
    "ICP+H": icp_h,
    "CPD-rigid+H": cpd_rigid_h,
    "CPD-nonrigid+H": cpd_nonrigid_h,
}


#: Family name -> suffixed implementations that must be chosen explicitly.
AMBIGUOUS_FAMILY_NAMES: Dict[str, Tuple[str, ...]] = {
    "SteerFB": ("SteerFB+H", "SteerFB+ICM", "SteerFB+GC"),
}


def get_method(name: str) -> Callable:
    if name in AMBIGUOUS_FAMILY_NAMES:
        choices = ", ".join(AMBIGUOUS_FAMILY_NAMES[name])
        raise KeyError(
            f"Ambiguous method name {name!r}; choose {choices} "
            f"(the default one-to-one instantiation is SteerFB+H). "
            f"{name!r} is a descriptor family name, not an executable head."
        )
    try:
        return POINT_METHODS[name]
    except KeyError as exc:
        raise KeyError(f"unknown method {name!r}; choices={sorted(POINT_METHODS)}") from exc


__all__ = [
    "POINT_METHODS",
    "get_method",
    "ps_cost",
    "sc_cost",
    "ps_gc",
    "legacy_ps_gc",
]
