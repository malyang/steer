"""Tests for the steerable Fourier--Bessel descriptor and assignment."""
from __future__ import annotations

import numpy as np
import pytest

from src.gpu_fourier_bessel import FBEncoderConfig, TorchFourierBesselEncoder, shared_base_radius
from src.steerable_assignment import SteerableAssignmentConfig, match_steerable, partial_hungarian


def _pair(seed=0, n=18, phi_deg=43.0, with_outliers=0):
    rng = np.random.default_rng(seed)
    src = rng.normal(size=(n, 2))
    phi = np.deg2rad(phi_deg)
    r = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    perm = rng.permutation(n)
    tgt = src[perm] @ r.T + np.array([2.0, -1.0])
    if with_outliers:
        tgt = np.vstack([tgt, rng.uniform(-3, 3, size=(with_outliers, 2))])
        perm2 = rng.permutation(len(tgt))
        ids = np.concatenate([perm, -np.ones(with_outliers, dtype=int)])[perm2]
        tgt = tgt[perm2]
        gt = {(int(i), int(np.where(ids == i)[0][0])) for i in range(n)}
    else:
        gt = {(int(i), int(np.where(perm == i)[0][0])) for i in range(n)}
    return src, tgt, gt


def _encode(src, tgt):
    cfg = FBEncoderConfig(m_max=4, n_max=3, scales=(1.0, 1.5), radius_knn=5,
                          dtype="float64", lut_size=4097)
    radius = shared_base_radius(src, tgt, k=5, multiplier=2.0)
    enc = TorchFourierBesselEncoder(cfg, device="cpu")
    return enc.encode(src, base_radius=radius), enc.encode(tgt, base_radius=radius)


def _cfg(**kw):
    base = dict(alpha_feature=0.8, angle_step_deg=10, refinement_levels=2,
                refinement_factor=5, angle_search="hungarian", return_curve=False)
    base.update(kw)
    return SteerableAssignmentConfig(**base)


def test_recovers_rotation_and_permutation():
    src, tgt, gt = _pair(0)
    a, b = _encode(src, tgt)
    res = match_steerable(src, tgt, a.coefficients, b.coefficients, a.orders, _cfg())
    assert abs((res.theta_deg + 43 + 180) % 360 - 180) < 0.25
    assert set(res.matches) == gt


def test_common_frame_rotation_preserves_matches():
    src, tgt, _ = _pair(1, phi_deg=31)
    a, b = _encode(src, tgt)
    res = match_steerable(src, tgt, a.coefficients, b.coefficients, a.orders, _cfg())
    gamma = np.deg2rad(67)
    r = np.array([[np.cos(gamma), -np.sin(gamma)], [np.sin(gamma), np.cos(gamma)]])
    sg, tg = src @ r.T, tgt @ r.T
    ag, bg = _encode(sg, tg)
    resg = match_steerable(sg, tg, ag.coefficients, bg.coefficients, ag.orders, _cfg())
    assert set(res.matches) == set(resg.matches)
    assert abs((res.theta_deg - resg.theta_deg + 180) % 360 - 180) < 0.25


def test_partial_hungarian_uses_birth_death_dummies():
    cost = np.array([[0.1, 9.0, 9.0], [9.0, 0.1, 9.0]])
    matches, us, ut, obj = partial_hungarian(
        cost, allow_unmatched=True, unmatched_source_cost=0.5, unmatched_target_cost=0.5
    )
    assert set(matches) == {(0, 0), (1, 1)}
    assert us == [] and ut == [2]
    assert obj == pytest.approx(0.7)


def test_sinkhorn_screening_recovers_ground_truth_on_a_clean_pair():
    src, tgt, gt = _pair(2, n=14, phi_deg=50)
    a, b = _encode(src, tgt)
    cfg = _cfg(angle_search="sinkhorn", sinkhorn_topk_angles=4,
               sinkhorn_iterations=30, sinkhorn_epsilon=0.08)
    res = match_steerable(src, tgt, a.coefficients, b.coefficients, a.orders, cfg)
    assert set(res.matches) == gt
    assert res.n_angles_soft > 0 and res.n_angles_exact > 0


def test_bad_coefficient_width_rejected():
    src, tgt, _ = _pair(3, n=10)
    a, b = _encode(src, tgt)
    with pytest.raises(ValueError):
        match_steerable(src, tgt, a.coefficients[:, :-1], b.coefficients, a.orders, _cfg())


def test_public_cost_matches_assignment_objective():
    from src.steerable_assignment import steerable_cost_matrix, partial_hungarian
    rng = np.random.default_rng(4)
    src = rng.normal(size=(12, 2))
    theta = np.deg2rad(28.0)
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    tgt = src @ R.T
    enc = TorchFourierBesselEncoder(FBEncoderConfig(m_max=4, n_max=3, scales=(1.0,), dtype="float64"))
    radius = shared_base_radius(src, tgt, k=5, multiplier=2.0)
    es, et = enc.encode(src, base_radius=radius), enc.encode(tgt, base_radius=radius)
    cfg = SteerableAssignmentConfig(alpha_feature=1.0, normalization="p95", allow_unmatched=False)
    cost = steerable_cost_matrix(src, tgt, es.coefficients, et.coefficients, es.orders, -theta, cfg)
    matches, _, _, objective = partial_hungarian(
        cost, allow_unmatched=False, unmatched_source_cost=1.0, unmatched_target_cost=1.0
    )
    assert len(matches) == len(src)
    assert objective >= 0.0
