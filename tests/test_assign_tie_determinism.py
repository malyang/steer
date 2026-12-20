"""Tie-tolerance tests for ``partial_assignment.assign``."""
from __future__ import annotations

import numpy as np
import pytest

from src.partial_assignment import RejectionPolicy, assign


def _pairs(res):
    return sorted((int(i), int(j)) for i, j in res.matches)


def test_default_preserves_the_old_behaviour_bit_for_bit():
    rng = np.random.default_rng(7)
    C = rng.random((40, 30))
    base = _pairs(assign(C, RejectionPolicy()))
    assert _pairs(assign(C, RejectionPolicy(), tie_tolerance=0.0)) == base


def test_a_sub_tolerance_difference_stops_deciding_the_assignment():
    C = np.array([[0.5, 0.9],
                  [0.5 + 2.2e-16, 0.9]], dtype=np.float64)
    a = _pairs(assign(C, RejectionPolicy(), tie_tolerance=1e-9))
    C2 = C.copy()
    C2[0, 0], C2[1, 0] = C[1, 0], C[0, 0]
    b = _pairs(assign(C2, RejectionPolicy(), tie_tolerance=1e-9))
    assert a == b, "sub-tolerance difference still decides the assignment: %s vs %s" % (a, b)


def test_a_real_difference_still_decides():
    C = np.array([[0.5, 0.9],
                  [0.9, 0.5]], dtype=np.float64)
    assert _pairs(assign(C, RejectionPolicy(), tie_tolerance=1e-9)) == [(0, 0), (1, 1)]
    D = np.array([[0.9, 0.5],
                  [0.5, 0.9]], dtype=np.float64)
    assert _pairs(assign(D, RejectionPolicy(), tie_tolerance=1e-9)) == [(0, 1), (1, 0)]


def test_differences_just_above_the_tolerance_are_preserved():
    eps = 1e-7                                   # 100 x tol
    C = np.array([[0.5, 0.9], [0.5 + eps, 0.9]], dtype=np.float64)
    assert _pairs(assign(C, RejectionPolicy(), tie_tolerance=1e-9)) == [(0, 0), (1, 1)]


def test_stability_under_sub_ulp_noise_with_a_working_control():
    rng = np.random.default_rng(0)
    n = 24
    base = rng.random((n, n)) + 10.0
    base[0, 0] = base[1, 1] = 0.3
    base[0, 1] = base[1, 0] = 0.3                # both pairings cost 0.6, bit-identical
    raw, quant = set(), set()
    for _ in range(120):
        pert = base * (1.0 + rng.uniform(-2e-16, 2e-16, base.shape))
        raw.add(tuple(_pairs(assign(pert, RejectionPolicy()))))
        quant.add(tuple(_pairs(assign(pert, RejectionPolicy(), tie_tolerance=1e-9))))
    assert len(raw) > 1, "control did not trigger: perturbation too small"
    assert len(quant) == 1, "after quantisation there are still %d assignments" % len(quant)


def test_tolerance_must_not_be_negative():
    with pytest.raises(ValueError):
        assign(np.array([[1.0]]), RejectionPolicy(), tie_tolerance=-1e-9)


def test_quantisation_also_applies_on_the_rejection_path():
    C = np.array([[0.5, 0.9],
                  [0.5 + 2.2e-16, 0.9]], dtype=np.float64)
    pol = RejectionPolicy(tau=2.0)
    a = _pairs(assign(C, pol, tie_tolerance=1e-9))
    C2 = C.copy()
    C2[0, 0], C2[1, 0] = C[1, 0], C[0, 0]
    assert a == _pairs(assign(C2, pol, tie_tolerance=1e-9))


def test_objective_is_reported_in_original_units_not_quantised_ones():
    C = np.array([[0.5, 0.9], [0.9, 0.5]], dtype=np.float64)
    r0 = assign(C, RejectionPolicy())
    r1 = assign(C, RejectionPolicy(), tie_tolerance=1e-9)
    assert r1.objective == pytest.approx(1.0), "objective should be 0.5+0.5, got %r" % r1.objective
    assert r1.objective == pytest.approx(r0.objective), "quantisation must not change the reported objective"
    assert r1.objective < 10.0


def test_objective_is_original_units_on_the_rejection_path_too():
    C = np.array([[0.5, 0.9], [0.9, 0.5]], dtype=np.float64)
    pol = RejectionPolicy(tau=2.0)
    r0 = assign(C, pol)
    r1 = assign(C, pol, tie_tolerance=1e-9)
    assert r1.objective == pytest.approx(r0.objective)
    assert r1.objective < 10.0
