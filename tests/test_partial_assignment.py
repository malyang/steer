"""Contract tests for the shared partial-assignment decoder."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from src.partial_assignment import RejectionPolicy, assign


def brute_force(cost: np.ndarray, tau: float | None):
    """Exhaustive search over all partial matchings (including empty)."""
    ns, nt = cost.shape
    best, best_sizes = np.inf, set()
    for k in range(min(ns, nt) + 1):
        for rows in itertools.combinations(range(ns), k):
            for cols in itertools.permutations(range(nt), k):
                total = sum(cost[i, j] for i, j in zip(rows, cols))
                if tau is not None:
                    total += (tau / 2) * (ns - k) + (tau / 2) * (nt - k)
                if total < best - 1e-12:
                    best, best_sizes = total, {k}
                elif abs(total - best) <= 1e-12:
                    best_sizes.add(k)
    return best, best_sizes


def test_decoder_can_make_optional_drops():
    """There is a tau at which the decoder drops pairs beyond the structural lower bound."""
    # 3 good pairs + 2 bad pairs; ns == nt so the structural lower bound is 0.
    cost = np.full((5, 5), 9.0)
    for i in range(3):
        cost[i, i] = 0.05
    cost[3, 3] = 4.0
    cost[4, 4] = 4.0

    strict = assign(cost, RejectionPolicy())
    assert len(strict.matches) == 5, "strict assignment must be full cardinality"
    assert strict.optional_drops == 0

    partial = assign(cost, RejectionPolicy(tau=1.0))
    assert partial.optional_drops == 2, "tau=1.0 should drop the two bad pairs (4.0 > tau)"
    assert len(partial.matches) == 3
    assert partial.structural_dummies == 0, "ns==nt, so every drop is optional"

    _, sizes = brute_force(cost, tau=1.0)
    assert len(partial.matches) in sizes, "decoder cardinality must match brute-force optimum"


@pytest.mark.parametrize("tau", [0.2, 0.6, 1.0, 2.0, 5.0, 20.0])
def test_matches_bruteforce_optimum(tau):
    """On random small instances the decoder objective must equal the brute-force optimum."""
    rng = np.random.default_rng(20260806)
    for _ in range(12):
        ns, nt = int(rng.integers(1, 5)), int(rng.integers(1, 5))
        cost = rng.uniform(0.0, 3.0, size=(ns, nt))
        got = assign(cost, RejectionPolicy(tau=tau))
        best, _ = brute_force(cost, tau)
        assert got.objective == pytest.approx(best, abs=1e-9)


def test_only_tau_is_identifiable():
    """Only c_src + c_tgt affects the chosen matching; how it is split does not matter."""
    rng = np.random.default_rng(7)
    cost = rng.uniform(0.0, 2.0, size=(4, 5))
    ref = assign(cost, RejectionPolicy(tau=1.0)).matches
    for c_src, c_tgt in ((0.5, 0.5), (0.1, 0.9), (0.9, 0.1), (0.0, 1.0), (1.0, 0.0)):
        got = assign(cost, RejectionPolicy(source_cost=c_src, target_cost=c_tgt)).matches
        assert got == ref, f"tau=1.0 split ({c_src}, {c_tgt}) changed the matching"


def test_default_penalty_is_inert_at_measured_scale():
    """Regression: the default penalty does not drop true edges at the measured cost scale."""
    rng = np.random.default_rng(11)
    cost = rng.uniform(0.0, 0.807, size=(6, 6))
    got = assign(cost, RejectionPolicy(tau=2.0))
    assert got.optional_drops == 0, "tau=2.0 should be inert at the measured cost scale"
    assert len(got.matches) == 6


def test_structural_vs_optional_drops_are_distinguished():
    """Unmatched counts caused by cardinality difference are not optional drops."""
    rng = np.random.default_rng(3)
    cost = rng.uniform(0.0, 0.5, size=(7, 4))     # 3 sources necessarily unmatched
    got = assign(cost, RejectionPolicy(tau=10.0))  # large tau => no optional drops
    assert len(got.matches) == 4
    assert got.structural_dummies == 3
    assert got.optional_drops == 0
    assert len(got.unmatched_source) == 3


def test_result_fields_are_mutually_consistent():
    """matches / unmatched_* / objective must be self-consistent."""
    rng = np.random.default_rng(5)
    for tau in (None, 0.5, 3.0):
        cost = rng.uniform(0.0, 2.0, size=(5, 6))
        r = assign(cost, RejectionPolicy(tau=tau))
        used_s = {i for i, _ in r.matches}
        used_t = {j for _, j in r.matches}
        assert used_s.isdisjoint(r.unmatched_source)
        assert used_t.isdisjoint(r.unmatched_target)
        assert len(used_s) + len(r.unmatched_source) == r.n_source
        assert len(used_t) + len(r.unmatched_target) == r.n_target
        expect = sum(cost[i, j] for i, j in r.matches)
        if tau is not None:
            expect += (tau / 2) * (len(r.unmatched_source) + len(r.unmatched_target))
        assert r.objective == pytest.approx(expect, abs=1e-9)


def test_rejects_incoherent_policy():
    with pytest.raises(ValueError, match="mutually exclusive"):
        RejectionPolicy(tau=1.0, source_cost=0.5, target_cost=0.5)
    with pytest.raises(ValueError, match="both source_cost and target_cost"):
        RejectionPolicy(source_cost=0.5)
    with pytest.raises(ValueError, match="finite non-negative"):
        RejectionPolicy(tau=-1.0)


def test_pre_normalized_unary_forbids_second_normalization():
    """Double normalisation must be rejected at config validation time."""
    from src.graph_cut_matching import GraphCutConfig

    GraphCutConfig(unary_pre_normalized=True, feature_normalization="none").validate()
    GraphCutConfig(unary_pre_normalized=False, feature_normalization="p95").validate()
    for bad in ("p95", "median", "max"):
        with pytest.raises(ValueError, match="unary_pre_normalized"):
            GraphCutConfig(unary_pre_normalized=True, feature_normalization=bad).validate()


@pytest.mark.parametrize("m,g", [(True, False), (False, True)])
def test_steerfb_rejects_split_rejection_policy(m, g):
    """Angle search and final projection must not disagree on the rejection policy."""
    from src.methods import assert_steerfb_policy_coherent

    with pytest.raises(ValueError, match="policy mismatch"):
        assert_steerfb_policy_coherent({"allow_unmatched": m}, {"allow_unmatched": g})


@pytest.mark.parametrize("shared", [True, False])
def test_steerfb_accepts_coherent_policy(shared):
    from src.methods import assert_steerfb_policy_coherent

    assert_steerfb_policy_coherent({"allow_unmatched": shared}, {"allow_unmatched": shared})
    assert_steerfb_policy_coherent(None, None)          # both default = both strict
